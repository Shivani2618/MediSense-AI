"""Inference wrapper for MediSense AI trained symptom triage & specialist routing model."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "triage_pipeline_v1.joblib"

# Mapping from MediSense UI labels / common phrases -> dataset symptom columns
SYMPTOM_SYNONYMS: Dict[str, List[str]] = {
    "headache": ["headache"],
    "fatigue": ["fatigue", "lethargy", "malaise"],
    "sore throat": ["throat_irritation", "patches_in_throat"],
    "mild fever": ["mild_fever"],
    "fever": ["high_fever", "mild_fever"],
    "high fever": ["high_fever"],
    "cough": ["cough"],
    "dry cough": ["cough"],
    "acidity / bloating": ["acidity", "indigestion", "passage_of_gases"],
    "acidity / heartburn": ["acidity", "indigestion"],
    "bloating": ["distention_of_abdomen", "swelling_of_stomach", "passage_of_gases"],
    "back or neck pain": ["back_pain", "neck_pain"],
    "lower back ache": ["back_pain"],
    "neck stiffness": ["stiff_neck", "neck_pain"],
    "joint stiffness": ["joint_pain", "movement_stiffness", "swelling_joints"],
    "knee pain": ["knee_pain", "joint_pain"],
    "dizziness": ["dizziness", "loss_of_balance", "unsteadiness"],
    "shortness of breath": ["breathlessness"],
    "chest tightness": ["chest_pain"],
    "chest pain": ["chest_pain"],
    "palpitations": ["palpitations", "fast_heart_rate"],
    "stomach cramps": ["stomach_pain", "abdominal_pain", "belly_pain"],
    "nausea": ["nausea"],
    "vomiting": ["vomiting"],
    "diarrhea": ["diarrhoea"],
    "diarrhoea": ["diarrhoea"],
    "sinus pressure": ["sinus_pressure", "congestion", "runny_nose"],
    "migraine": ["headache", "visual_disturbances", "nausea"],
    "muscle strain": ["muscle_pain", "muscle_weakness"],
    "muscle cramps": ["cramps", "muscle_pain"],
    "swelling": ["swollen_legs", "swelling_joints", "swollen_extremeties"],
    "tingling / numbness": ["weakness_in_limbs", "drying_and_tingling_lips"],
    "wrist pain": ["joint_pain"],
    "posture fatigue": ["back_pain", "neck_pain", "fatigue"],
    "sciatica": ["back_pain", "painful_walking"],
    "skin rash": ["skin_rash", "itching"],
    "itching": ["itching"],
    "burning urination": ["burning_micturition"],
    "weight loss": ["weight_loss"],
    "weight gain": ["weight_gain"],
    "yellow eyes": ["yellowing_of_eyes", "yellowish_skin"],
    "jaundice": ["yellowish_skin", "yellowing_of_eyes", "dark_urine"],
    "blurred vision": ["blurred_and_distorted_vision", "visual_disturbances"],
    "loss of appetite": ["loss_of_appetite"],
    "abdominal pain": ["abdominal_pain", "stomach_pain"],
    "stomach pain": ["stomach_pain", "abdominal_pain"],
    "body ache": ["muscle_pain", "malaise"],
    "runny nose": ["runny_nose", "congestion"],
    "sneezing": ["continuous_sneezing"],
    "watery eyes": ["watering_from_eyes"],
    "yellow skin": ["yellowish_skin"],
    "dark urine": ["dark_urine"],
    "joint pain": ["joint_pain"],
    "back pain": ["back_pain"],
    "neck pain": ["neck_pain"],
}

RED_FLAG_SYMPTOMS = {
    "chest_pain",
    "breathlessness",
    "weakness_of_one_body_side",
    "slurred_speech",
    "altered_sensorium",
    "coma",
    "acute_liver_failure",
    "stomach_bleeding",
    "blood_in_sputum",
}


@lru_cache(maxsize=1)
def load_model_bundle(model_path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load the saved joblib bundle once. Returns None if model hasn't been trained yet."""
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def get_model_metadata() -> Dict[str, Any]:
    bundle = load_model_bundle()
    if bundle is None:
        return {
            "loaded": False,
            "model_type": "untrained",
            "message": "Trained model artifact not found. Run `python -m ml.train_model`.",
        }
    meta = dict(bundle.get("metadata", {}))
    meta["loaded"] = True
    meta["model_type"] = "trained_ml_model"
    return meta


def normalize_symptom_inputs(
    raw_symptoms: List[str], known_symptoms: List[str]
) -> Tuple[List[str], List[str]]:
    """Map user-selected or natural-language symptoms to known dataset binary columns."""
    known_set = set(known_symptoms)
    matched: List[str] = []
    unrecognized: List[str] = []

    for item in raw_symptoms:
        text = str(item).strip().lower()
        if not text:
            continue
        direct = re.sub(r"[\s\-]+", "_", text)
        if direct in known_set:
            if direct not in matched:
                matched.append(direct)
            continue

        if text in SYMPTOM_SYNONYMS:
            for col in SYMPTOM_SYNONYMS[text]:
                if col in known_set and col not in matched:
                    matched.append(col)
            continue

        # Substring fallback on normalized symptom names
        found_any = False
        for syn_key, cols in SYMPTOM_SYNONYMS.items():
            if syn_key in text:
                for col in cols:
                    if col in known_set and col not in matched:
                        matched.append(col)
                        found_any = True
        if not found_any:
            for col in known_symptoms:
                phrase = col.replace("_", " ")
                if phrase in text or (len(direct) >= 4 and direct in col):
                    if col not in matched:
                        matched.append(col)
                        found_any = True
        if not found_any:
            unrecognized.append(str(item).strip())

    return matched, unrecognized


def _evaluate_selected_red_flags(red_flag_check: Any) -> Tuple[List[str], Optional[str], Optional[str]]:
    """Inspect Step 3 / explicit red_flag_check selections safely without inventing new rules.

    Returns (detected_flag_codes, urgent_notice_text, escalated_specialist_hint).
    Unselected ('None reported', empty, malformed) values never trigger escalation.
    """
    if red_flag_check is None:
        return [], None, None
    if isinstance(red_flag_check, (list, tuple, set)):
        items = [str(x).strip() for x in red_flag_check if x is not None and str(x).strip()]
    elif isinstance(red_flag_check, str):
        raw = red_flag_check.strip()
        items = [part.strip() for part in raw.split(",") if part.strip()] if "," in raw else ([raw] if raw else [])
    else:
        return [], None, None

    flags: List[str] = []
    has_chest_breath = False
    has_neuro = False
    has_high_fever = False

    for item in items:
        low = item.lower()
        if low in {"none", "none reported", "no", "na", "n/a"}:
            continue
        if "chest discomfort" in low or "shortness of breath" in low or "chest pain" in low or "breathlessness" in low:
            has_chest_breath = True
            flags.append("step3_chest_or_breathing")
        if "sudden severe dizziness" in low or "confusion" in low or "weakness" in low or "slurred speech" in low or "fainting" in low:
            has_neuro = True
            flags.append("step3_neurological_red_flag")
        if "high or persistent fever" in low or "persistent fever" in low or "high fever" in low:
            has_high_fever = True
            flags.append("step3_high_or_persistent_fever")

    if has_chest_breath:
        return (
            sorted(set(flags)),
            "URGENT SAFETY NOTICE: Chest discomfort or shortness of breath reported. "
            "Emergency escalation takes precedence over routine clinic routing — call 112 / 108 in India or visit the nearest ER immediately.",
            "Emergency / Urgent Care Evaluation",
        )
    if has_neuro:
        return (
            sorted(set(flags)),
            "URGENT SAFETY NOTICE: Sudden severe dizziness, confusion, weakness, or fainting reported. "
            "Emergency escalation takes precedence over routine clinic routing — call 112 / 108 or visit the nearest ER immediately.",
            "Emergency / Urgent Care Evaluation",
        )
    if has_high_fever:
        return (
            sorted(set(flags)),
            "URGENT SAFETY NOTICE: High or persistent fever warning sign reported. "
            "Urgent in-person medical evaluation takes precedence over delayed routine booking; call 112 / 108 if breathing difficulty, rash, or confusion develops.",
            "Urgent / Emergency Medical Evaluation",
        )
    return [], None, None


def predict_triage(
    symptoms: List[str],
    severity: Optional[int] = None,
    duration: Optional[str] = None,
    red_flag_check: Any = None,
) -> Dict[str, Any]:
    """Run trained ML specialist routing + condition screening with statistical confidence gating."""
    bundle = load_model_bundle()
    if bundle is None:
        return {
            "status": "unavailable",
            "model_type": "untrained",
            "message": "Trained ML model artifact not found. Please run python -m ml.train_model.",
        }

    step3_flags, step3_notice, step3_spec_hint = _evaluate_selected_red_flags(red_flag_check)

    symptom_cols: List[str] = bundle["symptom_cols"]
    matched, unrecognized = normalize_symptom_inputs(symptoms, symptom_cols)

    if not matched:
        return {
            "status": "insufficient_input",
            "model_type": "trained_ml_model",
            "model_version": bundle["model_version"],
            "trained_at": bundle["trained_at"],
            "matched_symptoms": [],
            "unrecognized_symptoms": unrecognized,
            "recommended_specialist": step3_spec_hint or "General Physician",
            "confidence_justified": False,
            "confidence_score": None,
            "confidence_reason": (
                "Urgent warning signs take priority over symptom routing; seek prompt/emergency evaluation."
                if step3_notice
                else "None of the entered terms matched the model's 131-symptom vocabulary. Routing to General Physician as a safe default."
            ),
            "top_conditions": [],
            "red_flags": step3_flags,
            "urgent_notice": step3_notice,
            "emergency_escalation": bool(step3_notice),
            "disclaimer": (
                "AI pre-consultation screening only — not a medical diagnosis. "
                "Consult a qualified healthcare professional."
            ),
        }

    row = {col: (1 if col in matched else 0) for col in symptom_cols}
    X_input = pd.DataFrame([row], columns=symptom_cols)

    spec_model = bundle["specialist_model"]
    cond_model = bundle["condition_model"]
    base_model = bundle["baseline_model"]
    policy = bundle["confidence_policy"]

    spec_probs = spec_model.predict_proba(X_input)[0]
    spec_classes = list(spec_model.classes_)
    spec_order = np.argsort(spec_probs)[::-1]
    top_spec = spec_classes[int(spec_order[0])]
    top_prob = float(spec_probs[int(spec_order[0])])
    second_prob = float(spec_probs[int(spec_order[1])]) if len(spec_order) > 1 else 0.0
    margin = top_prob - second_prob

    cond_probs = cond_model.predict_proba(X_input)[0]
    cond_classes = list(cond_model.classes_)
    cond_order = np.argsort(cond_probs)[::-1][:3]
    top_conditions = [
        {
            "condition": str(cond_classes[int(idx)]),
            "probability": round(float(cond_probs[int(idx)]), 4),
        }
        for idx in cond_order
    ]

    baseline_pred = str(base_model.predict(X_input)[0])

    # Statistical confidence gating
    reasons: List[str] = []
    if len(matched) < policy["min_recognized_symptoms"]:
        reasons.append(
            f"Only {len(matched)} recognized symptom provided (minimum {policy['min_recognized_symptoms']} needed for statistical confidence)."
        )
    if top_prob < policy["min_top_probability"]:
        reasons.append(
            f"Top class probability ({top_prob:.2f}) is below the calibrated threshold ({policy['min_top_probability']:.2f})."
        )
    if margin < policy["min_top2_margin"]:
        reasons.append(
            f"Close tie between top two specialists (margin {margin:.2f} < {policy['min_top2_margin']:.2f})."
        )

    confidence_justified = len(reasons) == 0

    sev_val: Optional[int] = None
    if severity is not None and str(severity).strip() != "":
        try:
            sev_val = int(severity)
        except (TypeError, ValueError):
            sev_val = None

    active_red_flags = sorted(set(s for s in matched if s in RED_FLAG_SYMPTOMS) | set(step3_flags))
    if ("chest_pain" in matched and ("breathlessness" in matched or "sweating" in matched)) or "step3_chest_or_breathing" in step3_flags:
        urgent_notice = (
            "URGENT SAFETY NOTICE: Chest pain/discomfort with breathlessness or sweating can indicate a medical emergency. "
            "Seek immediate emergency care (call 112 / 108 in India or go to the nearest ER) rather than waiting."
        )
    elif any(
        s in matched
        for s in ("weakness_of_one_body_side", "slurred_speech", "altered_sensorium", "coma")
    ) or "step3_neurological_red_flag" in step3_flags:
        urgent_notice = (
            "URGENT SAFETY NOTICE: Neurological red-flag symptoms detected or reported. "
            "Seek immediate emergency evaluation (call 112 / 108)."
        )
    elif step3_notice:
        urgent_notice = step3_notice
    elif sev_val is not None and sev_val >= 8:
        urgent_notice = (
            "High symptom severity reported (8+/10). Please seek prompt in-person medical evaluation."
        )
    else:
        urgent_notice = None

    final_recommended_specialist = step3_spec_hint if step3_notice and step3_spec_hint else top_spec

    return {
        "status": "success",
        "model_type": "trained_ml_model",
        "model_name": bundle["metadata"]["selected_specialist_model"],
        "model_version": bundle["model_version"],
        "trained_at": bundle["trained_at"],
        "matched_symptoms": matched,
        "unrecognized_symptoms": unrecognized,
        "recommended_specialist": final_recommended_specialist,
        "ml_suggested_specialist": top_spec,
        "specialist_alternatives": [
            {
                "specialist": str(spec_classes[int(i)]),
                "probability": round(float(spec_probs[int(i)]), 4)
                if confidence_justified
                else None,
            }
            for i in spec_order[:3]
        ],
        "baseline_comparison_specialist": baseline_pred,
        "confidence_justified": confidence_justified,
        "confidence_score": round(top_prob, 4) if confidence_justified else None,
        "confidence_reason": (
            f"Statistically justified: {len(matched)} symptoms matched, calibrated probability {top_prob:.2%}, margin {margin:.2%}."
            if confidence_justified
            else " ".join(reasons)
        ),
        "top_conditions": top_conditions if confidence_justified else [
            {"condition": c["condition"], "probability": None} for c in top_conditions
        ],
        "red_flags": active_red_flags,
        "urgent_notice": urgent_notice,
        "emergency_escalation": bool(urgent_notice),
        "duration_noted": duration,
        "severity_noted": severity,
        "disclaimer": (
            "ML pre-consultation triage output only — NOT a medical diagnosis. "
            "Always consult a licensed physician."
        ),
    }
