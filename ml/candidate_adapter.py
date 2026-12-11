"""Non-promoting Phase 2 Integration Adapter for Future Candidate Model Evaluation.

IMPORTANT:
- The active application ALWAYS uses production ml/predict.py (RandomForest_Balanced_200 v1.1.0).
- This module is NOT wired into active Flask/Streamlit user routing and does NOT promote v2.
- All outputs from unapproved disease/specialty mappings carry explicit PENDING_REVIEW
  and non-diagnostic disclaimers.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from ml.kaggle_normalize import normalize_kaggle_text_inputs
from ml.mapping_review import MAPPING_CSV_PATH, load_disease_mappings
from ml.predict import RED_FLAG_SYMPTOMS, normalize_symptom_inputs, predict_triage
from ml.taxonomy import EMERGENCY_ESCALATION_PROTOCOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "candidates" / "triage_pipeline_v2_candidate.joblib"
CANDIDATE_V2_2_MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "candidates" / "triage_pipeline_v2_2_candidate.joblib"


@lru_cache(maxsize=4)
def load_candidate_bundle(candidate_path: Path = CANDIDATE_MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load a staged candidate bundle (v2.0 or v2.2) if trained; NEVER promotes it to production."""
    resolved = Path(candidate_path)
    if not resolved.exists():
        return None
    bundle = joblib.load(resolved)
    if bundle.get("is_production"):
        bundle["is_production"] = False
    bundle["promoted"] = False
    return bundle


def _check_emergency_red_flags(raw_symptoms: List[str], severity: Optional[int]) -> Optional[str]:
    joined = " | ".join(str(s).lower() for s in raw_symptoms)
    direct_dbmi_flags, _ = normalize_symptom_inputs(raw_symptoms, sorted(RED_FLAG_SYMPTOMS))

    has_chest = "chest pain" in joined or "chest_pain" in direct_dbmi_flags
    has_breath = (
        "shortness of breath" in joined
        or "difficulty breathing" in joined
        or "breathlessness" in direct_dbmi_flags
    )
    has_sweat = "sweat" in joined
    has_neuro_red = (
        any(f in direct_dbmi_flags for f in ("weakness_of_one_body_side", "slurred_speech", "altered_sensorium", "coma"))
        or "slurring words" in joined
        or "focal weakness" in joined
        or "hemoptysis" in joined
        or "vomiting blood" in joined
    )

    if has_chest and (has_breath or has_sweat):
        return EMERGENCY_ESCALATION_PROTOCOL["notice"]
    if has_neuro_red:
        return (
            "URGENT SAFETY NOTICE: Potential neurological or acute bleeding red-flag symptoms reported. "
            + EMERGENCY_ESCALATION_PROTOCOL["notice"]
        )
    if severity is not None and int(severity) >= 8:
        return (
            "High symptom severity (8+/10) reported. Seek prompt in-person medical evaluation or emergency care if worsening."
        )
    return None


def predict_candidate_triage(
    symptoms: List[str],
    severity: Optional[int] = None,
    duration: Optional[str] = None,
    candidate_path: Path = CANDIDATE_MODEL_PATH,
    mapping_csv: Path = MAPPING_CSV_PATH,
) -> Dict[str, Any]:
    """Run staged v2 candidate inference in shadow/evaluation mode without touching production."""
    urgent_notice = _check_emergency_red_flags(symptoms, severity)
    bundle = load_candidate_bundle(candidate_path)
    if bundle is None:
        return {
            "status": "unavailable",
            "is_production": False,
            "promoted": False,
            "urgent_notice": urgent_notice,
            "message": "Candidate v2 bundle not found. Production v1.1.0 remains active.",
        }

    active_cols: List[str] = bundle["active_symptom_cols"]
    matched, unrecognized = normalize_kaggle_text_inputs(symptoms, active_cols)

    if not matched:
        return {
            "status": "insufficient_input",
            "is_production": False,
            "promoted": False,
            "candidate_version": bundle["candidate_version"],
            "taxonomy_version": bundle["taxonomy_version"],
            "matched_symptoms": [],
            "unrecognized_symptoms": unrecognized,
            "recommended_specialty": "Unmapped / Clinical Review Required",
            "confidence_justified": False,
            "confidence_score": None,
            "confidence_reason": "No recognized Kaggle symptoms supplied.",
            "urgent_notice": urgent_notice,
            "mapping_governance_notice": "Candidate v2 is NOT approved for production clinical use.",
            "disclaimer": "Staged Phase 2 candidate output only — NOT promoted and NOT a medical diagnosis.",
        }

    row = {col: (1 if col in matched else 0) for col in active_cols}
    X_in = pd.DataFrame([row], columns=active_cols)

    spec_model = bundle["specialist_model"]
    spec_probs = spec_model.predict_proba(X_in)[0]
    spec_classes = list(spec_model.classes_)
    order = np.argsort(spec_probs)[::-1]
    top_spec = str(spec_classes[int(order[0])])
    top_p = float(spec_probs[int(order[0])])
    second_p = float(spec_probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = top_p - second_p

    policy = bundle["confidence_policy"]
    reasons: List[str] = []
    if len(matched) < policy["min_recognized_symptoms"]:
        reasons.append(f"Fewer than {policy['min_recognized_symptoms']} recognized symptoms provided.")
    if top_p < policy["min_top_probability"]:
        reasons.append(f"Top probability ({top_p:.2f}) below calibrated gate ({policy['min_top_probability']:.2f}).")
    if margin < policy["min_top2_margin"]:
        reasons.append(f"Small separation between top two specialties (margin {margin:.2f} < {policy['min_top2_margin']:.2f}).")

    confidence_justified = len(reasons) == 0

    abstention_label = str(bundle.get("abstention_label", "General/Internal Medicine Review"))
    consolidation_map = bundle.get("consolidation_map") or {}
    absorbed_sources = [k for k, v in consolidation_map.items() if isinstance(v, str) and v == top_spec]
    # Note: multi-target consolidations map to organ secondary or General Physician; check suffix rule matches too
    for k, v in consolidation_map.items():
        if isinstance(v, str) and top_spec in v and k not in absorbed_sources:
            absorbed_sources.append(k)

    # Check governance approval coverage for predicted specialty
    approved_count = 0
    total_spec_count = 0
    if mapping_csv.exists():
        mrows = load_disease_mappings(mapping_csv)
        matching_specs = {top_spec, *absorbed_sources}
        spec_rows = [r for r in mrows if r.get("proposed_primary_specialty") in matching_specs]
        total_spec_count = len(spec_rows)
        approved_count = sum(1 for r in spec_rows if r.get("reviewer_status") == "APPROVED")

    # Adequate-support curated disease-level Top-3 candidates (advisory pattern signal only)
    dis_model = bundle.get("disease_subset_model")
    top_diseases: List[Dict[str, Any]] = []
    if dis_model is not None:
        d_probs = dis_model.predict_proba(X_in)[0]
        d_classes = list(dis_model.classes_)
        d_ord = np.argsort(d_probs)[::-1][:3]
        top_diseases = [
            {
                "disease": str(d_classes[int(idx)]),
                "probability": round(float(d_probs[int(idx)]), 4) if confidence_justified else None,
            }
            for idx in d_ord
        ]

    recommended = top_spec if confidence_justified else abstention_label
    advisory_note = None
    if not confidence_justified:
        advisory_note = (
            f"Abstained from narrow specialty routing into non-predictive '{abstention_label}' "
            "due to calibrated uncertainty gate."
        )
    elif absorbed_sources:
        advisory_note = (
            f"Consolidated clinic '{top_spec}' may include systemic presentations tagged for "
            f"advisory subspecialty consideration ({', '.join(sorted(absorbed_sources))})."
        )

    return {
        "status": "success",
        "is_production": False,
        "promoted": False,
        "candidate_version": bundle["candidate_version"],
        "taxonomy_version": bundle["taxonomy_version"],
        "matched_symptoms": matched,
        "unrecognized_symptoms": unrecognized,
        "recommended_specialty": recommended,
        "raw_top_specialty": top_spec,
        "abstention_triggered": not confidence_justified,
        "advisory_consolidation_note": advisory_note,
        "top_3_specialties": [
            {
                "specialty": str(spec_classes[int(i)]),
                "probability": round(float(spec_probs[int(i)]), 4) if confidence_justified else None,
            }
            for i in order[:3]
        ],
        "top_disease_patterns_subset": top_diseases,
        "confidence_justified": confidence_justified,
        "confidence_score": round(top_p, 4) if confidence_justified else None,
        "confidence_reason": (
            f"Candidate confidence justified ({len(matched)} symptoms, prob={top_p:.2%}, margin={margin:.2%})."
            if confidence_justified
            else " ".join(reasons)
        ),
        "urgent_notice": urgent_notice,
        "mapping_governance_status": (
            f"{approved_count}/{total_spec_count} disease mappings approved by reviewer"
            if approved_count > 0
            else f"UNVERIFIED PROPOSAL (0/{total_spec_count} mappings clinically approved yet)"
        ),
        "disclaimer": (
            "Candidate Phase 2 shadow prediction only — NOT active production guidance, "
            "NOT clinically validated, and NOT a medical diagnosis."
        ),
    }


def predict_v2_2_candidate_triage(
    symptoms: List[str],
    severity: Optional[int] = None,
    duration: Optional[str] = None,
    candidate_path: Path = CANDIDATE_V2_2_MODEL_PATH,
    mapping_csv: Path = MAPPING_CSV_PATH,
) -> Dict[str, Any]:
    """Run staged Phase 2.2 consolidated + calibrated candidate inference in shadow mode only."""
    return predict_candidate_triage(
        symptoms=symptoms,
        severity=severity,
        duration=duration,
        candidate_path=candidate_path,
        mapping_csv=mapping_csv,
    )


def compare_production_vs_candidate(
    symptoms: List[str],
    severity: Optional[int] = None,
    duration: Optional[str] = None,
) -> Dict[str, Any]:
    """Side-by-side non-destructive comparison between active v1.1.0 and staged v2.0/v2.2 candidates."""
    return {
        "production_v1": predict_triage(symptoms, severity=severity, duration=duration),
        "candidate_v2_shadow": predict_candidate_triage(symptoms, severity=severity, duration=duration),
        "candidate_v2_2_shadow": predict_v2_2_candidate_triage(symptoms, severity=severity, duration=duration),
    }
