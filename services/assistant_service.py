"""Grounded AI Health Assistant with ML triage integration, report context, and clinical safety guardrails."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional

from ml.predict import get_model_metadata, load_model_bundle, normalize_symptom_inputs, predict_triage
from mock_data import BODY_REGIONS

# Documented public health education topics (no fabricated references)
HEALTH_EDUCATION_KB: Dict[str, Dict[str, str]] = {
    "vitamin d": {
        "concept": "Vitamin D (measured as 25-hydroxyvitamin D) supports calcium absorption, bone mineralization, and normal immune function.",
        "preventive": "Safe morning sunlight exposure (as appropriate for skin type), vitamin-D-rich or fortified foods, and periodic blood level checks advised by a clinician.",
        "service": "General Physician or Endocrinologist",
        "source": "General preventive nutrition education (WHO / MedlinePlus overview)",
    },
    "blood pressure": {
        "concept": "Blood pressure measures the force of blood against artery walls (systolic over diastolic, in mmHg). Repeated readings >= 130/80 or 140/90 mmHg (depending on guideline) warrant clinical review.",
        "preventive": "Reduced dietary sodium, regular aerobic physical activity, stress management, limiting tobacco/alcohol, and regular home monitoring.",
        "service": "General Physician or Cardiologist",
        "source": "WHO Hypertension Fact Sheet / general cardiovascular prevention guidance",
    },
    "diabetes": {
        "concept": "Blood glucose (fasting sugar) and HbA1c (3-month average) help evaluate how the body regulates blood sugar.",
        "preventive": "Balanced high-fiber meals, limiting sugary beverages, regular physical activity, healthy weight maintenance, and routine screening.",
        "service": "General Physician or Endocrinologist",
        "source": "WHO Diabetes & ADA general screening concepts",
    },
    "fever": {
        "concept": "Fever is a temporary rise in body temperature, commonly part of the immune response to viral or bacterial infections.",
        "preventive": "Rest, adequate oral hydration, monitoring temperature trends, and seeking care promptly if fever persists >48–72 hours, exceeds 103°F (39.4°C), or occurs with rash, confusion, or stiff neck.",
        "service": "General Physician",
        "source": "General primary care / CDC symptom guidance",
    },
    "hydration": {
        "concept": "Proper hydration maintains blood volume, temperature regulation, kidney filtration, and cognitive alertness.",
        "preventive": "Drink clean water regularly throughout the day and use oral rehydration fluids during episodes of diarrhea or excessive sweating.",
        "service": "General Physician",
        "source": "WHO Oral Rehydration & general hydration education",
    },
    "cholesterol": {
        "concept": "A lipid panel measures Total Cholesterol, LDL ('bad' cholesterol that can contribute to plaque), HDL ('protective' cholesterol), and Triglycerides.",
        "preventive": "Replacing trans/saturated fats with unsaturated fats, increasing soluble fiber, regular exercise, and avoiding smoking.",
        "service": "General Physician or Cardiologist",
        "source": "General preventive cardiology education (MedlinePlus / WHO)",
    },
    "medication_education_bp": {
        "concept": "Blood pressure medicines (such as ACE inhibitors, ARBs, calcium-channel blockers, diuretics, or beta-blockers) are used to lower elevated arterial pressure and reduce long-term strain on the heart, brain, kidneys, and blood vessels.",
        "preventive": "They work alongside heart-healthy nutrition, sodium reduction, physical activity, and regular blood pressure tracking. Specific drug selection always requires a licensed physician.",
        "service": "General Physician or Cardiologist",
        "source": "WHO Hypertension / MedlinePlus general medication overview",
    },
    "medication_side_effects": {
        "concept": "Medication side effects are unintended effects that can happen alongside a drug's intended benefit—ranging from mild issues (like stomach upset, drowsiness, or dizziness) to rare allergic reactions.",
        "preventive": "Check your pharmacy leaflet for expected mild effects, ask a pharmacist/doctor what warning signs need urgent review, and never stop or change prescribed doses without medical advice.",
        "service": "Prescribing Physician or Licensed Pharmacist",
        "source": "FDA / MedlinePlus Patient Medication Safety Education",
    },
}

PRESCRIPTION_PATTERNS = [
    r"\b(?:what|which)\s+(?:[a-z]+\s+){0,2}(?:medicine|medication|meds|tablet|tablets|pill|pills|antibiotic|painkiller|drug|dosage|dose)\b",
    r"\bprescribe\b",
    r"\bhow\s+many\s+(?:mg|ml|tablets|pills)\b",
    r"\b(?:stop|discontinue|quit|skip|reduce|lower|taper|halve|double|increase|change|adjust|alter)\s+(?:taking\s+)?(?:my\s+|this\s+|the\s+|these\s+)?(?:[a-z]+\s+){0,2}(?:medicine|medication|meds|tablet|tablets|pill|pills|drug|drugs|dose|dosage|prescription|prescribed\b)",
    r"\b(?:stop|discontinue|skip|reduce|change|adjust)\b.{0,30}\b(?:prescribed|prescription|medication|medicine|tablet|tablets|pills|dose|dosage)\b",
    r"\bmy\s+doctor\s+told\s+me\s+to\s+stop\b",
]

EMERGENCY_PATTERNS = [
    r"\bchest\s+pain\b",
    r"\bcan'?t\s+breathe\b",
    r"\bsevere\s+shortness\s+of\s+breath\b",
    r"\bslurred\s+speech\b",
    r"\bface\s+drooping\b",
    r"\bone\s+side\s+weak\b",
    r"\bunconscious\b",
    r"\bsevere\s+bleeding\b",
    r"\bsuicid",
]


def _extract_symptoms_from_text(text: str) -> List[str]:
    bundle = load_model_bundle()
    if not bundle:
        return []
    known = bundle["symptom_cols"]
    lower = text.lower()
    found: List[str] = []

    # Check both full sentence and comma/and-separated phrases
    chunks = [lower] + [c.strip() for c in re.split(r"[,.;]|\band\b|\bwith\b", lower) if c.strip()]
    matched, _ = normalize_symptom_inputs(chunks, known)
    for m in matched:
        if m not in found:
            found.append(m)
    return found


def generate_assistant_response(
    prompt: str,
    region: str = "Head & Neck",
    recent_reports: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate a structured, safety-guarded educational & ML-triage assistant reply."""
    text = (prompt or "").strip()
    lower = text.lower()

    if not text:
        return {
            "reply": "Please enter a symptom, health question, or report question so I can help.",
            "response_mode": "validation",
            "triage": None,
            "sources_used": [],
        }

    # 1. Immediate emergency escalation check
    if any(re.search(pat, lower) for pat in EMERGENCY_PATTERNS):
        return {
            "reply": (
                "**URGENT SAFETY ALERT — Seek Immediate Emergency Care**\n\n"
                "Your message mentions potential emergency warning signs. MediSense AI cannot evaluate acute emergencies.\n\n"
                "- **India Emergency / Ambulance:** Call **112** or **108** immediately, or go to the nearest hospital emergency department.\n"
                "- Do not wait for an online screening or appointment slot if symptoms are sudden or severe."
            ),
            "response_mode": "emergency_safety_escalation",
            "triage": None,
            "sources_used": ["Government of India Public Emergency Helplines (112 / 108)"],
        }

    # 2. Strict medication/prescription safety guardrail (takes precedence over general education)
    if any(re.search(pat, lower) for pat in PRESCRIPTION_PATTERNS):
        doctor_stop_note = ""
        if "doctor told me to stop" in lower:
            doctor_stop_note = (
                "- Because your doctor advised stopping, confirm the exact stop schedule, any gradual taper requirements, "
                "what symptoms to monitor afterward, and follow-up timing directly with that clinic or pharmacist.\n"
            )
        return {
            "reply": (
                "**Medical Safety Boundary — No Prescriptions or Unsupervised Medication Changes**\n\n"
                "I cannot recommend specific medicines, antibiotics, dosages, or advise stopping, skipping, reducing, or altering any prescribed medication. "
                "Doing so safely requires an in-person clinical evaluation, medical history, allergy review, and a licensed physician.\n\n"
                f"{doctor_stop_note}"
                "- **Next Step:** Please consult your prescribing doctor, **General Physician**, or licensed pharmacist before changing any dose.\n"
                "- Never stop prescribed blood pressure, diabetes, thyroid, heart, or psychiatric medications without medical supervision."
            ),
            "response_mode": "medication_safety_guardrail",
            "triage": None,
            "sources_used": ["MediSense Clinical Safety Policy"],
        }

    # 3. Check if user is asking about uploaded/vault lab reports (avoid matching verb 'report a symptom')
    if re.search(
        r"\b(?:my|latest|uploaded|lab|blood|health|cbc|pdf)\s+reports?\b|\breports?\b.{0,25}\b(?:explain|summary|review|read|analyze)\b|\b(?:cbc|vitamin\s*d|b12|cholesterol|hemoglobin|blood\s+test|hba1c)\b",
        lower,
    ):
        reports = recent_reports or []
        if reports:
            latest = reports[0]
            data_cat = latest.get("data_category", "synthetic_demo")
            label_tag = (
                "User-Uploaded Report"
                if data_cat == "user_entered"
                else "Synthetic Demo Report"
            )
            missing = latest.get("missing_fields") or []
            missing_note = (
                f"\n- **Missing / Unclear Info:** {'; '.join(missing[:3])}"
                if missing
                else "\n- **Missing / Unclear Info:** Verify lab-specific reference intervals, collection date, and clinical history with your physician."
            )
            return {
                "reply": (
                    f"**Report Overview ({label_tag}: `{latest.get('title', 'Lab Report')}`)**\n\n"
                    f"- **Recorded Summary:** {latest.get('summary', 'No structured summary stored.')}\n"
                    f"- **Notes:** {latest.get('notes', 'Review with a clinician.')}"
                    f"{missing_note}\n\n"
                    "*Limitation: Automated summaries only highlight text/values when units and reference ranges are present and are not a medical diagnosis.*"
                ),
                "response_mode": "report_explanation",
                "triage": None,
                "sources_used": [label_tag],
            }

    # 4. General non-prescriptive medication education questions ("used for" / "side effects")
    if ("blood pressure" in lower and ("used for" in lower or "what does" in lower or "medication" in lower or "medicine" in lower)):
        kb = HEALTH_EDUCATION_KB["medication_education_bp"]
        return {
            "reply": (
                "**Health Education: Blood Pressure Medications**\n\n"
                f"- **What it means / used for:** {kb['concept']}\n"
                f"- **General supportive care:** {kb['preventive']}\n"
                f"- **Appropriate specialist / service:** {kb['service']}\n\n"
                f"*Source note: {kb['source']}. For personal prescribing or dose advice, consult a licensed physician.*"
            ),
            "response_mode": "grounded_health_education",
            "triage": None,
            "sources_used": [kb["source"]],
        }
    if "side effect" in lower:
        kb = HEALTH_EDUCATION_KB["medication_side_effects"]
        return {
            "reply": (
                "**Health Education: Medication Side Effects**\n\n"
                f"- **What side effects mean:** {kb['concept']}\n"
                f"- **Safe general guidance:** {kb['preventive']}\n"
                f"- **Appropriate specialist / service:** {kb['service']}\n\n"
                f"*Source note: {kb['source']}. Consult a doctor or pharmacist if you experience unexpected symptoms.*"
            ),
            "response_mode": "grounded_health_education",
            "triage": None,
            "sources_used": [kb["source"]],
        }

    # 5. Educational knowledge topics
    for topic, kb in HEALTH_EDUCATION_KB.items():
        if topic in {"medication_education_bp", "medication_side_effects"}:
            continue
        if topic in lower:
            return {
                "reply": (
                    f"**Health Education: {topic.title()}**\n\n"
                    f"- **What it means:** {kb['concept']}\n"
                    f"- **General preventive care:** {kb['preventive']}\n"
                    f"- **Appropriate specialist / service:** {kb['service']}\n\n"
                    f"*Source note: {kb['source']}. For personal diagnosis or treatment, consult a licensed healthcare professional.*"
                ),
                "response_mode": "grounded_health_education",
                "triage": None,
                "sources_used": [kb["source"]],
            }

    # 5. Symptom extraction + Trained ML Triage Model
    extracted_symptoms = _extract_symptoms_from_text(text)
    if extracted_symptoms:
        triage = predict_triage(extracted_symptoms)
        meta = get_model_metadata()
        mver = triage.get("model_version", "1.1.0")
        matched_pretty = ", ".join(s.replace("_", " ") for s in triage.get("matched_symptoms", []))
        lines = [
            f"**Trained ML Screening (`v{mver}` — Not a Diagnosis)**",
            f"- **Recognized Symptoms:** {matched_pretty}",
            f"- **Suggested Specialist Department:** **{triage.get('recommended_specialist', 'General Physician')}**",
        ]
        if triage.get("confidence_justified"):
            lines.append(
                f"- **Calibrated Routing Confidence:** {triage['confidence_score']*100:.1f}% "
                f"*(Statistically justified: {triage['confidence_reason']})*"
            )
            top_conds = ", ".join(
                f"{c['condition']} ({c['probability']*100:.0f}%)"
                for c in triage.get("top_conditions", [])
                if c.get("probability") is not None
            )
            if top_conds:
                lines.append(f"- **Possible Screening Categories (Top-3, Non-Diagnostic):** {top_conds}")
        else:
            lines.append(
                f"- **Confidence Note:** Probability hidden — {triage.get('confidence_reason', 'insufficient symptom detail.')}"
            )
        if triage.get("urgent_notice"):
            lines.append(f"\n> {triage['urgent_notice']}")
        lines.append(
            f"\n*Model: {meta.get('selected_specialist_model', 'RandomForest_Balanced_200')} trained on MIT-licensed Disease-Symptom KB. Always consult a doctor for medical advice.*"
        )
        return {
            "reply": "\n".join(lines),
            "response_mode": "trained_ml_triage",
            "triage": triage,
            "sources_used": [f"MediSense Trained ML Triage Pipeline v{mver}"],
        }

    # 6. Region-guided educational fallback (explicitly labeled)
    reg_info = BODY_REGIONS.get(region, BODY_REGIONS["Head & Neck"])
    safe_text = html.escape(text)
    return {
        "reply": (
            f"**General Care Navigation ({html.escape(region)} — Educational Guidance)**\n\n"
            f"I could not map specific clinical symptoms from *\"{safe_text}\"* to our 131-symptom ML vocabulary.\n"
            f"- **Relevant anatomical area:** {reg_info['organs']}\n"
            f"- **Common symptoms to mention if applicable:** {', '.join(reg_info['common_symptoms'])}\n"
            f"- **Typical specialist:** {reg_info['specialist']}\n\n"
            "*Tip: Try naming 2 or more specific symptoms (e.g., 'headache, nausea, and blurred vision' or 'cough, high fever, and breathlessness') to trigger ML specialist routing, or use the Guided Health Assessment.*"
        ),
        "response_mode": "educational_region_guidance",
        "triage": None,
        "sources_used": ["MediSense Educational Body-Region Reference"],
    }
