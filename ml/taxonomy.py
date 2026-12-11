"""Version-controlled Expanded Specialist Department Taxonomy for MediSense AI (Phase 2 Candidate).

Strictly separates the frozen 8-department v1.1.0 production ontology from the candidate
19+2 specialist ontology evaluated for the Kaggle dataset. Emergency / Urgent Care is
maintained solely as an out-of-band safety escalation mechanism and is NEVER a classifier class.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

TAXONOMY_VERSION = "2.0.0-candidate"

PRODUCTION_SPECIALISTS_V1: Tuple[str, ...] = (
    "Cardiologist",
    "Dermatologist",
    "Endocrinologist",
    "Gastroenterologist",
    "General Physician",
    "Neurologist",
    "Orthopedist",
    "Pulmonologist",
)

EXPANDED_CLINICAL_DEPARTMENTS_V2: Tuple[str, ...] = (
    "ENT Specialist",
    "Ophthalmologist",
    "Urologist",
    "Gynecologist / Obstetrician",
    "Psychiatrist",
    "Dentist",
    "Nephrologist",
    "Hematologist",
    "Oncologist",
    "Rheumatologist",
    "Infectious Disease Specialist",
)

REVIEW_FALLBACK_SPECIALTIES: Tuple[str, ...] = (
    "General/Internal Medicine Review",
    "Unmapped / Clinical Review Required",
)

# All valid values that may appear in disease_specialist_mapping.csv
VALID_SPECIALTIES_V2: Tuple[str, ...] = (
    PRODUCTION_SPECIALISTS_V1
    + EXPANDED_CLINICAL_DEPARTMENTS_V2
    + REVIEW_FALLBACK_SPECIALTIES
)

# Candidate classifier target classes exclude 'Unmapped / Clinical Review Required'
# (unmapped conditions are tracked in metadata and excluded or isolated cleanly during evaluation).
CANDIDATE_PREDICTABLE_SPECIALTIES: Tuple[str, ...] = (
    PRODUCTION_SPECIALISTS_V1
    + EXPANDED_CLINICAL_DEPARTMENTS_V2
    + ("General/Internal Medicine Review",)
)

# Safety escalation mechanism — NEVER exposed as an ML prediction label
EMERGENCY_ESCALATION_PROTOCOL: Dict[str, str] = {
    "label": "Emergency / Urgent Care Escalation",
    "role": "non_predictive_safety_layer",
    "notice": (
        "Potential acute emergency or life-threatening signs detected. "
        "Do not wait for specialist scheduling; contact emergency services (112 / 108) or go to the nearest ER."
    ),
}

MAPPING_STATUSES: Tuple[str, ...] = (
    "PENDING_REVIEW",
    "PROPOSED",
    "REVIEWED",
    "UNMAPPED",
    "NEEDS_CLINICAL_REVIEW",
)

REVIEWER_STATUSES: Tuple[str, ...] = (
    "PENDING_REVIEW",
    "APPROVED",
    "REJECTED",
    "NEEDS_CLINICAL_REVIEW",
)

# Organ-system metadata describing domain scope (used for auditability & review UI)
SPECIALTY_DESCRIPTIONS: Dict[str, str] = {
    "Cardiologist": "Heart, coronary, vascular rhythm, hypertension, peripheral vascular disorders",
    "Dermatologist": "Skin, hair, nail, superficial cutaneous infections, and inflammatory dermatoses",
    "Endocrinologist": "Diabetes, thyroid, parathyroid, adrenal, pituitary, and metabolic disorders",
    "Gastroenterologist": "Esophagus, stomach, intestines, liver, gallbladder, pancreas, anorectal non-surgical GI",
    "General Physician": "Undifferentiated adult primary care, common viral syndromes, mild systemic illnesses",
    "Neurologist": "Brain, spinal cord, peripheral nerves, headaches, seizures, movement and cerebrovascular disorders",
    "Orthopedist": "Bones, joints, spine degeneration, sprains, tendon/ligament and mechanical musculoskeletal care",
    "Pulmonologist": "Lower respiratory tract, bronchi, lungs, pleura, asthma, COPD, pneumonia, pulmonary infections",
    "ENT Specialist": "Ear, nose, sinuses, pharynx, larynx, vestibular balance disorders, tonsil/salivary disorders",
    "Ophthalmologist": "Eye, eyelids, cornea, retina, glaucoma, vision loss, ocular infections",
    "Urologist": "Urinary tract stones, bladder, prostate, male genitourinary, surgical urological disorders",
    "Gynecologist / Obstetrician": "Female reproductive tract, menstruation, pelvic disorders, pregnancy & obstetric conditions",
    "Psychiatrist": "Mood, anxiety, psychotic, neurodevelopmental, substance use, eating and sleep behavioral disorders",
    "Dentist": "Teeth, gingiva, oral cavity infections, jaw/temporomandibular dental conditions",
    "Nephrologist": "Intrinsic kidney parenchyma, glomerulonephritis, chronic/acute kidney failure, electrolyte nephrology",
    "Hematologist": "Anemias, coagulation/bleeding disorders, hemoglobinopathies, non-solid blood disorders",
    "Oncologist": "Benign/malignant neoplasms and solid or hematologic cancers requiring oncology workup",
    "Rheumatologist": "Autoimmune connective tissue diseases, systemic vasculitis, inflammatory polyarthritis",
    "Infectious Disease Specialist": "Systemic/tropical/vector-borne, STI, mycobacterial, fungal, parasitic, viral infections",
    "General/Internal Medicine Review": "Multi-organ systemic disorders, drug reactions, toxicities, or cross-specialty internal medicine workup",
    "Unmapped / Clinical Review Required": "Acute trauma, surgical emergencies, congenital anomalies, or ambiguous multi-specialty conditions awaiting clinician review",
}


def validate_specialty(name: str, allow_unmapped: bool = True) -> bool:
    """Return True if specialty name belongs to the versioned Phase 2 taxonomy."""
    cleaned = (name or "").strip()
    if not cleaned:
        return False
    allowed = VALID_SPECIALTIES_V2 if allow_unmapped else CANDIDATE_PREDICTABLE_SPECIALTIES
    return cleaned in allowed


def is_emergency_label_disallowed(name: str) -> bool:
    """Confirm Emergency/Urgent Care is rejected from ordinary specialty prediction labels."""
    low = (name or "").strip().lower()
    return "emergency" in low or "urgent care" in low


def get_taxonomy_metadata() -> Dict[str, object]:
    return {
        "taxonomy_version": TAXONOMY_VERSION,
        "production_specialists_v1": list(PRODUCTION_SPECIALISTS_V1),
        "expanded_clinical_departments_v2": list(EXPANDED_CLINICAL_DEPARTMENTS_V2),
        "review_fallback_specialties": list(REVIEW_FALLBACK_SPECIALTIES),
        "all_valid_specialties": list(VALID_SPECIALTIES_V2),
        "emergency_protocol": dict(EMERGENCY_ESCALATION_PROTOCOL),
        "mapping_statuses": list(MAPPING_STATUSES),
        "reviewer_statuses": list(REVIEWER_STATUSES),
    }
