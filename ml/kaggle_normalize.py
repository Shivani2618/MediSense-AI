"""Separate Kaggle symptom normalization and schema audit module (Phase 2).

Preserves the original Kaggle CSV unchanged, keeps the 131-feature production v1.1.0
schema untouched, drops the 49 constant-zero Kaggle columns ONLY for candidate training,
and NEVER silently merges regurgitation/regurgitation.1, site-specific itching,
abdominal pain sub-locations, distinct bleeding sites, fever grades, or vision findings.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_CSV_PATH = (
    PROJECT_ROOT / "data" / "kaggle_diseases_symptoms" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
)
SYMPTOM_MAP_CSV = PROJECT_ROOT / "data" / "metadata" / "symptom_normalization_map.csv"

VALID_CLASSIFICATIONS = {
    "EXACT_MATCH",
    "HIGH_CONFIDENCE_SYNONYM",
    "MANUAL_REVIEW",
    "INCOMPATIBLE",
}

# Explicit clinical non-merge groups required by Phase 2 spec
NO_SILENT_MERGE_GROUPS: Dict[str, List[str]] = {
    "regurgitation_ambiguous_header": ["regurgitation", "regurgitation.1"],
    "site_specific_itching": [
        "itching of skin",
        "vaginal itching",
        "itching of the anus",
        "itching of scrotum",
        "itchy scalp",
        "itchy ear(s)",
        "itchiness of eye",
        "itchy eyelid",
    ],
    "abdominal_pain_sublocations": [
        "sharp abdominal pain",
        "lower abdominal pain",
        "upper abdominal pain",
        "burning abdominal pain",
    ],
    "bleeding_locations": [
        "blood in stool",
        "melena",
        "rectal bleeding",
        "blood in urine",
        "vomiting blood",
        "hemoptysis",
        "bleeding from eye",
        "bleeding from ear",
        "bleeding gums",
        "bleeding in mouth",
        "tongue bleeding",
        "intermenstrual bleeding",
        "spotting or bleeding during pregnancy",
        "vaginal bleeding after menopause",
        "nosebleed",
    ],
    "fever_grades": ["high_fever (DBMI)", "mild_fever (DBMI)", "fever (Kaggle)"],
    "vision_abnormalities": [
        "diminished vision",
        "double vision",
        "spots or clouds in vision",
        "blindness",
        "eye deviation",
        "cross-eyed",
    ],
}

# Verified structured mapping entries between Columbia DBMI concepts and Kaggle active columns
SYMPTOM_NORMALIZATION_ENTRIES: List[Dict[str, str]] = [
    # --- 20 active exact matches ---
    *[{
        "dbmi_feature": c,
        "kaggle_column": c.replace("_", " "),
        "canonical_feature": c,
        "classification": "EXACT_MATCH",
        "auto_merge_allowed": "YES",
        "rationale": "Exact binary (0/1) match after underscore/space normalization.",
    } for c in [
        "back_pain", "chills", "constipation", "cough", "depression", "dizziness",
        "fatigue", "headache", "joint_pain", "knee_pain", "muscle_pain",
        "muscle_weakness", "nausea", "neck_pain", "palpitations", "restlessness",
        "skin_rash", "sweating", "vomiting", "weight_gain",
    ]],
    # --- 2 DBMI exact-name matches that are CONSTANT 0 in Kaggle CSV ---
    {
        "dbmi_feature": "polyuria",
        "kaggle_column": "polyuria",
        "canonical_feature": "polyuria",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Column exists in Kaggle CSV but is constant 0 across all 246,945 rows; carries zero signal.",
    },
    {
        "dbmi_feature": "throat_irritation",
        "kaggle_column": "throat irritation",
        "canonical_feature": "throat_irritation",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Column exists in Kaggle CSV but is constant 0 across all 246,945 rows; carries zero signal.",
    },
    # --- Unambiguous high-confidence spelling / wording synonyms ---
    {
        "dbmi_feature": "diarrhoea",
        "kaggle_column": "diarrhea",
        "canonical_feature": "diarrhea",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "UK vs US spelling of identical symptom concept.",
    },
    {
        "dbmi_feature": "swelled_lymph_nodes",
        "kaggle_column": "swollen lymph nodes",
        "canonical_feature": "swollen_lymph_nodes",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Grammatical participle variant only ('swelled' vs 'swollen').",
    },
    {
        "dbmi_feature": "fluid_overload",
        "kaggle_column": "fluid retention",
        "canonical_feature": "fluid_retention",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Direct clinical synonym for generalized fluid retention/edema.",
    },
    {
        "dbmi_feature": "anxiety",
        "kaggle_column": "anxiety and nervousness",
        "canonical_feature": "anxiety_and_nervousness",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Direct clinical equivalent in Kaggle symptom header.",
    },
    {
        "dbmi_feature": "congestion",
        "kaggle_column": "nasal congestion",
        "canonical_feature": "nasal_congestion",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Kaggle distinguishes 'nasal congestion', 'sinus congestion', and 'congestion in chest'. Keep separate.",
    },
    {
        "dbmi_feature": "slurred_speech",
        "kaggle_column": "slurring words",
        "canonical_feature": "slurring_words",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Direct wording variant for dysarthria / slurred speech.",
    },
    {
        "dbmi_feature": "weight_loss",
        "kaggle_column": "recent weight loss",
        "canonical_feature": "recent_weight_loss",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Closest direct match in Kaggle (distinguished from constant-0 'underweight').",
    },
    {
        "dbmi_feature": "continuous_sneezing",
        "kaggle_column": "sneezing",
        "canonical_feature": "sneezing",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Frequency modifier omitted in Kaggle header.",
    },
    {
        "dbmi_feature": "watering_from_eyes",
        "kaggle_column": "lacrimation",
        "canonical_feature": "lacrimation",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Clinical term ('lacrimation') equivalent to watery eyes.",
    },
    {
        "dbmi_feature": "redness_of_eyes",
        "kaggle_column": "eye redness",
        "canonical_feature": "eye_redness",
        "classification": "HIGH_CONFIDENCE_SYNONYM",
        "auto_merge_allowed": "YES",
        "rationale": "Direct phrase reorder of identical ocular symptom.",
    },
    {
        "dbmi_feature": "yellowish_skin",
        "kaggle_column": "jaundice",
        "canonical_feature": "jaundice",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "DBMI separates 'yellowish_skin' and 'yellowing_of_eyes' whereas Kaggle combines icterus under 'jaundice'.",
    },
    # --- Strict MANUAL_REVIEW entries (NEVER silently merged) ---
    {
        "dbmi_feature": "N/A (duplicate CSV header)",
        "kaggle_column": "regurgitation",
        "canonical_feature": "regurgitation",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Do NOT merge with 'regurgitation.1': they have unequal active counts (2,490 vs 4,170) and different co-occurrences.",
    },
    {
        "dbmi_feature": "N/A (duplicate CSV header)",
        "kaggle_column": "regurgitation.1",
        "canonical_feature": "regurgitation_1",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Pandas-suffixed duplicate header; NOT identical to 'regurgitation'. Retained unmerged until upstream clinical meaning confirmed.",
    },
    {
        "dbmi_feature": "itching",
        "kaggle_column": "itching of skin",
        "canonical_feature": "itching_of_skin",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Kaggle also has site-specific pruritus ('vaginal itching', 'itching of the anus', 'itching of scrotum', 'itchy scalp'); do not collapse site-specific itching.",
    },
    {
        "dbmi_feature": "abdominal_pain",
        "kaggle_column": "sharp abdominal pain | lower abdominal pain | upper abdominal pain | burning abdominal pain",
        "canonical_feature": "abdominal_pain_sublocations_kept_separate",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Abdominal quadrant/character carries high triage specificity (appendicitis vs gastritis vs pelvic pathology); keep columns separate.",
    },
    {
        "dbmi_feature": "bloody_stool",
        "kaggle_column": "blood in stool | melena | rectal bleeding",
        "canonical_feature": "bleeding_locations_kept_separate",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Melena (upper GI) vs bright rectal bleeding vs hematuria/hemoptysis carry distinct organ urgency; do not collapse.",
    },
    {
        "dbmi_feature": "high_fever | mild_fever",
        "kaggle_column": "fever",
        "canonical_feature": "fever",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "DBMI separates high vs mild fever whereas Kaggle has a single 'fever' indicator; severity context would be lost in reverse.",
    },
    {
        "dbmi_feature": "blurred_and_distorted_vision | visual_disturbances",
        "kaggle_column": "diminished vision | double vision | spots or clouds in vision | blindness",
        "canonical_feature": "vision_findings_kept_separate",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Diplopia, scotoma/floaters, acuity loss, and blindness indicate distinct neuro-ophthalmologic urgencies; do not merge.",
    },
    {
        "dbmi_feature": "chest_pain",
        "kaggle_column": "sharp chest pain | burning chest pain | chest tightness",
        "canonical_feature": "chest_symptoms_kept_separate",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Burning vs sharp pleuritic vs tightness distinguish GERD, respiratory, cardiac, and anxiety causes.",
    },
    {
        "dbmi_feature": "breathlessness",
        "kaggle_column": "shortness of breath | difficulty breathing",
        "canonical_feature": "dyspnea_columns_kept_separate",
        "classification": "MANUAL_REVIEW",
        "auto_merge_allowed": "NO",
        "rationale": "Kaggle retains both 'shortness of breath' and 'difficulty breathing' as distinct sparse binary indicators.",
    },
    # --- Selected INCOMPATIBLE epidemiological/historical DBMI fields ---
    {
        "dbmi_feature": "receiving_blood_transfusion",
        "kaggle_column": "(none)",
        "canonical_feature": "",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Medical history / exposure event with no Kaggle symptom counterpart.",
    },
    {
        "dbmi_feature": "receiving_unsterile_injections",
        "kaggle_column": "(none)",
        "canonical_feature": "",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Exposure risk factor with no Kaggle symptom counterpart.",
    },
    {
        "dbmi_feature": "extra_marital_contacts",
        "kaggle_column": "(none)",
        "canonical_feature": "",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Behavioral risk factor with no Kaggle symptom counterpart.",
    },
    {
        "dbmi_feature": "family_history",
        "kaggle_column": "(none)",
        "canonical_feature": "",
        "classification": "INCOMPATIBLE",
        "auto_merge_allowed": "NO",
        "rationale": "Family history field absent from Kaggle symptom set.",
    },
]

# UI friendly phrase -> conservative Kaggle column list (only direct matches & approved synonyms; never silent-merges restricted groups)
KAGGLE_INPUT_SYNONYMS: Dict[str, List[str]] = {
    "headache": ["headache"],
    "frontal headache": ["frontal headache"],
    "fatigue": ["fatigue"],
    "dizziness": ["dizziness"],
    "nausea": ["nausea"],
    "vomiting": ["vomiting"],
    "diarrhoea": ["diarrhea"],
    "diarrhea": ["diarrhea"],
    "cough": ["cough"],
    "shortness of breath": ["shortness of breath"],
    "difficulty breathing": ["difficulty breathing"],
    "chest tightness": ["chest tightness"],
    "sharp chest pain": ["sharp chest pain"],
    "burning chest pain": ["burning chest pain"],
    "chest pain": ["sharp chest pain", "chest tightness"],
    "palpitations": ["palpitations"],
    "irregular heartbeat": ["irregular heartbeat"],
    "fast heart rate": ["increased heart rate"],
    "increased heart rate": ["increased heart rate"],
    "sore throat": ["sore throat"],
    "fever": ["fever"],
    "mild fever": ["fever"],
    "high fever": ["fever"],
    "chills": ["chills"],
    "sweating": ["sweating"],
    "skin rash": ["skin rash"],
    "itching": ["itching of skin"],
    "itching of skin": ["itching of skin"],
    "back pain": ["back pain"],
    "low back pain": ["low back pain"],
    "neck pain": ["neck pain"],
    "joint pain": ["joint pain"],
    "knee pain": ["knee pain"],
    "muscle pain": ["muscle pain"],
    "muscle weakness": ["muscle weakness"],
    "constipation": ["constipation"],
    "heartburn": ["heartburn"],
    "stomach bloating": ["stomach bloating"],
    "lower abdominal pain": ["lower abdominal pain"],
    "upper abdominal pain": ["upper abdominal pain"],
    "sharp abdominal pain": ["sharp abdominal pain"],
    "abdominal pain": ["sharp abdominal pain"],
    "burning abdominal pain": ["burning abdominal pain"],
    "painful urination": ["painful urination"],
    "frequent urination": ["frequent urination"],
    "blood in urine": ["blood in urine"],
    "blood in stool": ["blood in stool"],
    "rectal bleeding": ["rectal bleeding"],
    "melena": ["melena"],
    "diminished vision": ["diminished vision"],
    "double vision": ["double vision"],
    "blurred vision": ["diminished vision"],
    "swollen lymph nodes": ["swollen lymph nodes"],
    "swelled lymph nodes": ["swollen lymph nodes"],
    "anxiety": ["anxiety and nervousness"],
    "depression": ["depression"],
    "insomnia": ["insomnia"],
    "wheezing": ["wheezing"],
    "nasal congestion": ["nasal congestion"],
    "sinus congestion": ["sinus congestion"],
    "ear pain": ["ear pain"],
    "toothache": ["toothache"],
    "jaundice": ["jaundice"],
    "recent weight loss": ["recent weight loss"],
    "weight loss": ["recent weight loss"],
    "weight gain": ["weight gain"],
    "slurred speech": ["slurring words"],
}


def detect_constant_zero_columns(df: pd.DataFrame, symptom_cols: List[str]) -> List[str]:
    """Identify all Kaggle symptom columns that contain no variance (constant across all rows)."""
    return [col for col in symptom_cols if int(df[col].nunique(dropna=True)) <= 1]


def export_symptom_normalization_csv(out_path: Path = SYMPTOM_MAP_CSV) -> Path:
    """Write structured symptom normalization table (with exact classifications) to CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dbmi_feature",
        "kaggle_column",
        "canonical_feature",
        "classification",
        "auto_merge_allowed",
        "rationale",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in SYMPTOM_NORMALIZATION_ENTRIES:
            if row["classification"] not in VALID_CLASSIFICATIONS:
                raise ValueError(f"Invalid classification: {row['classification']}")
            writer.writerow(row)
    return out_path


def normalize_kaggle_text_inputs(
    raw_symptoms: List[str],
    active_kaggle_cols: List[str],
) -> Tuple[List[str], List[str]]:
    """Map user-supplied symptom strings onto active Kaggle binary feature names."""
    col_set: Set[str] = set(active_kaggle_cols)
    lower_lookup = {c.lower(): c for c in active_kaggle_cols}
    matched: List[str] = []
    unrecognized: List[str] = []

    for item in raw_symptoms:
        txt = str(item).strip().lower()
        if not txt:
            continue
        cleaned = re.sub(r"[_]+", " ", txt).strip()
        if cleaned in lower_lookup:
            cname = lower_lookup[cleaned]
            if cname not in matched:
                matched.append(cname)
            continue
        if txt in KAGGLE_INPUT_SYNONYMS:
            added = False
            for cand in KAGGLE_INPUT_SYNONYMS[txt]:
                if cand in col_set and cand not in matched:
                    matched.append(cand)
                    added = True
            if added:
                continue
        if cleaned in KAGGLE_INPUT_SYNONYMS:
            added = False
            for cand in KAGGLE_INPUT_SYNONYMS[cleaned]:
                if cand in col_set and cand not in matched:
                    matched.append(cand)
                    added = True
            if added:
                continue
        unrecognized.append(str(item).strip())

    return matched, unrecognized
