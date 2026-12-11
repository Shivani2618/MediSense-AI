"""Dataset loading, validation, cleaning, and leakage-free preparation for MediSense AI."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, List, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CONDITION_NORMALIZATION: Dict[str, str] = {
    "(vertigo) Paroymsal Positional Vertigo": "Paroxysmal Positional Vertigo",
    "Dimorphic hemmorhoids(piles)": "Hemorrhoids",
    "Osteoarthristis": "Osteoarthritis",
    "Peptic ulcer diseae": "Peptic Ulcer Disease",
    "hepatitis A": "Hepatitis A",
    "Chicken pox": "Chickenpox",
    "Heart attack": "Acute Cardiac Event (Heart Attack)",
    "Paralysis (brain hemorrhage)": "Stroke / Intracranial Hemorrhage",
    "AIDS": "HIV / AIDS",
}

CONDITION_TO_SPECIALIST: Dict[str, str] = {
    # General Physician / Infectious & Systemic
    "Allergy": "General Physician",
    "Chickenpox": "General Physician",
    "Common Cold": "General Physician",
    "Dengue": "General Physician",
    "Drug Reaction": "General Physician",
    "HIV / AIDS": "General Physician",
    "Malaria": "General Physician",
    "Typhoid": "General Physician",
    "Urinary tract infection": "General Physician",
    # Dermatologist
    "Acne": "Dermatologist",
    "Fungal infection": "Dermatologist",
    "Impetigo": "Dermatologist",
    "Psoriasis": "Dermatologist",
    # Gastroenterologist & Hepatologist
    "Alcoholic hepatitis": "Gastroenterologist",
    "Chronic cholestasis": "Gastroenterologist",
    "GERD": "Gastroenterologist",
    "Gastroenteritis": "Gastroenterologist",
    "Hemorrhoids": "Gastroenterologist",
    "Hepatitis A": "Gastroenterologist",
    "Hepatitis B": "Gastroenterologist",
    "Hepatitis C": "Gastroenterologist",
    "Hepatitis D": "Gastroenterologist",
    "Hepatitis E": "Gastroenterologist",
    "Jaundice": "Gastroenterologist",
    "Peptic Ulcer Disease": "Gastroenterologist",
    # Pulmonologist
    "Bronchial Asthma": "Pulmonologist",
    "Pneumonia": "Pulmonologist",
    "Tuberculosis": "Pulmonologist",
    # Cardiologist
    "Acute Cardiac Event (Heart Attack)": "Cardiologist",
    "Hypertension": "Cardiologist",
    "Varicose veins": "Cardiologist",
    # Neurologist & ENT
    "Migraine": "Neurologist",
    "Paroxysmal Positional Vertigo": "Neurologist",
    "Stroke / Intracranial Hemorrhage": "Neurologist",
    # Orthopedist
    "Arthritis": "Orthopedist",
    "Cervical spondylosis": "Orthopedist",
    "Osteoarthritis": "Orthopedist",
    # Endocrinologist
    "Diabetes": "Endocrinologist",
    "Hyperthyroidism": "Endocrinologist",
    "Hypoglycemia": "Endocrinologist",
    "Hypothyroidism": "Endocrinologist",
}

SYSTEM_SYMPTOM_GROUPS: Dict[str, List[str]] = {
    "respiratory": [
        "cough",
        "continuous_sneezing",
        "breathlessness",
        "phlegm",
        "throat_irritation",
        "sinus_pressure",
        "runny_nose",
        "congestion",
        "mucoid_sputum",
        "rusty_sputum",
        "blood_in_sputum",
        "loss_of_smell",
        "patches_in_throat",
    ],
    "cardio": [
        "chest_pain",
        "fast_heart_rate",
        "palpitations",
        "swollen_legs",
        "swollen_blood_vessels",
        "prominent_veins_on_calf",
        "cold_hands_and_feets",
    ],
    "gastrointestinal": [
        "stomach_pain",
        "acidity",
        "ulcers_on_tongue",
        "vomiting",
        "indigestion",
        "nausea",
        "loss_of_appetite",
        "constipation",
        "abdominal_pain",
        "diarrhoea",
        "yellowish_skin",
        "yellowing_of_eyes",
        "swelling_of_stomach",
        "pain_during_bowel_movements",
        "pain_in_anal_region",
        "bloody_stool",
        "irritation_in_anus",
        "passage_of_gases",
        "internal_itching",
        "belly_pain",
        "stomach_bleeding",
        "distention_of_abdomen",
        "acute_liver_failure",
    ],
    "neurological": [
        "headache",
        "dizziness",
        "blurred_and_distorted_vision",
        "weakness_in_limbs",
        "slurred_speech",
        "spinning_movements",
        "loss_of_balance",
        "unsteadiness",
        "weakness_of_one_body_side",
        "altered_sensorium",
        "lack_of_concentration",
        "visual_disturbances",
        "coma",
        "anxiety",
        "mood_swings",
        "depression",
        "irritability",
    ],
    "dermatological": [
        "itching",
        "skin_rash",
        "nodal_skin_eruptions",
        "red_spots_over_body",
        "dischromic_patches",
        "pus_filled_pimples",
        "blackheads",
        "scurring",
        "skin_peeling",
        "silver_like_dusting",
        "small_dents_in_nails",
        "inflammatory_nails",
        "blister",
        "red_sore_around_nose",
        "yellow_crust_ooze",
        "bruising",
    ],
    "musculoskeletal": [
        "joint_pain",
        "muscle_wasting",
        "back_pain",
        "neck_pain",
        "cramps",
        "knee_pain",
        "hip_joint_pain",
        "muscle_weakness",
        "stiff_neck",
        "swelling_joints",
        "movement_stiffness",
        "muscle_pain",
        "painful_walking",
    ],
    "uro_endocrine": [
        "burning_micturition",
        "spotting_urination",
        "dark_urine",
        "yellow_urine",
        "bladder_discomfort",
        "foul_smell_of_urine",
        "continuous_feel_of_urine",
        "weight_gain",
        "weight_loss",
        "irregular_sugar_level",
        "obesity",
        "puffy_face_and_eyes",
        "enlarged_thyroid",
        "brittle_nails",
        "swollen_extremeties",
        "excessive_hunger",
        "abnormal_menstruation",
        "increased_appetite",
        "polyuria",
    ],
    "systemic": [
        "shivering",
        "chills",
        "fatigue",
        "restlessness",
        "lethargy",
        "high_fever",
        "sunken_eyes",
        "sweating",
        "dehydration",
        "pain_behind_the_eyes",
        "mild_fever",
        "fluid_overload",
        "swelled_lymph_nodes",
        "malaise",
        "redness_of_eyes",
        "watering_from_eyes",
        "toxic_look_(typhos)",
        "drying_and_tingling_lips",
    ],
}


def _clean_column_name(col: str) -> str:
    cleaned = col.strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned


def load_and_clean_dataset(
    raw_dir: Path = RAW_DIR,
) -> Tuple[pd.DataFrame, List[str], Dict[str, object]]:
    """Load Training.csv + Testing.csv, validate schema, clean, and deduplicate."""
    train_path = raw_dir / "Training.csv"
    test_path = raw_dir / "Testing.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Dataset files missing in {raw_dir}. Expected Training.csv and Testing.csv."
        )

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Drop unnamed trailing CSV artifact columns
    df_train = df_train.loc[:, ~df_train.columns.str.contains(r"^Unnamed", case=False)]
    df_test = df_test.loc[:, ~df_test.columns.str.contains(r"^Unnamed", case=False)]

    raw_combined = pd.concat([df_train, df_test], ignore_index=True)
    raw_row_count = len(raw_combined)

    # Clean column names
    raw_combined.columns = [_clean_column_name(c) for c in raw_combined.columns]

    # Merge fluid_overload (all zeros) and fluid_overload.1 (active signal)
    if "fluid_overload.1" in raw_combined.columns:
        fo_main = pd.to_numeric(raw_combined.get("fluid_overload", 0), errors="coerce").fillna(0)
        fo_dup = pd.to_numeric(raw_combined["fluid_overload.1"], errors="coerce").fillna(0)
        raw_combined["fluid_overload"] = ((fo_main > 0) | (fo_dup > 0)).astype(int)
        raw_combined = raw_combined.drop(columns=["fluid_overload.1"])

    if "prognosis" not in raw_combined.columns:
        raise ValueError("Expected target column 'prognosis' not found.")

    symptom_cols = [c for c in raw_combined.columns if c != "prognosis"]

    # Validate & coerce missing values in symptom columns
    missing_before = int(raw_combined[symptom_cols].isna().sum().sum())
    for col in symptom_cols:
        raw_combined[col] = (
            pd.to_numeric(raw_combined[col], errors="coerce")
            .fillna(0)
            .clip(0, 1)
            .astype(int)
        )

    # Clean and normalize prognosis labels
    raw_combined["prognosis"] = (
        raw_combined["prognosis"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .replace(CONDITION_NORMALIZATION)
    )

    # Remove rows with zero symptoms if any
    zero_symptom_rows = int((raw_combined[symptom_cols].sum(axis=1) == 0).sum())
    raw_combined = raw_combined[raw_combined[symptom_cols].sum(axis=1) > 0].copy()

    # CRITICAL LEAKAGE PREVENTION: deduplicate exact symptom+prognosis profiles
    before_dedup = len(raw_combined)
    dedup_df = raw_combined.drop_duplicates(subset=symptom_cols + ["prognosis"]).reset_index(
        drop=True
    )
    duplicates_removed = before_dedup - len(dedup_df)

    # Also check if any identical symptom vector maps to multiple conditions
    conflicting_vectors = int(
        dedup_df.groupby(symptom_cols)["prognosis"].nunique().gt(1).sum()
    )

    # Map condition -> clinical specialist
    unmapped = set(dedup_df["prognosis"].unique()) - set(CONDITION_TO_SPECIALIST.keys())
    if unmapped:
        raise ValueError(f"Unmapped conditions found: {sorted(unmapped)}")

    dedup_df["specialist"] = dedup_df["prognosis"].map(CONDITION_TO_SPECIALIST)

    stats = {
        "raw_total_rows": raw_row_count,
        "missing_symptom_values_imputed": missing_before,
        "zero_symptom_rows_dropped": zero_symptom_rows,
        "exact_duplicates_removed": duplicates_removed,
        "unique_profiles_retained": len(dedup_df),
        "num_symptom_features": len(symptom_cols),
        "num_conditions": int(dedup_df["prognosis"].nunique()),
        "num_specialists": int(dedup_df["specialist"].nunique()),
        "conflicting_identical_symptom_vectors": conflicting_vectors,
        "specialist_distribution": dedup_df["specialist"].value_counts().to_dict(),
    }

    return dedup_df, symptom_cols, stats


def engineer_features(df: pd.DataFrame, symptom_cols: List[str]) -> pd.DataFrame:
    """Create domain-engineered symptom features without leaking target labels."""
    feat = df[symptom_cols].astype(float).copy()
    total_active = feat.sum(axis=1).clip(lower=1.0)
    feat["eng_symptom_count"] = feat[symptom_cols].sum(axis=1)

    for group_name, cols in SYSTEM_SYMPTOM_GROUPS.items():
        valid_cols = [c for c in cols if c in feat.columns]
        grp_sum = feat[valid_cols].sum(axis=1) if valid_cols else 0.0
        feat[f"eng_count_{group_name}"] = grp_sum
        feat[f"eng_ratio_{group_name}"] = grp_sum / total_active

    return feat


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df, symptom_cols, stats = load_and_clean_dataset()

    out_csv = PROCESSED_DIR / "clean_symptom_dataset.csv"
    out_meta = PROCESSED_DIR / "dataset_stats.json"
    clean_df.to_csv(out_csv, index=False)
    out_meta.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("Saved cleaned dataset to:", out_csv)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
