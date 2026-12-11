"""Leakage-free Kaggle dataset loader, quality auditor, and Objective A/B splitter setup (Phase 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ml.kaggle_normalize import KAGGLE_CSV_PATH, detect_constant_zero_columns
from ml.mapping_review import MAPPING_CSV_PATH, load_disease_mappings
from ml.taxonomy import CANDIDATE_PREDICTABLE_SPECIALTIES

EXCLUSION_UNMAPPED = "Unmapped / Clinical Review Required"


def load_and_audit_kaggle_dataset(
    kaggle_csv: Path = KAGGLE_CSV_PATH,
    mapping_csv: Path = MAPPING_CSV_PATH,
    min_disease_unique_profiles_obj_b: int = 50,
) -> Dict[str, Any]:
    """Load Kaggle CSV (read-only), verify schema/quality stats, drop constant-0 cols, and attach mappings."""
    if not kaggle_csv.exists():
        raise FileNotFoundError(f"Kaggle CSV not found: {kaggle_csv}")

    raw_df = pd.read_csv(kaggle_csv)
    raw_rows, raw_cols = raw_df.shape
    if "diseases" not in raw_df.columns:
        raise ValueError("Expected target column 'diseases' missing in Kaggle CSV.")

    symptom_cols_all = [c for c in raw_df.columns if c != "diseases"]
    missing_total = int(raw_df.isna().sum().sum())
    constant_zero_cols = detect_constant_zero_columns(raw_df, symptom_cols_all)
    active_symptom_cols = [c for c in symptom_cols_all if c not in set(constant_zero_cols)]

    # Verify strict binary values {0, 1} on active cols
    for c in active_symptom_cols:
        vals = set(raw_df[c].dropna().unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Non-binary values found in column {c!r}: {vals}")

    raw_df["diseases"] = raw_df["diseases"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    # Zero-symptom check
    zero_sym_rows = int((raw_df[active_symptom_cols].sum(axis=1) == 0).sum())

    # Exact deduplication BEFORE any split to avoid trivial duplicate leakage
    dedup_df = raw_df.drop_duplicates(subset=["diseases"] + active_symptom_cols).reset_index(drop=True)
    exact_dups_removed = int(raw_rows - len(dedup_df))

    # Drop constant-0 columns from candidate dataframe ONLY (raw file untouched on disk)
    candidate_df = dedup_df[["diseases"] + active_symptom_cols].copy()

    # Contradictory identical symptom-vector check across diseases
    u8 = candidate_df[active_symptom_cols].to_numpy(dtype=np.uint8)
    row_hashes = pd.Series([u8[i].tobytes() for i in range(len(candidate_df))], index=candidate_df.index)
    vec_disease_counts = candidate_df.groupby(row_hashes)["diseases"].nunique()
    contradictory_vector_groups = int((vec_disease_counts > 1).sum())
    contradictory_rows_total = int(
        candidate_df[row_hashes.isin(vec_disease_counts[vec_disease_counts > 1].index)].shape[0]
    )

    # Attach row_vec_hash for downstream leakage checks across splits
    candidate_df["_vec_hash"] = [hash(h) for h in row_hashes]

    # Attach disease -> specialist mapping metadata
    mapping_rows = load_disease_mappings(mapping_csv)
    map_lookup = {r["source_disease_label"]: r for r in mapping_rows}
    unmapped_missing_in_csv = sorted(set(candidate_df["diseases"].unique()) - set(map_lookup.keys()))
    if unmapped_missing_in_csv:
        raise ValueError(
            f"Diseases in Kaggle CSV missing from mapping CSV: {unmapped_missing_in_csv[:5]}"
        )

    candidate_df["proposed_primary_specialty"] = candidate_df["diseases"].map(
        lambda d: map_lookup[d]["proposed_primary_specialty"]
    )
    candidate_df["mapping_status"] = candidate_df["diseases"].map(
        lambda d: map_lookup[d]["mapping_status"]
    )
    candidate_df["reviewer_status"] = candidate_df["diseases"].map(
        lambda d: map_lookup[d]["reviewer_status"]
    )

    # Objective A DataFrame: exclude UNMAPPED / 'Unmapped / Clinical Review Required'
    # Research-only Objective A: proposed mappings are weak labels,
    # not clinically verified ground truth.
    obj_a_df = candidate_df[
        (candidate_df["mapping_status"] == "PROPOSED")
        & (candidate_df["reviewer_status"] == "PENDING_REVIEW")
        & (candidate_df["proposed_primary_specialty"].isin(CANDIDATE_PREDICTABLE_SPECIALTIES))
        & (candidate_df["proposed_primary_specialty"] != EXCLUSION_UNMAPPED)
    ].reset_index(drop=True)

    # Objective B DataFrame: Adequate-support mapped diseases only (>= min_disease_unique_profiles_obj_b unique rows)
    dis_counts_ded = obj_a_df["diseases"].value_counts()
    eligible_diseases = sorted(dis_counts_ded[dis_counts_ded >= min_disease_unique_profiles_obj_b].index.tolist())
    obj_b_df = obj_a_df[obj_a_df["diseases"].isin(eligible_diseases)].reset_index(drop=True)

    vc_raw_dis = raw_df["diseases"].value_counts()
    vc_ded_dis = candidate_df["diseases"].value_counts()

    audit_stats: Dict[str, Any] = {
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "raw_symptom_columns": int(len(symptom_cols_all)),
        "missing_values_total": missing_total,
        "constant_zero_columns_count": len(constant_zero_cols),
        "constant_zero_columns": constant_zero_cols,
        "active_symptom_columns_count": len(active_symptom_cols),
        "regurgitation_columns_kept_separate": [c for c in active_symptom_cols if "regurgitation" in c],
        "zero_symptom_rows": zero_sym_rows,
        "exact_duplicate_rows_removed": exact_dups_removed,
        "unique_disease_symptom_profiles": int(len(candidate_df)),
        "total_unique_diseases": int(candidate_df["diseases"].nunique()),
        "raw_class_imbalance_ratio": round(float(vc_raw_dis.max() / max(int(vc_raw_dis.min()), 1)), 2),
        "dedup_classes_with_single_profile": int((vc_ded_dis == 1).sum()),
        "dedup_classes_lt5_profiles": int((vc_ded_dis < 5).sum()),
        "contradictory_identical_symptom_vector_groups": contradictory_vector_groups,
        "contradictory_rows_involved": contradictory_rows_total,
        "objective_a_mapped_rows": int(len(obj_a_df)),
        "objective_a_unique_diseases": int(obj_a_df["diseases"].nunique()),
        "objective_a_specialties_count": int(obj_a_df["proposed_primary_specialty"].nunique()),
        "objective_a_excluded_unmapped_rows": int(len(candidate_df) - len(obj_a_df)),
        "objective_a_excluded_unmapped_diseases": int(
            candidate_df["diseases"].nunique() - obj_a_df["diseases"].nunique()
        ),
        "objective_b_min_unique_threshold": min_disease_unique_profiles_obj_b,
        "objective_b_eligible_diseases": len(eligible_diseases),
        "objective_b_excluded_diseases": int(candidate_df["diseases"].nunique() - len(eligible_diseases)),
        "objective_b_rows": int(len(obj_b_df)),
    }

    return {
        "audit_stats": audit_stats,
        "active_symptom_cols": active_symptom_cols,
        "candidate_df": candidate_df,
        "obj_a_df": obj_a_df,
        "obj_b_df": obj_b_df,
        "mapping_lookup": map_lookup,
    }
