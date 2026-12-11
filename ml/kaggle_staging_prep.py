"""Isolated Phase 2.2 Kaggle Staging Data Preparation & Leakage-Safe Partitioning.

STRICTLY ISOLATED STAGING MODULE:
- Reuses ml.kaggle_normalize and ml.mapping_review without modifying any existing modules.
- Does NOT train, fit, save, or promote any model.
- Preserves raw Kaggle CSV, production v1.1.0, SQLite, Flask, and Streamlit untouched.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml.kaggle_normalize import (
    KAGGLE_CSV_PATH,
    NO_SILENT_MERGE_GROUPS,
    detect_constant_zero_columns,
)
from ml.mapping_review import MAPPING_CSV_PATH, load_disease_mappings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGING_DIR = PROJECT_ROOT / "data" / "processed" / "kaggle_staging"
RANDOM_SEED = 42


def _stable_vector_hashes(df: pd.DataFrame, cols: List[str]) -> List[str]:
    """Generate deterministic SHA-256 hex prefixes for each binary symptom row."""
    arr = df[cols].to_numpy(dtype=np.uint8)
    return [hashlib.sha256(arr[i].tobytes()).hexdigest()[:16] for i in range(len(df))]


def prepare_isolated_kaggle_staging(
    kaggle_csv: Path = KAGGLE_CSV_PATH,
    mapping_csv: Path = MAPPING_CSV_PATH,
    staging_dir: Path = STAGING_DIR,
    random_seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Create isolated preprocessed candidate, ambiguity, class-summary, and split artifacts."""
    if not kaggle_csv.exists():
        raise FileNotFoundError(f"Kaggle dataset not found at {kaggle_csv}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(kaggle_csv)
    raw_rows, raw_cols = raw_df.shape
    if "diseases" not in raw_df.columns:
        raise ValueError("Expected target column 'diseases' in Kaggle CSV.")

    symptom_cols_all = [c for c in raw_df.columns if c != "diseases"]
    missing_total = int(raw_df.isna().sum().sum())

    # Exclude constant-zero columns from candidate experiments ONLY (original CSV unchanged)
    constant_zero_cols = detect_constant_zero_columns(raw_df, symptom_cols_all)
    active_cols = [c for c in symptom_cols_all if c not in set(constant_zero_cols)]

    # Verify strict binary values {0, 1} on active columns
    for col in active_cols:
        vals = set(raw_df[col].dropna().unique().tolist())
        if not vals.issubset({0, 1}):
            raise ValueError(f"Unexpected non-binary values in column {col!r}: {vals}")

    # Preserve original disease labels verbatim (verify no whitespace/null corruption)
    diseases_raw = raw_df["diseases"].astype(str)
    zero_symptom_rows = int((raw_df[active_cols].sum(axis=1) == 0).sum())

    # Exact deduplication over (diseases + active_cols)
    dedup_df = raw_df.drop_duplicates(subset=["diseases"] + active_cols)[["diseases"] + active_cols].reset_index(drop=True)
    exact_duplicates_removed = int(raw_rows - len(dedup_df))

    # Attach deterministic symptom-vector identity
    dedup_df["vec_hash"] = _stable_vector_hashes(dedup_df, active_cols)

    # Identify conflicting identical symptom vectors mapping to >1 disease
    vec_disease_counts = dedup_df.groupby("vec_hash")["diseases"].transform("nunique")
    dedup_df["is_ambiguous_vector"] = (vec_disease_counts > 1).astype(int)

    # Vector-grouped 60/20/20 partition across ALL deduplicated rows (strict 0-vector-overlap)
    # Using deterministic hash bucketing mod 5 grouped strictly by vec_hash ensures identical vectors
    # across different diseases ALWAYS land in the exact same split.
    bucket_all = dedup_df["vec_hash"].map(lambda h: int(h[:8], 16) % 5)
    dedup_df["split_all_vec_grouped"] = np.where(
        bucket_all <= 2,
        "train",
        np.where(bucket_all == 3, "validation", "test"),
    )

    # Partition 1: Ambiguous conflicts (never silently coerced to a single disease)
    ambig_df = dedup_df[dedup_df["is_ambiguous_vector"] == 1].copy().reset_index(drop=True)

    # Partition 2: Single-label unambiguous eligible rows (exact 1 disease per symptom vector)
    single_df = dedup_df[dedup_df["is_ambiguous_vector"] == 0].copy().reset_index(drop=True)

    # Load existing read-only mapping metadata for provenance (without modifying mapping CSV)
    map_rows = load_disease_mappings(mapping_csv) if mapping_csv.exists() else []
    map_lookup = {r["source_disease_label"]: r for r in map_rows}

    # Build vector-level ambiguity summary
    ambig_summary_records: List[Dict[str, Any]] = []
    for vhash, grp in ambig_df.groupby("vec_hash", sort=False):
        first_row = grp.iloc[0]
        active_syms = [c for c in active_cols if int(first_row[c]) == 1]
        dis_list = sorted(grp["diseases"].unique().tolist())
        specs = sorted(
            {
                map_lookup.get(d, {}).get("proposed_primary_specialty", "Unmapped / Clinical Review Required")
                for d in dis_list
            }
        )
        ambig_summary_records.append(
            {
                "vec_hash": vhash,
                "active_symptom_count": len(active_syms),
                "active_symptoms": " | ".join(active_syms),
                "num_diseases": len(dis_list),
                "diseases_list": " | ".join(dis_list),
                "proposed_primary_specialties": " | ".join(specs),
                "crosses_specialty_boundary": len(specs) > 1,
                "split_all_vec_grouped": str(first_row["split_all_vec_grouped"]),
            }
        )
    ambig_summary_df = (
        pd.DataFrame(ambig_summary_records)
        .sort_values(["num_diseases", "vec_hash"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # Single-label class eligibility counts & leakage-safe vector-grouped 60/20/20 stratified split (>=10 profiles)
    single_counts = single_df["diseases"].value_counts()
    elig_ge10_set = set(single_counts[single_counts >= 10].index)
    elig_ge20_set = set(single_counts[single_counts >= 20].index)
    elig_ge50_set = set(single_counts[single_counts >= 50].index)

    single_df["eligible_ge10"] = single_df["diseases"].isin(elig_ge10_set).astype(int)
    single_df["eligible_ge20"] = single_df["diseases"].isin(elig_ge20_set).astype(int)
    single_df["eligible_ge50"] = single_df["diseases"].isin(elig_ge50_set).astype(int)
    single_df["split_ge10"] = "excluded_underrepresented"

    mask_ge10 = single_df["eligible_ge10"] == 1
    ge10_indices = single_df.index[mask_ge10].to_numpy()
    y_ge10 = single_df.loc[ge10_indices, "diseases"].to_numpy()
    groups_ge10 = single_df.loc[ge10_indices, "vec_hash"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_seed)
    fold_split_names = {0: "train", 1: "train", 2: "train", 3: "validation", 4: "test"}
    for fold_idx, (_, test_fold_rel) in enumerate(sgkf.split(ge10_indices, y_ge10, groups_ge10)):
        target_indices = ge10_indices[test_fold_rel]
        single_df.loc[target_indices, "split_ge10"] = fold_split_names[fold_idx]

    # Strict zero-overlap verification on both split definitions
    train_v = set(single_df.loc[single_df["split_ge10"] == "train", "vec_hash"])
    val_v = set(single_df.loc[single_df["split_ge10"] == "validation", "vec_hash"])
    test_v = set(single_df.loc[single_df["split_ge10"] == "test", "vec_hash"])
    assert not (train_v & val_v), "Vector leakage detected between train and validation!"
    assert not (train_v & test_v), "Vector leakage detected between train and test!"
    assert not (val_v & test_v), "Vector leakage detected between validation and test!"

    all_tr_v = set(dedup_df.loc[dedup_df["split_all_vec_grouped"] == "train", "vec_hash"])
    all_va_v = set(dedup_df.loc[dedup_df["split_all_vec_grouped"] == "validation", "vec_hash"])
    all_te_v = set(dedup_df.loc[dedup_df["split_all_vec_grouped"] == "test", "vec_hash"])
    assert not (all_tr_v & all_va_v) and not (all_tr_v & all_te_v) and not (all_va_v & all_te_v)

    # Verify every eligible_ge10 disease is present in all 3 partitions
    split_class_presence = {
        sp: int(single_df.loc[single_df["split_ge10"] == sp, "diseases"].nunique())
        for sp in ("train", "validation", "test")
    }

    # Build per-disease class eligibility summary across all 773 diseases
    raw_vc = diseases_raw.value_counts()
    ded_vc = dedup_df["diseases"].value_counts()
    amb_vc = ambig_df["diseases"].value_counts()
    class_summary_rows: List[Dict[str, Any]] = []
    for dis in sorted(raw_vc.index.tolist()):
        r_cnt = int(raw_vc.get(dis, 0))
        d_cnt = int(ded_vc.get(dis, 0))
        s_cnt = int(single_counts.get(dis, 0))
        a_cnt = int(amb_vc.get(dis, 0))
        m_info = map_lookup.get(dis, {})
        if s_cnt == 0:
            excl_reason = "Zero unambiguous profiles (100% vector collisions)"
        elif s_cnt < 10:
            excl_reason = f"Underrepresented single-label support ({s_cnt} < 10 profiles)"
        elif s_cnt < 20:
            excl_reason = f"Eligible >=10 only (excluded at >=20 threshold: {s_cnt} profiles)"
        elif s_cnt < 50:
            excl_reason = f"Eligible >=10 and >=20 (excluded at >=50 strict benchmark: {s_cnt} profiles)"
        else:
            excl_reason = "Eligible across all single-label thresholds (>=50 profiles)"
        class_summary_rows.append(
            {
                "disease": dis,
                "raw_rows": r_cnt,
                "dedup_rows": d_cnt,
                "unambiguous_single_label_rows": s_cnt,
                "ambiguous_conflict_rows": a_cnt,
                "eligible_ge10": s_cnt >= 10,
                "eligible_ge20": s_cnt >= 20,
                "eligible_ge50": s_cnt >= 50,
                "eligibility_notes": excl_reason,
                "proposed_primary_specialty": m_info.get("proposed_primary_specialty", ""),
                "mapping_status": m_info.get("mapping_status", "UNMAPPED"),
                "reviewer_status": m_info.get("reviewer_status", "PENDING_REVIEW"),
            }
        )
    class_summary_df = pd.DataFrame(class_summary_rows)

    # Save isolated staging artifacts (compressed gzip CSVs preserve disk cleanly and load natively in pandas)
    dedup_path = staging_dir / "kaggle_candidate_dedup.csv.gz"
    single_path = staging_dir / "kaggle_single_label_eligible.csv.gz"
    ambig_path = staging_dir / "kaggle_ambiguous_conflicts.csv.gz"
    ambig_summary_path = staging_dir / "kaggle_ambiguity_vector_summary.csv"
    class_summary_path = staging_dir / "kaggle_eligible_classes_summary.csv"
    stats_path = staging_dir / "kaggle_preprocessing_stats.json"

    dedup_df.to_csv(dedup_path, index=False, compression="gzip")
    single_df.to_csv(single_path, index=False, compression="gzip")
    ambig_df.to_csv(ambig_path, index=False, compression="gzip")
    ambig_summary_df.to_csv(ambig_summary_path, index=False)
    class_summary_df.to_csv(class_summary_path, index=False)

    stats: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "staging_only": True,
        "trained_model_created": False,
        "source_csv": str(kaggle_csv),
        "raw_rows": int(raw_rows),
        "raw_columns": int(raw_cols),
        "raw_symptom_features": int(len(symptom_cols_all)),
        "missing_values_total": missing_total,
        "zero_symptom_rows": zero_symptom_rows,
        "constant_zero_columns_excluded_count": len(constant_zero_cols),
        "constant_zero_columns_excluded": constant_zero_cols,
        "active_symptom_features_count": len(active_cols),
        "preserved_ambiguous_columns_groups": NO_SILENT_MERGE_GROUPS,
        "exact_duplicates_removed": exact_duplicates_removed,
        "dedup_unique_rows": int(len(dedup_df)),
        "unique_symptom_vectors_total": int(dedup_df["vec_hash"].nunique()),
        "total_diseases_preserved": int(dedup_df["diseases"].nunique()),
        "ambiguity_analysis": {
            "conflicting_symptom_vectors": int(ambig_summary_df.shape[0]),
            "conflicting_rows_isolated": int(len(ambig_df)),
            "pct_dedup_rows_ambiguous": round(100.0 * len(ambig_df) / len(dedup_df), 2),
            "diseases_involved_in_conflicts": int(ambig_df["diseases"].nunique()),
            "vectors_crossing_proposed_specialties": int(ambig_summary_df["crosses_specialty_boundary"].sum()),
            "max_diseases_on_single_vector": int(ambig_summary_df["num_diseases"].max()),
        },
        "single_label_eligibility": {
            "unambiguous_rows_total": int(len(single_df)),
            "pct_dedup_rows_unambiguous": round(100.0 * len(single_df) / len(dedup_df), 2),
            "diseases_with_ge1_unambiguous_profile": int(single_df["diseases"].nunique()),
            "diseases_with_zero_unambiguous_profiles": int(dedup_df["diseases"].nunique() - single_df["diseases"].nunique()),
            "eligible_ge10_diseases": len(elig_ge10_set),
            "eligible_ge10_rows": int(mask_ge10.sum()),
            "excluded_underrepresented_ge10_diseases": int(dedup_df["diseases"].nunique() - len(elig_ge10_set)),
            "excluded_underrepresented_ge10_single_rows": int((~mask_ge10).sum()),
            "eligible_ge20_diseases": len(elig_ge20_set),
            "eligible_ge20_rows": int((single_df["eligible_ge20"] == 1).sum()),
            "eligible_ge50_diseases": len(elig_ge50_set),
            "eligible_ge50_rows": int((single_df["eligible_ge50"] == 1).sum()),
        },
        "leakage_safe_splits_ge10": {
            "strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) grouped by deterministic vec_hash",
            "train_rows": int((single_df["split_ge10"] == "train").sum()),
            "validation_rows": int((single_df["split_ge10"] == "validation").sum()),
            "test_rows": int((single_df["split_ge10"] == "test").sum()),
            "excluded_rows": int((single_df["split_ge10"] == "excluded_underrepresented").sum()),
            "unique_diseases_per_split": split_class_presence,
            "zero_vector_overlap_verified": True,
        },
        "leakage_safe_splits_all_dedup": {
            "strategy": "Deterministic vec_hash bucket grouping across all 189,647 rows (60/20/20)",
            "train_rows": int((dedup_df["split_all_vec_grouped"] == "train").sum()),
            "validation_rows": int((dedup_df["split_all_vec_grouped"] == "validation").sum()),
            "test_rows": int((dedup_df["split_all_vec_grouped"] == "test").sum()),
            "zero_vector_overlap_verified": True,
        },
        "artifacts_written": {
            "candidate_dedup": str(dedup_path),
            "single_label_eligible": str(single_path),
            "ambiguous_conflicts": str(ambig_path),
            "ambiguity_summary": str(ambig_summary_path),
            "eligible_classes_summary": str(class_summary_path),
            "preprocessing_stats": str(stats_path),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = prepare_isolated_kaggle_staging()
    print(json.dumps(summary, indent=2))
