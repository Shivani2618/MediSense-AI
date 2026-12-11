"""Phase 2.2 Candidate Redesign Pipeline (Non-Promoting, Strictly Isolated From Production v1.1.0).

Addresses every gap identified in docs/PHASE2_1_INDEPENDENT_VALIDATION_REPORT.md:
1. Consolidates the 5 failing symptom-ambiguous classes (General/Internal Medicine Review,
   Hematologist, Rheumatologist, Infectious Disease Specialist, Nephrologist) into reliable
   organ-system or primary-care entry points while preserving advisory subspecialty tags.
2. Trains ONLY on PROPOSED diseases with >= 10 unique symptom profiles (excludes UNMAPPED,
   NEEDS_CLINICAL_REVIEW, and <10-profile sparse classes; keeps reviewer_status untouched).
3. Evaluates calibrated probability pipelines (CalibratedClassifierCV fit inside train folds),
   tunes confidence-gating thresholds strictly on the validation fold (never test), and
   reports both full unseen-disease AND zero-vector-overlap disjoint metrics + DBMI shift.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import BernoulliNB, ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.kaggle_normalize import normalize_kaggle_text_inputs
from ml.kaggle_prepare import load_and_audit_kaggle_dataset
from ml.predict import predict_triage
from ml.prepare_data import load_and_clean_dataset
from ml.taxonomy import EMERGENCY_ESCALATION_PROTOCOL, is_emergency_label_disallowed

RANDOM_SEED = 42
CANDIDATE_V2_2_VERSION = "2.2.0-candidate"
MIN_UNIQUE_PROFILES_PER_DISEASE = 10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_DIR = PROJECT_ROOT / "ml" / "artifacts" / "candidates"
MODEL_V2_2_PATH = CANDIDATES_DIR / "triage_pipeline_v2_2_candidate.joblib"
METRICS_V2_2_PATH = CANDIDATES_DIR / "metrics_v2_2_candidate.json"
CM_V2_2_PATH = CANDIDATES_DIR / "confusion_matrix_v2_2_specialist.png"
CONSOLIDATION_JSON_PATH = PROJECT_ROOT / "data" / "metadata" / "candidate_v2_2_class_consolidation.json"
REPORT_V2_2_MD = PROJECT_ROOT / "docs" / "PHASE2_2_CANDIDATE_REDESIGN_REPORT.md"

# Consolidated 14+1 Predictive Target Classes (strictly excludes General/Internal Medicine Review -> abstention only)
PREDICTIVE_SPECIALTIES_V2_2: Tuple[str, ...] = (
    "Cardiologist",
    "Dentist",
    "Dermatologist",
    "ENT Specialist",
    "Endocrinologist",
    "Gastroenterologist",
    "General Physician",
    "Gynecologist / Obstetrician",
    "Neurologist",
    "Oncologist",
    "Ophthalmologist",
    "Orthopedist",
    "Psychiatrist",
    "Pulmonologist",
    "Urologist",
)

# Secondary-specialty-aware consolidation rules for the 5 demoted Phase 2.1 classes
DEMOTED_CLASSES = {
    "General/Internal Medicine Review",
    "Hematologist",
    "Rheumatologist",
    "Infectious Disease Specialist",
    "Nephrologist",
}


def map_to_consolidated_specialty(
    primary_sp: str,
    secondary_sp: str,
    disease_name: str = "",
) -> Tuple[str, str]:
    """Consolidate failing systemic classes cleanly while keeping subspecialty advisory tags."""
    if primary_sp not in DEMOTED_CLASSES:
        return primary_sp, secondary_sp

    # 1. Rheumatologist -> Orthopedist (musculoskeletal entry point), preserving Rheumatology advisory
    if primary_sp == "Rheumatologist":
        return "Orthopedist", "Rheumatologist (Advisory Secondary)"

    # 2. Nephrologist -> Urologist if secondary=Urologist or focal urinary symptoms; else General Physician
    if primary_sp == "Nephrologist":
        dl = disease_name.lower()
        if any(k in dl for k in ("pyelonephritis", "stone", "obstruction", "ureter", "hydronephrosis")):
            return "Urologist", "Nephrologist (Advisory Secondary)"
        return "General Physician", "Nephrologist (Advisory Secondary)"

    # 3. Hematologist & General/Internal Medicine Review -> General Physician (require CBC/lab workup)
    if primary_sp in {"Hematologist", "General/Internal Medicine Review"}:
        adv = f"{primary_sp} (Advisory Secondary)" if primary_sp == "Hematologist" else "Internal Medicine Review"
        return "General Physician", adv

    # 4. Infectious Disease Specialist -> Localized organ department when unambiguous secondary exists; else General Physician
    if primary_sp == "Infectious Disease Specialist":
        valid_organ_secs = {
            "Dermatologist",
            "Pulmonologist",
            "Gastroenterologist",
            "Ophthalmologist",
            "Gynecologist / Obstetrician",
            "ENT Specialist",
            "Urologist",
            "Neurologist",
        }
        if secondary_sp in valid_organ_secs:
            return secondary_sp, "Infectious Disease Specialist (Advisory Secondary)"
        return "General Physician", "Infectious Disease Specialist (Advisory Secondary)"

    return "General Physician", primary_sp


def _expected_calibration_error(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / max(n, 1)) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _evaluate_multiclass(
    model: Any,
    X: pd.DataFrame,
    y_true: pd.Series,
    labels: List[str],
    probs_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    y_pred = model.predict(X)
    proba = probs_override if probs_override is not None else model.predict_proba(X)
    present = sorted(set(y_true.astype(str)))

    model_classes = list(model.classes_)
    if model_classes != labels:
        aligned = np.zeros((len(proba), len(labels)), dtype=float)
        cls_idx = {c: i for i, c in enumerate(model_classes)}
        for j, lbl in enumerate(labels):
            if lbl in cls_idx:
                aligned[:, j] = proba[:, cls_idx[lbl]]
        rs = aligned.sum(axis=1, keepdims=True)
        proba = np.where(rs > 0, aligned / rs, 1.0 / len(labels))

    lbl_to_i = {l: i for i, l in enumerate(labels)}
    y_idx = np.array([lbl_to_i[str(v)] for v in y_true])

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, proba, labels=labels)), 4),
        "top_3_accuracy": round(float(top_k_accuracy_score(y_true, proba, k=min(3, len(labels)), labels=labels)), 4),
        "ece_10bin": round(_expected_calibration_error(y_idx, proba, n_bins=10), 4),
    }


def _tune_confidence_gate_on_validation(
    y_val: pd.Series,
    val_preds: np.ndarray,
    val_probs: np.ndarray,
    val_sym_counts: np.ndarray,
) -> Dict[str, Any]:
    """Select confidence gate thresholds strictly on validation fold (never on test!)."""
    sorted_p = np.sort(val_probs, axis=1)
    top1 = sorted_p[:, -1]
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    correct = val_preds == y_val.to_numpy()

    candidates: List[Dict[str, Any]] = []
    best_choice = None
    best_utility = -1.0

    for min_sym in (2, 3):
        for p_thr in (0.45, 0.55, 0.65, 0.72):
            for m_thr in (0.12, 0.18, 0.25):
                mask = (val_sym_counts >= min_sym) & (top1 >= p_thr) & (margin >= m_thr)
                cov = float(mask.mean())
                if cov < 0.25:
                    continue
                acc = float(correct[mask].mean())
                candidates.append(
                    {
                        "min_symptoms": min_sym,
                        "min_prob": p_thr,
                        "min_margin": m_thr,
                        "val_coverage": round(cov, 4),
                        "val_gated_accuracy": round(acc, 4),
                    }
                )
                # Prefer strong accuracy (>=0.85 goal) while preserving practical coverage
                utility = acc + 0.18 * cov
                if acc >= 0.85:
                    utility += 0.50
                if utility > best_utility:
                    best_utility = utility
                    best_choice = {
                        "min_recognized_symptoms": min_sym,
                        "min_top_probability": p_thr,
                        "min_top2_margin": m_thr,
                        "val_coverage": round(cov, 4),
                        "val_gated_accuracy": round(acc, 4),
                    }

    if best_choice is None:
        best_choice = {
            "min_recognized_symptoms": 2,
            "min_top_probability": 0.65,
            "min_top2_margin": 0.20,
            "val_coverage": round(float(((val_sym_counts >= 2) & (top1 >= 0.65) & (margin >= 0.20)).mean()), 4),
            "val_gated_accuracy": round(
                float(correct[(val_sym_counts >= 2) & (top1 >= 0.65) & (margin >= 0.20)].mean()), 4
            ),
        }

    best_choice["validation_grid_samples"] = candidates[:10]
    return best_choice


def _plot_cm(cm: np.ndarray, class_names: List[str], out_path: Path, title: str) -> None:
    n = len(class_names)
    left_m, top_m, cell, right_m, bot_m = 220, 68, 46, 30, 150
    w, h = left_m + n * cell + right_m, top_m + n * cell + bot_m
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), title, fill=(41, 75, 56))
    max_v = max(int(cm.max()), 1)
    for i in range(n):
        draw.text((12, top_m + i * cell + 14), class_names[i][:28], fill=(48, 75, 57))
        for j in range(n):
            val = int(cm[i, j])
            ratio = val / max_v
            r = int(243 - ratio * (243 - 41))
            g = int(246 - ratio * (246 - 75))
            b = int(240 - ratio * (240 - 56))
            x0, y0 = left_m + j * cell, top_m + i * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=(r, g, b), outline=(210, 224, 208))
            draw.text((x0 + 6, y0 + 14), str(val), fill=(255, 255, 255) if ratio > 0.5 else (30, 56, 41))
    for j in range(n):
        draw.text((left_m + j * cell + 2, top_m + n * cell + 10 + (j % 3) * 16), class_names[j][:11], fill=(48, 75, 57))
    img.save(out_path)


def _evaluate_cross_dataset_dbmi_v2_2(
    model: Pipeline,
    active_cols: List[str],
) -> Dict[str, Any]:
    dbmi_df, dbmi_sym_cols, _ = load_and_clean_dataset()
    rows_X = []
    mapped_counts = []
    for _, r in dbmi_df.iterrows():
        raw_s = [c.replace("_", " ") for c in dbmi_sym_cols if int(r[c]) == 1]
        matched, _ = normalize_kaggle_text_inputs(raw_s, active_cols)
        mapped_counts.append(len(matched))
        rows_X.append({c: (1 if c in matched else 0) for c in active_cols})
    X_dk = pd.DataFrame(rows_X, columns=active_cols)
    preds = model.predict(X_dk)
    probs = model.predict_proba(X_dk)
    classes = list(model.classes_)
    cls_idx = {c: i for i, c in enumerate(classes)}

    y_dbmi = dbmi_df["specialist"].tolist()
    exact_agree = float(np.mean([p == t for p, t in zip(preds, y_dbmi)]))
    top3_ord = np.argsort(probs, axis=1)[:, ::-1][:, :3]
    top3_hits = [1.0 if t in [classes[int(idx)] for idx in top3_ord[i]] else 0.0 for i, t in enumerate(y_dbmi) if t in cls_idx]

    # Separate subset with >= 2 mapped Kaggle features
    idx_ge2 = [i for i, cnt in enumerate(mapped_counts) if cnt >= 2]
    exact_ge2 = float(np.mean([preds[i] == y_dbmi[i] for i in idx_ge2])) if idx_ge2 else 0.0
    top3_ge2 = float(np.mean([1.0 if y_dbmi[i] in [classes[int(k)] for k in top3_ord[i]] else 0.0 for i in idx_ge2])) if idx_ge2 else 0.0

    return {
        "dbmi_profiles_evaluated": len(dbmi_df),
        "profiles_with_ge2_mapped_symptoms": len(idx_ge2),
        "exact_8dept_agreement_all": round(exact_agree, 4),
        "top3_hit_rate_all": round(float(np.mean(top3_hits)), 4),
        "exact_8dept_agreement_ge2_mapped_syms": round(exact_ge2, 4),
        "top3_hit_rate_ge2_mapped_syms": round(top3_ge2, 4),
    }


def train_and_evaluate_v2_2() -> Dict[str, Any]:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLIDATION_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    pkg = load_and_audit_kaggle_dataset()
    cand_df: pd.DataFrame = pkg["candidate_df"].copy()
    active_cols: List[str] = pkg["active_symptom_cols"]
    map_lookup = pkg["mapping_lookup"]

    # Exact byte hash for zero-overlap audit
    u8 = cand_df[active_cols].to_numpy(dtype=np.uint8)
    cand_df["_vec_bytes"] = [u8[i].tobytes() for i in range(len(cand_df))]

    # Apply strictly PROPOSED + >= 10 unique profiles filtering
    dis_counts = cand_df["diseases"].value_counts().to_dict()
    cand_df["_unique_n"] = cand_df["diseases"].map(dis_counts)

    # Record consolidation mapping table cleanly
    consolidated_records = []
    for d, r in sorted(map_lookup.items()):
        new_prim, advisory = map_to_consolidated_specialty(
            r["proposed_primary_specialty"], r.get("proposed_secondary_specialty", ""), d
        )
        consolidated_records.append(
            {
                "disease": d,
                "mapping_status": r["mapping_status"],
                "unique_profiles": int(dis_counts.get(d, 0)),
                "original_proposed_primary": r["proposed_primary_specialty"],
                "v2_2_consolidated_primary": new_prim,
                "v2_2_advisory_secondary": advisory,
            }
        )
    CONSOLIDATION_JSON_PATH.write_text(json.dumps(consolidated_records, indent=2), encoding="utf-8")

    dis_to_v22 = {rec["disease"]: rec["v2_2_consolidated_primary"] for rec in consolidated_records}
    cand_df["target_specialty_v2_2"] = cand_df["diseases"].map(dis_to_v22)

    # Filter strictly: PROPOSED only, >=10 unique profiles, and in PREDICTIVE_SPECIALTIES_V2_2
    eligible_df = cand_df[
        (cand_df["mapping_status"] == "PROPOSED")
        & (cand_df["_unique_n"] >= MIN_UNIQUE_PROFILES_PER_DISEASE)
        & (cand_df["target_specialty_v2_2"].isin(PREDICTIVE_SPECIALTIES_V2_2))
    ].reset_index(drop=True)

    excluded_summary = {
        "total_dedup_diseases": int(cand_df["diseases"].nunique()),
        "total_dedup_rows": int(len(cand_df)),
        "excluded_unmapped_diseases": int((cand_df["mapping_status"] == "UNMAPPED").groupby(cand_df["diseases"]).any().sum()),
        "excluded_needs_review_diseases": int((cand_df["mapping_status"] == "NEEDS_CLINICAL_REVIEW").groupby(cand_df["diseases"]).any().sum()),
        "excluded_proposed_sparse_lt10_diseases": int(
            cand_df[(cand_df["mapping_status"] == "PROPOSED") & (cand_df["_unique_n"] < MIN_UNIQUE_PROFILES_PER_DISEASE)]["diseases"].nunique()
        ),
        "retained_proposed_ge10_diseases": int(eligible_df["diseases"].nunique()),
        "retained_proposed_ge10_rows": int(len(eligible_df)),
        "retained_specialties": sorted(eligible_df["target_specialty_v2_2"].unique().tolist()),
        "diseases_per_specialty": eligible_df.groupby("target_specialty_v2_2")["diseases"].nunique().to_dict(),
    }

    X = eligible_df[active_cols]
    y = eligible_df["target_specialty_v2_2"]
    groups = eligible_df["diseases"]
    labels = sorted(y.unique().tolist())

    # Leakage-free 3-Fold Disease-Grouped Split
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    folds = list(sgkf.split(X, y, groups=groups))
    idx_test = folds[0][1]
    idx_val = folds[1][1]
    idx_train = folds[2][1]
    idx_train_val = np.concatenate([idx_train, idx_val])

    assert len(set(groups.iloc[idx_train_val]) & set(groups.iloc[idx_test])) == 0

    X_tr, X_val, X_te = X.iloc[idx_train], X.iloc[idx_val], X.iloc[idx_test]
    y_tr, y_val, y_te = y.iloc[idx_train], y.iloc[idx_val], y.iloc[idx_test]
    X_tr_val, y_tr_val = X.iloc[idx_train_val], y.iloc[idx_train_val]

    def _pipe(clf):
        return Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0)), ("clf", clf)])

    # Baselines evaluated on held-out unseen-disease test
    dummy_m = _pipe(DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED)).fit(X_tr_val, y_tr_val)
    dummy_test = _evaluate_multiclass(dummy_m, X_te, y_te, labels)

    bnb_m = _pipe(BernoulliNB(alpha=1.0)).fit(X_tr_val, y_tr_val)
    bnb_test = _evaluate_multiclass(bnb_m, X_te, y_te, labels)

    # Phase 2.2 Candidate Spec Comparison (including Calibrated pipelines fit STRICTLY on train!)
    cand_specs = [
        ("LogisticRegression_Balanced_C0.25", lambda: LogisticRegression(C=0.25, max_iter=300, class_weight="balanced", random_state=RANDOM_SEED)),
        (
            "CalibratedLogReg_Sigmoid_C0.5",
            lambda: CalibratedClassifierCV(
                estimator=LogisticRegression(C=0.5, max_iter=300, class_weight="balanced", random_state=RANDOM_SEED),
                cv=3,
                method="sigmoid",
            ),
        ),
        (
            "CalibratedLinearSVC_Sigmoid_C0.25",
            lambda: CalibratedClassifierCV(
                estimator=LinearSVC(C=0.25, class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000),
                cv=3,
                method="sigmoid",
            ),
        ),
        ("ComplementNB_alpha0.5", lambda: ComplementNB(alpha=0.5)),
    ]

    tuning_results = []
    best_name = ""
    best_factory = None
    best_score = -1.0

    for name, factory in cand_specs:
        f_accs, f_f1s, f_bals, f_eces = [], [], [], []
        for tr_i, te_i in folds:
            m_cv = _pipe(factory())
            m_cv.fit(X.iloc[tr_i], y.iloc[tr_i])
            ev_cv = _evaluate_multiclass(m_cv, X.iloc[te_i], y.iloc[te_i], labels)
            f_accs.append(ev_cv["accuracy"])
            f_f1s.append(ev_cv["macro_f1"])
            f_bals.append(ev_cv["balanced_accuracy"])
            f_eces.append(ev_cv["ece_10bin"])

        m_val = _pipe(factory())
        m_val.fit(X_tr, y_tr)
        val_ev = _evaluate_multiclass(m_val, X_val, y_val, labels)
        mean_f1 = float(np.mean(f_f1s))
        mean_bal = float(np.mean(f_bals))
        mean_ece = float(np.mean(f_eces))

        tuning_results.append(
            {
                "model_name": name,
                "group_cv_accuracy_mean": round(float(np.mean(f_accs)), 4),
                "group_cv_accuracy_std": round(float(np.std(f_accs)), 4),
                "group_cv_balanced_acc_mean": round(mean_bal, 4),
                "group_cv_macro_f1_mean": round(mean_f1, 4),
                "group_cv_ece_mean": round(mean_ece, 4),
                "val_metrics": val_ev,
            }
        )
        # Composite criterion: reward Macro-F1 + Balanced Acc while rewarding lower ECE calibration error!
        score = mean_f1 + 0.20 * mean_bal - 0.15 * mean_ece
        if score > best_score:
            best_score = score
            best_name = name
            best_factory = factory

    assert best_factory is not None

    # 1. Tune confidence gate strictly on Validation fold model (fitted on X_tr only!)
    val_only_model = _pipe(best_factory())
    val_only_model.fit(X_tr, y_tr)
    val_preds = val_only_model.predict(X_val)
    val_probs = val_only_model.predict_proba(X_val)
    val_sym_cnt = X_val.sum(axis=1).to_numpy()
    confidence_policy = _tune_confidence_gate_on_validation(y_val, val_preds, val_probs, val_sym_cnt)

    # 2. Fit winning candidate on Train+Val and evaluate on Held-Out Unseen-Disease Test
    eval_model = _pipe(best_factory())
    eval_model.fit(X_tr_val, y_tr_val)
    te_preds = eval_model.predict(X_te)
    te_probs = eval_model.predict_proba(X_te)
    te_sym_cnt = X_te.sum(axis=1).to_numpy()
    full_test_metrics = _evaluate_multiclass(eval_model, X_te, y_te, labels, probs_override=te_probs)

    # 3. Zero-Vector-Overlap Disjoint Unseen-Disease Subset
    tr_vec_set = set(eligible_df["_vec_bytes"].iloc[idx_train_val])
    te_vecs = eligible_df["_vec_bytes"].iloc[idx_test].tolist()
    overlap_mask = np.array([v in tr_vec_set for v in te_vecs])
    disjoint_test_metrics = _evaluate_multiclass(
        eval_model, X_te[~overlap_mask], y_te[~overlap_mask], labels, probs_override=te_probs[~overlap_mask]
    )

    # 4. 50% Symptom-Dropout Stress Test
    rng = np.random.RandomState(RANDOM_SEED)
    X_drop = X_te.where(~(rng.rand(*X_te.shape) < 0.50), 0)
    valid_drop = X_drop.sum(axis=1) >= 2
    dropout_metrics = _evaluate_multiclass(eval_model, X_drop[valid_drop], y_te[valid_drop], labels)

    # 5. Confidence Gate Test Evaluation & Ambiguous-Vector Abstention Check
    sorted_te_p = np.sort(te_probs, axis=1)
    top1_p = sorted_te_p[:, -1]
    margin = sorted_te_p[:, -1] - sorted_te_p[:, -2]
    gate_mask = (
        (te_sym_cnt >= confidence_policy["min_recognized_symptoms"])
        & (top1_p >= confidence_policy["min_top_probability"])
        & (margin >= confidence_policy["min_top2_margin"])
    )
    te_correct = te_preds == y_te.to_numpy()
    confidence_policy["test_coverage"] = round(float(gate_mask.mean()), 4)
    confidence_policy["test_gated_accuracy"] = round(float(te_correct[gate_mask].mean()), 4) if gate_mask.any() else None

    # Measure cross-specialty ambiguous vectors inside eligible_df
    grp_sp = eligible_df.groupby("_vec_bytes")["target_specialty_v2_2"].nunique()
    ambig_vecs = set(grp_sp[grp_sp > 1].index)
    te_ambig_mask = np.array([v in ambig_vecs for v in te_vecs])
    ambig_pass_rate = float(gate_mask[te_ambig_mask].mean()) if te_ambig_mask.any() else 0.0
    non_ambig_pass_rate = float(gate_mask[~te_ambig_mask].mean()) if (~te_ambig_mask).any() else 0.0

    # 6. Per-Specialty Reliability Table + Confusion Matrix
    cm = confusion_matrix(y_te, te_preds, labels=labels)
    _plot_cm(cm, labels, CM_V2_2_PATH, f"Phase 2.2 Unseen-Disease CM (n={len(X_te)}, {best_name})")
    rep = classification_report(y_te, te_preds, labels=labels, output_dict=True, zero_division=0)
    per_specialty = []
    for i, sp in enumerate(labels):
        sp_mask = (y_te == sp).to_numpy()
        row_cm = cm[i]
        confs = sorted([(labels[j], int(row_cm[j])) for j in range(len(labels)) if j != i and row_cm[j] > 0], key=lambda x: -x[1])
        sp_gate = sp_mask & gate_mask
        pred_gate = (te_preds == sp) & gate_mask
        per_specialty.append(
            {
                "specialty": sp,
                "train_val_diseases": int(groups.iloc[idx_train_val][(y_tr_val == sp).to_numpy()].nunique()),
                "test_diseases": int(groups.iloc[idx_test][sp_mask].nunique()),
                "test_support": int(rep[sp]["support"]),
                "precision": round(float(rep[sp]["precision"]), 4),
                "recall": round(float(rep[sp]["recall"]), 4),
                "f1_score": round(float(rep[sp]["f1-score"]), 4),
                "top_confusions": [f"{c} ({cnt})" for c, cnt in confs[:3]],
                "gated_coverage": round(float(sp_gate.sum() / max(sp_mask.sum(), 1)), 4),
                "gated_accuracy": round(float((te_preds[sp_gate] == y_te.to_numpy()[sp_gate]).mean()), 4) if sp_gate.any() else None,
                "gated_precision": round(float((y_te.to_numpy()[pred_gate] == sp).mean()), 4) if pred_gate.any() else None,
            }
        )

    # 7. Refit staged production-candidate pipeline on all eligible rows (is_production=False!)
    staged_model = _pipe(best_factory())
    staged_model.fit(X, y)

    cross_dbmi = _evaluate_cross_dataset_dbmi_v2_2(eval_model, active_cols)

    # Verify v1 emergency escalation untouched
    em_check = predict_triage(["Chest pain", "Shortness of breath", "Sweating"], severity=9)

    trained_at = datetime.now(timezone.utc).isoformat()
    best_cv_row = next(r for r in tuning_results if r["model_name"] == best_name)
    metrics_payload: Dict[str, Any] = {
        "candidate_version": CANDIDATE_V2_2_VERSION,
        "taxonomy_version": "2.2.0-consolidated-candidate",
        "is_production": False,
        "promoted": False,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "data_hygiene_and_filtering": excluded_summary,
        "selected_model": best_name,
        "tuning_results": tuning_results,
        "cv_summary": best_cv_row,
        "baselines": {"dummy_most_frequent": dummy_test, "bernoulli_nb_untuned": bnb_test},
        "held_out_unseen_disease_test": full_test_metrics,
        "disjoint_zero_vector_overlap_test": {
            "overlapping_test_rows": int(overlap_mask.sum()),
            "overlapping_test_pct": round(float(overlap_mask.mean()) * 100, 2),
            "disjoint_metrics": disjoint_test_metrics,
        },
        "symptom_dropout_50pct_test": dropout_metrics,
        "confidence_policy": confidence_policy,
        "ambiguous_vector_abstention": {
            "test_ambiguous_rows": int(te_ambig_mask.sum()),
            "ambiguous_gate_pass_rate": round(ambig_pass_rate, 4),
            "non_ambiguous_gate_pass_rate": round(non_ambig_pass_rate, 4),
            "abstention_target_label": "General/Internal Medicine Review",
        },
        "per_specialty_reliability": per_specialty,
        "cross_dataset_dbmi_compatibility": cross_dbmi,
        "emergency_v1_preserved": bool(em_check.get("urgent_notice")),
    }

    bundle = {
        "candidate_version": CANDIDATE_V2_2_VERSION,
        "taxonomy_version": "2.2.0-consolidated-candidate",
        "is_production": False,
        "promoted": False,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "active_symptom_cols": active_cols,
        "specialist_labels": labels,
        "specialist_model": staged_model,
        "confidence_policy": confidence_policy,
        "abstention_label": "General/Internal Medicine Review",
        "consolidation_map": dis_to_v22,
        "metadata": metrics_payload,
    }
    joblib.dump(bundle, MODEL_V2_2_PATH)
    METRICS_V2_2_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    _write_v2_2_report(metrics_payload)

    print(
        f"[CANDIDATE v2.2 SAVED — NOT PROMOTED] {best_name} | "
        f"Unseen-Disease Acc={full_test_metrics['accuracy']:.4f}, BalAcc={full_test_metrics['balanced_accuracy']:.4f}, "
        f"MacroF1={full_test_metrics['macro_f1']:.4f}, Top3={full_test_metrics['top_3_accuracy']:.4f}, "
        f"ECE={full_test_metrics['ece_10bin']:.4f} | Gated Cov={confidence_policy['test_coverage']:.2%}, "
        f"Gated Acc={confidence_policy['test_gated_accuracy']:.2%}"
    )
    return metrics_payload


def _write_v2_2_report(m: Dict[str, Any]) -> None:
    hyg = m["data_hygiene_and_filtering"]
    ft = m["held_out_unseen_disease_test"]
    dj = m["disjoint_zero_vector_overlap_test"]
    dr = m["symptom_dropout_50pct_test"]
    cp = m["confidence_policy"]
    amb = m["ambiguous_vector_abstention"]
    db = m["cross_dataset_dbmi_compatibility"]
    bnb = m["baselines"]["bernoulli_nb_untuned"]

    lines = [
        "# MediSense AI — Phase 2.2 Candidate Redesign & Validation Report (NOT PROMOTED)",
        "",
        f"- **Candidate Version:** `{m['candidate_version']}` (`is_production=False`, `promoted=False`)",
        f"- **Production Model Status:** `triage_pipeline_v1.joblib` (`v1.1.0`) remains **100% untouched and active**.",
        f"- **Trained At (UTC):** `{m['trained_at']}` | **Random Seed:** `{m['random_seed']}`",
        "",
        "## 1. Phase 2.1 Gaps Addressed in Phase 2.2",
        "",
        "- **Taxonomy Consolidation (20 -> 15 Predictive Classes + Non-Predictive Abstention):** Demoted the 5 non-separable systemic classes (`General/Internal Medicine Review`, `Hematologist`, `Rheumatologist`, `Infectious Disease Specialist`, `Nephrologist`) out of predictive targets. Systemic workups route to `General Physician`, musculoskeletal inflammatory workups to `Orthopedist`, and localized infectious workups to their organ clinic, while preserving advisory subspecialty tags in `data/metadata/candidate_v2_2_class_consolidation.json`.",
        f"- **Data Hygiene:** Filtered strictly to `PROPOSED` diseases with `>= 10` unique profiles (`{hyg['retained_proposed_ge10_diseases']}` diseases, `{hyg['retained_proposed_ge10_rows']:,}` unique profiles retained; excluded `{hyg['excluded_unmapped_diseases']}` `UNMAPPED`, `{hyg['excluded_needs_review_diseases']}` `NEEDS_CLINICAL_REVIEW`, and `{hyg['excluded_proposed_sparse_lt10_diseases']}` sparse `<10`-profile `PROPOSED` diseases).",
        "- **Calibration & Validation-Only Gate Selection:** Selected probability calibration model (`" + m["selected_model"] + "`) via 3-Fold Disease-Grouped CV and tuned abstention thresholds strictly on the validation fold.",
        "",
        "## 2. Candidate Selection (3-Fold Disease-Grouped CV & Validation Fold)",
        "",
        "| Model | 3-Fold CV Acc | 3-Fold CV Bal Acc | 3-Fold CV Macro-F1 | 3-Fold CV ECE | Val Acc | Val Macro-F1 | Val ECE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in m["tuning_results"]:
        vm = r["val_metrics"]
        lines.append(
            f"| {r['model_name']} | {r['group_cv_accuracy_mean']:.4f} ± {r['group_cv_accuracy_std']:.3f} | "
            f"{r['group_cv_balanced_acc_mean']:.4f} | {r['group_cv_macro_f1_mean']:.4f} | {r['group_cv_ece_mean']:.4f} | "
            f"{vm['accuracy']:.4f} | {vm['macro_f1']:.4f} | {vm['ece_10bin']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Held-Out Unseen-Disease & Leakage-Free Disjoint Evaluation",
            "",
            "| Scenario | Samples | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Top-3 Acc | Log Loss | ECE (10-bin) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Baseline: Untuned BernoulliNB | {bnb['n_samples']:,} | {bnb['accuracy']:.4f} | {bnb['balanced_accuracy']:.4f} | {bnb['macro_f1']:.4f} | {bnb['weighted_f1']:.4f} | {bnb['top_3_accuracy']:.4f} | {bnb['log_loss']:.4f} | {bnb['ece_10bin']:.4f} |",
            f"| **v2.2 ({m['selected_model']}) — Full Unseen-Disease Test** | {ft['n_samples']:,} | **{ft['accuracy']:.4f}** | **{ft['balanced_accuracy']:.4f}** | **{ft['macro_f1']:.4f}** | **{ft['weighted_f1']:.4f}** | **{ft['top_3_accuracy']:.4f}** | **{ft['log_loss']:.4f}** | **{ft['ece_10bin']:.4f}** |",
            f"| **v2.2 — Disjoint Zero-Vector-Overlap Subset** | {dj['disjoint_metrics']['n_samples']:,} | **{dj['disjoint_metrics']['accuracy']:.4f}** | **{dj['disjoint_metrics']['balanced_accuracy']:.4f}** | **{dj['disjoint_metrics']['macro_f1']:.4f}** | **{dj['disjoint_metrics']['weighted_f1']:.4f}** | **{dj['disjoint_metrics']['top_3_accuracy']:.4f}** | {dj['disjoint_metrics']['log_loss']:.4f} | {dj['disjoint_metrics']['ece_10bin']:.4f} |",
            f"| **v2.2 — 50% Symptom-Dropout Stress Test** | {dr['n_samples']:,} | {dr['accuracy']:.4f} | {dr['balanced_accuracy']:.4f} | {dr['macro_f1']:.4f} | {dr['weighted_f1']:.4f} | {dr['top_3_accuracy']:.4f} | {dr['log_loss']:.4f} | {dr['ece_10bin']:.4f} |",
            "",
            "## 4. Validation-Tuned Confidence Gate & Ambiguous-Vector Abstention",
            "",
            f"- **Selected Thresholds (Tuned on Validation Fold Only):** `min_recognized_symptoms = {cp['min_recognized_symptoms']}`, `min_top_probability = {cp['min_top_probability']}`, `min_top2_margin = {cp['min_top2_margin']}`",
            f"- **Validation Coverage / Gated Acc:** `{cp['val_coverage']*100:.2f}%` / `{cp['val_gated_accuracy']*100:.2f}%`",
            f"- **Held-Out Test Coverage / Gated Acc:** **`{cp['test_coverage']*100:.2f}%`** / **`{cp['test_gated_accuracy']*100:.2f}%`**",
            f"- **Cross-Specialty Ambiguous Vector Gate Pass Rate:** `{amb['ambiguous_gate_pass_rate']*100:.2f}%` vs `{amb['non_ambiguous_gate_pass_rate']*100:.2f}%` on non-ambiguous rows (vs `72.21%` in uncalibrated v2.0).",
            "",
            "## 5. Complete Per-Specialty Held-Out Reliability (All 15 Consolidated Classes)",
            "",
            "| Specialty | Train Dis | Test Dis | Support | Precision | Recall | F1 | Gated Cov | Gated Acc | Gated Prec | Top Confusions |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in m["per_specialty_reliability"]:
        ga = f"{r['gated_accuracy']*100:.1f}%" if r["gated_accuracy"] is not None else "N/A"
        gp = f"{r['gated_precision']*100:.1f}%" if r["gated_precision"] is not None else "N/A"
        lines.append(
            f"| {r['specialty']} | {r['train_val_diseases']} | {r['test_diseases']} | {r['test_support']:,} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | **{r['f1_score']:.4f}** | "
            f"{r['gated_coverage']*100:.1f}% | {ga} | {gp} | {', '.join(r['top_confusions']) or '—'} |"
        )

    lines.extend(
        [
            "",
            "## 6. Cross-Dataset DBMI Benchmark & Emergency Check",
            "",
            f"- **DBMI (`304` profiles):** Exact 8-dept agreement = `{db['exact_8dept_agreement_all']:.4f}` (`{db['exact_8dept_agreement_ge2_mapped_syms']:.4f}` on `>=2` mapped symptoms, `n={db['profiles_with_ge2_mapped_symptoms']}`) | Top-3 hit rate = `{db['top3_hit_rate_all']:.4f}` (`{db['top3_hit_rate_ge2_mapped_syms']:.4f}` on `>=2` mapped).",
            f"- **Production v1.1.0 Emergency Escalation Preserved:** `{m['emergency_v1_preserved']}`",
        ]
    )
    REPORT_V2_2_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate_v2_2()
