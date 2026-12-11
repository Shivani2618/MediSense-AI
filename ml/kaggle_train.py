"""Candidate v2 Model Training & Scientific Evaluation Pipeline (Phase 2 — Non-Promoting).

Evaluates two distinct objectives on deduplicated Kaggle data while keeping production
triage_pipeline_v1.joblib 100% untouched:
- Objective A: Expanded Specialist Department Routing via 3-Fold Disease-Grouped CV
  (StratifiedGroupKFold grouped by source_disease_label) + held-out unseen-disease test.
- Objective B: Disease-Level Classification restricted cleanly to curated adequate-support
  diseases (>= 50 unique profiles), quantifying cross-disease symptom collisions and dropout.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, ComplementNB
from sklearn.pipeline import Pipeline

from ml.kaggle_normalize import normalize_kaggle_text_inputs
from ml.kaggle_prepare import load_and_audit_kaggle_dataset
from ml.predict import RED_FLAG_SYMPTOMS, predict_triage
from ml.prepare_data import PROCESSED_DIR, load_and_clean_dataset
from ml.taxonomy import TAXONOMY_VERSION, is_emergency_label_disallowed

RANDOM_SEED = 42
CANDIDATE_VERSION = "2.0.0-candidate"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_DIR = PROJECT_ROOT / "ml" / "artifacts" / "candidates"
EVAL_REPORT_MD = PROJECT_ROOT / "docs" / "PHASE2_CANDIDATE_EVALUATION.md"
QUALITY_REPORT_MD = PROJECT_ROOT / "docs" / "PHASE2_DATASET_QUALITY_REPORT.md"


def _expected_calibration_error(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label 10-bin Expected Calibration Error (ECE)."""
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
            acc_bin = float(correct[mask].mean())
            conf_bin = float(conf[mask].mean())
            ece += (float(mask.sum()) / max(n, 1)) * abs(acc_bin - conf_bin)
    return float(ece)


def _evaluate_multiclass(
    model: Pipeline,
    X: pd.DataFrame,
    y_true: pd.Series,
    labels: List[str],
    compute_calibration: bool = True,
) -> Dict[str, Any]:
    y_pred = model.predict(X)
    proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None

    out: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if proba is not None:
        # Align probability columns cleanly if any rare label missing in fold
        model_classes = list(model.classes_)
        if model_classes != labels:
            aligned = np.zeros((len(proba), len(labels)), dtype=float)
            cls_idx = {c: i for i, c in enumerate(model_classes)}
            for j, lbl in enumerate(labels):
                if lbl in cls_idx:
                    aligned[:, j] = proba[:, cls_idx[lbl]]
            row_sums = aligned.sum(axis=1, keepdims=True)
            aligned = np.where(row_sums > 0, aligned / row_sums, 1.0 / len(labels))
            proba = aligned
        out["log_loss"] = float(log_loss(y_true, proba, labels=labels))
        if len(labels) >= 3:
            out["top_3_accuracy"] = float(top_k_accuracy_score(y_true, proba, k=3, labels=labels))
        if compute_calibration:
            lbl_to_i = {l: i for i, l in enumerate(labels)}
            y_idx = np.array([lbl_to_i[str(v)] for v in y_true])
            out["ece_10bin"] = round(_expected_calibration_error(y_idx, proba, n_bins=10), 4)
    return out


def _plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], out_path: Path, title: str
) -> None:
    n = len(class_names)
    left_margin = 230
    top_margin = 70
    cell = 44
    right_margin = 30
    bottom_margin = 160
    width = left_margin + n * cell + right_margin
    height = top_margin + n * cell + bottom_margin

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), title, fill=(41, 75, 56))

    max_val = max(int(cm.max()), 1)
    for i in range(n):
        draw.text((12, top_margin + i * cell + 14), class_names[i][:28], fill=(48, 75, 57))
        for j in range(n):
            val = int(cm[i, j])
            ratio = val / max_val
            r = int(243 - ratio * (243 - 41))
            g = int(246 - ratio * (246 - 75))
            b = int(240 - ratio * (240 - 56))
            x0 = left_margin + j * cell
            y0 = top_margin + i * cell
            draw.rectangle([x0, y0, x0 + cell - 2, y0 + cell - 2], fill=(r, g, b), outline=(210, 224, 208))
            txt_color = (255, 255, 255) if ratio > 0.5 else (30, 56, 41)
            draw.text((x0 + 6, y0 + 14), str(val), fill=txt_color)

    for j in range(n):
        draw.text(
            (left_margin + j * cell + 2, top_margin + n * cell + 10 + (j % 3) * 16),
            class_names[j][:11],
            fill=(48, 75, 57),
        )
    img.save(out_path)


def _evaluate_cross_dataset_dbmi(
    specialist_model: Pipeline,
    active_kaggle_cols: List[str],
) -> Dict[str, Any]:
    """Evaluate Kaggle Candidate v2 model on Columbia DBMI 304 unique profiles via symptom normalization."""
    dbmi_df, dbmi_sym_cols, _ = load_and_clean_dataset()
    rows_X: List[Dict[str, int]] = []
    mapped_counts: List[int] = []

    for _, row in dbmi_df.iterrows():
        raw_active = [c.replace("_", " ") for c in dbmi_sym_cols if int(row[c]) == 1]
        k_matched, _ = normalize_kaggle_text_inputs(raw_active, active_kaggle_cols)
        mapped_counts.append(len(k_matched))
        feat = {c: (1 if c in k_matched else 0) for c in active_kaggle_cols}
        rows_X.append(feat)

    X_dbmi_k = pd.DataFrame(rows_X, columns=active_kaggle_cols)
    preds = specialist_model.predict(X_dbmi_k)
    probs = specialist_model.predict_proba(X_dbmi_k)
    k_classes = list(specialist_model.classes_)
    cls_to_i = {c: i for i, c in enumerate(k_classes)}

    # Check exact agreement AND clinical subset on the 8 shared DBMI departments
    y_dbmi = dbmi_df["specialist"].tolist()
    exact_agree = float(np.mean([p == t for p, t in zip(preds, y_dbmi)]))

    # Check top-3 hit where DBMI label exists in Kaggle target space
    top3_hits = []
    top3_order = np.argsort(probs, axis=1)[:, ::-1][:, :3]
    for i, t in enumerate(y_dbmi):
        if t in cls_to_i:
            pred_top3 = [k_classes[int(idx)] for idx in top3_order[i]]
            top3_hits.append(1.0 if t in pred_top3 else 0.0)

    return {
        "dbmi_profiles_evaluated": len(dbmi_df),
        "mean_dbmi_symptoms_mapped_to_kaggle": round(float(np.mean(mapped_counts)), 2),
        "exact_8dept_agreement_under_20dept_shift": round(exact_agree, 4),
        "top3_specialist_hit_rate": round(float(np.mean(top3_hits)), 4) if top3_hits else None,
        "note": (
            "Kaggle v2 routes to 20 expanded departments (e.g., Urology/Infectious Disease/ENT), "
            "so UTIs or Upper Respiratory infections previously grouped under General Physician in DBMI "
            "naturally route to specialized clinics — Top-3 hit rate reflects structural clinical recall."
        ),
    }


def _check_emergency_red_flag_preservation() -> Dict[str, Any]:
    """Verify existing v1 red-flag escalation triggers consistently on severe multi-symptom inputs."""
    cases = [
        ["Chest pain", "Shortness of breath", "Sweating"],
        ["Slurred speech", "Weakness of one body side"],
    ]
    results = []
    for syms in cases:
        out = predict_triage(syms, severity=9)
        results.append(
            {
                "symptoms": syms,
                "urgent_notice_triggered": bool(out.get("urgent_notice")),
                "emergency_in_specialist_label": is_emergency_label_disallowed(str(out.get("recommended_specialist", ""))),
            }
        )
    return {
        "all_red_flags_triggered": all(r["urgent_notice_triggered"] for r in results),
        "emergency_kept_out_of_predictive_classes": all(not r["emergency_in_specialist_label"] for r in results),
        "cases": results,
    }


def train_and_evaluate_candidates() -> Dict[str, Any]:
    protected_outputs = [
        CANDIDATES_DIR / "triage_pipeline_v2_candidate.joblib",
        CANDIDATES_DIR / "metrics_v2_candidate.json",
        CANDIDATES_DIR / "confusion_matrix_v2_specialist.png",
        CANDIDATES_DIR / "CANDIDATE_EVALUATION_REPORT_v2.md",
        EVAL_REPORT_MD,
        QUALITY_REPORT_MD,
    ]
    existing_outputs = [str(p) for p in protected_outputs if p.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Candidate outputs already exist. Back them up before training:\n"
            + "\n".join(existing_outputs)
        )

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    data_pkg = load_and_audit_kaggle_dataset()
    audit_stats = data_pkg["audit_stats"]
    active_cols: List[str] = data_pkg["active_symptom_cols"]
    obj_a_df: pd.DataFrame = data_pkg["obj_a_df"]
    obj_b_df: pd.DataFrame = data_pkg["obj_b_df"]

    X_a = obj_a_df[active_cols]
    y_a = obj_a_df["proposed_primary_specialty"]
    groups_a = obj_a_df["diseases"]
    a_labels = sorted(y_a.unique().tolist())

    # =========================================================
    # OBJECTIVE A: EXPANDED SPECIALIST ROUTING (DISEASE-GROUPED 3-FOLD CV)
    # =========================================================
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    if len(a_labels) < 2 or groups_a.nunique() < 3:
        raise ValueError("Insufficient data for 3-fold disease-grouped evaluation.")

    folds = list(sgkf.split(X_a, y_a, groups=groups_a))

    for fold_no, (tr_i, te_i) in enumerate(folds, start=1):
        train_labels = set(y_a.iloc[tr_i])
        test_labels = set(y_a.iloc[te_i])
        missing_train = sorted(set(a_labels) - train_labels)
        missing_test = sorted(set(a_labels) - test_labels)

        if missing_train or missing_test:
            raise ValueError(
                f"Fold {fold_no} cannot evaluate all specialties. "
                f"Missing from train: {missing_train}; missing from test: {missing_test}."
            )

        if set(groups_a.iloc[tr_i]).intersection(set(groups_a.iloc[te_i])):
            raise ValueError(f"Disease leakage detected in fold {fold_no}.")

    # Held-out Unseen-Disease Test = Fold 0 test | Val = Fold 1 test | Train = Fold 2 test
    idx_test = folds[0][1]
    idx_val = folds[1][1]
    idx_train = folds[2][1]
    idx_train_val = np.concatenate([idx_train, idx_val])

    # Confirm zero disease overlap between train+val and held-out unseen-disease test
    train_val_dis = set(groups_a.iloc[idx_train_val])
    test_dis = set(groups_a.iloc[idx_test])
    assert len(train_val_dis & test_dis) == 0, "Disease leakage detected!"

    # Measure vector collision (contradictory identical vectors spanning unseen-disease split)
    test_hashes = set(obj_a_df["_vec_hash"].iloc[idx_test])
    train_hashes = set(obj_a_df["_vec_hash"].iloc[idx_train_val])
    exact_vector_collision_rate = float(
        obj_a_df["_vec_hash"].iloc[idx_test].isin(train_hashes).mean()
    )

    # Estimate minimum Jaccard distance on stratified random subsample of test (up to 600 test vs 2000 train)
    rng = np.random.RandomState(RANDOM_SEED)
    sub_te = rng.choice(idx_test, size=min(600, len(idx_test)), replace=False)
    sub_tr = rng.choice(idx_train_val, size=min(2500, len(idx_train_val)), replace=False)
    j_dists = cdist(X_a.iloc[sub_te].to_numpy(), X_a.iloc[sub_tr].to_numpy(), metric="jaccard")
    min_jaccard_mean = float(j_dists.min(axis=1).mean())

    X_tr, X_val, X_te = X_a.iloc[idx_train], X_a.iloc[idx_val], X_a.iloc[idx_test]
    y_tr, y_val, y_te = y_a.iloc[idx_train], y_a.iloc[idx_val], y_a.iloc[idx_test]
    X_tr_val, y_tr_val = X_a.iloc[idx_train_val], y_a.iloc[idx_train_val]

    def _pipe(clf):
        return Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0)), ("clf", clf)])

    # Baselines
    dummy_m = _pipe(DummyClassifier(strategy="most_frequent", random_state=RANDOM_SEED))
    dummy_m.fit(X_tr_val, y_tr_val)
    dummy_test = _evaluate_multiclass(dummy_m, X_te, y_te, a_labels, compute_calibration=True)

    bnb_m = _pipe(BernoulliNB(alpha=1.0))
    bnb_m.fit(X_tr_val, y_tr_val)
    bnb_test = _evaluate_multiclass(bnb_m, X_te, y_te, a_labels, compute_calibration=True)

    candidates = [
        ("ComplementNB_alpha0.5", lambda: ComplementNB(alpha=0.5), {"alpha": 0.5}),
        (
            "LogisticRegression_Balanced_C0.25",
            lambda: LogisticRegression(C=0.25, max_iter=300, class_weight="balanced", random_state=RANDOM_SEED),
            {"C": 0.25, "class_weight": "balanced"},
        ),
        (
            "LogisticRegression_Balanced_C1.0",
            lambda: LogisticRegression(C=1.0, max_iter=300, class_weight="balanced", random_state=RANDOM_SEED),
            {"C": 1.0, "class_weight": "balanced"},
        ),
        (
            "RandomForest_BalancedSubsample_100",
            lambda: RandomForestClassifier(
                n_estimators=100,
                max_depth=24,
                min_samples_leaf=4,
                max_samples=0.6,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            {"n_estimators": 100, "max_depth": 24, "min_samples_leaf": 4, "max_samples": 0.6},
        ),
    ]

    tuning_rows: List[Dict[str, Any]] = []
    best_name = ""
    best_factory = None
    best_params: Dict[str, Any] = {}
    best_score = -1.0

    for name, factory, params in candidates:
        fold_accs, fold_f1s, fold_bals = [], [], []
        for tr_i, te_i in folds:
            m_cv = _pipe(factory())
            m_cv.fit(X_a.iloc[tr_i], y_a.iloc[tr_i])
            p_cv = m_cv.predict(X_a.iloc[te_i])
            fold_accs.append(float(accuracy_score(y_a.iloc[te_i], p_cv)))
            fold_f1s.append(float(f1_score(y_a.iloc[te_i], p_cv, average="macro", zero_division=0)))
            fold_bals.append(float(balanced_accuracy_score(y_a.iloc[te_i], p_cv)))

        m_val = _pipe(factory())
        m_val.fit(X_tr, y_tr)
        val_metrics = _evaluate_multiclass(m_val, X_val, y_val, a_labels, compute_calibration=True)

        mean_f1 = float(np.mean(fold_f1s))
        mean_bal = float(np.mean(fold_bals))
        tuning_rows.append(
            {
                "model_name": name,
                "params": params,
                "group_cv_accuracy_mean": float(np.mean(fold_accs)),
                "group_cv_accuracy_std": float(np.std(fold_accs)),
                "group_cv_balanced_acc_mean": mean_bal,
                "group_cv_macro_f1_mean": mean_f1,
                "val_metrics": val_metrics,
            }
        )
        score = mean_f1 + 0.2 * mean_bal
        if score > best_score:
            best_score = score
            best_name = name
            best_factory = factory
            best_params = params

    assert best_factory is not None
    print(f"\n[OBJECTIVE A] Selected model: {best_name}", flush=True)
    print(f"[OBJECTIVE A] Selection score: {best_score:.4f}", flush=True)

# Final Objective A Held-Out Unseen-Disease Evaluation


    # Final Objective A Held-Out Unseen-Disease Evaluation
    eval_spec_model = _pipe(best_factory())
    eval_spec_model.fit(X_tr_val, y_tr_val)
    spec_test_metrics = _evaluate_multiclass(eval_spec_model, X_te, y_te, a_labels, compute_calibration=True)
    y_te_pred = eval_spec_model.predict(X_te)
    cm_spec = confusion_matrix(y_te, y_te_pred, labels=a_labels)
    cls_report_dict = classification_report(y_te, y_te_pred, labels=a_labels, output_dict=True, zero_division=0)
    cls_report_text = classification_report(y_te, y_te_pred, labels=a_labels, zero_division=0)

    cm_path = CANDIDATES_DIR / "confusion_matrix_v2_specialist.png"
    _plot_confusion_matrix(
        cm_spec,
        a_labels,
        cm_path,
        f"Candidate v2 Unseen-Disease Specialist CM (n={len(X_te)}, {best_name})",
    )

    # 50% Symptom-Dropout Stress Test on Held-Out Unseen-Disease Test
    X_drop = X_te.copy()
    mask_drop = rng.rand(*X_drop.shape) < 0.50
    X_drop_masked = X_drop.where(~mask_drop, 0)
    valid_drop = X_drop_masked.sum(axis=1) >= 2
    spec_dropout_metrics = _evaluate_multiclass(
        eval_spec_model,
        X_drop_masked[valid_drop],
        y_te[valid_drop],
        a_labels,
        compute_calibration=True,
    )

    # Confidence Gating Curve & Policy on Unseen-Disease Test
    te_probs = eval_spec_model.predict_proba(X_te)
    sorted_p = np.sort(te_probs, axis=1)
    top1_p = sorted_p[:, -1]
    margins = sorted_p[:, -1] - sorted_p[:, -2]
    correct_te = y_te_pred == y_te.to_numpy()
    sym_cnt_te = X_te.sum(axis=1).to_numpy()

    gate_sweep = []
    for p_thr, m_thr in [(0.35, 0.08), (0.45, 0.12), (0.55, 0.15), (0.65, 0.20)]:
        gm = (sym_cnt_te >= 2) & (top1_p >= p_thr) & (margins >= m_thr)
        gate_sweep.append(
            {
                "min_prob": p_thr,
                "min_margin": m_thr,
                "coverage": round(float(gm.mean()), 4),
                "gated_accuracy": round(float(correct_te[gm].mean()), 4) if gm.any() else None,
            }
        )

    selected_gate_mask = (sym_cnt_te >= 2) & (top1_p >= 0.45) & (margins >= 0.12)
    confidence_policy = {
        "min_recognized_symptoms": 2,
        "min_top_probability": 0.45,
        "min_top2_margin": 0.12,
        "unseen_disease_confident_coverage": float(selected_gate_mask.mean()),
        "unseen_disease_confident_accuracy": (
            float(correct_te[selected_gate_mask].mean()) if selected_gate_mask.any() else None
        ),
        "threshold_sweep": gate_sweep,
    }


        # Final full-data candidate refit — NOT production
    print(
        f"[FINAL REFIT] Starting {best_name} on {len(X_a):,} rows...",
        flush=True,
    )
    refit_start = time.perf_counter()

    staged_specialist_model = _pipe(best_factory())
    staged_specialist_model.fit(X_a, y_a)

    print(
        f"[FINAL REFIT] Completed in {time.perf_counter() - refit_start:.1f} seconds.",
        flush=True,
    )

    # =========================================================
    # OBJECTIVE B: DISEASE-LEVEL CLASSIFICATION (ADEQUATE SUPPORT ONLY >= 50 UNIQUE PROFILES)
    # =========================================================
    X_b = obj_b_df[active_cols]
    y_b = obj_b_df["diseases"]
    b_labels = sorted(y_b.unique().tolist())

    # Naive stratified split (baseline leakage check) vs Vector-Hash-Grouped Split (leakage-guarded)
    skf_b = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
    b_naive_tr, b_naive_te = next(skf_b.split(X_b, y_b))
    # Note: Cross-disease contradictory symptom vectors share _vec_hash, so grouping by _vec_hash
    # prevents ANY identical symptom vector from appearing in both train and test in Objective B!
    sgkf_b = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_SEED)
    b_grp_tr, b_grp_te = next(sgkf_b.split(X_b, y_b, groups=obj_b_df["_vec_hash"]))

    # Fit fast regularized ComplementNB & LogisticRegression for high-cardinality (~300-400 diseases)
    dis_bnb = _pipe(BernoulliNB(alpha=0.5))
    dis_bnb.fit(X_b.iloc[b_grp_tr], y_b.iloc[b_grp_tr])
    obj_b_bnb_metrics = _evaluate_multiclass(
        dis_bnb, X_b.iloc[b_grp_te], y_b.iloc[b_grp_te], b_labels, compute_calibration=True
    )

    dis_cnb = _pipe(ComplementNB(alpha=0.3))
    dis_cnb.fit(X_b.iloc[b_grp_tr], y_b.iloc[b_grp_tr])
    obj_b_cnb_metrics = _evaluate_multiclass(
        dis_cnb, X_b.iloc[b_grp_te], y_b.iloc[b_grp_te], b_labels, compute_calibration=True
    )

    # Measure Objective B 50% symptom-dropout stress test on leakage-guarded test set
    Xb_te_drop = X_b.iloc[b_grp_te].copy()
    mb_drop = rng.rand(*Xb_te_drop.shape) < 0.50
    Xb_te_drop = Xb_te_drop.where(~mb_drop, 0)
    vb = Xb_te_drop.sum(axis=1) >= 2
    obj_b_dropout = _evaluate_multiclass(
        dis_cnb, Xb_te_drop[vb], y_b.iloc[b_grp_te][vb], b_labels, compute_calibration=False
    )

    # Also compare same ComplementNB under naive stratified split (quantifies cross-disease collision shift)
    dis_cnb_naive = _pipe(ComplementNB(alpha=0.3))
    dis_cnb_naive.fit(X_b.iloc[b_naive_tr], y_b.iloc[b_naive_tr])
    naive_vec_collision = float(
        obj_b_df["_vec_hash"].iloc[b_naive_te].isin(set(obj_b_df["_vec_hash"].iloc[b_naive_tr])).mean()
    )
    obj_b_naive_metrics = _evaluate_multiclass(
        dis_cnb_naive, X_b.iloc[b_naive_te], y_b.iloc[b_naive_te], b_labels, compute_calibration=False
    )

    # Cross-dataset DBMI & Emergency Red-Flag Checks
        # Cross-dataset DBMI evaluation (optional)
    try:
        cross_dbmi = _evaluate_cross_dataset_dbmi(eval_spec_model, active_cols)
    except FileNotFoundError as exc:
        print(f"[WARNING] DBMI cross-dataset evaluation skipped: {exc}", flush=True)
        cross_dbmi = {
            "available": False,
            "status": "SKIPPED_MISSING_DATASET",
            "reason": str(exc),
        }

    # Emergency Red-Flag Checks
    emergency_audit = _check_emergency_red_flag_preservation()
    
    trained_at = datetime.now(timezone.utc).isoformat()
    best_cv = next(r for r in tuning_rows if r["model_name"] == best_name)

    metrics_payload: Dict[str, Any] = {
        "label_quality": {
            "label_source": "Kaggle disease-specialty heuristic mapping",
            "mapping_status_included": ["PROPOSED"],
            "reviewer_status": "PENDING_REVIEW",
            "label_type": "heuristic_weak_labels",
            "clinically_validated": False,
            "intended_use": "offline educational ML research only",
            "diagnosis_or_treatment_use": False,
        },
        "candidate_version": CANDIDATE_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "is_production": False,
        "promoted": False,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "dataset_quality_audit": audit_stats,
        "objective_a_specialist_routing": {
            "selected_model": best_name,
            "selected_params": best_params,
            "specialties_evaluated": a_labels,
            "train_val_diseases": len(train_val_dis),
            "held_out_unseen_diseases": len(test_dis),
            "train_val_rows": int(len(X_tr_val)),
            "held_out_test_rows": int(len(X_te)),
            "exact_vector_collision_rate_across_split": round(exact_vector_collision_rate, 4),
            "min_jaccard_distance_mean": round(min_jaccard_mean, 4),
            "baselines": {
                "dummy_most_frequent_test": dummy_test,
                "bernoulli_nb_untuned_test": bnb_test,
            },
            "tuning_results": tuning_rows,
            "group_cv_3fold": {
                "accuracy_mean": best_cv["group_cv_accuracy_mean"],
                "accuracy_std": best_cv["group_cv_accuracy_std"],
                "balanced_accuracy_mean": best_cv["group_cv_balanced_acc_mean"],
                "macro_f1_mean": best_cv["group_cv_macro_f1_mean"],
            },
            "held_out_test_metrics": spec_test_metrics,
            "symptom_dropout_50pct_test": spec_dropout_metrics,
            "confidence_policy": confidence_policy,
            "confusion_matrix": cm_spec.tolist(),
            "classification_report": cls_report_dict,
        },
        "objective_b_disease_subset": {
            "note": (
                f"Filtered from 773 total diseases down to {len(b_labels)} diseases with >= "
                f"{audit_stats['objective_b_min_unique_threshold']} unique mapped profiles; "
                f"{audit_stats['objective_b_excluded_diseases']} rare/unmapped/low-support classes excluded."
            ),
            "eligible_disease_count": len(b_labels),
            "excluded_disease_count": audit_stats["objective_b_excluded_diseases"],
            "vector_grouped_test_collision_rate": 0.0,
            "naive_stratified_test_collision_rate": round(naive_vec_collision, 4),
            "bernoulli_nb_vector_grouped": obj_b_bnb_metrics,
            "complement_nb_vector_grouped": obj_b_cnb_metrics,
            "complement_nb_50pct_dropout": obj_b_dropout,
            "complement_nb_naive_stratified_comparison": obj_b_naive_metrics,
        },
        "cross_dataset_dbmi_compatibility": cross_dbmi,
        "emergency_red_flag_audit": emergency_audit,
        "active_symptom_features": active_cols,
    }

    bundle = {
        "candidate_version": CANDIDATE_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "is_production": False,
        "promoted": False,
        "trained_at": trained_at,
        "random_seed": RANDOM_SEED,
        "active_symptom_cols": active_cols,
        "specialist_labels": a_labels,
        "specialist_model": staged_specialist_model,
        "disease_subset_labels": b_labels,
        "disease_subset_model": dis_cnb,
        "confidence_policy": confidence_policy,
        "metadata": metrics_payload,
    }

    model_out = CANDIDATES_DIR / "triage_pipeline_v2_candidate.joblib"
    metrics_out = CANDIDATES_DIR / "metrics_v2_candidate.json"
    joblib.dump(bundle, model_out)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    _write_reports(metrics_payload, cls_report_text)
    print(
        f"[CANDIDATE v2 SAVED — NOT PROMOTED] Selected={best_name} | "
        f"Unseen-Disease Acc={spec_test_metrics['accuracy']:.4f}, "
        f"BalAcc={spec_test_metrics['balanced_accuracy']:.4f}, "
        f"MacroF1={spec_test_metrics['macro_f1']:.4f}, "
        f"Top3={spec_test_metrics.get('top_3_accuracy', 0):.4f}, "
        f"ECE={spec_test_metrics.get('ece_10bin', 0):.4f}"
    )
    return metrics_payload


def _write_reports(m: Dict[str, Any], cls_text: str) -> None:
    QUALITY_REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    ds = m["dataset_quality_audit"]
    oa = m["objective_a_specialist_routing"]
    ob = m["objective_b_disease_subset"]
    st = oa["held_out_test_metrics"]
    dr = oa["symptom_dropout_50pct_test"]
    cp = oa["confidence_policy"]
    dum = oa["baselines"]["dummy_most_frequent_test"]
    bnb = oa["baselines"]["bernoulli_nb_untuned_test"]
    cross = m["cross_dataset_dbmi_compatibility"]
        # Recover classification report from saved metrics when needed.
    if not cls_text.strip():
        saved_report = oa.get("classification_report", {})
        report_rows = []

        for label, values in saved_report.items():
            if isinstance(values, dict) and "precision" in values:
                report_rows.append(
                    f"{label:35} "
                    f"{values['precision']:>9.2f} "
                    f"{values['recall']:>9.2f} "
                    f"{values['f1-score']:>9.2f} "
                    f"{values['support']:>9.0f}"
                )

        cls_text = (
            "Specialty                              precision    recall  "
            "f1-score   support\n\n"
            + "\n".join(report_rows)
        )

    quality_lines = [
        "# MediSense AI — Phase 2 Kaggle Dataset Quality Audit Report",
        "",
        f"- **Generated (UTC):** `{m['trained_at']}`",
        "- **Source File (Untouched on Disk):** `data/kaggle_diseases_symptoms/Final_Augmented_dataset_Diseases_and_Symptoms.csv`",
        f"- **Raw Dimensions:** `{ds['raw_rows']:,}` rows × `{ds['raw_columns']}` columns (`{ds['raw_symptom_columns']}` binary symptoms + `diseases` target)",
        f"- **Missing Values:** `{ds['missing_values_total']}` | **Zero-Symptom Rows:** `{ds['zero_symptom_rows']}`",
        f"- **Constant-Zero Columns Dropped (Candidate Training Only):** `{ds['constant_zero_columns_count']}` (leaving `{ds['active_symptom_columns_count']}` active features)",
        f"- **Duplicate Columns Kept Separate:** `{ds['regurgitation_columns_kept_separate']}` (not silently merged)",
        f"- **Exact Duplicate Rows Removed:** `{ds['exact_duplicate_rows_removed']:,}` -> `{ds['unique_disease_symptom_profiles']:,}` unique `(diseases, symptoms)` profiles",
        f"- **Class Imbalance Across 773 Diseases:** `{ds['raw_class_imbalance_ratio']}×` (`{ds['dedup_classes_with_single_profile']}` diseases have only 1 unique profile; `{ds['dedup_classes_lt5_profiles']}` have <5)",
        f"- **Contradictory Identical Symptom Vectors:** `{ds['contradictory_identical_symptom_vector_groups']:,}` distinct symptom vectors map identically to >1 disease (`{ds['contradictory_rows_involved']:,}` unique profiles involved)",
        "",
        "## Constant-Zero Columns Excluded From Candidate Features",
        "",
        ", ".join(f"`{c}`" for c in ds["constant_zero_columns"]),
    ]
    QUALITY_REPORT_MD.write_text("\n".join(quality_lines), encoding="utf-8")

    eval_lines = [
        "# MediSense AI — Phase 2 Candidate v2 Model Evaluation Report (NOT PROMOTED)",
        "",
        f"- **Candidate Version:** `{m['candidate_version']}` | **Taxonomy:** `{m['taxonomy_version']}` | **Production Status:** `is_production=False` (v1.1.0 untouched)",
        f"- **Trained At (UTC):** `{m['trained_at']}` | **Random Seed:** `{m['random_seed']}`",
        "",
        "## 1. Objective A — Expanded Specialist Routing (Unseen-Disease Evaluation)",
        "",
        f"- **Evaluated Departments:** `{len(oa['specialties_evaluated'])}` (excluding `Unmapped / Clinical Review Required`)",
        f"- **Split:** Disease-Grouped `StratifiedGroupKFold(n_splits=3)` -> Train+Val `{oa['train_val_rows']:,}` rows (`{oa['train_val_diseases']}` diseases) | Held-Out Unseen-Disease Test `{oa['held_out_test_rows']:,}` rows (`{oa['held_out_unseen_diseases']}` unseen diseases)",
        f"- **Zero Shared Diseases Between Train+Val & Test:** Verified (`0` shared)",
        f"- **Cross-Disease Identical-Vector Collision Rate in Test:** `{oa['exact_vector_collision_rate_across_split']*100:.2f}%` | **Mean Min Jaccard Distance (sample):** `{oa['min_jaccard_distance_mean']:.4f}`",
        "",
        "| Model | 3-Fold Group CV Acc | 3-Fold Group CV Macro-F1 | Val Acc | Val Macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in oa["tuning_results"]:
        vm = row["val_metrics"]
        eval_lines.append(
            f"| {row['model_name']} | {row['group_cv_accuracy_mean']:.4f} ± {row['group_cv_accuracy_std']:.3f} | "
            f"{row['group_cv_macro_f1_mean']:.4f} | {vm['accuracy']:.4f} | {vm['macro_f1']:.4f} |"
        )
    eval_lines.extend(
        [
            "",
            f"**Selected Candidate Specialist Model:** `{oa['selected_model']}`",
            "",
            "| Scenario / Baseline (Unseen-Disease Test) | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Top-3 Acc | Log Loss | ECE (10-bin) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| Baseline: Dummy Most Frequent | {dum['accuracy']:.4f} | {dum['balanced_accuracy']:.4f} | {dum['macro_f1']:.4f} | {dum['weighted_f1']:.4f} | — | {dum.get('log_loss', 0):.4f} | {dum.get('ece_10bin', 0):.4f} |",
            f"| Baseline: Untuned BernoulliNB | {bnb['accuracy']:.4f} | {bnb['balanced_accuracy']:.4f} | {bnb['macro_f1']:.4f} | {bnb['weighted_f1']:.4f} | {bnb.get('top_3_accuracy', 0):.4f} | {bnb.get('log_loss', 0):.4f} | {bnb.get('ece_10bin', 0):.4f} |",
            f"| **Candidate ({oa['selected_model']}) — Unseen Diseases** | **{st['accuracy']:.4f}** | **{st['balanced_accuracy']:.4f}** | **{st['macro_f1']:.4f}** | **{st['weighted_f1']:.4f}** | **{st.get('top_3_accuracy', 0):.4f}** | **{st.get('log_loss', 0):.4f}** | **{st.get('ece_10bin', 0):.4f}** |",
            f"| **Candidate — 50% Symptom-Dropout Stress Test (n={dr['n_samples']:,})** | **{dr['accuracy']:.4f}** | **{dr['balanced_accuracy']:.4f}** | **{dr['macro_f1']:.4f}** | **{dr['weighted_f1']:.4f}** | **{dr.get('top_3_accuracy', 0):.4f}** | {dr.get('log_loss', 0):.4f} | {dr.get('ece_10bin', 0):.4f} |",
            "",
            "### Confidence Gating Threshold Sweep (Unseen-Disease Test, min symptoms >= 2)",
            "",
            "| Min Top-1 Prob | Min Margin | Coverage | Gated Accuracy |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for gs in cp["threshold_sweep"]:
        acc_s = f"{gs['gated_accuracy']*100:.2f}%" if gs["gated_accuracy"] is not None else "N/A"
        eval_lines.append(f"| {gs['min_prob']:.2f} | {gs['min_margin']:.2f} | {gs['coverage']*100:.2f}% | {acc_s} |")

    cnb_g = ob["complement_nb_vector_grouped"]
    cnb_d = ob["complement_nb_50pct_dropout"]
    cnb_n = ob["complement_nb_naive_stratified_comparison"]
    eval_lines.extend(
        [
            "",
            "### Per-Specialty Held-Out Classification Report",
            "",
            "```text",
            cls_text.strip(),
            "```",
            "",
            "## 2. Objective B — Curated Adequate-Support Disease Classification",
            "",
            f"- {ob['note']}",
            "- **Leakage Control:** Splits grouped by symptom-vector hash (`0.0%` identical symptom-vector collision between train and test vs `{:.2f}%` under naive stratified split).".format(ob["naive_stratified_test_collision_rate"] * 100),
            "",
            "| Evaluation Split | Accuracy | Balanced Acc | Macro-F1 | Top-3 Acc |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| ComplementNB — Vector-Grouped (Zero Vector Overlap) | {cnb_g['accuracy']:.4f} | {cnb_g['balanced_accuracy']:.4f} | {cnb_g['macro_f1']:.4f} | {cnb_g.get('top_3_accuracy', 0):.4f} |",
            f"| ComplementNB — 50% Symptom-Dropout Stress Test | {cnb_d['accuracy']:.4f} | {cnb_d['balanced_accuracy']:.4f} | {cnb_d['macro_f1']:.4f} | {cnb_d.get('top_3_accuracy', 0):.4f} |",
            f"| ComplementNB — Naive Stratified Split (Comparison) | {cnb_n['accuracy']:.4f} | {cnb_n['balanced_accuracy']:.4f} | {cnb_n['macro_f1']:.4f} | {cnb_n.get('top_3_accuracy', 0):.4f} |",
            "",
                        f"| ComplementNB — Naive Stratified Split (Comparison) | {cnb_n['accuracy']:.4f} | {cnb_n['balanced_accuracy']:.4f} | {cnb_n['macro_f1']:.4f} | {cnb_n.get('top_3_accuracy', 0):.4f} |",
            "",
            "## 3. Cross-Dataset Compatibility & Emergency Safety",
            "",
            (
                f"- **DBMI Profiles Evaluated:** `{cross['dbmi_profiles_evaluated']}`"
                if cross.get("available")
                else f"- **DBMI Evaluation:** SKIPPED — {cross.get('status', 'UNAVAILABLE')}"
            ),
            (
                f"- **Exact 8-Dept Agreement:** `{cross['exact_8dept_agreement_under_20dept_shift']:.4f}` | "
                f"**Top-3 Specialist Hit Rate:** `{cross['top3_specialist_hit_rate']}`"
                if cross.get("available")
                else f"- **DBMI Skip Reason:** {cross.get('reason', 'Dataset unavailable')}"
            ),
            (
                f"- **Mean DBMI Symptoms Mapped to Kaggle:** `{cross['mean_dbmi_symptoms_mapped_to_kaggle']}`"
                if cross.get("available")
                else ""
            ),
            f"- **Emergency Red-Flag Escalation Preserved:** `{m['emergency_red_flag_audit']['all_red_flags_triggered']}` (Emergency never exposed as an ordinary predictive class: `{m['emergency_red_flag_audit']['emergency_kept_out_of_predictive_classes']}`)",
            "",
       
        ]
    )
    EVAL_REPORT_MD.write_text("\n".join(eval_lines), encoding="utf-8")
    (CANDIDATES_DIR / "CANDIDATE_EVALUATION_REPORT_v2.md").write_text("\n".join(eval_lines), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate_candidates()
