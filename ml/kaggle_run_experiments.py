"""Phase 2.3 Isolated Kaggle Candidate Experiments (EXP-A & EXP-B).

STRICTLY ISOLATED EXPERIMENTAL EVALUATION:
- Reads exclusively from data/processed/kaggle_staging/ prepared in Phase 2.2.
- Does NOT modify production files, triage_pipeline_v1.joblib (v1.1.0), SQLite, Flask, Streamlit, or raw CSVs.
- Does NOT run or promote disease-to-specialist routing (all 773 mappings stay PENDING_REVIEW).
- Saves all candidate models, confusion outputs, per-class CSVs, and metrics JSONs under ml/artifacts/candidates/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.base import clone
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
from sklearn.naive_bayes import BernoulliNB, ComplementNB
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STAGING_DIR = PROJECT_ROOT / "data" / "processed" / "kaggle_staging"
CANDIDATES_DIR = PROJECT_ROOT / "ml" / "artifacts" / "candidates"
RANDOM_SEED = 42

META_COLS = {
    "diseases",
    "vec_hash",
    "is_ambiguous_vector",
    "split_all_vec_grouped",
    "eligible_ge10",
    "eligible_ge20",
    "eligible_ge50",
    "split_ge10",
}


def _expected_calibration_error(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label 10-bin Expected Calibration Error (ECE)."""
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(conf), 1)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def _evaluate_split(
    pipe: Pipeline,
    X: np.ndarray,
    y_true: np.ndarray,
    labels: List[str],
    label_to_idx: Dict[str, int],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray | None]:
    """Run timed prediction & compute comprehensive classification, top-k, and calibration metrics."""
    t0 = time.perf_counter()
    y_pred = pipe.predict(X)
    proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
    inf_sec = time.perf_counter() - t0

    n = max(len(y_true), 1)
    metrics: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "inference_seconds": round(inf_sec, 4),
        "ms_per_sample": round(1000.0 * inf_sec / n, 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }

    if proba is not None:
        model_classes = list(pipe.classes_)
        if model_classes != labels:
            aligned = np.zeros((len(proba), len(labels)), dtype=np.float64)
            cls_map = {c: i for i, c in enumerate(model_classes)}
            for j, lbl in enumerate(labels):
                if lbl in cls_map:
                    aligned[:, j] = proba[:, cls_map[lbl]]
            row_sums = aligned.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0.0] = 1.0
            proba_aligned = aligned / row_sums
        else:
            proba_aligned = np.asarray(proba, dtype=np.float64)

        y_idx = np.array([label_to_idx[str(lbl)] for lbl in y_true], dtype=np.int64)
        metrics["top_3_accuracy"] = round(float(top_k_accuracy_score(y_idx, proba_aligned, k=3, labels=np.arange(len(labels)))), 4)
        metrics["top_5_accuracy"] = round(float(top_k_accuracy_score(y_idx, proba_aligned, k=5, labels=np.arange(len(labels)))), 4)
        metrics["log_loss"] = round(float(log_loss(y_idx, np.clip(proba_aligned, 1e-15, 1.0), labels=np.arange(len(labels)))), 4)
        metrics["ece_10bin"] = round(_expected_calibration_error(y_idx, proba_aligned), 4)
        return metrics, y_pred, proba_aligned

    return metrics, y_pred, None


def _build_candidate_models() -> List[Tuple[str, Any]]:
    return [
        ("DummyMostFrequent", DummyClassifier(strategy="most_frequent")),
        ("ComplementNB_alpha0.5", ComplementNB(alpha=0.5)),
        ("BernoulliNB_alpha1.0", BernoulliNB(alpha=1.0)),
        (
            "LogisticRegression_Balanced_C0.25",
            LogisticRegression(
                C=0.25,
                class_weight="balanced",
                max_iter=200,
                tol=1e-3,
                solver="lbfgs",
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "RandomForest_Balanced_100_d32",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=32,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            ),
        ),
    ]


def _render_top20_confusion_png(
    cm: np.ndarray,
    labels: List[str],
    y_true: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """Render confusion matrix for the 20 most frequent classes in held-out test using Pillow."""
    vc = pd.Series(y_true).value_counts()
    top_names = vc.head(20).index.tolist()
    lbl_to_i = {l: i for i, l in enumerate(labels)}
    idxs = [lbl_to_i[n] for n in top_names if n in lbl_to_i]
    sub_cm = cm[np.ix_(idxs, idxs)]
    n = len(top_names)

    left_m, top_m, cell, right_m, bot_m = 210, 60, 28, 25, 175
    w = left_m + n * cell + right_m
    h = top_m + n * cell + bot_m
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((16, 16), title, fill=(41, 75, 56))
    max_v = max(int(sub_cm.max()), 1)

    for i in range(n):
        draw.text((10, top_m + i * cell + 7), top_names[i][:28], fill=(48, 75, 57))
        for j in range(n):
            v = int(sub_cm[i, j])
            x0, y0 = left_m + j * cell, top_m + i * cell
            x1, y1 = x0 + cell - 2, y0 + cell - 2
            ratio = v / max_v
            r = int(242 - ratio * 176)
            g = int(247 - ratio * 140)
            b = int(240 - ratio * 165)
            draw.rectangle([x0, y0, x1, y1], fill=(r, g, b), outline=(210, 224, 212))
            if v > 0:
                tc = (255, 255, 255) if ratio > 0.55 else (35, 56, 41)
                draw.text((x0 + 4, y0 + 7), str(v), fill=tc)
        draw.text((left_m + i * cell + 4, top_m + n * cell + 6), f"C{i+1}", fill=(48, 75, 57))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _run_exp_a_benchmark(
    df_single: pd.DataFrame,
    feat_cols: List[str],
    threshold_col: str,
    threshold_name: str,
    total_diseases_all: int,
) -> Tuple[Dict[str, Any], Pipeline, List[str]]:
    """Run all 5 candidate algorithms strictly on one support tier."""
    sub = df_single[df_single[threshold_col] == 1].copy()
    tr = sub[sub["split_ge10"] == "train"]
    va = sub[sub["split_ge10"] == "validation"]
    te = sub[sub["split_ge10"] == "test"]

    # Leakage invariant verification before training
    tr_v = set(tr["vec_hash"])
    va_v = set(va["vec_hash"])
    te_v = set(te["vec_hash"])
    assert not (tr_v & va_v) and not (tr_v & te_v) and not (va_v & te_v), f"Leakage in {threshold_name}!"

    labels = sorted(sub["diseases"].unique().tolist())
    lbl_to_idx = {l: i for i, l in enumerate(labels)}

    X_tr = tr[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr["diseases"].to_numpy()
    X_va = va[feat_cols].to_numpy(dtype=np.float32)
    y_va = va["diseases"].to_numpy()
    X_te = te[feat_cols].to_numpy(dtype=np.float32)
    y_te = te["diseases"].to_numpy()

    candidates = _build_candidate_models()
    model_results: List[Dict[str, Any]] = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for m_name, clf in candidates:
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("clf", clone(clf)),
        ])
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - t0

        # Train (overfitting check), Validation (selection), Test (final evaluation)
        tr_m, _, _ = _evaluate_split(pipe, X_tr, y_tr, labels, lbl_to_idx)
        va_m, _, _ = _evaluate_split(pipe, X_va, y_va, labels, lbl_to_idx)
        te_m, y_te_pred, y_te_proba = _evaluate_split(pipe, X_te, y_te, labels, lbl_to_idx)

        size_bytes = len(pickle.dumps(pipe, protocol=pickle.HIGHEST_PROTOCOL))
        fitted_pipes[m_name] = pipe

        model_results.append(
            {
                "model_name": m_name,
                "fit_seconds": round(fit_sec, 4),
                "serialized_size_bytes": size_bytes,
                "serialized_size_mb": round(size_bytes / (1024 * 1024), 3),
                "train_metrics": {
                    "accuracy": tr_m["accuracy"],
                    "macro_f1": tr_m["macro_f1"],
                },
                "validation_metrics": va_m,
                "test_metrics": te_m,
                "overfitting_gap": {
                    "train_minus_val_accuracy": round(tr_m["accuracy"] - va_m["accuracy"], 4),
                    "train_minus_val_macro_f1": round(tr_m["macro_f1"] - va_m["macro_f1"], 4),
                },
            }
        )

    # Select winning model strictly on VALIDATION macro_f1 (tie-break: balanced_accuracy)
    ranked = sorted(
        model_results,
        key=lambda r: (r["validation_metrics"]["macro_f1"], r["validation_metrics"]["balanced_accuracy"]),
        reverse=True,
    )
    best_name = ranked[0]["model_name"]
    best_pipe = fitted_pipes[best_name]

    # Save best isolated candidate artifact
    best_model_path = CANDIDATES_DIR / f"exp_a_{threshold_name}_best_model.joblib"
    joblib.dump(
        {
            "candidate_version": f"2.3.0-exp-a-{threshold_name}",
            "is_production": False,
            "promoted": False,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "random_seed": RANDOM_SEED,
            "threshold_name": threshold_name,
            "selected_model_name": best_name,
            "feature_cols": feat_cols,
            "classes": labels,
            "pipeline": best_pipe,
        },
        best_model_path,
        compress=3,
    )
    saved_bytes = best_model_path.stat().st_size
    ranked[0]["joblib_compressed_mb"] = round(saved_bytes / (1024 * 1024), 3)

    # Detailed per-class recall & confusion analysis on held-out TEST for the validation-selected best model
    y_te_pred_best = best_pipe.predict(X_te)
    rep_dict = classification_report(y_te, y_te_pred_best, labels=labels, output_dict=True, zero_division=0)
    per_class_rows = [
        {
            "disease": lbl,
            "test_support": int(rep_dict[lbl]["support"]),
            "precision": round(float(rep_dict[lbl]["precision"]), 4),
            "recall": round(float(rep_dict[lbl]["recall"]), 4),
            "f1_score": round(float(rep_dict[lbl]["f1-score"]), 4),
        }
        for lbl in labels
    ]
    per_class_df = pd.DataFrame(per_class_rows).sort_values(["recall", "test_support"], ascending=[True, False])
    per_class_csv = CANDIDATES_DIR / f"exp_a_per_class_recall_{threshold_name}.csv"
    per_class_df.to_csv(per_class_csv, index=False)

    recalls = per_class_df["recall"].to_numpy()
    recall_summary = {
        "min": round(float(recalls.min()), 4),
        "p25": round(float(np.percentile(recalls, 25)), 4),
        "median": round(float(np.median(recalls)), 4),
        "mean": round(float(np.mean(recalls)), 4),
        "p75": round(float(np.percentile(recalls, 75)), 4),
        "max": round(float(recalls.max()), 4),
        "classes_zero_recall": int((recalls == 0.0).sum()),
        "classes_lt_50_recall": int((recalls < 0.5).sum()),
        "classes_ge_90_recall": int((recalls >= 0.9).sum()),
        "lowest_5_recall_classes": per_class_df.head(5).to_dict(orient="records"),
    }

    cm = confusion_matrix(y_te, y_te_pred_best, labels=labels)
    diag_sum = int(np.trace(cm))
    total_te = int(cm.sum())
    np.fill_diagonal(cm, 0)
    nz_r, nz_c = np.nonzero(cm)
    conf_pairs = [
        {
            "true_disease": labels[r],
            "predicted_disease": labels[c],
            "error_count": int(cm[r, c]),
        }
        for r, c in zip(nz_r, nz_c)
    ]
    conf_pairs.sort(key=lambda x: x["error_count"], reverse=True)
    conf_csv = CANDIDATES_DIR / f"exp_a_top_confusions_{threshold_name}.csv"
    pd.DataFrame(conf_pairs[:200]).to_csv(conf_csv, index=False)

    # Restore diagonal before PNG render on top-20 frequent test classes for >=50
    if threshold_name == "ge50":
        cm_full = confusion_matrix(y_te, y_te_pred_best, labels=labels)
        _render_top20_confusion_png(
            cm_full,
            labels,
            y_te,
            CANDIDATES_DIR / "confusion_matrix_exp_a_ge50_top20.png",
            f"EXP-A (>=50) Held-Out Test Top-20 Classes Confusion Matrix ({best_name})",
        )

    summary = {
        "benchmark": threshold_name,
        "eligible_diseases": len(labels),
        "excluded_diseases_from_773": total_diseases_all - len(labels),
        "train_rows": int(len(tr)),
        "validation_rows": int(len(va)),
        "test_rows": int(len(te)),
        "zero_vector_overlap_verified": True,
        "selection_criterion": "Validation Macro-F1",
        "selected_model_name": best_name,
        "best_model_artifact": str(best_model_path),
        "all_models_comparison": model_results,
        "best_model_per_class_recall_summary": recall_summary,
        "best_model_confusion_summary": {
            "correct_predictions": diag_sum,
            "total_errors": total_te - diag_sum,
            "unique_error_pairs": len(conf_pairs),
            "top_10_confusions": conf_pairs[:10],
            "top_confusions_csv": str(conf_csv),
        },
        "per_class_recall_csv": str(per_class_csv),
    }
    return summary, best_pipe, labels


def _run_exp_b_ambiguity(
    ambig_df: pd.DataFrame,
    ambig_summary: pd.DataFrame,
    feat_cols: List[str],
    models_to_stress: List[Tuple[str, Pipeline, List[str], np.ndarray]],
) -> Dict[str, Any]:
    """Evaluate EXP-B strictly on the 12,634 multi-disease conflicting symptom vectors."""
    # Group conflicting rows to 1 representative feature vector per vec_hash (12,634 unique vectors)
    rep_df = ambig_df.drop_duplicates(subset=["vec_hash"]).set_index("vec_hash")
    ordered_hashes = ambig_summary["vec_hash"].tolist()
    rep_df = rep_df.loc[ordered_hashes]
    X_ambig = rep_df[feat_cols].to_numpy(dtype=np.float32)

    true_sets: List[set[str]] = [
        set(s.split(" | ")) for s in ambig_summary["diseases_list"].tolist()
    ]
    n_true_diseases = ambig_summary["num_diseases"].to_numpy()
    crosses_spec = ambig_summary["crosses_specialty_boundary"].to_numpy()

    def _size_bucket(n: int) -> str:
        if n == 2:
            return "2_diseases"
        if n <= 4:
            return "3_to_4_diseases"
        if n <= 9:
            return "5_to_9_diseases"
        return "10_plus_diseases"

    buckets = np.array([_size_bucket(int(n)) for n in n_true_diseases])
    gates = [
        ("gate_p45_m12", 0.45, 0.12),
        ("gate_p65_m15", 0.65, 0.15),
        ("gate_p75_m20", 0.75, 0.20),
        ("gate_p85_m25", 0.85, 0.25),
        ("gate_p90_m30", 0.90, 0.30),
    ]

    results: Dict[str, Any] = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_conflicting_vectors": int(len(X_ambig)),
        "total_conflicting_rows": int(len(ambig_df)),
        "group_size_counts": pd.Series(buckets).value_counts().to_dict(),
        "candidates_tested": {},
    }

    sample_export_added = False
    for tag, pipe, classes, X_test_ref in models_to_stress:
        cls_arr = np.array(classes)
        class_set = set(classes)
        t0 = time.perf_counter()
        probs = pipe.predict_proba(X_ambig)
        inf_sec = time.perf_counter() - t0

        # Compare confidence distribution against clean unambiguous held-out test cases
        probs_ref = pipe.predict_proba(X_test_ref)
        ref_order = np.sort(probs_ref, axis=1)[:, ::-1]
        ref_top1 = ref_order[:, 0]
        ref_margin = ref_order[:, 0] - ref_order[:, 1]

        order_idx = np.argsort(probs, axis=1)[:, ::-1]
        sorted_probs = np.take_along_axis(probs, order_idx, axis=1)
        top1_prob = sorted_probs[:, 0]
        top2_prob = sorted_probs[:, 1]
        margin = top1_prob - top2_prob

        # Shannon entropy in bits
        p_clip = np.clip(probs, 1e-15, 1.0)
        entropy_bits = -np.sum(p_clip * np.log2(p_clip), axis=1)

        top1_names = cls_arr[order_idx[:, 0]]
        top3_names = cls_arr[order_idx[:, :3]]
        top5_names = cls_arr[order_idx[:, :5]]

        n_vec = len(X_ambig)
        has_any_supported_label = np.zeros(n_vec, dtype=bool)
        top1_in_set = np.zeros(n_vec, dtype=bool)
        top3_any = np.zeros(n_vec, dtype=bool)
        top5_any = np.zeros(n_vec, dtype=bool)
        top3_recall_vec = np.zeros(n_vec, dtype=float)
        top5_recall_vec = np.zeros(n_vec, dtype=float)

        for i in range(n_vec):
            yset = true_sets[i]
            supported = yset & class_set
            has_any_supported_label[i] = len(supported) > 0
            top1_in_set[i] = top1_names[i] in yset
            t3_set = set(top3_names[i])
            t5_set = set(top5_names[i])
            hit3 = len(t3_set & yset)
            hit5 = len(t5_set & yset)
            top3_any[i] = hit3 > 0
            top5_any[i] = hit5 > 0
            top3_recall_vec[i] = hit3 / max(len(yset), 1)
            top5_recall_vec[i] = hit5 / max(len(yset), 1)

        # Threshold sweep on confidence gate
        gate_metrics = []
        for gname, min_p, min_m in gates:
            accepted = (top1_prob >= min_p) & (margin >= min_m)
            abstained = ~accepted
            false_conf_wrong = accepted & (~top1_in_set)
            acc_cnt = int(accepted.sum())
            gate_metrics.append({
                "gate": gname,
                "min_top1_prob": min_p,
                "min_top2_margin": min_m,
                "abstention_coverage_pct": round(100.0 * float(abstained.mean()), 2),
                "false_certainty_accepted_pct": round(100.0 * float(accepted.mean()), 2),
                "false_certainty_accepted_count": acc_cnt,
                "false_confident_wrong_disease_pct_of_all": round(100.0 * float(false_conf_wrong.mean()), 2),
                "wrong_disease_pct_within_accepted": round(100.0 * float(false_conf_wrong.sum()) / max(acc_cnt, 1), 2) if acc_cnt else 0.0,
            })

        # Breakdown by shared-vector group size
        bucket_breakdown = {}
        for bname in ("2_diseases", "3_to_4_diseases", "5_to_9_diseases", "10_plus_diseases"):
            m_b = buckets == bname
            if not m_b.any():
                continue
            acc_p65 = (top1_prob[m_b] >= 0.65) & (margin[m_b] >= 0.15)
            bucket_breakdown[bname] = {
                "vectors_count": int(m_b.sum()),
                "top1_in_true_set_pct": round(100.0 * float(top1_in_set[m_b].mean()), 2),
                "top3_set_recall_pct": round(100.0 * float(top3_recall_vec[m_b].mean()), 2),
                "top5_set_recall_pct": round(100.0 * float(top5_recall_vec[m_b].mean()), 2),
                "top3_any_hit_pct": round(100.0 * float(top3_any[m_b].mean()), 2),
                "top5_any_hit_pct": round(100.0 * float(top5_any[m_b].mean()), 2),
                "mean_top1_prob": round(float(top1_prob[m_b].mean()), 4),
                "mean_top2_margin": round(float(margin[m_b].mean()), 4),
                "abstention_pct_at_p65_m15": round(100.0 * float((~acc_p65).mean()), 2),
            }

        results["candidates_tested"][tag] = {
            "num_model_classes": len(classes),
            "inference_seconds": round(inf_sec, 4),
            "vectors_with_at_least_1_model_class": int(has_any_supported_label.sum()),
            "top1_in_true_set_pct": round(100.0 * float(top1_in_set.mean()), 2),
            "top3_set_recall_pct": round(100.0 * float(top3_recall_vec.mean()), 2),
            "top5_set_recall_pct": round(100.0 * float(top5_recall_vec.mean()), 2),
            "top3_any_hit_pct": round(100.0 * float(top3_any.mean()), 2),
            "top5_any_hit_pct": round(100.0 * float(top5_any.mean()), 2),
            "confidence_distribution_ambiguous": {
                "top1_prob_mean": round(float(top1_prob.mean()), 4),
                "top1_prob_p10": round(float(np.percentile(top1_prob, 10)), 4),
                "top1_prob_median": round(float(np.median(top1_prob)), 4),
                "top1_prob_p75": round(float(np.percentile(top1_prob, 75)), 4),
                "top1_prob_p90": round(float(np.percentile(top1_prob, 90)), 4),
                "top2_margin_mean": round(float(margin.mean()), 4),
                "top2_margin_median": round(float(np.median(margin)), 4),
                "pct_margin_lt_0.12": round(100.0 * float((margin < 0.12).mean()), 2),
                "mean_shannon_entropy_bits": round(float(entropy_bits.mean()), 4),
            },
            "confidence_distribution_unambiguous_test_ref": {
                "top1_prob_mean": round(float(ref_top1.mean()), 4),
                "top1_prob_median": round(float(np.median(ref_top1)), 4),
                "top2_margin_mean": round(float(ref_margin.mean()), 4),
                "top2_margin_median": round(float(np.median(ref_margin)), 4),
                "pct_margin_lt_0.12": round(100.0 * float((ref_margin < 0.12).mean()), 2),
            },
            "abstention_threshold_sweep": gate_metrics,
            "group_size_breakdown": bucket_breakdown,
        }

        if not sample_export_added and tag == "ge10":
            sample_export_added = True
            sample_rows = []
            for i in range(min(100, n_vec)):
                sample_rows.append({
                    "vec_hash": ordered_hashes[i],
                    "num_true_diseases": int(n_true_diseases[i]),
                    "crosses_proposed_specialty": bool(crosses_spec[i]),
                    "active_symptoms": ambig_summary.loc[i, "active_symptoms"],
                    "true_diseases_sample": " | ".join(sorted(true_sets[i])[:5]),
                    "top1_pred": str(top1_names[i]),
                    "top1_prob": round(float(top1_prob[i]), 4),
                    "top2_margin": round(float(margin[i]), 4),
                    "top1_in_true_set": bool(top1_in_set[i]),
                    "top3_set_recall": round(float(top3_recall_vec[i]), 4),
                    "top5_set_recall": round(float(top5_recall_vec[i]), 4),
                })
            pd.DataFrame(sample_rows).to_csv(
                CANDIDATES_DIR / "exp_b_ambiguity_vector_predictions_sample.csv",
                index=False,
            )

    return results


def main() -> None:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    df_single = pd.read_csv(STAGING_DIR / "kaggle_single_label_eligible.csv.gz")
    ambig_df = pd.read_csv(STAGING_DIR / "kaggle_ambiguous_conflicts.csv.gz")
    ambig_summary = pd.read_csv(STAGING_DIR / "kaggle_ambiguity_vector_summary.csv")
    prep_stats = json.loads((STAGING_DIR / "kaggle_preprocessing_stats.json").read_text(encoding="utf-8"))
    total_diseases_all = int(prep_stats["total_diseases_preserved"])

    feat_cols = [c for c in df_single.columns if c not in META_COLS]

    benchmarks = [
        ("eligible_ge10", "ge10"),
        ("eligible_ge20", "ge20"),
        ("eligible_ge50", "ge50"),
    ]
    exp_a_summaries: Dict[str, Any] = {}
    stress_models: List[Tuple[str, Pipeline, List[str], np.ndarray]] = []

    for thr_col, thr_tag in benchmarks:
        print(f"=== Running EXP-A ({thr_tag}) ===")
        summ, best_pipe, classes = _run_exp_a_benchmark(
            df_single, feat_cols, thr_col, thr_tag, total_diseases_all
        )
        exp_a_summaries[thr_tag] = summ
        if thr_tag in {"ge10", "ge50"}:
            sub_te = df_single[(df_single[thr_col] == 1) & (df_single["split_ge10"] == "test")]
            stress_models.append((thr_tag, best_pipe, classes, sub_te[feat_cols].to_numpy(dtype=np.float32)))

    print("=== Running EXP-B (Ambiguity & Abstention Stress Test) ===")
    exp_b_results = _run_exp_b_ambiguity(ambig_df, ambig_summary, feat_cols, stress_models)

    full_out = {
        "phase": "2.3-isolated-kaggle-experiments",
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "is_production": False,
        "promoted": False,
        "production_v1_1_0_untouched": True,
        "exp_a_benchmarks": exp_a_summaries,
        "exp_b_ambiguity_stress": exp_b_results,
    }
    (CANDIDATES_DIR / "exp_phase2_3_results.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    (CANDIDATES_DIR / "exp_b_ambiguity_stress_results.json").write_text(json.dumps(exp_b_results, indent=2), encoding="utf-8")
    print("PHASE 2.3 EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
