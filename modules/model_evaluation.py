"""Real model evaluation utilities and safe artifact loading for SER models."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from config import EVAL_METRICS_PATH, SER_MODEL_PATH


@lru_cache(maxsize=1)
def probe_model_evaluation() -> tuple[bool, str]:
    """Safely check whether scikit-learn evaluation metrics load in this environment."""
    try:
        from sklearn.metrics import (  # noqa: F401
            accuracy_score,
            classification_report,
            confusion_matrix,
            precision_recall_fscore_support,
        )

        return True, "scikit-learn metrics ready"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _evaluate_with_numpy_fallback(
    y_true_arr: np.ndarray,
    y_pred_arr: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    """Deterministic pure-NumPy fallback when scikit-learn metrics DLLs are blocked."""
    n = len(y_true_arr)
    acc = float(np.mean(y_true_arr == y_pred_arr)) if n > 0 else 0.0

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for yt, yp in zip(y_true_arr, y_pred_arr):
        i = label_to_idx.get(str(yt))
        j = label_to_idx.get(str(yp))
        if i is not None and j is not None:
            cm[i, j] += 1

    per_class = []
    precisions = []
    recalls = []
    f1s = []
    supports = []

    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(y_true_arr == label))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)
        per_class.append(
            {
                "emotion": label,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "support": support,
            }
        )

    total_sup = sum(supports)
    p_macro = float(np.mean(precisions)) if precisions else 0.0
    r_macro = float(np.mean(recalls)) if recalls else 0.0
    f1_macro = float(np.mean(f1s)) if f1s else 0.0

    if total_sup > 0:
        p_weighted = float(sum(p * s for p, s in zip(precisions, supports)) / total_sup)
        r_weighted = float(sum(r * s for r, s in zip(recalls, supports)) / total_sup)
        f1_weighted = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup)
    else:
        p_weighted = r_weighted = f1_weighted = 0.0

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(p_macro, 4),
        "recall_macro": round(r_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(p_weighted, 4),
        "recall_weighted": round(r_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "sample_count": int(n),
    }


def evaluate_predictions(
    y_true: np.ndarray | list[str],
    y_pred: np.ndarray | list[str],
    labels: list[str],
) -> dict[str, Any]:
    """Compute real classification metrics, falling back to pure NumPy if sklearn is blocked."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    try:
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            precision_recall_fscore_support,
        )
    except Exception:
        return _evaluate_with_numpy_fallback(y_true_arr, y_pred_arr, labels)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    per_class = []
    for label in labels:
        entry = report_dict.get(label, {})
        per_class.append(
            {
                "emotion": label,
                "precision": round(float(entry.get("precision", 0.0)), 4),
                "recall": round(float(entry.get("recall", 0.0)), 4),
                "f1_score": round(float(entry.get("f1-score", 0.0)), 4),
                "support": int(entry.get("support", 0)),
            }
        )

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "sample_count": int(len(y_true_arr)),
    }


def load_saved_ser_model(model_path: Path | str | None = None) -> dict[str, Any] | None:
    """Safely load a trained SER model bundle from disk, or return None if absent/unusable."""
    target = Path(model_path) if model_path else SER_MODEL_PATH
    if not target.exists():
        return None
    try:
        import joblib

        bundle = joblib.load(target)
        if not isinstance(bundle, dict) or "pipeline" not in bundle or "classes" not in bundle:
            return None
        return bundle
    except Exception:
        return None


def load_evaluation_metrics(metrics_path: Path | str | None = None) -> dict[str, Any] | None:
    """Load persisted evaluation metrics JSON if a real model has been trained."""
    target = Path(metrics_path) if metrics_path else EVAL_METRICS_PATH
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None
