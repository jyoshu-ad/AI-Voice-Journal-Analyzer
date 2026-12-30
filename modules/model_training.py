"""Training pipeline for the Speech Emotion Recognition (SER) model.

Uses real audio files from RAVDESS, CREMA-D, and TESS with:
- Speaker-independent train / validation / test split (prevents data leakage).
- Class-imbalance handling via balanced class weights / sample weights.
- Real evaluation metrics saved to `models/saved_model/evaluation_metrics.json`.
- Zero fake or hardcoded accuracy values.
- Full Windows Application Control compatibility: avoids hard imports of
  `sklearn.svm._libsvm_sparse` / `sklearn.ensemble` / `sklearn.impute`, falling
  back cleanly to unblocked `MLPClassifier`, `GaussianNB`, and SciPy/NumPy
  balanced Softmax Logistic Regression.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import EVAL_METRICS_PATH, SER_MODEL_PATH, TARGET_SAMPLE_RATE
from modules.dataset_loader import scan_datasets
from modules.feature_extraction import (
    FEATURE_SCHEMA_VERSION,
    extract_ml_features_from_file,
    get_feature_names,
)
from modules.model_evaluation import evaluate_predictions, probe_model_evaluation

SKLEARN_TRAINING_ERROR = ""
try:
    import joblib
    from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

    SKLEARN_TRAINING_AVAILABLE = True
except Exception as _sk_exc:
    SKLEARN_TRAINING_AVAILABLE = False
    SKLEARN_TRAINING_ERROR = f"{type(_sk_exc).__name__}: {_sk_exc}"
    joblib = None  # type: ignore[assignment]
    BaseEstimator = object  # type: ignore[assignment,misc]
    ClassifierMixin = object  # type: ignore[assignment,misc]
    TransformerMixin = object  # type: ignore[assignment,misc]
    GroupShuffleSplit = None  # type: ignore[assignment]
    train_test_split = None  # type: ignore[assignment]
    GaussianNB = None  # type: ignore[assignment]
    MLPClassifier = None  # type: ignore[assignment]
    Pipeline = Any  # type: ignore[assignment,misc]
    StandardScaler = None  # type: ignore[assignment]
    compute_sample_weight = None  # type: ignore[assignment]


class MedianImputer(BaseEstimator, TransformerMixin):
    """Pure-NumPy median imputer (avoids blocked sklearn.impute DLL chains on Windows)."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "MedianImputer":
        arr = np.asarray(X, dtype=np.float64)
        self.medians_ = np.nanmedian(arr, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64).copy()
        bad = ~np.isfinite(arr)
        if np.any(bad):
            inds = np.where(bad)
            arr[inds] = np.take(self.medians_, inds[1])
        return arr


class FeatureClipper(BaseEstimator, TransformerMixin):
    """Clip standardized features to [-max_abs, max_abs] to guard against mic/channel shift outliers."""

    def __init__(self, max_abs: float = 5.0) -> None:
        self.max_abs = float(max_abs)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "FeatureClipper":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(X, dtype=np.float64), -self.max_abs, self.max_abs)


class BalancedSoftmaxClassifier(BaseEstimator, ClassifierMixin):
    """L2-regularized multinomial logistic regression with balanced class weights.

    Implemented using NumPy + SciPy L-BFGS-B so it works cleanly even when
    Windows Application Control blocks `sklearn.svm._libsvm_sparse`.
    """

    def __init__(self, reg_c: float = 1.0, max_iter: int = 300) -> None:
        self.reg_c = reg_c
        self.max_iter = max_iter

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        shifted = z - np.max(z, axis=1, keepdims=True)
        exps = np.exp(np.clip(shifted, -50.0, 50.0))
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedSoftmaxClassifier":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        n_samples, n_features = X_arr.shape
        n_classes = len(self.classes_)

        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[val] for val in y_arr], dtype=int)
        Y_onehot = np.eye(n_classes, dtype=np.float64)[y_idx]

        sample_w = compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float64)
        w_sum = float(np.sum(sample_w)) or 1.0
        reg_strength = 1.0 / max(1e-6, float(self.reg_c))

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            W = params[: n_features * n_classes].reshape(n_features, n_classes)
            b = params[n_features * n_classes :]
            logits = X_arr @ W + b
            probs = self._softmax(logits)

            # Weighted cross-entropy + L2 penalty (weights only)
            log_probs = np.log(np.clip(probs, 1e-12, 1.0))
            ce = -np.sum(sample_w[:, None] * Y_onehot * log_probs) / w_sum
            loss = ce + 0.5 * (reg_strength / max(1, n_samples)) * float(np.sum(W * W))

            diff = (sample_w[:, None] * (probs - Y_onehot)) / w_sum
            grad_W = X_arr.T @ diff + (reg_strength / max(1, n_samples)) * W
            grad_b = np.sum(diff, axis=0)
            return float(loss), np.concatenate([grad_W.ravel(), grad_b])

        init = np.zeros(n_features * n_classes + n_classes, dtype=np.float64)
        result = minimize(
            _loss_and_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = result.x[: n_features * n_classes].reshape(n_features, n_classes)
        self.intercept_ = result.x[n_features * n_classes :]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        logits = X_arr @ self.coef_ + self.intercept_
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def _probe_optional_ensemble_and_svm() -> tuple[bool, bool, str]:
    """Safely check whether sklearn.ensemble and sklearn.svm load in this environment."""
    ens_ok = False
    svm_ok = False
    err_msg = ""
    try:
        import sklearn.ensemble  # noqa: F401

        ens_ok = True
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
    try:
        import sklearn.svm  # noqa: F401

        svm_ok = True
    except Exception as exc:
        if not err_msg:
            err_msg = f"{type(exc).__name__}: {exc}"
    return ens_ok, svm_ok, err_msg


def get_available_model_choices() -> dict[str, str]:
    """Return model families that import cleanly in the current Python environment."""
    if not SKLEARN_TRAINING_AVAILABLE:
        return {}
    choices = {
        "auto": "Auto (Best Validation Macro F1)",
        "mlp": "Neural Network (MLP Classifier)",
        "softmax": "Balanced Softmax Regression (SciPy)",
        "gnb": "Gaussian Naive Bayes",
    }
    ens_ok, svm_ok, _ = _probe_optional_ensemble_and_svm()
    if ens_ok:
        choices["rf"] = "Random Forest (Balanced)"
        choices["et"] = "Extra Trees (Balanced)"
    if svm_ok:
        choices["svm"] = "Support Vector Machine (RBF SVM)"
    return choices


MODEL_CHOICES = get_available_model_choices()


class EncodedMLPClassifier(BaseEstimator, ClassifierMixin):
    """MLPClassifier wrapper that encodes string labels to integers for sklearn 1.6 early_stopping."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (256, 128),
        activation: str = "relu",
        alpha: float = 1e-3,
        learning_rate_init: float = 1e-3,
        max_iter: int = 350,
        early_stopping: bool = True,
        n_iter_no_change: int = 15,
        random_state: int = 42,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EncodedMLPClassifier":
        y_arr = np.asarray(y, dtype=str)
        self.classes_ = np.unique(y_arr)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[val] for val in y_arr], dtype=int)
        self._mlp = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation=self.activation,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            early_stopping=self.early_stopping,
            n_iter_no_change=self.n_iter_no_change,
            random_state=self.random_state,
        )
        self._mlp.fit(X, y_idx)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._mlp.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = self._mlp.predict(X)
        return self.classes_[idx]


def _build_pipeline(model_key: str, random_state: int = 42) -> Pipeline:
    """Construct a leak-free Pipeline (MedianImputer -> StandardScaler -> Classifier)."""
    if model_key == "mlp":
        clf = EncodedMLPClassifier(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            alpha=1e-3,
            learning_rate_init=1e-3,
            max_iter=350,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=random_state,
        )
    elif model_key == "softmax":
        clf = BalancedSoftmaxClassifier(reg_c=0.05, max_iter=350)
    elif model_key == "gnb":
        clf = GaussianNB()
    elif model_key == "svm":
        from sklearn.svm import SVC

        clf = SVC(
            C=2.5,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        )
    elif model_key == "rf":
        from sklearn.ensemble import RandomForestClassifier

        clf = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    elif model_key == "et":
        from sklearn.ensemble import ExtraTreesClassifier

        clf = ExtraTreesClassifier(
            n_estimators=350,
            max_depth=None,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    return Pipeline(
        [
            ("imputer", MedianImputer()),
            ("scaler", StandardScaler()),
            ("clipper", FeatureClipper(max_abs=5.0)),
            ("classifier", clf),
        ]
    )


def _split_single_group(
    df_sub: pd.DataFrame,
    y_sub: np.ndarray,
    orig_indices: np.ndarray,
    *,
    test_size: float,
    val_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Split one dataset subset speaker-independently when >=5 speakers exist, else stratified."""
    n = len(df_sub)
    local_idx = np.arange(n)
    groups = df_sub["speaker_id"].astype(str).to_numpy()
    unique_speakers = len(np.unique(groups))

    if unique_speakers >= 5:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tv_local, te_local = next(gss_test.split(local_idx, y_sub, groups))

        rel_val = val_size / max(1e-6, (1.0 - test_size))
        tv_groups = groups[tv_local]
        if len(np.unique(tv_groups)) >= 4:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state + 1)
            tr_sub, va_sub = next(gss_val.split(tv_local, y_sub[tv_local], tv_groups))
            tr_local = tv_local[tr_sub]
            va_local = tv_local[va_sub]
            return (
                orig_indices[tr_local],
                orig_indices[va_local],
                orig_indices[te_local],
                "Speaker-Independent (GroupShuffleSplit)",
            )

    _, counts = np.unique(y_sub, return_counts=True)
    can_stratify = len(counts) > 1 and int(np.min(counts)) >= 3
    stratify_y = y_sub if can_stratify else None

    tv_local, te_local = train_test_split(
        local_idx, test_size=test_size, stratify=stratify_y, random_state=random_state
    )
    rel_val = val_size / max(1e-6, (1.0 - test_size))
    y_tv = y_sub[tv_local]
    _, tv_counts = np.unique(y_tv, return_counts=True)
    can_stratify_tv = len(tv_counts) > 1 and int(np.min(tv_counts)) >= 2
    tr_sub, va_sub = train_test_split(
        tv_local,
        test_size=rel_val,
        stratify=y_tv if can_stratify_tv else None,
        random_state=random_state + 1,
    )
    return (
        orig_indices[tr_sub],
        orig_indices[va_sub],
        orig_indices[te_local],
        f"Stratified ({unique_speakers} speaker(s))",
    )


def _split_dataset(
    df: pd.DataFrame,
    y: np.ndarray,
    *,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Split each dataset appropriately: speaker-independent where >=5 speakers exist."""
    datasets = sorted(df["dataset"].astype(str).unique().tolist()) if "dataset" in df.columns else []
    if len(datasets) <= 1:
        tr, va, te, strat = _split_single_group(
            df, y, np.arange(len(df)), test_size=test_size, val_size=val_size, random_state=random_state
        )
        if "Stratified" in strat and len(np.unique(df["speaker_id"].astype(str))) < 5:
            uniq = len(np.unique(df["speaker_id"].astype(str)))
            strat = (
                f"Stratified Split (only {uniq} speaker(s) available; "
                "combine with RAVDESS/CREMA-D for speaker-independent evaluation)"
            )
        return tr, va, te, strat

    tr_parts, va_parts, te_parts, strat_notes = [], [], [], []
    for ds_name in datasets:
        mask = (df["dataset"].astype(str) == ds_name).to_numpy()
        orig_idx = np.where(mask)[0]
        tr_i, va_i, te_i, strat = _split_single_group(
            df.iloc[orig_idx],
            y[orig_idx],
            orig_idx,
            test_size=test_size,
            val_size=val_size,
            random_state=random_state,
        )
        tr_parts.append(tr_i)
        va_parts.append(va_i)
        te_parts.append(te_i)
        strat_notes.append(f"{ds_name}: {strat}")

    return (
        np.concatenate(tr_parts),
        np.concatenate(va_parts),
        np.concatenate(te_parts),
        " | ".join(strat_notes),
    )


def _fit_pipeline_balanced(pipeline: Pipeline, X_train: np.ndarray, y_train: np.ndarray) -> None:
    """Fit pipeline with sample weights for classifiers that support balanced weighting."""
    clf = pipeline.named_steps["classifier"]
    if isinstance(clf, (MLPClassifier, GaussianNB)):
        sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
        try:
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
            return
        except TypeError:
            pass
    pipeline.fit(X_train, y_train)


def train_ser_model(
    *,
    dataset_dirs: dict[str, Path | str] | None = None,
    model_choice: str = "auto",
    include_song: bool = True,
    exclude_sample_only: bool = False,
    apply_noise_reduction: bool = False,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
    max_samples_per_class: int | None = None,
    model_output_path: Path | str | None = None,
    metrics_output_path: Path | str | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a Speech Emotion Recognition model on real dataset audio files."""
    if not SKLEARN_TRAINING_AVAILABLE:
        raise RuntimeError(
            f"SER model training is unavailable because scikit-learn could not be imported ({SKLEARN_TRAINING_ERROR})."
        )
    eval_ok, eval_err = probe_model_evaluation()
    if not eval_ok and progress_callback:
        progress_callback(0.03, f"Note: sklearn.metrics unavailable ({eval_err}); using NumPy metric fallback.")

    if progress_callback:
        progress_callback(0.05, "Scanning RAVDESS, CREMA-D, and TESS datasets...")

    available_choices = get_available_model_choices()
    if model_choice != "auto" and model_choice not in available_choices:
        raise RuntimeError(
            f"Model '{model_choice}' is unavailable in this environment (blocked DLL or missing dependency). "
            f"Available options: {', '.join(k for k in available_choices if k != 'auto')}."
        )

    scan = scan_datasets(dataset_dirs=dataset_dirs, validate_audio=True, include_song=include_song)
    df = scan["df"]

    small_dataset_warnings: list[str] = []
    if exclude_sample_only and scan.get("sample_only_datasets"):
        sample_names = set(scan["sample_only_datasets"])
        df = df[~df["dataset"].isin(sample_names)].reset_index(drop=True)
    else:
        for ds_name in scan.get("sample_only_datasets", []):
            note = scan["summaries"][ds_name].get("reliability_note", "")
            if note:
                small_dataset_warnings.append(f"{ds_name}: {note}")

    if df.empty:
        raise RuntimeError(
            "No valid dataset audio files remain for training (check `dataset/RAVDESS`, `dataset/CREMA-D`, "
            "`dataset/TESS`, or uncheck 'exclude sample-only datasets')."
        )

    # Optionally cap class size for quick experimentation
    if max_samples_per_class is not None and max_samples_per_class > 0:
        sampled_parts = []
        for _, grp in df.groupby("emotion"):
            if len(grp) > max_samples_per_class:
                sampled_parts.append(grp.sample(n=max_samples_per_class, random_state=random_state))
            else:
                sampled_parts.append(grp)
        df = pd.concat(sampled_parts, ignore_index=True)

    # Drop classes with too few samples to split meaningfully (< 3)
    class_counts = df["emotion"].value_counts()
    valid_classes = class_counts[class_counts >= 3].index.tolist()
    df = df[df["emotion"].isin(valid_classes)].reset_index(drop=True)

    if len(valid_classes) < 2:
        raise RuntimeError(
            "At least 2 distinct emotion classes with >= 3 valid WAV samples each are required for training."
        )

    # Extract real acoustic features
    feature_rows: list[np.ndarray] = []
    valid_indices: list[int] = []
    extraction_errors: list[str] = []
    total_files = len(df)

    for i, row in df.iterrows():
        try:
            extracted = extract_ml_features_from_file(
                row["filepath"],
                target_sr=TARGET_SAMPLE_RATE,
                apply_noise_reduction=apply_noise_reduction,
            )
            feature_rows.append(extracted["features"])
            valid_indices.append(i)
        except Exception as exc:
            extraction_errors.append(f"{row['filename']}: {exc}")

        if progress_callback and (i % 10 == 0 or i == total_files - 1):
            frac = 0.08 + 0.58 * ((i + 1) / total_files)
            progress_callback(frac, f"Extracting Librosa features ({i + 1}/{total_files})...")

    if len(valid_indices) < 6:
        raise RuntimeError(
            f"Too few files yielded valid audio features ({len(valid_indices)}). "
            f"Errors: {'; '.join(extraction_errors[:5])}"
        )

    df_valid = df.iloc[valid_indices].reset_index(drop=True)
    X = np.vstack(feature_rows).astype(np.float32)
    y = df_valid["emotion"].astype(str).to_numpy()
    labels = sorted(np.unique(y).tolist())

    if progress_callback:
        progress_callback(0.70, "Creating train / validation / test splits...")

    train_idx, val_idx, test_idx, split_strategy = _split_dataset(
        df_valid, y, test_size=test_size, val_size=val_size, random_state=random_state
    )

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Verify speaker leakage programmatically across splits
    train_spk = set(df_valid.iloc[train_idx]["speaker_id"].astype(str))
    val_spk = set(df_valid.iloc[val_idx]["speaker_id"].astype(str))
    test_spk = set(df_valid.iloc[test_idx]["speaker_id"].astype(str))
    speaker_overlap_count = int(len((train_spk & val_spk) | (train_spk & test_spk) | (val_spk & test_spk)))

    if model_choice == "auto":
        candidates = [k for k in ("softmax", "mlp", "gnb", "et", "rf", "svm") if k in available_choices]
    else:
        candidates = [model_choice]

    leaderboard: list[dict[str, Any]] = []
    best_model_key = candidates[0]
    best_pipeline: Pipeline | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_val_f1 = -1.0

    for idx_c, key in enumerate(candidates):
        if progress_callback:
            frac = 0.72 + 0.20 * ((idx_c + 1) / len(candidates))
            progress_callback(frac, f"Training {available_choices.get(key, key)}...")

        try:
            pipe = _build_pipeline(key, random_state=random_state)
            _fit_pipeline_balanced(pipe, X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_metrics = evaluate_predictions(y_val, val_pred, labels=labels)
        except Exception as cand_exc:
            if model_choice != "auto":
                raise
            small_dataset_warnings.append(f"Skipped {key}: {cand_exc}")
            continue

        leaderboard.append(
            {
                "model_key": key,
                "model_name": available_choices.get(key, key),
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_f1_weighted": val_metrics["f1_weighted"],
            }
        )

        if val_metrics["f1_macro"] > best_val_f1 or (
            math.isclose(val_metrics["f1_macro"], best_val_f1) and best_pipeline is None
        ):
            best_val_f1 = val_metrics["f1_macro"]
            best_model_key = key
            best_pipeline = pipe
            best_val_metrics = val_metrics

    assert best_pipeline is not None and best_val_metrics is not None

    if progress_callback:
        progress_callback(0.95, "Evaluating selected model on held-out test set...")

    test_pred = best_pipeline.predict(X_test)
    test_metrics = evaluate_predictions(y_test, test_pred, labels=labels)

    model_path = Path(model_output_path) if model_output_path else SER_MODEL_PATH
    metrics_path = Path(metrics_output_path) if metrics_output_path else EVAL_METRICS_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    dataset_counts = df_valid["dataset"].value_counts().to_dict()
    class_distribution = df_valid["emotion"].value_counts().to_dict()

    imbalance_note = ""
    if class_distribution:
        min_cls = min(class_distribution.items(), key=lambda kv: kv[1])
        max_cls = max(class_distribution.items(), key=lambda kv: kv[1])
        if min_cls[1] > 0 and (max_cls[1] / min_cls[1]) >= 2.0:
            imbalance_note = (
                f"Class imbalance detected: {max_cls[0]} ({max_cls[1]}) vs {min_cls[0]} ({min_cls[1]}). "
                "Balanced class/sample weighting was applied during training."
            )

    bundle = {
        "pipeline": best_pipeline,
        "classes": [str(c) for c in best_pipeline.classes_],
        "model_key": best_model_key,
        "model_name": available_choices.get(best_model_key, best_model_key),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": get_feature_names(),
        "sample_rate": TARGET_SAMPLE_RATE,
        "apply_noise_reduction": apply_noise_reduction,
        "trained_at": trained_at,
        "datasets_used": sorted(dataset_counts.keys()),
        "total_samples": int(len(df_valid)),
    }
    joblib.dump(bundle, model_path)

    metrics_payload = {
        "trained_at": trained_at,
        "model_key": best_model_key,
        "model_name": available_choices.get(best_model_key, best_model_key),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": int(X.shape[1]),
        "sample_rate": TARGET_SAMPLE_RATE,
        "apply_noise_reduction": apply_noise_reduction,
        "split_strategy": split_strategy,
        "speaker_overlap_count": speaker_overlap_count,
        "exclude_sample_only": bool(exclude_sample_only),
        "small_dataset_warnings": small_dataset_warnings,
        "split_counts": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "datasets_used": {k: int(v) for k, v in dataset_counts.items()},
        "class_distribution": {k: int(v) for k, v in class_distribution.items()},
        "class_imbalance_note": imbalance_note,
        "speaker_count": int(df_valid["speaker_id"].nunique()),
        "extraction_error_count": len(extraction_errors),
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "leaderboard": sorted(leaderboard, key=lambda r: r["val_f1_macro"], reverse=True),
        "model_path": str(model_path),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Persist prepared metadata & split assignments for transparency and auditing
    split_labels = np.array([""] * len(df_valid), dtype=object)
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "validation"
    split_labels[test_idx] = "test"
    meta_out = df_valid.copy()
    meta_out["split"] = split_labels
    meta_out_path = model_path.parent / "prepared_dataset_metadata.csv"
    try:
        meta_out.to_csv(meta_out_path, index=False)
        metrics_payload["prepared_metadata_path"] = str(meta_out_path)
    except OSError:
        pass

    if progress_callback:
        progress_callback(1.0, "Training complete!")

    return metrics_payload
