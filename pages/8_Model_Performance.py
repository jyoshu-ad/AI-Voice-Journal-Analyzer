"""Model Performance — Train SER model on real datasets and inspect true evaluation metrics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import EMOTION_COLORS, SER_MODEL_PATH
from modules.ai_runtime import get_system_diagnostics
from modules.dataset_loader import scan_datasets

try:
    from modules.model_evaluation import load_evaluation_metrics
except Exception as _eval_import_exc:
    load_evaluation_metrics = None  # type: ignore[assignment]
    _EVAL_IMPORT_ERROR = f"{type(_eval_import_exc).__name__}: {_eval_import_exc}"
else:
    _EVAL_IMPORT_ERROR = ""

try:
    from modules.model_training import (
        MODEL_CHOICES,
        SKLEARN_TRAINING_AVAILABLE,
        SKLEARN_TRAINING_ERROR,
        train_ser_model,
    )
except Exception as _train_import_exc:
    MODEL_CHOICES = {}
    SKLEARN_TRAINING_AVAILABLE = False
    SKLEARN_TRAINING_ERROR = f"{type(_train_import_exc).__name__}: {_train_import_exc}"
    train_ser_model = None  # type: ignore[assignment]

from modules.ui_components import (
    apply_plotly_theme,
    build_confusion_matrix_chart,
    render_empty_state,
    render_hero,
    render_kpi_card,
)

render_hero(
    eyebrow="Speech Emotion Recognition (ML)",
    title="Model Performance & Training",
    subtitle=(
        "Train and evaluate a real scikit-learn Speech Emotion Recognition model using your extracted "
        "RAVDESS, CREMA-D, and TESS audio files. All metrics come strictly from held-out evaluation."
    ),
)

# Check real dataset availability & runtime diagnostics
diag = get_system_diagnostics()
eval_available = diag.get("eval_ok", True) and not _EVAL_IMPORT_ERROR
training_available = SKLEARN_TRAINING_AVAILABLE and bool(MODEL_CHOICES)

if not eval_available or not training_available:
    reason_msg = _EVAL_IMPORT_ERROR or diag.get("eval_msg") or SKLEARN_TRAINING_ERROR
    st.warning(
        f"Model evaluation / scikit-learn training is unavailable in this environment: "
        f"`{reason_msg}`. "
        "Dataset management, audio upload, voice recording, and journal history remain fully functional. "
        "Previously saved evaluation JSON metrics (if any) are still displayed safely below."
    )

ds_scan = scan_datasets(validate_audio=False, check_duplicates=False)
total_wavs = ds_scan["total_valid_files"]
avail_names = ", ".join(ds_scan["available_datasets"]) if ds_scan["available_datasets"] else "None"

with st.container(border=True):
    st.markdown('<p class="section-heading">Train Speech Emotion Recognition Model</p>', unsafe_allow_html=True)
    st.caption(
        f"Currently detected dataset audio files: **{total_wavs:,}** "
        f"(available datasets: **{avail_names}**)."
    )

    t1, t2, t3, t4 = st.columns([1.6, 1.0, 1.0, 1.2])
    with t1:
        choice_keys = list(MODEL_CHOICES.keys()) if MODEL_CHOICES else ["unavailable"]
        model_choice = st.selectbox(
            "Model Family",
            options=choice_keys,
            format_func=lambda k: MODEL_CHOICES.get(k, "Unavailable (scikit-learn blocked)"),
            index=0,
            disabled=not training_available,
        )
    with t2:
        test_pct = st.slider("Test Split (%)", min_value=10, max_value=30, value=20, step=5)
    with t3:
        include_song = st.checkbox("Include RAVDESS song", value=True)
        noise_red = st.checkbox("Noise reduction", value=False)
    with t4:
        exclude_sample_only = st.checkbox(
            "Exclude sample-only datasets",
            value=True,
            help="Skips datasets with fewer than 50 files or 5 speakers (such as 6 CREMA-D sample WAVs).",
        )

    if ds_scan.get("sample_only_datasets"):
        st.caption(
            f"Sample-only dataset(s) detected: **{', '.join(ds_scan['sample_only_datasets'])}** "
            "(too small for reliable standalone training). "
            + ("Currently excluded from training." if exclude_sample_only else "Currently included in training.")
        )

    if total_wavs == 0:
        st.warning(
            "No WAV dataset files were found in `dataset/RAVDESS`, `dataset/CREMA-D`, or `dataset/TESS`. "
            "Training is disabled until real dataset files are extracted. "
            "Visit Dataset Management for official download links and extraction instructions."
        )

    btn_col, nav_col, _ = st.columns([1.4, 1.4, 2.2])
    with btn_col:
        start_train = st.button(
            "Train & Evaluate Model",
            type="primary",
            disabled=(total_wavs == 0 or not training_available),
            width="stretch",
        )
    with nav_col:
        if st.button("Open Dataset Management", width="stretch"):
            st.switch_page("pages/7_Dataset_Management.py")

    if start_train:
        progress_bar = st.progress(0.0, text="Starting training pipeline...")
        status_text = st.empty()

        def _on_progress(frac: float, msg: str) -> None:
            progress_bar.progress(min(max(frac, 0.0), 1.0), text=msg)
            status_text.caption(msg)

        try:
            train_ser_model(
                model_choice=model_choice,
                include_song=include_song,
                exclude_sample_only=exclude_sample_only,
                apply_noise_reduction=noise_red,
                test_size=test_pct / 100.0,
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="Training complete!")
            st.success("Model trained, evaluated on held-out test set, and saved to `models/saved_model/`.")
            st.rerun()
        except Exception as exc:
            st.error(f"Training failed: {exc}")

st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

# Load REAL saved evaluation metrics safely
metrics = load_evaluation_metrics() if load_evaluation_metrics is not None else None

if not metrics or not SER_MODEL_PATH.exists():
    render_empty_state(
        "",
        "No Trained Model Available Yet",
        "Once you extract RAVDESS, CREMA-D, or TESS WAV files and run training above "
        "(or run `python train_model.py` in terminal), real Accuracy, Precision, Recall, "
        "F1-Score, and the Confusion Matrix will appear here.",
    )
    st.stop()

tm = metrics["test_metrics"]
vm = metrics.get("validation_metrics", {})

# KPI cards from real test set evaluation
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Test Accuracy",
        f"{tm['accuracy'] * 100:.1f}%",
        "Accuracy",
        f"Held-out test ({tm['sample_count']} files)",
    )
with k2:
    render_kpi_card(
        "Macro Precision",
        f"{tm['precision_macro'] * 100:.1f}%",
        "Precision",
        f"Weighted: {tm['precision_weighted'] * 100:.1f}%",
    )
with k3:
    render_kpi_card(
        "Macro Recall",
        f"{tm['recall_macro'] * 100:.1f}%",
        "Recall",
        f"Weighted: {tm['recall_weighted'] * 100:.1f}%",
    )
with k4:
    render_kpi_card(
        "Macro F1-Score",
        f"{tm['f1_macro'] * 100:.1f}%",
        "F1",
        f"Weighted: {tm['f1_weighted'] * 100:.1f}%",
    )

st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

# Metadata strip
with st.container(border=True):
    st.markdown('<p class="section-heading">Model Run Metadata</p>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"- **Selected Model:** `{metrics['model_name']}`  \n"
            f"- **Trained At:** `{metrics['trained_at']}`  \n"
            f"- **Features:** `{metrics['feature_count']}` ({metrics['feature_schema_version']})"
        )
    with m2:
        sc = metrics["split_counts"]
        st.markdown(
            f"- **Train / Val / Test:** `{sc['train']} / {sc['validation']} / {sc['test']}`  \n"
            f"- **Unique Speakers:** `{metrics.get('speaker_count', '—')}`  \n"
            f"- **Noise Reduction:** `{'Enabled' if metrics.get('apply_noise_reduction') else 'Off'}`"
        )
    with m3:
        ds_str = ", ".join(f"{k}: {v}" for k, v in metrics["datasets_used"].items())
        overlap = metrics.get("speaker_overlap_count", "—")
        st.markdown(
            f"- **Datasets Used:** `{ds_str}`  \n"
            f"- **Split Strategy:** `{metrics['split_strategy']}`  \n"
            f"- **Speaker Overlap:** `{overlap}` (0 = zero leakage)  \n"
            f"- **Saved Artifact:** `models/saved_model/ser_model.joblib`"
        )
    if metrics.get("class_imbalance_note"):
        st.info(metrics["class_imbalance_note"])
    if metrics.get("small_dataset_warnings"):
        for warn_msg in metrics["small_dataset_warnings"]:
            st.warning(f"Dataset note — {warn_msg}")

# Confusion matrix & Per-class F1 chart
c_cm, c_bar = st.columns([1.15, 1.0])
with c_cm:
    with st.container(border=True):
        st.plotly_chart(
            build_confusion_matrix_chart(
                tm["confusion_matrix"],
                tm["labels"],
                title="Confusion Matrix (Test Set)",
                height=390,
            ),
            width="stretch",
        )

with c_bar:
    with st.container(border=True):
        pc_df = pd.DataFrame(tm["per_class"])
        pc_df["f1_pct"] = (pc_df["f1_score"] * 100.0).round(1)
        fig_f1 = px.bar(
            pc_df,
            x="emotion",
            y="f1_pct",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            text="f1_pct",
            labels={"emotion": "Emotion Class", "f1_pct": "F1-Score (%)"},
        )
        apply_plotly_theme(fig_f1, title="Per-Class Test F1-Score", height=390)
        fig_f1.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_f1.update_layout(showlegend=False, yaxis=dict(range=[0, 115]))
        st.plotly_chart(fig_f1, width="stretch")

# Detailed per-class table & leaderboard
tab_cls, tab_lb = st.tabs(["Classification Report", "Candidate Model Comparison"])
with tab_cls:
    with st.container(border=True):
        disp = pd.DataFrame(tm["per_class"]).rename(
            columns={
                "emotion": "Emotion",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1-Score",
                "support": "Test Support",
            }
        )
        for col in ("Precision", "Recall", "F1-Score"):
            disp[col] = (disp[col] * 100.0).round(2).astype(str) + "%"
        st.dataframe(disp, hide_index=True, width="stretch")

with tab_lb:
    with st.container(border=True):
        lb = metrics.get("leaderboard", [])
        if lb:
            lb_df = pd.DataFrame(lb).rename(
                columns={
                    "model_name": "Model",
                    "val_accuracy": "Val Accuracy",
                    "val_f1_macro": "Val Macro F1",
                    "val_f1_weighted": "Val Weighted F1",
                }
            )
            for col in ("Val Accuracy", "Val Macro F1", "Val Weighted F1"):
                lb_df[col] = (lb_df[col] * 100.0).round(2).astype(str) + "%"
            st.dataframe(
                lb_df[["Model", "Val Accuracy", "Val Macro F1", "Val Weighted F1"]],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("Only a single model was evaluated in this run.")
