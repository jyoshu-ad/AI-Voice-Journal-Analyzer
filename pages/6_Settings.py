"""Settings & About Project — Configuration, AI diagnostics, HF API setup, privacy, and docs."""

from __future__ import annotations

import platform
import sys

import streamlit as st

from config import (
    APP_NAME,
    APP_VERSION,
    AUDIO_EMOTION_MODEL_ID,
    DATABASE_PATH,
    DATASET_INFO,
    HF_WHISPER_API_MODEL,
    TEXT_EMOTION_MODEL_ID,
    UPLOADS_DIR,
    WHISPER_MODEL_NAME,
)
from database import clear_all_journals, get_journal_count, get_setting, set_setting
from modules.ai_runtime import get_system_diagnostics
from modules.ui_components import render_hero


def _safe_cell(text: str, limit: int = 85) -> str:
    """Escape pipe characters and newlines so markdown tables never break."""
    return text.replace("|", "/").replace("\n", " ").strip()[:limit]


render_hero(
    eyebrow="Configuration · Privacy · Documentation",
    title="Settings & About Project",
    subtitle=(
        "Inspect live AI engine diagnostics, optionally configure Hugging Face cloud inference, "
        "manage local journal storage, and read the project overview."
    ),
)

tab_settings, tab_about = st.tabs(["Settings & Diagnostics", "About Project"])

with tab_settings:
    diag = get_system_diagnostics()
    total_journals = get_journal_count()

    c_info, c_diag = st.columns([1.0, 1.35])

    with c_info:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Application Information</p>', unsafe_allow_html=True)
            st.markdown(
                f"""
                - **Name:** {APP_NAME}
                - **Version:** `{APP_VERSION}`
                - **Python:** `{sys.version.split()[0]}` ({platform.system()} {platform.release()})
                - **Saved Journals:** **{total_journals}** records
                - **Database:** `{DATABASE_PATH.name}` (`database/`)
                - **Audio Storage:** `uploads/`
                """
            )
            st.divider()
            st.markdown("**Configured AI Models**")
            st.markdown(
                f"""
                - **Local SER Model:** `models/saved_model/ser_model.joblib`
                - **Speech-to-Text:** `{WHISPER_MODEL_NAME}` (OpenAI Whisper)
                - **Pretrained Audio Emotion:** `{AUDIO_EMOTION_MODEL_ID}`
                - **Pretrained Text Emotion:** `{TEXT_EMOTION_MODEL_ID}`
                - **HF Cloud STT:** `{HF_WHISPER_API_MODEL}`
                """
            )

    with c_diag:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Live Runtime Diagnostics</p>', unsafe_allow_html=True)
            st.markdown(f"**Active Mode:** `{diag['mode_summary']}`")

            ser_status = "Trained" if diag.get("trained_ser_ok") else ("Blocked" if diag.get("trained_ser_artifact_exists") and not diag.get("sklearn_ok", True) else "Not trained")
            ser_detail = (
                f"Test Acc: {diag['trained_ser_metrics']['test_metrics']['accuracy']*100:.1f}%"
                if diag.get("trained_ser_metrics") and "test_metrics" in diag["trained_ser_metrics"]
                else "Add datasets & train on Model Performance page"
            )

            st.markdown(
                f"""
                | Component | Status | Details |
                | :--- | :---: | :--- |
                | Local SER Model | {ser_status} | {_safe_cell(ser_detail)} |
                | Model Evaluation (scikit-learn) | {"Ready" if diag.get("eval_ok", True) else "Unavailable"} | {_safe_cell(diag.get("eval_msg", "Unknown"))} |
                | PyTorch | {"Ready" if diag["torch_ok"] else "Blocked"} | {_safe_cell(diag["torch_msg"])} |
                | OpenAI Whisper | {"Ready" if diag["whisper_ok"] else "Unavailable"} | {_safe_cell(diag["whisper_msg"])} |
                | HF Transformers | {"Ready" if diag["transformers_ok"] else "Unavailable"} | {_safe_cell(diag["transformers_msg"])} |
                | FFmpeg | {"Installed" if diag["ffmpeg_ok"] else "Optional"} | {"Ready for M4A/AAC" if diag["ffmpeg_ok"] else "WAV & MP3 work natively; install for M4A"} |
                | HF API Token | {"Set" if diag["hf_token_present"] else "Not set"} | {"Cloud inference enabled" if diag["hf_token_present"] else "Optional cloud Whisper + Transformers"} |
                """
            )

            if diag["app_control_blocked"]:
                st.warning(
                    "**Why local ML/AI libraries show as Blocked:** "
                    "Your Windows security policy (**Application Control / Smart App Control**) is blocking "
                    "unsigned native DLLs (such as `torch._C.pyd` or `sklearn` extensions like `_argkmin`). "
                    "This app never attempts to bypass system security. Instead, you can:\n"
                    "1. Use **Dataset Management**, **Audio Upload**, **Voice Recording**, **Journal History**, and **Emotion Trends** normally.\n"
                    "2. **Add a Hugging Face Inference API token** below for remote Whisper/Wav2Vec2/DistilRoBERTa.\n"
                    "3. Use **Compatibility Mode** (Librosa DSP + Rule-Based NLP + manual transcript entry)."
                )

    with st.container(border=True):
        st.markdown('<p class="section-heading">Feature Readiness</p>', unsafe_allow_html=True)
        ser_ready = "Working" if diag.get("trained_ser_ok") else "Needs Training"
        whisper_ready = "Working" if diag["whisper_ok"] else ("Cloud Ready" if diag["hf_token_present"] else "Needs Setup")
        nlp_ready = "Working"
        nlp_note = (
            "Transformers DistilRoBERTa ready"
            if diag["transformers_ok"]
            else ("HF Cloud API ready" if diag["hf_token_present"] else "Deterministic Rule-Based NLP Lexicon active")
        )
        m4a_ready = "Working" if diag["ffmpeg_ok"] else "Optional Setup"
        st.markdown(
            f"""
            | Feature | Status | Notes |
            | :--- | :---: | :--- |
            | WAV / MP3 Upload & Playback | Working | Decoded natively via SoundFile & Librosa |
            | Browser Microphone Recording | Working | Uses `st.audio_input` (16 kHz mono WAV) |
            | SQLite History & Daily/Weekly/Monthly Trends | Working | Stored locally in `database/voice_journal.db` |
            | RAVDESS / CREMA-D / TESS Dataset Validation | Working | Parses filenames, checks WAV headers & duplicates |
            | Local ML Speech Emotion Recognition (SER) | {ser_ready} | Train/retrain on the **Model Performance** page |
            | Text Emotion Analysis (NLP) | {nlp_ready} | {nlp_note} |
            | Manual Transcript Entry & Editing | Working | Available on Record, Upload & Speech-to-Text pages |
            | Automatic Whisper Speech-to-Text | {whisper_ready} | Blocked locally on restricted Windows; optional HF token enables cloud Whisper |
            | M4A Audio Decoding (FFmpeg) | {m4a_ready} | Install via `winget install Gyan.FFmpeg` if needed |
            """
        )

    with st.container(border=True):
        st.markdown('<p class="section-heading">Optional: Hugging Face Inference API</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-subtext">'
            'Add a free read-only Hugging Face token to run remote Whisper, Wav2Vec2, and DistilRoBERTa models '
            'over HTTPS — even when local PyTorch DLLs are blocked by Windows.'
            '</p>',
            unsafe_allow_html=True,
        )
        current_token = get_setting("hf_api_token", "")
        token_input = st.text_input(
            "Hugging Face Access Token (`hf_...`)",
            value=current_token,
            type="password",
            placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxx",
            help="Stored locally in your SQLite database only. Leave empty to stay fully offline.",
        )
        b_save, b_clear = st.columns([1.2, 1.2])
        with b_save:
            if st.button("Save Token", type="primary", width="stretch"):
                set_setting("hf_api_token", token_input.strip())
                st.toast("Hugging Face token saved locally.")
                st.rerun()
        with b_clear:
            if st.button("Remove Token", width="stretch", disabled=not bool(current_token)):
                set_setting("hf_api_token", "")
                st.toast("Hugging Face token removed.")
                st.rerun()

    p_col, d_col = st.columns([1.25, 1.0])
    with p_col:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Privacy Information</p>', unsafe_allow_html=True)
            st.markdown(
                f"""
                - **Local-First Storage:** All voice recordings (`{UPLOADS_DIR.name}/`), transcripts, and emotion
                  predictions stay **only on your computer** inside SQLite (`{DATABASE_PATH.name}`).
                - **No Telemetry or Tracking:** Streamlit usage stats are disabled in `.streamlit/config.toml`.
                - **External Calls Only If Opted In:** Data is never sent externally unless you explicitly save
                  a Hugging Face API token above.
                - **Full Control:** Delete individual recordings on **Journal History** or clear everything here.
                """
            )

    with d_col:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Clear Journal History</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-subtext">'
                'Permanently delete all saved SQLite records and uploaded audio files. This cannot be undone.'
                '</p>',
                unsafe_allow_html=True,
            )
            delete_files = st.checkbox("Also delete saved audio files from `uploads/`", value=True)
            confirm_clear = st.checkbox(
                "I understand this will permanently erase all journal entries",
                key="confirm_clear_all",
            )
            if st.button(
                f"Clear All Journals ({total_journals})",
                type="primary" if confirm_clear else "secondary",
                disabled=(not confirm_clear or total_journals == 0),
                width="stretch",
            ):
                removed = clear_all_journals(delete_audio_files=delete_files)
                st.session_state.pop("latest_analysis", None)
                st.toast(f"Cleared {removed} journal record(s).")
                st.rerun()

with tab_about:
    with st.container(border=True):
        st.markdown("### About AI Voice Journal Analyzer")
        st.markdown(
            """
            **Problem Statement**  
            People often struggle to track their emotional well-being consistently because traditional text journaling
            takes effort and overlooks subtle emotional cues carried in vocal tone, energy, and pacing.

            **Proposed Solution**  
            AI Voice Journal Analyzer lets users record or upload daily voice journals, transcribes speech into text,
            analyzes emotion from **both speech acoustics and spoken words**, persists entries locally in SQLite,
            and visualizes emotional trends over time with interactive Plotly dashboards.

            **Core Objectives**
            - Integrate three benchmark speech emotion datasets: **RAVDESS**, **CREMA-D**, and **TESS**.
            - Build a clean Librosa audio preprocessing and acoustic feature extraction pipeline.
            - Train and honestly evaluate a speaker-independent Speech Emotion Recognition (SER) model.
            - Provide microphone recording, audio upload, speech-to-text, dual-modality emotion analysis, and trend tracking.
            - Deliver a beginner-friendly, responsive, privacy-first Streamlit interface.
            """
        )

    a1, a2 = st.columns(2)
    with a1:
        with st.container(border=True):
            st.markdown("#### Technologies Used")
            st.markdown(
                """
                - **Frontend & UI:** Streamlit (multipage), custom CSS theme, Plotly
                - **Audio & DSP:** Librosa, SoundFile, SciPy, NumPy, SoXR
                - **Machine Learning:** Scikit-Learn (MLP, SVM, Random Forest, Extra Trees), Joblib
                - **Speech-to-Text & Pretrained NLP:** OpenAI Whisper, Hugging Face Transformers (with graceful fallbacks)
                - **Data & Storage:** SQLite3, Pandas
                """
            )
    with a2:
        with st.container(border=True):
            st.markdown("#### Supported Datasets")
            for ds_name, info in DATASET_INFO.items():
                st.markdown(f"- **{ds_name}** — {info['full_name']} ([link]({info['url']}))")
