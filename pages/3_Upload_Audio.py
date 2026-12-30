"""Upload Audio — Upload WAV, MP3, or M4A voice journal files for full AI analysis."""

from __future__ import annotations

import streamlit as st

from config import SUPPORTED_AUDIO_FORMATS
from modules.ai_runtime import get_system_diagnostics
from modules.journal_pipeline import render_latest_analysis_panel, run_journal_analysis
from modules.ui_components import render_hero

render_hero(
    eyebrow="File Import & Analysis",
    title="Upload Audio Journal",
    subtitle=(
        "Upload saved WAV, MP3, or M4A voice recordings to play them back, reduce background noise, "
        "transcribe speech to text, detect emotions, and store results in SQLite."
    ),
)

diag = get_system_diagnostics()
if not diag["ffmpeg_ok"]:
    st.caption(
        "WAV and MP3 work natively without FFmpeg. "
        "To decode .m4a files on Windows, install FFmpeg via `winget install Gyan.FFmpeg`."
    )

with st.container(border=True):
    st.markdown('<p class="section-heading">Upload Audio File</p>', unsafe_allow_html=True)
    st.caption("Supported formats: **WAV**, **MP3**, and **M4A** (up to 25 MB).")
    uploaded = st.file_uploader(
        "Choose an audio file",
        type=SUPPORTED_AUDIO_FORMATS,
        key="upload_page_file_input",
    )

    meta_c1, meta_c2, meta_c3 = st.columns([2.0, 1.0, 1.0])
    with meta_c1:
        journal_title = st.text_input(
            "Journal Title / Note (optional)",
            placeholder="e.g. Morning commute voice memo",
            key="upl_journal_note_input",
        )
    with meta_c2:
        whisper_lang = st.selectbox(
            "Spoken Language",
            options=["Auto", "English", "Spanish", "French", "German", "Hindi"],
            index=0,
            key="upl_lang_select",
        )
    with meta_c3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        noise_red = st.checkbox(
            "Reduce Noise",
            value=False,
            help="Apply gentle spectral gating noise reduction before analysis.",
            key="upl_noise_red",
        )

    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        filename = uploaded.name
        size_kb = len(audio_bytes) / 1024.0
        st.success(f"Ready: **{filename}** (Uploaded File · {size_kb:.1f} KB)")
        st.audio(audio_bytes)

        manual_hint = ""
        if not diag["whisper_ok"] and not diag["hf_token_present"]:
            with st.expander(
                "Add transcript manually (optional while local Whisper is unavailable)",
                expanded=True,
            ):
                st.caption(
                    "Local PyTorch/Whisper DLLs are unavailable in this environment. "
                    "You can type or paste what you said here so NLP text emotion analysis runs right away, "
                    "or add a free Hugging Face API token in Settings for cloud transcription."
                )
                manual_hint = st.text_area(
                    "Manual transcript",
                    placeholder="Type or paste what was spoken in the audio file...",
                    height=100,
                    key="upl_manual_transcript",
                )

        if st.button("Analyze Uploaded Audio", type="primary", width="stretch", key="upl_analyze_btn"):
            run_journal_analysis(
                audio_bytes=audio_bytes,
                filename=filename,
                journal_title=journal_title,
                whisper_lang=whisper_lang,
                manual_transcript=manual_hint,
                apply_noise_reduction=noise_red,
            )
    else:
        st.info("Select a WAV, MP3, or M4A audio file above to preview and analyze it.")

    if st.button("Switch to Record Voice Journal", width="content", key="upl_go_record"):
        st.switch_page("pages/2_Voice_Journal.py")

latest = st.session_state.get("latest_analysis")
if latest and "audio_result" in latest:
    render_latest_analysis_panel(latest, key_prefix="upl")
