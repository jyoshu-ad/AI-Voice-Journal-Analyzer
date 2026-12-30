"""Record Voice Journal — Record via microphone, transcribe, analyze emotions, and save."""

from __future__ import annotations

import streamlit as st

from config import TARGET_SAMPLE_RATE
from modules.ai_runtime import get_system_diagnostics
from modules.journal_pipeline import render_latest_analysis_panel, run_journal_analysis
from modules.ui_components import render_hero

render_hero(
    eyebrow="Live Microphone Capture",
    title="Record Voice Journal",
    subtitle=(
        "Record your daily reflection directly in the browser, apply optional noise reduction, "
        "transcribe your words, analyze both voice and text emotions, and save securely to SQLite."
    ),
)

diag = get_system_diagnostics()

with st.container(border=True):
    st.markdown('<p class="section-heading">Microphone Recording</p>', unsafe_allow_html=True)
    st.caption("Click the microphone icon below to record your voice journal at 16 kHz mono WAV.")
    recorded = st.audio_input(
        "Record your voice journal",
        sample_rate=TARGET_SAMPLE_RATE,
        key="mic_input",
    )

    meta_c1, meta_c2, meta_c3 = st.columns([2.0, 1.0, 1.0])
    with meta_c1:
        journal_title = st.text_input(
            "Journal Title / Note (optional)",
            placeholder="e.g. Evening reflection after presentation",
            key="rec_journal_note_input",
        )
    with meta_c2:
        whisper_lang = st.selectbox(
            "Spoken Language",
            options=["Auto", "English", "Spanish", "French", "German", "Hindi"],
            index=0,
            key="rec_lang_select",
        )
    with meta_c3:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        noise_red = st.checkbox(
            "Reduce Noise",
            value=False,
            help="Apply gentle spectral gating noise reduction before analysis.",
            key="rec_noise_red",
        )

    if recorded is not None:
        audio_bytes = recorded.getvalue()
        filename = recorded.name or "microphone_recording.wav"
        if not filename.lower().endswith(".wav"):
            filename += ".wav"
        size_kb = len(audio_bytes) / 1024.0
        st.success(f"Ready: **{filename}** (Microphone Recording · {size_kb:.1f} KB)")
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
                    placeholder="Type or paste what you said in the recording...",
                    height=100,
                    key="rec_manual_transcript",
                )

        if st.button("Analyze Recording", type="primary", width="stretch", key="rec_analyze_btn"):
            run_journal_analysis(
                audio_bytes=audio_bytes,
                filename=filename,
                journal_title=journal_title,
                whisper_lang=whisper_lang,
                manual_transcript=manual_hint,
                apply_noise_reduction=noise_red,
            )
    else:
        st.info("Click the microphone button above to record, or use Upload Audio in the sidebar.")

    if st.button("Switch to Upload Audio Page", width="content", key="rec_go_upload"):
        st.switch_page("pages/3_Upload_Audio.py")

latest = st.session_state.get("latest_analysis")
if latest and "audio_result" in latest:
    render_latest_analysis_panel(latest, key_prefix="rec")
