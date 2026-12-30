"""Speech-to-Text Transcription — Convert voice audio to text with Whisper or manual fallback."""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import streamlit as st

from config import SUPPORTED_AUDIO_FORMATS, TARGET_SAMPLE_RATE, UPLOADS_DIR
from database import get_all_journals
from modules.ai_runtime import get_system_diagnostics
from modules.audio_processing import process_audio_file, validate_audio_bytes
from modules.journal_pipeline import update_saved_journal_transcript
from modules.speech_to_text import transcribe_audio
from modules.text_analysis import analyze_text_emotion, get_text_stats
from modules.ui_components import (
    build_emotion_bar_chart,
    render_copy_button,
    render_empty_state,
    render_hero,
    render_prediction_card,
)

render_hero(
    eyebrow="Automatic Speech Recognition",
    title="Speech-to-Text Transcription",
    subtitle=(
        "Convert voice recordings into readable transcripts using OpenAI Whisper when available "
        "(or Hugging Face Cloud API), with a clean manual transcript option on restricted Windows PCs."
    ),
)

diag = get_system_diagnostics()

if diag["whisper_ok"]:
    st.success(f"Local OpenAI Whisper ready: {diag['whisper_msg']}")
elif diag["hf_token_present"]:
    st.info(
        "Cloud Whisper enabled: Local PyTorch/Whisper is unavailable, so audio transcription "
        "will use the Hugging Face Inference API configured in Settings."
    )
else:
    st.warning(
        "Manual Transcript Mode active: Local OpenAI Whisper cannot load in this environment. "
        "You can type or paste transcripts manually below, analyze their emotion, and save them to SQLite "
        "— or add a free Hugging Face API token in Settings for cloud transcription."
    )

tab_upload, tab_saved = st.tabs(["Transcribe Audio File", "Update Saved Journal Transcript"])

with tab_upload:
    with st.container(border=True):
        st.markdown('<p class="section-heading">Upload Audio to Transcribe</p>', unsafe_allow_html=True)
        st.caption("Supported formats: **WAV**, **MP3**, and **M4A** (up to 25 MB).")
        uploaded = st.file_uploader(
            "Choose an audio file",
            type=SUPPORTED_AUDIO_FORMATS,
            key="stt_file_uploader",
        )
        lang = st.selectbox(
            "Spoken Language",
            options=["Auto", "English", "Spanish", "French", "German", "Hindi"],
            index=0,
            key="stt_lang",
        )

        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            ok, msg = validate_audio_bytes(audio_bytes, uploaded.name)
            if not ok:
                st.error(msg)
            else:
                st.audio(audio_bytes)
                if st.button("Run Transcription", type="primary", key="stt_run_btn"):
                    ext = Path(uploaded.name).suffix.lower() or ".wav"
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                            tmp.write(audio_bytes)
                            tmp_path = Path(tmp.name)

                        with st.spinner("Processing audio and attempting transcription..."):
                            proc = process_audio_file(tmp_path, target_sr=TARGET_SAMPLE_RATE)
                            res = transcribe_audio(
                                tmp_path,
                                waveform=proc["waveform"],
                                sample_rate=proc["sample_rate"],
                                language=None if lang == "Auto" else lang,
                            )
                        st.session_state["stt_last_result"] = res
                        st.session_state["stt_last_filename"] = uploaded.name
                        st.session_state["stt_last_text"] = res.get("text", "")
                    except Exception as exc:
                        st.error(f"Audio processing error: {exc}")
                    finally:
                        if tmp_path and tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass

        stt_res = st.session_state.get("stt_last_result")
        if stt_res is not None:
            if stt_res.get("success") and stt_res.get("text"):
                st.success(f"Transcribed by **{stt_res.get('engine')}**")
            elif stt_res.get("error"):
                st.info(stt_res["error"])

    with st.container(border=True):
        st.markdown('<p class="section-heading">Transcript Editor & Text Emotion Check</p>', unsafe_allow_html=True)
        transcript_text = st.text_area(
            "Review, edit, or manually enter transcript text",
            value=st.session_state.get("stt_last_text", ""),
            placeholder="Paste or type what was spoken in your voice journal...",
            height=140,
            key="stt_manual_area",
        )
        c1, c2, c3 = st.columns([1.2, 1.4, 2.0])
        with c1:
            if transcript_text.strip():
                render_copy_button(transcript_text.strip(), "Copy Transcript", key="stt_copy_btn")
        with c2:
            analyze_btn = st.button("Analyze Transcript Emotion", type="primary", width="stretch", key="stt_nlp_btn")
        with c3:
            if transcript_text.strip():
                stats = get_text_stats(transcript_text)
                st.caption(
                    f"Words: **{stats['word_count']}** · Sentences: **{stats['sentence_count']}** · "
                    f"Chars: **{stats['char_count']}**"
                )

        if analyze_btn:
            if not transcript_text.strip():
                st.warning("Please enter or transcribe some text first.")
            else:
                text_res = analyze_text_emotion(transcript_text)
                left, right = st.columns([1.0, 1.5])
                with left:
                    render_prediction_card(
                        "Transcript Emotion (NLP)",
                        text_res["emotion"],
                        float(text_res["confidence"]),
                        text_res["engine"],
                        accent="text",
                    )
                    if text_res.get("matched_terms"):
                        st.caption("Detected cues: " + ", ".join(f"`{t}`" for t in text_res["matched_terms"]))
                with right:
                    st.plotly_chart(
                        build_emotion_bar_chart(text_res["scores"], "Text Emotion Breakdown", height=290),
                        width="stretch",
                    )

with tab_saved:
    journals = get_all_journals()
    if not journals:
        render_empty_state(
            "",
            "No Saved Voice Journals Yet",
            "Record or upload a voice journal first, then come back here anytime to transcribe "
            "or edit its transcript and re-analyze its text emotion.",
        )
    else:
        options = {
            f"#{j['id']} · {j.get('notes') or j.get('original_filename') or j['audio_filename']} ({j['recording_date']})": j
            for j in journals
        }
        selected_label = st.selectbox("Select a saved journal entry", list(options.keys()), key="stt_saved_sel")
        entry = options[selected_label]
        audio_path = UPLOADS_DIR / entry["audio_filename"]

        with st.container(border=True):
            if audio_path.exists():
                st.audio(str(audio_path))
            else:
                st.caption("⚠️ Original audio file is not present in `uploads/`.")

            existing_text = (entry.get("transcript") or "").strip()
            if existing_text:
                st.markdown(
                    f'<div class="transcript-box">{html.escape(existing_text)}</div>',
                    unsafe_allow_html=True,
                )

            if audio_path.exists() and st.button(
                "Auto-Transcribe This Recording",
                key=f"stt_retrans_{entry['id']}",
            ):
                try:
                    with st.spinner("Attempting speech-to-text..."):
                        proc = process_audio_file(audio_path, target_sr=TARGET_SAMPLE_RATE)
                        res = transcribe_audio(
                            audio_path,
                            waveform=proc["waveform"],
                            sample_rate=proc["sample_rate"],
                        )
                    if res.get("success") and res.get("text"):
                        updated = update_saved_journal_transcript(
                            entry["id"],
                            res["text"],
                            {"confidence": float(entry["audio_confidence"])},
                            entry.get("audio_features") or {},
                        )
                        st.success(f"Transcript saved! Text emotion updated to **{updated['emotion']}**.")
                        st.rerun()
                    else:
                        st.warning(res.get("error") or "Automatic transcription returned empty text.")
                except Exception as exc:
                    st.error(f"Transcription failed: {exc}")

            new_text = st.text_area(
                "Edit or enter transcript manually",
                value=existing_text,
                height=130,
                key=f"stt_edit_{entry['id']}",
            )
            if st.button(
                "Save Transcript & Re-analyze Emotion",
                type="primary",
                key=f"stt_save_{entry['id']}",
            ):
                updated = update_saved_journal_transcript(
                    entry["id"],
                    new_text,
                    {"confidence": float(entry["audio_confidence"])},
                    entry.get("audio_features") or {},
                )
                st.toast(f"Updated Journal #{entry['id']} — Text emotion: {updated['emotion']}")
                st.rerun()
