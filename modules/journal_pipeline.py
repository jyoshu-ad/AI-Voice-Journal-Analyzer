"""Reusable voice journal analysis pipeline and result renderer for Streamlit pages."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from config import TARGET_SAMPLE_RATE, UPLOADS_DIR
from database import save_journal, update_journal_transcript
from modules.audio_processing import (
    compute_waveform_preview,
    process_audio_file,
    save_audio_file,
    validate_audio_bytes,
)
from modules.emotion_detection import predict_audio_emotion
from modules.speech_to_text import transcribe_audio
from modules.text_analysis import analyze_text_emotion, get_text_stats
from modules.ui_components import (
    build_emotion_bar_chart,
    build_waveform_chart,
    render_analysis_mode_banner,
    render_copy_button,
    render_prediction_card,
)


def update_saved_journal_transcript(
    journal_id: int,
    new_transcript: str,
    audio_result: dict[str, Any],
    audio_features: dict[str, Any],
) -> dict[str, Any]:
    """Re-run NLP emotion analysis on an updated transcript and persist to SQLite."""
    text_res = analyze_text_emotion(new_transcript)
    if new_transcript.strip():
        combined_conf = round(
            (float(audio_result["confidence"]) + float(text_res["confidence"])) / 2.0, 4
        )
    else:
        combined_conf = round(float(audio_result["confidence"]), 4)
    update_journal_transcript(
        journal_id,
        transcript=new_transcript.strip(),
        text_emotion=text_res["emotion"],
        text_confidence=float(text_res["confidence"]),
        confidence_score=combined_conf,
        text_scores=text_res["scores"],
        audio_features=audio_features,
    )
    return text_res


def run_journal_analysis(
    *,
    audio_bytes: bytes,
    filename: str,
    journal_title: str = "",
    whisper_lang: str = "Auto",
    manual_transcript: str = "",
    apply_noise_reduction: bool = False,
) -> dict[str, Any] | None:
    """Validate, save, process, transcribe, analyze emotions, and persist a journal entry."""
    valid, val_msg = validate_audio_bytes(audio_bytes, filename)
    if not valid:
        st.error(val_msg)
        return None

    saved_path: Path | None = None
    with st.status("Running AI Voice Journal pipeline...", expanded=True) as status:
        try:
            st.write("Saving audio recording...")
            saved_name, saved_path = save_audio_file(audio_bytes, filename)

            st.write("Processing waveform and extracting acoustic features...")
            audio_data = process_audio_file(
                saved_path,
                target_sr=TARGET_SAMPLE_RATE,
                apply_noise_reduction=apply_noise_reduction,
            )
            waveform = audio_data["waveform"]
            sr = audio_data["sample_rate"]
            features = audio_data["features"]

            st.write("Transcribing speech to text...")
            stt_result = transcribe_audio(
                saved_path,
                waveform=waveform,
                sample_rate=sr,
                language=None if whisper_lang == "Auto" else whisper_lang,
            )
            transcript_text = stt_result["text"].strip()
            if not transcript_text and manual_transcript.strip():
                transcript_text = manual_transcript.strip()
                stt_result["note"] = "Using manual transcript provided before analysis."

            st.write("Detecting vocal emotion...")
            audio_result = predict_audio_emotion(
                saved_path,
                waveform=waveform,
                sample_rate=sr,
                features=features,
            )

            st.write("Analyzing transcript emotion...")
            text_result = analyze_text_emotion(transcript_text)

            if transcript_text:
                combined_conf = round(
                    (float(audio_result["confidence"]) + float(text_result["confidence"])) / 2.0,
                    4,
                )
            else:
                combined_conf = round(float(audio_result["confidence"]), 4)

            analysis_mode = f"{audio_result['engine']} | {text_result['engine']}"
            st.write("Saving journal entry to SQLite...")
            journal_id = save_journal(
                audio_filename=saved_name,
                original_filename=filename,
                duration_sec=float(features.get("duration_sec", 0.0)),
                transcript=transcript_text,
                audio_emotion=audio_result["emotion"],
                audio_confidence=float(audio_result["confidence"]),
                text_emotion=text_result["emotion"],
                text_confidence=float(text_result["confidence"]),
                confidence_score=combined_conf,
                audio_scores=audio_result["scores"],
                text_scores=text_result["scores"],
                audio_features=features,
                analysis_mode=analysis_mode,
                notes=journal_title.strip(),
            )

            latest = {
                "journal_id": journal_id,
                "audio_filename": saved_name,
                "original_filename": filename,
                "saved_path": str(saved_path),
                "duration_sec": float(features.get("duration_sec", 0.0)),
                "transcript": transcript_text,
                "stt_result": stt_result,
                "audio_result": audio_result,
                "text_result": text_result,
                "features": features,
                "combined_confidence": combined_conf,
                "notes": journal_title.strip(),
            }
            st.session_state["latest_analysis"] = latest
            status.update(
                label=f"Analysis complete — saved as Journal #{journal_id}",
                state="complete",
            )
            st.toast(f"Saved Voice Journal #{journal_id} to SQLite.")
            return latest
        except Exception as exc:
            status.update(label="Audio analysis failed", state="error")
            if saved_path and saved_path.exists():
                try:
                    saved_path.unlink()
                except OSError:
                    pass
            st.error(f"Could not complete analysis: {exc}")
            return None


def render_latest_analysis_panel(latest: dict[str, Any], *, key_prefix: str = "vj") -> None:
    """Render prediction cards, transcript editor, confidence bars, and waveform."""
    if not latest or "audio_result" not in latest or "text_result" not in latest:
        return

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown(f"## Analysis Results — Journal #{latest['journal_id']}")

    render_analysis_mode_banner(latest)

    p1, p2, p3 = st.columns([1.2, 1.2, 0.9])
    with p1:
        render_prediction_card(
            "Audio Emotion (Speech)",
            latest["audio_result"]["emotion"],
            float(latest["audio_result"]["confidence"]),
            latest["audio_result"]["engine"],
            accent="audio",
        )
    with p2:
        render_prediction_card(
            "Text Emotion (NLP Transcript)",
            latest["text_result"]["emotion"],
            float(latest["text_result"]["confidence"]),
            latest["text_result"]["engine"],
            accent="text",
        )
    with p3:
        st.markdown(
            f"""
            <div class="prediction-card" style="border-top-color:#4A7862;">
                <div class="prediction-source">Combined Score</div>
                <div class="prediction-emotion">{latest['combined_confidence'] * 100:.1f}%</div>
                <div class="prediction-conf" style="color:#4A7862;">Saved to SQLite</div>
                <div class="prediction-engine">Duration: {latest['duration_sec']:.2f}s · ID #{latest['journal_id']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<p class="section-heading">Speech-to-Text Transcript</p>', unsafe_allow_html=True)
        stt_res = latest.get("stt_result", {})
        transcript = (latest.get("transcript") or "").strip()

        if stt_res.get("success"):
            st.caption(
                f"Transcribed by **{stt_res.get('engine')}** "
                f"(language: `{stt_res.get('language', 'auto')}`)"
            )
        elif stt_res.get("error"):
            st.warning(stt_res["error"])

        if transcript:
            stats = get_text_stats(transcript)
            st.markdown(
                f'<div class="transcript-box">{html.escape(transcript)}</div>',
                unsafe_allow_html=True,
            )
            c_copy, c_stats = st.columns([1.2, 2.8])
            with c_copy:
                render_copy_button(
                    transcript,
                    "Copy Transcript",
                    key=f"copy_{key_prefix}_{latest['journal_id']}",
                )
            with c_stats:
                st.caption(
                    f"Words: **{stats['word_count']}** · Sentences: **{stats['sentence_count']}** · "
                    f"Characters: **{stats['char_count']}**"
                )
        else:
            st.info(
                "No transcript text yet. Add or paste the transcript below and click "
                "**Update Transcript & Re-analyze Text**."
            )

        with st.expander("Edit or enter transcript & re-run NLP"):
            edited = st.text_area(
                "Transcript text",
                value=transcript,
                height=110,
                key=f"edit_{key_prefix}_{latest['journal_id']}",
            )
            if st.button(
                "Update Transcript & Re-analyze Text",
                width="content",
                key=f"reanalyze_{key_prefix}_{latest['journal_id']}",
            ):
                updated_text_res = update_saved_journal_transcript(
                    latest["journal_id"],
                    edited,
                    latest["audio_result"],
                    latest["features"],
                )
                latest["transcript"] = edited.strip()
                latest["text_result"] = updated_text_res
                if edited.strip():
                    latest["combined_confidence"] = round(
                        (float(latest["audio_result"]["confidence"]) + float(updated_text_res["confidence"])) / 2.0,
                        4,
                    )
                else:
                    latest["combined_confidence"] = round(float(latest["audio_result"]["confidence"]), 4)
                st.session_state["latest_analysis"] = latest
                st.toast("Transcript updated and NLP re-analyzed.")
                st.rerun()

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            st.plotly_chart(
                build_emotion_bar_chart(latest["audio_result"]["scores"], "Audio Emotion Breakdown"),
                width="stretch",
            )
    with ch2:
        with st.container(border=True):
            st.plotly_chart(
                build_emotion_bar_chart(latest["text_result"]["scores"], "Text Emotion Breakdown"),
                width="stretch",
            )

    audio_path = (
        Path(latest["saved_path"])
        if latest.get("saved_path")
        else UPLOADS_DIR / latest["audio_filename"]
    )
    if audio_path.exists():
        with st.container(border=True):
            try:
                proc = process_audio_file(audio_path, target_sr=TARGET_SAMPLE_RATE)
                times, amps = compute_waveform_preview(proc["waveform"], sr=proc["sample_rate"])
                st.plotly_chart(build_waveform_chart(times, amps, height=210), width="stretch")
            except Exception as exc:
                st.caption(f"Waveform preview unavailable: {exc}")

    b1, b2, _ = st.columns([1.3, 1.3, 2.4])
    with b1:
        if st.button(
            "Deep-Dive Emotion Analysis",
            type="primary",
            width="stretch",
            key=f"nav_ea_{key_prefix}",
        ):
            st.switch_page("pages/3_Emotion_Analysis.py")
    with b2:
        if st.button(
            "View Emotion Trends",
            width="stretch",
            key=f"nav_tr_{key_prefix}",
        ):
            st.switch_page("pages/4_Emotion_Trends.py")
