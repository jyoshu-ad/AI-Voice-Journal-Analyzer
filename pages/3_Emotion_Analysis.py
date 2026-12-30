"""Emotion Analysis — Deep-dive inspection of Audio SER vs. Text NLP predictions."""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config import EMOTIONS, EMOTION_ICONS, SUPPORTED_AUDIO_FORMATS, TARGET_SAMPLE_RATE, UPLOADS_DIR
from database import get_all_journals
from modules.audio_processing import (
    compute_mel_spectrogram,
    compute_waveform_preview,
    process_audio_file,
    validate_audio_bytes,
)
from modules.emotion_detection import predict_audio_emotion
from modules.text_analysis import analyze_text_emotion, get_text_stats
from modules.ui_components import (
    build_emotion_bar_chart,
    build_emotion_comparison_chart,
    build_spectrogram_chart,
    build_waveform_chart,
    render_copy_button,
    render_empty_state,
    render_hero,
    render_prediction_card,
)

render_hero(
    eyebrow="Dual-Modality Emotion Intelligence",
    title="Emotion Detection Lab",
    subtitle=(
        "Inspect vocal emotion (trained SER / Wav2Vec2 / DSP) and linguistic emotion "
        "(transcript NLP / DistilRoBERTa) side by side across all eight emotion classes."
    ),
)

tab_journal, tab_quick_audio, tab_text = st.tabs(
    ["Saved Journal Deep-Dive", "Quick Audio Test", "Analyze Any Text (NLP)"]
)

with tab_journal:
    journals = get_all_journals()
    if not journals:
        render_empty_state(
            "",
            "No Analyzed Journals Found",
            "Record or upload a voice journal first so you can inspect separate audio and text emotion scores, "
            "waveforms, Mel spectrograms, and acoustic metrics here.",
        )
        if st.button("Go to Voice Journal", type="primary"):
            st.switch_page("pages/2_Voice_Journal.py")
    else:
        latest_id = st.session_state.get("latest_analysis", {}).get("journal_id")
        options = {
            f"#{j['id']} · {j.get('notes') or j.get('original_filename') or j['audio_filename']} ({j['recording_date']})": j
            for j in journals
        }
        labels = list(options.keys())
        default_idx = 0
        if latest_id is not None:
            for idx, j in enumerate(journals):
                if j["id"] == latest_id:
                    default_idx = idx
                    break

        selected_label = st.selectbox("Select a voice journal to inspect", labels, index=default_idx)
        entry = options[selected_label]

        audio_scores = entry.get("audio_scores") or {e: 0.0 for e in EMOTIONS}
        text_scores = entry.get("text_scores") or {e: 0.0 for e in EMOTIONS}
        features = entry.get("audio_features") or {}
        engine_parts = (entry.get("analysis_mode") or "").split("|")
        audio_engine = engine_parts[0].strip() if engine_parts and engine_parts[0].strip() else "Audio Model"
        text_engine = engine_parts[1].strip() if len(engine_parts) > 1 and engine_parts[1].strip() else "Text NLP"

        # Audio vs Text cards
        c1, c2 = st.columns(2)
        with c1:
            render_prediction_card(
                "Audio Emotion (Voice Signal)",
                entry["audio_emotion"],
                float(entry["audio_confidence"]),
                audio_engine,
                accent="audio",
            )
        with c2:
            render_prediction_card(
                "Text Emotion (Transcript NLP)",
                entry["text_emotion"],
                float(entry["text_confidence"]),
                text_engine,
                accent="text",
            )

        # Agreement insight
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        if entry["audio_emotion"] == entry["text_emotion"]:
            st.success(
                f"Audio and Text Agree: Both your vocal tone and spoken words reflect "
                f"**{entry['audio_emotion']}**."
            )
        else:
            st.info(
                f"Contrast Detected: Your voice sounded **{entry['audio_emotion']}** "
                f"while your words expressed **{entry['text_emotion']}**. "
                "Tone and wording often diverge when processing complex emotions."
            )

        # Playback + Transcript
        audio_path = UPLOADS_DIR / entry["audio_filename"]
        with st.container(border=True):
            p_col, t_col = st.columns([1.0, 1.4])
            with p_col:
                st.markdown('<p class="section-heading">Recording Playback</p>', unsafe_allow_html=True)
                if audio_path.exists():
                    st.audio(str(audio_path))
                else:
                    st.warning("Audio file is no longer present in `uploads/`.")
                st.caption(
                    f"Recorded: **{entry['recording_date']}**  \n"
                    f"Duration: **{float(entry.get('duration_sec', 0)):.2f}s**  \n"
                    f"Combined Confidence: **{float(entry.get('confidence_score', 0)) * 100:.1f}%**"
                )
            with t_col:
                st.markdown('<p class="section-heading">Transcript</p>', unsafe_allow_html=True)
                transcript = (entry.get("transcript") or "").strip()
                if transcript:
                    st.markdown(
                        f'<div class="transcript-box">{html.escape(transcript)}</div>',
                        unsafe_allow_html=True,
                    )
                    render_copy_button(transcript, "Copy Transcript", key=f"copy_ea_{entry['id']}")
                else:
                    st.caption("No transcript was stored for this journal entry.")

        # Grouped comparison chart
        with st.container(border=True):
            st.plotly_chart(
                build_emotion_comparison_chart(audio_scores, text_scores, height=340),
                width="stretch",
            )

        # Individual probability charts + table
        b1, b2 = st.columns(2)
        with b1:
            with st.container(border=True):
                st.plotly_chart(
                    build_emotion_bar_chart(audio_scores, "Audio Confidence Scores", height=295),
                    width="stretch",
                )
        with b2:
            with st.container(border=True):
                st.plotly_chart(
                    build_emotion_bar_chart(text_scores, "Text Confidence Scores", height=295),
                    width="stretch",
                )

        # Table of all 8 emotion scores
        with st.container(border=True):
            st.markdown('<p class="section-heading">Complete Emotion Score Matrix</p>', unsafe_allow_html=True)
            rows = []
            for em in EMOTIONS:
                a_pct = round(float(audio_scores.get(em, 0.0)) * 100.0, 1)
                t_pct = round(float(text_scores.get(em, 0.0)) * 100.0, 1)
                rows.append(
                    {
                        "Emotion": f"{EMOTION_ICONS.get(em, '')} {em}",
                        "Audio (%)": a_pct,
                        "Text (%)": t_pct,
                        "Average (%)": round((a_pct + t_pct) / 2.0, 1),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        # Acoustic visualizations (Librosa)
        if audio_path.exists():
            with st.container(border=True):
                st.markdown('<p class="section-heading">Acoustic Signal Analysis (Librosa)</p>', unsafe_allow_html=True)
                try:
                    proc = process_audio_file(audio_path, target_sr=TARGET_SAMPLE_RATE)
                    wf = proc["waveform"]
                    sr = proc["sample_rate"]
                    live_feats = features or proc["features"]

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Pitch (Median F0)", f"{float(live_feats.get('pitch_mean_hz', 0)):.1f} Hz")
                    m2.metric("RMS Energy", f"{float(live_feats.get('rms_mean', 0)):.4f}")
                    m3.metric("Spectral Centroid", f"{float(live_feats.get('spectral_centroid_mean', 0)):.0f} Hz")
                    m4.metric("Speaking Onsets/s", f"{float(live_feats.get('onset_rate_per_sec', 0)):.2f}")

                    times_w, amps_w = compute_waveform_preview(wf, sr=sr)
                    st.plotly_chart(build_waveform_chart(times_w, amps_w, height=220), width="stretch")

                    times_s, freqs_s, mel_db = compute_mel_spectrogram(wf, sr=sr)
                    st.plotly_chart(
                        build_spectrogram_chart(times_s, freqs_s, mel_db, height=260),
                        width="stretch",
                    )
                except Exception as exc:
                    st.warning(f"Could not generate acoustic plots: {exc}")

with tab_quick_audio:
    with st.container(border=True):
        st.markdown('<p class="section-heading">Instant Audio Emotion Detection</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-subtext">'
            'Upload a WAV, MP3, or M4A sample to test speech emotion prediction and inspect confidence scores '
            'without modifying your saved journal history.'
            '</p>',
            unsafe_allow_html=True,
        )
        test_audio = st.file_uploader(
            "Upload an audio file to test",
            type=SUPPORTED_AUDIO_FORMATS,
            key="ea_quick_audio_uploader",
        )
        if test_audio is not None:
            raw_bytes = test_audio.getvalue()
            ok, msg = validate_audio_bytes(raw_bytes, test_audio.name)
            if not ok:
                st.error(msg)
            else:
                st.audio(raw_bytes)
                if st.button("Detect Emotion", type="primary", key="ea_quick_detect_btn"):
                    ext = Path(test_audio.name).suffix.lower() or ".wav"
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                            tmp.write(raw_bytes)
                            tmp_path = Path(tmp.name)
                        with st.spinner("Extracting Librosa features and predicting emotion..."):
                            proc = process_audio_file(tmp_path, target_sr=TARGET_SAMPLE_RATE)
                            pred = predict_audio_emotion(
                                tmp_path,
                                waveform=proc["waveform"],
                                sample_rate=proc["sample_rate"],
                                features=proc["features"],
                            )
                        c_card, c_chart = st.columns([1.0, 1.45])
                        with c_card:
                            render_prediction_card(
                                "Detected Voice Emotion",
                                pred["emotion"],
                                float(pred["confidence"]),
                                pred["engine"],
                                accent="audio",
                            )
                            if pred.get("note"):
                                st.caption(pred["note"])
                        with c_chart:
                            st.plotly_chart(
                                build_emotion_bar_chart(pred["scores"], "Speech Emotion Confidence", height=300),
                                width="stretch",
                            )
                        times_w, amps_w = compute_waveform_preview(proc["waveform"], sr=proc["sample_rate"])
                        st.plotly_chart(build_waveform_chart(times_w, amps_w, height=200), width="stretch")
                        times_s, freqs_s, mel_db = compute_mel_spectrogram(proc["waveform"], sr=proc["sample_rate"])
                        st.plotly_chart(
                            build_spectrogram_chart(times_s, freqs_s, mel_db, height=240),
                            width="stretch",
                        )
                    except Exception as exc:
                        st.error(f"Could not analyze audio file: {exc}")
                    finally:
                        if tmp_path and tmp_path.exists():
                            try:
                                tmp_path.unlink()
                            except OSError:
                                pass

with tab_text:
    with st.container(border=True):
        st.markdown('<p class="section-heading">Standalone Text Emotion Analyzer</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-subtext">Test the NLP emotion engine on any journal paragraph without recording audio.</p>',
            unsafe_allow_html=True,
        )
        sample_text = st.text_area(
            "Enter journal text",
            placeholder="Today was really encouraging! I finished my project early and feel calm and proud of my progress.",
            height=130,
            key="standalone_nlp_text",
        )
        if st.button("Analyze Text Emotion", type="primary", key="standalone_nlp_btn"):
            if not sample_text.strip():
                st.warning("Please enter some text to analyze.")
            else:
                res = analyze_text_emotion(sample_text)
                stats = get_text_stats(sample_text)
                c_card, c_chart = st.columns([1.0, 1.5])
                with c_card:
                    render_prediction_card(
                        "Predicted Text Emotion",
                        res["emotion"],
                        float(res["confidence"]),
                        res["engine"],
                        accent="text",
                    )
                    st.caption(
                        f"Words: **{stats['word_count']}** · Sentences: **{stats['sentence_count']}** · "
                        f"Avg Word Length: **{stats['avg_word_length']}**"
                    )
                    if res.get("matched_terms"):
                        st.caption("Detected cues: " + ", ".join(f"`{t}`" for t in res["matched_terms"]))
                with c_chart:
                    st.plotly_chart(
                        build_emotion_bar_chart(res["scores"], "NLP Emotion Scores", height=300),
                        width="stretch",
                    )
