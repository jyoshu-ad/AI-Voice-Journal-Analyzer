"""Home Dashboard — Overview of voice journals, emotion summary, and weekly trends."""

from __future__ import annotations

import html

import plotly.express as px
import streamlit as st

from config import APP_NAME, EMOTION_COLORS, EMOTION_ICONS, SER_MODEL_PATH, UPLOADS_DIR
from database import get_all_journals, get_recent_journals
from modules.ai_runtime import get_system_diagnostics
from modules.analytics import (
    aggregate_emotion_distribution,
    aggregate_trend_counts,
    compute_summary_metrics,
    journals_to_dataframe,
)
from modules.dataset_loader import get_total_dataset_audio_count
from modules.ui_components import (
    apply_plotly_theme,
    build_pie_chart,
    emotion_badge_html,
    render_empty_state,
    render_hero,
    render_kpi_card,
)

render_hero(
    eyebrow="Personal Emotional Wellness Studio",
    title=f"Welcome to {APP_NAME}",
    subtitle=(
        "Record or upload your daily voice reflections, transcribe speech into text, "
        "uncover acoustic and linguistic emotions, and monitor how your mood evolves over time."
    ),
)

journals = get_all_journals()
df = journals_to_dataframe(journals)
metrics = compute_summary_metrics(df, emotion_col="audio_emotion")

# Quick action row
col_a, col_b, col_c, col_d = st.columns([1.25, 1.15, 1.25, 1.35])
with col_a:
    if st.button("Record Voice Journal", type="primary", width="stretch"):
        st.switch_page("pages/2_Voice_Journal.py")
with col_b:
    if st.button("Upload Audio", type="secondary", width="stretch"):
        st.switch_page("pages/3_Upload_Audio.py")
with col_c:
    if st.button("Emotion Trends", type="secondary", width="stretch"):
        st.switch_page("pages/4_Emotion_Trends.py")
with col_d:
    if st.button("Dataset & Model", type="secondary", width="stretch"):
        st.switch_page("pages/7_Dataset_Management.py")

st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

# Count real audio files (uploads + extracted datasets)
upload_audio_count = sum(
    1 for p in UPLOADS_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".mp3", ".m4a"}
) if UPLOADS_DIR.exists() else 0
dataset_audio_count = get_total_dataset_audio_count()
total_audio_files = upload_audio_count + dataset_audio_count
diag = get_system_diagnostics()
eval_metrics = None
if SER_MODEL_PATH.exists():
    try:
        from modules.model_evaluation import load_evaluation_metrics

        eval_metrics = load_evaluation_metrics()
    except Exception:
        eval_metrics = None

if not diag.get("eval_ok", True):
    st.warning(
        f"Model evaluation (scikit-learn) is unavailable in this environment: "
        f"`{diag.get('eval_msg', 'ImportError')}`. "
        "Dataset management, audio upload, voice recording, journal history, and emotion trends remain fully functional."
    )

# KPI Cards
dom_emotion = metrics["dominant_emotion"]
dom_display = dom_emotion if dom_emotion != "—" else "—"

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Total Voice Journals",
        str(metrics["total"]),
        "Journals",
        f"{metrics['total_duration_min']:.1f} min · {metrics['this_week']} this week",
    )
with k2:
    render_kpi_card(
        "Total Audio Files",
        f"{total_audio_files:,}",
        "Audio",
        f"{upload_audio_count} journal · {dataset_audio_count:,} dataset",
    )
with k3:
    render_kpi_card(
        "Most Frequent Mood",
        dom_display,
        "Mood",
        f"Avg confidence {metrics['avg_confidence_pct']:.1f}%",
    )
with k4:
    if not diag.get("eval_ok", True):
        acc_val = "Eval Unavailable"
        acc_hint = "scikit-learn blocked by policy"
    elif eval_metrics and "test_metrics" in eval_metrics:
        acc_val = f"{eval_metrics['test_metrics']['accuracy'] * 100:.1f}%"
        acc_hint = f"Trained {eval_metrics['model_key'].upper()} model (test)"
    else:
        acc_val = "Not Trained"
        acc_hint = "Add datasets to train SER"
    render_kpi_card(
        "SER Model Status",
        acc_val,
        "Model",
        acc_hint,
    )

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

if df.empty:
    render_empty_state(
        "",
        "No Voice Journals Yet",
        "Your dashboard updates automatically with real SQLite data. "
        "Head to the Voice Journal page to record your first entry or upload a WAV, MP3, or M4A file.",
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### 1. Record or Upload")
            st.caption("Speak directly into your microphone or upload a saved WAV, MP3, or M4A reflection.")
    with c2:
        with st.container(border=True):
            st.markdown("#### 2. Speech & NLP Analysis")
            st.caption("Librosa extracts acoustics, Whisper transcribes speech, and models detect 8 emotions.")
    with c3:
        with st.container(border=True):
            st.markdown("#### 3. Track Your Trends")
            st.caption("Every analyzed entry is stored privately in SQLite to power daily, weekly, and monthly charts.")
else:
    # Emotion trend tabs (Daily / Weekly / Monthly) & Emotion summary
    left, right = st.columns([1.65, 1.0])

    with left:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Emotion Trends</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-subtext">Switch between daily, weekly, and monthly voice emotion counts.</p>',
                unsafe_allow_html=True,
            )
            t_day, t_wk, t_mo = st.tabs(["Daily", "Weekly", "Monthly"])
            for tab_obj, period_name in ((t_day, "daily"), (t_wk, "weekly"), (t_mo, "monthly")):
                with tab_obj:
                    trend_df = aggregate_trend_counts(df, period=period_name, emotion_col="audio_emotion")
                    if not trend_df.empty:
                        fig = px.bar(
                            trend_df,
                            x="period",
                            y="count",
                            color="emotion",
                            color_discrete_map=EMOTION_COLORS,
                            barmode="stack",
                            labels={"period": period_name.title(), "count": "Journals", "emotion": "Emotion"},
                        )
                        apply_plotly_theme(fig, height=280)
                        fig.update_layout(yaxis=dict(dtick=1))
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.info("Add more journal entries to populate this chart.")

    with right:
        with st.container(border=True):
            st.markdown('<p class="section-heading">Emotion Summary</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-subtext">Distribution across all saved journals.</p>',
                unsafe_allow_html=True,
            )
            dist_df = aggregate_emotion_distribution(df, emotion_col="audio_emotion")
            if not dist_df.empty:
                pie_fig = build_pie_chart(dist_df, title="", height=320)
                st.plotly_chart(pie_fig, width="stretch")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Recent recordings card
    with st.container(border=True):
        r_head, r_btn = st.columns([3, 1])
        with r_head:
            st.markdown('<p class="section-heading">Recent Recordings</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-subtext">Your latest analyzed voice journals stored in SQLite.</p>',
                unsafe_allow_html=True,
            )
        with r_btn:
            if st.button("View All History →", width="stretch"):
                st.switch_page("pages/5_Journal_History.py")

        recent_items = get_recent_journals(limit=5)
        for item in recent_items:
            title = html.escape(item.get("notes") or item.get("original_filename") or item["audio_filename"])
            transcript_preview = (item.get("transcript") or "").strip()
            if len(transcript_preview) > 105:
                transcript_preview = transcript_preview[:102] + "..."
            preview_html = (
                f" · <em>\"{html.escape(transcript_preview)}\"</em>"
                if transcript_preview
                else " · <em>(No transcript text)</em>"
            )
            audio_badge = emotion_badge_html(item["audio_emotion"], item["audio_confidence"])
            text_badge = emotion_badge_html(item["text_emotion"], item["text_confidence"])
            st.markdown(
                f"""
                <div class="recent-item">
                    <div style="min-width:0; flex:1;">
                        <div class="recent-item-title">#{item['id']} · {title}</div>
                        <div class="recent-item-meta">
                            🗓️ {html.escape(str(item['recording_date']))} · ⏱️ {float(item.get('duration_sec', 0)):.1f}s{preview_html}
                        </div>
                    </div>
                    <div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
                        {audio_badge}
                        {text_badge}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
