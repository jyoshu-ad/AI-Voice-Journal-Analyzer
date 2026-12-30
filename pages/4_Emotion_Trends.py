"""Emotion Trends — Daily, weekly, monthly charts, distribution pie chart, and historical analysis."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config import EMOTION_COLORS, EMOTION_ICONS
from database import get_all_journals
from modules.analytics import (
    aggregate_emotion_distribution,
    aggregate_trend_counts,
    compute_summary_metrics,
    journals_to_dataframe,
)
from modules.ui_components import (
    apply_plotly_theme,
    build_pie_chart,
    render_empty_state,
    render_hero,
    render_kpi_card,
)

render_hero(
    eyebrow="Longitudinal Mood Analytics",
    title="Emotion Trends & Insights",
    subtitle=(
        "Explore daily, weekly, and monthly emotion patterns powered by your real SQLite journal history. "
        "Switch between vocal (audio) and linguistic (text) emotions at any time."
    ),
)

journals = get_all_journals()
df = journals_to_dataframe(journals)

if df.empty:
    render_empty_state(
        "",
        "Not Enough Data for Trends Yet",
        "Once you record or upload voice journals, this page automatically builds interactive "
        "daily, weekly, monthly, and distribution charts from your SQLite database.",
    )
    if st.button("Record Your First Voice Journal", type="primary"):
        st.switch_page("pages/2_Voice_Journal.py")
    st.stop()

# Quick links to dedicated period pages
nv1, nv2, nv3, nv4 = st.columns(4)
with nv1:
    if st.button("Daily Emotion Trends", width="stretch", key="all_to_daily"):
        st.switch_page("pages/10_Daily_Trends.py")
with nv2:
    if st.button("Weekly Emotion Trends", width="stretch", key="all_to_weekly"):
        st.switch_page("pages/11_Weekly_Trends.py")
with nv3:
    if st.button("Monthly Emotion Trends", width="stretch", key="all_to_monthly"):
        st.switch_page("pages/12_Monthly_Trends.py")
with nv4:
    if st.button("All Trends Overview", type="primary", width="stretch", key="all_to_self"):
        pass

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# Filter bar
with st.container(border=True):
    f1, f2, f3 = st.columns([1.2, 1.4, 1.2])
    with f1:
        source_label = st.radio(
            "Emotion Source",
            options=["Audio (Voice)", "Text (NLP)"],
            horizontal=True,
        )
        emotion_col = "audio_emotion" if source_label.startswith("Audio") else "text_emotion"
        conf_col = "audio_conf_pct" if source_label.startswith("Audio") else "text_conf_pct"

    with f2:
        min_date = df["date"].min()
        max_date = df["date"].max()
        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

    with f3:
        all_emotions = sorted(df[emotion_col].unique().tolist())
        selected_emotions = st.multiselect(
            "Filter Emotions",
            options=all_emotions,
            default=all_emotions,
        )

# Apply filters safely
filtered = df.copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
    filtered = filtered[(filtered["date"] >= start_d) & (filtered["date"] <= end_d)]
if selected_emotions:
    filtered = filtered[filtered[emotion_col].isin(selected_emotions)]
else:
    filtered = filtered.iloc[0:0]

if filtered.empty:
    st.warning("No journal entries match the selected filters. Adjust the date range or emotions above.")
    st.stop()

# Summary KPIs for filtered range
metrics = compute_summary_metrics(filtered, emotion_col=emotion_col)
dom = metrics["dominant_emotion"]
dom_text = f"{EMOTION_ICONS.get(dom, '')} {dom}" if dom != "—" else "—"

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Filtered Entries", str(metrics["total"]), "Count", "Matching journals")
with k2:
    render_kpi_card("Top Emotion", dom_text, "Mood", source_label)
with k3:
    render_kpi_card("Avg. Confidence", f"{metrics['avg_confidence_pct']:.1f}%", "Score", "Overall AI certainty")
with k4:
    render_kpi_card("Audio/Text Match", f"{metrics['agreement_pct']:.0f}%", "Match", "Consistent predictions")

st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

# Tabs for Daily / Weekly / Monthly
tab_daily, tab_weekly, tab_monthly = st.tabs(["Daily Chart", "Weekly Chart", "Monthly Chart"])

with tab_daily:
    with st.container(border=True):
        daily_df = aggregate_trend_counts(filtered, period="daily", emotion_col=emotion_col)
        fig_d = px.bar(
            daily_df,
            x="period",
            y="count",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            barmode="stack",
            labels={"period": "Date", "count": "Journal Count", "emotion": "Emotion"},
        )
        apply_plotly_theme(fig_d, title=f"Daily Emotion Frequency ({source_label})", height=360)
        fig_d.update_layout(yaxis=dict(dtick=1))
        st.plotly_chart(fig_d, width="stretch")

with tab_weekly:
    with st.container(border=True):
        weekly_df = aggregate_trend_counts(filtered, period="weekly", emotion_col=emotion_col)
        fig_w = px.line(
            weekly_df,
            x="period",
            y="count",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            markers=True,
            labels={"period": "Week", "count": "Journal Count", "emotion": "Emotion"},
        )
        apply_plotly_theme(fig_w, title=f"Weekly Emotion Trend ({source_label})", height=360)
        fig_w.update_traces(line=dict(width=2.6), marker=dict(size=8))
        fig_w.update_layout(yaxis=dict(dtick=1))
        st.plotly_chart(fig_w, width="stretch")

with tab_monthly:
    with st.container(border=True):
        monthly_df = aggregate_trend_counts(filtered, period="monthly", emotion_col=emotion_col)
        fig_m = px.bar(
            monthly_df,
            x="period",
            y="count",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            barmode="group",
            labels={"period": "Month", "count": "Journal Count", "emotion": "Emotion"},
        )
        apply_plotly_theme(fig_m, title=f"Monthly Emotion Overview ({source_label})", height=360)
        fig_m.update_layout(yaxis=dict(dtick=1))
        st.plotly_chart(fig_m, width="stretch")

# Pie chart + Confidence trend
c_pie, c_conf = st.columns([1.0, 1.35])
with c_pie:
    with st.container(border=True):
        dist_df = aggregate_emotion_distribution(filtered, emotion_col=emotion_col)
        st.plotly_chart(
            build_pie_chart(dist_df, title=f"Emotion Distribution ({source_label})", height=350),
            width="stretch",
        )

with c_conf:
    with st.container(border=True):
        conf_df = filtered.sort_values("recording_date")
        fig_c = px.scatter(
            conf_df,
            x="recording_date",
            y=conf_col,
            color=emotion_col,
            color_discrete_map=EMOTION_COLORS,
            size_max=12,
            hover_data=["id", "audio_emotion", "text_emotion", "duration_sec"],
            labels={
                "recording_date": "Recording Date",
                conf_col: "Confidence (%)",
                emotion_col: "Emotion",
            },
        )
        apply_plotly_theme(fig_c, title=f"Confidence Over Time ({source_label})", height=350)
        fig_c.update_traces(marker=dict(size=11, line=dict(width=1, color="#FFFFFF")))
        fig_c.update_layout(yaxis=dict(range=[0, 105]))
        st.plotly_chart(fig_c, width="stretch")

# Historical table + CSV export
with st.container(border=True):
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown('<p class="section-heading">Historical Analysis Table</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-subtext">Complete filtered dataset exported directly from SQLite.</p>',
            unsafe_allow_html=True,
        )
    export_df = filtered[
        [
            "id",
            "recording_date",
            "audio_filename",
            "duration_sec",
            "audio_emotion",
            "audio_conf_pct",
            "text_emotion",
            "text_conf_pct",
            "confidence_pct",
            "transcript",
        ]
    ].rename(
        columns={
            "id": "Journal ID",
            "recording_date": "Recording Date",
            "audio_filename": "Audio Filename",
            "duration_sec": "Duration (s)",
            "audio_emotion": "Audio Emotion",
            "audio_conf_pct": "Audio Confidence (%)",
            "text_emotion": "Text Emotion",
            "text_conf_pct": "Text Confidence (%)",
            "confidence_pct": "Overall Confidence (%)",
            "transcript": "Transcript",
        }
    )
    with h2:
        st.download_button(
            "Export CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="voice_journal_trends.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(export_df, hide_index=True, width="stretch")
