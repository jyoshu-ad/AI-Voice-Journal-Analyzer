"""Shared page renderer for dedicated Daily, Weekly, and Monthly Emotion Trend pages."""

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

_PERIOD_CONFIG = {
    "daily": {
        "eyebrow": "Day-by-Day Mood Tracking",
        "title": "Daily Emotion Trends",
        "subtitle": (
            "Review how your vocal and text emotions fluctuate day by day "
            "using real entries stored in SQLite."
        ),
        "chart_title": "Daily Emotion Frequency",
        "x_label": "Date",
        "empty_hint": "Record or upload voice journals across multiple days to see daily patterns.",
        "csv_name": "daily_emotion_trends.csv",
    },
    "weekly": {
        "eyebrow": "Week-over-Week Wellness Analytics",
        "title": "Weekly Emotion Trends",
        "subtitle": (
            "Spot broader emotional shifts across weeks by comparing vocal tone "
            "and journal transcript emotions side by side."
        ),
        "chart_title": "Weekly Emotion Trend",
        "x_label": "Week",
        "empty_hint": "Keep journaling regularly to track your weekly mood momentum.",
        "csv_name": "weekly_emotion_trends.csv",
    },
    "monthly": {
        "eyebrow": "Long-Term Emotional Overview",
        "title": "Monthly Emotion Trends",
        "subtitle": (
            "Zoom out to see your dominant emotions, consistency, and confidence "
            "across months from your saved SQLite journal archive."
        ),
        "chart_title": "Monthly Emotion Overview",
        "x_label": "Month",
        "empty_hint": "As you accumulate journal entries across months, long-term comparisons appear here.",
        "csv_name": "monthly_emotion_trends.csv",
    },
}


def render_period_trend_page(period: str) -> None:
    """Render a dedicated interactive trend page for 'daily', 'weekly', or 'monthly'."""
    if period not in _PERIOD_CONFIG:
        raise ValueError(f"Unsupported trend period: {period}")

    cfg = _PERIOD_CONFIG[period]
    render_hero(
        eyebrow=cfg["eyebrow"],
        title=cfg["title"],
        subtitle=cfg["subtitle"],
    )

    # Quick switcher bar between Daily / Weekly / Monthly / Combined
    nav1, nav2, nav3, nav4 = st.columns(4)
    with nav1:
        if st.button(
            "Daily Trends",
            type="primary" if period == "daily" else "secondary",
            width="stretch",
            key=f"tnav_daily_{period}",
        ):
            if period != "daily":
                st.switch_page("pages/10_Daily_Trends.py")
    with nav2:
        if st.button(
            "Weekly Trends",
            type="primary" if period == "weekly" else "secondary",
            width="stretch",
            key=f"tnav_weekly_{period}",
        ):
            if period != "weekly":
                st.switch_page("pages/11_Weekly_Trends.py")
    with nav3:
        if st.button(
            "Monthly Trends",
            type="primary" if period == "monthly" else "secondary",
            width="stretch",
            key=f"tnav_monthly_{period}",
        ):
            if period != "monthly":
                st.switch_page("pages/12_Monthly_Trends.py")
    with nav4:
        if st.button(
            "All Trends",
            type="secondary",
            width="stretch",
            key=f"tnav_all_{period}",
        ):
            st.switch_page("pages/4_Emotion_Trends.py")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    journals = get_all_journals()
    df = journals_to_dataframe(journals)

    if df.empty:
        render_empty_state(
            "",
            f"No Data for {cfg['title']} Yet",
            cfg["empty_hint"],
        )
        if st.button("Record Your First Voice Journal", type="primary", key=f"t_empty_{period}"):
            st.switch_page("pages/2_Voice_Journal.py")
        return

    # Filter bar
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1.4, 1.2])
        with f1:
            source_label = st.radio(
                "Emotion Source",
                options=["Audio (Voice)", "Text (NLP)"],
                horizontal=True,
                key=f"tsrc_{period}",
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
                key=f"tdate_{period}",
            )

        with f3:
            all_emotions = sorted(df[emotion_col].unique().tolist())
            selected_emotions = st.multiselect(
                "Filter Emotions",
                options=all_emotions,
                default=all_emotions,
                key=f"temo_{period}",
            )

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
        return

    # KPI Row
    metrics = compute_summary_metrics(filtered, emotion_col=emotion_col)
    trend_df = aggregate_trend_counts(filtered, period=period, emotion_col=emotion_col)
    unique_periods = int(trend_df["period"].nunique()) if not trend_df.empty else 0
    dom = metrics["dominant_emotion"]
    dom_text = f"{EMOTION_ICONS.get(dom, '')} {dom}" if dom != "—" else "—"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Matching Journals", str(metrics["total"]), "Count", f"Across {unique_periods} {period} bucket(s)")
    with k2:
        render_kpi_card("Top Emotion", dom_text, "Mood", source_label)
    with k3:
        render_kpi_card("Avg. Confidence", f"{metrics['avg_confidence_pct']:.1f}%", "Score", "Overall AI certainty")
    with k4:
        render_kpi_card("Audio/Text Match", f"{metrics['agreement_pct']:.0f}%", "Match", "Consistent predictions")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # Main period chart
    with st.container(border=True):
        if period == "daily":
            fig = px.bar(
                trend_df,
                x="period",
                y="count",
                color="emotion",
                color_discrete_map=EMOTION_COLORS,
                barmode="stack",
                labels={"period": cfg["x_label"], "count": "Journal Count", "emotion": "Emotion"},
            )
            apply_plotly_theme(fig, title=f"{cfg['chart_title']} ({source_label})", height=380)
            fig.update_layout(yaxis=dict(dtick=1))
        elif period == "weekly":
            fig = px.line(
                trend_df,
                x="period",
                y="count",
                color="emotion",
                color_discrete_map=EMOTION_COLORS,
                markers=True,
                labels={"period": cfg["x_label"], "count": "Journal Count", "emotion": "Emotion"},
            )
            apply_plotly_theme(fig, title=f"{cfg['chart_title']} ({source_label})", height=380)
            fig.update_traces(line=dict(width=2.8), marker=dict(size=9))
            fig.update_layout(yaxis=dict(dtick=1))
        else:
            fig = px.bar(
                trend_df,
                x="period",
                y="count",
                color="emotion",
                color_discrete_map=EMOTION_COLORS,
                barmode="group",
                labels={"period": cfg["x_label"], "count": "Journal Count", "emotion": "Emotion"},
            )
            apply_plotly_theme(fig, title=f"{cfg['chart_title']} ({source_label})", height=380)
            fig.update_layout(yaxis=dict(dtick=1))
        st.plotly_chart(fig, width="stretch")

    # Donut distribution + Confidence scatter
    c_pie, c_conf = st.columns([1.0, 1.35])
    with c_pie:
        with st.container(border=True):
            dist_df = aggregate_emotion_distribution(filtered, emotion_col=emotion_col)
            st.plotly_chart(
                build_pie_chart(dist_df, title=f"Emotion Distribution ({source_label})", height=340),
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
                hover_data=["id", "audio_emotion", "text_emotion", "duration_sec"],
                labels={
                    "recording_date": "Recording Date",
                    conf_col: "Confidence (%)",
                    emotion_col: "Emotion",
                },
            )
            apply_plotly_theme(fig_c, title=f"Confidence Over Time ({source_label})", height=340)
            fig_c.update_traces(marker=dict(size=11, line=dict(width=1, color="#FFFFFF")))
            fig_c.update_layout(yaxis=dict(range=[0, 105]))
            st.plotly_chart(fig_c, width="stretch")

    # Aggregated table & CSV export
    with st.container(border=True):
        h1, h2 = st.columns([3, 1])
        with h1:
            st.markdown(f'<p class="section-heading">{cfg["x_label"]} Summary Table</p>', unsafe_allow_html=True)
            st.markdown(
                '<p class="section-subtext">Grouped counts computed directly from SQLite journal records.</p>',
                unsafe_allow_html=True,
            )
        summary_table = trend_df.rename(
            columns={"period": cfg["x_label"], "emotion": "Emotion", "count": "Journal Count"}
        )
        with h2:
            st.download_button(
                "Export CSV",
                data=summary_table.to_csv(index=False).encode("utf-8"),
                file_name=cfg["csv_name"],
                mime="text/csv",
                width="stretch",
                key=f"tdl_{period}",
            )
        st.dataframe(summary_table, hide_index=True, width="stretch")
