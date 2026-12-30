"""Shared Streamlit UI helpers, theme loader, Plotly builders, and copy button."""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import (
    APP_SHORT_NAME,
    APP_TAGLINE,
    CSS_PATH,
    EMOTIONS,
    EMOTION_COLORS,
    EMOTION_SOFT_BG,
)
from modules.ai_runtime import get_system_diagnostics


def load_custom_css() -> None:
    """Inject the application's warm off-white, deep navy, sage green, and blue stylesheet."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar_header() -> None:
    """Render shared branding and live runtime status in the sidebar."""
    diag = get_system_diagnostics()
    if diag["whisper_ok"] and diag["transformers_ok"]:
        dot_cls = "green"
        short_status = "Local AI Ready"
    elif diag.get("trained_ser_ok"):
        dot_cls = "green"
        short_status = "Trained SER Ready"
    elif diag["hf_token_present"]:
        dot_cls = "blue"
        short_status = "Cloud Inference Ready"
    else:
        dot_cls = "amber"
        short_status = "Compatibility Mode"

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <p class="sidebar-brand-title">{html.escape(APP_SHORT_NAME)}</p>
                <p class="sidebar-brand-sub">{html.escape(APP_TAGLINE)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        ser_label = "Ready" if diag.get("trained_ser_ok") else ("Blocked" if not diag.get("eval_ok", True) else "Not trained")
        eval_label = "Ready" if diag.get("eval_ok", True) else "Blocked"
        stt_label = "Ready" if diag["whisper_ok"] else ("Cloud" if diag["hf_token_present"] else "Manual")
        st.markdown(
            f"""
            <div class="sidebar-status-box">
                <div class="sidebar-status-label">System Status</div>
                <div><span class="status-dot {dot_cls}"></span><strong>{html.escape(short_status)}</strong></div>
                <div style="margin-top:4px; color:#5B6777; font-size:0.73rem;">
                    SER: {ser_label} · Eval: {eval_label} · STT: {stt_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a clean editorial page header."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, tag: str = "", hint: str = "") -> None:
    """Render a clean KPI metric card."""
    clean_tag = "".join(ch for ch in tag if ch.isascii() and (ch.isalnum() or ch in " .-/")) if tag else ""
    tag_html = f'<span class="kpi-tag">{html.escape(clean_tag)}</span>' if clean_tag else ""
    hint_html = f'<div class="kpi-hint">{html.escape(hint)}</div>' if hint else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                {tag_html}
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def emotion_badge_html(emotion: str, confidence: float | None = None) -> str:
    """Build an accessible colored badge for an emotion label."""
    safe_emotion = emotion if emotion in EMOTION_COLORS else "Neutral"
    color = EMOTION_COLORS[safe_emotion]
    bg = EMOTION_SOFT_BG[safe_emotion]
    conf_text = f" · {confidence * 100:.1f}%" if confidence is not None else ""
    return (
        f'<span class="emotion-pill" '
        f'style="color:{color}; background:{bg}; border-color:{color}33;">'
        f"{html.escape(safe_emotion)}{conf_text}</span>"
    )


def render_prediction_card(
    source_label: str,
    emotion: str,
    confidence: float,
    engine: str,
    accent: str = "audio",
) -> None:
    """Render an audio or text emotion prediction card."""
    color = EMOTION_COLORS.get(emotion, "#4A7862")
    accent_cls = "audio-accent" if accent == "audio" else "text-accent"
    st.markdown(
        f"""
        <div class="prediction-card {accent_cls}">
            <div class="prediction-source">{html.escape(source_label)}</div>
            <div class="prediction-emotion">{html.escape(emotion)}</div>
            <div class="prediction-conf" style="color:{color};">Confidence: {confidence * 100:.1f}%</div>
            <div class="prediction-engine">Engine: {html.escape(engine)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, message: str) -> None:
    """Render a clean empty state container without decorative clutter."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-title">{html.escape(title)}</div>
            <div class="empty-state-text">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_copy_button(text: str, button_label: str = "Copy Transcript", key: str = "copy_btn") -> None:
    """Render a working clipboard copy button with fallback for iframe sandboxes."""
    payload = json.dumps(text)
    safe_label = html.escape(button_label)
    safe_id = "".join(ch for ch in key if ch.isalnum() or ch in "_-") or "copy_btn"
    snippet = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0;">
            <button id="{safe_id}" style="
                background-color: #4A7862;
                color: #FFFFFF;
                border: 1px solid #4A7862;
                border-radius: 7px;
                padding: 7px 14px;
                font-size: 13px;
                font-weight: 600;
                cursor: pointer;
            ">{safe_label}</button>
            <span id="{safe_id}_msg" style="
                margin-left: 10px;
                font-size: 12.5px;
                color: #4A7862;
                font-weight: 600;
            "></span>
        </div>
        <script>
        const btn = document.getElementById("{safe_id}");
        const msg = document.getElementById("{safe_id}_msg");
        const content = {payload};
        btn.addEventListener("click", async () => {{
            let copied = false;
            try {{
                if (navigator.clipboard && window.isSecureContext) {{
                    await navigator.clipboard.writeText(content);
                    copied = true;
                }}
            }} catch (e) {{
                copied = false;
            }}
            if (!copied) {{
                const ta = document.createElement("textarea");
                ta.value = content;
                ta.style.position = "fixed";
                ta.style.left = "-9999px";
                document.body.appendChild(ta);
                ta.focus();
                ta.select();
                try {{
                    copied = document.execCommand("copy");
                }} catch (e) {{
                    copied = false;
                }}
                document.body.removeChild(ta);
            }}
            if (copied) {{
                msg.style.color = "#4A7862";
                msg.textContent = "Copied";
                setTimeout(() => {{ msg.textContent = ""; }}, 2200);
            }} else {{
                msg.style.color = "#B07D2B";
                msg.textContent = "Select text above to copy manually.";
            }}
        }});
        </script>
        """
    if hasattr(st, "iframe"):
        st.iframe(snippet, height=44)
    else:
        components.html(snippet, height=44)


def apply_plotly_theme(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    """Apply consistent warm off-white, navy, sage, and slate-blue styling to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#13233A"), x=0.01) if title else None,
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 24, b=24),
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(250,248,245,0.7)",
        font=dict(family="sans-serif", color="#2C3E55", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0)",
        ),
        xaxis=dict(gridcolor="#E4DFD5", linecolor="#CFC8BA"),
        yaxis=dict(gridcolor="#E4DFD5", linecolor="#CFC8BA"),
    )
    return fig


def build_emotion_bar_chart(
    scores: dict[str, float],
    title: str = "Emotion Confidence Scores",
    height: int = 310,
) -> go.Figure:
    """Create a horizontal bar chart showing confidence for all 8 emotions."""
    ordered = sorted(
        [(e, round(float(scores.get(e, 0.0)) * 100.0, 1)) for e in EMOTIONS],
        key=lambda pair: pair[1],
    )
    labels = [e for e, _ in ordered]
    values = [v for _, v in ordered]
    colors = [EMOTION_COLORS[e] for e, _ in ordered]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            hovertemplate="%{y}: <b>%{x:.1f}%</b><extra></extra>",
        )
    )
    apply_plotly_theme(fig, title=title, height=height)
    max_val = max(values) if values else 100.0
    fig.update_layout(xaxis=dict(range=[0, min(115, max(25, max_val * 1.25))], title="Confidence (%)"))
    return fig


def build_emotion_comparison_chart(
    audio_scores: dict[str, float],
    text_scores: dict[str, float],
    height: int = 340,
) -> go.Figure:
    """Build a grouped bar chart comparing Audio SER vs Text NLP scores."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Audio Emotion (Voice)",
            x=EMOTIONS,
            y=[round(float(audio_scores.get(e, 0.0)) * 100.0, 1) for e in EMOTIONS],
            marker_color="#4A7862",
            hovertemplate="Voice · %{x}: <b>%{y:.1f}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Text Emotion (NLP)",
            x=EMOTIONS,
            y=[round(float(text_scores.get(e, 0.0)) * 100.0, 1) for e in EMOTIONS],
            marker_color="#3B6E8C",
            hovertemplate="Text · %{x}: <b>%{y:.1f}%</b><extra></extra>",
        )
    )
    apply_plotly_theme(fig, title="Voice vs. Text Emotion Comparison", height=height)
    fig.update_layout(barmode="group", yaxis_title="Confidence (%)")
    return fig


def build_waveform_chart(times: np.ndarray, amplitudes: np.ndarray, height: int = 240) -> go.Figure:
    """Render an interactive audio waveform plot."""
    fig = go.Figure(
        go.Scatter(
            x=times,
            y=amplitudes,
            mode="lines",
            line=dict(color="#3B6E8C", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(59, 110, 140, 0.14)",
            hovertemplate="Time: %{x:.2f}s<br>Amplitude: %{y:.3f}<extra></extra>",
        )
    )
    apply_plotly_theme(fig, title="Audio Waveform (Preprocessed)", height=height)
    fig.update_layout(xaxis_title="Time (seconds)", yaxis_title="Amplitude")
    return fig


def build_spectrogram_chart(
    times: np.ndarray,
    freqs: np.ndarray,
    mel_db: np.ndarray,
    height: int = 270,
) -> go.Figure:
    """Render a Mel spectrogram heatmap using a deep navy-to-sage colorscale."""
    fig = go.Figure(
        go.Heatmap(
            x=times,
            y=freqs,
            z=mel_db,
            colorscale=[
                [0.0, "#13233A"],
                [0.35, "#2C4D6E"],
                [0.65, "#3B6E8C"],
                [0.85, "#4A7862"],
                [1.0, "#DCE8E1"],
            ],
            colorbar=dict(title="dB"),
            hovertemplate="Time: %{x:.2f}s<br>Freq: %{y:.0f} Hz<br>Power: %{z:.1f} dB<extra></extra>",
        )
    )
    apply_plotly_theme(fig, title="Log-Mel Spectrogram", height=height)
    fig.update_layout(xaxis_title="Time (seconds)", yaxis_title="Frequency (Hz)")
    return fig


def build_pie_chart(dist_df, title: str = "Emotion Distribution", height: int = 340) -> go.Figure:
    """Render a clean donut chart for emotion distribution."""
    fig = px.pie(
        dist_df,
        names="emotion",
        values="count",
        color="emotion",
        color_discrete_map=EMOTION_COLORS,
        hole=0.52,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="%{label}: <b>%{value}</b> entries (%{percent})<extra></extra>",
    )
    apply_plotly_theme(fig, title=title, height=height)
    fig.update_layout(showlegend=True)
    return fig


def build_confusion_matrix_chart(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    title: str = "Confusion Matrix (Held-Out Test Set)",
    height: int = 380,
) -> go.Figure:
    """Render an interactive Plotly confusion matrix heatmap with value annotations."""
    z = np.asarray(cm, dtype=int)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=z,
            texttemplate="%{text}",
            textfont=dict(size=12, color="#13233A"),
            colorscale=[
                [0.0, "#FAF8F5"],
                [0.4, "#DCE8E1"],
                [0.7, "#84A997"],
                [1.0, "#4A7862"],
            ],
            colorbar=dict(title="Count"),
            hovertemplate="Actual: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Count: <b>%{z}</b><extra></extra>",
        )
    )
    apply_plotly_theme(fig, title=title, height=height)
    fig.update_layout(
        xaxis=dict(title="Predicted Label", side="bottom"),
        yaxis=dict(title="True Label", autorange="reversed"),
    )
    return fig


def render_analysis_mode_banner(analysis_dict: dict[str, Any]) -> None:
    """Display an informative note if fallback engines were used for the current result."""
    audio_fb = analysis_dict.get("audio_result", {}).get("is_fallback", False)
    text_fb = analysis_dict.get("text_result", {}).get("is_fallback", False)
    if audio_fb or text_fb:
        parts = []
        if audio_fb:
            parts.append("Audio used deterministic Librosa Acoustic DSP")
        if text_fb:
            parts.append("Text used the Rule-Based NLP Lexicon")
        st.info(
            "Compatibility Mode active: "
            + " · ".join(parts)
            + ". Scores are computed deterministically from extracted acoustic or text features."
        )
