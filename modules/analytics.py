"""Pandas and NumPy data aggregation helpers for dashboard and trend charts."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from config import EMOTIONS


def journals_to_dataframe(journals: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw journal records from SQLite into a typed Pandas DataFrame."""
    if not journals:
        return pd.DataFrame(
            columns=[
                "id",
                "recording_date",
                "date",
                "audio_filename",
                "original_filename",
                "duration_sec",
                "transcript",
                "audio_emotion",
                "audio_confidence",
                "text_emotion",
                "text_confidence",
                "confidence_score",
                "analysis_mode",
                "notes",
            ]
        )

    df = pd.DataFrame(journals).copy()
    df["recording_date"] = pd.to_datetime(df["recording_date"], errors="coerce")
    df = df.dropna(subset=["recording_date"]).sort_values("recording_date")
    df["date"] = df["recording_date"].dt.date
    df["day_name"] = df["recording_date"].dt.strftime("%a")
    df["week_label"] = df["recording_date"].dt.strftime("%Y-W%W")
    df["month_label"] = df["recording_date"].dt.strftime("%Y-%m")
    df["confidence_pct"] = (df["confidence_score"].astype(float) * 100.0).round(1)
    df["audio_conf_pct"] = (df["audio_confidence"].astype(float) * 100.0).round(1)
    df["text_conf_pct"] = (df["text_confidence"].astype(float) * 100.0).round(1)
    return df


def compute_summary_metrics(df: pd.DataFrame, emotion_col: str = "audio_emotion") -> dict[str, Any]:
    """Compute top-level KPI metrics for the Home dashboard."""
    if df.empty:
        return {
            "total": 0,
            "this_week": 0,
            "dominant_emotion": "—",
            "avg_confidence_pct": 0.0,
            "agreement_pct": 0.0,
            "total_duration_min": 0.0,
        }

    cutoff = datetime.now() - timedelta(days=7)
    this_week = int((df["recording_date"] >= cutoff).sum())
    dominant = str(df[emotion_col].mode().iloc[0]) if not df[emotion_col].empty else "—"
    avg_conf = float(np.mean(df["confidence_score"].astype(float)) * 100.0)
    agreement = float(np.mean(df["audio_emotion"] == df["text_emotion"]) * 100.0)
    total_dur_min = float(np.sum(df["duration_sec"].astype(float)) / 60.0)

    return {
        "total": int(len(df)),
        "this_week": this_week,
        "dominant_emotion": dominant,
        "avg_confidence_pct": round(avg_conf, 1),
        "agreement_pct": round(agreement, 1),
        "total_duration_min": round(total_dur_min, 1),
    }


def aggregate_emotion_distribution(
    df: pd.DataFrame,
    emotion_col: str = "audio_emotion",
) -> pd.DataFrame:
    """Return emotion counts and percentages ordered consistently."""
    if df.empty:
        return pd.DataFrame(columns=["emotion", "count", "percentage"])

    counts = df[emotion_col].value_counts()
    rows = []
    total = float(len(df))
    for emotion in EMOTIONS:
        cnt = int(counts.get(emotion, 0))
        if cnt > 0:
            rows.append(
                {
                    "emotion": emotion,
                    "count": cnt,
                    "percentage": round((cnt / total) * 100.0, 1),
                }
            )
    return pd.DataFrame(rows)


def aggregate_trend_counts(
    df: pd.DataFrame,
    period: str = "daily",
    emotion_col: str = "audio_emotion",
) -> pd.DataFrame:
    """Aggregate emotion counts by 'daily', 'weekly', or 'monthly' buckets."""
    if df.empty:
        return pd.DataFrame(columns=["period", "emotion", "count"])

    temp = df.copy()
    if period == "daily":
        temp["period"] = temp["recording_date"].dt.strftime("%Y-%m-%d")
    elif period == "weekly":
        week_start = temp["recording_date"] - pd.to_timedelta(
            temp["recording_date"].dt.day_of_week, unit="D"
        )
        temp["period"] = "Wk of " + week_start.dt.strftime("%b %d, %Y")
        temp["_sort_key"] = week_start.dt.strftime("%Y-%m-%d")
    elif period == "monthly":
        temp["period"] = temp["recording_date"].dt.strftime("%b %Y")
        temp["_sort_key"] = temp["recording_date"].dt.strftime("%Y-%m")
    else:
        raise ValueError(f"Unsupported period: {period}")

    if "_sort_key" in temp.columns:
        grouped = (
            temp.groupby(["_sort_key", "period", emotion_col])
            .size()
            .reset_index(name="count")
            .sort_values("_sort_key")
            .rename(columns={emotion_col: "emotion"})
        )
        return grouped[["period", "emotion", "count"]]

    grouped = (
        temp.groupby(["period", emotion_col])
        .size()
        .reset_index(name="count")
        .sort_values("period")
        .rename(columns={emotion_col: "emotion"})
    )
    return grouped


def aggregate_weekly_scores(df: pd.DataFrame, score_key: str = "audio_scores") -> pd.DataFrame:
    """Average emotion probability scores per day."""
    if df.empty:
        return pd.DataFrame()

    rows = []
    for _, row in df.iterrows():
        scores = row.get(score_key)
        if not isinstance(scores, dict) or not scores:
            continue
        rec_date = row["recording_date"]
        for emotion in EMOTIONS:
            rows.append(
                {
                    "date": rec_date.strftime("%Y-%m-%d"),
                    "emotion": emotion,
                    "score_pct": round(float(scores.get(emotion, 0.0)) * 100.0, 1),
                }
            )
    if not rows:
        return pd.DataFrame()

    score_df = pd.DataFrame(rows)
    return (
        score_df.groupby(["date", "emotion"], as_index=False)["score_pct"]
        .mean()
        .sort_values("date")
    )
