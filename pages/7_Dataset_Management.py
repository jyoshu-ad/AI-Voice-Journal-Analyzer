"""Dataset Management — Scan, validate, visualize, and document RAVDESS, CREMA-D, and TESS."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from config import DATASET_INFO, EMOTION_COLORS
from modules.dataset_loader import get_label_mapping_dataframe, scan_datasets
from modules.ui_components import (
    apply_plotly_theme,
    build_pie_chart,
    render_empty_state,
    render_hero,
    render_kpi_card,
)

render_hero(
    eyebrow="Speech Emotion Corpus Integration",
    title="Dataset Management",
    subtitle=(
        "Manage and verify extracted WAV audio files from RAVDESS, CREMA-D, and TESS. "
        "Inspect emotion distributions, speaker counts, label mappings, and file quality checks."
    ),
)

# Controls
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.0])
    with c1:
        validate_audio = st.checkbox("Validate WAV headers", value=True)
    with c2:
        check_dupes = st.checkbox("Check duplicate files", value=True)
    with c3:
        include_song = st.checkbox("Include RAVDESS song files", value=True)
    with c4:
        rescan = st.button("Rescan Datasets", type="primary", width="stretch")

if rescan or "dataset_scan_cache" not in st.session_state or st.session_state.get("ds_scan_opts") != (
    validate_audio,
    check_dupes,
    include_song,
):
    with st.spinner("Scanning RAVDESS, CREMA-D, and TESS folders..."):
        st.session_state["dataset_scan_cache"] = scan_datasets(
            validate_audio=validate_audio,
            check_duplicates=check_dupes,
            include_song=include_song,
        )
        st.session_state["ds_scan_opts"] = (validate_audio, check_dupes, include_song)

scan = st.session_state["dataset_scan_cache"]
df = scan["df"]
summaries = scan["summaries"]

# Top KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Datasets Available",
        f"{len(scan['available_datasets'])} / 3",
        "Corpus",
        "RAVDESS · CREMA-D · TESS",
    )
with k2:
    render_kpi_card(
        "Valid Audio Files",
        f"{scan['total_valid_files']:,}",
        "WAVs",
        "Verified WAV recordings",
    )
with k3:
    render_kpi_card(
        "Unique Speakers",
        str(scan["total_speakers"]),
        "Speakers",
        "For speaker-independent splits",
    )
with k4:
    total_issues = (
        len(scan["invalid_files"])
        + len(scan["duplicate_files"])
        + len(scan["unsupported_files"])
        + len(scan["unparsed_files"])
    )
    render_kpi_card(
        "Quality Issues",
        str(total_issues),
        "Status",
        "Invalid / dup / unparsed / format",
    )

st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

# Status cards for each of the 3 datasets
st.markdown("### Dataset Integration Status")
cols = st.columns(3)
for col, ds_name in zip(cols, ("RAVDESS", "CREMA-D", "TESS")):
    s = summaries[ds_name]
    info = DATASET_INFO[ds_name]
    with col:
        with st.container(border=True):
            badge = s["status"]
            st.markdown(f"#### {ds_name}")
            st.caption(s["full_name"])
            st.markdown(f"**Status:** `{badge}`")
            st.markdown(
                f"- **Valid WAVs:** `{s['valid_count']:,}`  \n"
                f"- **Speakers:** `{s['speaker_count']}`  \n"
                f"- **Invalid:** `{s['invalid_count']}` · **Duplicates:** `{s['duplicate_count']}`  \n"
                f"- **Unsupported formats:** `{s['unsupported_count']}`  \n"
                f"- **Folder:** `dataset/{ds_name}/`"
            )
            if s["emotions_found"]:
                st.caption("Emotions: " + ", ".join(s["emotions_found"]))
            if s.get("reliability_note"):
                st.info(s["reliability_note"])
            st.markdown(f"[Official Download Link]({info['url']})")

# Honest warning for tiny sample-only datasets
if scan.get("sample_only_datasets"):
    st.info(
        f"Sample-only dataset(s) detected: {', '.join(scan['sample_only_datasets'])}. "
        "These files are validated and parsed accurately, but they are not sufficient on their own "
        "for reliable model training or evaluation."
    )

# Download instructions when any dataset is missing
if scan["missing_datasets"]:
    st.warning(
        f"{len(scan['missing_datasets'])} dataset(s) not yet extracted: "
        f"{', '.join(scan['missing_datasets'])}. "
        "This app never fakes dataset counts or training data. Follow the instructions below to add real WAV files."
    )
    with st.expander("Download & Extraction Instructions", expanded=df.empty):
        for ds_name in scan["missing_datasets"]:
            info = DATASET_INFO[ds_name]
            st.markdown(
                f"**{ds_name}** — {info['full_name']}  \n"
                f"- Download: {info['url']}  \n"
                f"- Instructions: {info['instructions']}  \n"
                f"- Example filename: `{info['filename_hint']}`"
            )
            st.divider()

# Tabs: Distribution | Quality Report | Label Mapping | Sample Records
tab_dist, tab_quality, tab_map, tab_preview = st.tabs(
    ["Distribution Charts", "Data Quality Report", "Label Mapping", "File Preview"]
)

with tab_dist:
    if df.empty:
        render_empty_state(
            "",
            "No Dataset WAV Files Found Yet",
            "Place extracted RAVDESS, CREMA-D, or TESS WAV files inside their folders under `dataset/` "
            "and click Rescan Datasets to view emotion distributions and train the SER model.",
        )
    else:
        ch1, ch2 = st.columns(2)
        with ch1:
            with st.container(border=True):
                ds_counts = df["dataset"].value_counts().reset_index()
                ds_counts.columns = ["dataset", "count"]
                fig_ds = px.bar(
                    ds_counts,
                    x="dataset",
                    y="count",
                    color="dataset",
                    color_discrete_sequence=["#4A7862", "#3B6E8C", "#64748B"],
                    text="count",
                    labels={"dataset": "Dataset", "count": "Audio Files"},
                )
                apply_plotly_theme(fig_ds, title="Audio Files Collected per Dataset", height=340)
                fig_ds.update_traces(textposition="outside")
                fig_ds.update_layout(showlegend=False)
                st.plotly_chart(fig_ds, width="stretch")

        with ch2:
            with st.container(border=True):
                emo_counts = df["emotion"].value_counts().reset_index()
                emo_counts.columns = ["emotion", "count"]
                st.plotly_chart(
                    build_pie_chart(emo_counts, title="Unified Emotion Distribution", height=340),
                    width="stretch",
                )

        with st.container(border=True):
            grouped = df.groupby(["emotion", "dataset"]).size().reset_index(name="count")
            fig_stack = px.bar(
                grouped,
                x="emotion",
                y="count",
                color="dataset",
                barmode="stack",
                color_discrete_sequence=["#4A7862", "#3B6E8C", "#64748B"],
                labels={"emotion": "Unified Emotion", "count": "File Count", "dataset": "Dataset"},
            )
            apply_plotly_theme(fig_stack, title="Emotion Breakdown by Source Dataset", height=350)
            st.plotly_chart(fig_stack, width="stretch")

        if validate_audio and "duration_sec" in df.columns:
            with st.container(border=True):
                fig_dur = px.histogram(
                    df,
                    x="duration_sec",
                    color="dataset",
                    nbins=30,
                    barmode="overlay",
                    color_discrete_sequence=["#4A7862", "#3B6E8C", "#64748B"],
                    labels={"duration_sec": "Duration (seconds)", "count": "Files"},
                )
                apply_plotly_theme(fig_dur, title="Audio Duration Distribution", height=300)
                st.plotly_chart(fig_dur, width="stretch")

with tab_quality:
    import pandas as pd

    if total_issues == 0 and not scan["missing_datasets"]:
        st.success("All scanned WAV files passed header validation, naming checks, and duplicate checks.")
    else:
        q1, q2 = st.columns(2)
        with q1:
            st.markdown(f"**Invalid / Corrupt WAVs ({len(scan['invalid_files'])})**")
            if scan["invalid_files"]:
                st.dataframe(pd.DataFrame(scan["invalid_files"]), hide_index=True, width="stretch")
            else:
                st.caption("None detected.")

            st.markdown(f"**Duplicate Audio Files ({len(scan['duplicate_files'])})**")
            if scan["duplicate_files"]:
                st.dataframe(pd.DataFrame(scan["duplicate_files"]), hide_index=True, width="stretch")
            else:
                st.caption("None detected.")

        with q2:
            st.markdown(f"**Unsupported Formats ({len(scan['unsupported_files'])})**")
            if scan["unsupported_files"]:
                st.dataframe(pd.DataFrame(scan["unsupported_files"]), hide_index=True, width="stretch")
            else:
                st.caption("None detected.")

            st.markdown(f"**Unparsed Filenames ({len(scan['unparsed_files'])})**")
            if scan["unparsed_files"]:
                st.dataframe(pd.DataFrame(scan["unparsed_files"]), hide_index=True, width="stretch")
            else:
                st.caption("None detected.")

with tab_map:
    with st.container(border=True):
        st.markdown('<p class="section-heading">Documented Label Mapping Table</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-subtext">'
            'Original dataset labels and codes are preserved alongside the unified emotion label used for model training.'
            '</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(get_label_mapping_dataframe(), hide_index=True, width="stretch")

with tab_preview:
    if df.empty:
        st.info("No dataset records to preview yet.")
    else:
        preview_cols = [
            "dataset",
            "filename",
            "raw_label",
            "emotion",
            "speaker_id",
            "intensity",
            "vocal_channel",
            "duration_sec",
            "sample_rate",
        ]
        st.caption(f"Showing first 100 of **{len(df):,}** parsed records.")
        st.download_button(
            "Download Prepared Dataset Metadata (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="prepared_dataset_metadata.csv",
            mime="text/csv",
            width="content",
        )
        st.dataframe(df[preview_cols].head(100), hide_index=True, width="stretch")
