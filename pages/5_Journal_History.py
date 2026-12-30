"""Journal History — Search, play saved audio, review transcripts/emotions, and delete records."""

from __future__ import annotations

import html

import streamlit as st

from config import EMOTIONS, UPLOADS_DIR
from database import delete_journal, get_all_journals
from modules.ui_components import (
    emotion_badge_html,
    render_copy_button,
    render_empty_state,
    render_hero,
)

render_hero(
    eyebrow="Your Personal Archive",
    title="Journal History",
    subtitle=(
        "Browse every saved voice journal, replay recordings, review transcripts and detected emotions, "
        "or delete entries you no longer wish to keep."
    ),
)

journals = get_all_journals()

if not journals:
    render_empty_state(
        "",
        "Your Journal History Is Empty",
        "Every voice journal you analyze is securely saved to SQLite and appears here "
        "with audio playback, transcript copy, and deletion controls.",
    )
    if st.button("Create First Journal Entry", type="primary"):
        st.switch_page("pages/2_Voice_Journal.py")
    st.stop()

# Search & Filter bar
with st.container(border=True):
    s1, s2, s3 = st.columns([2.2, 1.2, 1.2])
    with s1:
        query = st.text_input(
            "Search transcripts, titles, or filenames",
            placeholder="e.g. happy, presentation, morning...",
        ).strip().lower()
    with s2:
        audio_filter = st.selectbox("Audio Emotion Filter", ["All"] + EMOTIONS, index=0)
    with s3:
        text_filter = st.selectbox("Text Emotion Filter", ["All"] + EMOTIONS, index=0)

filtered = []
for j in journals:
    if audio_filter != "All" and j["audio_emotion"] != audio_filter:
        continue
    if text_filter != "All" and j["text_emotion"] != text_filter:
        continue
    if query:
        haystack = " ".join(
            [
                str(j.get("notes", "")),
                str(j.get("original_filename", "")),
                str(j.get("audio_filename", "")),
                str(j.get("transcript", "")),
            ]
        ).lower()
        if query not in haystack:
            continue
    filtered.append(j)

st.caption(f"Showing **{len(filtered)}** of **{len(journals)}** saved voice journals.")

if not filtered:
    st.info("No records match your search filters.")
    st.stop()

# Render each record card
for item in filtered:
    jid = item["id"]
    title = item.get("notes") or item.get("original_filename") or item["audio_filename"]
    audio_path = UPLOADS_DIR / item["audio_filename"]
    transcript = (item.get("transcript") or "").strip()

    with st.container(border=True):
        top_left, top_right = st.columns([2.6, 1.4])
        with top_left:
            st.markdown(f"#### #{jid} · {html.escape(title)}")
            st.caption(
                f"Date: **{item['recording_date']}** | "
                f"Duration: **{float(item.get('duration_sec', 0)):.1f}s** | "
                f"Confidence: **{float(item.get('confidence_score', 0)) * 100:.1f}%**"
            )
        with top_right:
            st.markdown(
                f"""
                <div style="display:flex; gap:6px; justify-content:flex-end; flex-wrap:wrap; padding-top:4px;">
                    {emotion_badge_html(item['audio_emotion'], item['audio_confidence'])}
                    {emotion_badge_html(item['text_emotion'], item['text_confidence'])}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"<div style='font-size:0.82rem; color:#64748B; margin-bottom:0.4rem;'>"
            f"Audio Emotion: <strong>{html.escape(item['audio_emotion'])}</strong> ({item['audio_confidence']*100:.1f}%) &nbsp;·&nbsp; "
            f"Text Emotion: <strong>{html.escape(item['text_emotion'])}</strong> ({item['text_confidence']*100:.1f}%) &nbsp;·&nbsp; "
            f"File: <code>{html.escape(item['audio_filename'])}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Playback
        if audio_path.exists():
            st.audio(str(audio_path))
        else:
            st.caption("⚠️ Audio file not found on disk.")

        # Transcript
        if transcript:
            st.markdown(
                f'<div class="transcript-box">{html.escape(transcript)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("_(No transcript saved for this entry.)_")

        # Action row: Copy, Deep-Dive, Delete
        act1, act2, act3 = st.columns([1.2, 1.3, 1.2])
        with act1:
            if transcript:
                render_copy_button(transcript, "Copy Transcript", key=f"hist_copy_{jid}")
        with act2:
            if st.button("View Full Analysis", key=f"hist_view_{jid}", width="stretch"):
                st.session_state["latest_analysis"] = {"journal_id": jid}
                st.switch_page("pages/3_Emotion_Analysis.py")
        with act3:
            confirm_key = f"confirm_del_{jid}"
            if st.session_state.get(confirm_key):
                c_yes, c_no = st.columns(2)
                with c_yes:
                    if st.button("Confirm", key=f"hist_del_yes_{jid}", type="primary", width="stretch"):
                        deleted = delete_journal(jid, delete_audio_file=True)
                        st.session_state.pop(confirm_key, None)
                        if st.session_state.get("latest_analysis", {}).get("journal_id") == jid:
                            st.session_state.pop("latest_analysis", None)
                        if deleted:
                            st.toast(f"Deleted Journal #{jid}")
                        st.rerun()
                with c_no:
                    if st.button("Cancel", key=f"hist_del_no_{jid}", width="stretch"):
                        st.session_state.pop(confirm_key, None)
                        st.rerun()
            else:
                if st.button("Delete", key=f"hist_del_{jid}", width="stretch"):
                    st.session_state[confirm_key] = True
                    st.rerun()
