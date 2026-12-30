"""Main entrypoint for AI Voice Journal Analyzer.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from config import APP_NAME
from database import init_db
from modules.ui_components import load_custom_css, render_sidebar_header

# Must be the first Streamlit command
st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/mic:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize SQLite schema on startup
init_db()

# Apply custom purple, blue & white styling
load_custom_css()

# Define grouped multipage navigation (10 core requested pages + Dataset & ML pages)
pages = {
    "Voice Journaling": [
        st.Page("pages/1_Home.py", title="Home Dashboard", icon=":material/dashboard:", default=True),
        st.Page("pages/2_Voice_Journal.py", title="Voice Journal Recording", icon=":material/mic:"),
        st.Page("pages/3_Upload_Audio.py", title="Audio Upload", icon=":material/upload_file:"),
        st.Page("pages/9_Speech_to_Text.py", title="Speech-to-Text", icon=":material/subtitles:"),
        st.Page("pages/3_Emotion_Analysis.py", title="Emotion Detection", icon=":material/psychology:"),
        st.Page("pages/5_Journal_History.py", title="Emotion History", icon=":material/history:"),
    ],
    "Emotion Trends": [
        st.Page("pages/10_Daily_Trends.py", title="Daily Emotion Trends", icon=":material/today:"),
        st.Page("pages/11_Weekly_Trends.py", title="Weekly Emotion Trends", icon=":material/date_range:"),
        st.Page("pages/12_Monthly_Trends.py", title="Monthly Emotion Trends", icon=":material/calendar_month:"),
        st.Page("pages/4_Emotion_Trends.py", title="All Trends Overview", icon=":material/insights:"),
    ],
    "Data & System": [
        st.Page("pages/7_Dataset_Management.py", title="Dataset Management", icon=":material/dataset:"),
        st.Page("pages/8_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
        st.Page("pages/6_Settings.py", title="Settings", icon=":material/settings:"),
    ],
}

navigation = st.navigation(pages)

# Shared sidebar branding & live AI engine indicator
render_sidebar_header()

# Execute selected page
navigation.run()
