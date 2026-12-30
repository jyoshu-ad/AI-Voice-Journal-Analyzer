"""Configuration settings for AI Voice Journal Analyzer."""

import os
from pathlib import Path

# Base paths (environment overrides supported for hosting/deployment)
BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = Path(os.environ.get("VOICE_JOURNAL_DB_DIR", str(BASE_DIR / "database")))
UPLOADS_DIR = Path(os.environ.get("VOICE_JOURNAL_UPLOADS_DIR", str(BASE_DIR / "uploads")))
ASSETS_DIR = BASE_DIR / "assets"
DATASET_DIR = Path(os.environ.get("VOICE_JOURNAL_DATASET_DIR", str(BASE_DIR / "dataset")))
RAVDESS_DIR = DATASET_DIR / "RAVDESS"
CREMA_D_DIR = DATASET_DIR / "CREMA-D"
TESS_DIR = DATASET_DIR / "TESS"
MODELS_DIR = BASE_DIR / "models"
SAVED_MODEL_DIR = MODELS_DIR / "saved_model"

DATABASE_PATH = Path(os.environ.get("VOICE_JOURNAL_DB_PATH", str(DATABASE_DIR / "voice_journal.db")))
CSS_PATH = ASSETS_DIR / "style.css"
SER_MODEL_PATH = Path(os.environ.get("VOICE_JOURNAL_MODEL_PATH", str(SAVED_MODEL_DIR / "ser_model.joblib")))
EVAL_METRICS_PATH = Path(os.environ.get("VOICE_JOURNAL_METRICS_PATH", str(SAVED_MODEL_DIR / "evaluation_metrics.json")))

# Ensure required runtime directories exist
for _dir in (
    DATABASE_DIR,
    UPLOADS_DIR,
    ASSETS_DIR,
    DATASET_DIR,
    RAVDESS_DIR,
    CREMA_D_DIR,
    TESS_DIR,
    MODELS_DIR,
    SAVED_MODEL_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# Application metadata
APP_NAME = "AI Voice Journal Analyzer"
APP_SHORT_NAME = "Voice Journal AI"
APP_VERSION = "2.0.0"
APP_TAGLINE = "Track your emotional well-being through voice & AI"

# Supported dataset metadata and official download links
DATASET_INFO = {
    "RAVDESS": {
        "full_name": "Ryerson Audio-Visual Database of Emotional Speech and Song",
        "folder": RAVDESS_DIR,
        "url": "https://zenodo.org/records/1188976",
        "filename_hint": "03-01-05-01-02-01-12.wav",
        "supported_emotions": [
            "Neutral",
            "Calm",
            "Happy",
            "Sad",
            "Angry",
            "Fearful",
            "Disgust",
            "Surprised",
        ],
        "instructions": (
            "Download `Audio_Speech_Actors_01-24.zip` (and optionally `Audio_Song_Actors_01-24.zip`) "
            "from Zenodo, then extract the `Actor_01`..`Actor_24` folders (or WAV files) inside `dataset/RAVDESS/`."
        ),
    },
    "CREMA-D": {
        "full_name": "Crowd-sourced Emotional Multimodal Actors Dataset",
        "folder": CREMA_D_DIR,
        "url": "https://github.com/CheyneyComputerScience/CREMA-D",
        "filename_hint": "1001_DFA_ANG_XX.wav",
        "supported_emotions": [
            "Angry",
            "Disgust",
            "Fearful",
            "Happy",
            "Neutral",
            "Sad",
        ],
        "instructions": (
            "Download the `AudioWAV` folder from the CREMA-D GitHub repository (or Kaggle mirror), "
            "then extract all `.wav` files inside `dataset/CREMA-D/` (or `dataset/CREMA-D/AudioWAV/`)."
        ),
    },
    "TESS": {
        "full_name": "Toronto Emotional Speech Set",
        "folder": TESS_DIR,
        "url": "https://tspace.library.utoronto.ca/handle/1807/24487",
        "filename_hint": "OAF_back_happy.wav / YAF_back_ps.wav",
        "supported_emotions": [
            "Angry",
            "Disgust",
            "Fearful",
            "Happy",
            "Neutral",
            "Surprised",
            "Sad",
        ],
        "instructions": (
            "Download the TESS archive from University of Toronto TSpace, "
            "then extract the speaker-emotion folders (`OAF_*`, `YAF_*`) containing `.wav` files inside `dataset/TESS/`."
        ),
    },
}

# Audio settings
SUPPORTED_AUDIO_FORMATS = ["wav", "mp3", "m4a"]
TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_FILE_MB = 25
MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_DURATION_SEC = 600.0  # 10 minutes

# Pretrained AI model identifiers
WHISPER_MODEL_NAME = "base"
AUDIO_EMOTION_MODEL_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
TEXT_EMOTION_MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"
HF_WHISPER_API_MODEL = "openai/whisper-large-v3-turbo"

# Target emotion taxonomy (8 emotions supported across RAVDESS, CREMA-D, and TESS)
EMOTIONS = [
    "Happy",
    "Calm",
    "Neutral",
    "Sad",
    "Fearful",
    "Angry",
    "Disgust",
    "Surprised",
]

# Muted, readable colors aligned with warm off-white, deep navy, sage, and slate blue
EMOTION_COLORS = {
    "Happy": "#4A7862",     # Muted Sage Green
    "Calm": "#3B6E8C",      # Subtle Slate Blue
    "Neutral": "#64748B",   # Warm Slate
    "Sad": "#4F5D8C",       # Deep Slate Indigo
    "Fearful": "#7C6A8C",   # Muted Plum
    "Angry": "#B85450",     # Muted Terracotta
    "Disgust": "#A67C46",   # Warm Ochre
    "Surprised": "#3E848C", # Muted Teal
}

EMOTION_ICONS = {
    "Happy": "",
    "Calm": "",
    "Neutral": "",
    "Sad": "",
    "Fearful": "",
    "Angry": "",
    "Disgust": "",
    "Surprised": "",
}

EMOTION_SOFT_BG = {
    "Happy": "#EDF4F0",
    "Calm": "#ECF3F7",
    "Neutral": "#F1F3F5",
    "Sad": "#EEF0F6",
    "Fearful": "#F3F0F6",
    "Angry": "#F9EEEE",
    "Disgust": "#F7F2EA",
    "Surprised": "#ECF4F5",
}

# Mapping from pretrained model & dataset raw labels to our 8 unified emotions
LABEL_MAPPING = {
    "happy": "Happy",
    "happiness": "Happy",
    "hap": "Happy",
    "joy": "Happy",
    "excited": "Happy",
    "calm": "Calm",
    "relaxed": "Calm",
    "peaceful": "Calm",
    "neutral": "Neutral",
    "neu": "Neutral",
    "sad": "Sad",
    "sadness": "Sad",
    "fear": "Fearful",
    "fearful": "Fearful",
    "fea": "Fearful",
    "anxiety": "Fearful",
    "anxious": "Fearful",
    "angry": "Angry",
    "anger": "Angry",
    "ang": "Angry",
    "frustrated": "Angry",
    "disgust": "Disgust",
    "disgusted": "Disgust",
    "dis": "Disgust",
    "surprise": "Surprised",
    "surprised": "Surprised",
    "ps": "Surprised",
    "pleasant_surprise": "Surprised",
    "pleasant_surprised": "Surprised",
}

# Primary theme palette
THEME_COLORS = {
    "primary": "#4A7862",
    "primary_light": "#6A9680",
    "secondary": "#3B6E8C",
    "secondary_light": "#6A94AD",
    "background": "#FAF8F5",
    "surface": "#FFFFFF",
    "text_dark": "#13233A",
    "text_muted": "#5B6777",
    "border": "#E4DFD5",
}
