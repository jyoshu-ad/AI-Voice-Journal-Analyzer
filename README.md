# AI Voice Journal Analyzer

A privacy-first **Streamlit** web application for recording and analyzing daily voice journals. It extracts acoustic features with **Librosa**, runs Speech Emotion Recognition (**Scikit-Learn RBF SVM** trained on **RAVDESS + TESS**), performs transcript speech-to-text (optional **OpenAI Whisper** or **Hugging Face Inference API** with manual editing), analyzes text emotion (**DistilRoBERTa** or deterministic NLP fallback), stores entries locally in **SQLite**, and displays daily, weekly, and monthly emotion trends with **Plotly**.

---

## Application Pages

| Group | Page | File | Purpose |
| :--- | :--- | :--- | :--- |
| **Voice Journaling** | Home Dashboard | `pages/1_Home.py` | Live SQLite KPIs, total audio counts, trained SER status, trend tabs, emotion summary, recent journals |
| | Voice Journal Recording | `pages/2_Voice_Journal.py` | Browser microphone capture (`st.audio_input`), noise reduction, playback, STT/manual transcript, dual emotion prediction |
| | Audio Upload | `pages/3_Upload_Audio.py` | Upload WAV, MP3, or M4A (up to 25 MB), playback, noise reduction, analysis, SQLite save |
| | Speech-to-Text | `pages/9_Speech_to_Text.py` | Transcribe audio via Whisper or HF Cloud API, or edit and re-analyze saved transcripts |
| | Emotion Detection | `pages/3_Emotion_Analysis.py` | Saved journal deep-dive (waveform, Mel spectrogram, audio vs. text matrix), quick audio test, standalone NLP test |
| | Emotion History | `pages/5_Journal_History.py` | Search/filter past journals, play recordings, copy transcripts, deep-dive, delete entries |
| **Emotion Trends** | Daily Emotion Trends | `pages/10_Daily_Trends.py` | Daily emotion bar chart, distribution donut, confidence scatter, CSV export |
| | Weekly Emotion Trends | `pages/11_Weekly_Trends.py` | Week-over-week trend lines, distribution donut, CSV export |
| | Monthly Emotion Trends | `pages/12_Monthly_Trends.py` | Monthly emotion bars, distribution donut, CSV export |
| | All Trends Overview | `pages/4_Emotion_Trends.py` | Combined Daily/Weekly/Monthly overview + full CSV export |
| **Data & System** | Dataset Management | `pages/7_Dataset_Management.py` | Scans & validates RAVDESS, CREMA-D, and TESS WAVs (header, LFS pointer, duplicate, and format checks) |
| | Model Performance | `pages/8_Model_Performance.py` | Train/retrain SER models (`SVM`, `MLP`, `Softmax`, `RF`, `ET`, `GNB`) and inspect held-out test metrics |
| | Settings | `pages/6_Settings.py` | Live runtime diagnostics, optional HF token setup, privacy overview, clear history, project documentation |

---

## Verified Dataset Status (`dataset/`)

Every file is validated directly via `soundfile.info()`, filename parsing, and SHA-1 deduplication (`modules/dataset_loader.py`):

| Dataset | Files on Disk | Verified Valid WAVs | Speakers | Status & Findings |
| :--- | :---: | :---: | :---: | :--- |
| **RAVDESS** | 1,440 `.wav` | **1,439** | 24 | **Available.** 1 byte-identical duplicate (`03-01-03-01-02-02-07.wav` == `03-01-03-01-02-01-07.wav` in `Actor_07`) skipped automatically. |
| **CREMA-D** | 7,442 `.wav` | **0** | 0 | **Issues Found.** All 7,442 files on disk are **130-byte Git LFS pointer text files** (`version https://git-lfs.github.com/spec/v1`), not decoded audio. Pull LFS objects or extract `AudioWAV` to include CREMA-D. |
| **TESS** | 2,800 `.wav` | **2,800** | 2 | **Available.** All 2,800 WAVs across 2 speakers (`OAF`, `YAF`) are valid and verified. |
| **Total Verified** | 11,682 | **4,239** | 26 | Used for SER model training & evaluation (`RAVDESS` + `TESS`). |

---

## Speech Emotion Recognition (SER) Model & Real Evaluation

Trained via `python train_model.py --model auto --exclude-sample-only` across **4,239 verified WAVs** (`2,719` train / `660` validation / `860` held-out test):

- **Selected Model:** Support Vector Machine (`RBF SVM`, selected by validation Macro F1)
- **Split Strategy:** `RAVDESS: Speaker-Independent (GroupShuffleSplit)` (0 actor overlap) + `TESS: Stratified (2 speakers)`
- **Class Imbalance Handling:** Balanced class weights (`class_weight="balanced"`), handling `Calm` (192, RAVDESS-only) vs. `Sad`/`Angry`/`Fearful`/`Disgust`/`Surprised` (592 each)
- **Features:** 191 deterministic Librosa features (`ser_v1`: 20 MFCCs + 20 Delta MFCCs mean/std, 40 Log-Mel bands mean/std, 12 Chroma, 7 Spectral Contrast, RMS, ZCR, Spectral Centroid/Bandwidth/Rolloff/Flatness, Duration)
- **Held-Out Test Results (860 files, 8 emotions):**
  - **Test Accuracy:** `81.74%`
  - **Macro Precision:** `83.98%`
  - **Macro Recall:** `80.04%`
  - **Macro F1-Score:** `81.11%`
- **Model Artifact:** `models/saved_model/ser_model.joblib` (`~2.67 MB`) & `models/saved_model/evaluation_metrics.json`

---

## Security & Privacy

- **Private Local Storage:** User voice recordings (`uploads/`) and journal entries (`database/voice_journal.db`) stay local and are excluded from Git via `.gitignore`.
- **No Hardcoded Secrets:** API keys are never committed. Configure optional `HF_TOKEN` via environment variables, `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`), or the **Settings** page.
- **Upload Validation:** Only `.wav`, `.mp3`, and `.m4a` files up to `25 MB` and `0.5s–600s` duration are accepted; filenames are regenerated with UUIDs.
- **Telemetry Off:** Streamlit usage stats are disabled in `.streamlit/config.toml`.
- **Environment Path Overrides:** `VOICE_JOURNAL_DB_PATH`, `VOICE_JOURNAL_UPLOADS_DIR`, `VOICE_JOURNAL_DATASET_DIR`, `VOICE_JOURNAL_MODEL_PATH`, and `VOICE_JOURNAL_METRICS_PATH` are supported in `config.py`.

---

## Running Locally

```powershell
# 1. Install dependencies
python -m pip install -r requirements.txt

# 2. Run automated tests
python -m unittest discover -s tests -v

# 3. Start the Streamlit app
python -m streamlit run app.py
```

Open **http://localhost:8501** in Chrome or Edge.

To retrain the SER model:
```powershell
python train_model.py --model auto --exclude-sample-only
```

---

## Deploying to Streamlit Community Cloud

This repository includes `.streamlit/config.toml`, `packages.txt` (`libsndfile1`, `ffmpeg`), `runtime.txt` (`python-3.12`), `requirements.txt` (cloud-ready core dependencies), `requirements-local-ai.txt` (optional local PyTorch/Whisper), `.streamlit/secrets.toml.example`, and `.gitignore`:

1. **Push to GitHub:** Ensure `.gitignore` is intact so `database/*.db`, `uploads/*`, `.streamlit/secrets.toml`, `_backups/`, and raw `dataset/**/*.wav` are excluded, while `models/saved_model/ser_model.joblib` (`2.67 MB`) and `models/saved_model/evaluation_metrics.json` are included so the trained SER model works immediately on deploy.
2. **Create App on Streamlit Community Cloud:**
   - Go to **https://share.streamlit.io** → **New app**
   - Select your repository, branch, and main file path: `app.py`
   - Under **Advanced settings → Secrets**, optionally add:
     ```toml
     HF_TOKEN = "hf_your_read_only_token"
     ```
   - Click **Deploy** (`requirements.txt` installs cleanly within free-tier limits without requiring `torch`).

> **Cloud Persistence Note:** Streamlit Community Cloud uses an ephemeral container filesystem—uploaded audio in `uploads/` and entries in `database/voice_journal.db` reset when the app sleeps or redeploys. For persistent multi-user cloud storage, mount external storage or back `VOICE_JOURNAL_DB_PATH` / `uploads` with an external database/bucket.
