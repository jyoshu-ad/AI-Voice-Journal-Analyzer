"""Fixed-length acoustic feature extraction for ML Speech Emotion Recognition (SER).

Both model training and live inference call `extract_ml_features()` so the feature
schema and ordering are guaranteed to stay identical.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np

from config import TARGET_SAMPLE_RATE
from modules.audio_processing import load_audio, preprocess_audio

FEATURE_SCHEMA_VERSION = "ser_v1"
N_MFCC = 20
N_MELS = 40
N_CHROMA = 12
N_CONTRAST = 7


def get_feature_names() -> list[str]:
    """Return ordered human-readable feature names matching `extract_ml_features`."""
    names: list[str] = []
    # MFCC mean + std
    names.extend([f"mfcc_{i+1}_mean" for i in range(N_MFCC)])
    names.extend([f"mfcc_{i+1}_std" for i in range(N_MFCC)])
    # Delta MFCC mean + std
    names.extend([f"delta_mfcc_{i+1}_mean" for i in range(N_MFCC)])
    names.extend([f"delta_mfcc_{i+1}_std" for i in range(N_MFCC)])
    # Log-Mel spectrogram mean + std
    names.extend([f"mel_{i+1}_mean" for i in range(N_MELS)])
    names.extend([f"mel_{i+1}_std" for i in range(N_MELS)])
    # Chroma STFT mean
    names.extend([f"chroma_{i+1}_mean" for i in range(N_CHROMA)])
    # Spectral contrast mean
    names.extend([f"contrast_{i+1}_mean" for i in range(N_CONTRAST)])
    # Global prosody & spectral stats
    names.extend(
        [
            "rms_mean",
            "rms_std",
            "rms_max",
            "zcr_mean",
            "zcr_std",
            "centroid_mean",
            "centroid_std",
            "bandwidth_mean",
            "bandwidth_std",
            "rolloff_mean",
            "flatness_mean",
            "duration_sec",
        ]
    )
    return names


def extract_ml_features(
    waveform: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Extract a deterministic 1D float32 feature vector from a mono waveform."""
    y = np.asarray(waveform, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure sufficient length for delta computation (width=9 requires >= 9 frames)
    min_samples = max(int(sr * 0.5), 512 * 10)
    if y.size < min_samples:
        y = np.pad(y, (0, min_samples - y.size), mode="constant")

    # 1. MFCC + Delta MFCC
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    if mfcc.shape[1] >= 9:
        delta_mfcc = librosa.feature.delta(mfcc)
    else:
        delta_mfcc = np.zeros_like(mfcc)

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    delta_mean = np.mean(delta_mfcc, axis=1)
    delta_std = np.std(delta_mfcc, axis=1)

    # 2. Log-Mel spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, fmax=min(8000, sr // 2))
    mel_db = librosa.power_to_db(mel + 1e-10, ref=np.max)
    mel_mean = np.mean(mel_db, axis=1)
    mel_std = np.std(mel_db, axis=1)

    # 3. Chroma STFT
    stft_mag = np.abs(librosa.stft(y))
    chroma = librosa.feature.chroma_stft(S=stft_mag, sr=sr, n_chroma=N_CHROMA)
    chroma_mean = np.mean(chroma, axis=1)

    # 4. Spectral contrast (safe Nyquist check)
    try:
        contrast = librosa.feature.spectral_contrast(S=stft_mag, sr=sr, n_bands=N_CONTRAST - 1)
        contrast_mean = np.mean(contrast, axis=1)
        if len(contrast_mean) != N_CONTRAST:
            contrast_mean = np.resize(contrast_mean, N_CONTRAST)
    except Exception:
        contrast_mean = np.zeros(N_CONTRAST, dtype=np.float32)

    # 5. Global energy & spectral descriptors
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]
    duration_sec = float(len(y) / sr)

    scalars = np.array(
        [
            float(np.mean(rms)),
            float(np.std(rms)),
            float(np.max(rms)),
            float(np.mean(zcr)),
            float(np.std(zcr)),
            float(np.mean(centroid)),
            float(np.std(centroid)),
            float(np.mean(bandwidth)),
            float(np.std(bandwidth)),
            float(np.mean(rolloff)),
            float(np.mean(flatness)),
            duration_sec,
        ],
        dtype=np.float32,
    )

    vector = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            delta_mean,
            delta_std,
            mel_mean,
            mel_std,
            chroma_mean,
            contrast_mean,
            scalars,
        ]
    ).astype(np.float32)

    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def extract_ml_features_from_file(
    file_path: Path | str,
    target_sr: int = TARGET_SAMPLE_RATE,
    apply_noise_reduction: bool = False,
) -> dict[str, Any]:
    """Load, preprocess, and extract ML SER feature vector from an audio file."""
    y, sr = load_audio(file_path, target_sr=target_sr)
    y_clean = preprocess_audio(y, sr=sr, apply_noise_reduction=apply_noise_reduction)
    vector = extract_ml_features(y_clean, sr=sr)
    return {
        "features": vector,
        "sample_rate": sr,
        "duration_sec": round(float(len(y_clean) / sr), 3),
        "schema_version": FEATURE_SCHEMA_VERSION,
    }
