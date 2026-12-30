"""Audio validation, loading, preprocessing, and Librosa feature extraction."""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from config import (
    MAX_AUDIO_DURATION_SEC,
    MAX_AUDIO_FILE_MB,
    MIN_AUDIO_DURATION_SEC,
    SUPPORTED_AUDIO_FORMATS,
    TARGET_SAMPLE_RATE,
    UPLOADS_DIR,
)


def is_ffmpeg_available() -> bool:
    """Return True if FFmpeg is installed and discoverable on PATH."""
    return shutil.which("ffmpeg") is not None


def validate_audio_bytes(audio_bytes: bytes | None, filename: str) -> tuple[bool, str]:
    """Validate uploaded or recorded audio before decoding."""
    if not audio_bytes:
        return False, "No audio data was received. Please record or upload a valid file."

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in SUPPORTED_AUDIO_FORMATS:
        allowed = ", ".join(fmt.upper() for fmt in SUPPORTED_AUDIO_FORMATS)
        return False, f"Unsupported format '.{ext}'. Please upload {allowed}."

    size_mb = len(audio_bytes) / (1024 * 1024)
    if size_mb > MAX_AUDIO_FILE_MB:
        return (
            False,
            f"File is too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_AUDIO_FILE_MB} MB.",
        )

    if len(audio_bytes) < 256:
        return False, "Audio file appears to be empty or corrupted."

    return True, "Valid audio file."


def save_audio_file(
    audio_bytes: bytes,
    original_filename: str,
    uploads_dir: Path | str | None = None,
) -> tuple[str, Path]:
    """Save raw audio bytes inside uploads/ with a unique safe filename."""
    target_dir = Path(uploads_dir) if uploads_dir else UPLOADS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(original_filename).suffix.lower()
    if ext.lstrip(".") not in SUPPORTED_AUDIO_FORMATS:
        ext = ".wav"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = uuid.uuid4().hex[:8]
    saved_name = f"journal_{timestamp}_{unique_id}{ext}"
    saved_path = target_dir / saved_name
    saved_path.write_bytes(audio_bytes)
    return saved_name, saved_path


def load_audio(
    file_path: Path | str,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Load an audio file as a normalized mono float32 waveform.

    Uses soundfile first (supports WAV and MP3 natively without FFmpeg), then
    falls back to librosa.load (requires FFmpeg for M4A/AAC on Windows).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower().lstrip(".")
    y: np.ndarray | None = None
    sr: int = target_sr
    last_error: Exception | None = None

    # First attempt: soundfile (native WAV, MP3, FLAC, OGG decoding)
    try:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if file_sr != target_sr:
            data = librosa.resample(data, orig_sr=file_sr, target_sr=target_sr)
            sr = target_sr
        else:
            sr = int(file_sr)
        y = np.asarray(data, dtype=np.float32)
    except Exception as exc:
        last_error = exc

    # Second attempt: librosa.load (handles extra containers if FFmpeg exists)
    if y is None:
        try:
            data, file_sr = librosa.load(str(path), sr=target_sr, mono=True)
            y = np.asarray(data, dtype=np.float32)
            sr = int(file_sr)
        except Exception as exc:
            last_error = exc

    if y is None:
        if ext == "m4a" and not is_ffmpeg_available():
            raise RuntimeError(
                "Could not decode this M4A file because FFmpeg is not installed on your system. "
                "Please convert it to WAV/MP3 or install FFmpeg (`winget install Gyan.FFmpeg`)."
            ) from last_error
        raise RuntimeError(
            f"Unable to decode audio file '{path.name}'. Error: {last_error}"
        ) from last_error

    # Clean NaN/Inf and check duration
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    if y.size == 0:
        raise ValueError("Audio file contains no playable samples.")

    duration = float(len(y) / sr)
    if duration < MIN_AUDIO_DURATION_SEC:
        raise ValueError(
            f"Audio is too short ({duration:.2f}s). Please record at least {MIN_AUDIO_DURATION_SEC:.1f}s."
        )
    if duration > MAX_AUDIO_DURATION_SEC:
        raise ValueError(
            f"Audio is too long ({duration:.1f}s). Maximum supported duration is {MAX_AUDIO_DURATION_SEC:.0f}s."
        )

    return y, sr


def reduce_noise(y: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Apply gentle spectral-gating noise reduction using Librosa STFT and NumPy.

    Estimates background noise floor from the quietest frames and attenuates
    sub-threshold spectral bins softly to preserve natural voice quality.
    """
    if y.size < 1024:
        return np.asarray(y, dtype=np.float32)

    try:
        stft = librosa.stft(y, n_fft=1024, hop_length=256)
        mag, phase = np.abs(stft), np.angle(stft)
        frame_energy = np.mean(mag, axis=0)
        quiet_thresh = np.percentile(frame_energy, 15)
        noise_frames = mag[:, frame_energy <= quiet_thresh]
        if noise_frames.shape[1] == 0:
            return np.asarray(y, dtype=np.float32)

        noise_profile = np.median(noise_frames, axis=1, keepdims=True)
        # Soft spectral subtraction with flooring to avoid musical-noise artifacts
        reduced_mag = np.maximum(mag - 0.85 * noise_profile, 0.12 * mag)
        cleaned = librosa.istft(reduced_mag * np.exp(1j * phase), hop_length=256, length=len(y))
        return np.nan_to_num(cleaned, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        return np.asarray(y, dtype=np.float32)


def preprocess_audio(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    apply_noise_reduction: bool = False,
) -> np.ndarray:
    """Trim leading/trailing silence, optionally reduce noise, and peak-normalize audio."""
    if y.size == 0:
        return y

    if apply_noise_reduction:
        y = reduce_noise(y, sr=sr)

    try:
        trimmed, _ = librosa.effects.trim(y, top_db=28)
        # Keep trimmed signal only if meaningful audio remains
        if trimmed.size >= int(sr * 0.25):
            y = trimmed
    except Exception:
        pass

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = (y / peak) * 0.95
    return np.asarray(y, dtype=np.float32)


def extract_audio_features(y: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> dict[str, Any]:
    """Extract rich acoustic features using Librosa for analytics and SER fallback."""
    duration_sec = round(float(len(y) / sr), 2)

    rms = librosa.feature.rms(y=y)[0]
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    rms_max = float(np.max(rms))

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean = float(np.mean(zcr))
    zcr_std = float(np.std(zcr))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    centroid_mean = float(np.mean(centroid))
    centroid_std = float(np.std(centroid))

    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    rolloff_mean = float(np.mean(rolloff))

    flatness = librosa.feature.spectral_flatness(y=y)[0]
    flatness_mean = float(np.mean(flatness))

    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    bandwidth_mean = float(np.mean(bandwidth))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_means = [round(float(v), 3) for v in np.mean(mfcc, axis=1)]
    mfcc_stds = [round(float(v), 3) for v in np.std(mfcc, axis=1)]

    # Fundamental frequency (pitch) estimation via YIN
    pitch_mean = 0.0
    pitch_std = 0.0
    voiced_ratio = 0.0
    try:
        f0 = librosa.yin(y, fmin=65, fmax=450, sr=sr)
        # Filter to frames with meaningful energy and realistic human speech pitch
        frame_energy = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        min_len = min(len(f0), len(frame_energy))
        f0 = f0[:min_len]
        frame_energy = frame_energy[:min_len]
        energy_thresh = max(float(np.percentile(frame_energy, 30)), 0.01)
        valid = (frame_energy >= energy_thresh) & (f0 > 70) & (f0 < 430) & np.isfinite(f0)
        if np.any(valid):
            voiced = f0[valid]
            pitch_mean = float(np.median(voiced))
            pitch_std = float(np.std(voiced))
            voiced_ratio = float(np.mean(valid))
    except Exception:
        pass

    # Speaking tempo / onset density
    tempo_bpm = 0.0
    onset_rate = 0.0
    try:
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
        if duration_sec > 0:
            onset_rate = float(len(onsets) / duration_sec)
        tempo_raw = librosa.beat.beat_track(y=y, sr=sr)[0]
        if np.ndim(tempo_raw) > 0:
            tempo_bpm = float(np.asarray(tempo_raw).flat[0])
        else:
            tempo_bpm = float(tempo_raw)
    except Exception:
        pass

    return {
        "duration_sec": duration_sec,
        "sample_rate": int(sr),
        "rms_mean": round(rms_mean, 5),
        "rms_std": round(rms_std, 5),
        "rms_max": round(rms_max, 5),
        "zcr_mean": round(zcr_mean, 5),
        "zcr_std": round(zcr_std, 5),
        "spectral_centroid_mean": round(centroid_mean, 2),
        "spectral_centroid_std": round(centroid_std, 2),
        "spectral_rolloff_mean": round(rolloff_mean, 2),
        "spectral_flatness_mean": round(flatness_mean, 5),
        "spectral_bandwidth_mean": round(bandwidth_mean, 2),
        "pitch_mean_hz": round(pitch_mean, 2),
        "pitch_std_hz": round(pitch_std, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "tempo_bpm": round(tempo_bpm, 1),
        "onset_rate_per_sec": round(onset_rate, 2),
        "mfcc_means": mfcc_means,
        "mfcc_stds": mfcc_stds,
    }


def compute_waveform_preview(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    max_points: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample waveform cleanly for fast interactive Plotly rendering."""
    if len(y) == 0:
        return np.array([]), np.array([])
    step = max(1, len(y) // max_points)
    y_ds = y[::step]
    times = np.linspace(0, len(y) / sr, num=len(y_ds))
    return times, y_ds


def compute_mel_spectrogram(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mels: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a log-scaled Mel spectrogram in decibels for visualization."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=min(8000, sr // 2))
    mel_db = librosa.power_to_db(mel, ref=np.max)
    times = np.linspace(0, len(y) / sr, num=mel_db.shape[1])
    freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=min(8000, sr // 2))
    return times, freqs, mel_db


def process_audio_file(
    file_path: Path | str,
    target_sr: int = TARGET_SAMPLE_RATE,
    apply_noise_reduction: bool = False,
) -> dict[str, Any]:
    """Complete Librosa preprocessing pipeline returning waveform, rate, and features."""
    raw_waveform, sr = load_audio(file_path, target_sr=target_sr)
    clean_waveform = preprocess_audio(
        raw_waveform,
        sr=sr,
        apply_noise_reduction=apply_noise_reduction,
    )
    features = extract_audio_features(clean_waveform, sr=sr)
    features["raw_duration_sec"] = round(float(len(raw_waveform) / sr), 2)
    features["noise_reduced"] = bool(apply_noise_reduction)
    return {
        "waveform": clean_waveform,
        "raw_waveform": raw_waveform,
        "sample_rate": sr,
        "features": features,
    }
