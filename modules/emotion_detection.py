"""Audio emotion detection using pretrained Hugging Face SER or Librosa DSP fallback."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import requests

from config import AUDIO_EMOTION_MODEL_ID, EMOTIONS, LABEL_MAPPING, TARGET_SAMPLE_RATE
from modules.ai_runtime import get_hf_token, probe_transformers
from modules.audio_processing import extract_audio_features, load_audio


def _normalize_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    """Ensure all 8 target emotions exist and probabilities sum to 1.0."""
    scores = {emotion: max(0.0, float(raw_scores.get(emotion, 0.0))) for emotion in EMOTIONS}
    total = sum(scores.values())
    if total <= 1e-9:
        uniform = round(1.0 / len(EMOTIONS), 4)
        return {emotion: uniform for emotion in EMOTIONS}
    return {emotion: round(val / total, 4) for emotion, val in scores.items()}


def _map_model_predictions(predictions: list[dict[str, Any]]) -> dict[str, float]:
    """Map Hugging Face classification output labels onto our 8 target emotions."""
    buckets = {emotion: 0.0 for emotion in EMOTIONS}
    for item in predictions:
        raw_label = str(item.get("label", "")).strip().lower()
        score = float(item.get("score", 0.0))
        mapped = LABEL_MAPPING.get(raw_label)
        if mapped is None:
            for key, target in LABEL_MAPPING.items():
                if key in raw_label:
                    mapped = target
                    break
        if mapped in buckets:
            buckets[mapped] += score
    return _normalize_scores(buckets)


def _softmax(logits: dict[str, float]) -> dict[str, float]:
    """Convert raw continuous scores into a normalized probability distribution."""
    max_val = max(logits.values())
    exps = {k: math.exp(v - max_val) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: round(v / total, 4) for k, v in exps.items()}


@lru_cache(maxsize=1)
def _load_audio_emotion_pipeline(model_id: str = AUDIO_EMOTION_MODEL_ID):
    """Load and cache the pretrained Wav2Vec2 Speech Emotion Recognition pipeline."""
    from transformers import pipeline

    return pipeline(
        task="audio-classification",
        model=model_id,
        top_k=None,
    )


def _predict_with_hf_api(file_path: Path | str, token: str) -> dict[str, Any]:
    """Run audio emotion classification via Hugging Face Inference API."""
    url = f"https://router.huggingface.co/hf-inference/models/{AUDIO_EMOTION_MODEL_ID}"
    audio_bytes = Path(file_path).read_bytes()
    ext = Path(file_path).suffix.lower().lstrip(".")
    content_types = {
        "wav": "audio/wav",
        "mp3": "audio/mpeg",
        "m4a": "audio/mp4",
        "flac": "audio/flac",
        "ogg": "audio/ogg",
    }
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": content_types.get(ext, "application/octet-stream"),
    }
    response = requests.post(url, headers=headers, data=audio_bytes, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(
            f"Hugging Face API returned HTTP {response.status_code}: {response.text[:250]}"
        )
    preds = response.json()
    if not isinstance(preds, list):
        raise RuntimeError(f"Unexpected HF API payload: {str(preds)[:200]}")
    scores = _map_model_predictions(preds)
    top_emotion = max(scores, key=scores.get)
    return {
        "emotion": top_emotion,
        "confidence": float(scores[top_emotion]),
        "scores": scores,
        "engine": f"HF Inference API ({AUDIO_EMOTION_MODEL_ID})",
        "is_fallback": False,
        "note": "",
    }


def _clamp(val: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, val))


def _predict_with_librosa_dsp(features: dict[str, Any], reason: str) -> dict[str, Any]:
    """Deterministic acoustic-prosody emotion estimator using real Librosa features.

    This is NOT random or hardcoded — every score is computed mathematically from
    measured signal properties (RMS energy, pitch/F0 contour, spectral centroid,
    zero-crossing rate, spectral flatness, spectral bandwidth, and speaking rate).
    """
    rms_mean = float(features.get("rms_mean", 0.0))
    rms_std = float(features.get("rms_std", 0.0))
    zcr_mean = float(features.get("zcr_mean", 0.0))
    centroid = float(features.get("spectral_centroid_mean", 0.0))
    flatness = float(features.get("spectral_flatness_mean", 0.0))
    bandwidth = float(features.get("spectral_bandwidth_mean", 0.0))
    pitch_mean = float(features.get("pitch_mean_hz", 0.0))
    pitch_std = float(features.get("pitch_std_hz", 0.0))
    onset_rate = float(features.get("onset_rate_per_sec", 0.0))
    voiced_ratio = float(features.get("voiced_ratio", 0.0))

    # Scale real acoustic measurements into interpretable [0, 1] prosodic indices
    energy = _clamp((rms_mean - 0.02) / 0.22)
    dynamics = _clamp(rms_std / 0.14)
    brightness = _clamp((centroid - 500.0) / 3000.0)
    noisiness = _clamp(zcr_mean / 0.18)
    roughness = _clamp(flatness / 0.12)
    spread = _clamp((bandwidth - 600.0) / 2600.0)
    pace = _clamp(onset_rate / 6.0)
    pitch_level = _clamp((pitch_mean - 90.0) / 220.0) if pitch_mean > 0 else 0.45
    pitch_var = _clamp(pitch_std / 75.0) if pitch_std > 0 else 0.25

    # Combine valence-arousal-tension cues derived from speech acoustics literature
    arousal = 0.35 * energy + 0.25 * pace + 0.20 * dynamics + 0.20 * pitch_var
    clarity = _clamp(1.0 - roughness)
    calmness = _clamp(1.0 - arousal)

    logits = {
        "Happy": (
            1.4 * pitch_level
            + 1.2 * pitch_var
            + 1.1 * brightness
            + 0.9 * energy
            + 0.8 * pace
            - 0.7 * roughness
            - 1.6
        ),
        "Angry": (
            1.9 * energy
            + 1.3 * dynamics
            + 1.0 * noisiness
            + 0.8 * pace
            + 0.6 * brightness
            + 0.5 * roughness
            - 2.2
        ),
        "Fearful": (
            1.4 * pitch_var
            + 1.1 * pitch_level
            + 1.0 * noisiness
            + 0.8 * spread
            + 0.5 * pace
            - 0.5 * energy
            - 1.9
        ),
        "Sad": (
            1.5 * (1.0 - energy)
            + 1.2 * (1.0 - pace)
            + 1.1 * (1.0 - brightness)
            + 0.8 * (1.0 - pitch_var)
            + 0.4 * (1.0 - pitch_level)
            - 2.0
        ),
        "Calm": (
            1.5 * calmness
            + 1.1 * clarity
            + 0.9 * (1.0 - noisiness)
            + 0.8 * (1.0 - pitch_var)
            + 0.4 * voiced_ratio
            - 1.7
        ),
        "Disgust": (
            1.4 * roughness
            + 1.0 * (1.0 - brightness)
            + 0.9 * (1.0 - pitch_level)
            + 0.8 * noisiness
            + 0.5 * dynamics
            - 1.9
        ),
        "Neutral": (
            1.4 * (1.0 - abs(arousal - 0.45) * 2.0)
            + 1.0 * (1.0 - abs(brightness - 0.42) * 2.0)
            + 0.8 * (1.0 - pitch_var)
            + 0.5 * (1.0 - roughness)
            - 1.2
        ),
        "Surprised": (
            1.45 * pitch_var
            + 1.25 * pitch_level
            + 1.15 * dynamics
            + 0.9 * brightness
            + 0.6 * pace
            - 0.6 * roughness
            - 1.95
        ),
    }

    scores = _softmax(logits)
    top_emotion = max(scores, key=scores.get)
    return {
        "emotion": top_emotion,
        "confidence": float(scores[top_emotion]),
        "scores": scores,
        "engine": "Librosa Acoustic DSP (Compatibility Mode)",
        "is_fallback": True,
        "note": (
            f"Pretrained Wav2Vec2 SER unavailable ({reason}). "
            "Scores were computed directly from real Librosa acoustic features "
            "(energy, pitch contour, spectral brightness, ZCR, flatness, and speaking rate)."
        ),
    }


def _predict_with_trained_ser(
    waveform: np.ndarray,
    sample_rate: int,
    model_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Run inference using the locally trained scikit-learn SER model."""
    from modules.feature_extraction import extract_ml_features

    pipeline = model_bundle["pipeline"]
    classes = [str(c) for c in model_bundle["classes"]]
    vec = extract_ml_features(waveform, sr=sample_rate).reshape(1, -1)

    raw_scores = {e: 0.0 for e in EMOTIONS}
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(vec)[0]
        for label, prob in zip(classes, probs):
            if label in raw_scores:
                raw_scores[label] = float(prob)
    else:
        pred = str(pipeline.predict(vec)[0])
        if pred in raw_scores:
            raw_scores[pred] = 1.0

    scores = _normalize_scores(raw_scores)
    top_emotion = max(scores, key=scores.get)
    model_name = model_bundle.get("model_name", "Trained SER Model")
    datasets_used = ", ".join(model_bundle.get("datasets_used", [])) or "local dataset"
    return {
        "emotion": top_emotion,
        "confidence": float(scores[top_emotion]),
        "scores": scores,
        "engine": f"Trained {model_name} ({datasets_used})",
        "is_fallback": False,
        "note": (
            f"Predicted locally by the trained Speech Emotion Recognition model "
            f"(trained {model_bundle.get('trained_at', 'recently')})."
        ),
    }


def predict_audio_emotion(
    file_path: Path | str,
    waveform: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
    features: dict[str, Any] | None = None,
    model_path: Path | str | None = None,
) -> dict[str, Any]:
    """Predict speech emotion from an audio recording.

    Priority order:
    1. Locally trained SER model saved in `models/saved_model/ser_model.joblib`
       (trained on real RAVDESS / CREMA-D / TESS datasets; unblocked on Windows).
    2. Pretrained Hugging Face Wav2Vec2 SER model (when PyTorch/Transformers work).
    3. Hugging Face Inference API (if an HF token is configured in Settings).
    4. Deterministic Librosa Acoustic DSP estimator (computed from real extracted features).
    """
    # 1. Locally trained scikit-learn SER model (preferred when available)
    try:
        from modules.model_evaluation import load_saved_ser_model

        ser_bundle = load_saved_ser_model(model_path=model_path)
    except Exception as load_exc:
        ser_bundle = None
        ser_err = f"Trained SER unavailable: {load_exc}"
    else:
        ser_err = "No trained SER model yet"

    if ser_bundle is not None:
        try:
            target_sr = int(ser_bundle.get("sample_rate", TARGET_SAMPLE_RATE))
            if waveform is None or sample_rate != target_sr:
                from modules.audio_processing import preprocess_audio

                audio_array, sr = load_audio(file_path, target_sr=target_sr)
                audio_array = preprocess_audio(
                    audio_array,
                    sr=sr,
                    apply_noise_reduction=bool(ser_bundle.get("apply_noise_reduction", False)),
                )
            else:
                audio_array = np.asarray(waveform, dtype=np.float32)
                sr = int(sample_rate)
            return _predict_with_trained_ser(audio_array, sr, ser_bundle)
        except Exception as ser_exc:
            ser_err = f"Trained SER error: {ser_exc}"

    # 2. Pretrained Wav2Vec2 SER via Hugging Face Transformers
    tf_ok, tf_err = probe_transformers()
    if tf_ok:
        try:
            clf = _load_audio_emotion_pipeline(AUDIO_EMOTION_MODEL_ID)
            if waveform is None or sample_rate != TARGET_SAMPLE_RATE:
                audio_array, sr = load_audio(file_path, target_sr=TARGET_SAMPLE_RATE)
            else:
                audio_array = np.asarray(waveform, dtype=np.float32)
                sr = int(sample_rate)

            # Truncate very long recordings to first 30 seconds for fast stable inference
            max_samples = sr * 30
            if len(audio_array) > max_samples:
                audio_array = audio_array[:max_samples]

            preds = clf({"array": audio_array, "sampling_rate": sr})
            scores = _map_model_predictions(preds)
            top_emotion = max(scores, key=scores.get)
            return {
                "emotion": top_emotion,
                "confidence": float(scores[top_emotion]),
                "scores": scores,
                "engine": f"Transformers Wav2Vec2 ({AUDIO_EMOTION_MODEL_ID})",
                "is_fallback": False,
                "note": "",
            }
        except Exception as exc:
            tf_err = f"Wav2Vec2 runtime error: {exc}"

    # 3. Hugging Face Inference API
    hf_token = get_hf_token()
    if hf_token:
        try:
            return _predict_with_hf_api(file_path, hf_token)
        except Exception as api_exc:
            tf_err = f"{tf_err} | HF API error: {api_exc}"

    # 4. Deterministic Librosa DSP acoustic estimator
    if features is None:
        if waveform is None:
            waveform, sample_rate = load_audio(file_path, target_sr=TARGET_SAMPLE_RATE)
        features = extract_audio_features(waveform, sr=sample_rate)

    combined_reason = f"{ser_err}; {tf_err}"
    return _predict_with_librosa_dsp(features, reason=combined_reason)
