"""Speech-to-text transcription using OpenAI Whisper (with optional HF API fallback)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import requests

from config import HF_WHISPER_API_MODEL, TARGET_SAMPLE_RATE, WHISPER_MODEL_NAME
from modules.ai_runtime import get_hf_token, probe_whisper
from modules.audio_processing import load_audio


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str = WHISPER_MODEL_NAME):
    """Load and cache the pretrained OpenAI Whisper model in memory."""
    import whisper

    return whisper.load_model(model_name)


def _transcribe_with_hf_api(file_path: Path | str, token: str) -> dict[str, Any]:
    """Transcribe audio using the Hugging Face Inference API (pure HTTP, no local PyTorch)."""
    url = f"https://router.huggingface.co/hf-inference/models/{HF_WHISPER_API_MODEL}"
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
    payload = response.json()
    text = payload.get("text", "").strip() if isinstance(payload, dict) else ""
    return {
        "text": text,
        "language": "auto",
        "engine": f"HF Inference API ({HF_WHISPER_API_MODEL})",
        "success": True,
        "error": "",
    }


def transcribe_audio(
    file_path: Path | str,
    waveform: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
    model_name: str = WHISPER_MODEL_NAME,
    language: str | None = None,
) -> dict[str, Any]:
    """Convert speech audio to text.

    Priority order:
    1. Local OpenAI Whisper (passes a 16kHz float32 numpy waveform so WAV/MP3 work without FFmpeg).
    2. Hugging Face Inference API (if the user configured an HF token in Settings).
    3. Clear diagnostic error explaining why local Whisper cannot initialize.
    """
    whisper_ok, whisper_err = probe_whisper()

    if whisper_ok:
        try:
            model = _load_whisper_model(model_name)

            # Feed preprocessed 16kHz float32 waveform directly to bypass FFmpeg subprocess
            if waveform is None or sample_rate != TARGET_SAMPLE_RATE:
                audio_array, _ = load_audio(file_path, target_sr=TARGET_SAMPLE_RATE)
            else:
                audio_array = np.asarray(waveform, dtype=np.float32)

            options: dict[str, Any] = {"fp16": False}
            if language and language.lower() != "auto":
                options["language"] = language.lower()

            result = model.transcribe(audio_array, **options)
            text = str(result.get("text", "")).strip()
            detected_lang = str(result.get("language", "unknown"))
            return {
                "text": text,
                "language": detected_lang,
                "engine": f"OpenAI Whisper ({model_name})",
                "success": True,
                "error": "",
            }
        except Exception as exc:
            return {
                "text": "",
                "language": "",
                "engine": f"OpenAI Whisper ({model_name})",
                "success": False,
                "error": f"Whisper transcription failed: {exc}",
            }

    # Optional pure-HTTP Hugging Face API fallback (works even when local torch DLLs are blocked)
    hf_token = get_hf_token()
    if hf_token:
        try:
            return _transcribe_with_hf_api(file_path, hf_token)
        except Exception as api_exc:
            return {
                "text": "",
                "language": "",
                "engine": "HF Inference API",
                "success": False,
                "error": (
                    f"Local Whisper unavailable ({whisper_err}). "
                    f"HF Inference API also failed: {api_exc}"
                ),
            }

    # Neither local Whisper nor HF API token is available
    return {
        "text": "",
        "language": "",
        "engine": "Unavailable (manual transcript enabled)",
        "success": False,
        "error": (
            "Local OpenAI Whisper could not load because your Windows environment blocked a PyTorch DLL "
            f"({whisper_err}). You can still enter or paste a transcript below, or add a free Hugging Face "
            "API token in Settings to enable automatic cloud Whisper transcription."
        ),
    }
