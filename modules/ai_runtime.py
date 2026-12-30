"""Safe runtime checks for local AI/ML libraries (PyTorch, Whisper, Transformers, scikit-learn) and HF API."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from database import get_setting
from modules.audio_processing import is_ffmpeg_available


def get_hf_token() -> str:
    """Return configured Hugging Face API token from Settings DB, environment, or st.secrets."""
    saved = get_setting("hf_api_token", "").strip()
    if saved:
        return saved
    env_tok = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGINGFACEHUB_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        import streamlit as st

        return str(st.secrets.get("HF_TOKEN", "") or st.secrets.get("HUGGINGFACEHUB_API_TOKEN", "")).strip()
    except Exception:
        return ""


@lru_cache(maxsize=1)
def probe_torch() -> tuple[bool, str]:
    """Safely check whether PyTorch imports cleanly in this environment."""
    try:
        import torch  # noqa: F401

        device = "CUDA GPU" if torch.cuda.is_available() else "CPU"
        return True, f"PyTorch {torch.__version__} ({device})"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def probe_whisper() -> tuple[bool, str]:
    """Safely check whether OpenAI Whisper can run (requires PyTorch)."""
    torch_ok, torch_msg = probe_torch()
    if not torch_ok:
        return False, f"Requires PyTorch — {torch_msg}"
    try:
        import whisper  # noqa: F401

        return True, "OpenAI Whisper ready"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def probe_transformers() -> tuple[bool, str]:
    """Safely check whether Hugging Face Transformers imports cleanly."""
    torch_ok, torch_msg = probe_torch()
    if not torch_ok:
        return False, f"Requires PyTorch — {torch_msg}"
    try:
        import transformers  # noqa: F401

        return True, f"Transformers {transformers.__version__}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


@lru_cache(maxsize=1)
def probe_sklearn() -> tuple[bool, str]:
    """Safely check whether scikit-learn and sklearn.metrics import cleanly."""
    try:
        import sklearn
        from modules.model_evaluation import probe_model_evaluation

        eval_ok, eval_msg = probe_model_evaluation()
        if not eval_ok:
            return False, eval_msg
        return True, f"scikit-learn {sklearn.__version__}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def get_system_diagnostics() -> dict[str, Any]:
    """Return a structured snapshot of all backend AI, dataset model, and audio capabilities."""
    from config import SER_MODEL_PATH

    torch_ok, torch_msg = probe_torch()
    whisper_ok, whisper_msg = probe_whisper()
    tf_ok, tf_msg = probe_transformers()
    sklearn_ok, sklearn_msg = probe_sklearn()
    ffmpeg_ok = is_ffmpeg_available()
    hf_token_present = bool(get_hf_token())
    trained_ser_ok = SER_MODEL_PATH.exists()

    eval_metrics = None
    if trained_ser_ok:
        try:
            from modules.model_evaluation import load_evaluation_metrics

            eval_metrics = load_evaluation_metrics()
        except Exception:
            eval_metrics = None

    is_app_control_block = any(
        ("Application Control policy" in msg or "DLL load failed" in msg)
        for msg in (torch_msg, tf_msg, sklearn_msg)
    )

    if whisper_ok and tf_ok:
        mode_summary = "Full Local AI (Whisper + Hugging Face Transformers)"
    elif trained_ser_ok and sklearn_ok:
        mode_summary = "Trained Local SER Model + Rule-Based/Cloud NLP"
    elif hf_token_present:
        mode_summary = "Cloud AI via Hugging Face Inference API"
    else:
        mode_summary = "Compatibility Mode (Librosa DSP + Rule-Based NLP)"

    return {
        "torch_ok": torch_ok,
        "torch_msg": torch_msg,
        "whisper_ok": whisper_ok,
        "whisper_msg": whisper_msg,
        "transformers_ok": tf_ok,
        "transformers_msg": tf_msg,
        "sklearn_ok": sklearn_ok,
        "sklearn_msg": sklearn_msg,
        "eval_ok": sklearn_ok,
        "eval_msg": sklearn_msg,
        "ffmpeg_ok": ffmpeg_ok,
        "hf_token_present": hf_token_present,
        "trained_ser_ok": trained_ser_ok and sklearn_ok,
        "trained_ser_artifact_exists": trained_ser_ok,
        "trained_ser_metrics": eval_metrics,
        "app_control_blocked": is_app_control_block,
        "mode_summary": mode_summary,
    }
