"""Dataset integration and validation for RAVDESS, CREMA-D, and TESS.

Parses original dataset filenames and folder structures while preserving raw labels,
mapping them transparently to a unified emotion taxonomy, and checking for missing,
invalid, duplicate, or unsupported audio files.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd
import soundfile as sf

from config import CREMA_D_DIR, DATASET_INFO, EMOTIONS, RAVDESS_DIR, TESS_DIR

# Official RAVDESS emotion code mapping (3rd token in filename)
RAVDESS_EMOTION_CODES: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

RAVDESS_INTENSITY_CODES: dict[str, str] = {
    "01": "normal",
    "02": "strong",
}

RAVDESS_MODALITY_CODES: dict[str, str] = {
    "01": "full-AV",
    "02": "video-only",
    "03": "audio-only",
}

RAVDESS_VOCAL_CHANNEL_CODES: dict[str, str] = {
    "01": "speech",
    "02": "song",
}

# Official CREMA-D emotion code mapping (3rd token in filename)
CREMA_D_EMOTION_CODES: dict[str, str] = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}

CREMA_D_INTENSITY_CODES: dict[str, str] = {
    "LO": "low",
    "MD": "medium",
    "HI": "high",
    "XX": "unspecified",
}

# Official TESS raw label -> unified emotion mapping
TESS_LABEL_MAP: dict[str, str] = {
    "angry": "Angry",
    "disgust": "Disgust",
    "fear": "Fearful",
    "fearful": "Fearful",
    "happy": "Happy",
    "neutral": "Neutral",
    "ps": "Surprised",
    "pleasant_surprise": "Surprised",
    "pleasant_surprised": "Surprised",
    "surprised": "Surprised",
    "sad": "Sad",
}

# Unified mapping table for documentation & UI display
RAW_TO_UNIFIED_LABEL_MAP: dict[str, str] = {
    "neutral": "Neutral",
    "calm": "Calm",
    "happy": "Happy",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fearful",
    "fearful": "Fearful",
    "disgust": "Disgust",
    "surprised": "Surprised",
    "ps": "Surprised",
    "pleasant_surprise": "Surprised",
    "pleasant_surprised": "Surprised",
    "ANG": "Angry",
    "DIS": "Disgust",
    "FEA": "Fearful",
    "HAP": "Happy",
    "NEU": "Neutral",
    "SAD": "Sad",
    "01 (neutral)": "Neutral",
    "02 (calm)": "Calm",
    "03 (happy)": "Happy",
    "04 (sad)": "Sad",
    "05 (angry)": "Angry",
    "06 (fearful)": "Fearful",
    "07 (disgust)": "Disgust",
    "08 (surprised)": "Surprised",
}

_IGNORED_FILES = {"download_instructions.txt", "readme.txt", "readme.md", ".gitkeep", ".ds_store"}
_UNSUPPORTED_AUDIO_EXTS = {".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus", ".webm", ".mp4"}

# Thresholds below which a dataset is treated as sample-only (insufficient for reliable standalone training)
MIN_RELIABLE_SAMPLES = 50
MIN_RELIABLE_SPEAKERS = 5


def get_label_mapping_dataframe() -> pd.DataFrame:
    """Return a documented table showing how each dataset's raw labels map to unified labels."""
    rows = [
        {"Dataset": "RAVDESS", "Raw Label / Code": code, "Original Name": name, "Unified Emotion": RAW_TO_UNIFIED_LABEL_MAP[name]}
        for code, name in RAVDESS_EMOTION_CODES.items()
    ]
    rows.extend(
        {"Dataset": "CREMA-D", "Raw Label / Code": code, "Original Name": name, "Unified Emotion": RAW_TO_UNIFIED_LABEL_MAP[name]}
        for code, name in CREMA_D_EMOTION_CODES.items()
    )
    tess_pairs = [
        ("angry", "angry"),
        ("disgust", "disgust"),
        ("fear", "fear"),
        ("happy", "happy"),
        ("neutral", "neutral"),
        ("ps", "pleasant_surprise"),
        ("sad", "sad"),
    ]
    rows.extend(
        {"Dataset": "TESS", "Raw Label / Code": code, "Original Name": name, "Unified Emotion": TESS_LABEL_MAP[code]}
        for code, name in tess_pairs
    )
    return pd.DataFrame(rows)


def parse_ravdess_filename(path: Path) -> dict[str, Any] | None:
    """Parse RAVDESS filename: modality-vocal_channel-emotion-intensity-statement-rep-actor.wav."""
    parts = path.stem.split("-")
    if len(parts) != 7:
        return None
    modality, vocal_ch, emo_code, intensity, statement, repetition, actor = parts
    if emo_code not in RAVDESS_EMOTION_CODES:
        return None
    raw_label = RAVDESS_EMOTION_CODES[emo_code]
    unified = RAW_TO_UNIFIED_LABEL_MAP.get(raw_label)
    if not unified:
        return None
    return {
        "dataset": "RAVDESS",
        "filename": path.name,
        "filepath": str(path.resolve()),
        "raw_label": raw_label,
        "raw_code": emo_code,
        "emotion": unified,
        "speaker_id": f"RAVDESS_{actor}",
        "intensity": RAVDESS_INTENSITY_CODES.get(intensity, intensity),
        "modality": RAVDESS_MODALITY_CODES.get(modality, modality),
        "vocal_channel": RAVDESS_VOCAL_CHANNEL_CODES.get(vocal_ch, vocal_ch),
        "statement": statement,
        "repetition": repetition,
    }


def parse_crema_d_filename(path: Path) -> dict[str, Any] | None:
    """Parse CREMA-D filename: actor_sentence_emotion_intensity.wav (e.g., 1001_DFA_ANG_XX.wav)."""
    parts = path.stem.split("_")
    if len(parts) < 4:
        return None
    actor, sentence, emo_code, intensity = parts[0], parts[1], parts[2].upper(), parts[3].upper()
    if emo_code not in CREMA_D_EMOTION_CODES:
        return None
    raw_label = CREMA_D_EMOTION_CODES[emo_code]
    unified = RAW_TO_UNIFIED_LABEL_MAP.get(raw_label)
    if not unified:
        return None
    return {
        "dataset": "CREMA-D",
        "filename": path.name,
        "filepath": str(path.resolve()),
        "raw_label": emo_code,
        "raw_code": emo_code,
        "emotion": unified,
        "speaker_id": f"CREMA_{actor}",
        "intensity": CREMA_D_INTENSITY_CODES.get(intensity, intensity),
        "modality": "audio-only",
        "vocal_channel": "speech",
        "statement": sentence,
        "repetition": "",
    }


def parse_tess_filename(path: Path) -> dict[str, Any] | None:
    """Parse TESS filename/folder (e.g., OAF_happy/OAF_back_happy.wav or YAF_pleasant_surprised/YAF_back_ps.wav)."""
    stem_lower = path.stem.lower()
    parent_lower = path.parent.name.lower()

    # Speaker detection (OAF / YAF)
    speaker = "UNKNOWN"
    for candidate in (stem_lower, parent_lower):
        match = re.search(r"\b(oaf|yaf)\b", candidate.replace("_", " "))
        if match:
            speaker = match.group(1).upper()
            break

    # Emotion detection: check filename tail token first, then parent folder name
    raw_label = None
    tokens = [t for t in stem_lower.split("_") if t]
    if tokens:
        tail = tokens[-1]
        if tail in TESS_LABEL_MAP:
            raw_label = tail
        elif len(tokens) >= 2 and f"{tokens[-2]}_{tokens[-1]}" in TESS_LABEL_MAP:
            raw_label = f"{tokens[-2]}_{tokens[-1]}"

    if raw_label is None:
        for key in (
            "pleasant_surprised",
            "pleasant_surprise",
            "surprised",
            "disgust",
            "fearful",
            "neutral",
            "angry",
            "happy",
            "fear",
            "sad",
            "ps",
        ):
            if re.search(rf"(^|_){re.escape(key)}($|_)", parent_lower):
                raw_label = key
                break

    if raw_label is None:
        return None

    unified = TESS_LABEL_MAP[raw_label]
    return {
        "dataset": "TESS",
        "filename": path.name,
        "filepath": str(path.resolve()),
        "raw_label": raw_label,
        "raw_code": raw_label,
        "emotion": unified,
        "speaker_id": f"TESS_{speaker}",
        "intensity": "unspecified",
        "modality": "audio-only",
        "vocal_channel": "speech",
        "statement": tokens[1] if len(tokens) >= 3 else "",
        "repetition": "",
    }


def _file_sha1(path: Path, chunk_size: int = 65536) -> str:
    """Compute a fast SHA-1 digest for duplicate audio detection."""
    hasher = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_wav_header(path: Path) -> tuple[bool, float, int, str]:
    """Validate WAV readability, sample rate, and duration quickly via soundfile header."""
    try:
        head = path.read_bytes()[:64]
        if head.startswith(b"version https://git-lfs.github.com/spec/v1"):
            return (
                False,
                0.0,
                0,
                "Git LFS pointer file (130 bytes) — actual audio bytes were not fetched",
            )
    except OSError as exc:
        return False, 0.0, 0, f"Unreadable file: {exc}"

    try:
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate <= 0:
            return False, 0.0, 0, "Empty audio file (0 frames)"
        duration = float(info.duration)
        if duration < 0.1:
            return False, duration, int(info.samplerate), f"Audio too short ({duration:.2f}s)"
        return True, round(duration, 3), int(info.samplerate), ""
    except Exception as exc:
        return False, 0.0, 0, f"Corrupted or unreadable WAV: {exc}"


def _parse_for_dataset(dataset_name: str, path: Path) -> dict[str, Any] | None:
    if dataset_name == "RAVDESS":
        return parse_ravdess_filename(path)
    if dataset_name == "CREMA-D":
        return parse_crema_d_filename(path)
    if dataset_name == "TESS":
        return parse_tess_filename(path)
    return None


def scan_datasets(
    dataset_dirs: dict[str, Path | str] | None = None,
    *,
    validate_audio: bool = True,
    check_duplicates: bool = True,
    include_song: bool = True,
) -> dict[str, Any]:
    """Scan RAVDESS, CREMA-D, and TESS folders and return records plus quality diagnostics."""
    dirs: dict[str, Path] = (
        {name: Path(p) for name, p in dataset_dirs.items()}
        if dataset_dirs
        else {
            "RAVDESS": RAVDESS_DIR,
            "CREMA-D": CREMA_D_DIR,
            "TESS": TESS_DIR,
        }
    )

    records: list[dict[str, Any]] = []
    invalid_files: list[dict[str, str]] = []
    unparsed_files: list[dict[str, str]] = []
    duplicate_files: list[dict[str, str]] = []
    unsupported_files: list[dict[str, str]] = []
    missing_datasets: list[str] = []

    seen_hashes: dict[str, str] = {}
    dataset_summaries: dict[str, dict[str, Any]] = {}

    for ds_name, ds_path in dirs.items():
        info = DATASET_INFO.get(ds_name, {})
        summary = {
            "dataset": ds_name,
            "full_name": info.get("full_name", ds_name),
            "folder": str(ds_path),
            "url": info.get("url", ""),
            "filename_hint": info.get("filename_hint", ""),
            "instructions": info.get("instructions", ""),
            "folder_exists": ds_path.exists(),
            "total_wav_found": 0,
            "valid_count": 0,
            "invalid_count": 0,
            "unparsed_count": 0,
            "duplicate_count": 0,
            "unsupported_count": 0,
            "speaker_count": 0,
            "emotions_found": [],
            "is_sample_only": False,
            "reliability_note": "",
            "status": "Missing",
        }

        if not ds_path.exists():
            missing_datasets.append(ds_name)
            dataset_summaries[ds_name] = summary
            continue

        all_files = sorted(p for p in ds_path.rglob("*") if p.is_file())
        wav_files = []
        for p in all_files:
            if p.name.lower() in _IGNORED_FILES:
                continue
            ext = p.suffix.lower()
            if ext == ".wav":
                wav_files.append(p)
            elif ext in _UNSUPPORTED_AUDIO_EXTS:
                summary["unsupported_count"] += 1
                unsupported_files.append(
                    {
                        "dataset": ds_name,
                        "filename": p.name,
                        "filepath": str(p),
                        "reason": f"Unsupported format ({ext}); extract WAV files instead",
                    }
                )

        summary["total_wav_found"] = len(wav_files)
        if not wav_files:
            missing_datasets.append(ds_name)
            dataset_summaries[ds_name] = summary
            continue

        ds_speakers: set[str] = set()
        ds_emotions: set[str] = set()

        for wav_path in wav_files:
            meta = _parse_for_dataset(ds_name, wav_path)
            if meta is None:
                summary["unparsed_count"] += 1
                unparsed_files.append(
                    {
                        "dataset": ds_name,
                        "filename": wav_path.name,
                        "filepath": str(wav_path),
                        "reason": f"Filename does not match {ds_name} naming convention",
                    }
                )
                continue

            if not include_song and ds_name == "RAVDESS" and meta.get("vocal_channel") == "song":
                continue

            if validate_audio:
                ok, duration, sr, err = _validate_wav_header(wav_path)
                if not ok:
                    summary["invalid_count"] += 1
                    invalid_files.append(
                        {
                            "dataset": ds_name,
                            "filename": wav_path.name,
                            "filepath": str(wav_path),
                            "reason": err,
                        }
                    )
                    continue
                meta["duration_sec"] = duration
                meta["sample_rate"] = sr
            else:
                meta["duration_sec"] = 0.0
                meta["sample_rate"] = 0

            if check_duplicates:
                try:
                    digest = _file_sha1(wav_path)
                except OSError as exc:
                    summary["invalid_count"] += 1
                    invalid_files.append(
                        {
                            "dataset": ds_name,
                            "filename": wav_path.name,
                            "filepath": str(wav_path),
                            "reason": f"File read error: {exc}",
                        }
                    )
                    continue
                if digest in seen_hashes:
                    summary["duplicate_count"] += 1
                    duplicate_files.append(
                        {
                            "dataset": ds_name,
                            "filename": wav_path.name,
                            "filepath": str(wav_path),
                            "duplicate_of": seen_hashes[digest],
                        }
                    )
                    continue
                seen_hashes[digest] = str(wav_path)
                meta["sha1"] = digest

            meta["file_size_kb"] = round(wav_path.stat().st_size / 1024.0, 1)
            records.append(meta)
            ds_speakers.add(meta["speaker_id"])
            ds_emotions.add(meta["emotion"])
            summary["valid_count"] += 1

        summary["speaker_count"] = len(ds_speakers)
        summary["emotions_found"] = [e for e in EMOTIONS if e in ds_emotions]
        if summary["valid_count"] > 0:
            # TESS natively consists of 2 speakers (OAF and YAF) with 2,800 recordings.
            min_speakers_for_ds = 2 if ds_name == "TESS" else MIN_RELIABLE_SPEAKERS
            if (
                summary["valid_count"] < MIN_RELIABLE_SAMPLES
                or summary["speaker_count"] < min_speakers_for_ds
            ):
                summary["is_sample_only"] = True
                summary["status"] = "Sample Only"
                summary["reliability_note"] = (
                    f"Only {summary['valid_count']} valid WAV file(s) from {summary['speaker_count']} speaker(s). "
                    "This is NOT sufficient for reliable standalone training or evaluation — "
                    f"add at least {MIN_RELIABLE_SAMPLES}+ files across {min_speakers_for_ds}+ speakers."
                )
            else:
                summary["status"] = "Available"
                if ds_name == "TESS":
                    summary["reliability_note"] = (
                        "TESS natively contains 2 speakers (OAF & YAF). Combining with RAVDESS (24 speakers) "
                        "is recommended for stronger speaker-independent generalization."
                    )
        elif summary["invalid_count"] > 0 or summary["unparsed_count"] > 0:
            summary["status"] = "Issues Found"
            if summary["invalid_count"] > 0:
                lfs_count = sum(
                    1
                    for item in invalid_files
                    if item["dataset"] == ds_name and "Git LFS pointer" in item["reason"]
                )
                if lfs_count > 0:
                    summary["reliability_note"] = (
                        f"{lfs_count:,} file(s) in `dataset/{ds_name}/` are 130-byte Git LFS pointers rather "
                        "than real WAV audio. Download the full AudioWAV archive or pull Git LFS objects to use them."
                    )
        else:
            summary["status"] = "Missing"
            missing_datasets.append(ds_name)

        dataset_summaries[ds_name] = summary

    columns = [
        "dataset",
        "filename",
        "filepath",
        "raw_label",
        "raw_code",
        "emotion",
        "speaker_id",
        "intensity",
        "modality",
        "vocal_channel",
        "statement",
        "repetition",
        "duration_sec",
        "sample_rate",
        "file_size_kb",
    ]
    if records:
        df = pd.DataFrame(records)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
    else:
        df = pd.DataFrame(columns=columns)

    available_datasets = [name for name, s in dataset_summaries.items() if s["valid_count"] > 0]
    sample_only_datasets = [name for name, s in dataset_summaries.items() if s.get("is_sample_only")]

    return {
        "df": df,
        "summaries": dataset_summaries,
        "available_datasets": available_datasets,
        "sample_only_datasets": sample_only_datasets,
        "missing_datasets": missing_datasets,
        "total_valid_files": int(len(df)),
        "total_speakers": int(df["speaker_id"].nunique()) if not df.empty else 0,
        "emotions_present": [e for e in EMOTIONS if not df.empty and e in set(df["emotion"])],
        "invalid_files": invalid_files,
        "unparsed_files": unparsed_files,
        "duplicate_files": duplicate_files,
        "unsupported_files": unsupported_files,
    }


def get_total_dataset_audio_count() -> int:
    """Fast count of real playable WAV files (>= 1 KB, excluding Git LFS pointers) across datasets."""
    total = 0
    for folder in (RAVDESS_DIR, CREMA_D_DIR, TESS_DIR):
        if folder.exists():
            total += sum(
                1 for p in folder.rglob("*.wav") if p.is_file() and p.stat().st_size >= 1024
            )
    return total
