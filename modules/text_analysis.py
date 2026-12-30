"""Text emotion analysis using pretrained Hugging Face NLP or lexicon/negation fallback."""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

import requests

from config import EMOTIONS, LABEL_MAPPING, TEXT_EMOTION_MODEL_ID
from modules.ai_runtime import get_hf_token, probe_transformers

# Domain-grounded lexicon for deterministic NLP fallback when Transformers DLLs are blocked
_EMOTION_LEXICON: dict[str, list[str]] = {
    "Happy": [
        "happy", "joy", "joyful", "excited", "excitement", "great", "awesome", "amazing",
        "wonderful", "fantastic", "grateful", "thankful", "blessed", "proud", "cheerful",
        "glad", "delighted", "thrilled", "love", "loved", "loving", "laugh", "laughed",
        "smiling", "smile", "celebrate", "celebrated", "success", "succeeded", "win", "won",
        "enjoy", "enjoyed", "fun", "brilliant", "super", "yay", "hopeful", "optimistic",
        "motivated", "inspired", "productive", "accomplished", "positive", "best", "good",
        "pleasant", "energized", "ecstatic", "elated", "pleased", "satisfied",
    ],
    "Calm": [
        "calm", "peaceful", "relaxed", "relax", "relaxing", "serene", "tranquil", "quiet",
        "still", "grounded", "centered", "balanced", "mindful", "meditate", "meditation",
        "breathing", "breathe", "gentle", "soothing", "comfortable", "cozy", "restful",
        "rested", "steady", "composed", "content", "contented", "ease", "easy", "soft",
        "patient", "accepted", "acceptance", "slow", "unwind", "refreshed", "harmony",
        "safe", "secure", "settled", "clear", "clarity", "chill",
    ],
    "Neutral": [
        "okay", "ok", "fine", "normal", "usual", "routine", "average", "ordinary",
        "regular", "nothing", "worked", "went", "meeting", "schedule", "errands", "today",
        "morning", "evening", "afternoon", "ate", "lunch", "dinner", "walked", "read",
        "finished", "started", "planned", "note", "update", "report", "neutral", "moderate",
        "typical", "alright", "same", "standard",
    ],
    "Sad": [
        "sad", "sadness", "unhappy", "down", "depressed", "depressing", "blue", "lonely",
        "alone", "isolated", "miss", "missed", "missing", "cry", "cried", "crying", "tears",
        "heartbroken", "grief", "grieving", "loss", "lost", "hopeless", "empty", "tired",
        "exhausted", "drained", "disappointed", "disappointing", "regret", "guilty", "sorry",
        "hurt", "hurting", "pain", "painful", "gloomy", "miserable", "heavy", "broken",
        "failed", "failure", "upset", "low", "sigh", "helpless", "discouraged", "unmotivated",
    ],
    "Fearful": [
        "afraid", "fear", "fearful", "scared", "scary", "terrified", "terrifying", "anxious",
        "anxiety", "worry", "worried", "worrying", "nervous", "panic", "panicked", "panicking",
        "stressed", "stress", "stressful", "overwhelmed", "uncertain", "unsure", "dread",
        "uneasy", "tense", "tension", "paranoid", "insecure", "doubt", "doubting", "frightened",
        "phobia", "nightmare", "shaken", "trembling", "deadline", "pressure", "risky", "apprehensive",
    ],
    "Angry": [
        "angry", "anger", "mad", "furious", "rage", "raging", "annoyed", "annoying", "irritated",
        "irritating", "frustrated", "frustrating", "frustration", "hate", "hated", "bitter",
        "resentful", "outraged", "livid", "infuriated", "unfair", "rude", "argued", "argument",
        "fight", "fought", "scream", "screamed", "yelled", "fed", "pissed", "hostile", "fuming",
        "temper", "betrayed", "disrespected", "aggravated", "bothered", "sickening",
    ],
    "Disgust": [
        "disgust", "disgusted", "disgusting", "gross", "nasty", "revolting", "repulsive",
        "awful", "terrible", "horrible", "vile", "sick", "nauseous", "repulsed", "yuck",
        "filthy", "dirty", "rotten", "toxic", "appalling", "offensive", "distasteful",
        "repellent", "cringe", "pathetic", "unbearable", "ugh", "ew", "foul", "spoiled",
    ],
    "Surprised": [
        "surprised", "surprise", "surprising", "shocked", "shocking", "astonished",
        "amazed", "astounded", "stunned", "unexpected", "whoa", "wow", "omg",
        "unbelievable", "speechless", "startled", "sudden", "suddenly", "jawdrop",
        "incredible", "mindblown", "twist", "shocker", "unforeseen", "disbelief",
    ],
}

_MULTIWORD_PHRASES: list[tuple[str, str, float]] = [
    ("feel good", "Happy", 1.8),
    ("feeling good", "Happy", 1.8),
    ("so proud", "Happy", 2.0),
    ("looking forward", "Happy", 1.5),
    ("at peace", "Calm", 2.1),
    ("deep breath", "Calm", 1.6),
    ("fed up", "Angry", 2.2),
    ("pissed off", "Angry", 2.4),
    ("sick of", "Disgust", 2.0),
    ("can't stand", "Disgust", 2.0),
    ("cant stand", "Disgust", 2.0),
    ("freaking out", "Fearful", 2.1),
    ("heart racing", "Fearful", 1.8),
    ("stressed out", "Fearful", 2.0),
    ("feel down", "Sad", 1.9),
    ("let down", "Sad", 1.7),
    ("give up", "Sad", 1.8),
    ("no energy", "Sad", 1.6),
    ("same old", "Neutral", 1.4),
    ("can't believe", "Surprised", 2.0),
    ("cant believe", "Surprised", 2.0),
    ("out of nowhere", "Surprised", 1.9),
    ("never expected", "Surprised", 1.9),
]

_NEGATIONS = {
    "not", "no", "never", "neither", "nobody", "nothing", "nowhere", "hardly",
    "barely", "scarcely", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
    "weren't", "werent", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
    "won't", "wont", "wouldn't", "wouldnt", "can't", "cant", "cannot", "couldn't",
}

_INTENSIFIERS = {
    "very": 1.5, "really": 1.5, "extremely": 1.8, "incredibly": 1.8, "super": 1.6,
    "so": 1.4, "deeply": 1.6, "totally": 1.5, "absolutely": 1.7, "completely": 1.6,
    "utterly": 1.7, "quite": 1.25, "truly": 1.5, "especially": 1.35, "terribly": 1.6,
}

_DIMINISHERS = {
    "slightly": 0.6, "somewhat": 0.65, "little": 0.65, "bit": 0.65, "kinda": 0.7,
    "kind": 0.7, "mildly": 0.6, "barely": 0.4, "almost": 0.75,
}

# Where to shift weight when a positive/negative cue is negated (e.g. "not happy" -> Sad/Neutral)
_NEGATION_FLIP = {
    "Happy": "Sad",
    "Calm": "Fearful",
    "Sad": "Calm",
    "Fearful": "Calm",
    "Angry": "Calm",
    "Disgust": "Neutral",
    "Neutral": "Neutral",
    "Surprised": "Neutral",
}


def _normalize_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    scores = {emotion: max(0.0, float(raw_scores.get(emotion, 0.0))) for emotion in EMOTIONS}
    total = sum(scores.values())
    if total <= 1e-9:
        return {emotion: (1.0 if emotion == "Neutral" else 0.0) for emotion in EMOTIONS}
    return {emotion: round(val / total, 4) for emotion, val in scores.items()}


def _map_model_predictions(predictions: list[dict[str, Any]]) -> dict[str, float]:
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
    max_val = max(logits.values())
    exps = {k: math.exp(v - max_val) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: round(v / total, 4) for k, v in exps.items()}


@lru_cache(maxsize=1)
def _load_text_emotion_pipeline(model_id: str = TEXT_EMOTION_MODEL_ID):
    """Load and cache the pretrained DistilRoBERTa text emotion classifier."""
    from transformers import pipeline

    return pipeline(
        task="text-classification",
        model=model_id,
        top_k=None,
    )


def _predict_with_hf_api(text: str, token: str) -> dict[str, Any]:
    """Run text emotion classification via Hugging Face Inference API."""
    url = f"https://router.huggingface.co/hf-inference/models/{TEXT_EMOTION_MODEL_ID}"
    headers = {"Authorization": f"Bearer {token}"}
    response = requests.post(url, headers=headers, json={"inputs": text[:1000]}, timeout=45)
    if response.status_code != 200:
        raise RuntimeError(
            f"Hugging Face API returned HTTP {response.status_code}: {response.text[:250]}"
        )
    payload = response.json()
    # HF text classification may return [[{label, score}, ...]] or [{label, score}, ...]
    if isinstance(payload, list) and payload and isinstance(payload[0], list):
        preds = payload[0]
    elif isinstance(payload, list):
        preds = payload
    else:
        raise RuntimeError(f"Unexpected HF API payload: {str(payload)[:200]}")

    scores = _map_model_predictions(preds)
    top_emotion = max(scores, key=scores.get)
    return {
        "emotion": top_emotion,
        "confidence": float(scores[top_emotion]),
        "scores": scores,
        "engine": f"HF Inference API ({TEXT_EMOTION_MODEL_ID})",
        "is_fallback": False,
        "matched_terms": [],
        "note": "",
    }


def _build_word_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for emotion, words in _EMOTION_LEXICON.items():
        for word in words:
            lookup[word] = emotion
    return lookup


_WORD_TO_EMOTION = _build_word_lookup()


def _predict_with_lexicon_nlp(text: str, reason: str) -> dict[str, Any]:
    """Deterministic NLP emotion scorer with phrase, negation, intensifier, and punctuation handling."""
    cleaned = text.strip()
    if not cleaned:
        scores = {emotion: (0.76 if emotion == "Neutral" else 0.04) for emotion in EMOTIONS}
        return {
            "emotion": "Neutral",
            "confidence": scores["Neutral"],
            "scores": _normalize_scores(scores),
            "engine": "Rule-Based NLP Lexicon (No transcript)",
            "is_fallback": True,
            "matched_terms": [],
            "note": "No transcript text was provided, so text emotion defaults to Neutral.",
        }

    lower = cleaned.lower()
    raw_scores = {emotion: 0.0 for emotion in EMOTIONS}
    matched_terms: list[str] = []

    # 1. Multi-word phrase matching
    for phrase, emotion, weight in _MULTIWORD_PHRASES:
        if phrase in lower:
            raw_scores[emotion] += weight
            matched_terms.append(f"{phrase} -> {emotion}")

    # 2. Token-level scoring with negation and intensifier window
    tokens = re.findall(r"[a-z']+", lower)
    for idx, token in enumerate(tokens):
        emotion = _WORD_TO_EMOTION.get(token)
        if not emotion:
            continue

        multiplier = 1.0
        negated = False
        window_start = max(0, idx - 3)
        for prev in tokens[window_start:idx]:
            if prev in _NEGATIONS:
                negated = True
            elif prev in _INTENSIFIERS:
                multiplier *= _INTENSIFIERS[prev]
            elif prev in _DIMINISHERS:
                multiplier *= _DIMINISHERS[prev]

        weight = (1.1 if emotion != "Neutral" else 0.45) * min(multiplier, 2.2)
        if negated and emotion != "Neutral":
            flipped = _NEGATION_FLIP[emotion]
            raw_scores[flipped] += weight * 0.9
            matched_terms.append(f"not {token} -> {flipped}")
        else:
            raw_scores[emotion] += weight
            matched_terms.append(f"{token} -> {emotion}")

    # 3. Punctuation arousal cues
    exclamations = cleaned.count("!")
    questions = cleaned.count("?")
    if exclamations > 0:
        if raw_scores["Angry"] > raw_scores["Happy"]:
            raw_scores["Angry"] += 0.35 * min(exclamations, 3)
        elif raw_scores["Fearful"] > raw_scores["Happy"]:
            raw_scores["Fearful"] += 0.30 * min(exclamations, 3)
        else:
            raw_scores["Happy"] += 0.35 * min(exclamations, 3)
    if questions >= 2:
        raw_scores["Fearful"] += 0.25

    # Ensure sensible baseline when few or no lexicon terms matched
    non_neutral_hits = sum(v for k, v in raw_scores.items() if k != "Neutral")
    if non_neutral_hits < 0.2:
        raw_scores["Neutral"] += 2.2
    else:
        raw_scores["Neutral"] += 0.25

    scores = _softmax({emotion: val * 1.15 for emotion, val in raw_scores.items()})
    top_emotion = max(scores, key=scores.get)

    return {
        "emotion": top_emotion,
        "confidence": float(scores[top_emotion]),
        "scores": scores,
        "engine": "Rule-Based NLP Lexicon (Compatibility Mode)",
        "is_fallback": True,
        "matched_terms": matched_terms[:12],
        "note": (
            f"Pretrained DistilRoBERTa NLP unavailable ({reason}). "
            "Scores were computed using deterministic lexicon, phrase, negation, "
            "intensifier, and punctuation analysis."
        ),
    }


def analyze_text_emotion(text: str) -> dict[str, Any]:
    
    cleaned = (text or "").strip()

    if not cleaned:
        return _predict_with_lexicon_nlp("", reason="empty transcript")

    # Detect strong Calm-related language before pretrained classification.
    calm_result = _predict_with_lexicon_nlp(
        cleaned, reason="strong calm-language match"
    )
    if (
        calm_result["emotion"] == "Calm"
        and len(calm_result["matched_terms"]) >= 2
    ):
        return calm_result

    tf_ok, tf_err = probe_transformers()

    if tf_ok:
        try:
            clf = _load_text_emotion_pipeline(TEXT_EMOTION_MODEL_ID)
            result = clf(cleaned[:1500])
            preds = (
                result[0]
                if isinstance(result, list)
                and result
                and isinstance(result[0], list)
                else result
            )
            scores = _map_model_predictions(preds)
            top_emotion = max(scores, key=scores.get)

            return {
                "emotion": top_emotion,
                "confidence": float(scores[top_emotion]),
                "scores": scores,
                "engine": f"Transformers DistilRoBERTa ({TEXT_EMOTION_MODEL_ID})",
                "is_fallback": False,
                "matched_terms": [],
                "note": "",
            }

        except Exception as exc:
            tf_err = f"DistilRoBERTa runtime error: {exc}"

    hf_token = get_hf_token()

    if hf_token:
        try:
            return _predict_with_hf_api(cleaned, hf_token)
        except Exception as api_exc:
            tf_err = f"{tf_err} | HF API error: {api_exc}"

    return _predict_with_lexicon_nlp(cleaned, reason=tf_err)


def get_text_stats(text: str) -> dict[str, Any]:
    """Compute basic readable NLP statistics for a journal transcript."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {"word_count": 0, "char_count": 0, "sentence_count": 0, "avg_word_length": 0.0}
    words = re.findall(r"\b[\w']+\b", cleaned)
    sentences = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    avg_len = (sum(len(w) for w in words) / len(words)) if words else 0.0
    return {
        "word_count": len(words),
        "char_count": len(cleaned),
        "sentence_count": max(1, len(sentences)),
        "avg_word_length": round(avg_len, 1),
    }
