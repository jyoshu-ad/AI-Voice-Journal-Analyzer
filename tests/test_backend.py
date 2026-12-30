"""Automated backend unit & integration tests for AI Voice Journal Analyzer.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import database
from config import EMOTIONS, TARGET_SAMPLE_RATE
from modules.analytics import (
    aggregate_emotion_distribution,
    aggregate_trend_counts,
    compute_summary_metrics,
    journals_to_dataframe,
)
from modules.audio_processing import (
    compute_mel_spectrogram,
    compute_waveform_preview,
    process_audio_file,
    save_audio_file,
    validate_audio_bytes,
)
from modules.emotion_detection import predict_audio_emotion
from modules.speech_to_text import transcribe_audio
from modules.text_analysis import analyze_text_emotion, get_text_stats


def _make_wav_bytes(tmp_dir: Path, freq_hz: float = 220.0, duration: float = 2.0, amp: float = 0.25) -> Path:
    t = np.linspace(0, duration, int(TARGET_SAMPLE_RATE * duration), endpoint=False)
    # Gently modulated speech-like harmonic tone
    env = 0.65 + 0.35 * np.sin(2 * np.pi * 2.5 * t)
    signal = amp * env * (
        0.6 * np.sin(2 * np.pi * freq_hz * t)
        + 0.3 * np.sin(2 * np.pi * freq_hz * 2.0 * t)
        + 0.1 * np.sin(2 * np.pi * freq_hz * 3.0 * t)
    )
    wav_path = tmp_dir / "sample.wav"
    sf.write(str(wav_path), signal.astype(np.float32), TARGET_SAMPLE_RATE)
    return wav_path


class TestAudioProcessing(unittest.TestCase):
    def test_validation_rejects_bad_inputs(self) -> None:
        ok, _ = validate_audio_bytes(b"", "empty.wav")
        self.assertFalse(ok)
        ok, _ = validate_audio_bytes(b"x" * 512, "notes.txt")
        self.assertFalse(ok)
        ok, _ = validate_audio_bytes(b"x" * 1024, "journal.mp3")
        self.assertTrue(ok)

    def test_process_save_and_visualizations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            wav_path = _make_wav_bytes(tmp_path)
            saved_name, saved_path = save_audio_file(wav_path.read_bytes(), "test.wav", uploads_dir=tmp_path)
            self.assertTrue(saved_path.exists())
            self.assertTrue(saved_name.endswith(".wav"))

            result = process_audio_file(saved_path)
            self.assertEqual(result["sample_rate"], TARGET_SAMPLE_RATE)
            self.assertGreater(result["features"]["duration_sec"], 1.0)
            self.assertIn("pitch_mean_hz", result["features"])
            self.assertEqual(len(result["features"]["mfcc_means"]), 13)

            times, amps = compute_waveform_preview(result["waveform"], result["sample_rate"])
            self.assertGreater(len(times), 10)
            self.assertEqual(len(times), len(amps))

            mt, mf, mdb = compute_mel_spectrogram(result["waveform"], result["sample_rate"])
            self.assertEqual(mdb.shape, (len(mf), len(mt)))


class TestEmotionAndTextAnalysis(unittest.TestCase):
    def test_text_emotion_detects_distinct_sentiments(self) -> None:
        happy = analyze_text_emotion("I am so happy and excited! Today was an amazing and grateful day.")
        angry = analyze_text_emotion("I am furious and fed up! This rude argument made me so angry!")
        calm = analyze_text_emotion("I feel peaceful, calm, and deeply relaxed after meditation.")
        sad = analyze_text_emotion("I feel really sad, lonely, and disappointed tonight.")
        fear = analyze_text_emotion("I am anxious, worried, and overwhelmed about the deadline.")
        negated = analyze_text_emotion("I am not happy at all today.")

        self.assertEqual(happy["emotion"], "Happy")
        self.assertEqual(angry["emotion"], "Angry")
        self.assertEqual(calm["emotion"], "Calm")
        self.assertEqual(sad["emotion"], "Sad")
        self.assertEqual(fear["emotion"], "Fearful")
        self.assertNotEqual(negated["emotion"], "Happy")

        for res in (happy, angry, calm, sad, fear, negated):
            self.assertEqual(set(res["scores"].keys()), set(EMOTIONS))
            self.assertAlmostEqual(sum(res["scores"].values()), 1.0, delta=0.02)

    def test_text_stats(self) -> None:
        stats = get_text_stats("Hello world! I feel calm today.")
        self.assertEqual(stats["word_count"], 6)
        self.assertEqual(stats["sentence_count"], 2)

    def test_audio_emotion_deterministic_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _make_wav_bytes(Path(tmp), freq_hz=240.0, duration=2.0, amp=0.35)
            proc = process_audio_file(wav_path)
            r1 = predict_audio_emotion(wav_path, proc["waveform"], proc["sample_rate"], proc["features"])
            r2 = predict_audio_emotion(wav_path, proc["waveform"], proc["sample_rate"], proc["features"])
            self.assertIn(r1["emotion"], EMOTIONS)
            self.assertEqual(r1["scores"], r2["scores"])  # Deterministic, never random
            self.assertAlmostEqual(sum(r1["scores"].values()), 1.0, delta=0.02)

    def test_speech_to_text_returns_structured_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = _make_wav_bytes(Path(tmp))
            res = transcribe_audio(wav_path)
            self.assertIn("text", res)
            self.assertIn("success", res)
            self.assertIn("engine", res)
            self.assertIn("error", res)


class TestDatabaseAndAnalytics(unittest.TestCase):
    def test_full_crud_and_aggregations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "test_journal.db"
            uploads = tmp_path / "uploads"
            uploads.mkdir()

            wav_path = _make_wav_bytes(tmp_path)
            fname, _ = save_audio_file(wav_path.read_bytes(), "demo.wav", uploads_dir=uploads)

            database.init_db(db_path=db_path)
            self.assertEqual(database.get_journal_count(db_path=db_path), 0)

            jid = database.save_journal(
                audio_filename=fname,
                original_filename="demo.wav",
                duration_sec=2.0,
                transcript="Today was peaceful and happy!",
                audio_emotion="Happy",
                audio_confidence=0.72,
                text_emotion="Happy",
                text_confidence=0.81,
                audio_scores={e: (0.72 if e == "Happy" else 0.0467) for e in EMOTIONS},
                text_scores={e: (0.81 if e == "Happy" else 0.0317) for e in EMOTIONS},
                audio_features={"duration_sec": 2.0, "rms_mean": 0.12},
                analysis_mode="Test Engine",
                notes="Morning check-in",
                db_path=db_path,
            )
            self.assertGreater(jid, 0)
            self.assertEqual(database.get_journal_count(db_path=db_path), 1)

            # Update transcript
            updated = database.update_journal_transcript(
                jid,
                transcript="Actually I feel calm now.",
                text_emotion="Calm",
                text_confidence=0.75,
                confidence_score=0.735,
                text_scores={e: (0.75 if e == "Calm" else 0.0417) for e in EMOTIONS},
                audio_features={"duration_sec": 2.0},
                db_path=db_path,
            )
            self.assertTrue(updated)
            row = database.get_journal_by_id(jid, db_path=db_path)
            self.assertEqual(row["text_emotion"], "Calm")
            self.assertEqual(row["transcript"], "Actually I feel calm now.")

            # Analytics aggregations
            df = journals_to_dataframe(database.get_all_journals(db_path=db_path))
            metrics = compute_summary_metrics(df, emotion_col="audio_emotion")
            self.assertEqual(metrics["total"], 1)
            self.assertEqual(metrics["dominant_emotion"], "Happy")

            dist = aggregate_emotion_distribution(df, emotion_col="audio_emotion")
            self.assertEqual(int(dist["count"].sum()), 1)

            for period in ("daily", "weekly", "monthly"):
                trend = aggregate_trend_counts(df, period=period, emotion_col="audio_emotion")
                self.assertEqual(int(trend["count"].sum()), 1)

            # Delete record + audio file
            self.assertTrue(
                database.delete_journal(jid, delete_audio_file=True, db_path=db_path, uploads_dir=uploads)
            )
            self.assertFalse((uploads / fname).exists())
            self.assertEqual(database.get_journal_count(db_path=db_path), 0)

            # Settings key/value
            database.set_setting("sample_key", "sample_val", db_path=db_path)
            self.assertEqual(database.get_setting("sample_key", db_path=db_path), "sample_val")


if __name__ == "__main__":
    unittest.main()
