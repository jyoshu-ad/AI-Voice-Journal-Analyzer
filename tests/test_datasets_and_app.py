"""Automated tests for datasets, ML SER pipeline, noise reduction, and all Streamlit pages.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from config import BASE_DIR, EMOTIONS, TARGET_SAMPLE_RATE
from modules.audio_processing import preprocess_audio, reduce_noise
from modules.dataset_loader import (
    get_label_mapping_dataframe,
    parse_crema_d_filename,
    parse_ravdess_filename,
    parse_tess_filename,
    scan_datasets,
)
from modules.emotion_detection import predict_audio_emotion
from modules.feature_extraction import extract_ml_features, get_feature_names
from modules.model_evaluation import load_evaluation_metrics, load_saved_ser_model
from modules.model_training import train_ser_model
from modules.text_analysis import analyze_text_emotion


def _write_tone_wav(path: Path, freq: float, duration: float = 1.0, amp: float = 0.25, noise: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(freq * 100))
    t = np.linspace(0, duration, int(TARGET_SAMPLE_RATE * duration), endpoint=False)
    sig = amp * (0.65 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2.0 * t))
    if noise > 0:
        sig = sig + noise * rng.standard_normal(len(t))
    sf.write(str(path), sig.astype(np.float32), TARGET_SAMPLE_RATE)


class TestSyntaxAndImports(unittest.TestCase):
    def test_all_project_python_files_compile(self) -> None:
        targets = []
        for root_py in BASE_DIR.glob("*.py"):
            targets.append(root_py)
        for folder in ("modules", "pages", "tests"):
            sub = BASE_DIR / folder
            if sub.exists():
                targets.extend(sub.rglob("*.py"))

        self.assertGreater(len(targets), 10)
        for py_file in targets:
            with self.subTest(file=str(py_file.relative_to(BASE_DIR))):
                py_compile.compile(str(py_file), doraise=True)


class TestDatasetIntegration(unittest.TestCase):
    def test_filename_parsers_preserve_raw_labels_and_speakers(self) -> None:
        r = parse_ravdess_filename(Path("Actor_12/03-01-05-02-01-01-12.wav"))
        self.assertIsNotNone(r)
        self.assertEqual(r["dataset"], "RAVDESS")
        self.assertEqual(r["raw_label"], "angry")
        self.assertEqual(r["emotion"], "Angry")
        self.assertEqual(r["speaker_id"], "RAVDESS_12")
        self.assertEqual(r["vocal_channel"], "speech")

        r_surp = parse_ravdess_filename(Path("Actor_03/03-01-08-01-01-02-03.wav"))
        self.assertEqual(r_surp["emotion"], "Surprised")

        c = parse_crema_d_filename(Path("1001_DFA_ANG_HI.wav"))
        self.assertIsNotNone(c)
        self.assertEqual(c["dataset"], "CREMA-D")
        self.assertEqual(c["raw_label"], "ANG")
        self.assertEqual(c["emotion"], "Angry")
        self.assertEqual(c["speaker_id"], "CREMA_1001")
        self.assertEqual(c["intensity"], "high")

        t = parse_tess_filename(Path("YAF_pleasant_surprised/YAF_back_ps.wav"))
        self.assertIsNotNone(t)
        self.assertEqual(t["dataset"], "TESS")
        self.assertEqual(t["raw_label"], "ps")
        self.assertEqual(t["emotion"], "Surprised")
        self.assertEqual(t["speaker_id"], "TESS_YAF")

        t2 = parse_tess_filename(Path("OAF_happy/OAF_dog_happy.wav"))
        self.assertEqual(t2["emotion"], "Happy")
        self.assertEqual(t2["speaker_id"], "TESS_OAF")

        self.assertIsNone(parse_ravdess_filename(Path("bad_name.wav")))
        self.assertIsNone(parse_crema_d_filename(Path("bad_name.wav")))
        self.assertIsNone(parse_tess_filename(Path("random_clip.wav")))

    def test_label_mapping_table(self) -> None:
        df = get_label_mapping_dataframe()
        self.assertEqual(set(df["Dataset"].unique()), {"RAVDESS", "CREMA-D", "TESS"})
        self.assertTrue(set(df["Unified Emotion"].unique()).issubset(set(EMOTIONS)))

    def test_scanner_detects_missing_corrupt_duplicates_and_unsupported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rav = root / "RAVDESS"
            crema = root / "CREMA-D"
            tess = root / "TESS"
            rav.mkdir()
            crema.mkdir()
            # Intentionally leave TESS missing

            good_1 = rav / "Actor_01" / "03-01-03-01-01-01-01.wav"
            good_2 = rav / "Actor_02" / "03-01-04-01-01-01-02.wav"
            dup = rav / "Actor_02" / "03-01-03-01-01-01-02.wav"
            corrupt = crema / "1001_DFA_ANG_XX.wav"
            unparsed = crema / "weird_file.wav"
            unsupported = crema / "sample.mp3"

            _write_tone_wav(good_1, 300.0)
            _write_tone_wav(good_2, 180.0)
            dup.write_bytes(good_1.read_bytes())  # exact duplicate content
            corrupt.parent.mkdir(parents=True, exist_ok=True)
            corrupt.write_bytes(b"NOT_A_VALID_WAV_HEADER")
            _write_tone_wav(unparsed, 220.0)
            unsupported.write_bytes(b"fake mp3 bytes")

            scan = scan_datasets(
                dataset_dirs={"RAVDESS": rav, "CREMA-D": crema, "TESS": tess},
                validate_audio=True,
                check_duplicates=True,
            )
            self.assertEqual(scan["total_valid_files"], 2)
            self.assertIn("TESS", scan["missing_datasets"])
            self.assertEqual(len(scan["duplicate_files"]), 1)
            self.assertEqual(len(scan["invalid_files"]), 1)
            self.assertEqual(len(scan["unparsed_files"]), 1)
            self.assertEqual(len(scan["unsupported_files"]), 1)


class TestFeaturesTrainingAndNoiseReduction(unittest.TestCase):
    def test_noise_reduction_and_ml_features(self) -> None:
        rng = np.random.default_rng(7)
        t = np.linspace(0, 1.0, TARGET_SAMPLE_RATE, endpoint=False)
        noisy = (0.3 * np.sin(2 * np.pi * 240 * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)

        denoised = reduce_noise(noisy, TARGET_SAMPLE_RATE)
        self.assertEqual(denoised.shape, noisy.shape)
        self.assertTrue(np.all(np.isfinite(denoised)))

        clean = preprocess_audio(noisy, TARGET_SAMPLE_RATE, apply_noise_reduction=True)
        feat = extract_ml_features(clean, TARGET_SAMPLE_RATE)
        self.assertEqual(len(feat), len(get_feature_names()))
        self.assertTrue(np.all(np.isfinite(feat)))

    def test_end_to_end_speaker_independent_training_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rav = root / "RAVDESS"
            crema = root / "CREMA-D"
            tess = root / "TESS"
            rav.mkdir()
            crema.mkdir()
            tess.mkdir()

            # Create 6 distinct actors (speaker-independent GroupShuffleSplit requires >= 5)
            # 2 classes: Happy (03) higher pitch, Sad (04) lower pitch
            for actor_num in range(1, 7):
                actor_str = f"{actor_num:02d}"
                _write_tone_wav(
                    rav / f"Actor_{actor_str}" / f"03-01-03-01-01-01-{actor_str}.wav",
                    freq=360.0 + actor_num * 5,
                    duration=1.0,
                    amp=0.35,
                )
                _write_tone_wav(
                    rav / f"Actor_{actor_str}" / f"03-01-04-01-01-01-{actor_str}.wav",
                    freq=140.0 + actor_num * 3,
                    duration=1.0,
                    amp=0.15,
                )

            model_path = root / "saved_model" / "ser_model.joblib"
            metrics_path = root / "saved_model" / "evaluation_metrics.json"

            metrics = train_ser_model(
                dataset_dirs={"RAVDESS": rav, "CREMA-D": crema, "TESS": tess},
                model_choice="softmax",
                model_output_path=model_path,
                metrics_output_path=metrics_path,
            )

            self.assertTrue(model_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertIn("GroupShuffleSplit", metrics["split_strategy"])
            loaded_metrics = load_evaluation_metrics(metrics_path)
            self.assertEqual(loaded_metrics["test_metrics"]["sample_count"], metrics["test_metrics"]["sample_count"])
            self.assertIsNotNone(load_saved_ser_model(model_path))

            # Verify trained model integrates directly into predict_audio_emotion
            probe_wav = root / "probe_happy.wav"
            _write_tone_wav(probe_wav, freq=370.0, duration=1.0, amp=0.35)
            pred = predict_audio_emotion(probe_wav, model_path=model_path)
            self.assertFalse(pred["is_fallback"])
            self.assertIn("Trained", pred["engine"])
            self.assertIn(pred["emotion"], EMOTIONS)
            self.assertAlmostEqual(sum(pred["scores"].values()), 1.0, delta=0.02)

    def test_surprised_text_emotion(self) -> None:
        res = analyze_text_emotion("Whoa! I am shocked and amazed! I can't believe this unexpected surprise!")
        self.assertEqual(res["emotion"], "Surprised")
        self.assertIn("Surprised", res["scores"])
        self.assertAlmostEqual(sum(res["scores"].values()), 1.0, delta=0.02)


class TestStreamlitAppPages(unittest.TestCase):
    def test_all_pages_render_without_exception(self) -> None:
        page_files = [
            "pages/1_Home.py",
            "pages/2_Voice_Journal.py",
            "pages/3_Upload_Audio.py",
            "pages/9_Speech_to_Text.py",
            "pages/3_Emotion_Analysis.py",
            "pages/5_Journal_History.py",
            "pages/10_Daily_Trends.py",
            "pages/11_Weekly_Trends.py",
            "pages/12_Monthly_Trends.py",
            "pages/4_Emotion_Trends.py",
            "pages/7_Dataset_Management.py",
            "pages/8_Model_Performance.py",
            "pages/6_Settings.py",
        ]
        for rel in page_files:
            with self.subTest(page=rel):
                at = AppTest.from_file(str(BASE_DIR / rel), default_timeout=30)
                at.run()
                self.assertEqual(
                    len(at.exception),
                    0,
                    f"Page {rel} raised exceptions: {[str(e.value) for e in at.exception]}",
                )

    def test_main_entrypoint_loads_cleanly(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(
            len(at.exception),
            0,
            f"app.py raised exceptions: {[str(e.value) for e in at.exception]}",
        )


class TestGracefulSklearnFallback(unittest.TestCase):
    def test_numpy_evaluation_fallback_matches_metrics_shape(self) -> None:
        from modules.model_evaluation import _evaluate_with_numpy_fallback, evaluate_predictions

        y_true = np.array(["Happy", "Sad", "Happy", "Angry", "Neutral"])
        y_pred = np.array(["Happy", "Sad", "Angry", "Angry", "Neutral"])
        labels = ["Angry", "Happy", "Neutral", "Sad"]

        sk_res = evaluate_predictions(y_true, y_pred, labels)
        np_res = _evaluate_with_numpy_fallback(y_true, y_pred, labels)
        self.assertEqual(sk_res["accuracy"], np_res["accuracy"])
        self.assertEqual(sk_res["precision_macro"], np_res["precision_macro"])
        self.assertEqual(sk_res["recall_macro"], np_res["recall_macro"])
        self.assertEqual(sk_res["f1_macro"], np_res["f1_macro"])
        self.assertEqual(sk_res["confusion_matrix"], np_res["confusion_matrix"])
        self.assertEqual(sk_res["per_class"], np_res["per_class"])

    def test_dashboard_does_not_crash_when_sklearn_blocked(self) -> None:
        import builtins
        from unittest.mock import patch

        from modules import ai_runtime, model_evaluation

        real_import = builtins.__import__

        def blocked_sklearn_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "sklearn" or name.startswith("sklearn."):
                raise ImportError(
                    "DLL load failed while importing _argkmin: An Application Control policy has blocked this file."
                )
            return real_import(name, globals, locals, fromlist, level)

        model_evaluation.probe_model_evaluation.cache_clear()
        ai_runtime.probe_sklearn.cache_clear()
        try:
            with patch("builtins.__import__", side_effect=blocked_sklearn_import):
                diag = ai_runtime.get_system_diagnostics()
                self.assertFalse(diag["eval_ok"])
                self.assertFalse(diag["sklearn_ok"])
                self.assertTrue(diag["app_control_blocked"])
                self.assertIn("_argkmin", diag["eval_msg"])

                for rel in ("pages/1_Home.py", "pages/8_Model_Performance.py", "pages/6_Settings.py"):
                    with self.subTest(page=rel):
                        at = AppTest.from_file(str(BASE_DIR / rel), default_timeout=30)
                        at.run()
                        self.assertEqual(
                            len(at.exception),
                            0,
                            f"{rel} crashed when sklearn was blocked: {[str(e.value) for e in at.exception]}",
                        )
                        warnings = [w.value for w in at.warning]
                        self.assertTrue(
                            any("unavailable" in w.lower() or "blocked" in w.lower() for w in warnings),
                            f"{rel} did not show a clear warning when sklearn was blocked.",
                        )
        finally:
            model_evaluation.probe_model_evaluation.cache_clear()
            ai_runtime.probe_sklearn.cache_clear()


if __name__ == "__main__":
    unittest.main()
