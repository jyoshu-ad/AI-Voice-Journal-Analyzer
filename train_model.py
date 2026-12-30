"""Command-line trainer for the Speech Emotion Recognition (SER) model.

Usage:
    python train_model.py
    python train_model.py --model svm --no-song --noise-reduction
"""

from __future__ import annotations

import argparse
import sys

from modules.model_training import MODEL_CHOICES, train_ser_model


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train SER model on extracted RAVDESS, CREMA-D, and TESS WAV datasets."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_CHOICES.keys()),
        default="auto",
        help="Classifier family to train (default: auto selects best validation macro F1).",
    )
    parser.add_argument(
        "--no-song",
        action="store_true",
        help="Exclude RAVDESS song recordings and use speech-only files.",
    )
    parser.add_argument(
        "--noise-reduction",
        action="store_true",
        help="Apply gentle spectral noise reduction before feature extraction.",
    )
    parser.add_argument(
        "--exclude-sample-only",
        action="store_true",
        help="Exclude datasets with fewer than 50 files or 5 speakers (e.g., sample-only CREMA-D).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap on samples per emotion class for faster experiments.",
    )
    args = parser.parse_args()

    def _progress(pct: float, msg: str) -> None:
        print(f"[{pct * 100:5.1f}%] {msg}")

    try:
        metrics = train_ser_model(
            model_choice=args.model,
            include_song=not args.no_song,
            exclude_sample_only=args.exclude_sample_only,
            apply_noise_reduction=args.noise_reduction,
            max_samples_per_class=args.max_per_class,
            progress_callback=_progress,
        )
    except Exception as exc:
        print(f"\nTraining aborted: {exc}", file=sys.stderr)
        return 1

    tm = metrics["test_metrics"]
    print("\n=== Training Complete ===")
    print(f"Selected Model : {metrics['model_name']}")
    print(f"Split Strategy : {metrics['split_strategy']}")
    print(f"Speaker Overlap: {metrics.get('speaker_overlap_count', 'N/A')} (0 = no speaker leakage)")
    print(f"Datasets Used  : {metrics['datasets_used']}")
    print(f"Splits         : {metrics['split_counts']}")
    print(f"Test Accuracy  : {tm['accuracy'] * 100:.2f}%")
    print(f"Test Precision : {tm['precision_macro'] * 100:.2f}% (macro)")
    print(f"Test Recall    : {tm['recall_macro'] * 100:.2f}% (macro)")
    print(f"Test F1-Score  : {tm['f1_macro'] * 100:.2f}% (macro)")
    print(f"Saved Model    : {metrics['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
