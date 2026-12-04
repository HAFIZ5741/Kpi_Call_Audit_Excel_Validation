#!/usr/bin/env python3
"""
CLI Script for Evaluating M4.5 LLM Speaker Role Classification Against Manual Ground Truth.

Evaluates predictions from Qwen 2.5 14B role-enriched transcripts against
manually verified speaker-wise ground-truth files (e.g. HDFC_FULL_500S_Speaker_manualveficationrole.json).

Usage Example:
    python scripts/evaluate_role_classification.py \
        --ground-truth output/speaker_wise_bodhan/HDFC_FULL_500S_Speaker_manualveficationrole.json \
        --prediction output/diarized_transcripts/ai_role_classification/HDFC_FULL_500S_SPEAKER_WISE_20261116.json
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.classification.manual_evaluator import ManualRoleEvaluator
from app.core.config import get_settings


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging level and format."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate M4.5 LLM speaker role classifications against manual ground truth."
    )
    parser.add_argument(
        "--ground-truth",
        "-g",
        type=str,
        required=True,
        help="Path to manually verified ground truth JSON (e.g. HDFC_FULL_500S_Speaker_manualveficationrole.json)",
    )
    parser.add_argument(
        "--prediction",
        "-p",
        type=str,
        required=True,
        help="Path to Qwen role-enriched JSON transcript to evaluate",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="output/diarized_transcripts/evaluation",
        help="Directory to save evaluation JSON and TXT reports (default: output/diarized_transcripts/evaluation)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable detailed debug logging",
    )
    return parser.parse_args()


def main() -> int:
    """Main CLI execution."""
    args = parse_args()
    setup_logging(args.verbose)

    gt_path = Path(args.ground_truth).resolve()
    if not gt_path.exists() or not gt_path.is_file():
        print(f"[ERROR] Ground truth file not found: {gt_path}")
        return 1

    pred_path = Path(args.prediction).resolve()
    if not pred_path.exists() or not pred_path.is_file():
        print(f"[ERROR] Prediction file not found: {pred_path}")
        return 1

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("M4.5 Speaker Role Classification Evaluation")
    print(f"Ground Truth: {gt_path.name}")
    print(f"Prediction:   {pred_path.name}")
    print(f"Output Dir:   {output_dir}")
    print("=" * 70)

    try:
        report = ManualRoleEvaluator.evaluate(
            ground_truth_path=gt_path,
            prediction_path=pred_path,
        )
        json_file, txt_file = ManualRoleEvaluator.save_reports(report, output_dir)
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        logging.exception("Evaluation failure details:")
        return 1

    # Output readable report
    print("\n" + ManualRoleEvaluator.format_text_report(report))
    print(f"\n[SUCCESS] Reports saved successfully:")
    print(f"  JSON: {json_file}")
    print(f"  TXT:  {txt_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
