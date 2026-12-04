#!/usr/bin/env python3
"""
CLI Script for M4.5 Automatic Speaker Role Classification.

Leverages the on-premises vLLM Qwen2.5-14B-Instruct model (port 7093) to classify
speakers in M4 speaker-wise diarized transcripts into business roles:
- RM (Relationship Manager)
- CUSTOMER
- UNKNOWN

Outputs:
- Role-enriched JSON saved to output/diarized_transcripts/ai_role_classification/<recording_id>.json
- Companion readable TXT saved to output/diarized_transcripts/ai_role_classification/<recording_id>.txt
- Optional evaluation report against verified ground-truth speaker roles.

Usage Examples:
    # Classify a single speaker-wise transcript
    python scripts/classify_speaker_roles.py --input output/speaker_wise_bodhan/HDFC_FULL_500S_SPEAKER_WISE_20261116.json

    # Classify with ground truth evaluation
    python scripts/classify_speaker_roles.py --input output/speaker_wise_bodhan/HDFC_FULL_500S_SPEAKER_WISE_20261116.json --ground-truth output/diarized_transcripts/speaker_role_mappings.json

    # Batch process all transcripts in a directory
    python scripts/classify_speaker_roles.py --input-dir output/speaker_wise_bodhan/

    # Allow overwriting existing outputs
    python scripts/classify_speaker_roles.py --input path/to/transcript.json --overwrite
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.classification.evaluator import RoleEvaluator
from app.classification.llm_client import QwenLLMClient
from app.classification.role_classifier import (
    OutputAlreadyExistsError,
    RoleClassificationError,
    RoleClassifier,
)
from app.classification.role_schema import RoleEnrichedTranscript
from app.core.config import Settings, get_settings


def setup_logging(verbose: bool = False) -> None:
    """Configure console logging format and severity."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="M4.5 Speaker Role Classification CLI (Qwen 2.5 on-prem API)."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to single speaker-wise JSON file or directory of JSON files",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory containing speaker-wise JSON files for batch processing",
    )
    parser.add_argument(
        "--recording-id",
        type=str,
        default=None,
        help="Optional override for recording_id used in outputs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (defaults to output/diarized_transcripts/ai_role_classification)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model identifier (defaults to config LLM_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="LLM API request timeout in seconds (defaults to config LLM_TIMEOUT)",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Optional path to ground-truth JSON file (e.g. speaker_role_mappings.json) for evaluation",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing role-enriched JSON and TXT outputs (default: False)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable detailed debug logging",
    )
    return parser.parse_args()


def process_single_file(
    classifier: RoleClassifier,
    input_path: Path,
    recording_id_override: Optional[str],
    output_dir: Path,
    ground_truth_path: Optional[Path],
    overwrite: bool,
) -> bool:
    """Classify a single speaker-wise JSON file."""
    print(f"\n{'=' * 65}")
    print(f"Processing Transcript: {input_path.name}")
    print(f"{'=' * 65}")

    try:
        t0 = time.perf_counter()
        enriched, json_out, txt_out = classifier.classify_file(
            input_json_path=input_path,
            recording_id_override=recording_id_override,
            output_dir=output_dir,
            overwrite=overwrite,
        )
        elapsed = time.perf_counter() - t0
        m, s = divmod(elapsed, 60)
        time_fmt = f"{elapsed:.2f}s ({int(m)}min {s:04.1f}s)" if m > 0 else f"{elapsed:.2f}s"
    except OutputAlreadyExistsError as e:
        print(f"[REFUSED] {e}")
        return False
    except Exception as e:
        print(f"[ERROR] Classification failed for {input_path.name}: {e}")
        return False

    print(f"\n[SUCCESS] Role Classification Complete:")
    print(f"  Recording ID:        {enriched.recording_id}")
    print(f"  Elapsed Time:        {time_fmt}")
    print(f"  Classification Model:{enriched.classification_model}")
    print(f"  Requires Review:     {'YES' if enriched.requires_manual_review else 'NO'}")
    if enriched.review_reasons:
        print(f"  Review Reasons:      {'; '.join(enriched.review_reasons)}")
    print(f"  JSON Output:         {json_out}")
    print(f"  TXT Output:          {txt_out}")

    print("\nSpeaker Assignments:")
    for sr in enriched.speaker_roles:
        rev_tag = " [FLAGGED FOR REVIEW]" if sr.requires_manual_review else ""
        print(f"  - {sr.speaker_id}: {sr.role} (Confidence: {sr.confidence_level}){rev_tag}")
        print(f"    Reasoning: {sr.reasoning}")

    # Optional Ground Truth Evaluation
    if ground_truth_path:
        print("\n" + "-" * 50)
        gt_mapping = RoleEvaluator.load_ground_truth_for_recording(
            ground_truth_path=ground_truth_path,
            recording_id=enriched.recording_id,
            source_file=enriched.source_file,
        )
        if gt_mapping:
            eval_res = RoleEvaluator.evaluate(
                predictions=enriched.speaker_roles,
                ground_truth=gt_mapping,
                recording_id=enriched.recording_id,
            )
            report = RoleEvaluator.format_report(eval_res)
            print("\n" + report)
        else:
            print(f"[NOTICE] No ground truth entry found for {enriched.recording_id}. Accuracy cannot be computed.")

    return True


def main() -> int:
    """Main CLI entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    settings = get_settings()

    # Determine input files
    target_inputs: List[Path] = []
    if args.input_dir:
        dir_p = Path(args.input_dir).resolve()
        if not dir_p.exists() or not dir_p.is_dir():
            print(f"[ERROR] --input-dir does not exist or is not a directory: {dir_p}")
            return 1
        target_inputs = sorted(list(dir_p.glob("*.json")))
    elif args.input:
        in_p = Path(args.input).resolve()
        if not in_p.exists():
            print(f"[ERROR] --input does not exist: {in_p}")
            return 1
        if in_p.is_dir():
            target_inputs = sorted(list(in_p.glob("*.json")))
        else:
            target_inputs = [in_p]
    else:
        print("[ERROR] Please specify either --input <file_or_dir> or --input-dir <dir>")
        return 1

    if not target_inputs:
        print("[WARNING] No JSON transcript files found to process.")
        return 0

    # Determine output directory
    output_dir = Path(args.output_dir).resolve() if args.output_dir else getattr(settings, "ai_role_classification_dir", settings.role_enriched_transcripts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize client & classifier
    llm_client = QwenLLMClient(
        base_url=settings.LLM_API_BASE_URL,
        model=args.model or settings.LLM_MODEL,
        timeout=args.timeout or settings.LLM_TIMEOUT,
        settings=settings,
    )

    classifier = RoleClassifier(
        llm_client=llm_client,
        output_dir=output_dir,
        settings=settings,
    )

    gt_path = Path(args.ground_truth).resolve() if args.ground_truth else None
    if gt_path and not gt_path.exists():
        print(f"[WARNING] Ground-truth file not found: {gt_path}")
        gt_path = None

    print(f"M4.5 Speaker Role Classification")
    print(f"Target files: {len(target_inputs)}")
    print(f"Output directory: {output_dir}")
    print(f"Model: {llm_client.model} ({llm_client.base_url})")
    print(f"Overwrite: {args.overwrite}")

    successes = 0
    for idx, f_path in enumerate(target_inputs, 1):
        rec_id = args.recording_id if len(target_inputs) == 1 else None
        ok = process_single_file(
            classifier=classifier,
            input_path=f_path,
            recording_id_override=rec_id,
            output_dir=output_dir,
            ground_truth_path=gt_path,
            overwrite=args.overwrite,
        )
        if ok:
            successes += 1

    print(f"\n{'=' * 65}")
    print(f"Batch Processing Finished: {successes}/{len(target_inputs)} successful.")
    print(f"{'=' * 65}")

    return 0 if successes == len(target_inputs) else 1


if __name__ == "__main__":
    sys.exit(main())
