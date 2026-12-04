#!/usr/bin/env python3
"""
CLI Script for M5 KPI Compliance Validation (Approach 1: Full Conversation).

Evaluates call recordings for four compliance risk areas:
1. Brokerage Reduction (brokerage_reduction)
2. Unauthorized Access (unauthorized_access)
3. Unauthorized Trading (unauthorized_trading)
4. Financial Misconduct (financial_misconduct)

Uses on-premises Qwen 2.5 14B vLLM service via single comprehensive request.

Usage Examples:
    # Validate single recording
    python scripts/validate_kpis_m5.py --input output/diarized_transcripts/ai_role_classification/HDFC_FULL_500S_SPEAKER_WISE_20261116.json

    # Preflight dry-run (check tokens and quality without LLM generation)
    python scripts/validate_kpis_m5.py --input output/diarized_transcripts/ai_role_classification/HDFC_FULL_500S_SPEAKER_WISE_20261116.json --dry-run

    # Batch process all transcripts in a directory and update consolidated Excel report
    python scripts/validate_kpis_m5.py --input output/diarized_transcripts/ai_role_classification/ --excel-report

    # Allow overwriting existing results
    python scripts/validate_kpis_m5.py --input output/diarized_transcripts/ai_role_classification/HDFC_FULL_500S_SPEAKER_WISE_20261116.json --overwrite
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

from app.kpi_validation.config import get_m5_config
from app.kpi_validation.schema import M5ValidationResult
from app.kpi_validation.validator import (
    FullConversationKPIValidator,
    OutputCollisionError,
)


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
        description="M5 KPI Compliance Validation CLI (Approach 1: Full Conversation)."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to single role-enriched JSON file or directory containing JSON files",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Override KPI model read timeout in seconds (default: KPI_LLM_TIMEOUT, 900 seconds)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Custom destination directory for validation result JSONs (default: output/kpi_validation_m5/results)",
    )
    parser.add_argument(
        "--recording-id",
        type=str,
        default=None,
        help="Optional recording ID filter or override",
    )
    parser.add_argument(
        "--allegation",
        type=str,
        default=None,
        help="Optional external complaint / allegation context (treated strictly as unverified context)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Execute preflight quality and token budgeting checks without dispatching LLM generation",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Explicitly allow overwriting existing M5 validation result files",
    )
    parser.add_argument(
        "--excel-report",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update consolidated Excel violation report (output/reports/Call_Audit_Report.xlsx)",
    )
    parser.add_argument(
        "--include-pending-review",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include confirmed violations that were flagged for manual review by H2 gate in Excel report",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Enable detailed debug logging",
    )
    return parser.parse_args()


def display_recording_summary(
    result: M5ValidationResult,
    input_file: Path,
    json_out: Path,
    elapsed_seconds: Optional[float] = None,
) -> None:
    """Print structured compliance audit summary table for a single recording."""
    meta = result.processing_metadata
    prompt_tok_str = str(meta.prompt_tokens) if meta.prompt_tokens is not None else "N/A"
    comp_tok_str = str(meta.completion_tokens) if meta.completion_tokens is not None else "N/A"
    total_tok_str = str(meta.total_tokens) if meta.total_tokens is not None else "N/A"
    latency_str = f"{meta.request_latency_seconds:.2f}s" if meta.request_latency_seconds else "N/A"
    util_str = f"{meta.total_context_utilization_percent:.2f}%" if meta.total_context_utilization_percent is not None else "N/A"

    print("\n" + "=" * 75)
    print("M5 FULL CONVERSATION KPI VALIDATION SUMMARY")
    print("=" * 75)
    print(f"Recording ID:         {result.recording_id}")
    print(f"Input file:           {input_file.name}")
    print(f"Duration:             {result.recording_duration_seconds:.2f}s")
    print(f"Segment count:        {result.input_quality.total_segments}")
    if elapsed_seconds is not None:
        m, s = divmod(elapsed_seconds, 60)
        time_fmt = f"{elapsed_seconds:.2f}s ({int(m)}min {s:04.1f}s)" if m > 0 else f"{elapsed_seconds:.2f}s"
        print(f"Elapsed time:         {time_fmt}")
    print(f"Prompt tokens:        {prompt_tok_str} ({meta.token_usage_source})")
    print(f"Completion tokens:    {comp_tok_str}")
    print(f"Total tokens:         {total_tok_str}")
    print(f"Latency:              {latency_str}")
    print(f"Context utilization:  {util_str} (Limit: {meta.context_limit})")
    print("-" * 75)

    for item in result.kpi_results:
        print(f"{item.kpi_name.replace('_', ' ').title()}: {item.verdict} (Conf: {item.confidence})")
    print("-" * 75)
    print(f"Manual review required: {'YES' if result.manual_review_required else 'NO'}")
    if result.review_reasons:
        print(f"Review reasons:       {'; '.join(result.review_reasons)}")
    if result.evidence_integrity_issues:
        print(f"Evidence integrity:   {len(result.evidence_integrity_issues)} issue(s) detected")
    print(f"Output path:          {json_out}")
    print("=" * 75)


def process_single_file(
    validator: FullConversationKPIValidator,
    file_path: Path,
    output_dir: Optional[Path],
    allegation_context: Optional[str],
    overwrite: bool,
    dry_run: bool,
) -> tuple[bool, Optional[M5ValidationResult]]:
    """Process and validate a single role-enriched transcript file."""
    print(f"\nProcessing Transcript: {file_path.name}")
    try:
        t0 = time.perf_counter()
        result, json_out = validator.validate_file(
            file_path=file_path,
            output_dir=output_dir,
            allegation_context=allegation_context,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        elapsed = time.perf_counter() - t0
    except OutputCollisionError as e:
        print(f"[REFUSED] {e}")
        return False, None
    except Exception as e:
        print(f"[ERROR] Validation failed for {file_path.name}: {e}")
        logging.exception("Validation error trace:")
        return False, None

    display_recording_summary(result, file_path, json_out, elapsed_seconds=elapsed)
    return True, result


def main() -> int:
    """Main CLI entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    config = get_m5_config()
    if args.timeout is not None:
        config = config.model_copy(update={"llm_timeout": args.timeout})
        if args.timeout <= 0:
            raise ValueError("--timeout must be greater than zero")

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"[ERROR] Input path does not exist: {input_path}")
        return 1

    target_files: List[Path] = []
    if input_path.is_file():
        target_files = [input_path]
    elif input_path.is_dir():
        all_jsons = sorted(list(input_path.glob("*.json")))
        # Exclude summary/evaluation files
        target_files = [
            f for f in all_jsons
            if not f.name.endswith("_evaluation.json") and "summary" not in f.name.lower()
        ]
        if args.recording_id:
            target_files = [f for f in target_files if args.recording_id in f.name]

    if not target_files:
        print(f"[WARNING] No eligible JSON transcript files found in: {input_path}")
        return 0

    dest_dir = Path(args.output_dir).resolve() if args.output_dir else config.results_dir
    dest_dir.mkdir(parents=True, exist_ok=True)

    validator = FullConversationKPIValidator(config=config)

    print("=" * 75)
    print("M5 KPI COMPLIANCE VALIDATOR (APPROACH 1: FULL CONVERSATION)")
    print(f"Target files: {len(target_files)}")
    print(f"Output directory: {dest_dir}")
    print(f"Model: {config.llm_model} ({config.llm_base_url})")
    print(f"Context budget: Prompt < {config.max_prompt_budget} / {config.context_limit} tokens")
    print(f"Dry-run mode: {args.dry_run}")
    print(f"Overwrite allowed: {args.overwrite}")
    print(f"Excel report: {args.excel_report}")
    print("=" * 75)

    success_count = 0
    if args.excel_report and not args.dry_run:
        from app.reporting.excel_reporter import ExcelViolationReporter
        reporter = ExcelViolationReporter(include_pending_review=args.include_pending_review)
    else:
        reporter = None
    for idx, f in enumerate(target_files, 1):
        ok, res = process_single_file(
            validator=validator,
            file_path=f,
            output_dir=dest_dir,
            allegation_context=args.allegation,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        if not ok or res is None:
            continue
        if res.processing_metadata.request_status == "SUCCESS":
            if reporter is not None:
                try:
                    report_path = reporter.generate_report(res)
                    print(f"Updated consolidated Excel report: {report_path}")
                except Exception as exc:
                    print(f"[ERROR] KPI result saved, but Excel update failed: {exc}. "
                          "Close the workbook if open and use generate_violation_report.py with the saved JSON.")
                    continue
        elif not args.dry_run:
            continue
        success_count += 1

    print(f"\nExecution finished: {success_count}/{len(target_files)} successful.")
    return 0 if success_count == len(target_files) else 1


if __name__ == "__main__":
    sys.exit(main())
