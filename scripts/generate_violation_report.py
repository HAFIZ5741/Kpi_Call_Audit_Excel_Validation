"""
CLI Script to Generate / Update Consolidated Excel Violation Report.

Extracts confirmed KPI violations from M5 validation results and compiles them
into a single, professionally styled Excel report:
output/reports/Call_Audit_Report.xlsx

Usage Examples:
    # Process all M5 validation results in default results directory
    python scripts/generate_violation_report.py

    # Process a single M5 validation result JSON
    python scripts/generate_violation_report.py --input output/kpi_validation_m5/results/KPI_testing2_m5_validation.json

    # Custom output destination
    python scripts/generate_violation_report.py --output output/reports/Custom_Audit_Report.xlsx

    # Include findings flagged for manual review by H2 gate
    python scripts/generate_violation_report.py --include-pending-review
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.kpi_validation.schema import M5ValidationResult
from app.reporting.excel_reporter import ExcelViolationReporter

logger = logging.getLogger("call_audit.cli.generate_violation_report")


def parse_args(args: Optional[list] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    settings = get_settings()
    default_input_dir = settings.output_dir / "kpi_validation_m5" / "results"
    default_output_file = settings.reports_dir / "Call_Audit_Report.xlsx"

    parser = argparse.ArgumentParser(
        description="Generate consolidated Excel violation report from M5 KPI validation results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default=str(default_input_dir),
        help="Path to single M5 validation JSON file or directory containing validation result files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=str(default_output_file),
        help="Path for destination Excel workbook (.xlsx).",
    )
    parser.add_argument(
        "--include-pending-review",
        action="store_true",
        default=True,
        help="All confirmed violations are now included by default; this flag is maintained for compatibility.",
    )
    parser.add_argument(
        "--exclude-pending-review",
        action="store_true",
        default=False,
        help="Exclude confirmed violations that are pending manual review by H2 quality gate.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable detailed debug logging.",
    )
    return parser.parse_args(args)


def main(cli_args: Optional[list] = None) -> int:
    """Main CLI execution flow."""
    args = parse_args(cli_args)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    if not input_path.exists():
        print(f"[ERROR] Specified input path does not exist: {input_path}", file=sys.stderr)
        return 1

    # Discover JSON result files
    json_files: List[Path] = []
    if input_path.is_file():
        if input_path.suffix.lower() == ".json":
            json_files = [input_path]
        else:
            print(f"[ERROR] Input file is not a JSON file: {input_path}", file=sys.stderr)
            return 1
    elif input_path.is_dir():
        all_jsons = sorted(list(input_path.glob("*.json")))
        # Filter for M5 validation files
        json_files = [
            f for f in all_jsons
            if f.name.endswith("_validation.json") or "m5" in f.name.lower()
        ]

    if not json_files:
        print(f"[WARNING] No M5 validation JSON files found in: {input_path}")
        return 0

    print("=" * 65)
    print("CONSOLIDATED EXCEL VIOLATION REPORT GENERATOR")
    print("=" * 65)
    print(f"Input path:             {input_path}")
    print(f"Files to process:       {len(json_files)}")
    print(f"Output workbook:        {output_path}")
    print(f"Include pending review: {args.include_pending_review}")
    print("-" * 65)

    # Load results
    results: List[M5ValidationResult] = []
    for f in json_files:
        try:
            res = M5ValidationResult.from_json(f)
            results.append(res)
            logger.debug("Loaded %s (%s)", f.name, res.recording_id)
        except Exception as exc:
            print(f"[WARN] Skipping {f.name}: failed to parse M5 validation schema ({exc})")

    if not results:
        print("[ERROR] No valid M5 validation results could be parsed.", file=sys.stderr)
        return 1

    include_pending = not getattr(args, "exclude_pending_review", False)
    reporter = ExcelViolationReporter(
        output_path=output_path,
        include_pending_review=include_pending,
    )

    try:
        report_file = reporter.generate_report(results)
    except Exception as exc:
        print(f"[ERROR] Failed to generate Excel report: {exc}", file=sys.stderr)
        return 1

    # Read back row count for summary
    written_rows = reporter.read_existing_report(report_file)

    print(f"\nReport generated successfully!")
    print(f"Destination:  {report_file}")
    print(f"Total rows:    {len(written_rows)} audit report row(s)")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
