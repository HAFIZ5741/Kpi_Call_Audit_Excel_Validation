"""Generate individual and consolidated workbooks from final M5 findings."""
import json
import logging
from datetime import datetime
from pathlib import Path
from uuid import UUID
from typing import Any, Dict, List, Optional, Union

from filelock import FileLock
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from app.reporting.assessment import assess, workflow_review
from app.core.config import Settings, get_settings
from app.kpi_validation.schema import KPIEvidenceItem, M5ValidationResult

logger = logging.getLogger("call_audit.reporting.excel")

SHEET_NAME: str = "Call_Audit_Report"

EXCEL_COLUMNS: List[str] = [
    "Recording ID",
    "Call Assessment",
    "Confirmed Count",
    "Insufficient Count",
    "KPI Results",
    "Audit Date",
    "Duration",
    "Violated KPI",
    "AI Verdict",
    "Confidence",
    "Justification",
    "Evidence Found",
    "Evidence Timestamp",
    "Speaker",
    "Evidence Quote",
    "Manual Review Status",
    "Review Warnings",
]

KPI_DISPLAY_NAMES: Dict[str, str] = {
    "brokerage_reduction": "Brokerage Reduction",
    "unauthorized_access": "Unauthorized Access",
    "unauthorized_trading": "Unauthorized Trading",
    "financial_misconduct": "Financial Misconduct",
    "insider_trading": "Insider Trading",
    "insurance_misselling": "Insurance Misselling",
}

# Styling definitions
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")  # Navy Blue
HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
DATA_FONT = Font(name="Calibri", size=10, color="000000")
VERDICT_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")  # Soft light red/peach
VERDICT_FONT = Font(name="Calibri", size=10, bold=True, color="C00000")  # Dark red

# Review status styles
REVIEW_REQUIRED_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")  # Soft amber/yellow
REVIEW_REQUIRED_FONT = Font(name="Calibri", size=10, bold=True, color="B25900")  # Dark amber
NOT_REQUIRED_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")  # Soft green
NOT_REQUIRED_FONT = Font(name="Calibri", size=10, bold=True, color="375623")  # Dark green

# NO_VIOLATION row styles
NO_VIOLATION_ROW_FILL = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")  # Light green row
NO_VIOLATION_VERDICT_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")  # Green badge
NO_VIOLATION_VERDICT_FONT = Font(name="Calibri", size=10, bold=True, color="006100")  # Dark green text
NO_VIOLATION_KPI_FONT = Font(name="Calibri", size=10, bold=True, color="006100")  # Dark green for "No violation detected"

THIN_BORDER_SIDE = Side(border_style="thin", color="D9D9D9")
CELL_BORDER = Border(
    left=THIN_BORDER_SIDE,
    right=THIN_BORDER_SIDE,
    top=THIN_BORDER_SIDE,
    bottom=THIN_BORDER_SIDE,
)

COLUMN_WIDTHS: Dict[str, int] = {
    "Recording ID": 28,
    "Call Assessment": 68,
    "KPI Results": 55,
    "Audit Date": 14,
    "Duration": 12,
    "Violated KPI": 25,
    "AI Verdict": 24,
    "Confidence": 14,
    "Justification": 50,
    "Evidence Found": 16,
    "Evidence Timestamp": 24,
    "Speaker": 16,
    "Evidence Quote": 55,
    "Manual Review Status": 24,
    "Review Warnings": 60,
}


def format_audit_date(timestamp_str: Optional[str]) -> str:
    """Format ISO timestamp or current date into standard DD-MM-YYYY."""
    if timestamp_str:
        try:
            # Handle ISO formats including Z and offset
            clean_ts = timestamp_str.replace("Z", "+00:00")
            dt = datetime.fromisoformat(clean_ts)
            return dt.strftime("%d-%m-%Y")
        except Exception:
            pass
    return datetime.now().strftime("%d-%m-%Y")


def format_duration(seconds: Optional[float]) -> str:
    """Format duration in seconds to MM:SS or HH:MM:SS."""
    if seconds is None or seconds < 0:
        return ""
    total_sec = max(0, int(round(seconds)))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_kpi_name(raw_name: str) -> str:
    """Map standardized KPI key to readable display name."""
    clean = raw_name.strip().lower()
    return KPI_DISPLAY_NAMES.get(clean, clean.replace("_", " ").title())


def format_evidence_timestamps(evidence_items: List[KPIEvidenceItem]) -> str:
    """Format speech turn timestamps for evidence items."""
    if not evidence_items:
        return ""
    ts_strings = []
    for ev in evidence_items:
        st = format_duration(ev.start_time)
        et = format_duration(ev.end_time)
        ts_strings.append(f"{st} - {et}")
    return "; ".join(ts_strings)


def format_evidence_speakers(evidence_items: List[KPIEvidenceItem]) -> str:
    """Format speaker role(s) from supporting evidence items."""
    if not evidence_items:
        return ""
    speakers: List[str] = []
    for ev in evidence_items:
        role = (ev.speaker_role or "").strip().upper()
        if role and role != "UNKNOWN":
            if role not in speakers:
                speakers.append(role)
        elif ev.speaker_id and ev.speaker_id not in speakers:
            speakers.append(ev.speaker_id)
    return ", ".join(speakers) if speakers else ""


def format_evidence_quotes(evidence_items: List[KPIEvidenceItem]) -> str:
    """Extract and format verbatim transcript excerpts from evidence items."""
    if not evidence_items:
        return ""
    quotes: List[str] = []
    for ev in evidence_items:
        q = (ev.exact_quote or ev.source_transcript_text or "").strip()
        if q and q not in quotes:
            quotes.append(f'"{q}"')
    return "\n".join(quotes)


def legacy_row(row):
    """A workbook-only row cannot establish completeness or final call counts."""
    row = dict(row)
    row.update({"Call Assessment": "INCOMPLETE \u2014 review required",
                "Manual Review Status": "REVIEW_REQUIRED",
                "Review Warnings": (str(row.get("Review Warnings", "")) + "\nSaved validation unavailable.").strip()})
    if row.get("AI Verdict") == "NO_VIOLATION":
        row.update({"AI Verdict": "INCOMPLETE", "Violated KPI": "", "Justification": ""})
    return row


class ExcelViolationReporter:
    """
    Orchestrates extraction, deduplication, and formatted generation of the
    consolidated Excel KPI violation report.
    """

    def __init__(
        self,
        output_path: Optional[Path] = None,
        settings: Optional[Settings] = None,
        include_pending_review: bool = True,
    ) -> None:
        """
        Initialize the reporter.

        Args:
            output_path: Destination path for consolidated Excel report.
                         Defaults to settings.reports_dir / 'Call_Audit_Report.xlsx'.
            settings: Project Settings instance.
            include_pending_review: If True, include confirmed violations even if H2 review gate
                                    flagged them for manual review (default: True, marking them as
                                    'REVIEW_REQUIRED' in the Manual Review Status column).
        """
        self.settings = settings or get_settings()
        self.output_path = (
            Path(output_path).resolve()
            if output_path
            else (self.settings.reports_dir / "Call_Audit_Report.xlsx").resolve()
        )
        self.include_pending_review = include_pending_review

    def extract_violation_rows(self, result: M5ValidationResult, *, upstream_review=None):
        complete = True
        if upstream_review is None:
            try:
                job_id = UUID(result.recording_id)
            except ValueError:
                job_id = None
            if job_id:
                metadata = self.settings.output_dir / "dashboard" / str(job_id) / "job.json"
                if metadata.is_file():
                    job = json.loads(metadata.read_text(encoding="utf-8"))
                    upstream_review = workflow_review(job, result)
                    complete = job.get("status") == "Complete"
        assessment = assess(result, upstream_review=upstream_review, complete=complete)
        review = assessment["manual_review_required"]
        verdicts = ", ".join(f"{format_kpi_name(k.kpi_name)} ({k.verdict})" for k in result.kpi_results)
        base = {
            "Recording ID": result.recording_id,
            "Audit Date": format_audit_date(result.validation_timestamp),
            "Duration": format_duration(result.recording_duration_seconds),
            "Call Assessment": assessment["assessment_summary"],
            "Confirmed Count": assessment["confirmed_violation_count"],
            "Insufficient Count": assessment["insufficient_evidence_count"],
            "KPI Results": verdicts,
            "Manual Review Status": "REVIEW_REQUIRED" if review else "NOT_REQUIRED",
            "Review Warnings": "\n".join(assessment["review_reasons"]),
        }
        rows = []
        for item in result.kpi_results:
            if item.verdict not in {"CONFIRMED_VIOLATION", "INSUFFICIENT_EVIDENCE"}:
                continue
            if review and not self.include_pending_review:
                continue
            verified = [ev for ev in item.evidence if ev.quote_verification_status.startswith("VERIFIED_")]
            rows.append({
                **base, "Violated KPI": format_kpi_name(item.kpi_name), "AI Verdict": item.verdict,
                "Confidence": item.confidence, "Justification": item.explanation,
                "Evidence Found": "Yes" if verified else "No",
                "Evidence Timestamp": format_evidence_timestamps(verified),
                "Evidence Quote": format_evidence_quotes(verified), "Speaker": format_evidence_speakers(verified),
            })
        return rows or [{
            **base, "Violated KPI": "", "AI Verdict": assessment["assessment_status"],
            "Justification": verdicts, "Evidence Found": "No" if not assessment["confirmed_violation_count"] else "",
        }]

    def read_existing_report(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Read all existing records from an existing Excel report.

        Args:
            file_path: Path to Excel workbook.

        Returns:
            List of row dicts matching EXCEL_COLUMNS.
        """
        if not file_path.is_file():
            return []

        try:
            wb = load_workbook(file_path, data_only=True)
            if SHEET_NAME not in wb.sheetnames:
                wb.close()
                raise ValueError(f"Expected worksheet {SHEET_NAME} missing in {file_path}")

            ws = wb[SHEET_NAME]
            existing_rows: List[Dict[str, Any]] = []

            # Map header columns
            header_map: Dict[int, str] = {}
            for col_idx in range(1, ws.max_column + 1):
                val = ws.cell(row=1, column=col_idx).value
                if val:
                    header_map[col_idx] = str(val).strip()

            for row_idx in range(2, ws.max_row + 1):
                row_dict: Dict[str, Any] = {}
                has_content = False
                for col_idx, col_name in header_map.items():
                    val = ws.cell(row=row_idx, column=col_idx).value
                    val_str = str(val).strip() if val is not None else ""
                    if val_str:
                        has_content = True
                    row_dict[col_name] = val if val is not None else ""

                if "Call Name" in row_dict:
                    row_dict["Recording ID"] = row_dict.get("Recording ID") or row_dict["Call Name"]
                if has_content and "Recording ID" in row_dict and str(row_dict["Recording ID"]).strip():
                    existing_rows.append(row_dict)

            wb.close()
            return existing_rows
        except Exception as exc:
            logger.warning("Could not read existing Excel report from %s: %s", file_path, exc)
            raise

    def project_historical_rows(self, rows):
        """Rebuild legacy summaries from stored validation when available."""
        legacy_ids = {r["Recording ID"] for r in rows if not r.get("Call Assessment")
                      or r.get("AI Verdict") == "INCOMPLETE"}
        if not legacy_ids:
            return rows
        from app.kpi_validation.config import get_m5_config

        replacements = {}
        for path in get_m5_config().results_dir.glob("*_validation.json"):
            try:
                saved = M5ValidationResult.from_json(path)
            except (OSError, ValueError):
                continue
            if saved.recording_id in legacy_ids:
                replacements[saved.recording_id] = self.extract_violation_rows(saved)
        retained = [r for r in rows if r["Recording ID"] not in replacements]
        for group in replacements.values():
            retained.extend(group)
        return retained

    def reconcile_rows(
        self,
        existing_rows: List[Dict[str, Any]],
        new_results: List[M5ValidationResult],
        upstream_review=None,
    ) -> List[Dict[str, Any]]:
        """
        Reconcile existing report rows with freshly evaluated results.

        Replace incoming recording IDs and retain other records.

        Args:
            existing_rows: Rows previously loaded from the Excel file.
            new_results: Newly processed M5 validation results.

        Returns:
            Reconciled consolidated list of row dictionaries.
        """
        incoming_recording_ids = {r.recording_id.strip() for r in new_results}

        # Keep existing rows for recordings that are NOT being updated in this run
        reconciled: List[Dict[str, Any]] = [
            row
            for row in existing_rows
            if str(row.get("Recording ID", "")).strip() not in incoming_recording_ids
        ]

        reconciled = self.project_historical_rows(reconciled)

        # Append new violation rows from the incoming results
        for res in new_results:
            violation_rows = self.extract_violation_rows(res, upstream_review=upstream_review)
            reconciled.extend(violation_rows)

        return reconciled

    def write_workbook(self, rows: List[Dict[str, Any]], target_path: Path) -> Path:
        """
        Format and write the consolidated Excel workbook with professional styling.

        Args:
            rows: List of row dictionaries matching EXCEL_COLUMNS.
            target_path: Destination .xlsx file path.

        Returns:
            Path to written workbook.
        """
        target_path.parent.mkdir(parents=True, exist_ok=True)

        wb = Workbook()
        ws = wb.active
        ws.title = SHEET_NAME
        ws.views.sheetView[0].showGridLines = True

        # Keep job IDs available for reconciliation while showing the uploaded names.
        call_names = {}
        for recording_id in {str(row.get("Recording ID", "")) for row in rows}:
            try:
                job_id = UUID(recording_id)
            except ValueError:
                continue
            metadata = self.settings.output_dir / "dashboard" / str(job_id) / "job.json"
            if metadata.is_file():
                job = json.loads(metadata.read_text(encoding="utf-8"))
                call_names[recording_id] = Path(job["name"]).stem

        if call_names:
            key_column = len(EXCEL_COLUMNS) + 1
            ws.cell(1, key_column, "Recording ID")
            ws.column_dimensions[get_column_letter(key_column)].hidden = True

        # 1. Write Header Row
        for col_idx, col_name in enumerate(EXCEL_COLUMNS, 1):
            cell = ws.cell(row=1, column=col_idx, value="Call Name" if call_names and col_name == "Recording ID" else col_name)
            cell.font = HEADER_FONT
            cell.fill = HEADER_FILL
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = CELL_BORDER

        ws.row_dimensions[1].height = 28

        # 2. Write Data Rows
        align_center = Alignment(horizontal="center", vertical="top")
        align_left = Alignment(horizontal="left", vertical="top")
        align_left_wrap = Alignment(horizontal="left", vertical="top", wrap_text=True)

        for row_idx, row_data in enumerate(rows, 2):
            ws.row_dimensions[row_idx].height = 22 if len(str(row_data.get("Justification", ""))) < 100 else 45

            if not row_data.get("Call Assessment"):
                row_data = legacy_row(row_data)
            all_compliant = row_data["Call Assessment"] == "ALL COMPLIANT"
            pending = row_data.get("Manual Review Status") == "REVIEW_REQUIRED"

            for col_idx, col_name in enumerate(EXCEL_COLUMNS, 1):
                val = row_data.get(col_name, "")
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                if call_names and col_name == "Recording ID":
                    ws.cell(row_idx, key_column, val).data_type = "s"
                    cell.value = call_names.get(str(val), val)
                    cell.data_type = "s"
                cell.font = DATA_FONT
                cell.border = CELL_BORDER

                if all_compliant:
                    cell.fill = NO_VIOLATION_ROW_FILL
                elif pending:
                    cell.fill = REVIEW_REQUIRED_FILL

                # Alignment and custom styling per column
                if col_name in ("Recording ID", "Audit Date", "Duration", "Evidence Found", "Evidence Timestamp", "Speaker"):
                    cell.alignment = align_center
                elif col_name == "Confidence":
                    cell.alignment = align_center
                    if isinstance(val, (int, float)):
                        cell.number_format = "0.00"
                elif col_name == "AI Verdict":
                    cell.alignment = align_center
                    verdict_str = str(val).strip()
                    if verdict_str == "CONFIRMED_VIOLATION":
                        cell.fill = VERDICT_FILL
                        cell.font = VERDICT_FONT
                    elif all_compliant:
                        cell.fill = NO_VIOLATION_VERDICT_FILL
                        cell.font = NO_VIOLATION_VERDICT_FONT
                elif col_name == "Manual Review Status":
                    cell.alignment = align_center
                    status_clean = str(val).strip().upper()
                    if status_clean == "REVIEW_REQUIRED":
                        cell.fill = REVIEW_REQUIRED_FILL
                        cell.font = REVIEW_REQUIRED_FONT
                    elif status_clean == "NOT_REQUIRED":
                        if not all_compliant:
                            cell.fill = NOT_REQUIRED_FILL
                        cell.font = NOT_REQUIRED_FONT
                elif col_name in ("Call Assessment", "KPI Results", "Justification", "AI Justification", "Evidence Quote", "Review Warnings"):
                    cell.alignment = align_left_wrap
                elif col_name == "Violated KPI":
                    cell.alignment = align_left
                    if all_compliant:
                        cell.font = NO_VIOLATION_KPI_FONT
                    else:
                        cell.font = Font(name="Calibri", size=10, bold=True, color="000000")
                else:
                    cell.alignment = align_left

        # 3. Apply Autofilter & Freeze Header
        if rows:
            max_col_letter = get_column_letter(len(EXCEL_COLUMNS))
            ws.auto_filter.ref = f"A1:{max_col_letter}{len(rows) + 1}"
        else:
            ws.auto_filter.ref = f"A1:{get_column_letter(len(EXCEL_COLUMNS))}1"

        ws.freeze_panes = "A2"

        # 4. Set Column Widths
        for col_idx, col_name in enumerate(EXCEL_COLUMNS, 1):
            col_letter = get_column_letter(col_idx)
            ws.column_dimensions[col_letter].width = COLUMN_WIDTHS.get(col_name, 20)

        # 5. Atomic Save
        temp_file = target_path.with_suffix(".xlsx.tmp")
        try:
            wb.save(temp_file)
            wb.close()
            temp_file.replace(target_path)
            logger.info("Successfully saved consolidated Excel report to: %s (%d rows)", target_path, len(rows))
        except Exception as exc:
            if temp_file.exists():
                temp_file.unlink(missing_ok=True)
            logger.error("Failed to write Excel workbook to %s: %s", target_path, exc)
            raise exc

        return target_path

    def generate_report(
        self,
        inputs: Union[M5ValidationResult, List[M5ValidationResult], Path, List[Path]],
        *, upstream_review=None,
    ) -> Path:
        """
        Generate or update the consolidated Excel report with incoming validation results.

        Args:
            inputs: A single M5ValidationResult, a list of M5ValidationResult objects,
                    a Path to a JSON result, or a list of Paths.

        Returns:
            Path to the updated consolidated Excel workbook.
        """
        results: List[M5ValidationResult] = []

        if isinstance(inputs, M5ValidationResult):
            results = [inputs]
        elif isinstance(inputs, Path):
            if inputs.is_file():
                results = [M5ValidationResult.from_json(inputs)]
            elif inputs.is_dir():
                json_files = sorted(list(inputs.glob("*_validation.json")))
                results = [M5ValidationResult.from_json(f) for f in json_files]
        elif isinstance(inputs, list):
            for item in inputs:
                if isinstance(item, M5ValidationResult):
                    results.append(item)
                elif isinstance(item, Path) and item.is_file():
                    results.append(M5ValidationResult.from_json(item))

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.output_path) + ".lock", timeout=30):
            existing_rows = self.read_existing_report(self.output_path)
            reconciled_rows = self.reconcile_rows(existing_rows, results, upstream_review)
            return self.write_workbook(reconciled_rows, self.output_path)
