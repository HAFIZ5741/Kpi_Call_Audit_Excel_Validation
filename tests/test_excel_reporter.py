"""Regression tests for call assessments, finding rows, workbook formatting and reconciliation."""


from pathlib import Path
from typing import List, Optional
from unittest.mock import patch

import pytest
from openpyxl import load_workbook

from app.kpi_validation.schema import (
    KPIEvidenceItem,
    KPIValidationResultItem,
    M5ValidationResult,
    ProcessingMetadata,
    TranscriptQualitySummary,
)
from app.reporting.excel_reporter import (
    EXCEL_COLUMNS,
    SHEET_NAME,
    ExcelViolationReporter,
    format_audit_date,
    format_duration,
    NO_VIOLATION_ROW_FILL,
    NO_VIOLATION_VERDICT_FILL,
    NO_VIOLATION_VERDICT_FONT,
    REVIEW_REQUIRED_FILL,
)
import scripts.generate_violation_report as generate_report_cli


def make_mock_result(
    recording_id: str = "REC_001",
    duration: float = 185.5,
    timestamp: str = "2026-11-20T10:00:00+00:00",
    kpi_items: Optional[List[KPIValidationResultItem]] = None,
    manual_review_required: bool = False,
    review_reasons: Optional[List[str]] = None,
) -> M5ValidationResult:
    """Helper to construct strongly typed M5ValidationResult fixtures."""
    if kpi_items is None:
        kpi_items = [
            KPIValidationResultItem(
                kpi_name="brokerage_reduction",
                verdict="CONFIRMED_VIOLATION",
                confidence=0.95,
                explanation="RM promised brokerage reduction linked to 5 lakh deposit.",
                evidence=[
                    KPIEvidenceItem(
                        segment_id=12,
                        speaker_id="SPEAKER_00",
                        speaker_role="RM",
                        start_time=45.2,
                        end_time=50.8,
                        exact_quote="Plan revise kar denge 0.1% par",
                        evidence_explanation="Concession offered",
                        quote_verification_status="VERIFIED_EXACT",
                    )
                ],
                manual_review_required=False,
            )
        ]

    # These fixtures use the three-KPI 2.0 prompt. Supply the full saved assessment.
    names = {k.kpi_name for k in kpi_items}
    kpi_items = list(kpi_items) + [
        KPIValidationResultItem(kpi_name=name, verdict="COMPLIANT", explanation="Compliant.", confidence=0.95)
        for name in ("brokerage_reduction", "unauthorized_access", "insurance_misselling") if name not in names
    ]

    conf_count = sum(1 for k in kpi_items if k.verdict == "CONFIRMED_VIOLATION")
    comp_count = sum(1 for k in kpi_items if k.verdict == "COMPLIANT")
    na_count = sum(1 for k in kpi_items if k.verdict == "NOT_APPLICABLE")
    fp_count = sum(1 for k in kpi_items if k.verdict == "FALSE_POSITIVE")
    ie_count = sum(1 for k in kpi_items if k.verdict == "INSUFFICIENT_EVIDENCE")

    return M5ValidationResult(
        recording_id=recording_id,
        source_file=f"{recording_id}.wav",
        recording_duration_seconds=duration,
        validation_timestamp=timestamp,
        input_quality=TranscriptQualitySummary(
            total_segments=25,
            total_speakers=2,
            unknown_speaker_count=0,
            unknown_role_segments_count=0,
            overlapping_segment_count=0,
            empty_segment_count=0,
            transcript_quality_summary="High quality transcript",
        ),
        kpi_results=kpi_items,
        overall_summary="Summary of audit findings",
        has_violations=conf_count > 0,
        confirmed_violation_count=conf_count,
        compliant_count=comp_count,
        not_applicable_count=na_count,
        false_positive_count=fp_count,
        insufficient_evidence_count=ie_count,
        manual_review_required=manual_review_required,
        review_reasons=review_reasons or [],
        processing_metadata=ProcessingMetadata(request_status="SUCCESS"),
    )


# -----------------------------------------------------------------------------
# 1-5. Verdict Filtering Tests
# -----------------------------------------------------------------------------

def test_confirmed_violation_generates_row(tmp_path: Path):
    """Test 1: CONFIRMED_VIOLATION generates an Excel row."""
    res = make_mock_result(recording_id="CALL_V1")
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["Recording ID"] == "CALL_V1"
    assert row["Violated KPI"] == "Brokerage Reduction"
    assert row["AI Verdict"] == "CONFIRMED_VIOLATION"
    assert row["Confidence"] == 0.95
    assert "RM promised brokerage reduction" in row["Justification"]
    assert row["Evidence Found"] == "Yes"
    assert row["Speaker"] == "RM"
    assert '"Plan revise kar denge 0.1% par"' in row["Evidence Quote"]
    assert row["Manual Review Status"] == "NOT_REQUIRED"
    assert row["Review Warnings"] == ""


def test_compliant_does_not_generate_violation_row(tmp_path: Path):
    """Test 2: COMPLIANT generates an assessment summary row, not a violation row."""
    kpi = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.90,
        explanation="Brokerage explained properly without conditional offers.",
        manual_review_required=False,
    )
    res = make_mock_result(recording_id="CALL_COMP", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["AI Verdict"] == "ALL_COMPLIANT"
    assert rows[0]["Violated KPI"] == ""
    assert rows[0]["Evidence Found"] == "No"


def test_not_applicable_does_not_generate_violation_row(tmp_path: Path):
    """Test 3: NOT_APPLICABLE generates an assessment summary row, not a violation row."""
    kpi = KPIValidationResultItem(
        kpi_name="insurance_misselling",
        verdict="NOT_APPLICABLE",
        confidence=0.99,
        explanation="Insurance was not discussed.",
        manual_review_required=False,
    )
    res = make_mock_result(recording_id="CALL_NA", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["AI Verdict"] == "NO_CONFIRMED_FINDINGS"
    assert rows[0]["Violated KPI"] == ""


def test_insufficient_evidence_generates_unresolved_finding(tmp_path: Path):
    """Keep unresolved findings visible in their own rows."""
    kpi = KPIValidationResultItem(
        kpi_name="unauthorized_access",
        verdict="INSUFFICIENT_EVIDENCE",
        confidence=0.50,
        explanation="Inaudible speech turn prevented clear verification.",
        manual_review_required=True,
    )
    res = make_mock_result(recording_id="CALL_IE", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["AI Verdict"] == "INSUFFICIENT_EVIDENCE"
    assert rows[0]["Violated KPI"] == "Unauthorized Access"


def test_false_positive_does_not_generate_violation_row(tmp_path: Path):
    """Test 5: FALSE_POSITIVE generates an assessment summary row, not a violation row."""
    kpi = KPIValidationResultItem(
        kpi_name="unauthorized_access",
        verdict="FALSE_POSITIVE",
        confidence=0.95,
        explanation="Allegation was investigated and refuted.",
        manual_review_required=False,
    )
    res = make_mock_result(recording_id="CALL_FP", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["AI Verdict"] == "NO_CONFIRMED_FINDINGS"
    assert rows[0]["Violated KPI"] == ""


# -----------------------------------------------------------------------------
# 6. Multiple Confirmed KPIs from One Recording
# -----------------------------------------------------------------------------

def test_multiple_confirmed_kpis_generate_separate_rows(tmp_path: Path):
    """Test 6: Multiple confirmed KPIs generate separate rows for the same recording."""
    kpis = [
        KPIValidationResultItem(
            kpi_name="brokerage_reduction",
            verdict="CONFIRMED_VIOLATION",
            confidence=0.95,
            explanation="Unapproved discount offered.",
            evidence=[
                KPIEvidenceItem(
                    segment_id=5,
                    speaker_id="SPEAKER_00",
                    speaker_role="RM",
                    start_time=10.0,
                    end_time=15.0,
                    exact_quote="Discount de denge",
                    evidence_explanation="Discount",
                    quote_verification_status="VERIFIED_EXACT",
                )
            ],
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="unauthorized_access",
            verdict="CONFIRMED_VIOLATION",
            confidence=0.98,
            explanation="RM asked customer for OTP.",
            evidence=[
                KPIEvidenceItem(
                    segment_id=8,
                    speaker_id="SPEAKER_00",
                    speaker_role="RM",
                    start_time=25.0,
                    end_time=30.0,
                    exact_quote="OTP bata dijiye",
                    evidence_explanation="Credential solicitation",
                    quote_verification_status="VERIFIED_EXACT",
                )
            ],
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="insurance_misselling",
            verdict="COMPLIANT",
            confidence=0.90,
            explanation="No misselling.",
            manual_review_required=False,
        ),
    ]

    res = make_mock_result(recording_id="CALL_MULTI", kpi_items=kpis)
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 2

    # Verify both rows have same recording metadata but different KPIs
    assert rows[0]["Recording ID"] == "CALL_MULTI"
    assert rows[1]["Recording ID"] == "CALL_MULTI"
    assert rows[0]["Audit Date"] == rows[1]["Audit Date"]
    assert rows[0]["Duration"] == rows[1]["Duration"]

    kpi_names = {r["Violated KPI"] for r in rows}
    assert kpi_names == {"Brokerage Reduction", "Unauthorized Access"}


# -----------------------------------------------------------------------------
# 7. Missing Evidence Fields Handling (No Fabrication)
# -----------------------------------------------------------------------------

def test_missing_evidence_fields_remain_blank(tmp_path: Path):
    """Test 7: Missing evidence fields remain blank and are never fabricated."""
    kpi = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="CONFIRMED_VIOLATION",
        confidence=0.85,
        explanation="Brokerage violation detected but no specific quote could be cited.",
        evidence=[],  # No evidence citations
        manual_review_required=False,
    )

    res = make_mock_result(recording_id="CALL_NO_EV", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["Evidence Found"] == "No"
    assert row["Evidence Timestamp"] == ""
    assert row["Speaker"] == ""
    assert row["Evidence Quote"] == ""


# -----------------------------------------------------------------------------
# 8-10. Deduplication, Persistence and Reconciliation Tests
# -----------------------------------------------------------------------------

def test_reprocessing_same_recording_no_duplicate_rows(tmp_path: Path):
    """Test 8: Reprocessing the exact same recording does not create duplicate rows."""
    res = make_mock_result(recording_id="CALL_RETRY")
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)

    # First run
    reporter.generate_report(res)
    rows1 = reporter.read_existing_report(excel_path)
    assert len(rows1) == 1

    # Second run with same recording
    reporter.generate_report(res)
    rows2 = reporter.read_existing_report(excel_path)
    assert len(rows2) == 1
    assert rows2[0]["Recording ID"] == "CALL_RETRY"


def test_existing_excel_records_preserved(tmp_path: Path):
    """Test 9: Processing a new recording preserves existing records."""
    res1 = make_mock_result(recording_id="CALL_001")
    res2 = make_mock_result(recording_id="CALL_002")
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)

    reporter.generate_report(res1)
    reporter.generate_report(res2)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 2
    rec_ids = [r["Recording ID"] for r in rows]
    assert "CALL_001" in rec_ids
    assert "CALL_002" in rec_ids


def test_updating_existing_recording_reconciles_appropriately(tmp_path: Path):
    """Test 10: Updating an existing recording updates its findings appropriately."""
    # Run 1: CALL_UPDATE has brokerage_reduction violation
    res1 = make_mock_result(recording_id="CALL_UPDATE")
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res1)
    assert len(reporter.read_existing_report(excel_path)) == 1

    # Run 2: CALL_UPDATE re-audited, now has unauthorized_access instead of brokerage
    kpi_new = KPIValidationResultItem(
        kpi_name="unauthorized_access",
        verdict="CONFIRMED_VIOLATION",
        confidence=0.99,
        explanation="Updated audit found credential violation.",
        evidence=[
            KPIEvidenceItem(
                segment_id=2,
                speaker_id="SPEAKER_00",
                speaker_role="RM",
                start_time=5.0,
                end_time=10.0,
                exact_quote="Give me password",
                evidence_explanation="Password request",
                quote_verification_status="VERIFIED_EXACT",
            )
        ],
        manual_review_required=False,
    )
    res2 = make_mock_result(recording_id="CALL_UPDATE", kpi_items=[kpi_new])
    reporter.generate_report(res2)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["Recording ID"] == "CALL_UPDATE"
    assert rows[0]["Violated KPI"] == "Unauthorized Access"
    assert rows[0]["Confidence"] == 0.99


def test_zero_findings_replaces_stale_rows_with_no_violation(tmp_path: Path):
    """Test: If reprocessing produces zero confirmed violations, replace previous rows with call assessment summary."""
    excel_path = tmp_path / "report.xlsx"
    reporter = ExcelViolationReporter(output_path=excel_path)

    # Initial run: CALL_A has a violation, CALL_B has a violation
    res_a1 = make_mock_result(recording_id="CALL_A")
    res_b = make_mock_result(recording_id="CALL_B")
    reporter.generate_report([res_a1, res_b])
    assert len(reporter.read_existing_report(excel_path)) == 2

    # Reprocess CALL_A with COMPLIANT (0 violations)
    kpi_compliant = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Now compliant.",
        manual_review_required=False,
    )
    res_a2 = make_mock_result(recording_id="CALL_A", kpi_items=[kpi_compliant])
    reporter.generate_report(res_a2)

    # CALL_A should now have a call assessment summary row, CALL_B should remain
    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 2
    call_a_rows = [r for r in rows if r["Recording ID"] == "CALL_A"]
    call_b_rows = [r for r in rows if r["Recording ID"] == "CALL_B"]
    assert len(call_a_rows) == 1
    assert call_a_rows[0]["AI Verdict"] == "ALL_COMPLIANT"
    assert call_a_rows[0]["Violated KPI"] == ""
    assert len(call_b_rows) == 1
    assert call_b_rows[0]["AI Verdict"] == "CONFIRMED_VIOLATION"


# -----------------------------------------------------------------------------
# 11. Calls with No Confirmed Violations
# -----------------------------------------------------------------------------

def test_calls_with_no_confirmed_violations_get_summary_row(tmp_path: Path):
    """Test 11: Calls with no confirmed violations generate exactly one call assessment summary row."""
    kpi1 = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Compliant.",
        manual_review_required=False,
    )
    kpi2 = KPIValidationResultItem(
        kpi_name="unauthorized_access",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Compliant.",
        manual_review_required=False,
    )
    kpi3 = KPIValidationResultItem(
        kpi_name="insurance_misselling",
        verdict="NOT_APPLICABLE",
        confidence=0.99,
        explanation="Not applicable.",
        manual_review_required=False,
    )

    res = make_mock_result(recording_id="CALL_CLEAN", kpi_items=[kpi1, kpi2, kpi3])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["Recording ID"] == "CALL_CLEAN"
    assert row["AI Verdict"] == "NO_CONFIRMED_FINDINGS"
    assert row["Violated KPI"] == ""
    assert row["Confidence"] == ""
    assert row["Evidence Found"] == "No"
    assert row["Evidence Timestamp"] == ""
    assert row["Speaker"] == ""
    assert row["Evidence Quote"] == ""
    assert row["Manual Review Status"] == "NOT_REQUIRED"
    # Justification should contain KPI result summary
    assert "Brokerage Reduction (COMPLIANT)" in row["Justification"]
    assert "Unauthorized Access (COMPLIANT)" in row["Justification"]
    assert "Insurance Misselling (NOT_APPLICABLE)" in row["Justification"]


# -----------------------------------------------------------------------------
# 12-15. Manual Review Status & H2 Warnings Preservation Tests
# -----------------------------------------------------------------------------

def test_confirmed_violation_with_manual_review_included_by_default(tmp_path: Path):
    """Test 12-15: CONFIRMED_VIOLATION with manual_review_required=True is included by default."""
    kpi = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="CONFIRMED_VIOLATION",
        confidence=0.95,
        explanation="Potential violation but quote verification failed.",
        evidence=[
            KPIEvidenceItem(
                segment_id=22,
                speaker_id="SPEAKER_00",
                speaker_role="RM",
                start_time=50.0,
                end_time=55.0,
                exact_quote="Model quote",
                evidence_explanation="Failed quote",
                quote_verification_status="UNVERIFIED",
                has_speaker_role_mismatch=True,
                evidence_integrity_flags=["Speaker role mismatch on segment #22: model=RM, source=CUSTOMER."],
            )
        ],
        manual_review_required=True,
        review_reason="Quote verification FAILED on segment #22; Speaker role mismatch on segment #22: model=RM, source=CUSTOMER.",
    )

    res = make_mock_result(
        recording_id="CALL_H2_REVIEW",
        kpi_items=[kpi],
        manual_review_required=True,
        review_reasons=["brokerage_reduction: Quote verification FAILED on segment #22"],
    )

    excel_path = tmp_path / "report.xlsx"

    # Default reporter: includes row with REVIEW_REQUIRED status and preserved warnings
    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)
    rows = reporter.read_existing_report(excel_path)

    assert len(rows) == 1
    row = rows[0]
    assert row["Recording ID"] == "CALL_H2_REVIEW"
    assert row["AI Verdict"] == "CONFIRMED_VIOLATION"
    assert row["Manual Review Status"] == "REVIEW_REQUIRED"
    assert "Quote verification FAILED on segment #22" in row["Review Warnings"]
    assert "Speaker role mismatch on segment #22" in row["Review Warnings"]


def test_clean_confirmed_violation_marked_not_required(tmp_path: Path):
    """Test: Clean CONFIRMED_VIOLATION is marked NOT_REQUIRED."""
    res = make_mock_result(recording_id="CALL_CLEAN_VIOLATION")
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 1
    assert rows[0]["Manual Review Status"] == "NOT_REQUIRED"
    assert rows[0]["Review Warnings"] == ""


# -----------------------------------------------------------------------------
# 16. Workbook Formatting & Aesthetics
# -----------------------------------------------------------------------------

def test_excel_formatting_and_properties(tmp_path: Path):
    """Verify workbook title, freeze panes, autofilters, and column structure."""
    res = make_mock_result(recording_id="CALL_FORMAT")
    excel_path = tmp_path / "Call_Audit_Report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    wb = load_workbook(excel_path)
    assert SHEET_NAME in wb.sheetnames
    ws = wb[SHEET_NAME]

    # Verify column count and headers
    headers = [ws.cell(row=1, column=c).value for c in range(1, len(EXCEL_COLUMNS) + 1)]
    assert headers == EXCEL_COLUMNS
    assert "Manual Review Status" in headers
    assert "Review Warnings" in headers

    # Verify freeze pane
    assert ws.freeze_panes == "A2"

    # Verify autofilter
    assert ws.auto_filter.ref is not None
    assert "A1:" in ws.auto_filter.ref

    # Verify verdict fill color
    verdict_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("AI Verdict") + 1)
    assert verdict_cell.value == "CONFIRMED_VIOLATION"
    assert verdict_cell.fill.start_color.rgb in ("00FCE4D6", "FCE4D6")


# -----------------------------------------------------------------------------
# 17. Standalone CLI Script Tests
# -----------------------------------------------------------------------------

def test_cli_generate_violation_report(tmp_path: Path):
    """Verify scripts/generate_violation_report.py execution."""
    res = make_mock_result(recording_id="CLI_REC_01")
    json_path = tmp_path / "CLI_REC_01_m5_validation.json"
    res.save_json(json_path)

    out_excel = tmp_path / "CLI_Call_Audit_Report.xlsx"

    exit_code = generate_report_cli.main([
        "--input", str(json_path),
        "--output", str(out_excel),
    ])

    assert exit_code == 0
    assert out_excel.is_file()

    reporter = ExcelViolationReporter(output_path=out_excel)
    rows = reporter.read_existing_report(out_excel)
    assert len(rows) == 1
    assert rows[0]["Recording ID"] == "CLI_REC_01"
    assert rows[0]["Manual Review Status"] == "NOT_REQUIRED"



# -----------------------------------------------------------------------------
# 19-23. NO_VIOLATION Summary Row Tests
# -----------------------------------------------------------------------------

def test_no_violation_summary_row_justification_contains_kpi_results(tmp_path: Path):
    """Test 19: call assessment summary row contains correct KPI result justification."""
    kpis = [
        KPIValidationResultItem(
            kpi_name="brokerage_reduction",
            verdict="COMPLIANT",
            confidence=0.95,
            explanation="Compliant.",
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="unauthorized_access",
            verdict="NOT_APPLICABLE",
            confidence=0.99,
            explanation="Not applicable.",
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="insurance_misselling",
            verdict="FALSE_POSITIVE",
            confidence=0.88,
            explanation="False positive.",
            manual_review_required=False,
        ),
    ]

    res = make_mock_result(recording_id="CALL_JUST", kpi_items=kpis)
    reporter = ExcelViolationReporter(output_path=tmp_path / "report.xlsx")
    rows = reporter.extract_violation_rows(res)

    assert len(rows) == 1
    just = rows[0]["Justification"]
    assert "Brokerage Reduction (COMPLIANT)" in just
    assert "Unauthorized Access (NOT_APPLICABLE)" in just
    assert "Insurance Misselling (FALSE_POSITIVE)" in just
    assert "Summary of audit findings" not in just


def test_no_violation_row_green_formatting(tmp_path: Path):
    """Test 20: assessment row gets green formatting when no review pending."""
    kpi = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Compliant.",
        manual_review_required=False,
    )
    res = make_mock_result(recording_id="CALL_GREEN", kpi_items=[kpi])
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    wb = load_workbook(excel_path)
    ws = wb[SHEET_NAME]

    # Row 2 is the data row
    # Check Recording ID cell (col 1) has green fill
    rec_id_cell = ws.cell(row=2, column=1)
    assert rec_id_cell.fill.start_color.rgb in ("00E2EFDA", "E2EFDA")

    # AI Verdict cell should have the green verdict badge fill
    verdict_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("AI Verdict") + 1)
    assert verdict_cell.value == "ALL_COMPLIANT"
    assert verdict_cell.fill.start_color.rgb in ("00C6EFCE", "C6EFCE")

    # Manual Review Status should NOT have amber
    review_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("Manual Review Status") + 1)
    assert review_cell.value == "NOT_REQUIRED"

    wb.close()


def test_no_violation_row_with_review_required_amber_styling(tmp_path: Path):
    """Test 21: assessment row with REVIEW_REQUIRED retains amber on Manual Review Status."""
    kpi = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Compliant.",
        manual_review_required=False,
    )
    res = make_mock_result(
        recording_id="CALL_GREEN_AMBER",
        kpi_items=[kpi],
        manual_review_required=True,
        review_reasons=["Timestamp mismatch on segment #32"],
    )
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    wb = load_workbook(excel_path)
    ws = wb[SHEET_NAME]

    # AI Verdict uses the review color
    verdict_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("AI Verdict") + 1)
    assert verdict_cell.value == "REVIEW_REQUIRED"
    assert verdict_cell.fill.start_color.rgb in ("00FFF2CC", "FFF2CC")

    # Manual Review Status should have amber fill
    review_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("Manual Review Status") + 1)
    assert review_cell.value == "REVIEW_REQUIRED"
    assert review_cell.fill.start_color.rgb in ("00FFF2CC", "FFF2CC")

    # Review Warnings should have amber fill and contain the warning
    warnings_cell = ws.cell(row=2, column=EXCEL_COLUMNS.index("Review Warnings") + 1)
    assert "Timestamp mismatch on segment #32" in str(warnings_cell.value)
    assert warnings_cell.fill.start_color.rgb in ("00FFF2CC", "FFF2CC")

    wb.close()


def test_violation_call_does_not_get_no_violation_row(tmp_path: Path):
    """Test 22: Calls with violations do NOT get an additional assessment row."""
    kpis = [
        KPIValidationResultItem(
            kpi_name="brokerage_reduction",
            verdict="CONFIRMED_VIOLATION",
            confidence=0.95,
            explanation="Violation detected.",
            evidence=[
                KPIEvidenceItem(
                    segment_id=5,
                    speaker_id="SPEAKER_00",
                    speaker_role="RM",
                    start_time=10.0,
                    end_time=15.0,
                    exact_quote="Discount de denge",
                    evidence_explanation="Discount",
                    quote_verification_status="VERIFIED_EXACT",
                )
            ],
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="unauthorized_access",
            verdict="COMPLIANT",
            confidence=0.95,
            explanation="Compliant.",
            manual_review_required=False,
        ),
        KPIValidationResultItem(
            kpi_name="insurance_misselling",
            verdict="NOT_APPLICABLE",
            confidence=0.99,
            explanation="Not applicable.",
            manual_review_required=False,
        ),
    ]

    res = make_mock_result(recording_id="CALL_MIXED", kpi_items=kpis)
    excel_path = tmp_path / "report.xlsx"

    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report(res)

    rows = reporter.read_existing_report(excel_path)
    # Should have exactly 1 row: the CONFIRMED_VIOLATION row only
    assert len(rows) == 1
    assert rows[0]["AI Verdict"] == "CONFIRMED_VIOLATION"
    assert rows[0]["Violated KPI"] == "Brokerage Reduction"


def test_mixed_violating_and_non_violating_calls(tmp_path: Path):
    """Test 23: Mixed batch produces violation rows and call assessment summary rows correctly."""
    # CALL_V has a violation
    res_v = make_mock_result(recording_id="CALL_V")

    # CALL_NV has no violations
    kpi_clean = KPIValidationResultItem(
        kpi_name="brokerage_reduction",
        verdict="COMPLIANT",
        confidence=0.95,
        explanation="Compliant.",
        manual_review_required=False,
    )
    res_nv = make_mock_result(recording_id="CALL_NV", kpi_items=[kpi_clean])

    excel_path = tmp_path / "report.xlsx"
    reporter = ExcelViolationReporter(output_path=excel_path)
    reporter.generate_report([res_v, res_nv])

    rows = reporter.read_existing_report(excel_path)
    assert len(rows) == 2

    v_rows = [r for r in rows if r["Recording ID"] == "CALL_V"]
    nv_rows = [r for r in rows if r["Recording ID"] == "CALL_NV"]

    assert len(v_rows) == 1
    assert v_rows[0]["AI Verdict"] == "CONFIRMED_VIOLATION"

    assert len(nv_rows) == 1
    assert nv_rows[0]["AI Verdict"] == "ALL_COMPLIANT"
    assert nv_rows[0]["Violated KPI"] == ""
