"""Tests for M5 Excel-to-LLM KPI Category Classification pipeline and API."""

import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from app.kpi_validation.excel_classifier import (
    ACTIVE_CATEGORY_NAMES,
    OUTPUT_APPEND_COLUMNS,
    ExcelInputError,
    ExcelKPIClassifier,
    build_classification_system_prompt,
    load_and_validate_excel,
    validate_classification_response,
)
from app.kpi_validation.llm_client import M5LLMConnectionError
from app.main import app


def _make_workbook_bytes(headers, rows) -> bytes:
    wb = Workbook()
    ws = wb.active
    if headers is not None:
        ws.append(headers)
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_prompt_uses_only_5_active_policies():
    prompt = build_classification_system_prompt()
    for name in (
        "Brokerage Reduction",
        "Unauthorized Access",
        "Unauthorized Trading",
        "Financial Misconduct",
        "Insider Trading",
    ):
        assert name in prompt
    assert "Insurance Misselling" not in prompt
    assert "insurance_misselling" not in prompt
    assert "Do NOT generate KPI Yes/No results" in prompt
    assert len(ACTIVE_CATEGORY_NAMES) == 5


def test_load_and_validate_excel_redacted_column_fallback(tmp_path):
    xlsx = tmp_path / "redacted.xlsx"
    xlsx.write_bytes(
        _make_workbook_bytes(
            ["Sr No", "Redacted kpi_ai_justification"],
            [[1, "RM asked for OTP."]],
        )
    )
    sheet = load_and_validate_excel(xlsx)
    assert sheet.justification_col_index == 1
    assert sheet.total_rows == 1


def test_load_and_validate_excel_missing_column(tmp_path):
    xlsx = tmp_path / "missing_col.xlsx"
    xlsx.write_bytes(_make_workbook_bytes(["call_id", "notes"], [["C1", "hello"]]))
    with pytest.raises(ExcelInputError, match="kpi_ai_justification"):
        load_and_validate_excel(xlsx)


def test_load_and_validate_excel_empty_rows(tmp_path):
    xlsx = tmp_path / "empty_rows.xlsx"
    xlsx.write_bytes(_make_workbook_bytes(["kpi_ai_justification"], []))
    with pytest.raises(ExcelInputError, match="no data rows"):
        load_and_validate_excel(xlsx)


def test_load_and_validate_excel_corrupt_file(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not an excel file")
    with pytest.raises(ExcelInputError):
        load_and_validate_excel(bad)


def test_validate_classification_response_normalizes_and_flags_unknown():
    res = validate_classification_response(
        {
            "identified_categories": ["brokerage_reduction", "Unauthorized Trading"],
            "suggested_category": "Should be cleared",
            "classification_reason": "Discusses brokerage discount and unauthorized order.",
            "evidence": ["offer to reduce brokerage", "placed trade without consent"],
            "confidence": "high",
            "review_required": False,
        }
    )
    assert res.identified_categories == ["Brokerage Reduction", "Unauthorized Trading"]
    assert res.suggested_category == ""
    assert res.confidence == "HIGH"
    assert res.review_required is False

    other_res = validate_classification_response(
        {
            "identified_categories": ["OTHER"],
            "suggested_category": "Unregistered Client Communication",
            "classification_reason": "RM contacted client on personal WhatsApp; does not match the 5 active KPI policies.",
            "evidence": ["contacted client on personal WhatsApp"],
            "confidence": "HIGH",
            "review_required": True,
        }
    )
    assert other_res.identified_categories == ["OTHER"]
    assert other_res.suggested_category == "Unregistered Client Communication"
    assert other_res.review_required is True

    unknown = validate_classification_response(
        {
            "identified_categories": ["Invented Category"],
            "classification_reason": "Some reason",
            "evidence": [],
            "confidence": "MEDIUM",
            "review_required": False,
        }
    )
    assert unknown.identified_categories == ["INSUFFICIENT_INFORMATION"]
    assert unknown.review_required is True


def test_classify_workbook_preserves_columns_and_handles_failures(tmp_path):
    input_xlsx = tmp_path / "input.xlsx"
    output_xlsx = tmp_path / "output.xlsx"
    input_xlsx.write_bytes(
        _make_workbook_bytes(
            ["call_id", "kpi_ai_justification", "extra_note"],
            [
                ["C-101", "RM offered to reduce brokerage if client buys insurance.", "n1"],
                ["C-102", "", "n2"],
                ["C-103", "RM discussed general account balance.", "n3"],
                ["C-104", "Ambiguous call snippet.", "n4"],
            ],
        )
    )

    mock_client = MagicMock()
    mock_client.complete.side_effect = [
        SimpleNamespace(
            parsed_json={
                "identified_categories": ["Brokerage Reduction"],
                "classification_reason": "RM offers brokerage reduction tied to insurance.",
                "evidence": ["RM offered to reduce brokerage if client buys insurance."],
                "confidence": "HIGH",
                "review_required": False,
            }
        ),
        SimpleNamespace(
            parsed_json={
                "identified_categories": ["OTHER"],
                "suggested_category": "Account Balance Inquiry",
                "classification_reason": "Routine balance discussion; does not match any of the 5 active KPI policies.",
                "evidence": ["general account balance"],
                "confidence": "HIGH",
                "review_required": False,
            }
        ),
        M5LLMConnectionError("Connection refused"),
    ]

    classifier = ExcelKPIClassifier(llm_client=mock_client)
    sheet_data, results, written = classifier.classify_workbook(input_xlsx, output_xlsx)

    assert sheet_data.total_rows == 4
    assert len(results) == 4
    assert written == output_xlsx
    # Empty row (C-102) should not call LLM
    assert mock_client.complete.call_count == 3

    wb = load_workbook(output_xlsx)
    ws = wb.active
    headers = [cell.value for cell in ws[1]]
    assert headers == ["call_id", "kpi_ai_justification", "extra_note", *OUTPUT_APPEND_COLUMNS]
    assert "kpi_result" not in headers

    rows = list(ws.iter_rows(min_row=2, values_only=True))
    assert rows[0][0] == "C-101"
    assert rows[0][3] == "Brokerage Reduction"
    assert rows[0][6] == "HIGH"
    assert rows[0][7] is False
    assert rows[0][8] in ("", None)

    # Empty justification row
    assert rows[1][0] == "C-102"
    assert rows[1][3] == "INSUFFICIENT_INFORMATION"
    assert rows[1][7] is True
    assert rows[1][8] == "Missing Justification"

    # OTHER row
    assert rows[2][0] == "C-103"
    assert rows[2][3] == "OTHER"
    assert rows[2][7] is False
    assert rows[2][8] == "Account Balance Inquiry"

    # LLM failure row preserved for manual review
    assert rows[3][0] == "C-104"
    assert rows[3][3] == "INSUFFICIENT_INFORMATION"
    assert "LLM API failure" in rows[3][4]
    assert rows[3][7] is True
    assert rows[3][8] == "Manual Review Required"


def test_api_excel_upload_validation_and_download(tmp_path, monkeypatch):
    monkeypatch.setattr("app.api.kpi_classification._jobs_root", lambda: tmp_path / "kpi_jobs")

    def _fake_classify(self, input_path, output_path, on_row_done=None):
        sheet_data = load_and_validate_excel(input_path)
        res = validate_classification_response(
            {
                "identified_categories": ["Unauthorized Access"],
                "classification_reason": "RM asked for OTP.",
                "evidence": ["asked for OTP"],
                "confidence": "HIGH",
                "review_required": False,
            }
        )
        results = [res for _ in sheet_data.rows]
        if on_row_done:
            for i, r in enumerate(results, start=1):
                on_row_done(i, len(results), r)
        from app.kpi_validation.excel_classifier import write_classified_workbook

        write_classified_workbook(sheet_data, results, output_path)
        return sheet_data, results, output_path

    monkeypatch.setattr(ExcelKPIClassifier, "classify_workbook", _fake_classify)

    client = TestClient(app)

    # Missing column returns 400
    bad_bytes = _make_workbook_bytes(["wrong_col"], [["text"]])
    resp_bad = client.post(
        "/api/kpi-classification/upload",
        files={"file": ("bad.xlsx", bad_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp_bad.status_code == 400
    assert "kpi_ai_justification" in resp_bad.json()["detail"]

    # Valid upload
    good_bytes = _make_workbook_bytes(
        ["kpi_ai_justification"],
        [["RM asked customer to share OTP."], ["RM placed trade without asking."]],
    )
    resp_ok = client.post(
        "/api/kpi-classification/upload",
        files={"file": ("sample_calls.xlsx", good_bytes, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert resp_ok.status_code == 200
    job = resp_ok.json()
    assert job["filename"] == "sample_calls.xlsx"
    assert job["total_rows"] == 2

    # Wait briefly for background worker
    import time

    for _ in range(30):
        status_resp = client.get(f"/api/kpi-classification/{job['id']}")
        assert status_resp.status_code == 200
        if status_resp.json()["status"] == "Complete":
            break
        time.sleep(0.05)

    final_job = client.get(f"/api/kpi-classification/{job['id']}").json()
    assert final_job["status"] == "Complete"
    assert final_job["processed_rows"] == 2

    dl_resp = client.get(f"/api/kpi-classification/{job['id']}/download")
    assert dl_resp.status_code == 200
    assert "sample_calls_classified.xlsx" in dl_resp.headers["content-disposition"]
    wb = load_workbook(io.BytesIO(dl_resp.content))
    ws = wb.active
    assert [c.value for c in ws[1]] == ["kpi_ai_justification", *OUTPUT_APPEND_COLUMNS]


def test_write_classified_workbook_permission_error_fallback(tmp_path, monkeypatch):
    from app.kpi_validation.excel_classifier import (
        ExcelSheetData,
        RowClassificationResult,
        write_classified_workbook,
    )

    sheet = ExcelSheetData(
        headers=["kpi_ai_justification"],
        rows=[["RM offered brokerage discount."]],
        justification_col_index=0,
    )
    results = [
        RowClassificationResult(
            identified_categories=["Brokerage Reduction"],
            classification_reason="Offers discount.",
            evidence=["offered brokerage discount"],
            confidence="HIGH",
            review_required=False,
        )
    ]
    target = tmp_path / "locked_classified.xlsx"
    orig_replace = Path.replace

    def _fake_replace(self, dest):
        if dest == target:
            raise PermissionError("File is open in Excel")
        return orig_replace(self, dest)

    monkeypatch.setattr(Path, "replace", _fake_replace)
    written = write_classified_workbook(sheet, results, target)
    assert written != target
    assert written.is_file()
    assert written.suffix == ".xlsx"
    assert written.stem.startswith("locked_classified_")


def test_cli_single_file_execution(tmp_path, monkeypatch):
    from scripts import classify_excel_kpis

    in_file = tmp_path / "single.xlsx"
    out_file = tmp_path / "single_out.xlsx"
    log_dir = tmp_path / "logs"
    in_file.write_bytes(
        _make_workbook_bytes(["kpi_ai_justification"], [["RM offered brokerage discount."]])
    )

    def _fake_complete(self, **kwargs):
        return SimpleNamespace(
            parsed_json={
                "identified_categories": ["Brokerage Reduction"],
                "suggested_category": "",
                "classification_reason": "RM offered brokerage discount.",
                "evidence": ["offered brokerage discount"],
                "confidence": "HIGH",
                "review_required": False,
            },
            processing_metadata=SimpleNamespace(
                request_latency_seconds=1.25,
                prompt_tokens=2000,
                completion_tokens=150,
                total_tokens=2150,
                completion_parse_error_message=None,
                error_message=None,
            ),
        )

    monkeypatch.setattr("app.kpi_validation.llm_client.M5QwenClient.complete", _fake_complete)
    monkeypatch.setattr(
        "sys.argv",
        [
            "classify_excel_kpis.py",
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--log-dir",
            str(log_dir),
        ],
    )

    exit_code = classify_excel_kpis.main()
    assert exit_code == 0
    assert out_file.is_file()
    log_files = list(log_dir.glob("classify_excel_kpis_*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    assert "latency=1.25s" in log_text
    assert "tokens=2000+150=2150" in log_text
    assert "FINAL BATCH SUMMARY" in log_text


def test_cli_batch_execution_continues_on_failure(tmp_path, monkeypatch):
    from scripts import classify_excel_kpis

    out_dir = tmp_path / "batch_out"
    log_dir = tmp_path / "batch_logs"

    f1 = tmp_path / "call_1.xlsx"
    f2 = tmp_path / "call_2_bad.xlsx"
    f3 = tmp_path / "call_3.xlsx"
    f4 = tmp_path / "call_4.xlsx"

    f1.write_bytes(_make_workbook_bytes(["kpi_ai_justification"], [["RM asked for OTP."]]))
    f2.write_bytes(_make_workbook_bytes(["wrong_col"], [["Missing required column"]]))
    f3.write_bytes(_make_workbook_bytes(["Redacted kpi_ai_justification"], [["RM placed trade without consent."]]))
    f4.write_bytes(_make_workbook_bytes(["kpi_ai_justification"], [["General account inquiry."]]))

    def _fake_complete(self, **kwargs):
        return SimpleNamespace(
            parsed_json={
                "identified_categories": ["OTHER"],
                "suggested_category": "General Inquiry",
                "classification_reason": "Does not match active KPI policies.",
                "evidence": [],
                "confidence": "HIGH",
                "review_required": False,
            },
            processing_metadata=SimpleNamespace(
                request_latency_seconds=0.8,
                prompt_tokens=1800,
                completion_tokens=100,
                total_tokens=1900,
                completion_parse_error_message=None,
                error_message=None,
            ),
        )

    monkeypatch.setattr("app.kpi_validation.llm_client.M5QwenClient.complete", _fake_complete)
    monkeypatch.setattr(
        "sys.argv",
        [
            "classify_excel_kpis.py",
            "--input",
            str(f1),
            str(f2),
            str(f3),
            str(f4),
            "--output",
            str(out_dir),
            "--workers",
            "1",
            "--log-dir",
            str(log_dir),
        ],
    )

    exit_code = classify_excel_kpis.main()
    # One file failed (f2), so exit code is 1, but all remaining valid files succeeded.
    assert exit_code == 1
    assert (out_dir / "call_1_classified.xlsx").is_file()
    assert not (out_dir / "call_2_bad_classified.xlsx").exists()
    assert (out_dir / "call_3_classified.xlsx").is_file()
    assert (out_dir / "call_4_classified.xlsx").is_file()

    log_files = list(log_dir.glob("classify_excel_kpis_*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    assert "Total submitted: 4 | Completed: 3 | Failed: 1" in log_text
    assert "[FAIL] call_2_bad.xlsx" in log_text
