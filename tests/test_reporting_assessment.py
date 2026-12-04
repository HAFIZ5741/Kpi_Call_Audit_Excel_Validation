import json
from io import BytesIO
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.api import audits
from app.kpi_validation.kpi_rules import ACTIVE_KPI_NAMES
from app.kpi_validation.schema import KPIValidationResultItem
from app.reporting import excel_reporter
from app.reporting.assessment import assess
from tests.test_excel_reporter import make_mock_result


def saved_call(*verdicts):
    result = make_mock_result(recording_id=str(uuid4()))
    result.prompt_version = "3.1.0"
    result.kpi_results = [
        KPIValidationResultItem(kpi_name=name, verdict=v, explanation="Test", confidence=0.9)
        for name, v in zip(ACTIVE_KPI_NAMES, verdicts)
    ]
    return result


C = "COMPLIANT"
V = "CONFIRMED_VIOLATION"
I = "INSUFFICIENT_EVIDENCE"
N = "NOT_APPLICABLE"


@pytest.mark.parametrize("verdicts,status", [
    ([C]*5, "ALL_COMPLIANT"), ([C,C,I,C,C], "UNRESOLVED"), ([C,C,V,C,C], V),
    ([V,I,C,C,C], "CONFIRMED_AND_UNRESOLVED"), ([N]*5, "NO_APPLICABLE_KPIS"),
    ([C]*3, "INCOMPLETE"),
])
def test_final_verdicts_override_stale_aggregates(verdicts, status):
    projection = assess(saved_call(*verdicts))
    assert projection["assessment_status"] == status
    assert projection["has_violations"] == (V in verdicts)
    assert projection["confirmed_violation_count"] == verdicts.count(V)
    assert projection["insufficient_evidence_count"] == verdicts.count(I)


def test_independent_review_inputs_and_failed_validation():
    result = saved_call(*[C]*5)
    assert assess(result, upstream_review=True)["assessment_status"] == "REVIEW_REQUIRED"
    for reasons in [result.input_quality.transcript_quality_flags, result.evidence_integrity_issues]:
        reasons.append("Review issue")
        projection = assess(result)
        assert projection["assessment_status"] == "REVIEW_REQUIRED"
        assert "Review issue" in projection["review_reasons"]
        reasons.clear()
    result.manual_review_required = True
    assert assess(result)["assessment_status"] == "REVIEW_REQUIRED"
    result.processing_metadata.request_status = "FAILED"
    assert assess(result)["assessment_status"] == "INCOMPLETE"


def test_job_only_history_requires_complete_findings_and_review_flag():
    job = {"status": "Complete", "review": True, "results": [
        {"name": name, "verdict": verdict} for name, verdict in zip(ACTIVE_KPI_NAMES, [C, I, C, C, C])
    ]}
    assert assess(None, job=job)["assessment_summary"] == "UNRESOLVED — 0 confirmed — 1 insufficient — review required"
    job["results"].pop()
    assert assess(None, job=job)["assessment_status"] == "INCOMPLETE"
    assert assess(None)["assessment_status"] == "INCOMPLETE"


def test_high_overlap_and_workbook_only_history(tmp_path):
    result = saved_call(C, C, C, C, C)
    result.input_quality.overlapping_segment_count = result.input_quality.total_segments
    assert assess(result)["assessment_status"] == "REVIEW_REQUIRED"
    reporter = excel_reporter.ExcelViolationReporter(output_path=tmp_path / "report.xlsx")
    path = reporter.write_workbook([{"Recording ID": "legacy", "AI Verdict": "NO_VIOLATION",
                                     "Violated KPI": "No violation detected"}], reporter.output_path)
    row, = reporter.read_existing_report(path)
    assert row["AI Verdict"] == "INCOMPLETE"
    assert row["Manual Review Status"] == "REVIEW_REQUIRED"


@pytest.mark.parametrize("verdicts", [[C,C,I,C,C], [C,V,I,C,C]])
def test_historical_api_workbooks_and_filtered_summary(tmp_path, monkeypatch, verdicts):
    settings = SimpleNamespace(output_dir=tmp_path, reports_dir=tmp_path / "reports",
                               speaker_diarization_dir=tmp_path, speaker_wise_bodhan_dir=tmp_path,
                               ai_role_classification_dir=tmp_path)
    monkeypatch.setattr(audits, "get_settings", lambda: settings)
    monkeypatch.setattr(excel_reporter, "get_settings", lambda: settings)
    result = saved_call(*verdicts)
    rid = result.recording_id
    folder = tmp_path / "dashboard" / rid
    folder.mkdir(parents=True)
    validation = folder / f"{rid}_m5_validation.json"
    result.save_json(validation)
    metadata = folder / "job.json"
    metadata.write_text(json.dumps(dict(id=rid, name="sample.wav", created="today", status="Complete", review=True)))
    workbook = folder / "report.xlsx"
    workbook.write_bytes(b"original historical workbook")
    before = [file.read_bytes() for file in (metadata, validation, workbook)]
    app = FastAPI()
    app.include_router(audits.router)
    client = TestClient(app)
    api = client.get("/api/audits").json()[0]
    for suffix in (f"{rid}/report", "reports/all"):
        response = client.get("/api/audits/" + suffix)
        assert response.status_code == 200
        book = load_workbook(BytesIO(response.content))
        header, *rows = book.active.values
        for values in rows:
            row = dict(zip(header, values))
            assert row["Call Assessment"] == api["assessment_summary"]
            assert row["Confirmed Count"] == api["confirmed_violation_count"]
            assert row["Insufficient Count"] == api["insufficient_evidence_count"] == 1
        assert {r[header.index("AI Verdict")] for r in rows} == set(verdicts) - {C}
        book.close()
    filtered = excel_reporter.ExcelViolationReporter(include_pending_review=False).extract_violation_rows(result)
    assert len(filtered) == 1
    assert filtered[0]["Call Assessment"] == api["assessment_summary"]
    assert filtered[0]["Confirmed Count"] == verdicts.count(V)
    assert before == [file.read_bytes() for file in (metadata, validation, workbook)]
