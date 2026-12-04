"""Tests for the dedicated structured pipeline telemetry log."""

import json
import logging

from app.core.logging import pipeline_context, pipeline_event, pipeline_stage, setup_logging


def _events(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_pipeline_log_contains_context_metrics_and_component_logs(tmp_path):
    setup_logging(log_dir=tmp_path)

    logging.getLogger("call_audit.audio.test").info("outside an audit")

    with pipeline_context(job_id="job-123"):
        pipeline_event("audit_started", source_size_bytes=42)
        with pipeline_stage("diarization_and_stt") as metrics:
            logging.getLogger("call_audit.diarization.test").info("provider completed")
            metrics.update(turns_total=8, turns_failed=0)

    records = _events(tmp_path / "pipeline.log")
    assert all(record["job_id"] == "job-123" for record in records)
    assert {record.get("event") for record in records} >= {
        "audit_started",
        "stage_started",
        "stage_completed",
    }
    completed = next(record for record in records if record.get("event") == "stage_completed")
    assert completed["stage"] == "diarization_and_stt"
    assert completed["metrics"] == {"turns_total": 8, "turns_failed": 0}
    assert completed["latency_seconds"] >= 0
    assert any(record["message"] == "provider completed" for record in records)
    assert not any(record["message"] == "outside an audit" for record in records)


def test_pipeline_stage_records_failure_and_traceback(tmp_path):
    setup_logging(log_dir=tmp_path)

    try:
        with pipeline_context(job_id="job-failed"):
            with pipeline_stage("kpi_validation"):
                raise RuntimeError("model unavailable")
    except RuntimeError:
        pass

    records = _events(tmp_path / "pipeline.log")
    failure = next(record for record in records if record.get("event") == "stage_failed")
    assert failure["error_type"] == "RuntimeError"
    assert failure["error_message"] == "model unavailable"
    assert failure["partial_metrics"] == {}
    assert any("exception" in record for record in records)

