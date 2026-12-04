"""Run one recording through the production pipeline and compare Qwen with Olmo."""

import argparse
import json
import logging
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.audits import run as run_production_pipeline
from app.classification.role_classifier import RoleClassifier
from app.classification.role_schema import RoleEnrichedTranscript
from app.core.config import get_settings
from app.core.logging import pipeline_context, pipeline_event, pipeline_stage, setup_logging
from app.diarization.speaker_wise_schema import SpeakerWiseDiarizedTranscript
from app.evaluation.olmo_client import OlmoKpiClient, OlmoRoleClient
from app.kpi_validation.config import M5Config
from app.kpi_validation.schema import M5ValidationResult
from app.kpi_validation.validator import FullConversationKPIValidator
from app.reporting.excel_reporter import ExcelViolationReporter


def _flush_logs() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def _pipeline_records(log_dir: Path, job_id: str):
    _flush_logs()
    records = []
    paths = sorted(log_dir.glob("pipeline.log*"), key=lambda path: path.stat().st_mtime)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("job_id") == job_id:
                records.append(record)
    return records


def _write_jsonl(path: Path, records) -> None:
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")


def _stage_latencies(records):
    return {
        record.get("stage"): record.get("latency_seconds")
        for record in records
        if record.get("event") == "stage_completed"
    }


def _comparison(baseline_role, olmo_role, baseline_kpi, olmo_kpi, baseline_records, olmo_records):
    base_roles = {item.speaker_id: item.role for item in baseline_role.speaker_roles}
    olmo_roles = {item.speaker_id: item.role for item in olmo_role.speaker_roles}
    role_ids = sorted(set(base_roles) | set(olmo_roles))
    role_matches = sum(base_roles.get(speaker) == olmo_roles.get(speaker) for speaker in role_ids)

    base_kpis = {item.kpi_name: item for item in baseline_kpi.kpi_results}
    olmo_kpis = {item.kpi_name: item for item in olmo_kpi.kpi_results}
    kpi_names = sorted(set(base_kpis) | set(olmo_kpis))
    verdict_matches = sum(
        base_kpis.get(name) is not None
        and olmo_kpis.get(name) is not None
        and base_kpis[name].verdict == olmo_kpis[name].verdict
        for name in kpi_names
    )

    def kpi_details(items):
        return {
            name: {
                "verdict": item.verdict,
                "confidence": item.confidence,
                "manual_review_required": item.manual_review_required,
                "evidence_count": len(item.evidence),
                "counter_evidence_count": len(item.counter_evidence),
            }
            for name, item in items.items()
        }

    return {
        "accuracy": {
            "measured_accuracy_available": False,
            "reason": "No labeled ground-truth transcript, speaker roles, or KPI verdicts were supplied.",
            "cross_model_role_agreement": round(role_matches / len(role_ids), 4) if role_ids else None,
            "cross_model_kpi_verdict_agreement": round(verdict_matches / len(kpi_names), 4) if kpi_names else None,
            "warning": "Cross-model agreement and model confidence are not ground-truth accuracy.",
        },
        "latency_seconds": {
            "current_pipeline_stages": _stage_latencies(baseline_records),
            "olmo_llm_and_report_stages": _stage_latencies(olmo_records),
            "current_pipeline_total": next(
                (item.get("total_latency_seconds") for item in baseline_records if item.get("event") == "audit_completed"),
                None,
            ),
            "olmo_evaluation_total": next(
                (item.get("total_latency_seconds") for item in olmo_records if item.get("event") == "audit_completed"),
                None,
            ),
        },
        "role_comparison": {
            speaker: {"current": base_roles.get(speaker), "olmo": olmo_roles.get(speaker)}
            for speaker in role_ids
        },
        "kpi_comparison": {
            "current": kpi_details(base_kpis),
            "olmo": kpi_details(olmo_kpis),
        },
        "quality": {
            "current_transcript": baseline_kpi.input_quality.model_dump(),
            "current_manual_review_required": baseline_kpi.manual_review_required,
            "olmo_manual_review_required": olmo_kpi.manual_review_required,
            "current_evidence_integrity_issues": baseline_kpi.evidence_integrity_issues,
            "olmo_evidence_integrity_issues": olmo_kpi.evidence_integrity_issues,
        },
        "experiment_limitations": [
            "Both LLMs use the same diarization and STT output, isolating the role/KPI model comparison.",
            "Olmo uses a compact equivalent KPI instruction because its API limits prompts to 10,000 characters.",
            "Olmo exposes no token counts, so only wall-clock latency and character counts are available.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--olmo-url", default="http://122.170.2.205:7090")
    parser.add_argument("--reuse-evaluation-dir", type=Path)
    args = parser.parse_args()
    audio = args.audio.resolve()
    if not audio.is_file():
        parser.error(f"Audio file not found: {audio}")

    settings = get_settings()
    setup_logging(log_level=settings.LOG_LEVEL)
    evaluation_id = (args.reuse_evaluation_dir.name if args.reuse_evaluation_dir
                     else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    evaluation_dir = (args.reuse_evaluation_dir.resolve() if args.reuse_evaluation_dir
                      else settings.output_dir / "model_evaluations" / evaluation_id)
    baseline_dir = evaluation_dir / "current_model"
    olmo_dir = evaluation_dir / "olmo_3_7b"
    olmo_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_evaluation_dir:
        baseline_job = json.loads((baseline_dir / "job.json").read_text(encoding="utf-8"))
        baseline_job_id = baseline_job["id"]
        print(f"Reusing completed baseline job {baseline_job_id} from {evaluation_dir}")
    else:
        baseline_dir.mkdir(parents=True)
        baseline_job_id = str(uuid4())
        baseline_source = baseline_dir / f"source{audio.suffix.lower()}"
        shutil.copy2(audio, baseline_source)
        baseline_job = {
            "id": baseline_job_id,
            "name": audio.name,
            "size": baseline_source.stat().st_size,
            "created": datetime.now(timezone.utc).isoformat(),
            "status": "Queued",
            "stage": 0,
        }
        (baseline_dir / "job.json").write_text(json.dumps(baseline_job), encoding="utf-8")
        print(f"Evaluation directory: {evaluation_dir}")
        print(f"Running complete current-model pipeline as job {baseline_job_id}")
        run_production_pipeline(baseline_dir, baseline_source, baseline_job)
        baseline_job = json.loads((baseline_dir / "job.json").read_text(encoding="utf-8"))
    if baseline_job["status"] != "Complete":
        print(f"Current pipeline failed: {baseline_job.get('error')}")
        return 2

    transcript_path = baseline_dir / "transcript" / f"{baseline_job_id}.json"
    role_path = baseline_dir / "roles" / f"{baseline_job_id}.json"
    kpi_path = baseline_dir / f"{baseline_job_id}_m5_validation.json"
    transcript = SpeakerWiseDiarizedTranscript.model_validate_json(transcript_path.read_text(encoding="utf-8"))
    baseline_role = RoleEnrichedTranscript.from_json(role_path)
    baseline_kpi = M5ValidationResult.from_json(kpi_path)

    olmo_job_id = f"{baseline_job_id}-olmo"
    olmo_started = perf_counter()
    role_client = OlmoRoleClient(args.olmo_url, settings.LLM_TIMEOUT)
    kpi_client = OlmoKpiClient(args.olmo_url, settings.LLM_TIMEOUT)
    olmo_config = M5Config(
        llm_base_url=args.olmo_url,
        llm_model="Olmo-3-7B-Instruct",
        llm_timeout=settings.LLM_TIMEOUT,
        context_limit=10_000,
        max_prompt_budget=10_000,
        max_generation_tokens=1024,
    )

    print(f"Running Olmo role and KPI evaluation as job {olmo_job_id}")
    with pipeline_context(job_id=olmo_job_id):
        pipeline_event(
            "audit_started",
            comparison_mode=True,
            shared_upstream_job_id=baseline_job_id,
            model="Olmo-3-7B-Instruct",
            prompt_limit_characters=10_000,
        )
        try:
            with pipeline_stage("olmo_role_classification") as metrics:
                olmo_role, olmo_role_path, _ = RoleClassifier(
                    llm_client=role_client, output_dir=olmo_dir / "roles"
                ).classify_transcript(
                    transcript,
                    recording_id_override=olmo_job_id,
                    overwrite=True,
                )
                if role_client.api.last_prompt_characters == 0:
                    raise RuntimeError("Olmo role generation failed and the classifier returned fallback roles")
                metrics.update(
                    model=role_client.model,
                    request_latency_seconds=role_client.api.last_latency_seconds,
                    prompt_characters=role_client.api.last_prompt_characters,
                    response_characters=role_client.api.last_response_characters,
                    roles=dict(Counter(item.role for item in olmo_role.speaker_roles)),
                    confidence_levels=dict(Counter(item.confidence_level for item in olmo_role.speaker_roles)),
                    manual_review_required=olmo_role.requires_manual_review,
                )

            with pipeline_stage("olmo_kpi_validation") as metrics:
                olmo_kpi, olmo_kpi_path = FullConversationKPIValidator(
                    config=olmo_config, llm_client=kpi_client
                ).validate_file(olmo_role_path, output_dir=olmo_dir, overwrite=True)
                metrics.update(
                    model=kpi_client.model,
                    prompt_variant=kpi_client.prompt_variant,
                    request_latency_seconds=kpi_client.api.last_latency_seconds,
                    prompt_characters=kpi_client.api.last_prompt_characters,
                    response_characters=kpi_client.api.last_response_characters,
                    request_status=olmo_kpi.processing_metadata.request_status,
                    verdicts=dict(Counter(item.verdict for item in olmo_kpi.kpi_results)),
                    average_confidence=round(
                        sum(item.confidence for item in olmo_kpi.kpi_results) / len(olmo_kpi.kpi_results), 4
                    ) if olmo_kpi.kpi_results else None,
                    manual_review_required=olmo_kpi.manual_review_required,
                    evidence_integrity_issues=olmo_kpi.evidence_integrity_issues,
                )
                if olmo_kpi.processing_metadata.request_status != "SUCCESS":
                    raise RuntimeError(f"Olmo KPI request status: {olmo_kpi.processing_metadata.request_status}")

            with pipeline_stage("olmo_excel_report") as metrics:
                report_path = olmo_dir / "report.xlsx"
                ExcelViolationReporter(output_path=report_path).generate_report(olmo_kpi)
                metrics.update(report_path=str(report_path), report_size_bytes=report_path.stat().st_size)
            pipeline_event(
                "audit_completed",
                total_latency_seconds=round(perf_counter() - olmo_started, 3),
                shared_upstream_job_id=baseline_job_id,
            )
        except Exception as exc:
            pipeline_event(
                "audit_failed",
                level=logging.ERROR,
                total_latency_seconds=round(perf_counter() - olmo_started, 3),
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            logging.getLogger("call_audit.pipeline").exception("Olmo evaluation failed")
            print(f"Olmo evaluation failed: {exc}")
            return 3

    baseline_records = _pipeline_records(settings.logs_dir, baseline_job_id)
    olmo_records = _pipeline_records(settings.logs_dir, olmo_job_id)
    _write_jsonl(evaluation_dir / "current_model_pipeline.jsonl", baseline_records)
    _write_jsonl(evaluation_dir / "olmo_pipeline.jsonl", olmo_records)
    comparison = _comparison(
        baseline_role, olmo_role, baseline_kpi, olmo_kpi, baseline_records, olmo_records
    )
    comparison.update({
        "evaluation_id": evaluation_id,
        "source_audio": str(audio),
        "current_job_id": baseline_job_id,
        "olmo_job_id": olmo_job_id,
        "current_outputs": str(baseline_dir),
        "olmo_outputs": str(olmo_dir),
    })
    comparison_path = evaluation_dir / "comparison.json"
    comparison_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Comparison written to {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

