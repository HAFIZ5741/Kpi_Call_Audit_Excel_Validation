"""Local dashboard API for single-recording audit runs."""
import json
import logging
import re
import shutil
from collections import Counter
from collections.abc import AsyncIterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from app.core.config import get_settings
from app.kpi_validation.schema import M5ValidationResult
from app.reporting.assessment import assess, workflow_review
from app.core.logging import pipeline_context, pipeline_event, pipeline_stage

router = APIRouter(prefix="/api/audits")
worker = ThreadPoolExecutor(max_workers=1)
logger = logging.getLogger(__name__)
MAX_BYTES = 100 * 1024 * 1024


def root():
    return get_settings().output_dir / "dashboard"


def save(folder, job, **changes):
    job.update(changes)
    temp = folder / "job.tmp"
    temp.write_text(json.dumps(job), encoding="utf-8")
    temp.replace(folder / "job.json")


def stage_files(folder, job):
    """Map public artifact keys to worker outputs and their CLI destinations."""
    from app.kpi_validation.config import get_m5_config

    settings = get_settings()
    job_id = str(UUID(job["id"]))
    stem = re.sub(r"[^\w.-]", "_", Path(job["name"]).stem)[:80]
    basename = f"{stem}__{job_id}"
    stages = {
        "diarization": (settings.speaker_diarization_dir, settings.speaker_diarization_dir),
        "transcript": (folder / "transcript", settings.speaker_wise_bodhan_dir),
        "roles": (folder / "roles", settings.ai_role_classification_dir),
        "kpi": (folder, get_m5_config().results_dir),
    }
    for stage, (source_dir, export_dir) in stages.items():
        suffixes = ["_m5_validation.json"] if stage == "kpi" else [".json", ".txt"]
        for suffix in suffixes:
            key = stage + Path("file" + suffix).suffix
            yield key, source_dir / (job_id + suffix), export_dir / (basename + suffix)


def export_stage_files(folder, job):
    for _, source, destination in stage_files(folder, job):
        if source.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_name(destination.name + ".tmp")
            shutil.copyfile(source, temp)
            temp.replace(destination)


def _format_time(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    if m > 0:
        return f"{seconds:.2f}s ({int(m)}min {int(s)}s)"
    return f"{seconds:.2f}s"


def run(folder, source, job):
    """Run one audit with job context attached to every component log."""
    with pipeline_context(job_id=job["id"]):
        _run_pipeline(folder, source, job)


def _run_pipeline(folder, source, job):
    started = perf_counter()
    timings = {}
    rec_name = job.get("name", job["id"])
    print(f"\n{'=' * 75}")
    print(f"[AUDIT START] Processing recording: {rec_name} (Job ID: {job['id']})")
    print(f"{'=' * 75}")
    pipeline_event(
        "audit_started",
        recording_name=rec_name,
        source_extension=source.suffix.lower(),
        source_size_bytes=source.stat().st_size,
        evaluation_note="Quality metrics and model confidence are proxies; measured accuracy requires ground-truth labels.",
    )
    try:
        # Stage 0: Audio preprocessing
        save(folder, job, stage=0, status="Processing")
        t0 = perf_counter()
        from app.audio.preprocess import preprocess_audio
        with pipeline_stage("audio_preprocessing", source_size_bytes=source.stat().st_size) as metrics:
            audio = preprocess_audio(source, folder / "audio", job["id"] + ".wav")
            metrics.update(
                output_size_bytes=audio.stat().st_size,
                sample_rate_hz=16000,
                channels=1,
                codec="pcm_s16le",
            )
        timings["audio_preprocessing"] = perf_counter() - t0
        print(f"[TIMING] Audio preprocessing completed in: {_format_time(timings['audio_preprocessing'])}")

        # Stage 1: Diarization & Speech-to-text
        save(folder, job, stage=1)
        t1 = perf_counter()
        from app.diarization.speaker_wise_transcriber import SpeakerWiseTranscriber
        with pipeline_stage("diarization_and_stt") as metrics:
            transcript = SpeakerWiseTranscriber().process_recording(audio, output_dir=folder / "transcript")
            metrics.update(
                status=transcript.status,
                recording_duration_seconds=transcript.duration,
                processing_time_seconds=transcript.processing_time_seconds,
                diarization_time_seconds=transcript.diarization_time_seconds,
                transcription_time_seconds=transcript.transcription_time_seconds,
                speakers_detected=transcript.num_speakers_detected,
                turns_total=transcript.total_turns_extracted,
                turns_successful=transcript.successful_transcriptions,
                turns_empty=transcript.empty_transcriptions,
                turns_failed=transcript.failed_transcriptions,
                turn_success_rate=round(
                    transcript.successful_transcriptions / transcript.total_turns_extracted, 4
                ) if transcript.total_turns_extracted else 0.0,
                total_words=transcript.total_words,
                overlapping_segments=transcript.overlapping_segments_count,
                overlapping_pairs=transcript.overlapping_pairs_count,
                overlap_rate=round(
                    transcript.overlapping_segments_count / transcript.total_turns_extracted, 4
                ) if transcript.total_turns_extracted else 0.0,
                processing_real_time_factor=round(
                    transcript.processing_time_seconds / transcript.duration, 4
                ) if transcript.duration else None,
                warnings=transcript.warnings,
                diarization_provider=transcript.diarization_provider,
                diarization_model=transcript.diarization_model,
                stt_provider=transcript.stt_provider,
                stt_model=transcript.stt_model,
            )
            if transcript.status == "FAILED" or not transcript.segments:
                raise ValueError("No usable speaker transcript was produced.")
        timings["diarization_and_stt"] = perf_counter() - t1
        print(f"[TIMING] Speaker diarization & STT completed in: {_format_time(timings['diarization_and_stt'])}")

        # Stage 2: AI Speaker-role classification
        save(folder, job, stage=2)
        t2 = perf_counter()
        from app.classification.role_classifier import RoleClassifier
        with pipeline_stage("role_classification") as metrics:
            enriched, path, _ = RoleClassifier(output_dir=folder / "roles").classify_transcript(transcript)
            confidence_counts = Counter(role.confidence_level for role in enriched.speaker_roles)
            role_counts = Counter(role.role for role in enriched.speaker_roles)
            metrics.update(
                model=enriched.classification_model,
                speakers=enriched.num_speakers_detected,
                roles=dict(role_counts),
                confidence_levels=dict(confidence_counts),
                manual_review_required=enriched.requires_manual_review,
                manual_review_speakers=sum(role.requires_manual_review for role in enriched.speaker_roles),
                review_reasons=enriched.review_reasons,
                assignments=[
                    {
                        "speaker_id": role.speaker_id,
                        "role": role.role,
                        "confidence": role.confidence_level,
                        "manual_review_required": role.requires_manual_review,
                    }
                    for role in enriched.speaker_roles
                ],
            )
        timings["role_classification"] = perf_counter() - t2
        print(f"[TIMING] AI speaker-role classification completed in: {_format_time(timings['role_classification'])}")

        # Stage 3: KPI validation
        save(folder, job, stage=3)
        t3 = perf_counter()
        from app.kpi_validation.validator import FullConversationKPIValidator
        with pipeline_stage("kpi_validation") as metrics:
            result, _ = FullConversationKPIValidator().validate_file(path, output_dir=folder)
            metadata = result.processing_metadata
            quality = result.input_quality
            verdict_counts = Counter(item.verdict for item in result.kpi_results)
            verification_counts = Counter(
                evidence.quote_verification_status
                for item in result.kpi_results
                for evidence in item.evidence + item.counter_evidence
            )
            evidence_total = sum(verification_counts.values())
            verified_evidence = sum(
                count for status, count in verification_counts.items() if status.startswith("VERIFIED")
            )
            metrics.update(
                model=result.model_name,
                prompt_version=result.prompt_version,
                request_status=metadata.request_status,
                model_request_latency_seconds=metadata.request_latency_seconds,
                prompt_tokens=metadata.prompt_tokens,
                completion_tokens=metadata.completion_tokens,
                total_tokens=metadata.total_tokens,
                context_limit=metadata.context_limit,
                input_context_utilization_percent=metadata.input_context_utilization_percent,
                total_context_utilization_percent=metadata.total_context_utilization_percent,
                token_usage_source=metadata.token_usage_source,
                transcript_quality={
                    "total_segments": quality.total_segments,
                    "total_speakers": quality.total_speakers,
                    "unknown_speakers": quality.unknown_speaker_count,
                    "unknown_role_segments": quality.unknown_role_segments_count,
                    "overlapping_segments": quality.overlapping_segment_count,
                    "empty_segments": quality.empty_segment_count,
                    "flags": quality.transcript_quality_flags,
                },
                verdicts=dict(verdict_counts),
                evidence_verification=dict(verification_counts),
                evidence_verification_rate=round(verified_evidence / evidence_total, 4)
                if evidence_total else None,
                average_kpi_confidence=round(
                    sum(item.confidence for item in result.kpi_results) / len(result.kpi_results), 4
                ) if result.kpi_results else None,
                confirmed_violations=result.confirmed_violation_count,
                insufficient_evidence=result.insufficient_evidence_count,
                evidence_integrity_issues=result.evidence_integrity_issues,
                manual_review_required=result.manual_review_required,
                review_reasons=result.review_reasons,
                kpis=[
                    {
                        "name": item.kpi_name,
                        "verdict": item.verdict,
                        "confidence": item.confidence,
                        "evidence_count": len(item.evidence),
                        "counter_evidence_count": len(item.counter_evidence),
                        "manual_review_required": item.manual_review_required,
                        "review_reason": item.review_reason,
                    }
                    for item in result.kpi_results
                ],
            )
            if metadata.request_status != "SUCCESS":
                if metadata.request_status == "PARTIAL":
                    save(folder, job, review=True, results=[
                        {"name": item.kpi_name, "verdict": "PROCESSING_FAILED"
                         if item.processing_status == "PROCESSING_FAILED" else item.verdict}
                        for item in result.kpi_results
                    ])
                raise ValueError(metadata.error_message or f"KPI inference failed ({metadata.request_status}).")
        timings["kpi_validation"] = perf_counter() - t3
        print(f"[TIMING] KPI validation completed in: {_format_time(timings['kpi_validation'])}")

        # Stage 4: Excel report generation
        save(folder, job, stage=4)
        t4 = perf_counter()
        from app.reporting.excel_reporter import ExcelViolationReporter
        upstream_review = enriched.requires_manual_review or transcript.status == "PARTIAL"
        ExcelViolationReporter(output_path=folder / "report.xlsx").generate_report(result, upstream_review=upstream_review)
        try:
            ExcelViolationReporter().generate_report(result, upstream_review=upstream_review)
        except Exception:
            logger.exception("Consolidated Excel update failed for job %s", job["id"])
            job["report_warning"] = (
                "Your individual report is ready. The consolidated workbook could not be updated. "
                "Close it if open and run generate_violation_report.py with this job's M5 JSON."
            )
        timings["excel_report"] = perf_counter() - t4
        print(f"[TIMING] Excel report generation completed in: {_format_time(timings['excel_report'])}")

        review_required = result.manual_review_required or upstream_review
        save(folder, job, status="Complete", review=review_required, upstream_review=upstream_review,
             results=[{"name": item.kpi_name, "verdict": item.verdict} for item in result.kpi_results])
        pipeline_event(
            "audit_completed",
            status="Complete",
            total_latency_seconds=round(perf_counter() - started, 3),
            stage_latencies_seconds={name: round(value, 3) for name, value in timings.items()},
            pipeline_real_time_factor=round((perf_counter() - started) / transcript.duration, 4)
            if transcript.duration else None,
            manual_review_required=review_required,
        )
    except Exception as exc:
        logger.exception("Audit %s failed", job["id"])
        pipeline_event(
            "audit_failed",
            level=logging.ERROR,
            status="Failed",
            total_latency_seconds=round(perf_counter() - started, 3),
            completed_stage_latencies_seconds={name: round(value, 3) for name, value in timings.items()},
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        message = (f"Missing Python dependency: {exc.name}. Install the backend requirements."
                   if isinstance(exc, ModuleNotFoundError) else
                   str(exc) if "KPI" in str(exc) else
                   "Check the recording, service configuration, and backend log, then upload again.")
        save(folder, job, status="Failed", error=message)
    finally:
        try:
            export_stage_files(folder, job)
        except OSError:
            logger.exception("Could not export stage files for %s", job["id"])
        total_time = perf_counter() - started
        print(f"\n{'=' * 75}")
        print(f"PIPELINE TIMING BREAKDOWN: {rec_name}")
        print(f"{'=' * 75}")
        if "audio_preprocessing" in timings:
            print(f"  1. Audio Preprocessing:              {_format_time(timings['audio_preprocessing'])}")
        if "diarization_and_stt" in timings:
            print(f"  2. Speaker Diarization & STT:        {_format_time(timings['diarization_and_stt'])}")
        if "role_classification" in timings:
            print(f"  3. AI Speaker-Role Classification:   {_format_time(timings['role_classification'])}")
        if "kpi_validation" in timings:
            print(f"  4. KPI Compliance Validation:        {_format_time(timings['kpi_validation'])}")
        if "excel_report" in timings:
            print(f"  5. Excel Report Generation:          {_format_time(timings['excel_report'])}")
        print(f"{'-' * 75}")
        print(f"  TOTAL PROCESS TIME FOR {rec_name} = {_format_time(total_time)}")
        print(f"{'=' * 75}\n")
        logger.info("Timing | Audit %s total elapsed %.2f s (%s)",
                    job["id"], total_time, job["status"])


def mark_interrupted():
    for path in root().glob("*/job.json"):
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["status"] in {"Queued", "Processing"}:
            previous_status = job["status"]
            save(path.parent, job, status="Failed", error="The backend restarted. Upload the recording again.")


def saved_result(folder, job):
    paths = (path for key, src, dst in stage_files(folder, job) if key == "kpi.json" for path in (src, dst))
    for path in paths:
        try:
            result = M5ValidationResult.from_json(path)
        except (OSError, ValueError):
            continue
        if result.recording_id == job["id"]:
            return result
    return None


def project_job(folder, job):
    if job["status"] not in {"Complete", "Failed"}:
        return job
    result = saved_result(folder, job)
    assessment = assess(result, job=job)
    projected = {**job, **assessment}
    if result:
        projected["results"] = [{"name": k.kpi_name, "verdict": k.verdict} for k in result.kpi_results]
    return projected


@router.get("")
def list_jobs():
    jobs = [project_job(p.parent, json.loads(p.read_text(encoding="utf-8"))) for p in root().glob("*/job.json")]
    return sorted(jobs, key=lambda j: j["created"], reverse=True)


class QueuedAudit(BaseModel):
    id: UUID
    name: str
    size: int
    created: datetime
    status: str
    stage: int


class ExternalQueuedAudit(QueuedAudit):
    status_url: str
    results_url: str
    stage_status_url: str
    stage_results: dict[str, str]


class AuditStatus(BaseModel):
    id: UUID
    name: str
    status: str
    stage: int
    stage_name: str
    completed_stages: list[str]
    results_url: str
    error: str | None = None


class StageResult(BaseModel):
    status: str
    data: dict | None = None
    download_url: str | None = None


class AuditResults(BaseModel):
    job_id: UUID
    recording_name: str
    status: str
    results: dict[str, StageResult]


@router.post(
    "", status_code=202, summary="Upload an audio recording for audit (raw dashboard upload)",
    responses={
        202: {"description": "Recording saved and queued for processing.", "model": QueuedAudit},
        400: {"description": "The recording is empty."},
        413: {"description": "The recording exceeds 104,857,600 bytes."},
        415: {"description": "Unsupported filename extension or Content-Type."},
        422: {"description": "The required filename query parameter is missing."},
    },
    openapi_extra={"requestBody": {
        "required": True,
        "description": "Choose the recording to send as raw bytes (maximum 100 MiB).",
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }},
)
async def upload(request: Request, filename: str = Query(
    ..., description="Original audio filename including its extension.", examples=["call.mp3"],
)):
    """In **Try it out**, enter the filename and choose its audio file under **Request body**.
    Send WAV, MP3, MPEG, M4A, FLAC or OGG bytes with Content-Type
    `application/octet-stream`. A 202 response means the recording is queued.
    """
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send a binary audio recording.")
    return await _queue_recording(filename, request.stream())


@router.post(
    "/upload", status_code=202, summary="Upload an audio recording as a multipart file",
    responses={
        202: {"description": "Recording queued. Poll status_url or results_url.", "model": ExternalQueuedAudit},
        400: {"description": "Empty recording or malformed multipart request."},
        413: {"description": "The recording exceeds 104,857,600 bytes."},
        415: {"description": "Unsupported filename extension."},
        422: {"description": "The required file field is missing or invalid."},
    },
)
async def upload_multipart(file: UploadFile = File(..., description="Original audio recording")):
    """Choose a WAV, MP3, MPEG, M4A, FLAC or OGG file (100 MiB maximum).
    The multipart file supplies the filename. HTTP 202 returns the queued audit job.
    """
    async def file_chunks():
        while chunk := await file.read(1024 * 1024):
            yield chunk

    job = await _queue_recording(file.filename or "", file_chunks())
    url = f"/api/audits/{job['id']}"
    return {**job, "status_url": url, "results_url": f"{url}/results",
            "stage_status_url": f"{url}/status",
            "stage_results": {name: f"{url}/results/{slug}" for name, slug in STAGE_SLUGS.items()}}


async def _queue_recording(filename: str, chunks: AsyncIterable[bytes]):
    name = Path(filename).name
    extension = Path(name).suffix.lower()
    if extension not in {".mp3", ".mpeg", ".wav", ".m4a", ".flac", ".ogg"}:
        raise HTTPException(415, "Choose a WAV, MP3, MPEG, M4A, FLAC, or OGG recording.")
    job_id = str(uuid4())
    folder = root() / job_id
    folder.mkdir(parents=True)
    source = folder / ("source" + extension)
    size = 0
    try:
        with source.open("xb") as target:
            async for chunk in chunks:
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Maximum recording size is 100 MB.")
                target.write(chunk)
        if not size:
            raise HTTPException(400, "The recording is empty.")
    except BaseException:
        source.unlink(missing_ok=True)
        folder.rmdir()
        raise
    job = dict(id=job_id, name=name, size=size, created=datetime.now(timezone.utc).isoformat(),
               status="Queued", stage=0)
    save(folder, job)
    with pipeline_context(job_id=job_id):
        pipeline_event(
            "upload_accepted",
            recording_name=name,
            source_extension=extension,
            source_size_bytes=size,
            queue_depth=getattr(worker, "_work_queue").qsize(),
        )
    worker.submit(run, folder, source, job.copy())
    return job


STAGES = ("audio_preprocessing", "diarization_transcription", "speaker_role_classification",
          "kpi_validation", "excel_report")
RESULT_KEYS = {"transcript.json": 1, "roles.json": 2, "kpi.json": 3}
STAGE_SLUGS = {
    "diarization_transcription": "diarization",
    "speaker_role_classification": "classification",
    "kpi_validation": "kpi-validation",
}


def _read_job(job_id: UUID):
    folder = root() / str(job_id)
    try:
        return folder, json.loads((folder / "job.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(404, "Audit job not found.") from None


@router.get("/{job_id}", response_model=AuditStatus, responses={404: {"description": "Unknown job"}})
def audit_status(job_id: UUID):
    """Poll the persisted audit state and zero-based stage. Complete and Failed are terminal."""
    _, job = _read_job(job_id)
    stage = STAGES[job["stage"]]
    return {**job, "stage_name": stage, "results_url": f"/api/audits/{job_id}/results",
            "completed_stages": STAGES if job["status"] == "Complete" else STAGES[:job["stage"]],
            "error": f"Audit stopped during {stage}." if job["status"] == "Failed" else None}


@router.get("/{job_id}/results", response_model=AuditResults, responses={
    202: {"model": AuditResults, "description": "Queued or processing. Poll again."},
    404: {"description": "Unknown job"},
})
def audit_results(job_id: UUID, response: Response):
    """Read saved AI artifacts. Finished stages are available while later stages run.
    Missing or unreadable artifacts have null data. Failed jobs may include partial evidence.
    """
    folder, job = _read_job(job_id)
    status = job["status"]
    active = status in {"Queued", "Processing"}
    response.headers["Cache-Control"] = "no-store"
    if active:
        response.status_code = 202
    results = {}
    for key, path, _ in stage_files(folder, job):
        if key not in RESULT_KEYS:
            continue
        index = RESULT_KEYS[key]
        failed_here = status == "Failed" and index == job["stage"]
        if status == "Queued" or (active and index >= job["stage"]):
            result = StageResult(status="Processing" if status == "Processing" and index == job["stage"] else "Pending")
        elif status == "Failed" and index > job["stage"]:
            result = StageResult(status="Skipped")
        else:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Invalid artifact")
            except FileNotFoundError:
                result = StageResult(status="Failed" if failed_here else "Missing")
            except (OSError, ValueError):
                result = StageResult(status="Failed" if failed_here else "Unreadable")
            else:
                outcome = "Failed" if failed_here else "Complete"
                if key == "transcript.json" and data.get("status") in {"PARTIAL", "FAILED"}:
                    outcome = "Failed" if failed_here or data["status"] == "FAILED" else "Partial"
                if key == "kpi.json":
                    request_status = (data.get("processing_metadata") or {}).get("request_status")
                    if request_status == "PARTIAL":
                        outcome = "Partial"
                    elif request_status and request_status != "SUCCESS":
                        outcome = "Failed"
                result = StageResult(status=outcome, data=data, download_url=f"/api/audits/{job_id}/files/{key}")
        results[STAGES[index]] = result
    if status == "Complete" and any(item.status != "Complete" for item in results.values()):
        status = "Partial"
    return AuditResults(job_id=job_id, recording_name=job["name"], status=status, results=results)


class StageAvailability(BaseModel):
    status: str
    result_available: bool
    result_url: str


class StageStatusResponse(BaseModel):
    job_id: UUID
    overall_status: str
    stages: dict[str, StageAvailability]


class StagePending(BaseModel):
    job_id: UUID
    stage: str
    status: str
    retry_after_seconds: int


def _external_job_id(job_id: str) -> UUID:
    try:
        return UUID(job_id)
    except ValueError:
        raise HTTPException(404, "Audit job not found.") from None


@router.get("/{job_id}/status", response_model=StageStatusResponse,
            responses={404: {"description": "Unknown or invalid job ID"}})
def stage_status(job_id: str, response: Response):
    """Poll stage availability separately after upload. A result becomes available after
    its file is persisted and the worker advances past that stage.
    Earlier results remain available if a later stage fails.
    """
    identifier = _external_job_id(job_id)
    snapshot = audit_results(identifier, Response())
    response.headers["Cache-Control"] = "no-store"
    return StageStatusResponse(
        job_id=identifier, overall_status=snapshot.status,
        stages={name: StageAvailability(
            status=result.status,
            result_available=result.data is not None and result.status in {"Complete", "Partial"},
            result_url=f"/api/audits/{identifier}/results/{STAGE_SLUGS[name]}",
        ) for name, result in snapshot.results.items()},
    )


def _stage_json(job_id: str, stage: str):
    identifier = _external_job_id(job_id)
    result = audit_results(identifier, Response()).results[stage]
    headers = {"Cache-Control": "no-store"}
    if result.status in {"Pending", "Processing"}:
        pending = StagePending(job_id=identifier, stage=stage, status=result.status, retry_after_seconds=3)
        return JSONResponse(pending.model_dump(mode="json"), status_code=202,
                            headers={**headers, "Retry-After": "3"})
    if result.status not in {"Complete", "Partial"} or result.data is None:
        raise HTTPException(500, f"{stage}: {result.status}. Check job status and backend logs.",
                            headers=headers)
    return JSONResponse(result.data, headers=headers)


STAGE_RESPONSES = {
    202: {"model": StagePending, "description": "Stage pending or processing. Retry after 3 seconds."},
    404: {"description": "Unknown or invalid job ID"},
    500: {"description": "Stage failed, skipped, or its saved output is missing or unreadable."},
}


@router.get("/{job_id}/results/diarization", response_model=dict, responses=STAGE_RESPONSES)
def diarization_result(job_id: str):
    """Return the complete saved diarization + STT JSON as soon as that stage finishes.
    Poll again on HTTP 202. HTTP 200 preserves all original fields, including partial transcription status.
    """
    return _stage_json(job_id, "diarization_transcription")


@router.get("/{job_id}/results/classification", response_model=dict, responses=STAGE_RESPONSES)
def classification_result(job_id: str):
    """Return the complete saved role classification JSON while KPI validation continues.
    Poll again on HTTP 202. Includes original roles, confidence, reasoning and enriched segments.
    """
    return _stage_json(job_id, "speaker_role_classification")


@router.get("/{job_id}/results/kpi-validation", response_model=dict, responses=STAGE_RESPONSES)
def kpi_validation_result(job_id: str):
    """Return the complete saved M5 JSON after validation, including persisted partial results.
    Poll again on HTTP 202. Original verdicts, evidence and metadata are retained.
    """
    return _stage_json(job_id, "kpi_validation")


@router.get("/{job_id}/files/{key}", description="Download a saved artifact. AI JSON keys: transcript.json, roles.json and kpi.json.")
def download_stage_file(job_id: UUID, key: str):
    folder = root() / str(job_id)
    metadata = folder / "job.json"
    if metadata.is_file():
        job = json.loads(metadata.read_text(encoding="utf-8"))
        for artifact_key, source, _ in stage_files(folder, job):
            if artifact_key == key and source.is_file():
                return FileResponse(source, filename=f"{Path(job['name']).stem}_{key}")
    raise HTTPException(404, "Audit file is unavailable.")


def excel_download(reporter, rows, filename):
    with TemporaryDirectory() as directory:
        path = reporter.write_workbook(rows, Path(directory) / "report.xlsx")
        headers = FileResponse(path, filename=filename).headers
        return Response(path.read_bytes(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": headers["Content-Disposition"], "Cache-Control": "no-store"})


def download_rows(reporter, folder, job):
    result = saved_result(folder, job)
    if result:
        upstream = workflow_review(job, result)
        return reporter.extract_violation_rows(result, upstream_review=upstream)
    assessment = assess(None, job=job)
    return [{"Recording ID": job["id"], "AI Verdict": assessment["assessment_status"],
             "Call Assessment": assessment["assessment_summary"],
             "Confirmed Count": assessment["confirmed_violation_count"],
             "Insufficient Count": assessment["insufficient_evidence_count"],
             "KPI Results": ", ".join(f"{r['name']} ({r['verdict']})" for r in job.get("results", [])
                                      if isinstance(r, dict) and "name" in r and "verdict" in r),
             "Manual Review Status": "REVIEW_REQUIRED" if assessment["manual_review_required"] else "NOT_REQUIRED",
             "Review Warnings": "\n".join(assessment["review_reasons"])}]


@router.get("/reports/all")
def download_all_reports():
    from app.reporting.excel_reporter import ExcelViolationReporter

    reporter = ExcelViolationReporter()
    rows = reporter.read_existing_report(reporter.output_path)
    jobs = {}
    for path in root().glob("*/job.json"):
        job = json.loads(path.read_text(encoding="utf-8"))
        if job["status"] == "Complete":
            jobs[job["id"]] = (path.parent, job)
    rows = reporter.project_historical_rows([r for r in rows if r["Recording ID"] not in jobs])
    for folder, job in jobs.values():
        rows.extend(download_rows(reporter, folder, job))
    return excel_download(reporter, rows, "All_Call_Reports.xlsx")


@router.get("/{job_id}/report")
def download(job_id: UUID):
    folder = root() / str(job_id)
    path = folder / "job.json"
    if not path.is_file():
        raise HTTPException(404, "Recording not found.")
    job = json.loads(path.read_text(encoding="utf-8"))
    if job["status"] != "Complete":
        raise HTTPException(404, "Report is unavailable.")
    from app.reporting.excel_reporter import ExcelViolationReporter

    reporter = ExcelViolationReporter()
    return excel_download(reporter, download_rows(reporter, folder, job), Path(job["name"]).stem + "-audit.xlsx")
