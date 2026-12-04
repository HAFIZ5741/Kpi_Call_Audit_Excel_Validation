"""
Logging Configuration Module.

Configures application logging with both console and file handlers,
ensuring consistent formatting and rotation without leaking sensitive client data.
"""

import json
import logging
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterator, Optional

from app.core.config import get_settings


_pipeline_job_id: ContextVar[Optional[str]] = ContextVar("pipeline_job_id", default=None)
_pipeline_stage: ContextVar[Optional[str]] = ContextVar("pipeline_stage", default=None)


class PipelineLogFilter(logging.Filter):
    """Keep pipeline records separate and attach the current audit context."""

    prefixes = (
        "call_audit.pipeline",
        "call_audit.audio",
        "call_audit.diarization",
        "call_audit.transcription",
        "call_audit.classification",
        "call_audit.kpi_validation",
        "call_audit.reporting",
        "app.api.audits",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        if not record.name.startswith(self.prefixes):
            return False
        job_id = getattr(record, "job_id", None) or _pipeline_job_id.get()
        if not job_id:
            return False
        record.job_id = job_id
        if not hasattr(record, "stage"):
            record.stage = _pipeline_stage.get()
        return True


class PipelineJsonFormatter(logging.Formatter):
    """Write one machine-readable JSON object per pipeline event."""

    reserved = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "job_id": getattr(record, "job_id", None),
            "stage": getattr(record, "stage", None),
        }
        for key, value in record.__dict__.items():
            if key not in self.reserved and key not in payload and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


@contextmanager
def pipeline_context(job_id: Optional[str] = None, stage: Optional[str] = None) -> Iterator[None]:
    """Propagate job and stage identifiers to every log emitted in this thread."""
    job_token = _pipeline_job_id.set(job_id) if job_id is not None else None
    stage_token = _pipeline_stage.set(stage) if stage is not None else None
    try:
        yield
    finally:
        if stage_token is not None:
            _pipeline_stage.reset(stage_token)
        if job_token is not None:
            _pipeline_job_id.reset(job_token)


def pipeline_event(event: str, level: int = logging.INFO, **details: Any) -> None:
    """Emit a structured pipeline event without logging raw audio or transcript text."""
    logging.getLogger("call_audit.pipeline").log(
        level,
        event.replace("_", " "),
        extra={"event": event, **details},
    )


@contextmanager
def pipeline_stage(stage: str, **input_details: Any) -> Iterator[Dict[str, Any]]:
    """Measure a stage and emit start/completion/failure events with caller metrics."""
    metrics: Dict[str, Any] = {}
    with pipeline_context(stage=stage):
        pipeline_event("stage_started", stage_name=stage, inputs=input_details)
        started = perf_counter()
        try:
            yield metrics
        except Exception as exc:
            pipeline_event(
                "stage_failed",
                level=logging.ERROR,
                stage_name=stage,
                latency_seconds=round(perf_counter() - started, 3),
                error_type=type(exc).__name__,
                error_message=str(exc),
                partial_metrics=metrics,
            )
            logging.getLogger("call_audit.pipeline").exception("stage failure traceback")
            raise
        else:
            pipeline_event(
                "stage_completed",
                stage_name=stage,
                latency_seconds=round(perf_counter() - started, 3),
                metrics=metrics,
            )


@contextmanager
def timed_stage(name: str):
    """Log wall time, including time spent waiting on external services."""
    logger = logging.getLogger("call_audit.timing")
    logger.info("Timing | %s started", name)
    start = perf_counter()
    try:
        yield
    except Exception:
        elapsed = perf_counter() - start
        m, s = divmod(elapsed, 60)
        time_fmt = f"{elapsed:.2f}s ({int(m)}min {int(s)}s)" if m > 0 else f"{elapsed:.2f}s"
        logger.warning("Timing | %s failed after %s", name, time_fmt)
        print(f"\n[TIMING] {name} failed after {time_fmt}")
        raise
    else:
        elapsed = perf_counter() - start
        m, s = divmod(elapsed, 60)
        time_fmt = f"{elapsed:.2f}s ({int(m)}min {int(s)}s)" if m > 0 else f"{elapsed:.2f}s"
        logger.info("Timing | %s elapsed %s", name, time_fmt)
        print(f"\n[TIMING] {name} elapsed: {time_fmt}")


def setup_logging(
    log_level: Optional[str] = None,
    log_dir: Optional[Path] = None,
) -> logging.Logger:
    """
    Initialize root and application loggers.

    Args:
        log_level: Optional log level override (e.g. DEBUG, INFO).
        log_dir: Optional log directory override.

    Returns:
        The configured root logger instance.
    """
    settings = get_settings()
    level_name = (log_level or settings.LOG_LEVEL).upper()
    numeric_level = getattr(logging, level_name, logging.INFO)

    target_log_dir = log_dir or settings.logs_dir
    target_log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = target_log_dir / "app.log"
    pipeline_log_file_path = target_log_dir / "pipeline.log"

    # Formatter for structured readable logs
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt=log_format, datefmt=date_format)

    # Console Handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    # Rotating File Handler (max 10 MB per file, up to 5 backups)
    file_handler = RotatingFileHandler(
        filename=str(log_file_path),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    # Detailed JSONL telemetry for pipeline evaluation. Structured events only
    # contain metadata/aggregates; existing component logs add diagnostic detail.
    pipeline_handler = RotatingFileHandler(
        filename=str(pipeline_log_file_path),
        maxBytes=25 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    pipeline_handler.setLevel(numeric_level)
    pipeline_handler.setFormatter(PipelineJsonFormatter())
    pipeline_handler.addFilter(PipelineLogFilter())

    # Root Logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear existing handlers to prevent duplicates during re-initialization
    if root_logger.hasHandlers():
        root_logger.handlers.clear()

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(pipeline_handler)

    # Silence overly verbose third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    logger = logging.getLogger("call_audit")
    logger.info("Logging initialized at level %s. Log file: %s", level_name, log_file_path)
    logger.info("Pipeline telemetry file: %s", pipeline_log_file_path)
    return logger
