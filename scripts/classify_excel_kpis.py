#!/usr/bin/env python3
"""
CLI Script for M5 Excel-to-LLM KPI Category Classification (Single & Batch).

Reads one or more input .xlsx files containing `kpi_ai_justification` (or
`Redacted kpi_ai_justification`), classifies each row independently against the
5 active KPI policies using the local M5QwenClient, and writes a separate
classified .xlsx file for each input.
"""

import argparse
import logging
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.kpi_validation.excel_classifier import (
    ExcelInputError,
    ExcelKPIClassifier,
    RowClassificationResult,
)


@dataclass
class FileJobResult:
    """Outcome summary for a single Excel file in the queue."""

    input_path: Path
    output_path: Optional[Path] = None
    total_rows: int = 0
    review_required_count: int = 0
    failed_rows: int = 0
    elapsed_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class BatchQueueState:
    """Thread-safe queue status tracker for live CLI reporting."""

    total_files: int
    waiting: List[str] = field(default_factory=list)
    processing: List[str] = field(default_factory=list)
    completed: List[FileJobResult] = field(default_factory=list)
    failed: List[FileJobResult] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def mark_processing(self, filename: str) -> str:
        with self.lock:
            if filename in self.waiting:
                self.waiting.remove(filename)
            if filename not in self.processing:
                self.processing.append(filename)
            return self._snapshot_locked()

    def mark_completed(self, result: FileJobResult) -> str:
        with self.lock:
            name = result.input_path.name
            if name in self.processing:
                self.processing.remove(name)
            self.completed.append(result)
            return self._snapshot_locked()

    def mark_failed(self, result: FileJobResult) -> str:
        with self.lock:
            name = result.input_path.name
            if name in self.processing:
                self.processing.remove(name)
            self.failed.append(result)
            return self._snapshot_locked()

    def _snapshot_locked(self) -> str:
        waiting_str = ", ".join(self.waiting) if self.waiting else "none"
        proc_str = ", ".join(self.processing) if self.processing else "none"
        return (
            f"submitted={self.total_files} | processing=[{proc_str}] | "
            f"waiting={len(self.waiting)} [{waiting_str}] | "
            f"completed={len(self.completed)} | failed={len(self.failed)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify kpi_ai_justification rows in one or more Excel (.xlsx) files."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        nargs="+",
        required=True,
        help="One or more input .xlsx file paths containing `kpi_ai_justification` or `Redacted kpi_ai_justification`.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=(
            "Output .xlsx file path (single-file mode) or output directory (batch mode). "
            "Defaults to <input_stem>_classified.xlsx alongside each input file."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent file workers (default: 1 to avoid overloading the LLM server).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=PROJECT_ROOT / "logs",
        help="Directory for timestamped batch log files (default: logs/).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def setup_logging(log_dir: Path, verbose: bool = False) -> tuple[logging.Logger, Path]:
    """Configure console and timestamped file logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"classify_excel_kpis_{stamp}.log"

    level = logging.DEBUG if verbose else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    # Surface urllib3 retry warnings in both console and log file.
    logging.getLogger("urllib3.util.retry").setLevel(logging.DEBUG if verbose else logging.WARNING)

    return logging.getLogger("call_audit.cli.classify_excel_kpis"), log_path


def resolve_output_path(
    input_path: Path,
    output_arg: Optional[Path],
    is_batch: bool,
) -> Path:
    """Resolve output .xlsx path for single-file or batch mode."""
    default_name = f"{input_path.stem}_classified.xlsx"
    if output_arg is None:
        return input_path.with_name(default_name)
    if is_batch or output_arg.is_dir() or output_arg.suffix.lower() != ".xlsx":
        output_arg.mkdir(parents=True, exist_ok=True)
        return output_arg / default_name
    return output_arg


def _format_row_telemetry(res: RowClassificationResult) -> str:
    latency = f"{res.latency_seconds:.2f}s" if res.latency_seconds is not None else "N/A"
    if res.total_tokens is not None:
        tokens = f"{res.prompt_tokens or 0}+{res.completion_tokens or 0}={res.total_tokens}"
    else:
        tokens = "N/A"
    err_part = f" | error={res.error}" if res.error else ""
    return (
        f"categories={res.identified_categories} | confidence={res.confidence} | "
        f"review_required={res.review_required} | latency={latency} | tokens={tokens}{err_part}"
    )


def _process_one_file(
    input_path: Path,
    output_path: Path,
    state: BatchQueueState,
    logger: logging.Logger,
) -> FileJobResult:
    status_line = state.mark_processing(input_path.name)
    logger.info("[QUEUE] Starting %s -> %s | %s", input_path.name, output_path, status_line)

    started = time.perf_counter()
    classifier = ExcelKPIClassifier()

    def _on_row(idx: int, total: int, res: RowClassificationResult) -> None:
        logger.info("[%s | row %d/%d] %s", input_path.name, idx, total, _format_row_telemetry(res))

    try:
        sheet_data, results, written = classifier.classify_workbook(
            input_path,
            output_path,
            on_row_done=_on_row,
        )
        elapsed = time.perf_counter() - started
        job_res = FileJobResult(
            input_path=input_path,
            output_path=written,
            total_rows=sheet_data.total_rows,
            review_required_count=sum(1 for r in results if r.review_required),
            failed_rows=sum(1 for r in results if r.failed),
            elapsed_seconds=elapsed,
        )
        status_line = state.mark_completed(job_res)
        logger.info(
            "[DONE] %s -> %s (rows=%d, review_required=%d, failed_rows=%d, time=%.2fs) | %s",
            input_path.name,
            written,
            job_res.total_rows,
            job_res.review_required_count,
            job_res.failed_rows,
            elapsed,
            status_line,
        )
        return job_res
    except (ExcelInputError, Exception) as exc:
        elapsed = time.perf_counter() - started
        job_res = FileJobResult(
            input_path=input_path,
            elapsed_seconds=elapsed,
            error=str(exc),
        )
        status_line = state.mark_failed(job_res)
        logger.error(
            "[FAILED] %s (time=%.2fs): %s | %s",
            input_path.name,
            elapsed,
            exc,
            status_line,
        )
        return job_res


def run_batch(
    input_files: List[Path],
    output_arg: Optional[Path],
    workers: int,
    logger: logging.Logger,
    log_path: Path,
) -> int:
    """Process one or more Excel files via a thread-safe queue."""
    is_batch = len(input_files) > 1
    workers = max(1, workers)
    file_queue: "queue.Queue[Path]" = queue.Queue()
    for path in input_files:
        file_queue.put(path)

    state = BatchQueueState(
        total_files=len(input_files),
        waiting=[p.name for p in input_files],
    )

    logger.info(
        "Batch initialized: total_files=%d | workers=%d | log_file=%s",
        len(input_files),
        workers,
        log_path,
    )
    logger.info("Queued files: %s", ", ".join(state.waiting))

    results_by_name: Dict[str, FileJobResult] = {}
    results_lock = threading.Lock()

    def _worker_loop() -> None:
        while True:
            try:
                input_path = file_queue.get_nowait()
            except queue.Empty:
                return
            try:
                out_path = resolve_output_path(input_path, output_arg, is_batch=is_batch)
                res = _process_one_file(input_path, out_path, state, logger)
                with results_lock:
                    results_by_name[str(input_path)] = res
            finally:
                file_queue.task_done()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker_loop) for _ in range(min(workers, len(input_files)))]
        for fut in futures:
            fut.result()

    # Final batch summary
    logger.info("=" * 75)
    logger.info("FINAL BATCH SUMMARY")
    logger.info("=" * 75)
    logger.info(
        "Total submitted: %d | Completed: %d | Failed: %d",
        state.total_files,
        len(state.completed),
        len(state.failed),
    )
    for item in state.completed:
        logger.info(
            "  [OK]   %s -> %s (rows=%d, review_required=%d, failed_rows=%d, time=%.2fs)",
            item.input_path.name,
            item.output_path,
            item.total_rows,
            item.review_required_count,
            item.failed_rows,
            item.elapsed_seconds,
        )
    for item in state.failed:
        logger.error("  [FAIL] %s: %s", item.input_path.name, item.error)
    logger.info("Detailed log saved to: %s", log_path)
    logger.info("=" * 75)

    return 1 if state.failed else 0


def main() -> int:
    args = parse_args()
    logger, log_path = setup_logging(args.log_dir, verbose=args.verbose)
    return run_batch(
        input_files=args.input,
        output_arg=args.output,
        workers=args.workers,
        logger=logger,
        log_path=log_path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
