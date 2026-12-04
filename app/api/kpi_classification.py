"""FastAPI router for M5 Excel-to-LLM KPI Category Classification."""

import json
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.kpi_validation.excel_classifier import (
    ExcelInputError,
    ExcelKPIClassifier,
    RowClassificationResult,
    load_and_validate_excel,
)

router = APIRouter(prefix="/api/kpi-classification", tags=["KPI Classification"])
worker = ThreadPoolExecutor(max_workers=1)
logger = logging.getLogger("call_audit.api.kpi_classification")
MAX_EXCEL_BYTES = 50 * 1024 * 1024


def _jobs_root() -> Path:
    return get_settings().output_dir / "kpi_classification"


def _save_job(folder: Path, job: Dict[str, Any], **changes: Any) -> Dict[str, Any]:
    job.update(changes)
    temp = folder / "job.tmp"
    temp.write_text(json.dumps(job), encoding="utf-8")
    temp.replace(folder / "job.json")
    return job


def _validate_job_id(job_id: str) -> str:
    try:
        return str(UUID(job_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Classification job not found.") from None


def _run_classification_job(folder: Path, input_path: Path, output_path: Path, job: Dict[str, Any]) -> None:
    _save_job(folder, job, status="Processing")
    review_count = 0
    failed_count = 0

    def _on_row(idx: int, total: int, result: RowClassificationResult) -> None:
        nonlocal review_count, failed_count
        if result.review_required:
            review_count += 1
        if result.failed:
            failed_count += 1
        _save_job(
            folder,
            job,
            processed_rows=idx,
            total_rows=total,
            review_required_count=review_count,
            failed_rows=failed_count,
        )

    try:
        classifier = ExcelKPIClassifier()
        classifier.classify_workbook(input_path, output_path, on_row_done=_on_row)
        _save_job(folder, job, status="Complete")
    except Exception as exc:
        logger.exception("Excel KPI classification job %s failed: %s", job["id"], exc)
        _save_job(folder, job, status="Failed", error=str(exc))


@router.post("/upload", summary="Upload Excel file for M5 KPI Category Classification")
async def upload_excel(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a .xlsx file, validate ``kpi_ai_justification``, and start classification."""
    filename = Path(file.filename or "upload.xlsx").name
    if not filename.lower().endswith(".xlsx"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file format. Please upload an Excel (.xlsx) file.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded Excel file is empty.")
    if len(content) > MAX_EXCEL_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Uploaded Excel file exceeds the 50 MB size limit.",
        )

    job_id = str(uuid4())
    folder = _jobs_root() / job_id
    folder.mkdir(parents=True, exist_ok=True)
    input_path = folder / "input.xlsx"
    output_path = folder / "classified.xlsx"

    try:
        input_path.write_bytes(content)
        sheet_data = load_and_validate_excel(input_path)
    except ExcelInputError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Failed to process Excel file: {exc}") from exc

    job: Dict[str, Any] = {
        "id": job_id,
        "filename": filename,
        "total_rows": sheet_data.total_rows,
        "processed_rows": 0,
        "review_required_count": 0,
        "failed_rows": 0,
        "status": "Queued",
        "created": datetime.now(timezone.utc).isoformat(),
        "error": None,
        "download_url": f"/api/kpi-classification/{job_id}/download",
    }
    _save_job(folder, job)
    worker.submit(_run_classification_job, folder, input_path, output_path, dict(job))
    return job


@router.get("", summary="List Excel KPI classification jobs")
def list_classification_jobs(response: Response) -> List[Dict[str, Any]]:
    """Return all Excel KPI classification jobs ordered newest first."""
    response.headers["Cache-Control"] = "no-store"
    root = _jobs_root()
    if not root.is_dir():
        return []
    jobs: List[Dict[str, Any]] = []
    for path in root.glob("*/job.json"):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    jobs.sort(key=lambda j: j.get("created", ""), reverse=True)
    return jobs


@router.get("/{job_id}", summary="Get Excel KPI classification job status")
def get_classification_job(job_id: str, response: Response) -> Dict[str, Any]:
    """Return status and row progress for a single Excel classification job."""
    response.headers["Cache-Control"] = "no-store"
    clean_id = _validate_job_id(job_id)
    job_file = _jobs_root() / clean_id / "job.json"
    if not job_file.is_file():
        raise HTTPException(status_code=404, detail="Classification job not found.")
    return json.loads(job_file.read_text(encoding="utf-8"))


@router.get("/{job_id}/download", summary="Download classified Excel output")
def download_classified_excel(job_id: str) -> FileResponse:
    """Download the generated Excel file with classification columns appended."""
    clean_id = _validate_job_id(job_id)
    folder = _jobs_root() / clean_id
    job_file = folder / "job.json"
    output_path = folder / "classified.xlsx"
    if not job_file.is_file():
        raise HTTPException(status_code=404, detail="Classification job not found.")
    job = json.loads(job_file.read_text(encoding="utf-8"))
    if job.get("status") != "Complete" or not output_path.is_file():
        raise HTTPException(status_code=404, detail="Classified Excel report is not ready yet.")

    download_name = f"{Path(job['filename']).stem}_classified.xlsx"
    return FileResponse(
        path=output_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=download_name,
        headers={"Cache-Control": "no-store"},
    )
