"""Single-threaded background worker.

A ThreadPoolExecutor(max_workers=1) serializes extraction jobs so we never run
two model-heavy pipelines at once (RAM safety). Status transitions are written
to SQLite so the API can poll. The long wait is the blocking call into Docling
/ Ollama, during which the GIL is largely released, so one worker keeps the API
responsive while a job runs.
"""
from __future__ import annotations

import traceback
from concurrent.futures import ThreadPoolExecutor

from . import db
from .pipeline import run as run_pipeline
from .pipeline import run_invoice

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="docextract-worker")


def submit(job_id: int) -> None:
    _executor.submit(_run_job, job_id)


def _run_job(job_id: int) -> None:
    job = db.get_job(job_id)
    if job is None:
        return
    db.update_job(job_id, status=db.JobStatus.running)
    try:
        if job.schema_name == "invoice":
            result = run_invoice(job.stored_path)  # RapidOCR PP-OCRv6 -> Qwen
        else:
            result = run_pipeline(job.stored_path, job.schema_name)
        db.save_result(
            job_id=job_id,
            markdown=result.markdown,
            envelope=result.envelope.model_dump(mode="json"),
            status=result.envelope.status,
            overall_confidence=result.envelope.overall_confidence,
            elements=result.elements,
        )
        db.update_job(
            job_id,
            status=db.JobStatus.done,
            route=result.route,
            num_pages=result.num_pages,
        )
    except Exception as exc:  # noqa: BLE001
        db.update_job(
            job_id,
            status=db.JobStatus.failed,
            error=f"{exc}\n{traceback.format_exc()}",
        )


def shutdown() -> None:
    _executor.shutdown(wait=False)
