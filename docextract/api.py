"""FastAPI service for the docextract invoice app.

Endpoints (JSON unless noted):
  GET  /health
  POST /upload                 - upload a document (+ schema_name, default "invoice")
  GET  /jobs/{id}              - job status
  GET  /jobs/{id}/result       - extracted fields (envelope) + OCR line boxes + markdown
  GET  /jobs/{id}/page/{n}     - rendered page image (PNG)
  POST /records                - save a verified invoice
  PUT  /records/{id}           - update a verified invoice
  GET  /records                - list saved invoices
  GET  /records/{id}           - one saved invoice (full fields)
  GET  /records.csv            - export all records as CSV
  /                            - the web frontend (static)

Run:  uvicorn docextract.api:app --port 8800
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from . import config, db, worker
from .schemas import DEFAULT_SCHEMA, SCHEMAS


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield
    worker.shutdown()


app = FastAPI(title="docextract", version="0.2.0", lifespan=lifespan)


# --- health --------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model": config.OLLAMA_MODEL, "schemas": list(SCHEMAS)}


# --- extraction jobs -----------------------------------------------------
@app.post("/upload")
async def upload(file: UploadFile = File(...), schema_name: str = Form("invoice")):
    if schema_name not in SCHEMAS:
        raise HTTPException(400, f"Unknown schema {schema_name!r}. Available: {list(SCHEMAS)}")
    suffix = Path(file.filename or "upload").suffix
    stored = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    with stored.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    job = db.create_job(file.filename or stored.name, str(stored), schema_name)
    worker.submit(job.id)
    return {"job_id": job.id, "status": job.status}


@app.get("/jobs/{job_id}")
def job_status(job_id: int):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {
        "job_id": job.id,
        "filename": job.filename,
        "schema_name": job.schema_name,
        "status": job.status,
        "route": job.route,
        "num_pages": job.num_pages,
        "error": job.error,
    }


@app.get("/jobs/{job_id}/result")
def job_result(job_id: int):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if job.status != db.JobStatus.done:
        return JSONResponse(status_code=202, content={"job_id": job_id, "status": job.status, "detail": "not ready"})
    res = db.get_result(job_id)
    if res is None:
        raise HTTPException(404, "result not found")
    return {
        "job_id": job_id,
        "filename": job.filename,
        "status": res.status,
        "overall_confidence": res.overall_confidence,
        "num_pages": job.num_pages,
        "markdown": res.markdown,
        "envelope": json.loads(res.envelope_json),
        "elements": json.loads(res.elements_json or "[]"),
    }


@app.get("/jobs/{job_id}/page/{page_no}")
def job_page(job_id: int, page_no: int):
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    from .ocr import render_pages

    pages = render_pages(job.stored_path)
    if page_no < 0 or page_no >= len(pages):
        raise HTTPException(404, "page out of range")
    buf = io.BytesIO()
    pages[page_no].save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# --- verified records ----------------------------------------------------
class RecordIn(BaseModel):
    source_filename: str = ""
    fields: dict
    status: str = "verified"
    job_id: int | None = None


@app.post("/records")
def create_record(rec: RecordIn):
    r = db.create_record(rec.source_filename, rec.fields, rec.status, rec.job_id)
    return {"id": r.id}


@app.put("/records/{record_id}")
def update_record(record_id: int, rec: RecordIn):
    r = db.update_record(record_id, rec.fields, rec.status, rec.job_id)
    if r is None:
        raise HTTPException(404, "record not found")
    return {"id": r.id}


@app.get("/records")
def list_records():
    return [
        {
            "id": r.id,
            "source_filename": r.source_filename,
            "invoice_number": r.invoice_number,
            "vendor_name": r.vendor_name,
            "invoice_date": r.invoice_date,
            "amount_due": r.amount_due,
            "status": r.status,
            "created_at": str(r.created_at),
        }
        for r in db.list_records()
    ]


@app.get("/records.csv")
def export_csv():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "source_filename", "invoice_number", "vendor_name", "invoice_date", "amount_due", "status", "created_at"])
    for r in db.list_records():
        w.writerow([r.id, r.source_filename, r.invoice_number, r.vendor_name, r.invoice_date, r.amount_due, r.status, r.created_at])
    return Response(content=buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=invoices.csv"})


@app.get("/records/{record_id}")
def get_record(record_id: int):
    r = db.get_record(record_id)
    if r is None:
        raise HTTPException(404, "record not found")
    out = {
        "id": r.id,
        "job_id": r.job_id,
        "source_filename": r.source_filename,
        "status": r.status,
        "fields": json.loads(r.data_json),
        "num_pages": None,
        "elements": [],
        "created_at": str(r.created_at),
        "updated_at": str(r.updated_at),
    }
    # Enrich with the linked job's page count + OCR boxes so editing can show the document.
    if r.job_id:
        job = db.get_job(r.job_id)
        res = db.get_result(r.job_id)
        if job is not None:
            out["num_pages"] = job.num_pages
        if res is not None:
            out["elements"] = json.loads(res.elements_json or "[]")
    return out


# --- frontend (mounted last so API routes take precedence) ---------------
_FRONTEND_DIR = config.PROJECT_ROOT / "frontend"
if _FRONTEND_DIR.is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
