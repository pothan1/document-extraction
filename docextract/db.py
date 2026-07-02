"""SQLite persistence for jobs and results (SQLModel).

Tables:
  * Job    - one row per uploaded document; tracks status transitions.
  * Result - the extraction output (Markdown + ExtractionEnvelope JSON).

`check_same_thread=False` is required because the worker thread differs from
the request thread; writes are serialized by the single-worker design, so this
is safe for the prototype.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from sqlmodel import Field, Session, SQLModel, create_engine, select

from . import config


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class Job(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str
    stored_path: str
    schema_name: str = "generic"
    status: JobStatus = Field(default=JobStatus.queued)
    route: Optional[str] = None
    num_pages: Optional[int] = None
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class Result(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: int = Field(foreign_key="job.id", index=True)
    markdown: str = ""
    envelope_json: str = "{}"
    elements_json: str = "[]"
    status: str = "ok"
    overall_confidence: float = 0.0
    created_at: datetime = Field(default_factory=_utcnow)


_engine = create_engine(
    f"sqlite:///{config.DB_PATH}",
    connect_args={"check_same_thread": False},
)


def init_db() -> None:
    SQLModel.metadata.create_all(_engine)


def get_session() -> Session:
    return Session(_engine)


# --- Job helpers ---------------------------------------------------------
def create_job(filename: str, stored_path: str, schema_name: str) -> Job:
    with get_session() as s:
        job = Job(filename=filename, stored_path=stored_path, schema_name=schema_name)
        s.add(job)
        s.commit()
        s.refresh(job)
        return job


def update_job(job_id: int, **fields) -> None:
    with get_session() as s:
        job = s.get(Job, job_id)
        if job is None:
            return
        for key, value in fields.items():
            setattr(job, key, value)
        job.updated_at = _utcnow()
        s.add(job)
        s.commit()


def get_job(job_id: int) -> Optional[Job]:
    with get_session() as s:
        return s.get(Job, job_id)


# --- Result helpers ------------------------------------------------------
def save_result(
    job_id: int,
    markdown: str,
    envelope: dict,
    status: str,
    overall_confidence: float,
    elements: list | None = None,
) -> None:
    with get_session() as s:
        res = Result(
            job_id=job_id,
            markdown=markdown,
            envelope_json=json.dumps(envelope),
            elements_json=json.dumps(elements or []),
            status=status,
            overall_confidence=overall_confidence,
        )
        s.add(res)
        s.commit()


def get_result(job_id: int) -> Optional[Result]:
    with get_session() as s:
        stmt = select(Result).where(Result.job_id == job_id).order_by(Result.id.desc())
        return s.exec(stmt).first()


# --- Verified invoice records --------------------------------------------
class InvoiceRecord(SQLModel, table=True):
    """A user-verified invoice. Key fields are columns (for listing/search);
    the full edited field set is kept as JSON in `data_json`."""

    id: Optional[int] = Field(default=None, primary_key=True)
    job_id: Optional[int] = Field(default=None, index=True)
    source_filename: str = ""
    invoice_number: Optional[str] = Field(default=None, index=True)
    vendor_name: Optional[str] = None
    invoice_date: Optional[str] = None
    amount_due: Optional[str] = None
    status: str = "verified"
    data_json: str = "{}"
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


def _key_cols(fields: dict) -> dict:
    return {
        "invoice_number": fields.get("invoice_number"),
        "vendor_name": fields.get("vendor_name"),
        "invoice_date": str(fields.get("invoice_date")) if fields.get("invoice_date") else None,
        "amount_due": str(fields.get("amount_due")) if fields.get("amount_due") is not None else None,
    }


def create_record(source_filename: str, fields: dict, status: str = "verified", job_id: int | None = None) -> InvoiceRecord:
    with get_session() as s:
        rec = InvoiceRecord(
            job_id=job_id,
            source_filename=source_filename,
            status=status,
            data_json=json.dumps(fields),
            **_key_cols(fields),
        )
        s.add(rec)
        s.commit()
        s.refresh(rec)
        return rec


def update_record(record_id: int, fields: dict, status: str = "verified", job_id: int | None = None) -> Optional[InvoiceRecord]:
    with get_session() as s:
        rec = s.get(InvoiceRecord, record_id)
        if rec is None:
            return None
        rec.data_json = json.dumps(fields)
        rec.status = status
        if job_id is not None:
            rec.job_id = job_id
        rec.updated_at = _utcnow()
        for k, v in _key_cols(fields).items():
            setattr(rec, k, v)
        s.add(rec)
        s.commit()
        s.refresh(rec)
        return rec


def list_records() -> list[InvoiceRecord]:
    with get_session() as s:
        return list(s.exec(select(InvoiceRecord).order_by(InvoiceRecord.id.desc())).all())


def get_record(record_id: int) -> Optional[InvoiceRecord]:
    with get_session() as s:
        return s.get(InvoiceRecord, record_id)
