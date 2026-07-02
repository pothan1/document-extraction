"""Pydantic v2 extraction schemas + the ExtractionEnvelope wrapper.

Two target schemas ship by default:
  * GenericDocument - flexible, works on any mixed document.
  * Invoice         - strict typed example (ISO dates, Decimal currency).

ExtractionEnvelope wraps the extracted data with status / confidence /
provenance metadata, deliberately keeping that metadata OUT of the business
models so it does not collide with `extra="forbid"`.

All extractable fields are Optional and default to None/empty: the model is
instructed to emit null when a field is absent rather than hallucinate a value.
"""
from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .normalize import coerce_decimal, parse_date_to_iso


class _Strict(BaseModel):
    """Base for extracted models.

    Lenient on purpose: a small local LLM occasionally adds an unexpected key or
    returns a number where a string is expected. We IGNORE unknown keys and
    coerce numbers to strings so one minor deviation doesn't discard the whole
    extraction. Field-level validators turn unparseable dates/numbers into null.
    """

    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True)


# --- Generic schema ------------------------------------------------------
class GenericDocument(_Strict):
    doc_type: Optional[str] = Field(
        default=None,
        description="Best-guess document type, e.g. invoice, report, letter, form, receipt.",
    )
    title: Optional[str] = Field(default=None, description="Document title or main heading.")
    summary: Optional[str] = Field(default=None, description="A 2-3 sentence summary of the content.")
    key_values: dict[str, str] = Field(
        default_factory=dict,
        description="Salient labeled fields found in the document (label -> value).",
    )
    dates: list[str] = Field(
        default_factory=list,
        description="Notable dates, normalized to ISO-8601 (YYYY-MM-DD) where possible.",
    )
    entities: list[str] = Field(
        default_factory=list,
        description="People, organizations, or places named in the document.",
    )

    @field_validator("dates", mode="before")
    @classmethod
    def _normalize_dates(cls, v):
        if not v:
            return []
        if isinstance(v, str):
            v = [v]
        return [parse_date_to_iso(x) or str(x) for x in v]


# --- Invoice schema ------------------------------------------------------
class LineItem(_Strict):
    description: Optional[str] = None
    quantity: Optional[Decimal] = None
    unit_price: Optional[Decimal] = Field(default=None, description='Rate / unit price per item.')
    gst: Optional[Decimal] = Field(default=None, description='GST/tax for this line, if shown.')
    amount: Optional[Decimal] = Field(default=None, description='Line total amount.')

    @field_validator("quantity", "unit_price", "gst", "amount", mode="before")
    @classmethod
    def _decimals(cls, v):
        return coerce_decimal(v)


# Leading label text the model often keeps on the invoice number, e.g.
# "TAX INVOICE NO. 111452" / "Invoice #: 111452" -> we want just "111452".
_INVOICE_NO_LABEL_RE = re.compile(
    r"^\s*(?:tax\s+)?(?:invoice|credit\s*note|bill)\b\s*"
    r"(?:number|no\.?|num\.?|#)?\s*[:\-#.]*\s*",
    re.IGNORECASE,
)
# Fallback: an identifier token that contains at least one digit (e.g. "4053450",
# "INV-2023-001"). Used when label-stripping leaves no usable value.
_INVOICE_NO_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]*\d[A-Za-z0-9\-/]*")


class Invoice(_Strict):
    """Standard invoice fields (tuned to the sample warranty-service invoices)."""

    # --- identifiers ---
    document_type: Optional[str] = Field(default=None, description='"tax_invoice" or "credit_note".')
    invoice_number: Optional[str] = None
    invoice_date: Optional[date] = None
    due_date: Optional[date] = None
    work_order_no: Optional[str] = Field(default=None, description="Work order number, e.g. WO-00529390.")
    reference: Optional[str] = Field(default=None, description="Customer reference / reference code.")
    account_number: Optional[str] = None
    # --- vendor (issuing company) ---
    vendor_name: Optional[str] = None
    vendor_abn: Optional[str] = None
    vendor_address: Optional[str] = None
    vendor_phone: Optional[str] = None
    vendor_email: Optional[str] = None
    # --- bill to / customer ---
    bill_to_name: Optional[str] = None
    bill_to_address: Optional[str] = None
    customer_name: Optional[str] = Field(default=None, description="End customer the work was for.")
    service_address: Optional[str] = Field(default=None, description="Job / service site address.")
    # --- line items ---
    line_items: list[LineItem] = Field(default_factory=list)
    # --- totals ---
    subtotal: Optional[Decimal] = None
    gst_total: Optional[Decimal] = None
    invoice_total: Optional[Decimal] = None
    payments: Optional[Decimal] = None
    amount_due: Optional[Decimal] = None

    @field_validator("invoice_number", mode="before")
    @classmethod
    def _clean_invoice_number(cls, v):
        """Strip the label so only the identifier remains: "TAX INVOICE NO. 111452" -> "111452"."""
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        cleaned = _INVOICE_NO_LABEL_RE.sub("", s).strip(" :#-.")
        if cleaned and any(ch.isdigit() for ch in cleaned):
            return cleaned
        # Label survived or stripping emptied it: fall back to the last
        # identifier token that contains a digit (the actual number).
        ids = _INVOICE_NO_ID_RE.findall(s)
        if ids:
            return ids[-1]
        return cleaned or s

    @field_validator("line_items", mode="after")
    @classmethod
    def _dedupe_line_items(cls, items):
        """Drop repeated line items, preserving first-seen order."""
        seen: set = set()
        out: list = []
        for it in items:
            key = (
                (it.description or "").strip().lower(),
                str(it.quantity), str(it.unit_price), str(it.gst), str(it.amount),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(it)
        return out

    @field_validator("invoice_date", "due_date", mode="before")
    @classmethod
    def _dates(cls, v):
        if v in (None, "", "not found", "null", "N/A", "n/a"):
            return None
        return parse_date_to_iso(v)  # unparsable -> None (null), not a hard failure

    @field_validator(
        "subtotal", "gst_total", "invoice_total", "payments", "amount_due", mode="before"
    )
    @classmethod
    def _decimals(cls, v):
        return coerce_decimal(v)


# --- Schema registry -----------------------------------------------------
SCHEMAS: dict[str, type[BaseModel]] = {
    "generic": GenericDocument,
    "invoice": Invoice,
}

DEFAULT_SCHEMA = "generic"


def get_schema(name: str) -> type[BaseModel]:
    try:
        return SCHEMAS[name]
    except KeyError:
        raise ValueError(f"Unknown schema {name!r}. Available: {', '.join(SCHEMAS)}")


# --- Envelope ------------------------------------------------------------
Status = Literal["ok", "needs_review", "failed"]


class ExtractionEnvelope(BaseModel):
    """Wrapper around extracted data with audit / quality metadata."""

    model_config = ConfigDict(extra="forbid")

    schema_name: str
    status: Status = "ok"
    data: Optional[dict[str, Any]] = None  # validated model dumped to json-mode dict
    field_confidence: dict[str, float] = Field(default_factory=dict)
    overall_confidence: float = 0.0
    provenance: dict[str, str] = Field(default_factory=dict)
    retries_used: int = 0
    notes: list[str] = Field(default_factory=list)
