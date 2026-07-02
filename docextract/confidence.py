"""Heuristic confidence scoring and needs-review routing.

A local LLM does not emit calibrated probabilities, so we derive a HEURISTIC
confidence from observable signals (how many repair retries were needed and
what fraction of fields were populated) and flag low-confidence extractions
for human review. This is intentionally simple and clearly labeled heuristic.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel

from . import config
from .schemas import ExtractionEnvelope


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, list, dict, tuple)) and len(value) == 0:
        return True
    return False


def _field_fill(data: dict[str, Any]) -> tuple[dict[str, float], float]:
    """Per-field populated signal (1.0/0.0) and overall fraction populated."""
    if not data:
        return {}, 0.0
    conf = {k: (0.0 if _is_empty(v) else 1.0) for k, v in data.items()}
    fill = sum(conf.values()) / len(conf)
    return conf, fill


def _dec(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


# Tolerance for rounding noise when reconciling money fields.
_ARITH_TOL = Decimal("0.05")


def _arithmetic_notes(data: dict[str, Any]) -> list[str]:
    """Read-only reconciliation of the money fields. Returns a note per mismatch
    (never mutates values). Only fires when the relevant fields are present and
    numeric, so it is a no-op for non-invoice schemas."""
    notes: list[str] = []
    if not data:
        return notes
    sub = _dec(data.get("subtotal"))
    gst = _dec(data.get("gst_total"))
    total = _dec(data.get("invoice_total"))
    pay = _dec(data.get("payments"))
    due = _dec(data.get("amount_due"))

    if sub is not None and gst is not None and total is not None:
        if abs(sub + gst - total) > _ARITH_TOL:
            notes.append(f"arithmetic: subtotal ({sub}) + gst_total ({gst}) != invoice_total ({total})")
    if total is not None and due is not None:
        p = pay if pay is not None else Decimal("0")
        if abs(total - p - due) > _ARITH_TOL:
            notes.append(f"arithmetic: invoice_total ({total}) - payments ({p}) != amount_due ({due})")
    items = data.get("line_items") or []
    if isinstance(items, list) and items and sub is not None:
        line_sum = sum((_dec(it.get("amount")) or Decimal("0")) for it in items if isinstance(it, dict))
        if abs(line_sum - sub) > _ARITH_TOL:
            notes.append(f"arithmetic: sum(line_items.amount) ({line_sum}) != subtotal ({sub})")
    return notes


def build_envelope(
    schema_name: str,
    instance: BaseModel | None,
    retries_used: int,
    error: str | None = None,
    provenance: dict[str, str] | None = None,
) -> ExtractionEnvelope:
    if instance is None:
        return ExtractionEnvelope(
            schema_name=schema_name,
            status="failed",
            data=None,
            overall_confidence=0.0,
            retries_used=retries_used,
            notes=[error] if error else ["extraction failed"],
        )

    data = instance.model_dump(mode="json")
    field_conf, fill = _field_fill(data)

    # Base 0.5, +0.5 scaled by fill fraction, minus a penalty per repair round.
    retry_penalty = 0.15 * retries_used
    overall = max(0.0, min(1.0, 0.5 + 0.5 * fill - retry_penalty))

    status = "ok" if overall >= config.CONFIDENCE_REVIEW_THRESHOLD else "needs_review"
    notes: list[str] = []
    if retries_used:
        notes.append(f"{retries_used} repair attempt(s) used")
    if status == "needs_review":
        notes.append("below confidence threshold; flagged for review")

    # Read-only arithmetic reconciliation: any money fields that don't add up are
    # a strong correctness signal, so surface them and force a review.
    arith = _arithmetic_notes(data)
    if arith:
        notes.extend(arith)
        if status == "ok":
            notes.append("totals do not reconcile; flagged for review")
        status = "needs_review"

    return ExtractionEnvelope(
        schema_name=schema_name,
        status=status,
        data=data,
        field_confidence=field_conf,
        overall_confidence=round(overall, 3),
        provenance=provenance or {},
        retries_used=retries_used,
        notes=notes,
    )
