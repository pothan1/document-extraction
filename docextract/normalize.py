"""Normalization helpers shared by the extraction schemas.

These coerce the messy strings an LLM emits into clean, typed values:
dates -> ISO-8601, currency/number strings -> Decimal.
"""
from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Optional

_DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%m-%d-%Y",
    "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%d.%m.%Y", "%Y.%m.%d",
    "%d %b, %Y", "%b %d %Y",
)

_NULLISH = {"", "not found", "null", "none", "n/a", "na", "-", "—"}


def parse_date_to_iso(value) -> Optional[str]:
    """Best-effort parse of a date-ish value to ISO-8601 (YYYY-MM-DD)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    s = str(value).strip()
    if s.lower() in _NULLISH:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):  # already ISO
        return s
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


_CURRENCY_STRIP_RE = re.compile(r"[^\d.,\-]")


def coerce_decimal(value) -> Optional[Decimal]:
    """Coerce a currency/number-ish value to Decimal, or None if not numeric."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None
    s = str(value).strip()
    if s.lower() in _NULLISH:
        return None
    s = _CURRENCY_STRIP_RE.sub("", s)  # strip currency symbols / letters / spaces
    if not s or s in {"-", ".", ","}:
        return None

    if "," in s and "." in s:
        # Both present: assume comma is the thousands separator.
        s = s.replace(",", "")
    elif s.count(",") == 1 and "." not in s:
        whole, _, frac = s.partition(",")
        # 1234,56 -> decimal comma; 1,234 -> thousands separator
        s = f"{whole}.{frac}" if len(frac) <= 2 else f"{whole}{frac}"
    else:
        s = s.replace(",", "")

    try:
        return Decimal(s)
    except InvalidOperation:
        return None
