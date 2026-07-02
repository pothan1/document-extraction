"""Spatial layout reconstruction from OCR line boxes.

The raw OCR reading-order sort in ``ocr.py`` flattens a multi-column invoice with
one global row-bucket + left-to-right sort, which interleaves columns and tears
every label away from its value (e.g. the "PLEASE PAY BY | AMOUNT | INVOICE DATE"
header row separates from its value row, so the LLM can't tell which date is which).

This module rebuilds structure from the normalized bounding boxes RapidOCR already
produces — pure Python, no new model, no heavy deps:

  * ``cluster_rows``  - group lines by vertical overlap, ordered left-to-right
  * ``to_layout_text`` - row-grouped text with columns separated by "  |  " so the
                         model sees the 2D structure instead of an interleaved stream
  * ``pair_anchors``  - label -> value pairs found by geometry: a value INLINE after
                        the label, to the RIGHT on the same row, or BELOW in the same
                        x-column. Fixes the date/total association deterministically.
  * ``reconstruct``   - per page: (layout_text, anchors). ``build`` joins pages.

A ``Line`` is a dict: {"x0","y0","x1","y1","text","score"} with coords normalized
to 0..1. ``from_ocr_lines`` adapts ocr.py's {"bbox":[x0,y0,x1,y1],"text","score"}.
"""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from typing import Optional

from .normalize import coerce_decimal

# Label -> the regexes that identify it. Order matters (first match wins per cell),
# so the specific patterns ("invoice total", "sub-total") are checked before the
# broad ones ("gst") that would otherwise swallow them ("Total inc GST").
_ANCHOR_LABELS: list[tuple[str, str]] = [
    ("invoice_no", r"tax\s+invoice\s+no|invoice\s+no\b|invoice\s+number|invoice\s*#"),
    ("invoice_date", r"\binvoice\s+date\b|\bissue\s+date\b|\bdate\s+of\s+invoice\b"),
    ("due_date", r"please\s+pay\s+by|\bdue\s+date\b|\bpay\s+by\b"),
    ("abn", r"\babn\b"),
    ("subtotal", r"sub-?total"),
    ("total", r"total\s+inc\s*gst|invoice\s+total|^\s*total\s*:?\s*$"),
    ("gst", r"total\s+gst|incl\.?\s*gst\s*of|\bgst\b"),
    ("payments", r"amount\s+applied|^\s*payments?\s*:?\s*$"),
    ("amount_due", r"balance\s+due|amount\s+due"),
]


def _has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


# A clean monetary amount: optional $, digits/commas, optional cents, optional sign.
_MONEY_RE = re.compile(r"^\$?\s*-?\$?\d[\d,]*(?:\.\d{1,2})?-?$")


def _is_money(s: str) -> bool:
    return bool(_MONEY_RE.match(s.strip()))


# --- Issuer (vendor) detection -------------------------------------------
# The issuer owns the invoice's email / website domain; the bill-to customer
# never does. Scoring domain stems across the document (emails weighted higher)
# and taking the most frequent is a robust, deterministic vendor signal — it is
# what disambiguates the issuer (e.g. 'rowanair') from the bill-to ('Totally
# Workwear Townsville') that the LLM otherwise confuses.
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_WEB_RE = re.compile(r"\b(?:www\.)?([A-Za-z0-9-]+(?:\.[A-Za-z]{2,}){1,2})\b")
_GENERIC_DOMAINS = {"gmail", "yahoo", "outlook", "hotmail", "bigpond", "live", "icloud", "me", "msn"}
_PAYMENT_PORTALS = {"simprosuite", "sim", "paypal", "stripe", "ezidebit", "securepay", "quickfee"}
_WEB_TLDS = (".com", ".co", ".net", ".org", ".au", ".nz")


def _domain_stem(domain: str) -> Optional[str]:
    parts = [p for p in domain.lower().split(".") if p]
    return parts[0] if parts else None


def detect_issuer(lines: list[dict]) -> Optional[str]:
    """Most frequent email/website domain stem -> the issuer's brand (e.g.
    'rowanair'). Emails weighted x2; generic providers and payment portals
    excluded. Returns None if nothing domain-like is found."""
    score: Counter = Counter()
    for ln in lines:
        t = ln.get("text") or ""
        for m in _EMAIL_RE.finditer(t):
            s = _domain_stem(m.group(1))
            if s and s not in _GENERIC_DOMAINS:
                score[s] += 2
        for m in _WEB_RE.finditer(t):
            d = m.group(1).lower()
            if "@" in d or not any(tld in d for tld in _WEB_TLDS):
                continue
            s = _domain_stem(d)
            if s and s not in _GENERIC_DOMAINS and s not in _PAYMENT_PORTALS and not s.isdigit():
                score[s] += 1
    return score.most_common(1)[0][0] if score else None


# Money-summary labels recur (a "Total" column header AND the bottom "Total"),
# and the meaningful one is the LAST/bottom-most. These keys take last-match-wins;
# identifiers/dates (top of page) keep first-match-wins.
_LAST_WINS = {"subtotal", "total", "gst", "payments", "amount_due"}


def from_ocr_lines(ocr_lines: list[dict]) -> list[dict]:
    """Adapt ocr.py's per-line dicts ({bbox:[x0,y0,x1,y1], text, score}) to Lines."""
    out: list[dict] = []
    for ln in ocr_lines:
        b = ln.get("bbox") or [0, 0, 0, 0]
        if len(b) < 4:
            continue
        out.append(
            {"x0": float(b[0]), "y0": float(b[1]), "x1": float(b[2]), "y1": float(b[3]),
             "text": (ln.get("text") or "").strip(), "score": ln.get("score")}
        )
    return out


def _vert_overlap(a: dict, b: dict) -> float:
    """Fraction of the shorter line's height that overlaps vertically (0..1)."""
    top = max(a["y0"], b["y0"])
    bot = min(a["y1"], b["y1"])
    inter = max(0.0, bot - top)
    short = min(a["y1"] - a["y0"], b["y1"] - b["y0"]) or 1e-9
    return inter / short


def _x_overlap(a: dict, b: dict) -> float:
    left = max(a["x0"], b["x0"])
    right = min(a["x1"], b["x1"])
    inter = max(0.0, right - left)
    short = min(a["x1"] - a["x0"], b["x1"] - b["x0"]) or 1e-9
    return inter / short


def cluster_rows(lines: list[dict], overlap: float = 0.3) -> list[dict]:
    """Group lines into visual rows by vertical overlap. Returns rows sorted top
    to bottom, each {"y0","y1","cells":[lines sorted left-to-right]}."""
    rows: list[dict] = []
    for ln in sorted(lines, key=lambda l: (l["y0"] + l["y1"]) / 2):
        if not ln["text"]:
            continue
        best, best_ov = None, 0.0
        for r in rows:
            ov = _vert_overlap(ln, r)
            if ov > best_ov:
                best, best_ov = r, ov
        if best is not None and best_ov >= overlap:
            best["cells"].append(ln)
            best["y0"] = min(best["y0"], ln["y0"])
            best["y1"] = max(best["y1"], ln["y1"])
        else:
            rows.append({"y0": ln["y0"], "y1": ln["y1"], "cells": [ln]})
    rows.sort(key=lambda r: (r["y0"] + r["y1"]) / 2)
    for r in rows:
        r["cells"].sort(key=lambda c: c["x0"])
    return rows


def to_layout_text(rows: list[dict]) -> str:
    """Row-grouped text; columns within a row joined by '  |  ' to expose structure."""
    out: list[str] = []
    for r in rows:
        cells = [c["text"] for c in r["cells"] if c["text"]]
        if cells:
            out.append("  |  ".join(cells))
    return "\n".join(out)


def _value_after_label(cell_text: str, pattern: str) -> Optional[str]:
    """If the label cell carries its value inline (e.g. 'TAX INVOICE NO. 4053450'),
    return the trailing remainder. Requires a digit so label tails like 'ex GST'
    (from 'Sub-Total ex GST') are not mistaken for a value."""
    m = re.search(pattern, cell_text, re.IGNORECASE)
    if not m:
        return None
    remainder = cell_text[m.end():].strip(" :#.-–")
    return remainder if remainder and _has_digit(remainder) else None


def _value_to_right(row: dict, ci: int, pred) -> Optional[dict]:
    """First cell to the right satisfying `pred`, so an adjacent column LABEL
    ('AMOUNT', 'INVOICE DATE') or junk (a phone number) is skipped, not returned."""
    for c in row["cells"][ci + 1:]:
        if pred(c["text"]):
            return c
    return None


def _value_below(label: dict, rows: list[dict], ri: int, pred) -> Optional[dict]:
    """Nearest cell satisfying `pred` in the next few rows whose x-range overlaps
    the label's column."""
    for r in rows[ri + 1: ri + 4]:
        candidates = [c for c in r["cells"] if pred(c["text"]) and _x_overlap(label, c) > 0.2]
        if candidates:
            return min(candidates, key=lambda c: abs(c["x0"] - label["x0"]))
    return None


def pair_anchors(rows: list[dict]) -> dict[str, dict]:
    """Find label -> {value, bbox} pairs by geometry. Value precedence:
    inline (same cell) > right (same row) > below (same column)."""
    anchors: dict[str, dict] = {}
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row["cells"]):
            text = cell["text"]
            if not text:
                continue
            for key, pat in _ANCHOR_LABELS:
                if not re.search(pat, text, re.IGNORECASE):
                    continue
                # First-wins keys: stop once captured. Last-wins keys: fall through
                # and overwrite with the later (bottom-most) occurrence.
                if key in anchors and key not in _LAST_WINS:
                    break
                # Money fields must resolve to a monetary-looking value (rejects
                # phone numbers, dates, adjacent labels); others just need a digit.
                pred = _is_money if key in _LAST_WINS else _has_digit
                inline = _value_after_label(text, pat)
                if inline is not None and not pred(inline):
                    inline = None
                if inline:
                    anchors[key] = {"value": inline, "bbox": [cell["x0"], cell["y0"], cell["x1"], cell["y1"]]}
                else:
                    val = _value_to_right(row, ci, pred) or _value_below(cell, rows, ri, pred)
                    if val is not None:
                        anchors[key] = {"value": val["text"].strip(),
                                        "bbox": [val["x0"], val["y0"], val["x1"], val["y1"]]}
                break  # this cell matched one label; move on
    return anchors


_ANCHOR_DISPLAY = {
    "invoice_no": "TAX INVOICE NO", "invoice_date": "INVOICE DATE", "due_date": "DUE DATE / PAY BY",
    "abn": "ABN", "work_order": "WORK ORDER", "subtotal": "SUB-TOTAL", "gst": "GST",
    "total": "INVOICE TOTAL", "payments": "PAYMENTS / AMOUNT APPLIED", "amount_due": "AMOUNT DUE",
}


def reconstruct(ocr_lines: list[dict]) -> tuple[str, dict[str, dict]]:
    """One page -> (layout_text, anchors)."""
    lines = from_ocr_lines(ocr_lines)
    rows = cluster_rows(lines)
    return to_layout_text(rows), pair_anchors(rows)


def build(pages_lines: list[list[dict]]) -> tuple[str, dict[str, dict]]:
    """All pages -> (combined layout_text with an anchor preamble, merged anchors).

    The preamble lists the geometrically-paired label->value lines so the LLM can
    trust them for the positionally-defined fields; the body keeps full context.
    """
    body_parts: list[str] = []
    anchors: dict[str, dict] = {}
    for pi, page_lines in enumerate(pages_lines, 1):
        text, page_anchors = reconstruct(page_lines)
        for k, v in page_anchors.items():
            # Money summaries: prefer the later page (page 2 carries the full
            # Sub-Total/GST/Total/Balance block). Identifiers/dates: first page wins.
            if k in _LAST_WINS or k not in anchors:
                anchors[k] = v
        if len(pages_lines) > 1:
            body_parts.append(f"--- page {pi} ---")
        body_parts.append(text)

    # Deterministic vendor: the issuer owns the email/web domain (the bill-to never
    # does), so this resolves the issuer-vs-bill-to confusion the LLM falls into.
    issuer = detect_issuer([ln for page in pages_lines for ln in page])
    if issuer:
        anchors["vendor"] = {"value": issuer, "bbox": None}

    # Only hint money fields we trust. If sub-total + GST != total (a messy
    # multi-column page mis-paired them), drop sub-total/GST from the hint rather
    # than feed the model a confidently-wrong number — the body still carries them.
    hint_keys = set(anchors)
    hint_keys.discard("payments")  # too layout-fragile to hint; body + Phase 3 handle it
    hint_keys.discard("vendor")    # emitted as its own, more explicit hint line below
    sub = coerce_decimal((anchors.get("subtotal") or {}).get("value"))
    gst = coerce_decimal((anchors.get("gst") or {}).get("value"))
    tot = coerce_decimal((anchors.get("total") or {}).get("value"))
    if sub is not None and gst is not None and tot is not None and abs(sub + gst - tot) > Decimal("0.05"):
        hint_keys.discard("subtotal")
        hint_keys.discard("gst")

    preamble = ""
    lines_out = []
    if issuer:
        lines_out.append(
            f"VENDOR_NAME (the company that ISSUED this invoice — it owns the email/web "
            f"domain '{issuer}'; this is NOT the bill-to/customer): {issuer}"
        )
    lines_out += [
        f"{_ANCHOR_DISPLAY.get(k, k)}: {anchors[k]['value']}"
        for k, _ in _ANCHOR_LABELS
        if k in hint_keys and anchors.get(k, {}).get("value")
    ]
    if lines_out:
        preamble = (
            "[LAYOUT-DETECTED FIELDS] (label->value paired by position; trust these "
            "for the matching fields)\n" + "\n".join(lines_out) + "\n\n[DOCUMENT]\n"
        )
    return preamble + "\n".join(body_parts), anchors
