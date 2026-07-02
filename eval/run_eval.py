"""Lightweight evaluation harness.

For each document in eval/samples/ that has a matching `<name>.expected.json`
gold file, run the pipeline and compute per-field exact/normalized match, then
report field precision / recall / F1, schema-validity rate, hallucinations, and
arithmetic flags.

Gold file naming (either works):
    invoice1.pdf  ->  invoice1.pdf.expected.json   (preferred)
                  or  invoice1.expected.json

A gold value of `null` means "this field must be ABSENT": a populated prediction
there is scored as a hallucination (false positive), not skipped. `line_items`
is scored per row per cell, not as one all-or-nothing blob.

Usage (from repo root, venv active):
    python eval/run_eval.py [schema_name]      # default: invoice
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

# Allow running as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docextract.normalize import coerce_decimal, parse_date_to_iso  # noqa: E402
from docextract.pipeline import run, run_invoice  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
DOC_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
_LINE_ITEM_COLS = ("description", "quantity", "unit_price", "gst", "amount")


def _norm(value):
    """Normalize a leaf value for comparison (dates -> ISO, numbers -> Decimal str)."""
    if value is None:
        return None
    iso = parse_date_to_iso(value)
    if iso:
        return iso
    dec = coerce_decimal(value)
    if dec is not None:
        return str(dec)
    s = str(value).strip().lower()
    return s or None


def _is_set(value) -> bool:
    return value is not None and value != "" and not (isinstance(value, (list, dict)) and not value)


def _leaf(gold_val, pred_val) -> str:
    """Score one scalar field -> 'tp' | 'fp' | 'fn' | 'skip'.

    gold null  -> a populated prediction is a hallucination (fp); else skip.
    gold set   -> match=tp, missing=fn, wrong=fp.
    """
    gn = _norm(gold_val)
    if gn is None:
        return "fp" if _is_set(pred_val) and _norm(pred_val) is not None else "skip"
    pn = _norm(pred_val)
    if pn == gn:
        return "tp"
    return "fn" if pn is None else "fp"


def _tally(outcomes) -> tuple[int, int, int]:
    tp = sum(o == "tp" for o in outcomes)
    fp = sum(o == "fp" for o in outcomes)
    fn = sum(o == "fn" for o in outcomes)
    return tp, fp, fn


def _compare_line_items(pred_items, gold_items) -> list[str]:
    """Per-row, per-cell scoring. Rows are aligned by index; predicted rows
    beyond the gold count contribute a hallucination per populated cell."""
    outcomes: list[str] = []
    pred_items = pred_items if isinstance(pred_items, list) else []
    gold_items = gold_items if isinstance(gold_items, list) else []
    for i, g in enumerate(gold_items):
        if not isinstance(g, dict):
            continue
        p = pred_items[i] if i < len(pred_items) else {}
        p = p if isinstance(p, dict) else {}
        for col in _LINE_ITEM_COLS:
            if col not in g:
                continue
            outcomes.append(_leaf(g.get(col), p.get(col)))
    for j in range(len(gold_items), len(pred_items)):  # extra predicted rows
        p = pred_items[j] if isinstance(pred_items[j], dict) else {}
        for col in _LINE_ITEM_COLS:
            if _is_set(p.get(col)):
                outcomes.append("fp")
    return outcomes


def compare(pred: dict, gold: dict) -> tuple[int, int, int, int]:
    """Return (tp, fp, fn, hallucinations) over the fields present in gold.

    `hallucinations` is the subset of fp where gold was null (model invented a
    value for a field that should be absent)."""
    outcomes: list[str] = []
    halluc = 0
    for key, gold_val in gold.items():
        pred_val = pred.get(key)
        if key == "line_items" or (
            isinstance(gold_val, list) and gold_val and isinstance(gold_val[0], dict)
        ):
            outcomes.extend(_compare_line_items(pred_val, gold_val))
            continue
        o = _leaf(gold_val, pred_val)
        outcomes.append(o)
        if o == "fp" and _norm(gold_val) is None:
            halluc += 1
    tp, fp, fn = _tally(outcomes)
    return tp, fp, fn, halluc


def _find_gold(doc: Path) -> Path | None:
    for c in (doc.with_suffix(doc.suffix + ".expected.json"), doc.with_name(doc.stem + ".expected.json")):
        if c.exists():
            return c
    return None


def main(schema_name: str = "invoice") -> None:
    if not SAMPLES_DIR.exists():
        print(f"No samples dir at {SAMPLES_DIR}. Add docs + <name>.expected.json files.")
        return
    docs = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in DOC_SUFFIXES)
    if not docs:
        print(f"No sample documents found in {SAMPLES_DIR}.")
        return

    tot_tp = tot_fp = tot_fn = tot_hall = valid = scored = 0
    rows = []
    for doc in docs:
        gold_path = _find_gold(doc)
        if gold_path is None:
            print(f"  (skip {doc.name}: no expected.json)")
            continue
        gold = json.loads(gold_path.read_text(encoding="utf-8"))

        t0 = time.time()
        res = run_invoice(doc) if schema_name == "invoice" else run(doc, schema_name)
        dt = time.time() - t0

        env = res.envelope
        is_valid = env.status != "failed" and env.data is not None
        valid += int(is_valid)
        scored += 1

        tp, fp, fn, hall = compare(env.data or {}, gold)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_hall += hall
        arith = sum(1 for n in env.notes if n.startswith("arithmetic:"))
        rows.append((doc.name[:34], env.status, f"{env.overall_confidence:.2f}", tp, fp, fn, hall, arith, f"{dt:.0f}s"))

    if not scored:
        print("No documents had gold labels; nothing scored.")
        return

    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    print(f"\n{'doc':34} {'status':12} {'conf':5} {'tp':>3} {'fp':>3} {'fn':>3} {'hall':>4} {'ar':>3} {'lat':>5}")
    print("-" * 92)
    for r in rows:
        print(f"{r[0]:34} {r[1]:12} {r[2]:5} {r[3]:>3} {r[4]:>3} {r[5]:>3} {r[6]:>4} {r[7]:>3} {r[8]:>5}")
    print("-" * 92)
    print(f"Schema-validity rate: {valid}/{scored}   Hallucinations: {tot_hall}   (ar = arithmetic mismatches flagged)")
    print(f"Field precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "invoice")
