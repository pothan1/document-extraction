"""Structured extraction from OCR text using a local Ollama model (Qwen).

Performance note: constraining decoding to a *full JSON Schema grammar* is very
slow on CPU for a large schema (minutes per doc). Instead we constrain to valid
JSON (`format="json"`) and steer structure with a compact key-template in the
prompt, then enforce correctness with a Pydantic **validate -> repair** loop.
This is far faster and just as reliable for a capable instruct model.

Anti-hallucination: temperature=0, extractive prompt, optional fields default to
null (the model reports "absent" instead of guessing), strict Pydantic validation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, ValidationError

from . import config

_SYSTEM_PROMPT = (
    "You are a precise invoice-extraction engine. Extract values ONLY from the document "
    "text the user provides. Never invent data. If a field is not present, use null.\n"
    "Dates on these documents are AUSTRALIAN format: day/month/year (the FIRST number is the "
    "day). Convert each to ISO YYYY-MM-DD keeping that meaning — e.g. 02/03/2026 is 2 March, "
    "so 2026-03-02 (NOT 2026-02-03). Numbers must be plain decimals with no currency symbols "
    "or thousands separators.\n"
    "Field rules:\n"
    "- invoice_number: return ONLY the identifier itself (e.g. '4053450'), never the label "
    "around it such as 'TAX INVOICE NO.' or 'Invoice #'.\n"
    "- invoice_date: the date labelled 'INVOICE DATE'. Do NOT put the 'PLEASE PAY BY' or "
    "'DUE DATE' value here — that is due_date.\n"
    "- due_date: the 'PLEASE PAY BY' / 'DUE DATE' value (when present).\n"
    "- vendor_name: the company that ISSUED the invoice (the supplier). It is the business "
    "identified by the ABN, website/email domain and logo — usually in the header logo or the "
    "footer payment block — NOT the bill-to/customer the invoice is addressed to (e.g. issuer "
    "'Noosa Electric Co', not the addressee 'Daikin Australia Pty Ltd').\n"
    "- line_items: list each distinct line once; never repeat the same line item.\n"
    "Return ONLY a single JSON object — no prose, no code fences."
)

_MAX_TEXT_CHARS = 16000
_NUM_CTX = 8192


@dataclass
class ExtractionResult:
    instance: Optional[BaseModel]
    raw_text: str
    retries_used: int
    error: Optional[str] = None
    raw_history: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.instance is not None


def _client():
    from ollama import Client

    return Client(host=config.OLLAMA_HOST)


def _msg_content(resp) -> str:
    msg = getattr(resp, "message", None)
    if msg is not None:
        return getattr(msg, "content", "") or ""
    return resp["message"]["content"]


def _skeleton(model: type[BaseModel]) -> str:
    """Compact JSON key-template derived from the Pydantic model (cheap to decode)."""
    obj: dict = {}
    for name, fld in model.model_fields.items():
        ann = str(fld.annotation)
        if name == "line_items" or "LineItem" in ann:
            obj[name] = [{"description": None, "quantity": None, "unit_price": None, "gst": None, "amount": None}]
        else:
            obj[name] = None
    return json.dumps(obj, indent=2)


def _truncate(text: str, max_chars: int = _MAX_TEXT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: int(max_chars * 0.75)] + "\n...[truncated]...\n" + text[-int(max_chars * 0.25) :]


def _salvage(model: type[BaseModel], raw: str) -> Optional[BaseModel]:
    """Last-resort: build the model from raw JSON, keeping known keys and
    dropping any individual fields that fail validation (so we return partial
    data instead of nothing)."""
    try:
        data = json.loads(raw)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict):
        return None
    clean = {k: v for k, v in data.items() if k in model.model_fields}
    try:
        return model.model_validate(clean)
    except ValidationError as e:
        for err in e.errors():
            loc = err.get("loc") or ()
            if loc:
                clean.pop(loc[0], None)  # drop the offending top-level field
        try:
            return model.model_validate(clean)
        except Exception:  # noqa: BLE001
            return None


def extract(
    text: str,
    schema_model: type[BaseModel],
    model: Optional[str] = None,
    max_retries: Optional[int] = None,
) -> ExtractionResult:
    model = model or config.OLLAMA_MODEL
    max_retries = config.EXTRACT_MAX_RETRIES if max_retries is None else max_retries

    skeleton = _skeleton(schema_model)
    doc = _truncate(text)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Fill this JSON template from the document. Keep these EXACT keys, "
                "use null for anything not present:\n"
                f"{skeleton}\n\n=== DOCUMENT ===\n{doc}\n=== END ==="
            ),
        },
    ]

    client = _client()
    raw_history: list[str] = []
    last_error: Optional[str] = None
    raw = ""

    for attempt in range(max_retries + 1):
        resp = client.chat(
            model=model,
            messages=messages,
            format="json",  # valid JSON only — fast; structure steered by the template
            options={"temperature": 0, "num_ctx": _NUM_CTX},
        )
        raw = _msg_content(resp)
        raw_history.append(raw)
        try:
            instance = schema_model.model_validate_json(raw)
            return ExtractionResult(instance=instance, raw_text=raw, retries_used=attempt, raw_history=raw_history)
        except Exception as e:  # noqa: BLE001  (ValidationError or JSON error -> repair)
            last_error = str(e)
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"That JSON failed validation:\n{last_error}\n"
                        "Return corrected JSON with the same keys. Use null for absent fields, "
                        "ISO dates (YYYY-MM-DD), and plain decimal numbers."
                    ),
                }
            )

    # Retries exhausted — salvage whatever fields are valid rather than return blank.
    salvaged = _salvage(schema_model, raw)
    return ExtractionResult(
        instance=salvaged,
        raw_text=raw,
        retries_used=max_retries,
        error=None if salvaged is not None else last_error,
        raw_history=raw_history,
    )
