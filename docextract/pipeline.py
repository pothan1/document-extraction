"""End-to-end extraction pipeline: file -> Markdown + structured JSON.

Runs the parse stage (Docling) and the extract stage (Ollama) SEQUENTIALLY so
we never hold the Docling model set and the Ollama model resident at the same
time -- important on a 16 GB CPU-only box.

This is the single seam between the two halves of the system; the API/worker
and the eval harness both call `run()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .schemas import DEFAULT_SCHEMA, ExtractionEnvelope, get_schema


@dataclass
class PipelineResult:
    path: Path
    schema_name: str
    route: str
    num_pages: int
    markdown: str
    envelope: ExtractionEnvelope
    elements: list[dict] = field(default_factory=list)


def run(path: str | Path, schema_name: str = DEFAULT_SCHEMA) -> PipelineResult:
    path = Path(path)
    schema_model = get_schema(schema_name)

    # --- Stage 1: parse (Docling) -------------------------------------
    from .parse import parse_document

    parsed = parse_document(path)

    # --- Stage 2: extract (Ollama) ------------------------------------
    from .confidence import build_envelope
    from .extractor import extract

    ext = extract(parsed.markdown, schema_model)
    envelope = build_envelope(
        schema_name=schema_name,
        instance=ext.instance,
        retries_used=ext.retries_used,
        error=ext.error,
    )

    return PipelineResult(
        path=path,
        schema_name=schema_name,
        route=parsed.route.value,
        num_pages=parsed.num_pages,
        markdown=parsed.markdown,
        envelope=envelope,
        elements=parsed.elements,
    )


def run_invoice(path: str | Path) -> PipelineResult:
    """Invoice flow: RapidOCR (PP-OCRv6) text -> Qwen -> standard Invoice fields.

    Reuses the LLM extractor + confidence envelope; the document overlay uses the
    OCR line boxes instead of Docling layout regions.
    """
    path = Path(path)
    schema_model = get_schema("invoice")

    from .ocr import ocr_document

    ocr = ocr_document(path)

    from .confidence import build_envelope
    from .extractor import extract

    # Feed the column-preserved layout text (with the geometric anchor preamble)
    # to the LLM; fall back to flat reading-order text if layout is unavailable.
    ext = extract(ocr.layout_text or ocr.text, schema_model)
    envelope = build_envelope("invoice", ext.instance, ext.retries_used, ext.error)

    return PipelineResult(
        path=path,
        schema_name="invoice",
        route="ocr",
        num_pages=len(ocr.pages),
        markdown=ocr.text,
        envelope=envelope,
        elements=ocr.elements,
    )


if __name__ == "__main__":
    import json
    import sys

    target = sys.argv[1]
    schema = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_SCHEMA
    res = run(target, schema)
    print(
        f"route={res.route}  pages={res.num_pages}  "
        f"status={res.envelope.status}  confidence={res.envelope.overall_confidence}"
    )
    print("---- ENVELOPE ----")
    print(json.dumps(res.envelope.model_dump(mode="json"), indent=2))
    print("---- MARKDOWN (first 1500 chars) ----")
    print(res.markdown[:1500])
