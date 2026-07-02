"""Parse a document into clean Markdown + structured Docling JSON + element boxes.

Runs triage to decide whether OCR is needed, converts with the appropriate
cached Docling converter, and exports:
  * full Markdown (Output #1),
  * the structured Docling dict,
  * a flat list of layout elements with normalized bounding boxes + labels,
    used by the UI to overlay detected regions on the rendered original.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .converters import get_converter
from .triage import Route, TriageResult, triage


@dataclass
class ParsedDocument:
    path: Path
    route: Route
    markdown: str
    docling_dict: dict[str, Any]
    num_pages: int
    triage_summary: str
    elements: list[dict] = field(default_factory=list)


def _safe_page_count(document) -> int:
    try:
        return len(document.pages)
    except Exception:  # noqa: BLE001
        return 0


def _page_sizes(document) -> dict[int, tuple[float, float]]:
    """Map 1-based page number -> (width, height) in PDF points."""
    sizes: dict[int, tuple[float, float]] = {}
    try:
        for page_no, page in document.pages.items():
            size = page.size
            sizes[int(page_no)] = (float(size.width), float(size.height))
    except Exception:  # noqa: BLE001
        pass
    return sizes


def _extract_elements(document) -> list[dict]:
    """Flatten Docling items into {page, label, text, bbox} with bbox normalized
    to 0..1 in top-left origin, so the UI can overlay them at any render scale."""
    elements: list[dict] = []
    sizes = _page_sizes(document)
    try:
        items = document.iterate_items()
    except Exception:  # noqa: BLE001
        return elements

    for entry in items:
        item = entry[0] if isinstance(entry, tuple) else entry
        prov = getattr(item, "prov", None) or []
        label = getattr(item, "label", None)
        label_str = getattr(label, "value", None) or (str(label) if label else "")
        text = getattr(item, "text", "") or ""
        for p in prov:
            page_no = getattr(p, "page_no", None)
            bbox = getattr(p, "bbox", None)
            if page_no is None or bbox is None:
                continue
            w, h = sizes.get(int(page_no), (0.0, 0.0))
            if not w or not h:
                continue
            try:
                l, t, r, b = float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)
            except Exception:  # noqa: BLE001
                continue
            # Normalize to top-left origin regardless of Docling's coord origin.
            origin = str(getattr(bbox, "coord_origin", "")).upper()
            if "BOTTOM" in origin:
                y_top, y_bot = h - max(t, b), h - min(t, b)
            else:
                y_top, y_bot = min(t, b), max(t, b)
            x_left, x_right = min(l, r), max(l, r)
            elements.append(
                {
                    "page": int(page_no),
                    "label": str(label_str).replace("DocItemLabel.", "").lower(),
                    "text": text[:240],
                    "bbox": [x_left / w, y_top / h, x_right / w, y_bot / h],
                }
            )
    return elements


def parse_document(path: str | Path) -> ParsedDocument:
    path = Path(path)
    tri: TriageResult = triage(path)
    do_ocr = tri.needs_ocr

    converter = get_converter(do_ocr=do_ocr)
    result = converter.convert(str(path))
    document = result.document

    markdown = document.export_to_markdown()
    docling_dict = document.export_to_dict()
    elements = _extract_elements(document)
    num_pages = len(tri.pages) if tri.pages else _safe_page_count(document)

    return ParsedDocument(
        path=path,
        route=tri.doc_route,
        markdown=markdown,
        docling_dict=docling_dict,
        num_pages=num_pages,
        triage_summary=tri.summary(),
        elements=elements,
    )


if __name__ == "__main__":
    import sys

    parsed = parse_document(sys.argv[1])
    print(f"route={parsed.route.value}  pages={parsed.num_pages}  elements={len(parsed.elements)}")
    print(parsed.triage_summary)
    labels = {}
    for el in parsed.elements:
        labels[el["label"]] = labels.get(el["label"], 0) + 1
    print("element labels:", labels)
    print("---- MARKDOWN (first 1500 chars) ----")
    print(parsed.markdown[:1500])
