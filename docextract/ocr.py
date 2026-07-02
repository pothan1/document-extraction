"""OCR via RapidOCR (PP-OCRv6 ONNX models, CPU).

Renders the document to page images (PDF via pypdfium2; images directly), runs
PP-OCRv6 on each page, and returns:
  * `text`     — all recognized lines in reading order (fed to the LLM),
  * `pages`    — per-page size + lines (normalized boxes), and
  * `elements` — a flat list of line boxes for the document overlay.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import config  # noqa: F401  (truststore + offline env, imported before rapidocr)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def render_pages(path: str | Path, scale: float = 2.0, max_pages: int = 25):
    """Return a list of PIL RGB page images."""
    from PIL import Image

    path = Path(path)
    if path.suffix.lower() in IMAGE_EXTS:
        return [Image.open(path).convert("RGB")]

    import pypdfium2 as pdfium

    pages = []
    with config.PDFIUM_LOCK:  # PDFium is not thread-safe; serialize access
        pdf = pdfium.PdfDocument(str(path))
        try:
            for i in range(min(len(pdf), max_pages)):
                page = pdf[i]
                try:
                    pages.append(page.render(scale=scale).to_pil())
                finally:
                    page.close()
        finally:
            pdf.close()
    return pages


@dataclass
class OcrResult:
    text: str
    pages: list[dict] = field(default_factory=list)      # [{width,height,lines:[{bbox,text,score}]}]
    elements: list[dict] = field(default_factory=list)   # [{page,label,text,bbox}] for overlay
    layout_text: str = ""                                # column-preserved text + anchor preamble (-> LLM)
    anchors: dict = field(default_factory=dict)           # geometric label -> {value, bbox} pairs


def ocr_document(path: str | Path) -> OcrResult:
    import numpy as np

    engine = _engine()
    pages_img = render_pages(path)
    pages: list[dict] = []
    elements: list[dict] = []
    text_parts: list[str] = []

    for pi, img in enumerate(pages_img, 1):
        W, H = img.size
        res = engine(np.array(img))
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None) or []
        scores = getattr(res, "scores", None) or []

        rows = []
        for j, txt in enumerate(txts):
            if boxes is None or j >= len(boxes):
                continue
            poly = boxes[j]
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            score = float(scores[j]) if j < len(scores) else None
            rows.append((y0, x0, txt, [x0 / W, y0 / H, x1 / W, y1 / H], score))

        # Reading order: bucket by row (~1.2% of page height), then left-to-right.
        bucket = max(1.0, H * 0.012)
        rows.sort(key=lambda r: (round(r[0] / bucket), r[1]))

        lines = []
        for _y, _x, txt, bbox, score in rows:
            lines.append({"bbox": bbox, "text": txt, "score": score})
            elements.append({"page": pi, "label": "line", "text": txt, "bbox": bbox})
            text_parts.append(txt)
        pages.append({"width": W, "height": H, "lines": lines})
        text_parts.append("")  # page separator

    # Rebuild 2D structure from the line boxes: a column-preserved layout_text
    # (fed to the LLM instead of the interleaved reading-order stream) and the
    # geometric label->value anchors. Flat .text/.elements are left untouched so
    # the existing UI overlay keeps working.
    from . import layout

    layout_text, anchors = layout.build([p["lines"] for p in pages])

    return OcrResult(
        text="\n".join(text_parts).strip(),
        pages=pages,
        elements=elements,
        layout_text=layout_text,
        anchors=anchors,
    )


if __name__ == "__main__":
    import sys

    r = ocr_document(sys.argv[1])
    print(f"pages={len(r.pages)} lines={len(r.elements)}")
    print("---- TEXT (first 1200 chars) ----")
    print(r.text[:1200])
