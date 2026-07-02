"""Document triage: decide how each page should be transcribed.

Uses pypdfium2 (permissive license) to probe each PDF page's embedded text
layer. Pages with a real text layer take the fast NATIVE path; image-only /
scanned pages take the OCR path. Raster images always take OCR.

This is the local-prototype stand-in for the report's "Stage 1: Document
Classification and Triage". The VLM tier is intentionally deferred.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from . import config


class Route(str, Enum):
    NATIVE = "native"  # born-digital text layer present -> skip OCR (fast)
    OCR = "ocr"        # scanned / image-only -> needs OCR
    # VLM = "vlm"      # DEFERRED: degraded scans / handwriting (Granite-Docling)


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
PDF_SUFFIXES = {".pdf"}


@dataclass
class PageTriage:
    page_index: int
    char_count: int
    route: Route


@dataclass
class TriageResult:
    path: Path
    is_pdf: bool
    pages: list[PageTriage] = field(default_factory=list)

    @property
    def doc_route(self) -> Route:
        """Document-level route: OCR if ANY page needs OCR, else NATIVE.

        The default Docling pipeline toggles OCR for the whole document, so we
        collapse per-page routes to a single decision here.
        """
        if not self.pages:
            return Route.OCR
        if any(p.route is Route.OCR for p in self.pages):
            return Route.OCR
        return Route.NATIVE

    @property
    def needs_ocr(self) -> bool:
        return self.doc_route is Route.OCR

    def summary(self) -> str:
        native = sum(1 for p in self.pages if p.route is Route.NATIVE)
        ocr = sum(1 for p in self.pages if p.route is Route.OCR)
        return f"{len(self.pages)} page(s): {native} native, {ocr} ocr -> {self.doc_route.value}"


def _page_text(page) -> str:
    """Extract page text via pypdfium2, tolerant of minor API differences."""
    textpage = page.get_textpage()
    try:
        try:
            return textpage.get_text_range() or ""
        except AttributeError:  # older/newer naming
            return textpage.get_text_bounded() or ""
    finally:
        textpage.close()


def triage(path: str | Path, min_chars: int | None = None) -> TriageResult:
    """Classify a document into per-page transcription routes."""
    path = Path(path)
    min_chars = config.TRIAGE_MIN_CHARS if min_chars is None else min_chars
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        # Raster image: no text layer, always OCR.
        return TriageResult(path=path, is_pdf=False, pages=[PageTriage(0, 0, Route.OCR)])

    if suffix not in PDF_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix!r} ({path.name})")

    import pypdfium2 as pdfium

    result = TriageResult(path=path, is_pdf=True)
    with config.PDFIUM_LOCK:  # PDFium is not thread-safe; serialize access
        pdf = pdfium.PdfDocument(str(path))
        try:
            for i in range(len(pdf)):
                page = pdf[i]
                try:
                    text = _page_text(page)
                finally:
                    page.close()
                char_count = len(text.strip())
                route = Route.NATIVE if char_count >= min_chars else Route.OCR
                result.pages.append(PageTriage(i, char_count, route))
        finally:
            pdf.close()
    return result


if __name__ == "__main__":
    import sys

    res = triage(sys.argv[1])
    print(res.summary())
    for p in res.pages:
        print(f"  page {p.page_index}: {p.char_count} chars -> {p.route.value}")
