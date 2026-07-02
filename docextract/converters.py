"""Docling DocumentConverter construction (default pipeline, CPU only).

Two converters are built and cached:
  * do_ocr=False  -> born-digital PDFs (fast NATIVE path, OCR disabled)
  * do_ocr=True   -> scanned PDFs / images (RapidOCR enabled)

Both run layout analysis + TableFormer table-structure recognition on CPU.
The Granite-Docling VLM route is intentionally NOT wired here yet (deferred);
adding it later means a third converter using docling's VlmPipeline.
"""
from __future__ import annotations

from functools import lru_cache

from . import config  # imported first so offline env vars are set before docling loads


def _tableformer_mode():
    from docling.datamodel.pipeline_options import TableFormerMode

    if config.TABLEFORMER_MODE == "accurate":
        return TableFormerMode.ACCURATE
    return TableFormerMode.FAST


def _pipeline_options(do_ocr: bool):
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions

    opts = PdfPipelineOptions()
    opts.do_ocr = do_ocr
    opts.do_table_structure = True
    opts.table_structure_options.mode = _tableformer_mode()
    if do_ocr:
        # Explicit RapidOCR (ONNX, CPU, pip-only) for deterministic behavior.
        opts.ocr_options = RapidOcrOptions()
    if config.DOCLING_ARTIFACTS_PATH:
        opts.artifacts_path = config.DOCLING_ARTIFACTS_PATH
    return opts


@lru_cache(maxsize=2)
def get_converter(do_ocr: bool):
    """Return a cached DocumentConverter; `do_ocr` toggles the OCR engine."""
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_option = PdfFormatOption(pipeline_options=_pipeline_options(do_ocr))
    return DocumentConverter(
        format_options={
            InputFormat.PDF: pdf_option,
            InputFormat.IMAGE: pdf_option,
        }
    )
