"""docextract — a local, offline-first document extraction prototype.

Pipeline: triage -> Docling parse (Markdown) -> local-LLM structured extraction
(schema-enforced JSON) -> validation/confidence -> storage/API/UI.
"""

__version__ = "0.1.0"
