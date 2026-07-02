# docextract

A **local, offline-first document extraction prototype**. Upload a document and get back:

1. **Clean Markdown** of the whole document (layout-aware, tables preserved), and
2. **Validated, schema-enforced structured JSON** with confidence + a `needs_review` flag.

It runs entirely on your machine (CPU only) using open-weight models. It's a pragmatic,
single-machine subset of the enterprise hybrid pipeline described in
*"The Architecture and Economics of Modern Document Text Extraction Systems."*

```
upload (PDF/PNG/JPG)
   → triage (digital text layer vs scanned?  pypdfium2)
   → Docling parse (layout + TableFormer + RapidOCR)  → Markdown  (Output #1)
   → local LLM extraction (Ollama, schema-constrained) → validate/repair (Pydantic)
   → confidence + needs_review                          → ExtractionEnvelope JSON  (Output #2)
   → SQLite + FastAPI + Streamlit UI
```

## Architecture map (report concept → this prototype)

| Report concept | Here |
|---|---|
| Triage / classify | `pypdfium2` text-layer probe → NATIVE vs OCR (`triage.py`) |
| Layout detection | Docling `docling-layout-heron` |
| OCR | Docling + **RapidOCR** (ONNX, CPU, no system Tesseract) |
| Table structure | Docling **TableFormer** → Markdown/HTML |
| Markdown output | `DoclingDocument.export_to_markdown()` |
| Schema-enforced JSON | Pydantic v2 + **Ollama** `format=<json schema>` |
| Validation / normalization | Pydantic validators (ISO dates, Decimal), `extra="forbid"` |
| Hallucination mitigation | `temperature=0`, schema-constrained decoding, null-for-absent |
| Event-driven scaling, VLM route, sandwich-PDF, ColPali | **deferred** (see bottom) |

---

## Setup (one time)

Requires **Python 3.11** (use it even though 3.13/3.14 are present — widest ML wheel coverage).

### 1. Create the venv + install Python deps

```powershell
cd C:\Users\pothan.reddy_crmit\Desktop\docextract
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip

# CPU torch FIRST (deterministic; avoids a CUDA build)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# everything else
pip install -r requirements.txt
```

### 2. Install Ollama + pull a small model

Install **Ollama for Windows**: <https://ollama.com/download/windows> (runs as a tray app on `127.0.0.1:11434`).

```powershell
ollama pull qwen2.5:3b      # ~1.9 GB; the default extraction model
# optional backup: ollama pull granite3.3:2b
```

### 3. Pre-download Docling models (enables offline)

```powershell
python scripts/prefetch_models.py
```

Then, for **fully offline** runs, copy `.env.example` → `.env` and set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` (and optionally `DOCLING_ARTIFACTS_PATH`).

> **Disk note:** the default pipeline + one LLM ≈ **5–6 GB**. You have ~14.8 GB free — fine. The
> deferred VLM route would add ~2 GB.

---

## Run the prototype (3 terminals)

```powershell
# Terminal 1 — Ollama (usually already running as a tray app)
ollama serve

# Terminal 2 — API
.\.venv\Scripts\Activate.ps1
uvicorn docextract.api:app --port 8800        # no --reload (it resets the worker thread)

# Terminal 3 — UI
.\.venv\Scripts\Activate.ps1
streamlit run ui/streamlit_app.py             # opens http://localhost:8501
```

Upload a document in the browser → watch it run → see Markdown + JSON side by side.

---

## CLI / smoke tests (no web layer)

```powershell
.\.venv\Scripts\Activate.ps1

# Triage only: is each page native-text or scanned?
python -m docextract.triage path\to\file.pdf

# Parse only: route + Markdown preview
python -m docextract.parse path\to\file.pdf

# Full pipeline: Markdown + structured JSON envelope
python -m docextract.pipeline path\to\invoice.pdf invoice
python -m docextract.pipeline path\to\file.pdf generic
```

> The `parse` step on a **scanned** page is the key check that RapidOCR/onnxruntime is wired —
> if OCR output is empty, you installed `docling` without the `[rapidocr]` extra.

---

## Evaluation

Put a few documents + gold labels in `eval/samples/` (see `eval/samples/README.md`), then:

```powershell
python eval/run_eval.py invoice
```

Reports per-field **precision / recall / F1**, **schema-validity rate**, and **per-doc latency**.

---

## Schemas

Two ship by default (`docextract/schemas.py`):

- **`generic`** — `doc_type`, `title`, `summary`, `key_values`, `dates`, `entities`. Works on any doc.
- **`invoice`** — strict typed example: `invoice_number`, `invoice_date` (ISO), `vendor`, `currency`,
  `subtotal`/`tax`/`total` (Decimal), `line_items`.

Add your own: define a Pydantic model in `schemas.py` and register it in `SCHEMAS`.

---

## Layout

```
docextract/            # the package
  config.py            # paths, offline env vars, model names, tuning thresholds
  triage.py            # pypdfium2 text-layer probe → Route
  converters.py        # Docling DocumentConverter (default pipeline, cached)
  parse.py             # triage → convert → Markdown + Docling dict
  schemas.py           # Pydantic schemas + ExtractionEnvelope
  normalize.py         # date/currency normalization
  extractor.py         # Ollama format=schema + validate/repair loop
  confidence.py        # heuristic confidence + needs_review
  pipeline.py          # parse → extract (sequential)  [single seam]
  db.py                # SQLite (SQLModel): Job + Result
  worker.py            # single-thread executor
  api.py               # FastAPI endpoints
ui/streamlit_app.py    # Streamlit front-end (separate process)
eval/run_eval.py       # evaluation harness
scripts/prefetch_models.py
```

---

## Deferred (documented next steps)

- **Granite-Docling-258M VLM route** for degraded scans/handwriting (third triage tier).
- **Needleman-Wunsch alignment → searchable "sandwich PDF"** with an invisible text layer.
- **ColPali visual retrieval** / multi-agent chart-extraction verifier loops.
- **Cloud fallback** (e.g. Claude) for hard pages — a config switch in `extractor.py`/`converters.py`.
- **Event-driven scaling** (Kafka + multiple GPU workers).
# document-extraction
