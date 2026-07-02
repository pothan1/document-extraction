"""Central configuration for docextract.

Importing this module loads .env (if present) and wires up the offline/runtime
environment variables that Docling + HuggingFace transformers read at import
time. For that reason it must be imported BEFORE docling anywhere in the app
(the parsing modules do `from . import config` first).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

# Use the OS (Windows) trust store for TLS. Behind a corporate SSL-inspection
# proxy, Python's bundled certifi store does not trust the proxy's root CA, so
# huggingface_hub model downloads fail with CERTIFICATE_VERIFY_FAILED. The
# Windows store already trusts that CA, so route TLS through it. No-op if the
# package is missing or injection fails.
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:  # noqa: BLE001
    pass

# An expired/invalid HuggingFace token in the environment or token store causes
# 401 Unauthorized even on PUBLIC model repos (all models we use are public).
# Disable implicit token use so model downloads are anonymous and succeed, and
# drop any token env vars from THIS process only (your global HF login is left
# untouched). Override by setting HF_HUB_DISABLE_IMPLICIT_TOKEN=0 in .env.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
for _tok_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
    os.environ.pop(_tok_var, None)

# Windows without Developer Mode/admin can't use symlinks for the HF cache;
# silence the noisy warning (caching still works, just copies instead of links).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# --- Paths ---------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
DATA_DIR = Path(os.getenv("DOCEXTRACT_DATA_DIR") or (PROJECT_ROOT / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
DB_PATH = DATA_DIR / "docextract.db"

for _d in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Offline / model artifacts ------------------------------------------
# Set env vars early so docling/transformers honor them on import.
HF_HUB_OFFLINE = _as_bool(os.getenv("HF_HUB_OFFLINE"), default=False)
TRANSFORMERS_OFFLINE = _as_bool(os.getenv("TRANSFORMERS_OFFLINE"), default=False)
if HF_HUB_OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
if TRANSFORMERS_OFFLINE:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

DOCLING_ARTIFACTS_PATH = os.getenv("DOCLING_ARTIFACTS_PATH") or None
if DOCLING_ARTIFACTS_PATH:
    os.environ["DOCLING_ARTIFACTS_PATH"] = DOCLING_ARTIFACTS_PATH

# --- Ollama --------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

# --- Pipeline tuning -----------------------------------------------------
TABLEFORMER_MODE = (os.getenv("TABLEFORMER_MODE", "fast") or "fast").lower()  # fast | accurate
TRIAGE_MIN_CHARS = int(os.getenv("TRIAGE_MIN_CHARS", "100"))
EXTRACT_MAX_RETRIES = int(os.getenv("EXTRACT_MAX_RETRIES", "2"))
CONFIDENCE_REVIEW_THRESHOLD = float(os.getenv("CONFIDENCE_REVIEW_THRESHOLD", "0.6"))

# --- Concurrency ---------------------------------------------------------
# pypdfium2 (PDFium) is NOT thread-safe. The background worker opens/rasterizes
# PDFs while the API's /jobs/{id}/page/{n} endpoint renders pages on another
# thread; concurrent access corrupts PDFium's global state so a perfectly valid
# PDF fails to load ("Data format error"). Every PDFium document operation must
# be wrapped in this lock so only one thread touches PDFium at a time.
PDFIUM_LOCK = threading.Lock()

# --- API -----------------------------------------------------------------
API_HOST = os.getenv("DOCEXTRACT_API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("DOCEXTRACT_API_PORT", "8800"))
API_BASE_URL = os.getenv("DOCEXTRACT_API_BASE_URL", f"http://{API_HOST}:{API_PORT}")
