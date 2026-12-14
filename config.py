"""Shared settings. Secrets and model names come from .env / environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Secrets / models (never hardcoded) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")
# Tried in order if the main model is unavailable or out of free-tier quota.
FALLBACK_MODELS = [m for m in os.getenv("FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3-flash-preview").split(",") if m]
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Corpus / storage ---
PDF_PATH = ROOT / "data" / "novapay_global_hr_manual_50p.pdf"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "novapay_hr_manual"

# --- Chunking / retrieval ---
CHUNK_SIZE = 600      # characters; one policy section fits in one or two chunks
CHUNK_OVERLAP = 120   # a sentence cut at a boundary still appears whole in a neighbour chunk
TOP_K = 5             # chunks retrieved per question

NOT_FOUND = "[not found]"
