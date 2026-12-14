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
VECTOR_K = 10         # candidates from ChromaDB (semantic search)
BM25_K = 10           # candidates from BM25 (exact keywords such as "Band-3", "Tier-1")
RRF_K = 60            # reciprocal-rank-fusion constant
TOP_K = 4             # chunks kept after cross-encoder re-ranking and sent to the LLM
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# If even the best re-ranked chunk scores below this, nothing relevant was retrieved:
# return [not found] without calling the LLM. Measured: answerable questions score >= +3.6,
# the not-found questions Q2/Q5 score -11.2 / -4.0.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-3.0"))

NOT_FOUND = "[not found]"
