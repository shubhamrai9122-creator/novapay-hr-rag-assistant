"""PDF ingestion -> cleaning -> chunking -> embeddings -> persistent ChromaDB.

Run once:  python ingest.py          (skips work if the DB is already built)
Rebuild:   python ingest.py --rebuild
"""

import re
import sys

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

import config

try:  # keep the console output clean: no model-loading progress bars
    from transformers.utils import logging as _hf_logging

    _hf_logging.disable_progress_bar()
    _hf_logging.set_verbosity_error()
except Exception:
    pass

# Boilerplate repeated on every page: dropped so it does not dominate the embeddings.
BOILERPLATE = [
    re.compile(r"^NovaPay Global Human Resources, Compensation & Benefits Manual - Official Reference Corpus$"),
    re.compile(r"^Document Page \d+ of \d+$"),
    re.compile(r"^Page \d+ of \d+ \| Confidential Assessment Corpus - Do Not Distribute$"),
    re.compile(r"^=+$"),
]

_embedder = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def embed(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts, normalize_embeddings=True).tolist()


def get_collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def load_pages(pdf_path=config.PDF_PATH) -> list[dict]:
    """1. PDF ingestion: one record per page, with its 1-based page number."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        lines = (page.extract_text() or "").splitlines()
        kept = [ln.strip() for ln in lines if ln.strip() and not any(p.match(ln.strip()) for p in BOILERPLATE)]
        pages.append({"page": i, "text": "\n".join(kept)})
    return pages


def chunk_pages(pages: list[dict]) -> list[dict]:
    """2. Chunking: split each page with overlap; IDs look like p011_c00 (page 11, chunk 0)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for p in pages:
        for j, piece in enumerate(splitter.split_text(p["text"])):
            chunks.append({"id": f"p{p['page']:03d}_c{j:02d}", "page": p["page"], "text": piece})
    return chunks


def build(rebuild: bool = False):
    col = get_collection()
    if col.count() and not rebuild:
        print(f"ChromaDB already has {col.count()} chunks in {config.CHROMA_DIR} - reusing it (no re-embedding).")
        return col
    if rebuild and col.count():
        chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False)).delete_collection(config.COLLECTION)
        col = get_collection()

    pages = load_pages()
    chunks = chunk_pages(pages)
    print(f"Loaded {len(pages)} pages -> {len(chunks)} chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")

    # 3. Embeddings + 4. ChromaDB (persisted to disk by PersistentClient)
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embed([c["text"] for c in chunks]),
        metadatas=[{"page": c["page"], "source": config.PDF_PATH.name} for c in chunks],
    )
    print(f"Stored {col.count()} chunks with {config.EMBEDDING_MODEL} embeddings in {config.CHROMA_DIR}")
    return col


if __name__ == "__main__":
    build(rebuild="--rebuild" in sys.argv)
