"""Retrieval-augmented answering over the NovaPay HR manual, strictly grounded in the PDF.

Retrieval pipeline (hybrid + re-rank):
  1. Semantic search in ChromaDB (MiniLM embeddings)       -> top VECTOR_K chunks
  2. Keyword search with BM25 over the same chunks          -> top BM25_K chunks
  3. Reciprocal Rank Fusion merges both candidate lists
  4. A cross-encoder re-scores every (question, chunk) pair -> best TOP_K chunks
  5. Relevance gate: if the best score < MIN_RERANK_SCORE, answer [not found] (no LLM call)
  6. Gemini answers only from those chunks and cites chunk IDs; citations are verified
"""

import json
import os
import re

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

import config
import ingest

PROMPT = """You are NovaPay's HR policy assistant. Answer the employee's question using ONLY the
context chunks below, which were retrieved from the NovaPay Global HR, Compensation & Benefits Manual.

Rules:
- Use only facts stated in the context. Do not use outside knowledge, guesses or assumptions.
- If the context does not contain the answer, set "answer" to exactly "[not found]" and "chunk_ids" to [].
- If the context answers only part of the question, answer that part and say which part is not stated.
- Otherwise answer concisely and completely, keeping the exact figures and units from the context.
- "chunk_ids" must list the IDs of the chunks the answer comes from.

Reply with JSON only: {{"answer": "<string>", "chunk_ids": ["<chunk id>", ...]}}

Context:
{context}

Question: {question}"""

_client = None
_reranker = None
_bm25 = None      # (BM25Okapi index, chunk records) built from the persisted ChromaDB collection


def _tokens(text: str) -> list[str]:
    # keeps hyphenated terms like "band-3" and "tier-1" as single tokens
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def _collection():
    col = ingest.get_collection()
    if col.count() == 0:          # first run only; afterwards the persisted DB is reused
        col = ingest.build()
    return col


def _bm25_index():
    global _bm25
    if _bm25 is None:
        data = _collection().get(include=["documents", "metadatas"])
        records = [
            {"id": i, "text": d, "page": m["page"]}
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])
        ]
        _bm25 = (BM25Okapi([_tokens(r["text"]) for r in records]), records)
    return _bm25


def _rerank_model() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(config.RERANK_MODEL)
    return _reranker


def _llm() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    """Hybrid retrieval (ChromaDB vectors + BM25), fused with RRF, then cross-encoder re-ranked."""
    col = _collection()
    bm25, records = _bm25_index()
    by_id = {r["id"]: r for r in records}

    vec = col.query(query_embeddings=ingest.embed([question]), n_results=config.VECTOR_K)["ids"][0]
    scores = bm25.get_scores(_tokens(question))
    kw = [records[i]["id"] for i in sorted(range(len(records)), key=lambda i: -scores[i])[: config.BM25_K]]

    fused: dict[str, float] = {}
    for ranked in (vec, kw):
        for rank, cid in enumerate(ranked):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank + 1)
    candidates = sorted(fused, key=fused.get, reverse=True)

    ce_scores = _rerank_model().predict([(question, by_id[c]["text"]) for c in candidates])
    ranked = sorted(zip(candidates, ce_scores), key=lambda x: -x[1])[:k]
    return [{**by_id[cid], "score": float(s)} for cid, s in ranked]


def _generate(prompt: str) -> str:
    last_err = None
    for model in [config.LLM_MODEL, *config.FALLBACK_MODELS]:
        try:
            resp = _llm().models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"),
            )
            return resp.text
        except Exception as e:  # quota / unknown model -> try the next one
            last_err = e
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def _parse(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw or "", re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}


def answer_with_details(question: str) -> dict:
    """answer() plus the retrieved chunks and their scores (used by the UI and evaluation)."""
    chunks = retrieve(question)
    not_found = {"answer": config.NOT_FOUND, "sources": [], "chunks": chunks}

    if not chunks or chunks[0]["score"] < config.MIN_RERANK_SCORE:
        return {**not_found, "reason": "no relevant chunk retrieved"}

    context = "\n\n".join(f"[chunk_id: {c['id']} | page: {c['page']}]\n{c['text']}" for c in chunks)
    data = _parse(_generate(PROMPT.format(context=context, question=question)))

    text = str(data.get("answer", "")).strip()
    if not text or text.strip('"').lower() == config.NOT_FOUND:
        return {**not_found, "reason": "LLM found no answer in the retrieved chunks"}

    by_id = {c["id"]: c for c in chunks}
    cited = list(dict.fromkeys(cid for cid in data.get("chunk_ids", []) if cid in by_id))
    if not cited:  # an answer that cites no retrieved chunk is not grounded
        return {**not_found, "reason": "answer cited no retrieved chunk"}

    sources = [f"page {by_id[cid]['page']} (chunk {cid})" for cid in cited]
    return {"answer": text, "sources": sources, "chunks": chunks, "reason": "grounded"}


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    r = answer_with_details(question)
    return {"answer": r["answer"], "sources": r["sources"]}


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or input("Question: ")
    print(json.dumps(answer(q), indent=2))
