"""Retrieval-augmented answering over the NovaPay HR manual, strictly grounded in the PDF."""

import json
import os
import re

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from google import genai
from google.genai import types

import config
import ingest

PROMPT = """You are NovaPay's HR policy assistant. Answer the employee's question using ONLY the
context chunks below, which were retrieved from the NovaPay Global HR, Compensation & Benefits Manual.

Rules:
- Use only facts stated in the context. Do not use outside knowledge, guesses or assumptions.
- If the context does not contain the answer, set "answer" to exactly "[not found]" and "chunk_ids" to [].
- Otherwise answer concisely and completely, keeping the exact figures and units from the context.
- "chunk_ids" must list the IDs of the chunks the answer comes from.

Reply with JSON only: {{"answer": "<string>", "chunk_ids": ["<chunk id>", ...]}}

Context:
{context}

Question: {question}"""

_client = None


def _llm() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    col = ingest.get_collection()
    if col.count() == 0:          # first run only; afterwards the persisted DB is reused
        col = ingest.build()
    res = col.query(query_embeddings=ingest.embed([question]), n_results=k)
    return [
        {"id": cid, "page": meta["page"], "text": doc, "distance": dist}
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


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


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    chunks = retrieve(question)
    context = "\n\n".join(f"[chunk_id: {c['id']} | page: {c['page']}]\n{c['text']}" for c in chunks)
    raw = _generate(PROMPT.format(context=context, question=question))

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {"answer": config.NOT_FOUND, "chunk_ids": []}

    text = str(data.get("answer", "")).strip()
    if not text or text.strip('"').lower() == config.NOT_FOUND:
        return {"answer": config.NOT_FOUND, "sources": []}

    by_id = {c["id"]: c for c in chunks}
    cited = [cid for cid in data.get("chunk_ids", []) if cid in by_id]  # only chunks actually retrieved
    if not cited:                       # an answer with no evidence in the context is not grounded
        return {"answer": config.NOT_FOUND, "sources": []}
    sources = [f"page {by_id[cid]['page']} (chunk {cid})" for cid in cited]
    return {"answer": text, "sources": sources}


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or input("Question: ")
    print(json.dumps(answer(q), indent=2))
