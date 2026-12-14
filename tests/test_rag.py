"""Tests. Retrieval and ingestion tests run offline; the end-to-end test needs GEMINI_API_KEY."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402
from main import QUESTIONS  # noqa: E402


def test_pdf_has_50_pages_and_chunks_map_to_pages():
    pages = ingest.load_pages()
    assert len(pages) == 50
    chunks = ingest.chunk_pages(pages)
    assert all(c["id"].startswith(f"p{c['page']:03d}_") for c in chunks)
    assert all(len(c["text"]) <= config.CHUNK_SIZE for c in chunks)


def test_boilerplate_removed():
    text = ingest.load_pages()[0]["text"]
    assert "Confidential Assessment Corpus" not in text
    assert "Document Page" not in text


def test_chroma_is_persisted():
    assert ingest.get_collection().count() > 0


@pytest.mark.parametrize("q_index, page", [(0, 11), (2, 27), (3, 39)])
def test_retrieval_ranks_answer_page_first(q_index, page):
    top = rag.retrieve(QUESTIONS[q_index])[0]
    assert top["page"] == page
    assert top["score"] >= config.MIN_RERANK_SCORE


def test_unanswerable_question_is_gated_without_llm():
    # Q2 (cafeteria menu): nothing relevant, so the relevance gate returns [not found] before any LLM call.
    r = rag.answer_with_details(QUESTIONS[1])
    assert r["answer"] == "[not found]" and r["sources"] == []


@pytest.mark.skipif(not config.GEMINI_API_KEY, reason="needs GEMINI_API_KEY")
def test_end_to_end_all_questions():
    import evaluate

    for q, exp in zip(QUESTIONS, evaluate.EXPECTED):
        ok, note = evaluate.check(rag.answer(q), exp)
        assert ok, f"{q}: {note}"
