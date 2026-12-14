# Project 4: Corporate HR, Compensation & Benefits Policy Assistant

A RAG-based HR policy assistant for **NovaPay**. It answers employee questions on compensation, ESOPs, travel reimbursement, leave and benefits using **only** the company handbook `novapay_global_hr_manual_50p.pdf` (50 pages). Every answer cites its page and chunk. If the handbook does not contain the answer, it returns exactly `[not found]`.

**Result: 5 / 5 assessment questions correct** (checked automatically by `evaluate.py`), and **8 / 8 tests pass**.

## Highlights

- **Hybrid retrieval**: ChromaDB semantic search combined with BM25 keyword search, so exact terms like *Band-3* and *Tier-1* are never missed.
- **Cross-encoder re-ranking** (`ms-marco-MiniLM-L-6-v2`) picks the 4 most relevant chunks.
- **Relevance gate**: if no chunk is relevant enough, the system returns `[not found]` without calling the LLM, so it can't hallucinate.
- **Strict grounding**: Gemini answers only from the retrieved chunks. Its citations are checked, and an answer that cites no retrieved chunk is rejected.
- **Persistent ChromaDB**: embeddings are built once and reloaded on every later run.
- **Automated evaluation and tests**: `evaluate.py` checks every answer against facts read from the PDF, and `pytest` covers ingestion, retrieval and not-found handling.
- **Streamlit chat UI** with one-click assessment questions and an optional view of the retrieved chunks and their scores.

## Tech stack

| Step | Tool |
|---|---|
| PDF ingestion | `pypdf` |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally, 384-dim, normalized) |
| Vector DB | **ChromaDB** `PersistentClient` (cosine distance), stored in `chroma_db/` |
| Keyword search | `rank-bm25` (BM25Okapi) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer generation | Google Gemini (`gemini-3.5-flash`, temperature 0, JSON output, fallback models) |
| UI / tests | Streamlit, pytest |
| Secrets | `.env` loaded with `python-dotenv` (git-ignored) |

## RAG architecture and workflow

```
 ┌──────────────────────── Indexing (ingest.py, runs once) ────────────────────────┐
 │ novapay_..._50p.pdf → pypdf text per page → strip repeated header/footer lines   │
 │   → RecursiveCharacterTextSplitter (600 chars, 120 overlap), split per page     │
 │   → chunk IDs  p011_c00 = page 11, chunk 0   (+ page metadata)                  │
 │   → MiniLM-L6-v2 embeddings → ChromaDB (persisted in ./chroma_db)               │
 └─────────────────────────────────────────────────────────────────────────────────┘

 ┌──────────────────────── Answering (rag.answer) ─────────────────────────────────┐
 │ question ─┬─► ChromaDB semantic search (top 10) ─┐                              │
 │           └─► BM25 keyword search      (top 10) ─┴─► Reciprocal Rank Fusion     │
 │   → cross-encoder re-rank → top 4 chunks                                        │
 │   → relevance gate: best score < -3.0 ? → "[not found]"  (no LLM call)          │
 │   → Gemini: "answer ONLY from these chunks, else [not found]" → JSON            │
 │   → verify cited chunk IDs were retrieved → {"answer", "sources"}               │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

### 1. PDF ingestion (`ingest.load_pages`)
`pypdf` reads all 50 pages, one record per page with its 1-based page number. The header, footer and divider lines that repeat on every page ("Official Reference Corpus", "Document Page X of 50", "Confidential Assessment Corpus") are removed, so they don't make every chunk look alike to the embedding model.

### 2. Text chunking (`ingest.chunk_pages`)
Each page is split on its own with `RecursiveCharacterTextSplitter`, using `chunk_size=600` and `chunk_overlap=120` characters. It splits on paragraph, then line, then sentence boundaries. Because pages are split separately, a chunk never spans two pages, so every chunk maps to exactly one page number. The overlap keeps a sentence that falls on a chunk boundary whole in a neighbouring chunk. Result: **50 pages → 147 chunks**, with IDs like `p027_c00`.

### 3. Embedding generation
`sentence-transformers/all-MiniLM-L6-v2` embeds every chunk locally with normalized vectors, so indexing needs no API key and costs nothing. The same model embeds each question at query time.

### 4. ChromaDB and persistence
The chunks, embeddings and metadata (`page`, `source`) are stored in a ChromaDB `PersistentClient` collection `novapay_hr_manual` (cosine space) under `chroma_db/`; telemetry is turned off. On later runs `ingest.py` and `answer()` find the populated collection and **reuse it without re-embedding**. Rebuild with `python ingest.py --rebuild`.

### 5. Retrieval (`rag.retrieve`)
1. **Semantic search**: ChromaDB returns the 10 chunks closest to the question embedding.
2. **Keyword search**: BM25 over the same chunks returns the 10 best keyword matches. The tokenizer keeps hyphenated terms like `band-3` and `tier-1` whole.
3. **Reciprocal Rank Fusion** merges the two lists: `score = Σ 1/(60 + rank)`.
4. **Cross-encoder re-ranking** scores every (question, chunk) pair together and keeps the top 4.

### 6. Strict grounding and not-found handling (`rag.answer`)
- **Relevance gate**: answerable questions score at least **+3.6** on the re-ranker, while Q2 and Q5 score **−11.2** and **−4.0**. If the best chunk scores below **−3.0**, `[not found]` is returned straight away, without calling the LLM.
- The prompt allows only facts stated in the context, bans outside knowledge, and requires exactly `[not found]` when the context lacks the answer. Temperature is 0 and the output is JSON.
- The cited `chunk_ids` are checked against the chunks that were actually retrieved. An answer that cites none is treated as ungrounded and becomes `[not found]`.
- If the main model hits a quota limit, the fallback Gemini models are tried in turn.

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

## Project structure

```
genai_test_14dec/
├── config.py            # all settings; reads .env
├── ingest.py            # PDF → chunks → embeddings → ChromaDB
├── rag.py               # hybrid retrieve() + re-rank + answer()
├── main.py              # runs Q1–Q5, writes outputs.json
├── evaluate.py          # expected vs actual check, writes eval_report.md/.json
├── app.py               # Streamlit chat UI
├── tests/test_rag.py    # pytest suite
├── outputs.json         # generated answers
├── eval_report.md       # evaluation table
├── data/novapay_global_hr_manual_50p.pdf
├── chroma_db/           # persisted vector database
├── screenshots/         # execution output + UI screenshot
├── .env.example         # copy to .env and add your key
└── requirements.txt
```

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set GEMINI_API_KEY in .env
python ingest.py            # builds chroma_db/ (skipped if it already exists)
python main.py              # answers Q1–Q5, saves outputs.json
python evaluate.py          # checks the answers against facts from the PDF
pytest -q tests             # runs the tests
python rag.py "How many weeks of paternity leave do I get?"   # ask any question
streamlit run app.py        # chat UI at http://localhost:8501
```

## Assessment questions: generated answers with sources

| # | Question | Generated answer | Sources |
|---|---|---|---|
| Q1 | What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers? | Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | page 11 (chunk `p011_c00`) |
| Q2 | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` | – |
| Q3 | What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities? | The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes). | page 27 (chunk `p027_c00`) |
| Q4 | How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken? | Full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | page 39 (chunk `p039_c00`) |
| Q5 | What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card? | `[not found]` | – |

## Expected vs. actual answers

Expected answers were read by hand from the PDF. All 50 pages were checked: 47 are filler built from five repeating templates with no figures, and the facts are only on pages 11, 27 and 39. No page mentions a cafeteria, lunch menu, credit card or APR. `evaluate.py` checks each answer for the required facts and the cited page.

| # | Expected (from the PDF) | Actual (generated) | Top re-ranked chunk (score) | Result |
|---|---|---|---|---|
| Q1 | 1-year (12-month) cliff, 25% vests at the cliff; 4-year (48-month) total vesting, remaining 75% quarterly over 12 quarters (Section 3.1, p. 11) | 1-year (12-month) cliff, 25% vests; 4 years (48 months) total, 75% in 12 quarterly installments; page 11 | `p011_c00` (+7.97) | ✅ PASS |
| Q2 | `[not found]`: no cafeteria or lunch menu in the manual | `[not found]` (relevance gate) | `p011_c00` (−11.15) | ✅ PASS |
| Q3 | $350 USD per night, excluding local occupancy taxes (Section 6.2, p. 27) | $350 USD per night (excluding local occupancy taxes); page 27 | `p027_c00` (+8.83) | ✅ PASS |
| Q4 | 6 weeks (30 working days) of 100% paid paternity leave, taken within 6 months (26 weeks) of birth or adoption (Section 8.4, p. 39) | 6 weeks (30 working days), within 6 months (26 weeks); page 39 | `p039_c00` (+8.44) | ✅ PASS |
| Q5 | `[not found]`: the manual is an HR handbook and has no consumer credit card APR | `[not found]` (relevance gate) | `p027_c01` (−4.02) | ✅ PASS |

**5 / 5 passed.** Gemini's wording can differ slightly from run to run, but the facts and citations stay the same; the full latest run is in [`eval_report.md`](eval_report.md).

## Screenshots

**Execution output** (`ingest.py`, `main.py`, `evaluate.py`, `pytest`):

![Execution output](screenshots/execution_output.png)

The raw console log is in [`screenshots/run_output.txt`](screenshots/run_output.txt).

**Streamlit chat UI:**

![Streamlit UI](screenshots/streamlit_ui.jpg)
