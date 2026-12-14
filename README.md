# Project 4: Corporate HR, Compensation & Benefits Policy Assistant

A RAG-based HR policy assistant for **NovaPay**. It answers employee questions on compensation, ESOPs, travel reimbursement, leave and benefits using **only** the company handbook `novapay_global_hr_manual_50p.pdf` (50 pages). If the handbook does not contain the answer, it returns exactly `[not found]`.

## Tech stack

| Step | Tool |
|---|---|
| PDF ingestion | `pypdf` |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (runs locally, 384-dim, normalized) |
| Vector DB | **ChromaDB** `PersistentClient` (cosine distance), stored in `chroma_db/` |
| Answer generation | Google Gemini (`gemini-3.5-flash`, temperature 0, JSON output) |
| Secrets | `.env` loaded with `python-dotenv` (git-ignored) |

## RAG architecture and workflow

```
                    ┌────────────── Indexing (ingest.py, runs once) ──────────────┐
 novapay_..._50p.pdf → pypdf: text per page → strip repeated header/footer lines
                    → RecursiveCharacterTextSplitter (600 chars, 120 overlap)
                    → chunk IDs  p011_c00 = page 11, chunk 0   (+ page metadata)
                    → MiniLM-L6-v2 embeddings → ChromaDB (persisted in ./chroma_db)
                    └──────────────────────────────────────────────────────────────┘

                    ┌────────────── Querying (rag.answer) ─────────────────────────┐
 question → MiniLM embedding → ChromaDB top-5 chunks (cosine)
          → Gemini prompt: "use ONLY these chunks, else return [not found]"
          → JSON {answer, chunk_ids} → keep only chunk_ids that were retrieved
          → {"answer": ..., "sources": ["page 11 (chunk p011_c00)"]}
                    └──────────────────────────────────────────────────────────────┘
```

### 1. PDF ingestion (`ingest.load_pages`)
`pypdf` reads all 50 pages. Each page becomes a record with its 1-based page number. The header, footer and divider lines that repeat on every page ("Official Reference Corpus", "Document Page X of 50", "Confidential Assessment Corpus") are removed, so they don't make every chunk look alike to the embedding model.

### 2. Text chunking (`ingest.chunk_pages`)
Each page is split on its own with `RecursiveCharacterTextSplitter`, using `chunk_size=600` and `chunk_overlap=120` characters. It splits on paragraph, then line, then sentence boundaries. Because pages are split separately, a chunk never spans two pages, so every chunk maps to exactly one page number. The 120-character overlap keeps a sentence that falls on a chunk boundary whole in a neighbouring chunk. Result: **50 pages → 147 chunks**, with IDs like `p027_c00`.

### 3. Embedding generation
`sentence-transformers/all-MiniLM-L6-v2` embeds every chunk locally with normalized vectors, so no API key or cost is needed for indexing. The same model embeds each question at query time.

### 4. ChromaDB and persistence
The chunks, embeddings and metadata (`page`, `source`) are stored in a ChromaDB `PersistentClient` collection `novapay_hr_manual` (cosine space) under `chroma_db/`. On later runs `ingest.py` and `answer()` find the populated collection and **reuse it without re-embedding**. Rebuild with `python ingest.py --rebuild`.

### 5. RAG, strict grounding and not-found handling (`rag.answer`)
- The top 5 chunks are retrieved and passed to Gemini with their chunk ID and page number.
- The prompt allows only facts stated in the context, bans outside knowledge, and requires exactly `[not found]` when the context lacks the answer. Temperature is 0 and the output is JSON.
- After generation, the cited `chunk_ids` are checked against the chunks that were actually retrieved. An answer that cites no retrieved chunk is treated as ungrounded and replaced with `[not found]`.
- Each answer returns its sources as page number plus chunk ID.

```python
def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
```

## Project structure

```
genai_test_14dec/
├── config.py          # settings; reads .env
├── ingest.py          # PDF → chunks → embeddings → ChromaDB
├── rag.py             # retrieve() + answer()
├── main.py            # runs Q1–Q5, writes outputs.json
├── outputs.json       # generated answers
├── data/novapay_global_hr_manual_50p.pdf
├── chroma_db/         # persisted vector database
├── screenshots/       # execution output
├── .env.example       # copy to .env and add your key
└── requirements.txt
```

## Setup and run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set GEMINI_API_KEY in .env
python ingest.py            # builds chroma_db/ (skipped if it already exists)
python main.py              # answers Q1–Q5 and saves outputs.json
python rag.py "How many weeks of paternity leave do I get?"   # ask any question
```

## Assessment questions: generated answers with sources

| # | Question | Generated answer | Sources |
|---|---|---|---|
| Q1 | What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers? | Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the end of which 25% of the granted options vest. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | page 11 (chunk `p011_c00`) |
| Q2 | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` | – |
| Q3 | What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities? | The maximum daily hotel lodging reimbursement cap for Tier-1 international cities is $350 USD per night (excluding local occupancy taxes). | page 27 (chunk `p027_c00`) |
| Q4 | How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken? | Full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave, which must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | page 39 (chunk `p039_c00`) |
| Q5 | What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card? | `[not found]` | – |

## Expected vs. actual answers

Expected answers were checked by hand against the PDF text. A keyword search of all 50 pages for *cafeteria, lunch, menu, Friday, APR, credit, gold* found no matches.

| # | Expected (from the PDF) | Actual (generated) | Match |
|---|---|---|---|
| Q1 | 1-year (12-month) cliff, 25% vests at cliff; 4-year (48-month) total vesting, remaining 75% quarterly over 12 quarters (Section 3.1, p. 11) | 1-year (12-month) cliff, 25% vests; 4 years (48 months) total, 75% in 12 quarterly installments, page 11 | ✅ |
| Q2 | `[not found]`: the manual has no cafeteria or lunch menu | `[not found]` | ✅ |
| Q3 | $350 USD per night, excluding local occupancy taxes (Section 6.2, p. 27) | $350 USD per night (excluding local occupancy taxes), page 27 | ✅ |
| Q4 | 6 weeks (30 working days) of 100% paid paternity leave, taken within 6 months (26 weeks) of birth or adoption (Section 8.4, p. 39) | 6 weeks (30 working days), within 6 months (26 weeks), page 39 | ✅ |
| Q5 | `[not found]`: the manual is an HR handbook and has no consumer credit card APR | `[not found]` | ✅ |

**Result: 5 / 5 correct**, every answer grounded and cited.

## Screenshot of execution output

![Execution output](screenshots/execution_output.png)

The raw console log is in [`screenshots/run_output.txt`](screenshots/run_output.txt).
