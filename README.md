# LexRAG

Cited question answering over 14 Indian central Acts (2,165 active sections), with a labelled evaluation harness. The system retrieves statute sections, answers with section citations, and refuses when the excerpts do not contain the answer. The point of the project is the measurement: each design choice is justified by a number from a labelled dev set, and the final numbers come from a frozen test set that is run once.

> **Not legal advice.** The system quotes and cites statutes; it does not give legal conclusions. Portfolio / research project.

## Architecture

```mermaid
flowchart LR
  PDF[Act PDFs] --> P[Parser: sections, footnotes, state amendments split out]
  P --> C[Chunker: section / recursive / fixed]
  C --> E[bge embeddings]
  E --> DB[(Postgres + pgvector)]
  Q[Question] --> R{Retrieval}
  DB --> R
  R -->|dense, BM25, hybrid RRF| K[Candidates]
  K -->|optional| RR[bge-reranker-base]
  RR --> G[Gemini 2.5 Flash: cited answer or INSUFFICIENT_EVIDENCE]
  K --> G
  G --> A[FastAPI /ask + React UI]
```

Corpus: RTI 2005, Consumer Protection 2019, IT 2000, DPDP 2023, PWDVA 2005, BNS 2023, BNSS 2023, BSA 2023, Motor Vehicles 1988, NI 1881, Contract 1872, RTE 2009, POCSO 2012, RERA 2016. Section counts match India Code for 14/14 Acts; 96 repealed placeholder sections are excluded. Details: `docs/parse_report.md`.

## Results

**Dev set** (60 questions: 51 answerable, 9 unanswerable; one answerable question is about 2 percentage points). Judged with `gemini-2.5-flash`, prompt `answer_v2`, k = 5. Source: files in `results/` (see `docs/numbers_provenance.md`).

| Config | recall@5 (any) | MRR | correct | faithful | false refusal | refusal accuracy | partial |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: recursive chunks, dense | 0.882 | 0.728 | 0.833 | 1.000 | 0.059 | 1.000 | 0.133 |
| C1: section chunks, dense | 0.882 | 0.744 | 0.824 | 1.000 | 0.078 | 1.000 | 0.133 |
| **C2 (final): section, hybrid + bge-reranker, 30 candidates** | 0.902 | 0.767 | **0.912** | 1.000 | **0.039** | 1.000 | 0.083 |
| C3: section, hybrid + MiniLM reranker | 0.902 | 0.789 | 0.814 | 1.000 | 0.078 | 1.000 | 0.083 |

Refusal accuracy is reported with false-refusal rate: refusing every question would score 1.000 on the first and fail on the second. C2 was chosen by a rule fixed before any test run (`docs/decisions.md`, entry R5; `configs/final.json`). It leads the next best configuration by about 4 questions out of 51, so treat the ranking as suggestive, not conclusive. C2 costs about 28.6 s per query for retrieval and reranking on the CPU-only development laptop (C1: 0.07 s, C3: 4.0 s; `results/latency_retrieval.json`, 10 queries, no cache), so the API defaults to dense and offers reranking as an "accurate mode".

**Test set** (20 questions: 17 answerable, 3 unanswerable): **pending.** It will be run once for the baseline and the final config (`eval/run_final.py`), and filled in here without any change to code or config.

### Retrieval ablations (dev, retrieval metrics only, no LLM)

One factor at a time, chained as listed in `configs/ablations.yaml`; full table in `results/ablations_summary.csv`.

| Experiment | recall@5 (any) | MRR | Reading |
|---|---:|---:|---|
| chunking: fixed / recursive / section | 0.882 / 0.882 / 0.882 | 0.726 / 0.728 / 0.744 | Recall tied; section chunks have the best MRR. |
| context header: off / on | 0.882 / 0.863 | 0.744 / 0.768 | Header lowered recall; did not help. |
| embedding: bge-small / bge-base | 0.882 / 0.902 | 0.744 / 0.773 | One question of difference at about 6x query latency; not adopted. Gemini embeddings not run (free-tier quota). |
| retrieval: dense / BM25 / hybrid | 0.882 / 0.725 / 0.863 | 0.744 / 0.556 / 0.689 | BM25 alone is weak; hybrid did not beat dense by itself. |
| dense + bge-reranker, 10 / 20 / 30 candidates | 0.902 / 0.882 / 0.902 | 0.738 / 0.736 / 0.756 | Within noise of no rerank. |
| hybrid + bge-reranker, 20 / 30 | 0.902 / 0.902 | 0.772 / 0.767 | Best MRR among bge-reranker rows; judged correctness is where it separates (above). |
| hybrid + MiniLM, 30 | 0.902 | 0.789 | Highest MRR, faster than bge-reranker, but lower judged correctness (0.814). |

Most gaps are one or two questions out of 51, so none of these retrieval differences is conclusive on its own.

## Judge validation

The judge is the **same model family as the generator** (`gemini-2.5-flash`, because the stronger model was capped at 20 requests per day on the free tier), which risks self-preference. It was checked against 25 hand-graded dev answers (`docs/judge_validation.md`):

- Correctness agreement 0.80, Cohen's kappa 0.66 (3-class), 0.61 (correct vs not), with the human grades exactly as saved. All 5 disagreements are the judge calling "correct" what the human called "partial" because of omitted, unrequested detail. After a second-reading override of those 5 (written after seeing them, so not independent), agreement is 1.00.
- Faithfulness: all 20 graded answers were supported for both human and judge (no variance, so kappa is uninformative). A canary test (a fabricated sentence appended to 8 verified answers) was detected 7 of 8 times with 0 of 8 false flags on unmodified controls; the one miss was a claim the judge never extracted. Sample is tiny.

## Error analysis

Under C2, 5 of 51 answerable dev questions are not fully correct, all of them retrieval misses (gold section not in the top 5), none a generation error: a definition buried in a large definitions section, lay wording versus statutory wording, and an adjacent-section near miss. See `docs/error_analysis.md`.

## Limitations

- Laws change; the corpus is a snapshot (some footnotes show 2026 amendments), English only, central Acts only, no case law, no state amendments in the index.
- Small evaluation set: 60 dev (51 answerable), 20 test (17 answerable). Differences of a few points are within noise.
- Judge is the same model family as the generator; validated on 25 answers only (kappa 0.66 as saved).
- **Answer keys were drafted with AI assistance from the parsed section text, then checked by the author against the official PDFs** (79 of 80 rows needed no change, one was corrected).
- Dev results after a late fix: an earlier version used approximate HNSW search with a post-filter, which made retrieval run-dependent; all numbers here use exact search (`docs/decisions.md`).
- C2 reranking is slow on CPU. Not legal advice.

## Run it

```bash
cp .env.example .env              # add GEMINI_API_KEY
uv sync && docker compose up -d db
make ingest && make index         # needs the Act PDFs in data/raw/ (not distributed)
uv run uvicorn lexrag.api:app     # or: docker compose up
cd frontend && npm ci && npm run dev
```

`make test` runs the unit tests (no network); `make smoke` runs the CI retrieval smoke check; `make eval-dev` runs the dev retrieval evaluation. Dev judged runs: `uv run python -m eval.run_eval --split dev --config configs/final.json`. `POST /ask` takes `{"question": ..., "rerank": true}` for accurate mode.

## Design decisions

Every non-trivial decision, with alternatives, is logged in `docs/decisions.md`; the evaluation rules are in `AGENTS.md`.
