# LexRAG v2: Agent-Ready Implementation Spec

Cited Q&A over Indian statutes, with a real evaluation harness.

**How to use this file:** give an AI coding agent `AGENTS.md` (rules) plus this file (spec). Hand it **one task at a time** (T01, T02, ...). Each task has inputs, outputs, an interface, and an acceptance check the agent can run itself. Tasks marked **[HUMAN]** cannot be done reliably by an agent; it must stop and ask.

> Not legal advice. Portfolio/research project. Say so in the README and the UI.

---

## 0. Pinned Decisions (do not change without asking)

| Topic | Decision |
|---|---|
| Python | 3.11 |
| Package manager | `uv` (fallback: `pip` + `requirements.txt`) |
| DB | PostgreSQL 16 + pgvector, image `pgvector/pgvector:pg16` |
| ORM | SQLAlchemy 2.x (sync) + `psycopg[binary]` 3.x |
| API | FastAPI + Uvicorn, Pydantic v2 |
| PDF parsing | PyMuPDF (`pymupdf`); OCR fallback with `pytesseract` only for pages with < 50 extractable characters |
| Local embedding model | `BAAI/bge-small-en-v1.5` (384 dims). Query prefix: `"Represent this sentence for searching relevant passages: "`; no prefix for documents |
| API embedding model | A Gemini embedding model (see Decision Prompt D1) |
| Lexical retrieval | `rank_bm25` (`BM25Okapi`) built in memory per chunk strategy, pickled to `.cache/` |
| Fusion | Reciprocal Rank Fusion, k = 60 |
| Reranker | `BAAI/bge-reranker-base` via `sentence-transformers` `CrossEncoder`; rerank top 30 -> keep top 5 |
| Generator LLM | Gemini (see Decision Prompt D2) |
| Judge LLM | Gemini, temperature 0 (see Decision Prompt D3) |
| Baseline config | `chunk=recursive, header=off, embed=bge, retrieval=dense, rerank=off, k=5` |
| Test discipline | `data/eval/test.jsonl` is read **only** by `eval/run_final.py` |
| Caching | Every LLM/embedding API call cached on disk, keyed by SHA256 of (model, prompt, params) |
| Frontend | Vite + React + TypeScript, two views only |
| Language of queries | English only |

---

## 1. Decision Prompts (for anything still undecided)

Paste the relevant prompt to the agent when it reaches that task. Each tells the agent *how* to decide, so it doesn't pick arbitrarily.

**D1: Gemini embedding model and dimension**
> Look up the current Gemini embedding model in the official Gemini API docs. Choose the current recommended text-embedding model. If it supports configurable output dimensionality, set it to 768; otherwise use its native dimension. Record the exact model name and dimension in `lexrag/config.py` as `GEMINI_EMBED_MODEL` and `GEMINI_EMBED_DIM`, and create the pgvector column with that exact dimension. Use the task types the docs recommend for documents vs queries. Write a 3-line note in `docs/decisions.md` stating what you chose, why, and the docs URL you used.

**D2: Generator model**
> Look up the currently available Gemini models in the official docs. Choose the cheapest "flash"-tier text model that is available on the free tier and supports system instructions. Put the exact model string in `config.py` as `GENERATOR_MODEL`. Do not hardcode it anywhere else. Log the choice in `docs/decisions.md`.

**D3: Judge model**
> Choose a Gemini model for judging that is **different from, and equal or stronger than**, `GENERATOR_MODEL`, if one is available on the user's key. If only one model is usable, use it but add a prominent note in `docs/decisions.md` and in the README limitations section that generator and judge are the same model (self-preference bias risk). Set temperature to 0 and store the model in `config.py` as `JUDGE_MODEL`.

**D4: Chunk size tuning**
> The defaults are: fixed = 256 tokens with 20% overlap; recursive = about 400 tokens; section = one chunk per legal section, split at sub-section markers when over 600 tokens. Use the bge tokenizer to count tokens. Do not tune these by hand. If you believe a default is clearly broken (e.g. most chunks exceed the model's 512-token limit), stop and report with numbers before changing anything.

**D5: Parser failures on a specific Act**
> If an Act's PDF cannot be parsed into sections with the regexes in T04 (acceptance check fails), do not loosen the regexes globally. Add an Act-specific override in `lexrag/ingest/overrides.py` keyed by `doc_id`, document why, and re-run the acceptance check. If the Act still fails after two attempts, stop and ask the human whether to drop that Act or provide an HTML version.

**D6: Anything not covered**
> If this spec is ambiguous or silent on something that affects results (data format, metric definition, a library choice), do not guess silently. State the options in 2-4 lines, choose the simplest one that keeps the evaluation honest, record it in `docs/decisions.md`, and continue. Stop and ask only if the choice would change the headline metrics or touch the test set.

---

## 2. Human Checkpoints (agent must stop here)

| ID | When | What the human does |
|---|---|---|
| H1 | Before T03 | Provides the list of Acts and their source URLs/PDFs, and fills `expected_sections` in `data/manifest.csv` (from India Code) |
| H2 | After T04 | Reviews `docs/parse_report.md` and spot-checks 10 sections per Act against the PDF |
| H3 | After T05 | Reviews generated *candidate* questions and writes/approves every **gold answer and gold section**. The agent never finalizes gold labels |
| H4 | After T05 | Splits dev/test (60/20), and freezes `test.jsonl` (commit with message `freeze test set`) |
| H5 | During T14 | Hand-grades 25 sampled answers in `data/eval/judge_checks.csv` |
| H6 | Before T20 | Approves the final config, then the test set is run **once** |

At each checkpoint the agent prints: `CHECKPOINT Hn: waiting for human` plus exactly what it needs, then stops.

---

## 3. Environment

`.env.example`
```
GEMINI_API_KEY=
DATABASE_URL=postgresql+psycopg://lexrag:lexrag@localhost:5432/lexrag
CACHE_DIR=.cache
```

`docker-compose.yml` (skeleton; the agent completes it in T18)
```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_USER: lexrag
      POSTGRES_PASSWORD: lexrag
      POSTGRES_DB: lexrag
    ports: ["5432:5432"]
    volumes: ["pgdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U lexrag"]
      interval: 5s
      retries: 10
volumes:
  pgdata:
```

Dependencies (pin exact versions in `pyproject.toml` at T01 after resolving):
`fastapi uvicorn sqlalchemy psycopg[binary] pgvector pydantic pymupdf pytesseract sentence-transformers rank_bm25 google-genai pandas numpy matplotlib pytest python-dotenv tenacity tiktoken-or-transformers-tokenizer`

---

## 4. Shared Types (create in T01: `lexrag/types.py`)

```python
from pydantic import BaseModel
from typing import Literal, Optional

ChunkStrategy = Literal["fixed", "recursive", "section"]
EmbedModel = Literal["bge", "gemini"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]

class Section(BaseModel):
    doc_id: str                 # e.g. "rti_2005"
    act: str                    # "Right to Information Act, 2005"
    chapter: Optional[str]
    section_no: str             # keep as string: "7", "7A", "12B"
    section_title: Optional[str]
    text: str
    page_start: int
    page_end: int

class Chunk(BaseModel):
    chunk_id: int
    doc_id: str
    act: str
    chapter: Optional[str]
    section_no: Optional[str]
    section_title: Optional[str]
    strategy: ChunkStrategy
    chunk_index: int
    text: str                   # raw text, no header
    header: str                 # "Act > Chapter > Section N: Title"
    token_count: int

class Config(BaseModel):
    chunk: ChunkStrategy = "recursive"
    header: bool = False
    embed: EmbedModel = "bge"
    retrieval: RetrievalMode = "dense"
    rerank: bool = False
    k: int = 5                  # chunks passed to the LLM
    candidates: int = 30        # candidates before rerank
    prompt_version: str = "answer_v1"

class Retrieved(BaseModel):
    chunk_id: int
    score: float
    doc_id: str
    act: str
    section_no: Optional[str]
    text: str
    header: str

class Answer(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[dict]       # [{"doc_id","section_no","valid": bool}]
    retrieved: list[Retrieved]
    latency_ms: dict            # {"retrieve","rerank","generate","total"}
    tokens: dict                # {"prompt","completion"}
    config: Config

class EvalItem(BaseModel):
    id: str
    question: str
    type: Literal["lookup","definition","multi_section","cross_act","procedural","unanswerable","paraphrased"]
    answerable: bool
    gold_answer: str
    gold_sections: list[dict]   # [{"doc_id","section_no"}]; empty if unanswerable
    notes: str = ""
```

---

## 5. Task List

Every task: **Goal, Files, Interface, Acceptance check**. The agent must run the acceptance check and show the output before moving on.

### Phase 1: Foundations and Corpus

**T01: Project scaffold**
- Files: repo structure per section 8, `pyproject.toml`, `config.py`, `types.py`, `.gitignore` (ignore `.env`, `.cache/`, `data/raw/` unless the human says otherwise), `tests/test_types.py`.
- Acceptance: `uv run pytest -q` passes; `python -c "import lexrag.types"` works.

**T02: Docker DB and schema**
- Files: `docker-compose.yml`, `lexrag/db.py`.
- Schema (run on startup via `init_db()`):
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id SERIAL PRIMARY KEY,
  doc_id TEXT NOT NULL, act TEXT NOT NULL, chapter TEXT,
  section_no TEXT, section_title TEXT,
  strategy TEXT NOT NULL, chunk_index INT NOT NULL,
  text TEXT NOT NULL, header TEXT NOT NULL, token_count INT NOT NULL,
  UNIQUE (doc_id, strategy, section_no, chunk_index)
);
CREATE TABLE IF NOT EXISTS emb_bge (
  chunk_id INT REFERENCES chunks ON DELETE CASCADE,
  with_header BOOLEAN NOT NULL,
  embedding VECTOR(384) NOT NULL,
  PRIMARY KEY (chunk_id, with_header)
);
-- emb_gemini created with dimension GEMINI_EMBED_DIM (see D1)
CREATE INDEX IF NOT EXISTS emb_bge_hnsw ON emb_bge USING hnsw (embedding vector_cosine_ops);
```
- Acceptance: `docker compose up -d db`, then `python -m lexrag.db --check` prints the extension version and the table list.

**T03: Download scripts** (needs H1)
- Files: `ingest/download.py`, `data/manifest.csv`.
- Manifest columns: `doc_id,title,short_name,year,source_url,downloaded_on,format,pages,expected_sections,notes`.
- Behavior: reads manifest, downloads only files not already present, records the SHA256 of each file. If a URL fails, log it and continue; never invent URLs.
- Acceptance: every manifest row has a file in `data/raw/` and a matching hash, or an explicit `MISSING` note listed in the output.

**T04: Parser** (D5 applies; H2 follows)
- Files: `ingest/parse.py`, `ingest/overrides.py`, `tests/test_parse.py`.
- Interface: `parse_act(doc_id: str) -> list[Section]`; `python -m lexrag.ingest.parse --all` writes `data/processed/sections.jsonl` and `docs/parse_report.md`.
- Steps:
  1. Extract per-page text; remove lines that repeat on > 40% of pages (headers/footers); fix hyphenated line breaks.
  2. Chapter regex (case-insensitive): `^CHAPTER\s+[IVXLC0-9]+`.
  3. Section start regex: `^\s*(\d+[A-Z]{0,2})\.\s+(.+)` (the number then a period). Guard against false positives by requiring section numbers to be increasing (allow suffix letters like `7A`).
  4. Sub-section markers `(1)`, `(a)` stay inside the section text.
  5. OCR fallback only for near-empty pages.
- `parse_report.md` per Act: sections found vs `expected_sections`, shortest 5 and longest 5 sections, any gaps in numbering.
- Acceptance (automatic):
  - Per Act, found sections are within 5% of `expected_sections`, or flagged in the report.
  - No section has empty text; no duplicate `(doc_id, section_no)`.
  - Section numbers are non-decreasing within each Act (apart from the inserted-letter variants).
  - **Stop at H2.**

**T05: Candidate question generator** (H3, H4 follow)
- Files: `eval/draft_questions.py`.
- Behavior: samples sections stratified by Act and question type, asks the LLM to propose a *natural-language question that does not copy the section's wording*, and writes `data/eval/candidates.jsonl` with the section attached. It **must not** write `dev.jsonl` or `test.jsonl`.
- Candidate fields: `{id, question, type, proposed_gold_sections, proposed_answer, source_text}`.
- Also generate candidate unanswerable questions (out-of-corpus Acts, foreign law, requests for opinions or advice) and candidate cross-act questions as drafts only.
- The agent then **stops at H3/H4**. The human verifies each item, edits it, and saves the final files. Required mix is in section 6.
- Acceptance: `candidates.jsonl` has >= 140 drafts and each draft's `proposed_gold_sections` exists in `sections.jsonl`.

### Phase 2: Pipeline

**T06: Chunking**
- Files: `ingest/chunk.py`, `tests/test_chunk.py`.
- Interface: `chunk_sections(sections: list[Section], strategy: ChunkStrategy) -> list[Chunk]` (without `chunk_id`, assigned at insert).
- `header` is always computed as `f"{act} > {chapter} > Section {section_no}: {title}"` (omit missing parts) and stored; whether it is used in the embedded text or in the prompt is decided at run time by `Config.header`.
- Acceptance: for each strategy, no chunk exceeds 512 bge tokens; concatenating the `section` strategy chunks reproduces each section's text (whitespace-normalized); chunk counts per strategy are printed.

**T07: Index build**
- Files: `lexrag/index.py`, `embed.py`.
- Interface:
```python
def embed_texts(texts: list[str], model: EmbedModel, is_query: bool) -> np.ndarray: ...
def build_index(strategy: ChunkStrategy, model: EmbedModel, with_header: bool) -> None: ...
```
- Behavior: idempotent (skips existing rows), batches calls, uses the disk cache, retries with exponential backoff (`tenacity`) on rate limits, and L2-normalizes vectors.
- CLI: `python -m lexrag.index --strategy recursive --model bge --header off`.
- Acceptance: row counts in `emb_*` equal the chunk counts; re-running changes nothing and makes zero API calls (verified via cache-hit log).

**T08: Retrievers**
- Files: `retrieve/dense.py`, `bm25.py`, `hybrid.py`, `rerank.py`.
- Interfaces (all return `list[Retrieved]` ordered best-first):
```python
def dense_search(q: str, cfg: Config, n: int) -> list[Retrieved]
def bm25_search(q: str, cfg: Config, n: int) -> list[Retrieved]
def hybrid_search(q: str, cfg: Config, n: int) -> list[Retrieved]   # RRF(dense, bm25), k=60
def rerank(q: str, cands: list[Retrieved], top: int) -> list[Retrieved]
def retrieve(q: str, cfg: Config) -> list[Retrieved]  # applies mode, optional rerank, returns cfg.k
```
- BM25 tokenization: lowercase, regex `\w+`, English stopword removal; text indexed includes the header only if `cfg.header`.
- Acceptance: `tests/test_retrieve.py` with 5 hand-written queries with known answers (use sections from small Acts) passes for each mode; `rrf()` unit-tested on a toy example (expected scores computed by hand in the test).

**T09: Generation**
- Files: `generate.py`, `prompts/answer_v1.txt`, `pipeline.py`.
- Prompt rules (in `answer_v1.txt`):
  1. Use only the numbered excerpts provided.
  2. Cite every claim as `[doc_id §section_no]`.
  3. If the excerpts do not contain the answer, output exactly `INSUFFICIENT_EVIDENCE` followed by one sentence on what is missing.
  4. No legal advice, no predictions of outcomes.
- Citation parsing: regex on `\[([a-z0-9_]+) §([0-9A-Z]+)\]`; mark each citation `valid=True` only if that (doc_id, section_no) is in the retrieved set.
- `refused = answer.strip().startswith("INSUFFICIENT_EVIDENCE")`.
- Interface: `answer(question: str, cfg: Config) -> Answer`; CLI `python -m lexrag.pipeline "..."`.
- Acceptance: 10 hand-picked dev questions run end-to-end without error; the output shows answers, citations and timings; unit tests cover citation parsing (including malformed citations) and refusal detection.

### Phase 3: Evaluation

**T10: Dataset loader and validator**
- Files: `eval/dataset.py`, `tests/test_dataset.py`.
- `validate()` checks: unique IDs; every `gold_sections` entry exists in `sections.jsonl`; unanswerable items have empty gold sections; no overlap between dev and test question text (case-insensitive exact and near-duplicate via normalized token overlap > 0.9).
- Acceptance: validation passes on both files; counts match section 6 targets.

**T11: Retrieval metrics**
- Files: `eval/metrics.py`, `tests/test_metrics.py`.
- Definitions (answerable questions only). A retrieved chunk is a hit if `(doc_id, section_no)` is in gold sections. Deduplicate repeated sections in a ranked list *by first occurrence* before scoring.
  - `recall_at_k_any`: 1 if any gold section appears in the top k.
  - `recall_at_k_all`: fraction of gold sections in the top k.
  - `mrr`: 1/rank of first hit, else 0.
  - `ndcg_at_10`: binary relevance, standard log2 discount.
- Acceptance: tests with hand-computed expected values (at least 6 cases, including empty results and duplicates).

**T12: Answer metrics and judge**
- Files: `eval/judge.py`, `prompts/judge_faithfulness_v1.txt`, `prompts/judge_correctness_v1.txt`.
- Metrics:
  - **Faithfulness:** the judge splits the answer into atomic claims and labels each `supported | unsupported` against the retrieved excerpts; score = supported / total (skip refusals).
  - **Correctness:** judge returns `{"label": "correct|partial|incorrect", "reason": str}` against `gold_answer`; partial = 0.5 in aggregates.
  - **Citation precision:** valid citations that are also gold / total citations. **Citation validity:** valid citations / total citations (no LLM needed).
  - **Refusal accuracy:** on unanswerable items, `refused == True`. **False refusal rate:** on answerable items, `refused == True`.
- Judge outputs strict JSON; the parser retries once on malformed JSON, then records `judge_error` (never silently drops items; report the count).
- Acceptance: unit tests for the JSON parsing with mocked judge responses; a dry-run on 5 items prints all metrics.

**T13: Run evaluation**
- Files: `eval/run_eval.py`.
- CLI: `python -m eval.run_eval --split dev --config configs/baseline.json`. **`--split test` is refused unless called from `run_final.py`** (check a module-level flag).
- Writes `results/<UTC timestamp>_<config_hash>.json` containing: config, prompt versions, model names, per-question outputs, aggregate metrics, mean/p95 latency, and total tokens.
- Acceptance: baseline dev run completes; rerunning the same config hits the cache for 100% of LLM calls and reproduces identical metrics.

**T14: Judge validation** (H5)
- Files: `eval/sample_for_grading.py`, `eval/judge_agreement.py`.
- The agent samples 25 dev answers (stratified, mix of correct/incorrect/refusals), writes `data/eval/judge_checks.csv` with blank `human_correctness` and `human_faithfulness` columns, and **stops at H5**. After the human fills it in, `judge_agreement.py` reports percent agreement and Cohen's kappa for each label.
- Acceptance: the script prints both numbers; if kappa < 0.4, the agent reports it prominently and proposes prompt changes (versioned as `_v2`) rather than silently continuing.

**T15: Ablations**
- Files: `eval/run_ablations.py`, `configs/ablations.yaml`.
- One factor at a time against the baseline:

| Experiment | Variants |
|---|---|
| A chunking | fixed / recursive / section |
| B header | off / on |
| C embedding | bge / gemini |
| D retrieval | dense / bm25 / hybrid |
| E rerank | off / on |
| F k | 3 / 5 / 8 |

- Rules: for B-F use the best *retrieval-metric* variant found so far as the base for later experiments, in the order A to F, and record this chain in the output. Dev split only.
- The script builds any missing indexes automatically.
- Acceptance: `results/ablations_summary.csv` with one row per run and columns for config + all metrics; every run file exists.

**T16: Report and error analysis**
- Files: `eval/report.py`, `docs/error_analysis.md` (partly generated).
- `report.py` builds markdown tables and PNG charts (recall@5 by experiment, quality-vs-latency scatter).
- Error analysis: the agent lists the 10 worst dev questions under the best config with the question, gold, retrieved sections, answer, and a *proposed* failure category (parse error, chunk-boundary split, vocabulary mismatch, missed cross-reference, generation error, judge error). The human confirms categories.
- Optional single improvement cycle: the agent may implement **one** fix targeting the most common failure category (e.g. neighbor-section expansion), re-run dev, and report the delta. No test set.
- Acceptance: tables render; error analysis has 10 entries.

### Phase 4: Product and Release

**T17: API**
- Files: `lexrag/api.py`, `tests/test_api.py`.
- Endpoints: `POST /ask` (body `{question: str, config?: Config}` -> `Answer`), `GET /health`, `GET /acts`, `GET /sections/{doc_id}/{section_no}`.
- Validation: question length 3-500 chars; 429-safe error handling for LLM failures; log every request as a JSON line (question, config, refused, latency, tokens).
- Acceptance: tests with `TestClient` (generator mocked) pass; `curl` against the running server returns a valid `Answer`.

**T18: Frontend** (small)
- Files: `frontend/`.
- Views: **Ask** (input, answer with clickable citations that open `/sections/...` text, collapsible retrieved passages with scores, latency/tokens readout, disclaimer banner) and **Results** (renders `ablations_summary.csv` as a table and shows the charts).
- No auth, no routing library beyond two views, no component library required.
- Acceptance: `npm run build` succeeds; a manual check lists the two views working against the local API.

**T19: Compose and CI**
- Files: complete `docker-compose.yml` (db + api [+ frontend]), `Dockerfile`, `Makefile` with `ingest`, `index`, `eval-dev`, `up` targets, `.github/workflows/ci.yml`.
- CI: install, lint, run unit tests, run a **cached/mocked** retrieval-only smoke eval on 15 dev questions and fail if recall@5 (any) falls below a threshold the human sets after the baseline run. The full eval is a manual `workflow_dispatch` job.
- Acceptance: `docker compose up --build` from a clean clone plus `make ingest index` yields a working `/ask`; CI is green.

**T20: Final test run** (H6)
- Files: `eval/run_final.py`.
- Precondition: the human has approved the final config in `configs/final.json` and committed it. The script refuses to run if `results/test_run_*.json` already exists (the test is run **once**). It writes `results/test_run_<timestamp>.json` and prints the headline table (baseline vs final, dev and test).
- Acceptance: file created; table printed; the agent does **not** change any code or config afterwards to improve test numbers.

**T21: README**
- Sections: pitch + demo link, architecture diagram (Mermaid), headline results table, ablation tables with one-sentence interpretations, error-analysis summary, limitations (laws change; "as of" date; no case law; English only; small eval set; judge bias note from D3), how to run (<= 5 commands), design decisions.
- Rule: every number in the README must come from a file in `results/`. The agent adds a `docs/numbers_provenance.md` mapping each README number to its source file.

---

## 6. Evaluation Set Targets (80 total: 60 dev, 20 test)

| Type | Dev | Test |
|---|---|---|
| lookup | 19 | 6 |
| definition | 8 | 2 |
| multi_section | 9 | 3 |
| cross_act | 5 | 1 |
| procedural | 7 | 3 |
| unanswerable | 9 | 3 |
| paraphrased | 3 | 2 |

Writing rules for the human at H3:
- Phrase questions the way a normal person would, not like the statute.
- Gold answers must be short and checkable (1-3 sentences) and each gold section must support them.
- At least a third of questions should have low lexical overlap with the section text, so BM25 can't win trivially.
- Unanswerable questions must be *really* unanswerable from the ingested Acts (check with a keyword search).

---

## 7. Metrics Reported (headline table)

| Metric | Split | Notes |
|---|---|---|
| recall@5 (any), recall@5 (all) | answerable | primary retrieval metric |
| MRR, nDCG@10 | answerable | |
| Correctness (correct + 0.5*partial) | answerable | LLM judge |
| Faithfulness | non-refused | LLM judge |
| Citation validity / precision | non-refused | no LLM |
| Refusal accuracy | unanswerable | |
| False refusal rate | answerable | must be reported next to refusal accuracy |
| Latency mean / p95, tokens per query | all | |
| Judge agreement (kappa) | 25 sampled | validity of the judge |

---

## 8. Repo Layout

```
lexrag/
├── AGENTS.md
├── IMPLEMENTATION_v2.md
├── README.md
├── docker-compose.yml  Dockerfile  Makefile  pyproject.toml  .env.example
├── configs/        baseline.json  ablations.yaml  final.json
├── data/           raw/  processed/  manifest.csv  eval/
├── docs/           decisions.md  parse_report.md  error_analysis.md  numbers_provenance.md
├── lexrag/
│   ├── config.py  types.py  db.py  embed.py  index.py  generate.py  pipeline.py  api.py
│   ├── ingest/     download.py  parse.py  overrides.py  chunk.py
│   ├── retrieve/   dense.py  bm25.py  hybrid.py  rerank.py
│   └── prompts/    answer_v1.txt  judge_faithfulness_v1.txt  judge_correctness_v1.txt
├── eval/           dataset.py  metrics.py  judge.py  run_eval.py  run_ablations.py
│                   run_final.py  report.py  draft_questions.py  sample_for_grading.py  judge_agreement.py
├── frontend/
├── results/
├── tests/
└── .github/workflows/ci.yml
```

---

## 9. Definition of Done

- [ ] All tasks T01-T21 complete, acceptance checks shown passing
- [ ] Human checkpoints H1-H6 completed
- [ ] `docs/decisions.md` records D1-D3 choices and any D4-D6 events
- [ ] Test set run exactly once, with no code changes afterwards
- [ ] README numbers all trace to `results/`
- [ ] Clean-clone `docker compose up` works
