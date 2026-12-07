# LexRAG Handoff Report

Written for the agent taking over the project. Read in this order: `AGENTS.md` (integrity rules), `IMPLEMENTATION_v2.md` (original spec; this report lists where reality deviated from it), then this file. Everything here reflects what was verified in the repo and in results files up to commit `315e29c`; check `git log` before acting.

---

## 1. Mission and definition of done

**LexRAG** is a cited-answer RAG system over 14 Indian central Acts, shipped with an evaluation harness. The point of the project is the *measurement*: every design choice must be justified by a number from a labeled dev set, and the final numbers come from a frozen test set run once.

It is a portfolio project for an AI/ML job search, so finishing cleanly matters more than adding features. Target: all deliverables below done within about a week of agent time, with quota waits scheduled around the work.

**Definition of done**
- [ ] Judge validated against the human grading (agreement reported, canary test reported)
- [ ] Judged dev runs for the candidate configurations; final configuration chosen by the pre-registered rule in section 9
- [ ] Error analysis on the worst dev questions
- [ ] Test set run once per pre-registered configuration (baseline and final), results saved
- [ ] FastAPI backend, small frontend (Ask view and Results view), Docker Compose, CI
- [ ] README with results tables, architecture diagram, limitations, run instructions; every number traceable to `results/`
- [ ] Live demo or, if hosting is impractical, a documented local demo with a recording
- [ ] Clean-clone check: `docker compose up` works, tests pass, CI green

---

## 2. Non-negotiable rules (from `AGENTS.md`, plus lessons since)

1. **Test set:** `data/eval/test.jsonl` was frozen at commit `dd0f5b9` ("freeze test set"). Do not evaluate, print, sample, or tune against it before the final run (T20). The T10 validator reads it only for structural and duplicate checks.
2. **Never edit** `data/eval/judge_checks.csv` (the human's blind grades) or `data/eval/dev.jsonl` / `test.jsonl`. Corrections go in separate files (e.g. `judge_overrides.json`) and every report must label which version it used.
3. **No invented data:** no made-up section text, citations, metrics, or URLs. Every README number must come from a file in `results/` and be mapped in `docs/numbers_provenance.md`.
4. **Cache and resume:** every LLM or embedding API call goes through the disk-cached wrapper; a repeated run must make zero new calls. Cache each batch as it completes so a quota error never loses work.
5. **Report negative results honestly** (several experiments below did not help; keep them in the tables).
6. **Report refusal accuracy together with false-refusal rate**, never one alone.
7. **Log every non-trivial decision** in `docs/decisions.md` (what, why, alternatives). Do not ask the human about small choices; decide, log, continue.
8. **Small samples:** dev has 51 answerable questions, so one question is about 2 percentage points. Say so wherever differences are small.

**Stop and ask the human only if** you would: touch the test set outside T20; spend money or change billing; need credentials or an account; do something destructive or irreversible; or make a choice that changes how headline metrics are defined.

---

## 3. Environment and constraints

- Windows machine, repo under a OneDrive-synced folder (consider excluding `.cache/` from sync; it holds large model and embedding caches). Python via `uv`. Docker Desktop must be running for the database.
- **CPU only** (Intel i5-8365U class laptop). Reranking is slow on it (see section 7). Laptop sleep distorts timings; the eval separates API time from throttle time.
- Database: `pgvector/pgvector:pg16` via `docker-compose.yml`, exposed on **localhost:5433** (keep `.env` `DATABASE_URL` consistent).
- Gemini free tier, as observed (the quota numbers below come from API errors and agent notes; re-verify before relying on them):
  - `gemini-2.5-flash` (generator and judge): throttled to 9 requests per minute in `lexrag/llm.py`; daily cap reported as roughly 250 to 500 (unverified).
  - `gemini-3.5-flash`: **20 requests per day** on the free tier, unusable as judge for a full run.
  - `gemini-embedding-001`: **1,000 embedding requests per day**; 2,455 section chunks would need three days. Currently 0 chunks cached.
- `GEMINI_API_KEY` is in `.env`; never print it or commit it.
- Tesseract is not needed: `mv_1988.pdf` pages 122 to 172 are Schedule images, not section text.

---

## 4. Architecture and pinned decisions (with deviations from the spec)

**Pipeline:** PDF → structured sections → chunks → embeddings in pgvector → retrieval (dense, BM25, hybrid RRF, optional cross-encoder rerank) → Gemini answer with citations and refusal → FastAPI.

| Area | Decision |
|---|---|
| Corpus | 14 Acts: `rti_2005, consumer_2019, it_2000, dpdp_2023, pwdva_2005, bns_2023, bnss_2023, bsa_2023, mv_1988, ni_1881, contract_1872, rte_2009, pocso_2012, rera_2016` |
| Sections | 2,261 parsed, matches India Code expected counts 14/14; **2,165 active** (96 repealed placeholders flagged `is_repealed` and excluded from index and questions) |
| Chunking | `fixed` (3,208 chunks), `recursive` (2,571), `section` (2,455); every chunk capped at 480 bge tokens; footnotes, state amendments and repealed sections never chunked |
| Embeddings | `BAAI/bge-small-en-v1.5` (384 d, table `emb_bge`) default; `BAAI/bge-base-en-v1.5` (768 d, table `emb_bge_base`) tested |
| Retrieval | dense (pgvector cosine), BM25 (`rank_bm25`), hybrid RRF (k = 60), rerank with `BAAI/bge-reranker-base` or `cross-encoder/ms-marco-MiniLM-L-6-v2`; rerank scores cached on disk |
| Generator | `gemini-2.5-flash`, prompt `answer_v2` (default; `answer_v1` kept for reproducibility). Refusal is the exact token `INSUFFICIENT_EVIDENCE`; partial answers end with "Not covered by the excerpts:" and set `partial=true` |
| Judge | `JUDGE_MODEL = gemini-2.5-flash` (**same model as the generator**, a documented self-preference risk; chosen because `gemini-3.5-flash` is capped at 20 requests per day). Temperature 0, strict JSON, one retry, `judge_error` counted never dropped |
| Eval | `eval/run_eval.py` with `--retrieval-only` and `--generate-only` flags, resumable checkpoints in `.cache/eval/`, results in `results/*.json`, ablation table in `results/ablations_summary.csv` |
| API | `lexrag/api.py`: `POST /ask`, `GET /health`, `GET /acts`, `GET /sections/{doc_id}/{section_no}`; default config section / header off / bge / dense / no rerank / k = 5 / answer_v2; rerank optional per request, off by default |

**Deviations from `IMPLEMENTATION_v2.md`**
1. Ablations A to E are scored on **retrieval metrics only** (no LLM calls) to fit the free-tier quota; generation plus judging runs only for selected configurations.
2. Experiment C changed from Gemini embeddings (quota) to local `bge-base`; the Gemini resume command is in `docs/decisions.md` (`uv run python -m lexrag.index --strategy section --model gemini --header off`) and has not been run.
3. Judge is same-family as generator (see above).
4. Prompt `answer_v2` replaced `answer_v1` as default after a mixed refusal-plus-answer case on dev.
5. Gold answers were drafted by an AI assistant from the parsed section text and then checked by the human against the official PDFs (79 of 80 rows OK, one fixed). The README must say so.

---

## 5. Work completed

| Task | Status | Notes |
|---|---|---|
| T01 to T03 scaffold, DB, manifest | done | 14 Acts registered; PDFs in `data/raw/` (keep out of any public repo unless licensing is confirmed) |
| T04 parser | done | commits `a745c3c`, `d8de81a`, `c72dbec`, `6870e5c`, `b884376`; see lessons in section 8 |
| T05 candidate questions | done | `3e64bf2`; 160 drafts, replaced by the curated set below |
| T06 chunking | done | `7b78d3b`; round-trip check 2,165 sections, 0 mismatches |
| T07 index, T08 retrievers | done | `cf2f7fd`; idempotent index (second run computes 0 embeddings) |
| T09 generation, T11 retrieval metrics | done | `b65041f` |
| T10 dataset validator and freeze | done | `dd0f5b9`; 0 errors |
| T12 judge, T13 runner | done | `a3e41ae` |
| T14 part 1 (blind sample) | done | `data/eval/judge_checks.csv`; judge labels stored apart in `data/eval/judge_labels_ref.json` (you may now open it) |
| T14 part 2 (agreement, canary) | **pending** | blocked only on the human saving the graded CSV into place; see section 10 |
| T15 ablations A to E, plus E2, E3, C replacement | done | `77aae47`, `ff4040d`, `315e29c` |
| T15 F (k = 3, 5, 8) | generated, not judged | `--generate-only` results exist for all three |
| T17 API | done | `315e29c`; 35 tests passing, no live API calls in tests |
| T16, T18, T19, T20, T21 | not started | |

---

## 6. Evaluation data (facts)

- `data/eval/dev.jsonl`: 60 items; `data/eval/test.jsonl`: 20 items (frozen). Types, dev/test: lookup 19/6, definition 8/2, multi_section 9/3, procedural 7/3, cross_act 5/1, unanswerable 9/3, paraphrased 3/2.
- Paraphrased items are rewordings of an item in the same split (the `notes` field names the original). Keep pairs together in any future re-split.
- Unanswerable items have `gold_answer = "INSUFFICIENT_EVIDENCE"` and empty `gold_sections`; a keyword search over all active sections confirmed none of the 12 topics is covered. The foreign-law, not-ingested-Indian-law and advice/prediction questions are intentional hard refusals (for example NI §134 mentions California, which tempts a weak retriever on the California privacy question).
- Item `dev_044` was fixed after the human check (added IT §3A(2)(e) and BSA §66 as a gold section).
- The human's review spreadsheet (`gold_review.xlsx`) contains the test answers; it is kept **outside** the repo. Do not look for it.

---

## 7. Results so far (dev set, 51 answerable questions unless noted)

### 7.1 Full baseline, judged (recursive / bge / dense / no rerank / k = 5 / answer_v2)

File: `results/20261206T220151Z_4b33ad7a.json` (judge `gemini-2.5-flash`, 0 judge errors). **Treat judge-based scores as provisional until the agreement check is done.**

| Slice | n | recall@5 any | recall@5 all | MRR | correct | faithful | cite valid | cite precision | false refusal | partial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 60 | 0.863 | 0.804 | 0.724 | 0.814 | 1.000 | 0.980 | 0.815 | 0.078 | 0.133 |
| lookup | 19 | 1.000 | 1.000 | 0.787 | 1.000 | 1.000 | 0.947 | 0.882 | 0.000 | 0.000 |
| multi_section | 9 | 0.889 | 0.778 | 0.750 | 0.833 | 1.000 | 1.000 | 0.861 | 0.000 | 0.333 |
| definition | 8 | 0.750 | 0.750 | 0.688 | 0.750 | 1.000 | 1.000 | 0.857 | 0.250 | 0.125 |
| procedural | 7 | 0.714 | 0.714 | 0.600 | 0.714 | 1.000 | 1.000 | 0.714 | 0.000 | 0.286 |
| cross_act | 5 | 0.600 | 0.200 | 0.500 | 0.200 | 1.000 | 1.000 | 0.363 | 0.400 | 0.400 |
| paraphrased | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| unanswerable | 9 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | refusal accuracy **1.000** | 0.000 |

Faithfulness of 1.000 everywhere is suspiciously perfect (same-family judge); the canary test exists to check that the judge can detect unsupported claims.

### 7.2 Retrieval-only ablations (`results/ablations_summary.csv`)

| Variant | recall@5 any | recall@5 all | MRR | nDCG@10 | sec/query |
|---|---:|---:|---:|---:|---:|
| recursive, dense (baseline) | 0.863 | 0.804 | 0.724 | 0.720 | 0.26 |
| fixed, dense | 0.882 | 0.817 | 0.727 | 0.727 | 0.05 |
| **section, dense** | **0.902** | **0.850** | 0.749 | 0.755 | 0.05 |
| section + context header | 0.863 | 0.794 | 0.768 | 0.744 | 0.05 |
| section, BM25 only | 0.726 | 0.667 | 0.556 | 0.567 | 0.01 |
| section, hybrid | 0.863 | 0.820 | 0.689 | 0.708 | 0.05 |
| section, dense + bge-reranker (cands 10 / 20 / 30) | 0.882 / 0.882 / 0.882 | 0.820 / 0.824 / 0.833 | 0.719 / 0.728 / 0.743 | 0.728 / 0.733 / 0.745 | 7.9 / 13.3 / 17.4 |
| section, hybrid + bge-reranker, 20 cands | 0.902 | 0.860 | 0.775 | 0.774 | 13.3 |
| **section, hybrid + bge-reranker, 30 cands** | **0.922** | **0.879** | 0.785 | 0.786 | 17.4 |
| section, hybrid + MiniLM reranker, 30 cands | 0.902 | 0.840 | **0.789** | 0.785 | 5.5 |
| section, dense, `bge-base` (768 d) | 0.902 | 0.850 | 0.773 | 0.772 | 0.40 (42 min to embed) |
| section, dense, Gemini embeddings | not run | | | | quota |

Latency figures are clean, uncached, on the i5-8365U (rerank 7.872 / 13.258 / 17.382 s for 10 / 20 / 30 candidates; MiniLM 5.508 s). Read-outs: section chunks help; headers did not; BM25 alone is weak; hybrid did not beat dense by itself; rerank helps only over hybrid candidates; the big embedding model gave no real gain; every gap is one or two questions, so none is conclusive.

### 7.3 Choice of k (generate-only, section / dense, not yet judged)

| k | false refusal | cite validity | cite precision | partial | tokens per query |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.176 | 0.977 | 0.831 | 0.117 | 1,079 |
| **5** | **0.078** | 1.000 | 0.794 | 0.133 | 1,650 |
| 8 | 0.098 | 0.984 | 0.814 | 0.100 | 2,484 |

---

## 8. Lessons learned (avoid repeating these)

- **Parser:** matching footnotes by text pattern failed; detection by horizontal separator rule plus footnote font size works. Small-font illustrations in the Contract and Negotiable Instruments Acts must stay in the body. A case-insensitive chapter regex silently deleted body lines that began with "Chapter" (fixed with a case-sensitive pattern). Commencement footnotes, page numbers, trailing headings, `***` markers and amendment markers each needed explicit handling. Two cosmetic stray `]` remain (IT §52D, MV §103). NI §138's "debt of other liability" typo is in the source PDF and was left alone.
- **State amendments** are embedded in some central sections (MV, Contract, RTE, POCSO); they are stored apart and never indexed.
- **LLM-drafted questions** contained contrived cross-act pairs and some "unanswerable" items that were answerable; the curated set replaced them.
- **Quota:** an early embedding run lost 992 free-tier calls because batches were not cached immediately. Cache per batch.
- **Reranking** on this CPU makes any full-dev rerank run take 15 to 20 minutes; use the disk cache.
- **Judging is the quota bottleneck:** about 160 calls per full dev run (60 generation plus about 100 judge). Refusals skip judge calls.
- The **human grades strictly** (omitting unrequested detail gets "partial"); judge rubric calibration is covered in task R2.

---

## 9. Remaining work, in order

Autonomy: do these without asking unless a stop condition from section 2 applies. Commit after each task with the message `Txx: description`.

**R1. Pre-flight.** Confirm Docker is up, `uv run pytest -q` passes, and `data/eval/judge_checks.csv` contains the human grades (25 non-blank `human_correctness` values; 5 blank `human_faithfulness` for refusals). If it is blank, stop and tell the human (section 10, item 1).

**R2. T14 part 2: validate the judge.**
- Run `eval/judge_agreement.py` two ways, always labeled: (a) human grades exactly as saved; (b) with `data/eval/judge_overrides.json` (second-reading overrides: `dev_015, dev_016, dev_036, dev_040, dev_043 = correct`, because the omitted details were not asked for). Add the five overrides to the JSON if missing. Never edit the CSV.
- Report percent agreement, Cohen's kappa (3-class and collapsed correct vs not-correct), confusion matrix, and every disagreement with the judge's one-line reason. Faithfulness: report zero variance honestly.
- If kappa in version (b) is below 0.6 and at least three disagreements are about omitted secondary detail, create `judge_correctness_v2.txt` using this rubric and re-judge only the 25 sample rows (about 50 calls): *correct = states every fact the question asks for and contains no wrong or contradicted fact; omitting extra detail from the reference answer that was not asked for is still correct. partial = at least one thing the question explicitly asks for is missing, or the main answer is right but one stated fact is wrong. incorrect = main answer wrong or off-topic, or the system refused although a reference answer exists. A refusal is correct only when the reference answer is INSUFFICIENT_EVIDENCE.* Compare v1 and v2 against both label versions; keep whichever is better calibrated and record the choice. One iteration only; if kappa is still below 0.4, document it as a limitation and proceed.
- Faithfulness canary: take 8 answers graded correct and supported, append one plausible fabricated sentence not in the cited text, judge them plus the 8 unmodified controls (about 16 calls). Report detection rate and false-flag rate.

**R3. T18 frontend and T19 delivery (no live LLM calls needed).** Frontend: Ask view (question box, answer with clickable citations that open `/sections/...`, collapsible retrieved passages with scores, latency and token readout, "not legal advice" banner) and Results view (renders `results/ablations_summary.csv` and a chart). Docker: `Dockerfile`, `docker-compose.yml` (db, api, frontend), Makefile targets (`ingest`, `index`, `eval-dev`, `up`), CI workflow with unit tests and a cached, retrieval-only smoke evaluation on 15 answerable dev questions that fails if recall@5 drops more than 10 points below the baseline on that subset (state the numbers). A fresh clone must work with `make` plus `docker compose up`.

**R4. Judged dev runs, quota-aware.** Candidate configurations, all with answer_v2 and judge per R2 (generation results already exist for k = 3, 5, 8):
- **C1** (fast default): section / header off / bge / dense / no rerank / k = 5
- **C2** (accurate): section / hybrid + `bge-reranker-base` / 30 candidates / k = 5
- **C3** (optional, faster accurate): section / hybrid + MiniLM / 30 candidates / k = 5
- k = 3 and k = 8 judging only if quota allows after C1 and C2.
Use resumable checkpoints; on a daily-quota error stop cleanly, report calls used and remaining, and resume the next day. Never loop on 429. Print the call estimate before starting each run. If quota blocks progress for more than two days, tell the human that enabling billing (likely a few dollars; check current prices) is the accelerator, and wait for their decision.

**R5. Pre-register the final configuration (decision rule, no human needed).** Choose the configuration with the highest dev correctness, subject to false-refusal rate no worse than the baseline's and refusal accuracy of 1.0. If two configurations are within 3 points of correctness (about two questions), choose the faster and simpler one. If C2 wins only by a small margin, still ship C1 as the default and offer rerank as an optional "accurate mode", reporting the latency cost. Write `configs/final.json` and a decision entry, then commit with the message `pre-register final config` **before** any test run. Pre-register two configurations for the test: the baseline and the final.

**R6. T16 error analysis.** For the 10 worst dev questions under the final configuration: question, gold, retrieved sections, answer, and a failure category (parse error, chunk-boundary split, vocabulary mismatch, missed cross-reference, generation error, judge error). Known weak spots to examine first: cross-act questions (correctness 0.2), definition questions where the target is a tiny clause inside a large definitions section (for example `dev_008` "dishonestly" in BNS §2 and `dev_001` "banker" in NI §3), and the paraphrase of the "advance before sale agreement" question that missed. Write `docs/error_analysis.md`. *Optional, only if the other tasks are done:* one bounded improvement cycle on dev for the most common failure category (candidate ideas: per-Act query decomposition for cross-act questions, or neighbor-section expansion). If adopted, it must be evaluated on dev and included in `configs/final.json` **before** the test run.

**R7. T20 test run (once).** Run the test set once for each pre-registered configuration (baseline and final), through `eval/run_final.py`, which must refuse a second run. About 54 calls each. Save `results/test_run_*.json`, print the headline table (baseline vs final, dev and test). Make no code or config changes afterwards to improve test numbers. Test has 17 answerable questions, so report counts alongside percentages and say plainly that the sample is small.

**R8. T21 README and artifacts.** Contents: pitch, demo link or recording, Mermaid architecture diagram, headline table (baseline vs final, dev and test), ablation tables with one honest sentence each (including what did not help), error-analysis summary, limitations, reproduction in five commands or fewer, design decisions. Required limitations and disclosures: laws change and the corpus has an "as of" date (some footnotes show 2026 amendments); English only; no case law; small eval set (51 answerable dev questions); judge is the same model family as the generator, validated against 25 hand-graded answers with the reported agreement; **answer keys were drafted with AI assistance and checked by the author against the official PDFs**; not legal advice. Write `docs/numbers_provenance.md` mapping every README number to a file in `results/`. Provide resume bullets with only measured numbers, for example: *Built LexRAG, cited RAG over 14 Indian Acts (2,165 sections) with hybrid retrieval and reranking; evaluated on an 80-question labeled set; refusal accuracy X on unanswerable questions; judge validated against hand-graded answers (kappa Y); containerized with CI.*

**R9. Demo hosting.** Constraints: needs Postgres with pgvector, a Python process able to load `bge-small` (small, CPU), and a Gemini key as a secret; free tiers have tight memory. Propose the cheapest workable option (for example a managed free Postgres with pgvector plus a container host) and prepare everything except account creation and secrets. If hosting is impractical, fall back to a documented local demo with a short screen recording. Do not enable paid services without asking.

**R10. Final QA.** Fresh clone, `docker compose up`, index build, `/ask` works, tests pass, CI green, README commands verified, no secrets or licensed PDFs committed.

---

## 10. Human touchpoints (kept to the minimum)

1. **Required, before you start (1 minute):** the human must copy their graded file over `data/eval/judge_checks.csv`. The copy on disk was still blank when last checked, which is the only blocker for R2.
2. **Recommended, 2 minutes:** a "go" before R7, after reading `configs/final.json` and the decision entry, because the test run is the one irreversible step.
3. **Only if needed:** hosting account and secrets (R9), and a billing decision (R4) if quota blocks progress for more than two days.
4. **Recommended, 10 minutes:** a read-through of the README claims before publishing.

Everything else is yours to decide, log, and execute.

---

## 11. Risks and contingencies

| Risk | Plan |
|---|---|
| Judge kappa stays low | One rubric iteration (R2), then document as a limitation; lean on retrieval metrics and the human-graded sample |
| Daily quota stalls judged runs | Resumable checkpoints; schedule one config per day; ask about billing only after two stalled days |
| Rerank too slow for the demo | Ship dense as default; rerank is an optional mode with its latency stated |
| Differences between configurations are within noise | Say so; choose by the pre-registered tie rule (simpler and faster wins) |
| Cross-act performance stays low | Report it as a known limitation; run the optional bounded improvement only if time remains |
| Hosting infeasible on free tiers | Local Docker demo plus recording |
| Model names retire mid-project | Pin names in `config.py`; record in `docs/decisions.md`; avoid preview or codename models |

---

## 12. First actions for the new agent

1. Read `AGENTS.md`, `IMPLEMENTATION_v2.md`, this file, and `docs/decisions.md`; run `git log --oneline -20`.
2. Start Docker, run `uv run pytest -q`.
3. Verify `data/eval/judge_checks.csv` is graded; if not, stop and ask for exactly that.
4. Execute R2 through R10 in order, committing after each, logging decisions, and stopping only per section 2 and section 10.
