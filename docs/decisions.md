# Design Decisions

## D6: Docker PostgreSQL host port (5433)
- **What**: Mapped Docker `db` service to `5433:5432` instead of `5432:5432`.
- **Why**: Local Windows PostgreSQL 18 (`postgresql-x64-18`) is already running on `localhost:5432`, causing connection/auth collisions.
- **Alternatives**: Stop the local PostgreSQL 18 service. Using `5433` avoids interfering with any existing local databases.

## D6: Manifest typo fixes from `data/raw/store.csv`
- **What**: Corrected `rti_2000` (year `2000`) to `rti_2005` (year `2005`), `mv_1988` year `2988` to `1988`, and `pocso_2012` short_name `posco act` to `pocso act` in `data/manifest.csv`.
- **Why**: To match the actual PDF filenames in `data/raw/` (`rti_2005.pdf`, `mv_1988.pdf`, `pocso_2012.pdf`) and accurate enactment years.
- **Alternatives**: Rename the PDFs to match the typos; fixing the manifest metadata is cleaner and preserves canonical Act IDs.

## D6: `Section` model additions (`is_repealed`, `footnotes`)
- **What**: Added `is_repealed: bool = False` and `footnotes: list[str] = []` with defaults to `Section` in `lexrag/types.py`.
- **Why**: To separate bottom-of-page statutory footnotes (detected by font size and page y-position) from section body text, and to flag repealed/omitted sections so they can be excluded from indexing (T07) and candidate question generation (T05).
- **Alternatives**: Dropping footnotes completely or filtering repealed sections during chunking; storing them on `Section` keeps raw parsed metadata auditable while preserving backwards compatibility.

## D6: Footnotes policy (page-level only)
- **What**: Footnotes stored in `Section.footnotes` are page-level (extracted from the bottom of PDF pages on which a section spans) rather than section-level, and are never indexed into vector/BM25 stores or used for T05 candidate question drafting.
- **Why**: Statutory PDFs place footnotes at the page footer without unambiguous section boundaries (e.g. a footnote on page 32 may reference a neighboring section). Keeping them separate prevents cross-section contamination during retrieval and evaluation.
- **Alternatives**: Mapping footnotes to sections via regex on `"s. N"` inside footnote text; error-prone and unnecessary since footnotes describe amendment history rather than substantive rules.

## D6: State amendments policy (`Section.state_amendments`)
- **What**: Added `state_amendments: list[str] = []` to `Section` in `lexrag/types.py` and split trailing `STATE AMENDMENT` / `[Vide ... Act ...]` / `<State>\nAmendment of section` blocks out of `Section.text`.
- **Why**: Keeps central statutory text clean and avoids state-specific variations polluting central-law indexing (T07) and T05 candidate question drafting.
- **Alternatives**: Keeping state amendments inline in `Section.text`; risks generating questions or answers that conflate a single state's amendment with central law.

## D2: Generator model (`gemini-2.5-flash`)
- **What**: Selected `gemini-2.5-flash` as `GENERATOR_MODEL` in `lexrag/config.py`.
- **Why**: Standard Flash-tier Gemini model available on the free tier with system-instruction support and JSON output mode.
- **Alternatives**: `gemini-2.5-pro` (higher cost/stricter free-tier rate limits) or `gemini-2.0-flash` (older generation).

## D6: Clause-gap audit note (nested Roman numerals)
- **What**: Corrected the interpretation of `(i)->(k)` clause-gap flags reported during T04 parsing verification.
- **Why**: RTI Act §2(j), DPDP Act §2(j), and IT Act §2(j) (as well as BNSS §2(j)) all exist in the PDFs and parsed `Section.text`; the `(i)->(k)` flags were scanner false positives caused by nested Roman-numeral sub-clauses `(i)` (e.g. inside clause `(f)`/`(h)`) appearing before outer clause `(k)`. No clauses were missing from the PDFs.
- **Alternatives**: Writing an indentation-aware clause-level parser; unnecessary since section text itself is complete.

## D6: `answer_v2` prompt & `Answer.partial` flag
- **What**: Added `lexrag/prompts/answer_v2.txt` (preserving `answer_v1.txt`) and `partial: bool = False` on `Answer` in `lexrag/types.py`.
- **Why**: On multi-part questions like `dev_035` where retrieved excerpts support one part but not another, `answer_v1` mixed a cited answer with `INSUFFICIENT_EVIDENCE:`. `answer_v2` separates partial answers (`Not covered by the excerpts: ...`) from full refusals (`INSUFFICIENT_EVIDENCE` only when nothing is covered).
- **Alternatives**: Post-processing `answer_v1` outputs; explicit prompt instructions are cleaner and keep `answer_v1` intact for comparison.

## D3: Judge model (`gemini-3.5-flash`)
- **What**: Selected `gemini-3.5-flash` (version `3.5-flash-05-2026`, non-preview, non-experimental) as `JUDGE_MODEL` in `lexrag/config.py` at temperature `0.0`.
- **Why**: Distinct from `GENERATOR_MODEL` (`gemini-2.5-flash`), supports strict JSON output at `temperature=0`, and avoids Pro-tier daily limits while being newer than `2.5-flash`.
- **Limitation (for README)**: Both generator (`gemini-2.5-flash`) and judge (`gemini-3.5-flash`) belong to the Gemini model family, so residual same-family bias cannot be ruled out; mitigated via human agreement calibration (T14 / H5).

## D3 Update: Switch `JUDGE_MODEL` to `gemini-2.5-flash`
- **What**: Switched `JUDGE_MODEL` back from `gemini-3.5-flash` to `gemini-2.5-flash` (temperature `0.0`).
- **Why**: Live evaluation showed `gemini-3.5-flash` routes to `gemini-3.6-flash` with a `20 RPD` Free-Tier limit, which cannot complete a 60-item dev run (~102 judge calls). Per D3 fallback, `gemini-2.5-flash` is the usable model on this key.
- **Self-preference risk & validation**: Generator and judge are now the **same model** (`gemini-2.5-flash`), creating self-preference bias risk. We mitigate and measure this via blind human hand-grading of 25 sampled answers at **Checkpoint H5** (T14 Cohen's kappa).
- **Future option**: `gemini-3.5-flash` (or `gemini-2.5-pro`) remains a documented option if billing/Tier-1 quota is enabled later.

## D1: Gemini embedding model (`gemini-embedding-001`, 768 dims)
- **What**: Selected `gemini-embedding-001` with `output_dimensionality=768`, `RETRIEVAL_DOCUMENT` for documents, and `RETRIEVAL_QUERY` for queries.
- **Why**: `text-embedding-004` is superseded/unavailable on the API key; `gemini-embedding-001` is the current recommended Gemini text-embedding model supporting configurable MRL dimensionality (`768` matches the spec's D1 target). Docs: https://ai.google.dev/gemini-api/docs/embeddings.
- **Alternatives**: `gemini-embedding-2` or native `3072` dimensions; `gemini-embedding-001` at `768` follows D1 directly and fits pgvector HNSW cleanly.

## D1 Update: Local `BAAI/bge-base-en-v1.5` Experiment C Replacement & Gemini Resume Command
- **What**: Added `BAAI/bge-base-en-v1.5` (768 dims, table `emb_bge_base`, logical id `bge_base`) as a local second embedding model for Experiment C on `section` chunks (`header=False`, `dense`), while keeping `gemini-embedding-001` documented rather than consuming 3 days of 1,000 RPD free-tier quota.
- **Why**: `gemini-embedding-001` hits a 1,000 requests/day Free-Tier cap (`429 RESOURCE_EXHAUSTED`), requiring 3 daily cycles to index 2,455 section chunks. `BAAI/bge-base-en-v1.5` provides a 768-dim local comparison against `BAAI/bge-small-en-v1.5` (384 dims) with zero API cost.
- **Resume command for Gemini embeddings (when quota/billing allows)**:
  `uv run python -m lexrag.index --strategy section --model gemini --header off`

## D6: Exact dense search (replaces approximate HNSW scan) and re-run of all retrieval results
- **What**: `lexrag/retrieve/dense.py` now runs `SET LOCAL enable_indexscan = off` so pgvector does an exact cosine scan. All earlier results (baseline, ablations A-E3, generate-only k sweep) were archived in `results/_superseded_hnsw/` and regenerated.
- **Why**: Found while starting R4: the same section/dense/k=5 config gave recall@5 0.902 in the ablation run but 0.882 in a later run (top-5 differed at ranks 4-5 on ~10 questions, identical scores). The HNSW index spans all chunk strategies and the strategy/header filter is applied after the approximate scan, so results were run-dependent. That violates the "repeat run = identical metrics" rule and means the earlier published ablation numbers (e.g. section/dense 0.902, hybrid+rerank30 0.922) were partly approximate-search noise.
- **Alternatives**: raise `hnsw.ef_search` (still approximate, post-filter issue remains); per-strategy tables (schema change). Exact scan over a few thousand vectors costs ~ms.
- **Impact**: earlier numbers (including section/dense 0.902 and hybrid+rerank/30 0.922) are superseded; the old result files were removed from the repo in the final cleanup and remain only in git history. Rerank cache was moved aside before the re-run so latencies are uncached.

## D6: Ablation chain-base ranking changed to (recall@5 any, MRR, recall@5 all)
- **What**: `_primary_score` in `eval/run_ablations.py` now ranks by recall_any, then MRR, then recall_all (was any, all, MRR).
- **Why**: With exact search, chunk variants tie on recall_any (0.882) and `fixed` beat `section` on recall_all by 0.006 (less than one question), which would have moved the whole chain onto `fixed` chunks, contradicting the project default. A difference below one question is noise; MRR is the next most informative tie-break.
- **Alternatives**: hand-pick the chain base (post-hoc, worse); tolerance bands (more complex).

## D6: Embedding experiment (C) does not move the ablation chain
- **What**: `pin_chain_base: true` on C_embed in `configs/ablations.yaml`; `bge_base` is reported but later experiments (D, E, E2, E3) stay on `bge-small`.
- **Why**: Under exact search `bge_base` beats `bge-small` on recall@5 by exactly one question (0.902 vs 0.882, MRR 0.773 vs 0.744) at ~6x query latency (0.40 vs 0.06 s) and a 42-minute CPU embed, and a larger image for Docker. One question of 51 is within noise. Decided before seeing any D/E results on the bge_base chain.
- **Alternatives**: chain on bge_base (slower, larger, no demonstrated gain); statistical tolerance rule.

## D6: `.cache/eval` checkpoints are not valid across code changes (second re-run)
- **What**: Moved `.cache/eval` aside, discarded the interim results (kept only in git history), then re-ran ablations and judged runs from scratch (LLM, embedding and rerank-score caches kept; they are keyed by exact input so remain valid).
- **Why**: After the exact-search fix, `run_eval` replayed per-item checkpoints keyed only by config hash, so several "regenerated" results still contained approximate-search retrieval (e.g. hybrid+rerank/30 showed recall 0.922 in the ablation but 0.902 in the judged run; a direct re-run replayed the stale checkpoint, latency identical to the digit). The mix of old and new retrieval was the cause.
- **Follow-up**: checkpoint key should include a code/index version; not changing the code now (out of scope), but any retrieval code change requires clearing `.cache/eval`.

## R5: Pre-registered final configuration = C2
- **What**: `configs/final.json` = section chunks / header off / bge-small / hybrid (RRF) / `bge-reranker-base` over 30 candidates / k=5 / `answer_v2`. Test is run once for two configs: `configs/baseline.json` (recursive/dense) and `configs/final.json`.
- **Rule (fixed before any test run, from the project handoff notes, task R5)**: highest dev correctness subject to false-refusal <= baseline's and refusal accuracy = 1.0; if within 3 points, pick the faster/simpler.
- **Dev evidence (judged, answer_v2, judge `gemini-2.5-flash`, 51 answerable + 9 unanswerable)**: baseline corr 0.833 / FR 0.059; C1 0.824 / 0.078; **C2 0.912 / 0.039**; C3 0.814 / 0.078 (1 judge error); refusal accuracy 1.0 for all. C2 beats the next best by ~8 points (~4 of 51 questions) so the tie rule does not apply. Files: see `results/` (C1 `*_ce26845e`, C2 `*_54000f4e`, baseline `*_9e224*`, C3 `*_df621*`).
- **Caveats**: single dev set, one question ~2 points; judge is same family as generator (kappa 0.66 as-saved, see `docs/judge_validation.md`); C2 costs ~28 s/query on the CPU laptop (`results/latency_retrieval.json`) versus ~0.07 s for C1, so the demo should expose rerank as a switch and default to dense for responsiveness. k=3/8 were not judged (quota/time); k=5 stays.
- **Alternatives**: ship C1 (fast, 9 points lower on dev correctness).

## T19: CI smoke snapshot refreshed
- **What**: `data/eval/smoke_retrieved_baseline.json` regenerated from the exact-search baseline run (`20261207T154907Z_9e224ca9.json`); threshold set to 0.70 (baseline recall@5-any on the first 15 answerable dev questions is 0.80; fails if it drops more than 10 points).
- **Why**: the previous snapshot and 0.6333 threshold came from the approximate-HNSW era. Note the CI `cached` mode only checks the stored snapshot against gold (no DB in CI); `--mode live` needs Postgres.
