# AGENTS.md: Rules for the Coding Agent (LexRAG)

You are building **LexRAG**, a cited-answer RAG system over Indian statutes with a rigorous evaluation harness. The spec is `IMPLEMENTATION_v2.md`. Read it fully before writing code. This file defines how you must behave.

## 1. Working Method

1. Work on **one task at a time** (T01, T02, ...), in order, unless the human says otherwise.
2. Before coding a task, restate in 3-5 lines what you will build and which files you will touch.
3. After coding, **run the task's acceptance check** and show the real output. Do not claim success without it.
4. Commit after each task with the message `Txx: <short description>`.
5. If an acceptance check fails, fix it. If you fail twice, stop, show the error and your diagnosis, and ask.
6. Keep changes inside the task's listed files. If you must touch other files, say why first.

## 2. Hard Rules (never break)

- **Never read, print, sample from, or tune against `data/eval/test.jsonl`** except inside `eval/run_final.py` at T20. Do not open it to "check the format". Use `dev.jsonl` for format.
- **Never write gold labels.** You may draft candidate questions (T05), but final `dev.jsonl`/`test.jsonl` and every gold answer/section are created and approved by the human.
- **Never invent data.** No made-up Act text, section numbers, URLs, citations, metrics, or results. If a download fails, record it as missing.
- **Never put a number in the README or any report that is not read from a file in `results/`.**
- **Never change the test run after seeing its results.** T20 runs once.
- **Never commit secrets.** `.env` stays ignored; use `.env.example`.
- **Do not add features** outside the spec (no agents, no extra UIs, no auth) until all tasks are done. Optional stretch goals only if the human asks.
- Do not change the pinned decisions in section 0 of the spec without asking.

## 3. When You Must Stop and Ask

Stop and print `CHECKPOINT Hn: waiting for human` (with a precise list of what you need) at H1-H6 as defined in the spec. Also stop if:
- A decision would change headline metrics or involve the test set.
- Two attempts at a failing acceptance check did not fix it.
- The spec contradicts itself or the environment (e.g. a library version conflict that needs a different pinned choice).

Otherwise, **do not ask**. Make the simplest reasonable choice, record it in `docs/decisions.md` (one entry: what, why, alternatives), and continue. The decision prompts D1-D6 in the spec tell you how to decide.

## 4. Code Standards

- Python 3.11, type hints on all public functions, Pydantic models from `lexrag/types.py` for data crossing module boundaries.
- Small, pure functions where possible; side effects (DB, network, files) isolated at the edges.
- Every function listed with an interface in the spec must keep that exact name, signature, and return type.
- Configuration lives in `lexrag/config.py` and `Config`; no magic constants scattered in code (model names, k, chunk sizes, prompts paths).
- Prompts live in `lexrag/prompts/` as versioned files. The prompt version is saved into every results file.
- Logging via the `logging` module, not `print`, except in CLI entry points that report results.
- Tests with `pytest`. Unit tests must not hit the network: mock the Gemini client and use tiny fixtures.

## 5. API Calls, Cost and Reproducibility

- Every LLM or embedding call goes through a single wrapper that (a) caches on disk by SHA256 of (model, prompt, params), (b) retries with exponential backoff on rate limits/timeouts (`tenacity`), and (c) logs token counts.
- Judge calls use temperature 0. Generation uses a low temperature set in config (default 0.2) and is stored in results.
- Set random seeds wherever randomness is used (sampling questions for review, any shuffles).
- A repeated run of the same config must make **zero** new API calls and give identical metrics. Treat any deviation as a bug.
- Respect free-tier rate limits: batch embeddings, add sleep/backoff, and never loop unboundedly on failures.

## 6. Data and Parsing Discipline

- Section numbers are **strings** (`"7"`, `"7A"`). Never cast to int.
- The parser must report problems, not hide them: gaps in numbering, empty sections, and unusual lengths go in `docs/parse_report.md`.
- Never fix parsing issues by editing the extracted text by hand. Fix the parser or add an Act-specific override with a comment explaining why (decision prompt D5).
- Keep raw files immutable. Everything derived is regenerable from `data/raw/` + code.

## 7. Evaluation Integrity

- Dev set is for experiments; test set is for the final report only.
- Report **refusal accuracy together with false refusal rate**. Never one without the other.
- Judge failures (malformed JSON, API errors) are counted and reported, not dropped.
- If judge agreement (kappa) with the human is below 0.4, say so prominently and propose a versioned prompt fix.
- Ablations change **one factor at a time** and record the chain of base configs used.
- Report negative results honestly (e.g., if reranking does not help, say so).

## 8. Communication Style

- Be concise. After each task: what you built, the acceptance output, any decisions logged, and what comes next.
- If you are uncertain whether something is correct (e.g. a legal fact, a parsing result), say so plainly rather than guessing.
- Do not provide legal conclusions anywhere in the product. The system quotes and cites statutes; it does not give legal advice.

## 9. Quick Start for You (the agent)

1. Read `IMPLEMENTATION_v2.md` completely.
2. Run T01 and T02.
3. Stop at H1 and ask the human for the Act list, source URLs/PDFs, and `expected_sections` values.
4. Continue task by task, stopping at each human checkpoint.
