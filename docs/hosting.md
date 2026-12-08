# Demo hosting (R9)

Constraints: Postgres with pgvector; a Python process that loads `bge-small-en-v1.5` (CPU, small); `GEMINI_API_KEY` as a secret; the repo's API serves `/ask`, and the React frontend is a static build.

## Proposed (cheapest, free tiers; verify current limits before relying on them)
| Piece | Option | Notes |
|---|---|---|
| Database | Managed free Postgres with pgvector (for example Neon) | Corpus is small: about 2,455 section chunks, 384-d vectors. Set `DATABASE_URL` to it and run `make ingest && make index` once (or restore a dump). |
| API | Docker container on a free CPU host (for example a Hugging Face Docker Space) using the repo `Dockerfile` | Set `GEMINI_API_KEY` and `DATABASE_URL` as secrets. Keep rerank **off** (28.6 s/query on CPU; `results/latency_retrieval.json`). |
| Frontend | `npm run build` in `frontend/`, host `dist/` on any static host, or serve from the API | Needs the API URL configured. |

Gemini free-tier quota (about 9 requests/min, a daily cap) limits public traffic: a demo link can exhaust the day's quota and show 429 errors (the API already returns a clear 429 message). Mitigation: put a short note on the page, or cache example questions.

## What I cannot do
Create accounts, set secrets, or enable paid services. Steps for you: create the DB and host accounts, add the two secrets, run `make ingest && make index` with the remote `DATABASE_URL`, deploy.

## Fallback (no hosting)
Local demo: `docker compose up -d db`, `uv run uvicorn lexrag.api:app`, `cd frontend && npm run dev`; record a 60-90 s screen capture showing a cited answer, a refusal, and the Results view.

## QA notes (R10, 2026-12-08)
- Fresh clone: `uv sync --frozen`, 37 tests pass, smoke eval PASS, frontend `npm ci && npm run build` OK.
- Docker: image builds (after fixing the Dockerfile: README and package copied before install, CPU-only torch); the container serves `/health`, `/acts`, `/sections/...`, and `/ask` (dense default) end to end. Retrieval inside the container matches local retrieval exactly.
- **Not verified:** accurate mode (`"rerank": true`) inside the container: one request returned nothing after 280 s (cold start: the reranker model downloads on first use, then about 30 s/query on CPU). Do not enable rerank on a free host without pre-baking the model into the image.
- A single probe question ("how many days must a PIO respond to an RTI request") was refused in dense mode because RTI §7 was not in the top 5 (a retrieval miss, the failure type in `docs/error_analysis.md`). Not a sample; just a reminder the dense default is the weaker mode.
- CI could not be checked (nothing has been pushed to GitHub).
