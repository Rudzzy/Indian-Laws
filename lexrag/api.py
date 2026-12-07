import csv
from functools import lru_cache
import json
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import text

from lexrag.config import DATA_DIR, PROCESSED_DIR, RESULTS_DIR
from lexrag.db import get_engine
from lexrag.pipeline import answer
from lexrag.types import Answer, Config, Section

logger = logging.getLogger(__name__)

DEFAULT_API_CONFIG = Config(
    chunk="section",
    header=False,
    embed="bge",
    retrieval="dense",
    rerank=False,
    k=5,
    prompt_version="answer_v2",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    config: Optional[Config] = None
    rerank: Optional[bool] = None


def _default_config() -> Config:
    return DEFAULT_API_CONFIG.model_copy()


def _check_db() -> bool:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True


@lru_cache(maxsize=1)
def _load_sections_map(
    sections_path: Path = PROCESSED_DIR / "sections.jsonl",
) -> dict[tuple[str, str], Section]:
    sec_map: dict[tuple[str, str], Section] = {}
    if not sections_path.exists():
        return sec_map
    with sections_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sec = Section.model_validate_json(line)
            sec_map[(sec.doc_id, sec.section_no)] = sec
    return sec_map


@lru_cache(maxsize=1)
def _load_acts(
    manifest_path: Path = DATA_DIR / "manifest.csv",
    sections_path: Path = PROCESSED_DIR / "sections.jsonl",
) -> list[dict[str, Any]]:
    sec_map = _load_sections_map(sections_path)
    counts: dict[str, int] = {}
    for (doc_id, _sec_no), sec in sec_map.items():
        if not sec.is_repealed:
            counts[doc_id] = counts.get(doc_id, 0) + 1

    acts: list[dict[str, Any]] = []
    if not manifest_path.exists():
        return acts
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            doc_id = row["doc_id"].strip()
            acts.append(
                {
                    "doc_id": doc_id,
                    "title": row["title"].strip(),
                    "short_name": row["short_name"].strip(),
                    "year": int(row["year"]),
                    "active_sections": counts.get(doc_id, 0),
                }
            )
    return acts


def _is_rate_limit_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "perday", "rate limit", "quota"))


app = FastAPI(
    title="LexRAG API",
    description="Cited-answer RAG over Indian statutes.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Return service and database readiness status."""
    try:
        db_ok = _check_db()
    except Exception as exc:
        logger.warning("Health check DB error: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    return {"status": "ok", "db": db_ok, "default_config": _default_config().model_dump()}


@app.get("/acts")
def list_acts() -> list[dict[str, Any]]:
    """List available Indian statutes from the corpus manifest."""
    return _load_acts()


@app.get("/ablations")
def get_ablations() -> list[dict[str, Any]]:
    """Return rows from results/ablations_summary.csv for the Results view."""
    csv_path = RESULTS_DIR / "ablations_summary.csv"
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@app.get("/sections/{doc_id}/{section_no}", response_model=Section)
def get_section(doc_id: str, section_no: str) -> Section:
    """Return full statutory text and metadata for a specific Act section."""
    sec = _load_sections_map().get((doc_id, section_no))
    if sec is None:
        raise HTTPException(status_code=404, detail=f"Section not found: {doc_id} §{section_no}")
    return sec


@app.post("/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    """Retrieve relevant statutory sections and return a cited answer."""
    cfg = req.config.model_copy() if req.config is not None else _default_config()
    if req.rerank is not None:
        update: dict = {"rerank": req.rerank}
        if req.rerank and req.config is None:
            # "Accurate mode" = pre-registered final config (configs/final.json): hybrid + rerank over 30.
            update.update({"retrieval": "hybrid", "candidates": 30})
        cfg = cfg.model_copy(update=update)

    try:
        ans = answer(req.question, cfg)
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("LLM quota/rate-limit on /ask: %s", exc)
            raise HTTPException(
                status_code=429,
                detail="LLM rate limit or daily quota exceeded. Please retry later.",
            ) from exc
        logger.exception("Error handling /ask request")
        raise HTTPException(status_code=502, detail=f"Generation failed: {exc}") from exc

    logger.info(
        json.dumps(
            {
                "event": "ask",
                "question": req.question,
                "config": cfg.model_dump(),
                "refused": ans.refused,
                "latency": ans.latency_ms,
                "tokens": ans.tokens,
            },
            ensure_ascii=False,
        )
    )
    return ans
