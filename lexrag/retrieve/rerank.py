from functools import lru_cache
import hashlib
import json
import logging

from sentence_transformers import CrossEncoder
import torch

from lexrag.config import CACHE_DIR, RERANKER_MODEL
from lexrag.types import Retrieved

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    logger.info("Loading CrossEncoder reranker %s", RERANKER_MODEL)
    return CrossEncoder(RERANKER_MODEL)


def _rerank_cache_key(q: str, texts: list[str]) -> str:
    payload = json.dumps({"model": RERANKER_MODEL, "q": q, "texts": texts}, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rerank(q: str, cands: list[Retrieved], top: int, use_cache: bool = True) -> list[Retrieved]:
    """Rerank candidate passages with BAAI/bge-reranker-base and return top items."""
    if not cands or top <= 0:
        return []

    texts = [c.text for c in cands]
    key = _rerank_cache_key(q, texts)
    cpath = CACHE_DIR / "rerank" / f"{key}.json"
    if use_cache and cpath.exists():
        scores = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        model = _get_reranker()
        pairs = [(q, t) for t in texts]
        with torch.inference_mode():
            scores = [float(s) for s in model.predict(pairs, batch_size=16, show_progress_bar=False)]
        if use_cache:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(scores), encoding="utf-8")

    scored = [
        c.model_copy(update={"score": float(sc)})
        for c, sc in zip(cands, scores)
    ]
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:top]
