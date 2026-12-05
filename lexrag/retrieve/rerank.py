from functools import lru_cache
import logging

from sentence_transformers import CrossEncoder

from lexrag.config import RERANKER_MODEL
from lexrag.types import Retrieved

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    logger.info("Loading CrossEncoder reranker %s", RERANKER_MODEL)
    return CrossEncoder(RERANKER_MODEL)


def rerank(q: str, cands: list[Retrieved], top: int) -> list[Retrieved]:
    """Rerank candidate passages with BAAI/bge-reranker-base and return top items."""
    if not cands or top <= 0:
        return []
    model = _get_reranker()
    pairs = [(q, c.text) for c in cands]
    scores = model.predict(pairs)
    scored = [
        c.model_copy(update={"score": float(sc)})
        for c, sc in zip(cands, scores)
    ]
    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:top]
