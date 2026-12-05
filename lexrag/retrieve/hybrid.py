from lexrag.config import RRF_K
from lexrag.retrieve.bm25 import bm25_search
from lexrag.retrieve.dense import dense_search
from lexrag.retrieve.rerank import rerank
from lexrag.types import Config, Retrieved


def rrf(ranked_lists: list[list[Retrieved]], k: int = RRF_K) -> list[Retrieved]:
    """Fuse multiple ranked Retrieved lists using Reciprocal Rank Fusion (1-based rank)."""
    scores: dict[int, float] = {}
    items: dict[int, Retrieved] = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            if item.chunk_id not in items:
                items[item.chunk_id] = item
    fused = [
        items[cid].model_copy(update={"score": sc})
        for cid, sc in scores.items()
    ]
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


def hybrid_search(q: str, cfg: Config, n: int) -> list[Retrieved]:
    """Run dense + BM25 search and fuse with RRF (k=60)."""
    if n <= 0:
        return []
    dense_hits = dense_search(q, cfg, n)
    bm25_hits = bm25_search(q, cfg, n)
    return rrf([dense_hits, bm25_hits], k=RRF_K)[:n]


def retrieve(q: str, cfg: Config) -> list[Retrieved]:
    """Retrieve top cfg.k passages using configured mode and optional reranking."""
    n = cfg.candidates if cfg.rerank else cfg.k
    if cfg.retrieval == "dense":
        cands = dense_search(q, cfg, n)
    elif cfg.retrieval == "bm25":
        cands = bm25_search(q, cfg, n)
    elif cfg.retrieval == "hybrid":
        cands = hybrid_search(q, cfg, n)
    else:
        raise ValueError(f"Unknown retrieval mode: {cfg.retrieval}")

    if cfg.rerank:
        return rerank(q, cands, top=cfg.k)
    return cands[: cfg.k]
