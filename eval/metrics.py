import math
from lexrag.types import Retrieved


def _dedup_sections(retrieved: list[Retrieved]) -> list[tuple[str, str]]:
    """Deduplicate retrieved chunks by (doc_id, section_no) preserving first occurrence."""
    seen: set[tuple[str, str]] = set()
    ordered: list[tuple[str, str]] = []
    for r in retrieved:
        if r.section_no is None:
            continue
        key = (r.doc_id, r.section_no)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def _gold_set(gold_sections: list[dict]) -> set[tuple[str, str]]:
    return {(g["doc_id"], g["section_no"]) for g in gold_sections}


def recall_at_k_any(retrieved: list[Retrieved], gold_sections: list[dict], k: int) -> float:
    """Return 1.0 if any gold section appears in the top k unique sections, else 0.0."""
    gold = _gold_set(gold_sections)
    if not gold or k <= 0:
        return 0.0
    top = _dedup_sections(retrieved)[:k]
    return 1.0 if any(sec in gold for sec in top) else 0.0


def recall_at_k_all(retrieved: list[Retrieved], gold_sections: list[dict], k: int) -> float:
    """Return fraction of gold sections found in the top k unique sections."""
    gold = _gold_set(gold_sections)
    if not gold or k <= 0:
        return 0.0
    top = set(_dedup_sections(retrieved)[:k])
    return len(gold & top) / len(gold)


def mrr(retrieved: list[Retrieved], gold_sections: list[dict]) -> float:
    """Return 1/rank of first hit in deduplicated retrieved sections, else 0.0."""
    gold = _gold_set(gold_sections)
    if not gold:
        return 0.0
    for rank, sec in enumerate(_dedup_sections(retrieved), start=1):
        if sec in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_10(retrieved: list[Retrieved], gold_sections: list[dict]) -> float:
    """Binary relevance nDCG@10 with standard log2(rank + 1) discount on deduplicated sections."""
    gold = _gold_set(gold_sections)
    if not gold:
        return 0.0
    top = _dedup_sections(retrieved)[:10]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, sec in enumerate(top, start=1)
        if sec in gold
    )
    ideal_hits = min(len(gold), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
