import math
import pytest

from eval.metrics import mrr, ndcg_at_10, recall_at_k_all, recall_at_k_any
from lexrag.types import Retrieved


def _ret(cid: int, doc_id: str, sec: str) -> Retrieved:
    return Retrieved(
        chunk_id=cid,
        score=1.0,
        doc_id=doc_id,
        act=doc_id,
        section_no=sec,
        text="x",
        header="h",
    )


def test_metrics_empty_retrieved():
    gold = [{"doc_id": "a", "section_no": "1"}]
    assert recall_at_k_any([], gold, 5) == 0.0
    assert recall_at_k_all([], gold, 5) == 0.0
    assert mrr([], gold) == 0.0
    assert ndcg_at_10([], gold) == 0.0


def test_metrics_single_hit_rank_1():
    gold = [{"doc_id": "a", "section_no": "1"}]
    ret = [_ret(1, "a", "1"), _ret(2, "b", "2")]
    assert recall_at_k_any(ret, gold, 5) == 1.0
    assert recall_at_k_all(ret, gold, 5) == 1.0
    assert mrr(ret, gold) == 1.0
    assert ndcg_at_10(ret, gold) == pytest.approx(1.0)


def test_metrics_deduplicates_repeated_sections_before_scoring():
    # Repeated ('b', '2') chunks at ranks 1, 2, 3 should collapse to rank 1,
    # making ('a', '1') rank 2 instead of rank 4!
    gold = [{"doc_id": "a", "section_no": "1"}]
    ret = [_ret(1, "b", "2"), _ret(2, "b", "2"), _ret(3, "b", "2"), _ret(4, "a", "1")]
    assert mrr(ret, gold) == pytest.approx(0.5)
    assert recall_at_k_any(ret, gold, 2) == 1.0
    assert ndcg_at_10(ret, gold) == pytest.approx(1.0 / math.log2(3))


def test_metrics_multi_gold_partial_and_cutoff():
    gold = [{"doc_id": "a", "section_no": "1"}, {"doc_id": "a", "section_no": "2"}]
    ret = [_ret(1, "x", "9"), _ret(2, "a", "2"), _ret(3, "y", "8"), _ret(4, "a", "1")]
    assert recall_at_k_any(ret, gold, 2) == 1.0
    assert recall_at_k_all(ret, gold, 2) == pytest.approx(0.5)
    assert recall_at_k_all(ret, gold, 4) == pytest.approx(1.0)
    assert mrr(ret, gold) == pytest.approx(0.5)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_10(ret, gold) == pytest.approx(dcg / idcg)


def test_metrics_duplicate_gold_does_not_inflate_dcg():
    gold = [{"doc_id": "a", "section_no": "1"}]
    ret = [_ret(1, "a", "1"), _ret(2, "a", "1")]
    assert ndcg_at_10(ret, gold) == pytest.approx(1.0)


def test_metrics_no_hit():
    gold = [{"doc_id": "a", "section_no": "1"}]
    ret = [_ret(1, "b", "2"), _ret(2, "c", "3")]
    assert recall_at_k_any(ret, gold, 5) == 0.0
    assert recall_at_k_all(ret, gold, 5) == 0.0
    assert mrr(ret, gold) == 0.0
    assert ndcg_at_10(ret, gold) == 0.0
