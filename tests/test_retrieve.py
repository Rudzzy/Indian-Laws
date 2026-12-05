import pytest
from rank_bm25 import BM25Okapi

from lexrag.retrieve import bm25 as bm25_mod
from lexrag.retrieve import hybrid as hybrid_mod
from lexrag.retrieve.bm25 import tokenize_bm25
from lexrag.retrieve.hybrid import hybrid_search, retrieve, rrf
from lexrag.types import Config, Retrieved


def _ret(cid: int, doc_id: str = "act", sec: str = "1", score: float = 1.0) -> Retrieved:
    return Retrieved(
        chunk_id=cid,
        score=score,
        doc_id=doc_id,
        act=f"Act {doc_id}",
        section_no=sec,
        text=f"Text {cid}",
        header=f"Act {doc_id} > Section {sec}",
    )


def test_rrf_toy_example_hand_computed():
    # List 1: [chunk 1 (rank 1), chunk 2 (rank 2), chunk 3 (rank 3)]
    # List 2: [chunk 2 (rank 1), chunk 4 (rank 2), chunk 1 (rank 3)]
    # With k = 60:
    #   chunk 1: 1/61 + 1/63
    #   chunk 2: 1/62 + 1/61  (highest!)
    #   chunk 3: 1/63
    #   chunk 4: 1/62
    l1 = [_ret(1), _ret(2), _ret(3)]
    l2 = [_ret(2), _ret(4), _ret(1)]
    fused = rrf([l1, l2], k=60)
    assert [r.chunk_id for r in fused] == [2, 1, 4, 3]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61 + 1 / 63)
    assert fused[2].score == pytest.approx(1 / 62)
    assert fused[3].score == pytest.approx(1 / 63)


def test_tokenize_bm25_removes_stopwords():
    tokens = tokenize_bm25("What is the time limit for furnishing information under Section 7?")
    assert "what" not in tokens
    assert "the" not in tokens
    assert "time" in tokens
    assert "limit" in tokens
    assert "furnishing" in tokens


def test_five_queries_bm25_and_modes(monkeypatch):
    docs = [
        {"chunk_id": 1, "doc_id": "rti_2005", "act": "RTI", "section_no": "7",
         "text": "Public Information Officer shall provide information within thirty days.", "header": "RTI > Section 7"},
        {"chunk_id": 2, "doc_id": "dpdp_2023", "act": "DPDP", "section_no": "6",
         "text": "Consent given by the Data Principal shall be free, specific, informed and unconditional.", "header": "DPDP > Section 6"},
        {"chunk_id": 3, "doc_id": "ni_1881", "act": "NI", "section_no": "138",
         "text": "Dishonour of cheque for insufficiency of funds in the account is punishable.", "header": "NI > Section 138"},
        {"chunk_id": 4, "doc_id": "rte_2009", "act": "RTE", "section_no": "3",
         "text": "Every child of the age of six to fourteen years shall have a right to free elementary education.", "header": "RTE > Section 3"},
        {"chunk_id": 5, "doc_id": "pocso_2012", "act": "POCSO", "section_no": "2",
         "text": "Child means any person below the age of eighteen years.", "header": "POCSO > Section 2"},
    ]
    bm25_idx = BM25Okapi([tokenize_bm25(d["text"]) for d in docs])
    monkeypatch.setattr(bm25_mod, "_load_or_build_bm25", lambda strat, hdr: (bm25_idx, docs))

    # Mock dense_search to return exact keyword/semantic match for the 5 test queries
    def fake_dense(q, cfg, n):
        hits = bm25_mod.bm25_search(q, cfg, n)
        return hits

    monkeypatch.setattr(hybrid_mod, "dense_search", fake_dense)

    queries = [
        ("thirty days provide information", "rti_2005", "7"),
        ("free specific informed consent data principal", "dpdp_2023", "6"),
        ("dishonour of cheque insufficiency of funds", "ni_1881", "138"),
        ("free elementary education six to fourteen years", "rte_2009", "3"),
        ("child below age of eighteen years", "pocso_2012", "2"),
    ]
    for mode in ("dense", "bm25", "hybrid"):
        cfg = Config(retrieval=mode, k=2)
        for q, exp_doc, exp_sec in queries:
            res = retrieve(q, cfg)
            assert len(res) == 2
            assert (res[0].doc_id, res[0].section_no) == (exp_doc, exp_sec)
