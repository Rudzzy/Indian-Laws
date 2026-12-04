from lexrag.types import Answer, Chunk, Config, EvalItem, Retrieved, Section


def test_section_model():
    s = Section(
        doc_id="rti_2005",
        act="Right to Information Act, 2005",
        chapter="CHAPTER II",
        section_no="7A",
        section_title="Disposal of request",
        text="Subject to the proviso...",
        page_start=5,
        page_end=6,
    )
    assert s.section_no == "7A"
    assert isinstance(s.section_no, str)


def test_default_config():
    cfg = Config()
    assert cfg.chunk == "recursive"
    assert cfg.header is False
    assert cfg.embed == "bge"
    assert cfg.retrieval == "dense"
    assert cfg.rerank is False
    assert cfg.k == 5
    assert cfg.candidates == 30
    assert cfg.prompt_version == "answer_v1"


def test_answer_and_eval_item():
    cfg = Config()
    ret = Retrieved(
        chunk_id=1,
        score=0.95,
        doc_id="rti_2005",
        act="Right to Information Act, 2005",
        section_no="7",
        text="Sample text",
        header="Right to Information Act, 2005 > Section 7",
    )
    ans = Answer(
        question="What is the time limit?",
        answer="30 days [rti_2005 §7].",
        refused=False,
        citations=[{"doc_id": "rti_2005", "section_no": "7", "valid": True}],
        retrieved=[ret],
        latency_ms={"retrieve": 10.0, "rerank": 0.0, "generate": 50.0, "total": 60.0},
        tokens={"prompt": 100, "completion": 10},
        config=cfg,
    )
    assert not ans.refused

    item = EvalItem(
        id="q001",
        question="What is the time limit?",
        type="lookup",
        answerable=True,
        gold_answer="30 days.",
        gold_sections=[{"doc_id": "rti_2005", "section_no": "7"}],
    )
    assert item.answerable is True
