from eval import judge as judge_mod
from lexrag.types import Answer, Config, EvalItem, Retrieved


def _sample_pair(answerable: bool = True, refused: bool = False):
    ret = [
        Retrieved(
            chunk_id=1,
            score=0.9,
            doc_id="rti_2005",
            act="RTI",
            section_no="7",
            text="Must furnish within 30 days.",
            header="RTI > Section 7",
        )
    ]
    ans = Answer(
        question="What is the time limit?",
        answer="INSUFFICIENT_EVIDENCE Missing." if refused else "30 days [rti_2005 §7].",
        refused=refused,
        citations=[] if refused else [{"doc_id": "rti_2005", "section_no": "7", "valid": True}],
        retrieved=ret,
        latency_ms={"retrieve": 5.0, "rerank": 0.0, "generate": 10.0, "total": 15.0},
        tokens={"prompt": 50, "completion": 10},
        config=Config(),
    )
    item = EvalItem(
        id="q1",
        question="What is the time limit?",
        type="lookup" if answerable else "unanswerable",
        answerable=answerable,
        gold_answer="30 days." if answerable else "INSUFFICIENT_EVIDENCE",
        gold_sections=[{"doc_id": "rti_2005", "section_no": "7"}] if answerable else [],
    )
    return ans, item


def test_judge_valid_json_and_citation_metrics(monkeypatch):
    responses = [
        '{"claims": [{"claim": "30 days", "label": "supported"}]}',
        '{"label": "correct", "reason": "Matches gold."}',
    ]
    monkeypatch.setattr(
        judge_mod,
        "generate_text",
        lambda **kw: {"text": responses.pop(0), "prompt_tokens": 10, "completion_tokens": 5, "cache_hit": False},
    )
    ans, item = _sample_pair(answerable=True, refused=False)
    out = judge_mod.evaluate_answer(ans, item)
    assert out["faithfulness"] == 1.0
    assert out["correctness"] == 1.0
    assert out["citation_validity"] == 1.0
    assert out["citation_precision"] == 1.0
    assert out["false_refusal_rate"] == 0.0
    assert out["judge_errors"] == 0


def test_judge_retries_once_then_records_judge_error(monkeypatch):
    # First call: malformed JSON, second call (retry): valid JSON for faithfulness;
    # then two malformed JSONs for correctness -> judge_errors == 1
    responses = [
        "not json",
        '{"claims": [{"claim": "30 days", "label": "supported"}]}',
        "bad json 1",
        "bad json 2",
    ]
    monkeypatch.setattr(
        judge_mod,
        "generate_text",
        lambda **kw: {"text": responses.pop(0), "prompt_tokens": 10, "completion_tokens": 5, "cache_hit": False},
    )
    ans, item = _sample_pair(answerable=True, refused=False)
    out = judge_mod.evaluate_answer(ans, item)
    assert out["faithfulness"] == 1.0
    assert out["correctness"] is None
    assert out["judge_errors"] == 1


def test_judge_refusal_metrics_without_llm_calls(monkeypatch):
    monkeypatch.setattr(
        judge_mod,
        "generate_text",
        lambda **kw: (_ for _ in ()).throw(AssertionError("LLM should not be called on refusals")),
    )
    ans_u, item_u = _sample_pair(answerable=False, refused=True)
    out_u = judge_mod.evaluate_answer(ans_u, item_u)
    assert out_u["refusal_accuracy"] == 1.0
    assert out_u["api_calls"] == 0

    ans_a, item_a = _sample_pair(answerable=True, refused=True)
    out_a = judge_mod.evaluate_answer(ans_a, item_a)
    assert out_a["false_refusal_rate"] == 1.0
    assert out_a["correctness"] == 0.0
    assert out_a["api_calls"] == 0


def test_judge_api_error_counts_as_judge_error(monkeypatch):
    monkeypatch.setattr(
        judge_mod,
        "generate_text",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("503 UNAVAILABLE")),
    )
    ans, item = _sample_pair(answerable=True, refused=False)
    out = judge_mod.evaluate_answer(ans, item)
    assert out["faithfulness"] is None
    assert out["correctness"] is None
    assert out["judge_errors"] == 2
