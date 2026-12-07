import json
import logging
from unittest.mock import patch

from fastapi.testclient import TestClient

from lexrag.api import app
from lexrag.types import Config, Retrieved, Section


def _sample_retrieved() -> list[Retrieved]:
    return [
        Retrieved(
            chunk_id=1,
            score=0.92,
            doc_id="rti_2005",
            act="The Right to Information Act, 2005",
            section_no="7",
            text="The CPIO shall provide information within thirty days.",
            header="The Right to Information Act, 2005 > Section 7",
        )
    ]


def test_health_endpoint():
    with patch("lexrag.api._check_db", return_value=True):
        client = TestClient(app)
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db"] is True
    assert body["default_config"]["chunk"] == "section"
    assert body["default_config"]["retrieval"] == "dense"
    assert body["default_config"]["rerank"] is False
    assert body["default_config"]["k"] == 5
    assert body["default_config"]["prompt_version"] == "answer_v2"


def test_acts_and_section_lookup():
    sample_acts = [{"doc_id": "rti_2005", "title": "The Right to Information Act", "short_name": "rti act", "year": 2005, "active_sections": 31}]
    sample_sec = Section(
        doc_id="rti_2005",
        act="The Right to Information Act, 2005",
        chapter="CHAPTER II",
        section_no="7",
        section_title="Disposal of request",
        text="(1) Subject to the proviso, thirty days.",
        page_start=5,
        page_end=6,
    )
    with (
        patch("lexrag.api._load_acts", return_value=sample_acts),
        patch("lexrag.api._load_sections_map", return_value={("rti_2005", "7"): sample_sec}),
    ):
        client = TestClient(app)
        acts_resp = client.get("/acts")
        assert acts_resp.status_code == 200
        assert acts_resp.json()[0]["doc_id"] == "rti_2005"

        sec_resp = client.get("/sections/rti_2005/7")
        assert sec_resp.status_code == 200
        assert sec_resp.json()["section_no"] == "7"

        missing_resp = client.get("/sections/rti_2005/999")
        assert missing_resp.status_code == 404


def test_ask_defaults_mocked_generator_and_logging(caplog):
    fake_gen = {
        "answer": "The CPIO must decide within thirty days [rti_2005 §7].",
        "refused": False,
        "partial": False,
        "citations": [{"doc_id": "rti_2005", "section_no": "7", "valid": True}],
        "prompt_tokens": 120,
        "completion_tokens": 18,
        "throttle_ms": 0.0,
    }
    captured_cfg: list[Config] = []

    def _fake_generate(question: str, retrieved: list[Retrieved], cfg: Config) -> dict:
        captured_cfg.append(cfg)
        return fake_gen

    client = TestClient(app)
    with (
        caplog.at_level(logging.INFO, logger="lexrag.api"),
        patch("lexrag.pipeline.dense_search", return_value=_sample_retrieved()) as mock_dense,
        patch("lexrag.pipeline.generate_answer", side_effect=_fake_generate),
    ):
        resp = client.post("/ask", json={"question": "What is the RTI response deadline?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["citations"][0]["doc_id"] == "rti_2005"
    assert body["tokens"]["prompt"] == 120
    assert mock_dense.called
    assert len(captured_cfg) == 1
    assert captured_cfg[0].chunk == "section"
    assert captured_cfg[0].retrieval == "dense"
    assert captured_cfg[0].rerank is False
    assert captured_cfg[0].k == 5
    assert captured_cfg[0].prompt_version == "answer_v2"

    json_logs = [json.loads(r.message) for r in caplog.records if r.message.startswith("{")]
    assert len(json_logs) == 1
    assert json_logs[0]["event"] == "ask"
    assert json_logs[0]["refused"] is False
    assert "latency" in json_logs[0]
    assert json_logs[0]["tokens"]["prompt"] == 120


def test_ask_optional_rerank_flag_and_validation_and_429():
    fake_gen = {
        "answer": "Answer [rti_2005 §7].",
        "refused": False,
        "partial": False,
        "citations": [{"doc_id": "rti_2005", "section_no": "7", "valid": True}],
        "prompt_tokens": 50,
        "completion_tokens": 10,
        "throttle_ms": 0.0,
    }
    client = TestClient(app)

    # Validation: too short (<3 chars) and too long (>500 chars)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422

    # Optional per-request rerank=True override
    cands = _sample_retrieved()
    with (
        patch("lexrag.pipeline.dense_search", return_value=cands),
        patch("lexrag.pipeline.rerank", return_value=cands) as mock_rerank,
        patch("lexrag.pipeline.generate_answer", return_value=fake_gen),
    ):
        resp = client.post("/ask", json={"question": "What is the RTI deadline?", "rerank": True})
    assert resp.status_code == 200
    assert mock_rerank.called
    assert resp.json()["config"]["rerank"] is True

    # 429-safe handling on LLM quota/rate-limit failure
    with (
        patch("lexrag.pipeline.dense_search", return_value=cands),
        patch("lexrag.pipeline.generate_answer", side_effect=RuntimeError("429 RESOURCE_EXHAUSTED PerDay")),
    ):
        err_resp = client.post("/ask", json={"question": "What is the RTI deadline?"})
    assert err_resp.status_code == 429
