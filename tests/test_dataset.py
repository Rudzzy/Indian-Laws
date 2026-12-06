from eval.dataset import validate
from lexrag.types import EvalItem, Section


def _write_jsonl(path, items):
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(it.model_dump_json() + "\n")


def test_validate_passes_and_catches_leakage(tmp_path):
    sec_p = tmp_path / "sections.jsonl"
    _write_jsonl(
        sec_p,
        [
            Section(doc_id="a", act="Act A", section_no="1", text="Active text.", page_start=1, page_end=1),
            Section(doc_id="a", act="Act A", section_no="2", text="[Repealed.]", page_start=1, page_end=1, is_repealed=True),
        ],
    )
    dev_p = tmp_path / "dev.jsonl"
    test_p = tmp_path / "test.jsonl"
    _write_jsonl(
        dev_p,
        [
            EvalItem(
                id="d1",
                question="What does section 1 say about active rules?",
                type="lookup",
                answerable=True,
                gold_answer="Active text.",
                gold_sections=[{"doc_id": "a", "section_no": "1"}],
            ),
            EvalItem(
                id="d2",
                question="Is divorce allowed?",
                type="unanswerable",
                answerable=False,
                gold_answer="INSUFFICIENT_EVIDENCE",
                gold_sections=[],
            ),
        ],
    )
    _write_jsonl(
        test_p,
        [
            EvalItem(
                id="t1",
                question="What does section 1 say about active rules?",
                type="lookup",
                answerable=True,
                gold_answer="Active text.",
                gold_sections=[{"doc_id": "a", "section_no": "1"}],
            ),
        ],
    )
    errs = validate(dev_path=dev_p, test_path=test_p, sections_path=sec_p, check_targets=False)
    assert any("Exact duplicate question" in e for e in errs)
