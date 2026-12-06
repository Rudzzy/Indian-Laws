from lexrag.generate import is_refusal, parse_citations
from lexrag.types import Retrieved


def _ret(doc_id: str, sec: str) -> Retrieved:
    return Retrieved(
        chunk_id=1,
        score=0.9,
        doc_id=doc_id,
        act=doc_id,
        section_no=sec,
        text="sample",
        header=f"{doc_id} > Section {sec}",
    )


def test_parse_citations_valid_invalid_and_malformed():
    retrieved = [_ret("rti_2005", "7"), _ret("it_2000", "66F")]
    text = (
        "Must respond in 30 days [rti_2005 §7]. "
        "Also see [it_2000 §66F] and hallucinated [rti_2005 §99]. "
        "Malformed citations [rti_2005 7], [RTI_2005 §7], [rti_2005 §] are ignored."
    )
    cites = parse_citations(text, retrieved)
    assert cites == [
        {"doc_id": "rti_2005", "section_no": "7", "valid": True},
        {"doc_id": "it_2000", "section_no": "66F", "valid": True},
        {"doc_id": "rti_2005", "section_no": "99", "valid": False},
    ]


def test_is_refusal_detection():
    assert is_refusal("INSUFFICIENT_EVIDENCE The excerpts do not cover divorce.") is True
    assert is_refusal("  INSUFFICIENT_EVIDENCE. Missing statute.") is True
    assert is_refusal("The statute states [rti_2005 §7]...") is False
    assert is_refusal("Note: INSUFFICIENT_EVIDENCE is not at the start.") is False


def test_is_partial_detection():
    from lexrag.generate import is_partial
    assert is_partial("The trial may be adjourned [bnss_2023 §324]. Not covered by the excerpts: foreign courts.") is True
    assert is_partial("INSUFFICIENT_EVIDENCE Missing.") is False
