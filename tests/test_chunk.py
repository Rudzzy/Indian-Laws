import re

from lexrag.ingest.chunk import build_header, chunk_sections
from lexrag.types import Section


def _ws_norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _word_tok_count(s: str) -> int:
    return len(s.split())


def test_build_header_omits_missing_parts():
    s = Section(
        doc_id="rti_2005",
        act="The Right to Information Act",
        chapter=None,
        section_no="3",
        section_title=None,
        text="Right to information.",
        page_start=5,
        page_end=5,
    )
    assert build_header(s) == "The Right to Information Act > Section 3"


def test_chunk_sections_skips_repealed_and_reproduces_section_text():
    secs = [
        Section(
            doc_id="act_a",
            act="Act A",
            chapter="CHAPTER I",
            section_no="1",
            section_title="Short title",
            text="(1) " + "word " * 300 + "\n(2) " + "more " * 300,
            page_start=1,
            page_end=2,
        ),
        Section(
            doc_id="act_a",
            act="Act A",
            chapter="CHAPTER I",
            section_no="2",
            section_title="Repealed",
            text="[Repealed.].",
            page_start=2,
            page_end=2,
            is_repealed=True,
        ),
    ]
    chunks = chunk_sections(secs, "section", token_fn=_word_tok_count)
    assert len(chunks) >= 2
    assert all(c.section_no == "1" for c in chunks)
    joined = _ws_norm(" ".join(c.text for c in chunks))
    assert joined == _ws_norm(secs[0].text)


def test_recursive_chunking_respects_budget():
    secs = [
        Section(
            doc_id="act_b",
            act="Act B",
            section_no="10",
            text=" ".join(f"w{i}" for i in range(900)),
            page_start=1,
            page_end=2,
        )
    ]
    # Use a simple split-based word count for fast offline test
    chunks = chunk_sections(secs, "recursive", token_fn=_word_tok_count)
    assert len(chunks) >= 3
    assert all(c.token_count <= 400 for c in chunks)
