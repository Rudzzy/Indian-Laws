from lexrag.ingest.parse import clean_pages, parse_pages_to_sections


def test_clean_pages_removes_repeated_headers_and_fixes_hyphens():
    pages = [
        "THE ACT 2005\n1. Short title.—This is a hy-\nphenated word.\nPage 1",
        "THE ACT 2005\n2. Definitions.—In this Act.\nPage 2",
        "THE ACT 2005\n3. Application.—Applies to all.\nPage 3",
    ]
    cleaned = clean_pages(pages)
    assert "THE ACT 2005" not in cleaned[0]
    assert "hyphenated" in cleaned[0]


def test_parse_pages_to_sections_basic():
    pages = [
        "ARRANGEMENT OF SECTIONS\n1. Short title.\n2. Definitions.\nBE it enacted by Parliament\nCHAPTER I\nPreliminary\n1. Short title.—(1) This Act may be called...\n2. Definitions.—In this Act, unless the context otherwise requires—\n(a) 'Board' means...",
        "CHAPTER II\nPowers\n2A. Special power.—The Board may...\n3. Penalties.—Whoever contravenes...",
    ]
    secs = parse_pages_to_sections("sample_act", "Sample Act, 2020", pages)
    assert [s.section_no for s in secs] == ["1", "2", "2A", "3"]
    assert secs[0].chapter == "CHAPTER I"
    assert secs[2].chapter == "CHAPTER II"
    assert "(a) 'Board' means" in secs[1].text
    assert all(s.text.strip() for s in secs)
