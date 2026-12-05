from lexrag.ingest.parse import clean_pages, parse_pages_to_sections, strip_amendment_markers


def test_clean_pages_removes_repeated_headers_and_fixes_hyphens():
    pages = [
        "THE ACT 2005\n1. Short title.—This is a hy-\nphenated word.\nPage 1",
        "THE ACT 2005\n2. Definitions.—In this Act.\nPage 2",
        "THE ACT 2005\n3. Application.—Applies to all.\nPage 3",
    ]
    cleaned = clean_pages(pages)
    assert "THE ACT 2005" not in cleaned[0]
    assert "hyphenated" in cleaned[0]


def test_strip_amendment_markers_preserves_normal_brackets():
    text, cnt = strip_amendment_markers("3[(1)] Subject to 1[clause [a] of section 2].")
    assert cnt == 2
    assert text == "(1) Subject to clause [a] of section 2."


def test_parse_pages_to_sections_basic():
    pages = [
        "ARRANGEMENT OF SECTIONS\n1. Short title.\n2. Definitions.\nBE it enacted by Parliament\nCHAPTER I\nPreliminary\n1. Short title.—(1) This Act may be called...\n2. Definitions.—In this Act, unless the context otherwise requires—\n(a) 'Board' means...",
        "CHAPTER II\nPOWERS AND FUNCTIONS\n1[2A. Special power.—1[The Board] may...]\n3. [Repealed.].\n1 [4. Repeal.—The Old Act, 1990 is hereby repealed.]",
    ]
    secs = parse_pages_to_sections("sample_act", "Sample Act, 2020", pages)
    assert [s.section_no for s in secs] == ["1", "2", "2A", "3", "4"]
    assert secs[0].chapter == "CHAPTER I"
    assert secs[2].chapter == "CHAPTER II: POWERS AND FUNCTIONS"
    assert "POWERS AND FUNCTIONS" not in secs[1].text
    assert secs[2].text == "Special power.—The Board may..."
    assert secs[3].is_repealed is True
    assert secs[4].is_repealed is False
    assert secs[4].text == "Repeal.—The Old Act, 1990 is hereby repealed."
    assert all(s.text.strip() for s in secs)
