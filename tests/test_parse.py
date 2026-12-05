import pymupdf

from lexrag.ingest.parse import (
    clean_pages,
    extract_pages_and_footnotes,
    parse_pages_to_sections,
    strip_amendment_markers,
)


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
    text, cnt, rem = strip_amendment_markers("3[(1)] Subject to 1[clause [a] of section 2].")
    assert cnt == 2
    assert rem == 0
    assert text == "(1) Subject to clause [a] of section 2."


def test_strip_amendment_markers_carries_across_sections():
    pages = [
        "1. Short title.—(1) This Act...\n1[2. First inserted.—Text A\n3. Second inserted.—Text B.]",
    ]
    secs = parse_pages_to_sections("sample_act", "Sample Act", pages)
    assert [s.section_no for s in secs] == ["1", "2", "3"]
    assert "]" not in secs[2].text


def test_extract_keeps_small_font_illustrations_and_removes_footnotes_and_pagenums(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Body text (11pt)
    page.insert_text((72, 100), "54. Reciprocal promise.—When a contract consists...", fontsize=11)
    # Small-font illustration (9pt) in lower half - MUST stay in body!
    page.insert_text((72, 500), "Illustrations", fontsize=11)
    page.insert_text((72, 520), "(a) A contracts to pay B Rs. 100 for compensation.", fontsize=9)
    # Numbered footnote (9pt) at bottom - MUST go to footnotes!
    page.insert_text((72, 740), "1. Ins. by Act 20 of 2018, s. 3 (w.e.f. 1-9-2018).", fontsize=9)
    # Page number in bottom margin - MUST be removed!
    page.insert_text((290, 800), "32", fontsize=11)
    doc.save(pdf_path)
    doc.close()

    stats = {}
    pages, fns = extract_pages_and_footnotes(pdf_path, stats_out=stats)
    assert stats["page_numbers_removed"] == 1
    assert "(a) A contracts to pay B Rs. 100 for compensation." in pages[0]
    assert "Ins. by Act 20 of 2018" not in pages[0]
    assert "32" not in pages[0].splitlines()
    assert fns[0] == ["1. Ins. by Act 20 of 2018, s. 3 (w.e.f. 1-9-2018)."]


def test_parse_pages_to_sections_strips_subheadings_and_asterisks():
    pages = [
        "1. Short title.—(1) This Act may be called...\n"
        "B.—AGGRAVATED PENETRATIVE SEXUAL ASSAULT AND PUNISHMENT THEREFOR\n"
        "1*\n*\n*\n*\n"
        "2. Definitions.—In this Act...",
    ]
    secs = parse_pages_to_sections("sample_act", "Sample Act, 2020", pages)
    assert len(secs) == 2
    assert "AGGRAVATED" not in secs[0].text
    assert "*" not in secs[0].text

def test_parse_pages_extracts_state_amendments():
    pages = [
        "1. Short title.—This Act applies to all.\n"
        "5. Revocation.—A proposal may be revoked.\n"
        "STATE AMENDMENT\n"
        "Uttar Pradesh\n"
        "Amendment of section 5 of Act (9 of 1872).—In section 5, insert Explanation.",
    ]
    secs = parse_pages_to_sections("contract_1872", "Indian Contract Act", pages)
    assert len(secs) == 2
    assert secs[1].text == "Revocation.—A proposal may be revoked."
    assert len(secs[1].state_amendments) == 1
    assert "Uttar Pradesh" in secs[1].state_amendments[0]

def test_parse_keeps_mixed_case_chapter_ref_and_strips_nospace_chapter_and_asterisks():
    pages = [
        "CHAPTER I\n1. Short title.—It extends to India *** and *different dates apply.\n"
        "2. Definitions.—“authority” means an authority under\n"
        "Chapter IV;\n"
        "CHAPTERVII\nELECTRONIC CERTIFICATES\n"
        "3. Next section.—Body text here.",
    ]
    secs = parse_pages_to_sections("sample_act", "Sample Act", pages)
    assert [s.section_no for s in secs] == ["1", "2", "3"]
    assert secs[0].text == "Short title.—It extends to India and different dates apply."
    assert "Chapter IV;" in secs[1].text
    assert "CHAPTERVII" not in secs[1].text
    assert secs[2].chapter == "CHAPTERVII: ELECTRONIC CERTIFICATES"
