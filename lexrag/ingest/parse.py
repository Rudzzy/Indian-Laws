import argparse
import csv
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import pymupdf

from lexrag.config import DATA_DIR, DOCS_DIR, PROCESSED_DIR, RAW_DIR
from lexrag.ingest.overrides import OVERRIDES
from lexrag.types import Section

logger = logging.getLogger(__name__)

MANIFEST_PATH = DATA_DIR / "manifest.csv"
CHAPTER_RE = re.compile(r"^(?:\d+\s*\[)*CHAPTER\s*[IVXLC0-9]+(?:\s*[-—:.]?\s*.*)?$")
SECTION_RE = re.compile(r"^\s*((?:\d+\s*\[)+)?(\d+[A-Z]{0,2})\.\s*((?:\d+\[)?[^\d\s.].+)$")
ARRANGEMENT_RE = re.compile(r"^(?:ARRANGEMENT|ARRENGMENT)\s+OF\s+SECTIONS$|^CONTENTS$", re.IGNORECASE)
BODY_START_RE = re.compile(
    r"^(?:BE\s+it\s+enacted|It\s+is\s+hereby\s+enacted|An\s+Act\s+to\s+)",
    re.IGNORECASE,
)
REAL_SEC1_RE = re.compile(
    r"^\s*(?:\d+\[)*1\.\s+.*(?:Short\s+title|This\s+Act\s+may\s+be\s+called).*(?:[—–]|\.-|\(1\)|This\s+Act)",
    re.IGNORECASE,
)
END_OF_SECTIONS_RE = re.compile(
    r"^(?:\d+\[)*(?:THE\s+)?(?:FIRST|SECOND|THIRD|FOURTH|FIFTH)?\s*SCHEDULE(?:\s*[.—\-\]]|$)"
    r"|^STATEMENT\s+OF\s+OBJECTS\s+AND\s+REASONS",
)

FOOTNOTE_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:\*?\d+\.|\*+)\s*(?:Subs\.|Ins\.|Omitted|Rep\.|Repealed|Amended|Added|"
    r"The\s+(?:words|word|brackets|figures|letters|expression|Act|Chapters)|Clause|Cl\.|"
    r"Sub-clause|Sub-section|Section|Proviso|Explanation|For\s+[\"“]|w\.e\.f\.|See\s+|Vide\s+|"
    r"S\.\s+\d+|Ss\.\s+|Now\s+|Cf\.|As\s+to\s+|In\s+s\.|appointed\s+to\s+prepare|"
    r"\[?(?:Subs|Ins|Omitted|Rep)\b|\d{1,2}(?:st|nd|rd|th)\s+(?:day\s+of\s+)?[A-Z][a-z]+,?\s+\d{4})"
    r"|\*+\.\s*(?:Vide|The|Subs|Ins|Omitted|Rep|See|\d+\.)"
    r")",
    re.IGNORECASE,
)
ASTERISK_LINE_RE = re.compile(r"^\s*(?:\d+\s*)?(?:\*\s*)+$")
SUBHEADING_RE = re.compile(r"^[A-Z]\s*\.[—–-]\s*[A-Z][A-Z0-9\s,()'’—–-]+$")
ITALIC_HEADING_PREFIX = "__ITALIC_HEADING__:"
ITALIC_SKIP_RE = re.compile(
    r"^(?:Illustration|Explanation|Exception|State\s+Amendment|Provided|Note\b|\[)",
    re.IGNORECASE,
)


def strip_omission_asterisks(text: str) -> str:
    """Remove inline omission markers like '***' and stray '*' attached to words."""
    lines: list[str] = []
    for ln in text.splitlines():
        ln = re.sub(r"\s*\*{2,}", "", ln)
        ln = re.sub(r"(?<!\S)\*(?=[A-Za-z])", "", ln)
        ln = re.sub(r"(?<=[A-Za-z.,;])\*(?!\S)", "", ln)
        ln = re.sub(r"\s+([.,;:])", r"\1", ln)
        ln = re.sub(r" {2,}", " ", ln).strip()
        if ln:
            lines.append(ln)
    return "\n".join(lines)

MAX_SECTION_CHARS = 20_000
MIN_SECTION_CHARS = 30
REPEALED_PLACEHOLDER_RE = re.compile(
    r"^\s*(?:\[[^\]]{1,250}\]\.?\s*[-—–.]*\s*)?"
    r"(?:\[?(?:Repealed|Omitted)\.?(?:\]|\.?$)|(?:Rep\.|Repealed|Omitted)\s+by\b)",
    re.IGNORECASE,
)
STATE_AMENDMENT_START_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"STATE\s+AMENDMENT[S]?\b"
    r"|\[Vide\s+[A-Za-z\s]+Act\s+\d+\s+of\s+\d{4}[^\]]*\]"
    r"|[A-Z][A-Za-z\s&]{2,40}\n\s*Amendment\s+of\s+section\b"
    r")",
    re.IGNORECASE,
)


def _split_state_amendments(text: str) -> tuple[str, list[str]]:
    """Split trailing state-amendment blocks from central statutory text."""
    m = STATE_AMENDMENT_START_RE.search(text)
    if not m:
        return text, []
    central = text[: m.start()].strip()
    sa_block = text[m.start() :].strip()
    return central, ([sa_block] if sa_block else [])


def _load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return {row["doc_id"].strip(): row for row in csv.DictReader(f)}


def _detect_body_font_size(doc: pymupdf.Document) -> float:
    """Return dominant body font size (points) across the first 15 pages."""
    sizes: Counter[float] = Counter()
    for page in doc[: min(15, len(doc))]:
        for b in page.get_text("dict").get("blocks", []):
            for ln in b.get("lines", []):
                for sp in ln.get("spans", []):
                    t = sp.get("text", "").strip()
                    if t:
                        sizes[round(float(sp["size"]), 1)] += len(t)
    return sizes.most_common(1)[0][0] if sizes else 11.0


def strip_amendment_markers(
    text: str,
    initial_open: int = 0,
) -> tuple[str, int, int]:
    """Strip inline amendment markers ('N[') and matching ']', returning (cleaned, stripped_count, remaining_open)."""
    out: list[str] = []
    stack: list[bool] = [True] * initial_open
    count = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i].isdigit() and (i == 0 or not text[i - 1].isalnum()):
            j = i
            while j < n and text[j].isdigit():
                j += 1
            if j < n and text[j] == "[":
                stack.append(True)
                count += 1
                i = j + 1
                continue
        ch = text[i]
        if ch == "[":
            stack.append(False)
            out.append(ch)
        elif ch == "]":
            if stack and stack.pop():
                pass
            else:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    remaining_open = sum(1 for flag in stack if flag)
    return "".join(out), count, remaining_open


def extract_pages_and_footnotes(
    pdf_path: Path,
    stats_out: Optional[dict[str, int]] = None,
) -> tuple[list[str], list[list[str]]]:
    """Extract body text per page, removing page numbers and separating footnote blocks."""
    pages: list[str] = []
    page_footnotes: list[list[str]] = []
    ocr_warned = False
    page_numbers_removed = 0

    with pymupdf.open(pdf_path) as doc:
        body_size = _detect_body_font_size(doc)
        footnote_max_size = body_size - 1.5
        super_max_size = body_size - 2.5

        for page in doc:
            raw_plain = page.get_text("text") or ""
            if len(raw_plain.strip()) < 50:
                try:
                    import io
                    import pytesseract
                    from PIL import Image

                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_txt = pytesseract.image_to_string(img)
                    if len(ocr_txt.strip()) > len(raw_plain.strip()):
                        pages.append(ocr_txt)
                        page_footnotes.append([])
                        continue
                except Exception as exc:
                    if not ocr_warned:
                        logger.warning(
                            "OCR fallback unavailable/failed on %s (page %s+): %s",
                            pdf_path.name,
                            page.number + 1,
                            exc,
                        )
                        ocr_warned = True
                    pages.append(raw_plain)
                    page_footnotes.append([])
                    continue

            h = float(page.rect.height) or 1.0
            # Detect optional horizontal separator rule above bottom footnote block
            sep_ys = [
                float(d["rect"].y0) / h
                for d in page.get_drawings()
                if d["rect"].width > 40 and d["rect"].height < 5 and 0.45 <= (float(d["rect"].y0) / h) <= 0.92
            ]
            sep_y = max(sep_ys) if sep_ys else None

            body_lines: list[str] = []
            fn_lines: list[str] = []
            in_footnote_block = False

            for b in page.get_text("dict").get("blocks", []):
                for ln in b.get("lines", []):
                    spans = ln.get("spans", [])
                    if not spans:
                        continue
                    y0_rel = float(ln["bbox"][1]) / h

                    line_sizes: Counter[float] = Counter()
                    for sp in spans:
                        t = sp.get("text", "").strip()
                        sz = round(float(sp["size"]), 1)
                        if t and sz > super_max_size:
                            line_sizes[sz] += len(t)
                    dom_size = line_sizes.most_common(1)[0][0] if line_sizes else body_size

                    parts: list[str] = []
                    for idx, sp in enumerate(spans):
                        sp_txt = sp.get("text", "")
                        sp_sz = round(float(sp["size"]), 1)
                        stripped = sp_txt.strip()
                        if sp_sz <= super_max_size and stripped and (stripped.isdigit() or stripped == "*"):
                            next_txt = spans[idx + 1].get("text", "") if idx + 1 < len(spans) else ""
                            if not next_txt.lstrip().startswith("["):
                                continue
                        parts.append(sp_txt)

                    line_str = "".join(parts).strip()
                    if not line_str:
                        continue

                    # Remove standalone page numbers in top/bottom margins
                    if line_str.isdigit() and (y0_rel >= 0.91 or y0_rel <= 0.08):
                        page_numbers_removed += 1
                        continue

                    # Remove IndiaCode watermark
                    if line_str == "IndiaCode" and 0.25 <= y0_rel <= 0.65:
                        continue

                    # Footnote state machine: either below a horizontal separator rule at footnote size,
                    # or matching numbered/starred footnote start at footnote size.
                    is_fn_size = dom_size <= footnote_max_size
                    below_sep = sep_y is not None and y0_rel > sep_y and is_fn_size
                    starts_fn = below_sep or (
                        bool(FOOTNOTE_START_RE.match(line_str))
                        and (
                            is_fn_size
                            or (
                                y0_rel >= 0.70
                                and bool(
                                    re.match(
                                        r"^\s*(?:\*?\d+\.|\*+)\s*(?:Subs\.|Ins\.|Omitted|Rep\.)",
                                        line_str,
                                        re.IGNORECASE,
                                    )
                                )
                            )
                        )
                    )

                    if starts_fn:
                        in_footnote_block = True
                        fn_lines.append(line_str)
                    elif in_footnote_block:
                        if is_fn_size and not CHAPTER_RE.match(line_str) and not line_str.lower().startswith("illustration"):
                            fn_lines.append(line_str)
                        else:
                            in_footnote_block = False
                            body_lines.append(line_str)
                    else:
                        # Mark standalone italic non-sentence headings so parse_pages_to_sections
                        # can strip them when immediately preceding a new section.
                        non_empty_spans = [sp for sp in spans if sp.get("text", "").strip()]
                        all_italic = bool(non_empty_spans) and all(bool(sp.get("flags", 0) & 2) for sp in non_empty_spans)
                        if (
                            all_italic
                            and len(line_str) <= 100
                            and line_str[-1] not in ".;:,—–-)"
                            and not ITALIC_SKIP_RE.match(line_str)
                            and not CHAPTER_RE.match(line_str)
                            and not SECTION_RE.match(line_str)
                        ):
                            body_lines.append(f"{ITALIC_HEADING_PREFIX}{line_str}")
                        else:
                            body_lines.append(line_str)

            pages.append("\n".join(body_lines))
            page_footnotes.append(fn_lines)

    if stats_out is not None:
        stats_out["page_numbers_removed"] = page_numbers_removed
    return pages, page_footnotes


def extract_pages(pdf_path: Path) -> list[str]:
    """Extract cleaned body text per page (without footnotes)."""
    pages, _ = extract_pages_and_footnotes(pdf_path)
    return pages


def clean_pages(pages: list[str]) -> list[str]:
    """Remove lines repeating on > 40% of pages and fix hyphenated line breaks."""
    if not pages:
        return []
    line_page_counts: Counter[str] = Counter()
    for p in pages:
        unique_lines = {ln.strip() for ln in p.splitlines() if ln.strip()}
        for ln in unique_lines:
            line_page_counts[ln] += 1

    threshold = max(2, int(len(pages) * 0.40) + 1) if len(pages) > 2 else len(pages) + 1
    repeated = {ln for ln, cnt in line_page_counts.items() if cnt >= threshold}

    cleaned: list[str] = []
    for p in pages:
        kept = [ln for ln in p.splitlines() if ln.strip() not in repeated]
        joined = "\n".join(kept)
        joined = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", joined)
        cleaned.append(joined)
    return cleaned


def _parse_section_key(sec_no: str) -> tuple[int, str]:
    m = re.match(r"^(\d+)([A-Z]{0,2})$", sec_no)
    if not m:
        return (0, "")
    return (int(m.group(1)), m.group(2))


def _is_valid_next_section(
    cand: str,
    last_base: int,
    seen: set[str],
    allow_start_at_one: bool,
) -> bool:
    if cand in seen:
        return False
    base, suffix = _parse_section_key(cand)
    if base == 0:
        return False
    if last_base == 0:
        return base == 1 if allow_start_at_one else base <= 5
    if base < last_base:
        return False
    if base == last_base and suffix == "":
        return False
    if base - last_base > 25:
        return False
    return True


def _is_repealed_section(text: str) -> bool:
    return bool(REPEALED_PLACEHOLDER_RE.match(text.strip()))


def parse_pages_to_sections(
    doc_id: str,
    act_title: str,
    pages: list[str],
    page_footnotes: Optional[list[list[str]]] = None,
    stats_out: Optional[dict[str, int]] = None,
) -> list[Section]:
    """Parse cleaned page texts into Section objects."""
    override = OVERRIDES.get(doc_id)
    sec_re = re.compile(override.section_pattern) if (override and override.section_pattern) else SECTION_RE
    arr_end_re = (
        re.compile(override.arrangement_end_pattern, re.IGNORECASE)
        if (override and override.arrangement_end_pattern)
        else BODY_START_RE
    )
    stop_at_schedule = override.stop_at_schedule if override else True

    cleaned = clean_pages(pages)
    sections: list[Section] = []
    seen_nos: set[str] = set()
    last_base = 0
    current_chapter: Optional[str] = None
    expect_chapter_title = False
    in_arrangement = False
    markers_stripped_total = 0
    open_amendment_depth = 0

    cur_no: Optional[str] = None
    cur_title: Optional[str] = None
    cur_chapter: Optional[str] = None
    cur_open_markers: str = ""
    cur_lines: list[str] = []
    cur_page_start = 1
    cur_page_end = 1

    headings_stripped_total = 0

    def _flush() -> None:
        nonlocal cur_no, cur_title, cur_chapter, cur_open_markers, cur_lines
        nonlocal cur_page_start, cur_page_end, markers_stripped_total, open_amendment_depth, headings_stripped_total
        if cur_no is not None:
            # Strip any trailing standalone italic sub-heading lines right before next section/chapter
            while cur_lines and cur_lines[-1].startswith(ITALIC_HEADING_PREFIX):
                cur_lines.pop()
                headings_stripped_total += 1
            clean_lines = [
                ln[len(ITALIC_HEADING_PREFIX) :] if ln.startswith(ITALIC_HEADING_PREFIX) else ln
                for ln in cur_lines
            ]
            raw_body = "\n".join(clean_lines).strip()
            if not raw_body:
                raw_body = cur_title or ""
            if cur_open_markers:
                raw_body = cur_open_markers + raw_body
            body, stripped_cnt, open_amendment_depth = strip_amendment_markers(
                raw_body,
                initial_open=open_amendment_depth,
            )
            markers_stripped_total += stripped_cnt
            body, state_amends = _split_state_amendments(body)
            body = strip_omission_asterisks(body)
            clean_title = strip_amendment_markers(cur_title)[0] if cur_title else None

            fns: list[str] = []
            if page_footnotes:
                for pno in range(cur_page_start, cur_page_end + 1):
                    if 1 <= pno <= len(page_footnotes):
                        fns.extend(page_footnotes[pno - 1])

            sections.append(
                Section(
                    doc_id=doc_id,
                    act=act_title,
                    chapter=cur_chapter,
                    section_no=cur_no,
                    section_title=clean_title,
                    text=body,
                    page_start=cur_page_start,
                    page_end=cur_page_end,
                    is_repealed=_is_repealed_section(body),
                    footnotes=fns,
                    state_amendments=state_amends,
                )
            )
        cur_no = None
        cur_title = None
        cur_open_markers = ""
        cur_lines = []

    for page_idx, page_text in enumerate(cleaned, start=1):
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            if ARRANGEMENT_RE.match(line) and last_base == 0:
                in_arrangement = True
                continue

            if in_arrangement:
                if arr_end_re.match(line):
                    in_arrangement = False
                    continue
                if REAL_SEC1_RE.match(line):
                    in_arrangement = False
                else:
                    continue

            if stop_at_schedule and last_base > 0 and END_OF_SECTIONS_RE.match(line):
                _flush()
                if stats_out is not None:
                    stats_out["markers_stripped"] = markers_stripped_total
                    stats_out["headings_stripped"] = headings_stripped_total
                return sections

            plain_line = line[len(ITALIC_HEADING_PREFIX) :] if line.startswith(ITALIC_HEADING_PREFIX) else line
            if ASTERISK_LINE_RE.match(plain_line) or SUBHEADING_RE.match(plain_line):
                headings_stripped_total += 1
                continue

            if CHAPTER_RE.match(plain_line):
                ch_clean, ch_cnt, open_amendment_depth = strip_amendment_markers(
                    re.sub(r"\s+", " ", plain_line),
                    initial_open=open_amendment_depth,
                )
                markers_stripped_total += ch_cnt
                current_chapter = ch_clean
                expect_chapter_title = True
                headings_stripped_total += 1
                continue

            if expect_chapter_title:
                expect_chapter_title = False
                if (
                    not sec_re.match(plain_line)
                    and len(plain_line) <= 120
                    and any(c.isalpha() for c in plain_line)
                    and plain_line == plain_line.upper()
                ):
                    title_clean, t_cnt, open_amendment_depth = strip_amendment_markers(
                        re.sub(r"\s+", " ", plain_line),
                        initial_open=open_amendment_depth,
                    )
                    markers_stripped_total += t_cnt
                    current_chapter = f"{current_chapter}: {title_clean}"
                    headings_stripped_total += 1
                    continue

            m = sec_re.match(line)
            if m:
                open_markers = re.sub(r"\s+", "", m.group(1) or "")
                cand_no = m.group(2)
                rest = m.group(3).strip()
                if last_base == 0 and cand_no == "1" and not REAL_SEC1_RE.match(line):
                    continue
                if _is_valid_next_section(
                    cand_no,
                    last_base=last_base,
                    seen=seen_nos,
                    allow_start_at_one=(last_base == 0),
                ):
                    _flush()
                    seen_nos.add(cand_no)
                    last_base, _ = _parse_section_key(cand_no)
                    cur_no = cand_no
                    cur_open_markers = open_markers
                    title_split = re.split(r"\s*[.—–-]{1,2}\s*(?=\(\d+\)|[A-Z])", rest, maxsplit=1)
                    if len(title_split) == 2 and len(title_split[0]) <= 150:
                        cur_title = title_split[0].strip(" .—–-")
                        cur_lines = [rest]
                    else:
                        cur_title = rest[:120].strip()
                        cur_lines = [rest]
                    cur_chapter = current_chapter
                    cur_page_start = page_idx
                    cur_page_end = page_idx
                    continue

            if cur_no is not None:
                cur_lines.append(line)
                cur_page_end = page_idx

    _flush()
    if stats_out is not None:
        stats_out["markers_stripped"] = markers_stripped_total
        stats_out["headings_stripped"] = headings_stripped_total
    return sections


def parse_act(doc_id: str, stats_out: Optional[dict[str, int]] = None) -> list[Section]:
    """Parse a single Act PDF from data/raw/<doc_id>.pdf into Section objects."""
    manifest = _load_manifest()
    if doc_id not in manifest:
        raise KeyError(f"Unknown doc_id: {doc_id}")
    row = manifest[doc_id]
    pdf_path = RAW_DIR / f"{doc_id}.{row.get('format') or 'pdf'}"
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")
    pages, page_footnotes = extract_pages_and_footnotes(pdf_path, stats_out=stats_out)
    return parse_pages_to_sections(
        doc_id=doc_id,
        act_title=row["title"],
        pages=pages,
        page_footnotes=page_footnotes,
        stats_out=stats_out,
    )


def _find_gaps(section_nos: list[str]) -> list[str]:
    bases = sorted({_parse_section_key(s)[0] for s in section_nos})
    if not bases:
        return []
    gaps = []
    for a, b in zip(bases, bases[1:]):
        if b - a > 1:
            if b - a == 2:
                gaps.append(str(a + 1))
            else:
                gaps.append(f"{a + 1}-{b - 1}")
    return gaps


def parse_all() -> tuple[list[Section], str]:
    """Parse all Acts in manifest, write sections.jsonl and docs/parse_report.md."""
    manifest = _load_manifest()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    all_sections: list[Section] = []
    report_lines = [
        "# Parse Report",
        "",
        "| doc_id | expected | found | diff | repealed | markers_stripped | pagenums_removed | headings_stripped | >20k | <30 (non-rep) | status | gaps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    detail_lines: list[str] = ["", "## Per-Act Details", ""]

    for doc_id, row in manifest.items():
        expected = int(row["expected_sections"])
        stats: dict[str, int] = {}
        secs = parse_act(doc_id, stats_out=stats)
        all_sections.extend(secs)

        found = len(secs)
        diff = found - expected
        pct = abs(diff) / expected if expected else 0.0
        repealed_cnt = sum(1 for s in secs if s.is_repealed)
        markers_stripped = stats.get("markers_stripped", 0)
        pagenums_removed = stats.get("page_numbers_removed", 0)
        headings_stripped = stats.get("headings_stripped", 0)
        empty_cnt = sum(1 for s in secs if not s.text.strip())
        dup_cnt = len(secs) - len({s.section_no for s in secs})
        oversize = [s for s in secs if len(s.text) > MAX_SECTION_CHARS]
        undersize_non_rep = [s for s in secs if len(s.text) < MIN_SECTION_CHARS and not s.is_repealed]

        ok = (
            pct <= 0.05
            and empty_cnt == 0
            and dup_cnt == 0
            and len(oversize) == 0
            and len(undersize_non_rep) == 0
        )
        status = "OK" if ok else "FLAG"
        gaps = _find_gaps([s.section_no for s in secs])
        gap_str = ", ".join(gaps[:10]) + ("..." if len(gaps) > 10 else "") if gaps else "none"

        report_lines.append(
            f"| `{doc_id}` | {expected} | {found} | {diff:+d} ({pct:.1%}) | "
            f"{repealed_cnt} | {markers_stripped} | {pagenums_removed} | {headings_stripped} | "
            f"{len(oversize)} | {len(undersize_non_rep)} | {status} | {gap_str} |"
        )

        active_secs = [s for s in secs if not s.is_repealed]
        sorted_by_len = sorted(active_secs or secs, key=lambda s: len(s.text))
        shortest = ", ".join(f"§{s.section_no} ({len(s.text)}c)" for s in sorted_by_len[:5])
        longest = ", ".join(f"§{s.section_no} ({len(s.text)}c)" for s in sorted_by_len[-5:][::-1])
        detail_lines.append(f"### `{doc_id}` — {row['title']}")
        detail_lines.append(
            f"- Expected: {expected}, Found: {found} (Repealed: {repealed_cnt}), "
            f"Empty: {empty_cnt}, Duplicates: {dup_cnt}, Markers stripped: {markers_stripped}, "
            f"Page numbers removed: {pagenums_removed}, >20k: {len(oversize)}, <30 (non-repealed): {len(undersize_non_rep)}"
        )
        detail_lines.append(f"- Shortest 5 (active): {shortest}")
        detail_lines.append(f"- Longest 5 (active): {longest}")
        if undersize_non_rep:
            detail_lines.append(
                "- Flagged <30c non-repealed: "
                + ", ".join(f"§{s.section_no} ({s.text!r})" for s in undersize_non_rep[:5])
            )
        if oversize:
            detail_lines.append(
                "- Flagged >20k: "
                + ", ".join(f"§{s.section_no} ({len(s.text)}c)" for s in oversize[:5])
            )
        detail_lines.append("")

    out_jsonl = PROCESSED_DIR / "sections.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for s in all_sections:
            f.write(s.model_dump_json() + "\n")

    report_text = "\n".join(report_lines + detail_lines)
    (DOCS_DIR / "parse_report.md").write_text(report_text, encoding="utf-8")
    return all_sections, report_text


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Parse Indian statute PDFs into sections")
    parser.add_argument("--all", action="store_true", help="Parse all Acts in manifest")
    parser.add_argument("--doc", type=str, help="Parse a single doc_id")
    args = parser.parse_args()

    if args.all:
        secs, report = parse_all()
        print(f"Total sections parsed: {len(secs)}")
        print(report.split("## Per-Act Details")[0])
    elif args.doc:
        secs = parse_act(args.doc)
        print(f"{args.doc}: {len(secs)} sections")
