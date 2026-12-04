import argparse
import csv
import json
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
CHAPTER_RE = re.compile(r"^(?:\d+\[)*CHAPTER\s+[IVXLC0-9]+(?:\s*[-—:.]?\s*.*)?$", re.IGNORECASE)
SECTION_RE = re.compile(r"^\s*(?:\d+\[)*(\d+[A-Z]{0,2})\.\s*((?:\d+\[)?[^\d\s.].+)$")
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

MAX_SECTION_CHARS = 20_000
MIN_SECTION_CHARS = 30
REPEALED_RE = re.compile(r"\b(?:repealed|omitted)\b", re.IGNORECASE)


def _load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        return {row["doc_id"].strip(): row for row in csv.DictReader(f)}


def extract_pages(pdf_path: Path) -> list[str]:
    """Extract raw text per page, with OCR fallback for near-empty pages."""
    pages: list[str] = []
    ocr_warned = False
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            txt = page.get_text("text") or ""
            if len(txt.strip()) < 50:
                try:
                    import io
                    import pytesseract
                    from PIL import Image

                    pix = page.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_txt = pytesseract.image_to_string(img)
                    if len(ocr_txt.strip()) > len(txt.strip()):
                        txt = ocr_txt
                except Exception as exc:
                    if not ocr_warned:
                        logger.warning(
                            "OCR fallback unavailable/failed on %s (page %s+): %s",
                            pdf_path.name,
                            page.number + 1,
                            exc,
                        )
                        ocr_warned = True
            pages.append(txt)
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


def parse_pages_to_sections(
    doc_id: str,
    act_title: str,
    pages: list[str],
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
    in_arrangement = False

    cur_no: Optional[str] = None
    cur_title: Optional[str] = None
    cur_chapter: Optional[str] = None
    cur_lines: list[str] = []
    cur_page_start = 1
    cur_page_end = 1

    def _flush() -> None:
        nonlocal cur_no, cur_title, cur_chapter, cur_lines, cur_page_start, cur_page_end
        if cur_no is not None:
            body = "\n".join(cur_lines).strip()
            if not body:
                body = cur_title or ""
            sections.append(
                Section(
                    doc_id=doc_id,
                    act=act_title,
                    chapter=cur_chapter,
                    section_no=cur_no,
                    section_title=cur_title,
                    text=body,
                    page_start=cur_page_start,
                    page_end=cur_page_end,
                )
            )
        cur_no = None
        cur_title = None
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
                    # Fall through to parse Section 1 on this line
                else:
                    continue

            if stop_at_schedule and last_base > 0 and END_OF_SECTIONS_RE.match(line):
                _flush()
                return sections

            if CHAPTER_RE.match(line):
                current_chapter = re.sub(r"\s+", " ", line)
                continue

            m = sec_re.match(line)
            if m:
                cand_no = m.group(1)
                rest = m.group(2).strip()
                if last_base == 0 and cand_no == "1" and not REAL_SEC1_RE.match(line):
                    # Skip TOC entry for Section 1 (no body separator like — / (1) / This Act)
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
    return sections


def parse_act(doc_id: str) -> list[Section]:
    """Parse a single Act PDF from data/raw/<doc_id>.pdf into Section objects."""
    manifest = _load_manifest()
    if doc_id not in manifest:
        raise KeyError(f"Unknown doc_id: {doc_id}")
    row = manifest[doc_id]
    pdf_path = RAW_DIR / f"{doc_id}.{row.get('format') or 'pdf'}"
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")
    pages = extract_pages(pdf_path)
    return parse_pages_to_sections(doc_id=doc_id, act_title=row["title"], pages=pages)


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
        "| doc_id | expected | found | diff | >20k | <30 (non-rep) | status | gaps |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    detail_lines: list[str] = ["", "## Per-Act Details", ""]

    for doc_id, row in manifest.items():
        expected = int(row["expected_sections"])
        secs = parse_act(doc_id)
        all_sections.extend(secs)

        found = len(secs)
        diff = found - expected
        pct = abs(diff) / expected if expected else 0.0
        empty_cnt = sum(1 for s in secs if not s.text.strip())
        dup_cnt = len(secs) - len({s.section_no for s in secs})
        oversize = [s for s in secs if len(s.text) > MAX_SECTION_CHARS]
        undersize = [s for s in secs if len(s.text) < MIN_SECTION_CHARS]
        undersize_non_rep = [s for s in undersize if not REPEALED_RE.search(s.text)]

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
            f"{len(oversize)} | {len(undersize_non_rep)} | {status} | {gap_str} |"
        )

        sorted_by_len = sorted(secs, key=lambda s: len(s.text))
        shortest = ", ".join(f"§{s.section_no} ({len(s.text)}c)" for s in sorted_by_len[:5])
        longest = ", ".join(f"§{s.section_no} ({len(s.text)}c)" for s in sorted_by_len[-5:][::-1])
        detail_lines.append(f"### `{doc_id}` — {row['title']}")
        detail_lines.append(
            f"- Expected: {expected}, Found: {found}, Empty: {empty_cnt}, Duplicates: {dup_cnt}, "
            f">20k: {len(oversize)}, <30 total: {len(undersize)} (non-repealed: {len(undersize_non_rep)})"
        )
        detail_lines.append(f"- Shortest 5: {shortest}")
        detail_lines.append(f"- Longest 5: {longest}")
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
