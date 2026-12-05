import argparse
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable

from transformers import AutoTokenizer

from lexrag.config import (
    BGE_EMBED_MODEL,
    FIXED_CHUNK_OVERLAP,
    FIXED_CHUNK_TOKENS,
    PROCESSED_DIR,
    RECURSIVE_CHUNK_TOKENS,
)
from lexrag.types import Chunk, ChunkStrategy, Section

logger = logging.getLogger(__name__)

# BGE small-en-v1.5 has a 512-token context window; keep chunks <= 480 tokens so
# optional prepended headers still fit inside 512 tokens.
MAX_BGE_TOKENS = 480
SUBSECTION_SPLIT_RE = re.compile(r"\n(?=\(\d+\)\s|\([a-z]{1,3}\)\s)")


@lru_cache(maxsize=1)
def _get_tokenizer():
    return AutoTokenizer.from_pretrained(BGE_EMBED_MODEL)


def count_bge_tokens(text: str) -> int:
    """Count BGE tokens (without special tokens)."""
    tok = _get_tokenizer()
    return len(tok.encode(text, add_special_tokens=False))


def build_header(section: Section) -> str:
    """Format 'Act > Chapter > Section N: Title' omitting missing parts."""
    parts = [section.act]
    if section.chapter:
        parts.append(section.chapter)
    sec_label = f"Section {section.section_no}"
    if section.section_title:
        sec_label = f"{sec_label}: {section.section_title}"
    parts.append(sec_label)
    return " > ".join(parts)


def _split_by_tokens_fixed(
    text: str,
    max_tokens: int,
    overlap_frac: float,
) -> list[str]:
    tok = _get_tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return [text]
    overlap = int(max_tokens * overlap_frac)
    step = max(1, max_tokens - overlap)
    chunks: list[str] = []
    for start in range(0, len(ids), step):
        piece_ids = ids[start : start + max_tokens]
        piece = tok.decode(piece_ids, skip_special_tokens=True).strip()
        if piece:
            chunks.append(piece)
        if start + max_tokens >= len(ids):
            break
    return chunks


def _recursive_split(
    text: str,
    max_tokens: int,
    token_fn: Callable[[str], int],
    seps: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if token_fn(text) <= max_tokens:
        return [text]

    if not seps:
        # Hard token-slice fallback without overlap
        tok = _get_tokenizer()
        ids = tok.encode(text, add_special_tokens=False)
        out: list[str] = []
        for i in range(0, len(ids), max_tokens):
            piece = tok.decode(ids[i : i + max_tokens], skip_special_tokens=True).strip()
            if piece:
                out.append(piece)
        return out

    sep = seps[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_split(text, max_tokens, token_fn, seps[1:])

    out: list[str] = []
    buf = ""
    for part in parts:
        piece = part if not buf else f"{buf}{sep}{part}"
        if token_fn(piece) <= max_tokens:
            buf = piece
        else:
            if buf:
                out.append(buf.strip())
                buf = ""
            if token_fn(part) <= max_tokens:
                buf = part
            else:
                out.extend(_recursive_split(part, max_tokens, token_fn, seps[1:]))
    if buf.strip():
        out.append(buf.strip())
    return out


def _section_split(
    text: str,
    max_tokens: int,
    token_fn: Callable[[str], int],
) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if token_fn(text) <= max_tokens:
        return [text]

    parts = SUBSECTION_SPLIT_RE.split(text)
    if len(parts) == 1:
        return _recursive_split(text, max_tokens, token_fn)

    out: list[str] = []
    buf = ""
    for part in parts:
        candidate = part if not buf else f"{buf}\n{part}"
        if token_fn(candidate) <= max_tokens:
            buf = candidate
        else:
            if buf:
                out.append(buf.strip())
                buf = ""
            if token_fn(part) <= max_tokens:
                buf = part
            else:
                out.extend(_recursive_split(part, max_tokens, token_fn))
    if buf.strip():
        out.append(buf.strip())
    return out


def chunk_sections(
    sections: list[Section],
    strategy: ChunkStrategy,
    token_fn: Callable[[str], int] = count_bge_tokens,
) -> list[Chunk]:
    """Chunk non-repealed Section objects according to the given ChunkStrategy."""
    chunks: list[Chunk] = []
    for sec in sections:
        if sec.is_repealed or not sec.text.strip():
            continue
        header = build_header(sec)

        if strategy == "fixed":
            pieces = _split_by_tokens_fixed(
                sec.text,
                max_tokens=FIXED_CHUNK_TOKENS,
                overlap_frac=FIXED_CHUNK_OVERLAP,
            )
        elif strategy == "recursive":
            pieces = _recursive_split(sec.text, max_tokens=RECURSIVE_CHUNK_TOKENS, token_fn=token_fn)
        elif strategy == "section":
            pieces = _section_split(sec.text, max_tokens=MAX_BGE_TOKENS, token_fn=token_fn)
        else:
            raise ValueError(f"Unknown chunk strategy: {strategy}")

        for idx, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=0,
                    doc_id=sec.doc_id,
                    act=sec.act,
                    chapter=sec.chapter,
                    section_no=sec.section_no,
                    section_title=sec.section_title,
                    strategy=strategy,
                    chunk_index=idx,
                    text=piece,
                    header=header,
                    token_count=token_fn(piece),
                )
            )
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Chunk sections.jsonl and verify constraints")
    parser.add_argument("--sections", type=Path, default=PROCESSED_DIR / "sections.jsonl")
    args = parser.parse_args()

    secs = [Section.model_validate_json(line) for line in args.sections.open("r", encoding="utf-8")]
    for strat in ("fixed", "recursive", "section"):
        ch = chunk_sections(secs, strat)
        max_tok = max((c.token_count for c in ch), default=0)
        print(f"strategy={strat:10s} chunks={len(ch):5d} max_tokens={max_tok}")
