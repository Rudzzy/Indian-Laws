import logging
import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sqlalchemy import text

from lexrag.config import CACHE_DIR
from lexrag.db import get_engine
from lexrag.types import ChunkStrategy, Config, Retrieved

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+")
_BM25_CACHE: dict[tuple[ChunkStrategy, bool], tuple[BM25Okapi, list[dict]]] = {}


def tokenize_bm25(text: str) -> list[str]:
    """Lowercase, extract \\w+ tokens, and remove English stopwords."""
    return [t for t in _WORD_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def _bm25_pickle_path(strategy: ChunkStrategy, with_header: bool) -> Path:
    hdr = "on" if with_header else "off"
    return CACHE_DIR / f"bm25_{strategy}_{hdr}.pkl"


def _load_or_build_bm25(strategy: ChunkStrategy, with_header: bool) -> tuple[BM25Okapi, list[dict]]:
    key = (strategy, with_header)
    if key in _BM25_CACHE:
        return _BM25_CACHE[key]

    pkl_path = _bm25_pickle_path(strategy, with_header)
    if pkl_path.exists():
        with pkl_path.open("rb") as f:
            bm25, docs = pickle.load(f)
        _BM25_CACHE[key] = (bm25, docs)
        return bm25, docs

    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT chunk_id, doc_id, act, section_no, text, header "
                "FROM chunks WHERE strategy = :strategy ORDER BY chunk_id"
            ),
            {"strategy": strategy},
        ).fetchall()

    docs = [
        {
            "chunk_id": int(r[0]),
            "doc_id": r[1],
            "act": r[2],
            "section_no": r[3],
            "text": r[4],
            "header": r[5],
        }
        for r in rows
    ]
    corpus_tokens = [
        tokenize_bm25(f"{d['header']}\n{d['text']}" if with_header else d["text"])
        for d in docs
    ]
    bm25 = BM25Okapi(corpus_tokens)

    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with pkl_path.open("wb") as f:
        pickle.dump((bm25, docs), f)

    _BM25_CACHE[key] = (bm25, docs)
    logger.info("Built and pickled BM25 index strategy=%s header=%s docs=%d", strategy, with_header, len(docs))
    return bm25, docs


def bm25_search(q: str, cfg: Config, n: int) -> list[Retrieved]:
    """Search BM25Okapi index and return top n Retrieved items."""
    if n <= 0:
        return []
    bm25, docs = _load_or_build_bm25(cfg.chunk, cfg.header)
    if not docs:
        return []
    q_tokens = tokenize_bm25(q)
    scores = np.asarray(bm25.get_scores(q_tokens), dtype=np.float64)
    top_indices = np.argsort(scores)[::-1][:n]
    return [
        Retrieved(
            chunk_id=docs[i]["chunk_id"],
            score=float(scores[i]),
            doc_id=docs[i]["doc_id"],
            act=docs[i]["act"],
            section_no=docs[i]["section_no"],
            text=docs[i]["text"],
            header=docs[i]["header"],
        )
        for i in top_indices
    ]
