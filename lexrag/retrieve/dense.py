import json
import logging

from sqlalchemy import text

from lexrag.db import embed_table_for, get_engine
from lexrag.embed import embed_texts
from lexrag.types import Config, Retrieved

logger = logging.getLogger(__name__)


def dense_search(q: str, cfg: Config, n: int) -> list[Retrieved]:
    """Exact pgvector cosine search (index scan disabled, see comment) and return top n Retrieved items."""
    if n <= 0:
        return []
    q_vec = embed_texts([q], model=cfg.embed, is_query=True)[0]
    vec_str = json.dumps(q_vec.tolist())
    table = embed_table_for(cfg.embed)

    sql = text(
        f"""
        SELECT c.chunk_id,
               1.0 - (e.embedding <=> CAST(:qvec AS vector)) AS score,
               c.doc_id, c.act, c.section_no, c.text, c.header
        FROM {table} e
        JOIN chunks c ON c.chunk_id = e.chunk_id
        WHERE c.strategy = :strategy AND e.with_header = :with_header
        ORDER BY e.embedding <=> CAST(:qvec AS vector)
        LIMIT :limit
        """
    )
    engine = get_engine()
    with engine.connect() as conn:
        # Exact search: the HNSW index is approximate and our strategy/header filter is applied
        # after the index scan, which made results run-dependent. Corpus is small, so scan exactly.
        conn.execute(text("SET LOCAL enable_indexscan = off"))
        rows = conn.execute(
            sql,
            {
                "qvec": vec_str,
                "strategy": cfg.chunk,
                "with_header": cfg.header,
                "limit": n,
            },
        ).fetchall()

    return [
        Retrieved(
            chunk_id=int(r[0]),
            score=float(r[1]),
            doc_id=r[2],
            act=r[3],
            section_no=r[4],
            text=r[5],
            header=r[6],
        )
        for r in rows
    ]
