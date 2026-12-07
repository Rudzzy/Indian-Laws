import argparse
import json
import logging
from pathlib import Path

from sqlalchemy import text

from lexrag.config import PROCESSED_DIR
from lexrag.db import embed_table_for, get_engine, init_db
from lexrag.embed import embed_texts
from lexrag.ingest.chunk import chunk_sections
from lexrag.types import Chunk, ChunkStrategy, EmbedModel, Section

logger = logging.getLogger(__name__)


def _upsert_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Insert chunks idempotently and return them with DB chunk_id populated."""
    if not chunks:
        return []
    engine = get_engine()
    insert_sql = text(
        """
        INSERT INTO chunks (
            doc_id, act, chapter, section_no, section_title,
            strategy, chunk_index, text, header, token_count
        ) VALUES (
            :doc_id, :act, :chapter, :section_no, :section_title,
            :strategy, :chunk_index, :text, :header, :token_count
        )
        ON CONFLICT (doc_id, strategy, section_no, chunk_index) DO NOTHING
        """
    )
    with engine.begin() as conn:
        conn.execute(
            insert_sql,
            [
                {
                    "doc_id": c.doc_id,
                    "act": c.act,
                    "chapter": c.chapter,
                    "section_no": c.section_no,
                    "section_title": c.section_title,
                    "strategy": c.strategy,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                    "header": c.header,
                    "token_count": c.token_count,
                }
                for c in chunks
            ],
        )
        rows = conn.execute(
            text(
                "SELECT chunk_id, doc_id, section_no, chunk_index "
                "FROM chunks WHERE strategy = :strategy"
            ),
            {"strategy": chunks[0].strategy},
        ).fetchall()

    id_map = {(r[1], r[2], r[3]): int(r[0]) for r in rows}
    return [
        c.model_copy(update={"chunk_id": id_map[(c.doc_id, c.section_no, c.chunk_index)]})
        for c in chunks
    ]


def build_index(
    strategy: ChunkStrategy,
    model: EmbedModel,
    with_header: bool,
) -> None:
    """Chunk sections, insert idempotently, and populate emb_<model> for missing rows."""
    _build_index_with_stats(strategy=strategy, model=model, with_header=with_header)


def _build_index_with_stats(
    strategy: ChunkStrategy,
    model: EmbedModel,
    with_header: bool,
    sections_path: Path = PROCESSED_DIR / "sections.jsonl",
) -> tuple[int, int]:
    init_db()
    sections = [Section.model_validate_json(l) for l in sections_path.open("r", encoding="utf-8")]
    chunks = chunk_sections(sections, strategy)
    db_chunks = _upsert_chunks(chunks)

    table = embed_table_for(model)
    engine = get_engine()

    with engine.connect() as conn:
        existing_ids = {
            int(r[0])
            for r in conn.execute(
                text(
                    f"SELECT e.chunk_id FROM {table} e "
                    "JOIN chunks c ON c.chunk_id = e.chunk_id "
                    "WHERE c.strategy = :strategy AND e.with_header = :with_header"
                ),
                {"strategy": strategy, "with_header": with_header},
            ).fetchall()
        }

    missing = [c for c in db_chunks if c.chunk_id not in existing_ids]
    if missing:
        inputs = [f"{c.header}\n{c.text}" if with_header else c.text for c in missing]
        vecs = embed_texts(inputs, model=model, is_query=False)
        insert_emb = text(
            f"INSERT INTO {table} (chunk_id, with_header, embedding) "
            "VALUES (:chunk_id, :with_header, CAST(:embedding AS vector)) "
            "ON CONFLICT (chunk_id, with_header) DO NOTHING"
        )
        with engine.begin() as conn:
            conn.execute(
                insert_emb,
                [
                    {
                        "chunk_id": c.chunk_id,
                        "with_header": with_header,
                        "embedding": json.dumps(vecs[i].tolist()),
                    }
                    for i, c in enumerate(missing)
                ],
            )
    logger.info(
        "build_index strategy=%s model=%s header=%s total_chunks=%d newly_indexed=%d",
        strategy,
        model,
        with_header,
        len(db_chunks),
        len(missing),
    )
    return len(db_chunks), len(missing)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build vector index in PostgreSQL")
    parser.add_argument("--strategy", choices=["fixed", "recursive", "section"], default="recursive")
    parser.add_argument("--model", choices=["bge", "bge_base", "gemini"], default="bge")
    parser.add_argument("--header", choices=["on", "off"], default="off")
    args = parser.parse_args()

    total, added = _build_index_with_stats(
        strategy=args.strategy,
        model=args.model,
        with_header=(args.header == "on"),
    )
    print(f"strategy={args.strategy} model={args.model} header={args.header} chunks={total} added={added}")
