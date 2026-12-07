import argparse
import logging
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from lexrag.config import BGE_BASE_EMBED_DIM, BGE_EMBED_DIM, DATABASE_URL, GEMINI_EMBED_DIM
from lexrag.types import EmbedModel

logger = logging.getLogger(__name__)

_engine: Engine | None = None


_EMBED_TABLES: dict[EmbedModel, str] = {
    "bge": "emb_bge",
    "bge_base": "emb_bge_base",
    "gemini": "emb_gemini",
}


def embed_table_for(model: EmbedModel) -> str:
    """Return pgvector table name for the given embedding model."""
    return _EMBED_TABLES[model]


def get_engine() -> Engine:
    """Return a singleton SQLAlchemy engine."""
    global _engine
    if _engine is None:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    return _engine


def init_db(engine: Engine | None = None) -> None:
    """Create pgvector extension, tables, and HNSW indexes if they do not exist."""
    eng = engine or get_engine()
    ddl = f"""
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS chunks (
      chunk_id SERIAL PRIMARY KEY,
      doc_id TEXT NOT NULL,
      act TEXT NOT NULL,
      chapter TEXT,
      section_no TEXT,
      section_title TEXT,
      strategy TEXT NOT NULL,
      chunk_index INT NOT NULL,
      text TEXT NOT NULL,
      header TEXT NOT NULL,
      token_count INT NOT NULL,
      UNIQUE (doc_id, strategy, section_no, chunk_index)
    );

    CREATE TABLE IF NOT EXISTS emb_bge (
      chunk_id INT REFERENCES chunks ON DELETE CASCADE,
      with_header BOOLEAN NOT NULL,
      embedding VECTOR({BGE_EMBED_DIM}) NOT NULL,
      PRIMARY KEY (chunk_id, with_header)
    );

    CREATE TABLE IF NOT EXISTS emb_bge_base (
      chunk_id INT REFERENCES chunks ON DELETE CASCADE,
      with_header BOOLEAN NOT NULL,
      embedding VECTOR({BGE_BASE_EMBED_DIM}) NOT NULL,
      PRIMARY KEY (chunk_id, with_header)
    );

    CREATE TABLE IF NOT EXISTS emb_gemini (
      chunk_id INT REFERENCES chunks ON DELETE CASCADE,
      with_header BOOLEAN NOT NULL,
      embedding VECTOR({GEMINI_EMBED_DIM}) NOT NULL,
      PRIMARY KEY (chunk_id, with_header)
    );

    CREATE INDEX IF NOT EXISTS emb_bge_hnsw ON emb_bge USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS emb_bge_base_hnsw ON emb_bge_base USING hnsw (embedding vector_cosine_ops);
    CREATE INDEX IF NOT EXISTS emb_gemini_hnsw ON emb_gemini USING hnsw (embedding vector_cosine_ops);
    """
    with eng.begin() as conn:
        for stmt in ddl.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(text(stmt))
    logger.info("Database schema initialized.")


def check_db(engine: Engine | None = None) -> None:
    """Initialize schema and print pgvector extension version and table list."""
    eng = engine or get_engine()
    init_db(eng)
    with eng.connect() as conn:
        ext_row = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).fetchone()
        ext_version = ext_row[0] if ext_row else "NOT INSTALLED"

        tables = [
            row[0]
            for row in conn.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
                )
            ).fetchall()
        ]
    print(f"pgvector extension version: {ext_version}")
    print(f"tables: {', '.join(tables)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LexRAG database management")
    parser.add_argument("--check", action="store_true", help="Init DB and print extension + tables")
    args = parser.parse_args()
    if args.check:
        check_db()
