import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
PROMPTS_DIR = ROOT_DIR / "lexrag" / "prompts"
RESULTS_DIR = ROOT_DIR / "results"
DOCS_DIR = ROOT_DIR / "docs"
CONFIGS_DIR = ROOT_DIR / "configs"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://lexrag:lexrag@localhost:5433/lexrag",
)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache"))

# Local models
BGE_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
BGE_EMBED_DIM = 384
BGE_BASE_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
BGE_BASE_EMBED_DIM = 768
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL = "BAAI/bge-reranker-base"
MINILM_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Gemini models (populated per D1, D2, D3 when used)
GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_EMBED_DIM = 768
GENERATOR_MODEL = "gemini-2.5-flash"
JUDGE_MODEL = "gemini-2.5-flash"
GENERATOR_TEMPERATURE = 0.2
JUDGE_TEMPERATURE = 0.0

# Retrieval & chunking defaults
RRF_K = 60
FIXED_CHUNK_TOKENS = 256
FIXED_CHUNK_OVERLAP = 0.20
RECURSIVE_CHUNK_TOKENS = 400
SECTION_SPLIT_MAX_TOKENS = 600
