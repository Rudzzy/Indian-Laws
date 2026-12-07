from typing import Literal, Optional
from pydantic import BaseModel

ChunkStrategy = Literal["fixed", "recursive", "section"]
EmbedModel = Literal["bge", "bge_base", "gemini"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]
RerankerModel = Literal["bge_reranker", "minilm"]


class Section(BaseModel):
    doc_id: str                 # e.g. "rti_2005"
    act: str                    # "Right to Information Act, 2005"
    chapter: Optional[str] = None
    section_no: str             # keep as string: "7", "7A", "12B"
    section_title: Optional[str] = None
    text: str
    page_start: int
    page_end: int
    is_repealed: bool = False
    footnotes: list[str] = []
    state_amendments: list[str] = []


class Chunk(BaseModel):
    chunk_id: int
    doc_id: str
    act: str
    chapter: Optional[str] = None
    section_no: Optional[str] = None
    section_title: Optional[str] = None
    strategy: ChunkStrategy
    chunk_index: int
    text: str                   # raw text, no header
    header: str                 # "Act > Chapter > Section N: Title"
    token_count: int


class Config(BaseModel):
    chunk: ChunkStrategy = "recursive"
    header: bool = False
    embed: EmbedModel = "bge"
    retrieval: RetrievalMode = "dense"
    rerank: bool = False
    reranker: RerankerModel = "bge_reranker"
    k: int = 5                  # chunks passed to the LLM
    candidates: int = 30        # candidates before rerank
    prompt_version: str = "answer_v2"


class Retrieved(BaseModel):
    chunk_id: int
    score: float
    doc_id: str
    act: str
    section_no: Optional[str] = None
    text: str
    header: str


class Answer(BaseModel):
    question: str
    answer: str
    refused: bool
    partial: bool = False
    citations: list[dict]       # [{"doc_id","section_no","valid": bool}]
    retrieved: list[Retrieved]
    latency_ms: dict            # {"retrieve","rerank","generate","total"}
    tokens: dict                # {"prompt","completion"}
    config: Config


class EvalItem(BaseModel):
    id: str
    question: str
    type: Literal[
        "lookup",
        "definition",
        "multi_section",
        "cross_act",
        "procedural",
        "unanswerable",
        "paraphrased",
    ]
    answerable: bool
    gold_answer: str
    gold_sections: list[dict]   # [{"doc_id","section_no"}]; empty if unanswerable
    notes: str = ""
