import logging
import re

from lexrag.config import GENERATOR_MODEL, GENERATOR_TEMPERATURE, PROMPTS_DIR
from lexrag.llm import generate_text
from lexrag.types import Config, Retrieved

logger = logging.getLogger(__name__)

CITATION_RE = re.compile(r"\[([a-z0-9_]+) §([0-9A-Z]+)\]")


def load_prompt(prompt_version: str) -> str:
    """Load prompt text from lexrag/prompts/<prompt_version>.txt."""
    path = PROMPTS_DIR / f"{prompt_version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def parse_citations(answer_text: str, retrieved: list[Retrieved]) -> list[dict]:
    """Parse `[doc_id §section_no]` citations and mark valid=True only if in retrieved set."""
    valid_set = {(r.doc_id, r.section_no) for r in retrieved if r.section_no is not None}
    citations: list[dict] = []
    for doc_id, section_no in CITATION_RE.findall(answer_text):
        citations.append(
            {
                "doc_id": doc_id,
                "section_no": section_no,
                "valid": (doc_id, section_no) in valid_set,
            }
        )
    return citations


def is_refusal(answer_text: str) -> bool:
    """Return True if the answer starts with INSUFFICIENT_EVIDENCE."""
    return answer_text.strip().startswith("INSUFFICIENT_EVIDENCE")


def is_partial(answer_text: str) -> bool:
    """Return True if the answer contains a 'Not covered by the excerpts' qualifier."""
    return "not covered by the excerpts" in answer_text.lower()


def format_excerpts(retrieved: list[Retrieved], include_header: bool) -> str:
    """Format numbered excerpts for the LLM prompt."""
    blocks: list[str] = []
    for i, r in enumerate(retrieved, start=1):
        sec_label = f"[{r.doc_id} §{r.section_no}]" if r.section_no else f"[{r.doc_id}]"
        hdr = f" ({r.header})" if include_header and r.header else ""
        blocks.append(f"[{i}] {sec_label}{hdr}\n{r.text}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    question: str,
    retrieved: list[Retrieved],
    cfg: Config,
) -> dict:
    """Generate a cited answer from retrieved excerpts using GENERATOR_MODEL."""
    system_prompt = load_prompt(cfg.prompt_version)
    excerpts_str = format_excerpts(retrieved, include_header=cfg.header)
    user_prompt = f"Question: {question}\n\nExcerpts:\n{excerpts_str}"

    resp = generate_text(
        model=GENERATOR_MODEL,
        prompt=user_prompt,
        system=system_prompt,
        temperature=GENERATOR_TEMPERATURE,
    )
    ans_text = resp["text"].strip()
    citations = parse_citations(ans_text, retrieved)
    return {
        "answer": ans_text,
        "refused": is_refusal(ans_text),
        "partial": is_partial(ans_text),
        "citations": citations,
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "throttle_ms": float(resp.get("throttle_ms", 0.0)),
    }
