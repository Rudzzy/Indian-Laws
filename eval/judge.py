import json
import logging
from typing import Any, Optional

from lexrag.config import JUDGE_MODEL, JUDGE_TEMPERATURE, PROMPTS_DIR
from lexrag.llm import generate_text
from lexrag.types import Answer, EvalItem

logger = logging.getLogger(__name__)


def _load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()


def _parse_json_strict(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.startswith("json"):
            raw = raw[4:].strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object")
    return data


def _call_judge_json(
    prompt: str,
    system: str,
    required_key: str,
) -> tuple[Optional[dict[str, Any]], int]:
    """Call JUDGE_MODEL at temp=0, parse strict JSON, retry once on malformed JSON."""
    calls_made = 0
    for attempt in range(2):
        p = prompt if attempt == 0 else (
            prompt + "\n\nIMPORTANT: Your previous output was not valid JSON. Return ONLY a single valid JSON object."
        )
        try:
            res = generate_text(
                model=JUDGE_MODEL,
                prompt=p,
                system=system,
                temperature=JUDGE_TEMPERATURE,
                response_mime_type="application/json",
            )
            if not res.get("cache_hit"):
                calls_made += 1
        except Exception as exc:
            logger.warning("Judge API failure (attempt %d): %s", attempt + 1, exc)
            return None, calls_made
        try:
            parsed = _parse_json_strict(res["text"])
            if required_key in parsed:
                return parsed, calls_made
        except Exception as exc:
            logger.warning("Judge JSON parse failure (attempt %d): %s", attempt + 1, exc)
    return None, calls_made


def citation_metrics(ans: Answer, item: EvalItem) -> dict[str, Optional[float]]:
    """Compute non-LLM citation validity and citation precision for a single answer."""
    total = len(ans.citations)
    if total == 0:
        return {"citation_validity": None, "citation_precision": None}
    valid_cnt = sum(1 for c in ans.citations if c.get("valid"))
    gold_set = {(g["doc_id"], g["section_no"]) for g in item.gold_sections}
    gold_valid_cnt = sum(
        1 for c in ans.citations if c.get("valid") and (c["doc_id"], c["section_no"]) in gold_set
    )
    return {
        "citation_validity": valid_cnt / total,
        "citation_precision": gold_valid_cnt / total,
    }


def judge_faithfulness(
    ans: Answer,
    prompt_version: str = "judge_faithfulness_v1",
) -> dict[str, Any]:
    """Score faithfulness of a non-refused answer against its retrieved excerpts."""
    if ans.refused:
        return {"faithfulness": None, "claims": [], "judge_error": False, "api_calls": 0}

    system = _load_prompt(prompt_version)
    excerpts = "\n\n---\n\n".join(
        f"[{i}] [{r.doc_id} §{r.section_no}]\n{r.text}"
        for i, r in enumerate(ans.retrieved, 1)
    )
    prompt = f"Question: {ans.question}\n\nRetrieved Excerpts:\n{excerpts}\n\nModel Answer:\n{ans.answer}"
    parsed, calls = _call_judge_json(prompt, system, required_key="claims")
    if parsed is None or not isinstance(parsed.get("claims"), list):
        return {"faithfulness": None, "claims": [], "judge_error": True, "api_calls": calls}

    claims = parsed["claims"]
    if not claims:
        return {"faithfulness": None, "claims": [], "judge_error": True, "api_calls": calls}
    supported = sum(1 for c in claims if isinstance(c, dict) and c.get("label") == "supported")
    return {
        "faithfulness": supported / len(claims),
        "claims": claims,
        "judge_error": False,
        "api_calls": calls,
    }


def judge_correctness(
    ans: Answer,
    item: EvalItem,
    prompt_version: str = "judge_correctness_v1",
) -> dict[str, Any]:
    """Score correctness of an answerable item against gold_answer (correct=1.0, partial=0.5, incorrect=0.0)."""
    if not item.answerable:
        return {"correctness": None, "label": None, "reason": "", "judge_error": False, "api_calls": 0}
    if ans.refused:
        return {
            "correctness": 0.0,
            "label": "incorrect",
            "reason": "Model refused an answerable question.",
            "judge_error": False,
            "api_calls": 0,
        }

    system = _load_prompt(prompt_version)
    prompt = (
        f"Question: {item.question}\n\n"
        f"Reference Gold Answer: {item.gold_answer}\n\n"
        f"Model Answer: {ans.answer}"
    )
    parsed, calls = _call_judge_json(prompt, system, required_key="label")
    if parsed is None or parsed.get("label") not in {"correct", "partial", "incorrect"}:
        return {"correctness": None, "label": None, "reason": "", "judge_error": True, "api_calls": calls}

    label = parsed["label"]
    score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}[label]
    return {
        "correctness": score,
        "label": label,
        "reason": str(parsed.get("reason", "")),
        "judge_error": False,
        "api_calls": calls,
    }


def evaluate_answer(
    ans: Answer,
    item: EvalItem,
    faith_prompt: str = "judge_faithfulness_v1",
    corr_prompt: str = "judge_correctness_v1",
) -> dict[str, Any]:
    """Run all answer-level and judge metrics for one (Answer, EvalItem) pair."""
    c_met = citation_metrics(ans, item)
    f_res = judge_faithfulness(ans, prompt_version=faith_prompt)
    corr_res = judge_correctness(ans, item, prompt_version=corr_prompt)

    refusal_acc = (1.0 if ans.refused else 0.0) if not item.answerable else None
    false_refusal = (1.0 if ans.refused else 0.0) if item.answerable else None
    judge_errors = int(f_res["judge_error"]) + int(corr_res["judge_error"])

    return {
        "faithfulness": f_res["faithfulness"],
        "correctness": corr_res["correctness"],
        "correctness_label": corr_res["label"],
        "correctness_reason": corr_res["reason"],
        "citation_validity": c_met["citation_validity"],
        "citation_precision": c_met["citation_precision"],
        "refusal_accuracy": refusal_acc,
        "false_refusal_rate": false_refusal,
        "judge_errors": judge_errors,
        "api_calls": f_res["api_calls"] + corr_res["api_calls"],
    }
