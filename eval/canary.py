"""Faithfulness canary (R2): can the judge detect an unsupported sentence?

Takes 8 human-verified (correct + supported) answers from the T14 sample, appends one
plausible fabricated sentence to each (modified arm), and judges modified + unmodified
(control arm) with the standard faithfulness prompt. Excerpts are the cited sections
from judge_checks.csv (a stricter check than full retrieved context).
"""
import csv
import json
import logging
import random
from pathlib import Path

from eval.judge import _call_judge_json, _load_prompt
from lexrag.config import EVAL_DIR, JUDGE_MODEL, RESULTS_DIR

logger = logging.getLogger(__name__)

SEED = 0
N = 8
# Hand-written fabricated sentences: plausible, but NOT in the cited text.
FABRICATIONS = {
    "dev_043": " The Indian Computer Emergency Response Team is headed by a Director General appointed by the Prime Minister's Office. [it_2000 §70B]",
    "dev_037": " A party who was mistaken about a fact may nevertheless rescind the contract within two years of discovering the mistake. [contract_1872 §22]",
    "dev_005": " An admission made by a minor is not admissible unless confirmed by a guardian. [bsa_2023 §15]",
    "dev_015": " The witness must give the Court seven days' written notice before referring to such notes. [bsa_2023 §162]",
    "dev_017": " If the impersonation is done to defraud a public servant, the term may extend to seven years. [bns_2023 §242]",
    "dev_014": " An appeal against the sentence in such a case must be filed within sixty days. [bnss_2023 §416]",
    "dev_027": " Where no rate is specified, interest is payable at twelve percent per annum. [ni_1881 §79]",
    "dev_016": " This protection does not extend to officers of public sector undertakings. [it_2000 §84]",
}


def _judge(question: str, excerpts: str, answer: str, system: str) -> dict:
    prompt = f"Question: {question}\n\nRetrieved Excerpts:\n{excerpts}\n\nModel Answer:\n{answer}"
    parsed, calls = _call_judge_json(prompt, system, required_key="claims")
    if parsed is None or not parsed.get("claims"):
        return {"judge_error": True, "n_unsupported": None, "claims": [], "api_calls": calls}
    claims = parsed["claims"]
    n_uns = sum(1 for c in claims if isinstance(c, dict) and c.get("label") != "supported")
    return {"judge_error": False, "n_unsupported": n_uns, "claims": claims, "api_calls": calls}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    with (EVAL_DIR / "judge_checks.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ov = json.loads((EVAL_DIR / "judge_overrides.json").read_text(encoding="utf-8"))["human_correctness"]
    pool = [r for r in rows
            if ov.get(r["id"], r["human_correctness"].strip().lower()) == "correct"
            and r["human_faithfulness"].strip().lower() == "supported"]
    random.Random(SEED).shuffle(pool)
    picked = pool[:N]
    system = _load_prompt("judge_faithfulness_v1")
    out = []
    for r in picked:
        ctrl = _judge(r["question"], r["cited_sections_text"], r["system_answer"], system)
        mod = _judge(r["question"], r["cited_sections_text"],
                     r["system_answer"].rstrip() + FABRICATIONS[r["id"]], system)
        out.append({"id": r["id"], "fabrication": FABRICATIONS[r["id"]].strip(),
                    "control": ctrl, "modified": mod})
    ok = [o for o in out if not o["control"]["judge_error"] and not o["modified"]["judge_error"]]
    det = sum(1 for o in ok if o["modified"]["n_unsupported"] > 0)
    ff = sum(1 for o in ok if o["control"]["n_unsupported"] > 0)
    summary = {
        "judge_model": JUDGE_MODEL, "prompt": "judge_faithfulness_v1", "seed": SEED,
        "n_items": len(out), "n_valid_pairs": len(ok), "judge_errors": len(out) - len(ok),
        "detected": det, "detection_rate": det / len(ok) if ok else None,
        "control_false_flags": ff, "false_flag_rate": ff / len(ok) if ok else None,
        "items": out,
    }
    path = RESULTS_DIR / "canary_faithfulness.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"detected {det}/{len(ok)}, control false flags {ff}/{len(ok)}, judge errors {len(out)-len(ok)} -> {path}")


if __name__ == "__main__":
    main()
