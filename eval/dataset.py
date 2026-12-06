import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from lexrag.config import EVAL_DIR, PROCESSED_DIR
from lexrag.types import EvalItem, Section

DEV_TARGETS = {
    "lookup": 19,
    "definition": 8,
    "multi_section": 9,
    "cross_act": 5,
    "procedural": 7,
    "unanswerable": 9,
    "paraphrased": 3,
}

TEST_TARGETS = {
    "lookup": 6,
    "definition": 2,
    "multi_section": 3,
    "cross_act": 1,
    "procedural": 3,
    "unanswerable": 3,
    "paraphrased": 2,
}

_TOKEN_RE = re.compile(r"\w+")


def _norm_text(s: str) -> str:
    return " ".join(_TOKEN_RE.findall(s.lower()))


def _token_overlap(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall(a.lower()))
    tb = set(_TOKEN_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta), len(tb))


def load_split(path: Path) -> list[EvalItem]:
    """Load a JSONL eval split into validated EvalItem objects."""
    items: list[EvalItem] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(EvalItem.model_validate_json(line))
    return items


def validate(
    dev_path: Optional[Path] = None,
    test_path: Optional[Path] = None,
    sections_path: Optional[Path] = None,
    check_targets: bool = True,
) -> list[str]:
    """Validate dev and test eval splits against sections.jsonl and Section 6 rules.

    Returns a list of error strings (empty if valid). Never prints test question text.
    """
    dev_p = dev_path or (EVAL_DIR / "dev.jsonl")
    test_p = test_path or (EVAL_DIR / "test.jsonl")
    sec_p = sections_path or (PROCESSED_DIR / "sections.jsonl")

    errors: list[str] = []
    sec_lookup: dict[tuple[str, str], Section] = {}
    with sec_p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = Section.model_validate_json(line)
                sec_lookup[(s.doc_id, s.section_no)] = s

    dev_items = load_split(dev_p)
    test_items = load_split(test_p)

    # 1. Unique IDs across dev + test
    seen_ids: set[str] = set()
    for split_name, items in [("dev", dev_items), ("test", test_items)]:
        for it in items:
            if it.id in seen_ids:
                errors.append(f"Duplicate id '{it.id}' in {split_name}")
            seen_ids.add(it.id)

    # 2. Gold sections exist, are non-repealed, and answerable/unanswerable match
    for split_name, items in [("dev", dev_items), ("test", test_items)]:
        for it in items:
            if not it.answerable or it.type == "unanswerable":
                if it.answerable or it.type != "unanswerable":
                    errors.append(f"{split_name}:{it.id} inconsistent answerable={it.answerable} type={it.type}")
                if it.gold_sections:
                    errors.append(f"{split_name}:{it.id} unanswerable item has non-empty gold_sections")
            else:
                if not it.gold_sections:
                    errors.append(f"{split_name}:{it.id} answerable item has empty gold_sections")
                for g in it.gold_sections:
                    key = (g["doc_id"], g["section_no"])
                    sec = sec_lookup.get(key)
                    if sec is None:
                        errors.append(f"{split_name}:{it.id} missing gold section {key}")
                    elif sec.is_repealed:
                        errors.append(f"{split_name}:{it.id} gold section {key} is repealed")

    # 3. No duplicate or near-duplicate questions (> 0.9 overlap) within or between splits
    combined = [("dev", it) for it in dev_items] + [("test", it) for it in test_items]
    norms = [_norm_text(it.question) for _, it in combined]
    for i in range(len(combined)):
        sp_i, it_i = combined[i]
        for j in range(i + 1, len(combined)):
            sp_j, it_j = combined[j]
            if norms[i] == norms[j]:
                errors.append(f"Exact duplicate question: {sp_i}:{it_i.id} vs {sp_j}:{it_j.id}")
            elif _token_overlap(it_i.question, it_j.question) > 0.9:
                errors.append(f"Near-duplicate (>0.9) question: {sp_i}:{it_i.id} vs {sp_j}:{it_j.id}")

    # 4. Paired paraphrases must be in the same split as any original sharing gold_sections
    def _gold_key(it: EvalItem) -> frozenset[tuple[str, str]]:
        return frozenset((g["doc_id"], g["section_no"]) for g in it.gold_sections)

    dev_non_para_golds = {_gold_key(it) for it in dev_items if it.answerable and it.type != "paraphrased"}
    test_non_para_golds = {_gold_key(it) for it in test_items if it.answerable and it.type != "paraphrased"}

    for it in dev_items:
        if it.type == "paraphrased":
            gk = _gold_key(it)
            if gk in test_non_para_golds and gk not in dev_non_para_golds:
                errors.append(f"dev:{it.id} paraphrase paired with original in test split")
    for it in test_items:
        if it.type == "paraphrased":
            gk = _gold_key(it)
            if gk in dev_non_para_golds and gk not in test_non_para_golds:
                errors.append(f"test:{it.id} paraphrase paired with original in dev split")

    # 5. Targets check
    if check_targets:
        dev_counts = dict(Counter(it.type for it in dev_items))
        test_counts = dict(Counter(it.type for it in test_items))
        if len(dev_items) != 60 or dev_counts != DEV_TARGETS:
            errors.append(f"Dev count/type mismatch: got total={len(dev_items)} {dev_counts}, expected 60 {DEV_TARGETS}")
        if len(test_items) != 20 or test_counts != TEST_TARGETS:
            errors.append(f"Test count/type mismatch: got total={len(test_items)} {test_counts}, expected 20 {TEST_TARGETS}")

    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate dev.jsonl and test.jsonl")
    parser.add_argument("--no-targets", action="store_true", help="Skip Section 6 count checks")
    args = parser.parse_args()

    errs = validate(check_targets=not args.no_targets)
    dev_items = load_split(EVAL_DIR / "dev.jsonl")
    test_items = load_split(EVAL_DIR / "test.jsonl")
    print("dev:", len(dev_items), dict(Counter(it.type for it in dev_items)))
    print("test:", len(test_items), dict(Counter(it.type for it in test_items)))
    if errs:
        print("VALIDATION FAILED:")
        for e in errs:
            print(" -", e)
        raise SystemExit(1)
    print("VALIDATION PASSED: 0 errors")
