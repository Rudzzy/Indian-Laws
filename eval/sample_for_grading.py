import argparse
import csv
import json
from pathlib import Path
import random

from eval.dataset import load_split
from lexrag.config import EVAL_DIR, PROCESSED_DIR
from lexrag.types import Section


def sample_for_grading(
    results_path: Path,
    seed: int = 42,
    out_csv: Path = EVAL_DIR / "judge_checks.csv",
    ref_json: Path = EVAL_DIR / "judge_labels_ref.json",
) -> list[dict]:
    """Sample 25 dev items (~15 correct, 5 incorrect/partial, 5 refusals) for blind H5 grading."""
    rng = random.Random(seed)
    res = json.loads(results_path.read_text(encoding="utf-8"))
    dev_map = {it.id: it for it in load_split(EVAL_DIR / "dev.jsonl")}
    sec_map = {
        (s.doc_id, s.section_no): s
        for s in (Section.model_validate_json(l) for l in (PROCESSED_DIR / "sections.jsonl").open(encoding="utf-8"))
    }

    rows = res["per_item"]
    correct_ans = [
        r for r in rows
        if r["answerable"] and not r["answer"].get("refused") and r["judge_metrics"].get("correctness_label") == "correct"
    ]
    wrong_or_part = [
        r for r in rows
        if r["answerable"] and not r["answer"].get("refused") and r["judge_metrics"].get("correctness_label") in {"incorrect", "partial"}
    ]
    refusals = [r for r in rows if r["answer"].get("refused")]

    rng.shuffle(correct_ans)
    rng.shuffle(wrong_or_part)
    rng.shuffle(refusals)

    picked = correct_ans[:15] + wrong_or_part[:5] + refusals[:5]
    # Top up to 25 if any bucket had fewer than target
    picked_ids = {r["id"] for r in picked}
    leftover = [r for r in rows if r["id"] not in picked_ids]
    rng.shuffle(leftover)
    while len(picked) < 25 and leftover:
        picked.append(leftover.pop(0))
    rng.shuffle(picked)

    fields = [
        "id",
        "question",
        "gold_answer",
        "system_answer",
        "cited_sections_text",
        "human_correctness",
        "human_faithfulness",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref_labels: dict[str, dict] = {}

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in picked:
            it = dev_map[r["id"]]
            cited_keys = []
            seen_ck = set()
            for c in r["answer"].get("citations", []):
                ck = (c["doc_id"], c["section_no"])
                if ck not in seen_ck:
                    seen_ck.add(ck)
                    cited_keys.append(ck)

            cited_texts = []
            for doc_id, sec_no in cited_keys:
                sec = sec_map.get((doc_id, sec_no))
                txt = sec.text if sec else "[NOT FOUND IN CORPUS]"
                cited_texts.append(f"[{doc_id} §{sec_no}]\n{txt}")

            w.writerow({
                "id": r["id"],
                "question": it.question,
                "gold_answer": it.gold_answer,
                "system_answer": r["answer"].get("answer", ""),
                "cited_sections_text": "\n\n---\n\n".join(cited_texts),
                "human_correctness": "",
                "human_faithfulness": "",
            })
            ref_labels[r["id"]] = {
                "answerable": it.answerable,
                "refused": r["answer"].get("refused", False),
                "judge_correctness_label": r["judge_metrics"].get("correctness_label"),
                "judge_faithfulness": r["judge_metrics"].get("faithfulness"),
            }

    ref_json.write_text(json.dumps(ref_labels, indent=2), encoding="utf-8")
    return picked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample 25 dev answers for H5 blind grading")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    picked = sample_for_grading(args.results, seed=args.seed)
    print(f"Wrote {len(picked)} blind grading items to data/eval/judge_checks.csv (ref labels in data/eval/judge_labels_ref.json)")
