import argparse
import csv
import json
from pathlib import Path
from typing import Optional

from sklearn.metrics import cohen_kappa_score

from lexrag.config import EVAL_DIR


def _percent_agreement(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def _safe_kappa(y_true: list[str], y_pred: list[str]) -> Optional[float]:
    if not y_true:
        return None
    if len(set(y_true) | set(y_pred)) <= 1:
        return 1.0 if y_true == y_pred else 0.0
    return float(cohen_kappa_score(y_true, y_pred))


def compute_agreement(
    checks_csv: Path = EVAL_DIR / "judge_checks.csv",
    ref_json: Path = EVAL_DIR / "judge_labels_ref.json",
) -> dict[str, dict]:
    """Compute percent agreement and Cohen's kappa for correctness (3-class, collapsed) and faithfulness."""
    ref = json.loads(ref_json.read_text(encoding="utf-8"))
    with checks_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    h_corr_3: list[str] = []
    j_corr_3: list[str] = []
    h_faith: list[str] = []
    j_faith: list[str] = []

    for row in rows:
        qid = row["id"].strip()
        r = ref[qid]
        hc = row["human_correctness"].strip().lower()
        if hc:
            if r["refused"]:
                jc = "correct" if not r["answerable"] else "incorrect"
            else:
                jc = (r.get("judge_correctness_label") or "").strip().lower()
            if jc:
                h_corr_3.append(hc)
                j_corr_3.append(jc)

        hf = row["human_faithfulness"].strip().lower()
        if hf:
            jf_score = r.get("judge_faithfulness")
            if jf_score is not None:
                jf = "supported" if float(jf_score) >= 0.5 else "unsupported"
                h_faith.append(hf)
                j_faith.append(jf)

    h_corr_2 = ["correct" if x == "correct" else "not_correct" for x in h_corr_3]
    j_corr_2 = ["correct" if x == "correct" else "not_correct" for x in j_corr_3]

    return {
        "correctness_3class": {
            "n": len(h_corr_3),
            "agreement": _percent_agreement(h_corr_3, j_corr_3),
            "kappa": _safe_kappa(h_corr_3, j_corr_3),
        },
        "correctness_collapsed": {
            "n": len(h_corr_2),
            "agreement": _percent_agreement(h_corr_2, j_corr_2),
            "kappa": _safe_kappa(h_corr_2, j_corr_2),
        },
        "faithfulness": {
            "n": len(h_faith),
            "agreement": _percent_agreement(h_faith, j_faith),
            "kappa": _safe_kappa(h_faith, j_faith),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute judge vs human agreement (T14)")
    parser.add_argument("--checks", type=Path, default=EVAL_DIR / "judge_checks.csv")
    parser.add_argument("--ref", type=Path, default=EVAL_DIR / "judge_labels_ref.json")
    args = parser.parse_args()

    res = compute_agreement(args.checks, args.ref)
    for k, v in res.items():
        kap = f"{v['kappa']:.4f}" if v["kappa"] is not None else "N/A"
        print(f"{k:22s}: n={v['n']:2d} agreement={v['agreement']:.4f} kappa={kap}")
        if v["kappa"] is not None and v["kappa"] < 0.4:
            print(f"  WARNING: kappa < 0.4 for {k}! Propose _v2 judge prompt.")
