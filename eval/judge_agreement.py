import argparse
import csv
import json
from pathlib import Path
from typing import Any, Optional

from sklearn.metrics import cohen_kappa_score, confusion_matrix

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


def _conf_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    if not y_true:
        return {"labels": labels, "matrix": [[0] * len(labels) for _ in labels]}
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": cm.tolist()}


def _load_reasons_map(results_json: Optional[Path]) -> dict[str, str]:
    if results_json is None or not results_json.exists():
        return {}
    data = json.loads(results_json.read_text(encoding="utf-8"))
    reasons: dict[str, str] = {}
    for row in data.get("per_item", []):
        jm = row.get("judge_metrics", {})
        reasons[row["id"]] = str(jm.get("correctness_reason") or "")
    return reasons


def compute_agreement(
    checks_csv: Path = EVAL_DIR / "judge_checks.csv",
    ref_json: Path = EVAL_DIR / "judge_labels_ref.json",
    overrides_json: Optional[Path] = None,
    results_json: Optional[Path] = None,
) -> dict[str, Any]:
    """Compute percent agreement, Cohen's kappa, confusion matrices, and disagreements."""
    ref = json.loads(ref_json.read_text(encoding="utf-8"))
    overrides: dict[str, str] = {}
    if overrides_json is not None and overrides_json.exists():
        ov_data = json.loads(overrides_json.read_text(encoding="utf-8"))
        overrides = {
            k: v.strip().lower()
            for k, v in ov_data.get("human_correctness", {}).items()
        }
    reasons_map = _load_reasons_map(results_json)

    with checks_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    h_corr_3: list[str] = []
    j_corr_3: list[str] = []
    h_faith: list[str] = []
    j_faith: list[str] = []
    disagreements: list[dict[str, str]] = []

    for row in rows:
        qid = row["id"].strip()
        r = ref[qid]
        hc = overrides.get(qid, row["human_correctness"].strip().lower())
        if hc:
            if r["refused"]:
                jc = "correct" if not r["answerable"] else "incorrect"
            else:
                jc = (r.get("judge_correctness_label") or "").strip().lower()
            if jc:
                h_corr_3.append(hc)
                j_corr_3.append(jc)
                if hc != jc:
                    reason = str(r.get("judge_correctness_reason") or reasons_map.get(qid) or "")
                    disagreements.append(
                        {
                            "id": qid,
                            "metric": "correctness",
                            "human": hc,
                            "judge": jc,
                            "reason": reason,
                        }
                    )

        hf = row["human_faithfulness"].strip().lower()
        if hf:
            jf_score = r.get("judge_faithfulness")
            if jf_score is not None:
                jf = "supported" if float(jf_score) >= 0.5 else "unsupported"
                h_faith.append(hf)
                j_faith.append(jf)
                if hf != jf:
                    disagreements.append(
                        {
                            "id": qid,
                            "metric": "faithfulness",
                            "human": hf,
                            "judge": jf,
                            "reason": f"judge_faithfulness={jf_score}",
                        }
                    )

    h_corr_2 = ["correct" if x == "correct" else "not_correct" for x in h_corr_3]
    j_corr_2 = ["correct" if x == "correct" else "not_correct" for x in j_corr_3]

    faith_no_var = bool(h_faith and len(set(h_faith) | set(j_faith)) <= 1)

    return {
        "correctness_3class": {
            "n": len(h_corr_3),
            "agreement": _percent_agreement(h_corr_3, j_corr_3),
            "kappa": _safe_kappa(h_corr_3, j_corr_3),
            "confusion_matrix": _conf_matrix(h_corr_3, j_corr_3, ["correct", "partial", "incorrect"]),
        },
        "correctness_collapsed": {
            "n": len(h_corr_2),
            "agreement": _percent_agreement(h_corr_2, j_corr_2),
            "kappa": _safe_kappa(h_corr_2, j_corr_2),
            "confusion_matrix": _conf_matrix(h_corr_2, j_corr_2, ["correct", "not_correct"]),
        },
        "faithfulness": {
            "n": len(h_faith),
            "agreement": _percent_agreement(h_faith, j_faith),
            "kappa": _safe_kappa(h_faith, j_faith),
            "no_variance": faith_no_var,
            "confusion_matrix": _conf_matrix(h_faith, j_faith, ["supported", "unsupported"]),
        },
        "disagreements": disagreements,
    }


def format_report(res: dict[str, Any], label: str) -> str:
    """Render a labeled agreement report with confusion matrices and disagreements."""
    lines: list[str] = [f"=== Judge Agreement Report [{label}] ==="]
    for metric in ("correctness_3class", "correctness_collapsed", "faithfulness"):
        v = res[metric]
        kap = f"{v['kappa']:.4f}" if v["kappa"] is not None else "N/A"
        extra = " (NO VARIANCE: all human & judge labels identical)" if v.get("no_variance") else ""
        lines.append(f"{metric:22s}: n={v['n']:2d} agreement={v['agreement']:.4f} kappa={kap}{extra}")
        cm = v["confusion_matrix"]
        lines.append(f"  confusion_matrix (rows=human, cols=judge) labels={cm['labels']}: {cm['matrix']}")

    lines.append(f"Disagreements ({len(res['disagreements'])}):")
    for d in res["disagreements"]:
        lines.append(
            f"  - {d['id']} [{d['metric']}]: human={d['human']} vs judge={d['judge']} | reason={d['reason']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute judge vs human agreement (T14)")
    parser.add_argument("--checks", type=Path, default=EVAL_DIR / "judge_checks.csv")
    parser.add_argument("--ref", type=Path, default=EVAL_DIR / "judge_labels_ref.json")
    parser.add_argument("--overrides", type=Path, default=None)
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--label", type=str, default="default")
    args = parser.parse_args()

    res = compute_agreement(args.checks, args.ref, overrides_json=args.overrides, results_json=args.results)
    print(format_report(res, args.label))
    for k in ("correctness_3class", "correctness_collapsed", "faithfulness"):
        v = res[k]
        if v["kappa"] is not None and v["kappa"] < 0.4:
            print(f"  WARNING: kappa < 0.4 for {k}! Propose _v2 judge prompt.")
