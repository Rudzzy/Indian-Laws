"""Print overall metrics for judged results (R4/R5). Usage: python -m eval.summarize_results [files...]"""
import glob
import json
import sys

KEYS = ["recall_at_k_any", "mrr", "correctness", "faithfulness", "false_refusal_rate",
        "partial_rate", "citation_validity", "citation_precision", "judge_errors", "tokens_per_query"]


def main(files: list[str]) -> None:
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        if d.get("retrieval_only") or d.get("generate_only"):
            continue
        c = d["config"]
        agg = d["aggregate"]
        ov = agg.get("overall", agg)
        un = agg.get("unanswerable", {})
        print(f.split("\\")[-1].split("/")[-1], d["split"],
              {k: c.get(k) for k in ("chunk", "retrieval", "rerank", "reranker", "k", "candidates")})
        print("  ", {k: (round(ov[k], 3) if isinstance(ov.get(k), float) else ov.get(k)) for k in KEYS})
        print("   refusal_accuracy(unanswerable):", un.get("refusal_accuracy"))


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(glob.glob("results/2026*.json")))
