import argparse
import json
from pathlib import Path
import sys

from eval.dataset import load_split
from eval.metrics import mrr, ndcg_at_10, recall_at_k_all, recall_at_k_any
from lexrag.config import EVAL_DIR, RESULTS_DIR
from lexrag.types import Config, Retrieved

DEFAULT_SNAPSHOT = EVAL_DIR / "smoke_retrieved_baseline.json"
DEFAULT_THRESHOLD = 0.6333
N_SMOKE_QUESTIONS = 15


def export_snapshot(
    results_json: Path = RESULTS_DIR / "20261206T181153Z_5d66e88b.json",
    out_path: Path = DEFAULT_SNAPSHOT,
    n: int = N_SMOKE_QUESTIONS,
) -> Path:
    """Export top-k retrieved section stubs for the first n answerable dev items."""
    items = [it for it in load_split(EVAL_DIR / "dev.jsonl") if it.answerable][:n]
    res = json.loads(results_json.read_text(encoding="utf-8"))
    per_item = {r["id"]: r for r in res["per_item"]}
    snapshot = {
        "source_results": results_json.name,
        "config": res["config"],
        "n_questions": len(items),
        "items": {
            it.id: per_item[it.id]["retrieved_sections"]
            for it in items
        },
    }
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return out_path


def run_smoke_eval(
    mode: str = "cached",
    threshold: float = DEFAULT_THRESHOLD,
    snapshot_path: Path = DEFAULT_SNAPSHOT,
    n: int = N_SMOKE_QUESTIONS,
) -> dict[str, float]:
    """Run retrieval-only smoke eval on the first n answerable dev questions."""
    items = [it for it in load_split(EVAL_DIR / "dev.jsonl") if it.answerable][:n]
    cfg = Config()

    if mode == "cached":
        snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
        cached_items = snap["items"]
    elif mode == "live":
        from lexrag.retrieve import dense_search
        cached_items = {}
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    r5_any_list: list[float] = []
    r5_all_list: list[float] = []
    mrr_list: list[float] = []
    ndcg_list: list[float] = []

    for it in items:
        if mode == "cached":
            retrieved = [
                Retrieved(
                    chunk_id=idx,
                    score=float(r["score"]),
                    doc_id=r["doc_id"],
                    act=r["doc_id"],
                    section_no=r["section_no"],
                    text="",
                    header="",
                )
                for idx, r in enumerate(cached_items[it.id], 1)
            ]
        else:
            retrieved = dense_search(it.question, cfg, cfg.k)

        r5_any_list.append(recall_at_k_any(retrieved, it.gold_sections, cfg.k))
        r5_all_list.append(recall_at_k_all(retrieved, it.gold_sections, cfg.k))
        mrr_list.append(mrr(retrieved, it.gold_sections))
        ndcg_list.append(ndcg_at_10(retrieved, it.gold_sections))

    metrics = {
        "n": float(len(items)),
        "recall_at_5_any": sum(r5_any_list) / len(r5_any_list),
        "recall_at_5_all": sum(r5_all_list) / len(r5_all_list),
        "mrr": sum(mrr_list) / len(mrr_list),
        "ndcg_at_10": sum(ndcg_list) / len(ndcg_list),
        "threshold": threshold,
    }
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T19 CI retrieval-only smoke eval (15 dev answerable)")
    parser.add_argument("--mode", choices=["cached", "live"], default="cached")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--export-snapshot", action="store_true")
    args = parser.parse_args()

    if args.export_snapshot:
        p = export_snapshot()
        print(f"Exported smoke snapshot to {p}")

    out = run_smoke_eval(mode=args.mode, threshold=args.threshold)
    print(
        f"Smoke eval ({args.mode}, n={int(out['n'])}): "
        f"recall@5_any={out['recall_at_5_any']:.4f} "
        f"recall@5_all={out['recall_at_5_all']:.4f} "
        f"MRR={out['mrr']:.4f} "
        f"nDCG@10={out['ndcg_at_10']:.4f} "
        f"(threshold={out['threshold']:.4f})"
    )
    if out["recall_at_5_any"] < out["threshold"]:
        print(
            f"FAIL: recall@5_any ({out['recall_at_5_any']:.4f}) < threshold ({out['threshold']:.4f})",
            file=sys.stderr,
        )
        sys.exit(1)
    print("PASS")
