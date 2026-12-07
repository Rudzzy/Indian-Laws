import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from eval.run_eval import run_evaluation
from lexrag.config import CONFIGS_DIR, RESULTS_DIR
from lexrag.index import _build_index_with_stats
from lexrag.types import Config

logger = logging.getLogger(__name__)


def _cfg_key(cfg_dict: dict[str, Any], retrieval_only: bool) -> dict[str, Any]:
    d = dict(cfg_dict)
    if d.get("reranker") == "bge_reranker":
        d.pop("reranker", None)
    if retrieval_only:
        d.pop("prompt_version", None)
    return d


def _find_existing_result(cfg: Config, retrieval_only: bool) -> dict[str, Any] | None:
    """Return existing results payload from results/ matching cfg and retrieval_only, if any."""
    if not RESULTS_DIR.exists():
        return None
    target_cfg = _cfg_key(cfg.model_dump(), retrieval_only)
    for p in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        if p.name.startswith("test_run_"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if (
            data.get("retrieval_only") == retrieval_only
            and not data.get("generate_only", False)
            and _cfg_key(data.get("config", {}), retrieval_only) == target_cfg
        ):
            data["output_path"] = str(p)
            return data
    return None


def _hit_ids(payload: dict[str, Any]) -> set[str]:
    return {
        r["id"]
        for r in payload["per_item"]
        if r["answerable"] and r["retrieval_metrics"].get("recall_at_k_any", 0.0) > 0.0
    }


def _primary_score(agg: dict[str, Any]) -> tuple[float, float, float]:
    return (
        agg.get("recall_at_k_any") or 0.0,
        agg.get("mrr") or 0.0,
        agg.get("recall_at_k_all") or 0.0,
    )


def _short_cfg(cfg: Config) -> str:
    return f"{cfg.chunk}|hdr={int(cfg.header)}|{cfg.embed}|{cfg.retrieval}|rr={int(cfg.rerank)}|c={cfg.candidates}|k={cfg.k}"


def run_ablations(
    ablations_path: Path = CONFIGS_DIR / "ablations.yaml",
    retrieval_only: bool = True,
    skip_gemini_embed: bool = False,
) -> list[dict[str, Any]]:
    """Run T15 one-factor-at-a-time ablations chaining best retrieval variant from A to E."""
    spec = yaml.safe_load(ablations_path.read_text(encoding="utf-8"))
    base_cfg = Config()
    baseline_res = _find_existing_result(base_cfg, retrieval_only)
    if baseline_res is None:
        _build_index_with_stats(base_cfg.chunk, base_cfg.embed, base_cfg.header)
        baseline_res = run_evaluation("dev", base_cfg, retrieval_only=retrieval_only)
    baseline_hits = _hit_ids(baseline_res)

    summary_rows: list[dict[str, Any]] = []
    chain_base = base_cfg
    chain_base_hits = baseline_hits

    for exp in spec["experiments"]:
        exp_name = exp["name"]
        best_cfg = chain_base
        best_hits = chain_base_hits
        best_score = (-1.0, -1.0, -1.0)
        chain_label = _short_cfg(chain_base)
        print(f"\n==================== {exp_name} (chain_base={chain_label}) ====================", flush=True)

        for var in exp["variants"]:
            if "field" in exp:
                if exp["field"] == "embed" and var == "gemini" and skip_gemini_embed:
                    print("  [SKIP] embed=gemini (--skip-gemini-embed)", flush=True)
                    continue
                cfg = chain_base.model_copy(update={exp["field"]: var})
                var_label = f"{exp['field']}={var}"
            else:
                cfg = chain_base.model_copy(update=var)
                var_label = f"rerank={cfg.rerank},cands={cfg.candidates}"

            res = _find_existing_result(cfg, retrieval_only)
            reused = res is not None
            if res is None:
                total_chunks, newly_indexed = _build_index_with_stats(cfg.chunk, cfg.embed, cfg.header)
                if cfg.embed == "gemini" and newly_indexed > 0:
                    est_batches = (newly_indexed + 31) // 32
                    print(
                        f"  [Gemini Embed] Built {newly_indexed}/{total_chunks} chunks (~{est_batches} API batches)",
                        flush=True,
                    )
                res = run_evaluation("dev", cfg, retrieval_only=retrieval_only)

            agg = res["aggregate"]
            hits = _hit_ids(res)
            gained_base = sorted(hits - baseline_hits)
            lost_base = sorted(baseline_hits - hits)
            gained_chain = sorted(hits - chain_base_hits)
            lost_chain = sorted(chain_base_hits - hits)
            sec_per_q = (agg.get("latency_mean_ms") or 0.0) / 1000.0

            print(
                f"  [{var_label:24s}] {'(reused)' if reused else '(fresh) '} "
                f"r@5_any={agg['recall_at_k_any']:.4f} r@5_all={agg['recall_at_k_all']:.4f} "
                f"MRR={agg['mrr']:.4f} nDCG@10={agg['ndcg_at_10']:.4f} sec/q={sec_per_q:.3f}",
                flush=True,
            )
            print(
                f"    vs chain_base: gained ({len(gained_chain)}): {gained_chain} | lost ({len(lost_chain)}): {lost_chain}",
                flush=True,
            )

            summary_rows.append(
                {
                    "experiment": exp_name,
                    "chain_base": chain_label,
                    "variant": var_label,
                    "chunk": cfg.chunk,
                    "header": cfg.header,
                    "embed": cfg.embed,
                    "retrieval": cfg.retrieval,
                    "rerank": cfg.rerank,
                    "candidates": cfg.candidates,
                    "k": cfg.k,
                    "recall_at_5_any": round(agg["recall_at_k_any"], 4),
                    "recall_at_5_all": round(agg["recall_at_k_all"], 4),
                    "mrr": round(agg["mrr"], 4),
                    "ndcg_at_10": round(agg["ndcg_at_10"], 4),
                    "sec_per_query": round(sec_per_q, 4),
                    "gained_vs_chain_base": ",".join(gained_chain),
                    "lost_vs_chain_base": ",".join(lost_chain),
                    "gained_vs_baseline": ",".join(gained_base),
                    "lost_vs_baseline": ",".join(lost_base),
                    "result_file": Path(res["output_path"]).name,
                }
            )

            sc = _primary_score(agg)
            if sc > best_score:
                best_score = sc
                best_cfg = cfg
                best_hits = hits

        if exp.get("pin_chain_base"):
            print("  (pin_chain_base: variants reported, chain base unchanged)", flush=True)
        else:
            chain_base = best_cfg
            chain_base_hits = best_hits
        print(f"  -> Selected base for next experiment: {chain_base.model_dump()}", flush=True)

    out_csv = RESULTS_DIR / "ablations_summary.csv"
    if summary_rows:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        print(f"\nSaved ablation summary to {out_csv}", flush=True)
    return summary_rows


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run T15 ablations")
    parser.add_argument("--retrieval-only", action="store_true", default=True)
    parser.add_argument("--skip-gemini-embed", action="store_true")
    args = parser.parse_args()

    run_ablations(retrieval_only=args.retrieval_only, skip_gemini_embed=args.skip_gemini_embed)
