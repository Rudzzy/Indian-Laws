import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np

from eval.dataset import load_split
from eval.judge import citation_metrics, evaluate_answer
from eval.metrics import mrr, ndcg_at_10, recall_at_k_all, recall_at_k_any
from lexrag.config import CACHE_DIR, EVAL_DIR, GENERATOR_MODEL, GENERATOR_TEMPERATURE, JUDGE_MODEL, RESULTS_DIR
from lexrag.pipeline import answer
from lexrag.retrieve import bm25_search, dense_search, hybrid_search, rerank
from lexrag.retrieve.rerank import reranker_model_name
from lexrag.types import Config

logger = logging.getLogger(__name__)

# Guardrail: --split test is refused unless run_final.py sets _ALLOW_TEST_SPLIT = True
_ALLOW_TEST_SPLIT = False


def _mean(vals: list[float]) -> Optional[float]:
    return sum(vals) / len(vals) if vals else None


def _config_hash(cfg: Config, retrieval_only: bool, generate_only: bool) -> str:
    cfg_d = cfg.model_dump()
    if cfg_d.get("reranker") == "bge_reranker":
        cfg_d.pop("reranker", None)
    payload = json.dumps(
        {"cfg": cfg_d, "retrieval_only": retrieval_only, "generate_only": generate_only},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def _retrieve_with_timing(question: str, cfg: Config) -> tuple[list, dict[str, float]]:
    t0 = time.perf_counter()
    n = cfg.candidates if cfg.rerank else cfg.k
    if cfg.retrieval == "dense":
        cands = dense_search(question, cfg, n)
    elif cfg.retrieval == "bm25":
        cands = bm25_search(question, cfg, n)
    elif cfg.retrieval == "hybrid":
        cands = hybrid_search(question, cfg, n)
    else:
        raise ValueError(f"Unknown retrieval mode: {cfg.retrieval}")
    t_ret = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    if cfg.rerank:
        retrieved = rerank(question, cands, top=cfg.k, model_name=reranker_model_name(cfg.reranker))
        t_rerank = (time.perf_counter() - t1) * 1000.0
    else:
        retrieved = cands[: cfg.k]
        t_rerank = 0.0
    t_tot = (time.perf_counter() - t0) * 1000.0
    return retrieved, {
        "retrieve": round(t_ret, 2),
        "rerank": round(t_rerank, 2),
        "generate": 0.0,
        "throttle": 0.0,
        "api_generate": 0.0,
        "total": round(t_tot, 2),
        "total_no_throttle": round(t_tot, 2),
    }


def _aggregate_subset(
    rows: list[dict[str, Any]],
    retrieval_only: bool,
    generate_only: bool,
) -> dict[str, Any]:
    ans_rows = [r for r in rows if r["answerable"]]
    unans_rows = [r for r in rows if not r["answerable"]]
    latencies = [r["latency_ms"]["total"] for r in rows]
    api_latencies = [r["latency_ms"].get("total_no_throttle", r["latency_ms"]["total"]) for r in rows]
    tot_tokens = [r["tokens"]["prompt"] + r["tokens"]["completion"] for r in rows]

    agg: dict[str, Any] = {
        "n_total": len(rows),
        "n_answerable": len(ans_rows),
        "n_unanswerable": len(unans_rows),
        "recall_at_k_any": _mean([r["retrieval_metrics"]["recall_at_k_any"] for r in ans_rows]),
        "recall_at_k_all": _mean([r["retrieval_metrics"]["recall_at_k_all"] for r in ans_rows]),
        "mrr": _mean([r["retrieval_metrics"]["mrr"] for r in ans_rows]),
        "ndcg_at_10": _mean([r["retrieval_metrics"]["ndcg_at_10"] for r in ans_rows]),
        "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
        "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "api_latency_mean_ms": float(np.mean(api_latencies)) if api_latencies else 0.0,
        "api_latency_p95_ms": float(np.percentile(api_latencies, 95)) if api_latencies else 0.0,
        "total_prompt_tokens": sum(r["tokens"]["prompt"] for r in rows),
        "total_completion_tokens": sum(r["tokens"]["completion"] for r in rows),
        "tokens_per_query": _mean([float(t) for t in tot_tokens]) if rows else 0.0,
    }
    if not retrieval_only:
        agg.update(
            {
                "citation_validity": _mean(
                    [r["judge_metrics"]["citation_validity"] for r in rows if r["judge_metrics"].get("citation_validity") is not None]
                ),
                "citation_precision": _mean(
                    [r["judge_metrics"]["citation_precision"] for r in rows if r["judge_metrics"].get("citation_precision") is not None]
                ),
                "refusal_accuracy": _mean(
                    [r["judge_metrics"]["refusal_accuracy"] for r in unans_rows if r["judge_metrics"].get("refusal_accuracy") is not None]
                ),
                "false_refusal_rate": _mean(
                    [r["judge_metrics"]["false_refusal_rate"] for r in ans_rows if r["judge_metrics"].get("false_refusal_rate") is not None]
                ),
                "partial_rate": _mean(
                    [1.0 if r["answer"].get("partial") else 0.0 for r in rows]
                ),
            }
        )
    if not retrieval_only and not generate_only:
        agg.update(
            {
                "correctness": _mean(
                    [r["judge_metrics"]["correctness"] for r in ans_rows if r["judge_metrics"].get("correctness") is not None]
                ),
                "faithfulness": _mean(
                    [r["judge_metrics"]["faithfulness"] for r in rows if r["judge_metrics"].get("faithfulness") is not None]
                ),
                "judge_errors": sum(r["judge_metrics"].get("judge_errors", 0) for r in rows),
            }
        )
    return agg


def run_evaluation(
    split: str,
    cfg: Config,
    retrieval_only: bool = False,
    generate_only: bool = False,
    output_path: Optional[Path] = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run resumable evaluation on dev (or test only via run_final.py) and save results JSON."""
    if split == "test" and not _ALLOW_TEST_SPLIT:
        raise PermissionError("--split test is refused unless called from eval/run_final.py")
    if split not in {"dev", "test"}:
        raise ValueError(f"Invalid split: {split}")
    if retrieval_only and generate_only:
        raise ValueError("Cannot set both retrieval_only and generate_only")

    items = load_split(EVAL_DIR / f"{split}.jsonl")
    chash = _config_hash(cfg, retrieval_only, generate_only)
    ckpt_dir = CACHE_DIR / "eval"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{split}_{chash}.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if resume and ckpt_path.exists():
        for line in ckpt_path.open("r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                completed[rec["id"]] = rec

    remaining_items = [it for it in items if it.id not in completed]
    if not retrieval_only:
        rem_ans = sum(1 for it in remaining_items if it.answerable)
        est_gen = len(remaining_items)
        est_judge = 0 if generate_only else rem_ans * 2
        est_total = est_gen + est_judge
        print(
            f"[Resume] {len(completed)}/{len(items)} items already checkpointed. "
            f"Remaining: {len(remaining_items)} items -> "
            f"Call estimate: up to {est_gen} gen + {est_judge} judge = {est_total} max API calls (cached calls take 0).",
            flush=True,
        )

    calls_used_session = 0
    mode_tag = "retrieval" if retrieval_only else ("gen_only" if generate_only else "full")
    with ckpt_path.open("a", encoding="utf-8") as ckpt_f:
        for idx, it in enumerate(items, 1):
            if it.id in completed:
                continue

            if retrieval_only:
                retrieved, lat = _retrieve_with_timing(it.question, cfg)
                tokens = {"prompt": 0, "completion": 0}
                ans_dict: dict[str, Any] = {}
                judge_res: dict[str, Any] = {}
            elif generate_only:
                ans = answer(it.question, cfg)
                retrieved = ans.retrieved
                lat = ans.latency_ms
                tokens = ans.tokens
                c_met = citation_metrics(ans, it)
                judge_res = {
                    "citation_validity": c_met["citation_validity"],
                    "citation_precision": c_met["citation_precision"],
                    "refusal_accuracy": (1.0 if ans.refused else 0.0) if not it.answerable else None,
                    "false_refusal_rate": (1.0 if ans.refused else 0.0) if it.answerable else None,
                    "judge_errors": 0,
                    "api_calls": 0,
                }
                if lat.get("api_generate", 0.0) > 0 and lat.get("throttle", 0.0) >= 0:
                    # approximate live gen calls from cache miss? Tracked via llm.py logs; keep count
                    calls_used_session += 1
                ans_dict = {
                    "answer": ans.answer,
                    "refused": ans.refused,
                    "partial": ans.partial,
                    "citations": ans.citations,
                }
            else:
                ans = answer(it.question, cfg)
                retrieved = ans.retrieved
                lat = ans.latency_ms
                tokens = ans.tokens
                judge_res = evaluate_answer(ans, it)
                calls_used_session += (1 if tokens["prompt"] > 0 else 0) + judge_res.get("api_calls", 0)
                ans_dict = {
                    "answer": ans.answer,
                    "refused": ans.refused,
                    "partial": ans.partial,
                    "citations": ans.citations,
                }

            ret_metrics: dict[str, float] = {}
            if it.answerable:
                ret_metrics = {
                    "recall_at_k_any": recall_at_k_any(retrieved, it.gold_sections, cfg.k),
                    "recall_at_k_all": recall_at_k_all(retrieved, it.gold_sections, cfg.k),
                    "mrr": mrr(retrieved, it.gold_sections),
                    "ndcg_at_10": ndcg_at_10(retrieved, it.gold_sections),
                }

            rec = {
                "id": it.id,
                "type": it.type,
                "answerable": it.answerable,
                "gold_sections": it.gold_sections,
                "retrieved_sections": [
                    {"doc_id": r.doc_id, "section_no": r.section_no, "score": r.score}
                    for r in retrieved
                ],
                "retrieval_metrics": ret_metrics,
                "answer": ans_dict,
                "judge_metrics": judge_res,
                "latency_ms": lat,
                "tokens": tokens,
            }
            completed[it.id] = rec
            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt_f.flush()

            if not retrieval_only or idx % 10 == 0 or idx == len(items):
                rem_items = len(items) - len(completed)
                logger.info(
                    "Eval [%s/%s/%s]: %d/%d done (remaining=%d, session_calls=%d)",
                    split,
                    cfg.retrieval,
                    mode_tag,
                    len(completed),
                    len(items),
                    rem_items,
                    calls_used_session,
                )

    per_item = [completed[it.id] for it in items]
    by_type_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_item:
        by_type_rows[r["type"]].append(r)

    aggregate = _aggregate_subset(per_item, retrieval_only=retrieval_only, generate_only=generate_only)
    aggregate["by_type"] = {
        t: _aggregate_subset(rows, retrieval_only=retrieval_only, generate_only=generate_only)
        for t, rows in sorted(by_type_rows.items())
    }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "split": split,
        "retrieval_only": retrieval_only,
        "generate_only": generate_only,
        "config": cfg.model_dump(),
        "prompt_versions": {
            "answer": cfg.prompt_version,
            "judge_faithfulness": "judge_faithfulness_v1",
            "judge_correctness": "judge_correctness_v1",
        },
        "models": {
            "generator": GENERATOR_MODEL,
            "generator_temperature": GENERATOR_TEMPERATURE,
            "judge": JUDGE_MODEL,
            "embed": cfg.embed,
        },
        "aggregate": aggregate,
        "per_item": per_item,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = RESULTS_DIR / f"{payload['timestamp_utc']}_{chash}.json"
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    payload["output_path"] = str(output_path)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run LexRAG evaluation")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = Config.model_validate_json(args.config.read_text(encoding="utf-8"))
    res = run_evaluation(
        split=args.split,
        cfg=cfg,
        retrieval_only=args.retrieval_only,
        generate_only=args.generate_only,
        resume=not args.no_resume,
    )
    print("Saved:", res["output_path"])
    print(json.dumps(res["aggregate"], indent=2))
