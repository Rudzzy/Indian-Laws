"""Clean retrieval+rerank latency (no cache, model pre-loaded), first N answerable dev questions.

Run on an otherwise idle machine; writes results/latency_retrieval.json.
"""
import json
import logging
import time

import numpy as np

from eval.dataset import load_split
from lexrag.config import CONFIGS_DIR, EVAL_DIR, RESULTS_DIR
from lexrag.retrieve import bm25_search, dense_search, hybrid_search
from lexrag.retrieve.rerank import _get_reranker, rerank, reranker_model_name
from lexrag.types import Config

N = 10
CONFIGS = ["c1", "c2", "c3"]


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    qs = [i.question for i in load_split(EVAL_DIR / "dev.jsonl") if i.answerable][:N]
    out: dict[str, dict] = {}
    for name in CONFIGS:
        cfg = Config(**json.loads((CONFIGS_DIR / f"{name}.json").read_text(encoding="utf-8")))
        search = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search}[cfg.retrieval]
        mname = reranker_model_name(cfg.reranker)
        n = cfg.candidates if cfg.rerank else cfg.k
        if cfg.rerank:
            _get_reranker(mname)  # exclude model load time
        search(qs[0], cfg, n)  # warm embedder / BM25
        lat = []
        for q in qs:
            t0 = time.perf_counter()
            cands = search(q, cfg, n)
            if cfg.rerank:
                rerank(q, cands, top=cfg.k, use_cache=False, model_name=mname)
            lat.append((time.perf_counter() - t0) * 1000.0)
        out[name] = {"config": cfg.model_dump(), "n_queries": len(lat),
                     "mean_ms": float(np.mean(lat)), "p95_ms": float(np.percentile(lat, 95))}
        print(name, round(out[name]["mean_ms"]), "ms mean", flush=True)
    (RESULTS_DIR / "latency_retrieval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
