import argparse
import json
import time

from lexrag.generate import generate_answer
from lexrag.retrieve import hybrid_search, bm25_search, dense_search, rerank
from lexrag.retrieve.rerank import reranker_model_name
from lexrag.types import Answer, Config


def answer(question: str, cfg: Config | None = None) -> Answer:
    """End-to-end RAG pipeline: retrieve (+ optional rerank) and generate cited answer."""
    cfg = cfg or Config()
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

    t2 = time.perf_counter()
    gen = generate_answer(question, retrieved, cfg)
    t_gen = (time.perf_counter() - t2) * 1000.0
    t_tot = (time.perf_counter() - t0) * 1000.0
    throttle_ms = float(gen.get("throttle_ms", 0.0))

    return Answer(
        question=question,
        answer=gen["answer"],
        refused=gen["refused"],
        partial=gen.get("partial", False),
        citations=gen["citations"],
        retrieved=retrieved,
        latency_ms={
            "retrieve": round(t_ret, 2),
            "rerank": round(t_rerank, 2),
            "generate": round(t_gen, 2),
            "throttle": round(throttle_ms, 2),
            "api_generate": round(max(0.0, t_gen - throttle_ms), 2),
            "total": round(t_tot, 2),
            "total_no_throttle": round(max(0.0, t_tot - throttle_ms), 2),
        },
        tokens={
            "prompt": gen["prompt_tokens"],
            "completion": gen["completion_tokens"],
        },
        config=cfg,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask LexRAG a question over Indian statutes")
    parser.add_argument("question", type=str, help="Question to answer")
    parser.add_argument("--retrieval", choices=["dense", "bm25", "hybrid"], default="dense")
    parser.add_argument("--rerank", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--prompt", type=str, default="answer_v1")
    args = parser.parse_args()

    cfg = Config(retrieval=args.retrieval, rerank=args.rerank, k=args.k, prompt_version=args.prompt)
    res = answer(args.question, cfg)
    print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))
