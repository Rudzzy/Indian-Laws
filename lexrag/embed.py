import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
import time
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from lexrag.config import (
    BGE_BASE_EMBED_DIM,
    BGE_BASE_EMBED_MODEL,
    BGE_EMBED_DIM,
    BGE_EMBED_MODEL,
    BGE_QUERY_PREFIX,
    CACHE_DIR,
    GEMINI_API_KEY,
    GEMINI_EMBED_DIM,
    GEMINI_EMBED_MODEL,
)
from lexrag.types import EmbedModel

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _get_bge_model(model_name: str = BGE_EMBED_MODEL) -> SentenceTransformer:
    logger.info("Loading local embedding model %s", model_name)
    return SentenceTransformer(model_name)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def _embed_cache_path(model: str, is_query: bool, text: str) -> Path:
    payload = json.dumps({"model": model, "is_query": is_query, "text": text}, ensure_ascii=False)
    key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return CACHE_DIR / "embed" / model / f"{key}.npy"


def _is_retryable_embed_err(exc: BaseException) -> bool:
    msg = str(exc)
    return "PerDay" not in msg and "GenerateRequestsPerDay" not in msg


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_exception(_is_retryable_embed_err),
)
def _call_gemini_embed(texts: list[str], is_query: bool) -> np.ndarray:
    from google import genai
    from google.genai import types as genai_types

    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set")
    client = genai.Client(api_key=GEMINI_API_KEY)
    task_type = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
    resp = client.models.embed_content(
        model=GEMINI_EMBED_MODEL,
        contents=texts,
        config=genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=GEMINI_EMBED_DIM,
        ),
    )
    vecs = np.array([e.values for e in resp.embeddings], dtype=np.float32)
    return _l2_normalize(vecs)


def embed_texts(
    texts: list[str],
    model: EmbedModel,
    is_query: bool,
    batch_size: int = 64,
) -> np.ndarray:
    """Embed texts using 'bge', 'bge_base', or 'gemini', with SHA256 disk caching and L2 normalization."""
    dim = {"bge": BGE_EMBED_DIM, "bge_base": BGE_BASE_EMBED_DIM, "gemini": GEMINI_EMBED_DIM}[model]
    if not texts:
        return np.zeros((0, dim), dtype=np.float32)

    results: list[Optional[np.ndarray]] = [None] * len(texts)
    missing_indices: list[int] = []
    cache_hits = 0

    for idx, t in enumerate(texts):
        cpath = _embed_cache_path(model, is_query, t)
        if cpath.exists():
            results[idx] = np.load(cpath)
            cache_hits += 1
        else:
            missing_indices.append(idx)

    if missing_indices:
        missing_texts = [texts[i] for i in missing_indices]
        if model in {"bge", "bge_base"}:
            st_name = BGE_EMBED_MODEL if model == "bge" else BGE_BASE_EMBED_MODEL
            st = _get_bge_model(st_name)
            inputs = [f"{BGE_QUERY_PREFIX}{t}" for t in missing_texts] if is_query else missing_texts
            computed = st.encode(
                inputs,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            computed = _l2_normalize(np.asarray(computed, dtype=np.float32))
        elif model == "gemini":
            # Free tier: 30,000 TPM / 1,000 RPD (each item in batch counts as 1 request).
            # Save each batch to disk cache immediately so partial runs are resumable.
            gem_batch = 32
            batches: list[np.ndarray] = []
            total_batches = (len(missing_texts) + gem_batch - 1) // gem_batch
            for b_idx, start in enumerate(range(0, len(missing_texts), gem_batch), 1):
                if b_idx > 1:
                    time.sleep(22.0)
                if total_batches > 1 and (b_idx % 5 == 0 or b_idx == total_batches):
                    logger.info("Gemini embed batch %d/%d", b_idx, total_batches)
                batch_vecs = _call_gemini_embed(missing_texts[start : start + gem_batch], is_query)
                batches.append(batch_vecs)
                for offset in range(len(batch_vecs)):
                    orig_idx = missing_indices[start + offset]
                    vec = batch_vecs[offset]
                    results[orig_idx] = vec
                    cpath = _embed_cache_path(model, is_query, texts[orig_idx])
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cpath, vec)
            computed = np.vstack(batches)
        else:
            raise ValueError(f"Unknown embed model: {model}")

        for pos, orig_idx in enumerate(missing_indices):
            vec = computed[pos]
            results[orig_idx] = vec
            cpath = _embed_cache_path(model, is_query, texts[orig_idx])
            cpath.parent.mkdir(parents=True, exist_ok=True)
            np.save(cpath, vec)

    logger.info(
        "embed_texts model=%s is_query=%s total=%d cache_hits=%d computed=%d",
        model,
        is_query,
        len(texts),
        cache_hits,
        len(missing_indices),
    )
    return _l2_normalize(np.vstack([r for r in results if r is not None]))
