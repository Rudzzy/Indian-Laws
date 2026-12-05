import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from lexrag.config import (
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


@lru_cache(maxsize=1)
def _get_bge_model() -> SentenceTransformer:
    logger.info("Loading local embedding model %s", BGE_EMBED_MODEL)
    return SentenceTransformer(BGE_EMBED_MODEL)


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


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_exception_type(Exception),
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
    """Embed texts using 'bge' or 'gemini', with SHA256 disk caching and L2 normalization."""
    dim = BGE_EMBED_DIM if model == "bge" else GEMINI_EMBED_DIM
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
        if model == "bge":
            st = _get_bge_model()
            inputs = [f"{BGE_QUERY_PREFIX}{t}" for t in missing_texts] if is_query else missing_texts
            computed = st.encode(
                inputs,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            computed = _l2_normalize(np.asarray(computed, dtype=np.float32))
        elif model == "gemini":
            batches: list[np.ndarray] = []
            for start in range(0, len(missing_texts), batch_size):
                batches.append(_call_gemini_embed(missing_texts[start : start + batch_size], is_query))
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
