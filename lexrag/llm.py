import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

from google import genai
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from lexrag.config import CACHE_DIR, GEMINI_API_KEY

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _cache_key(model: str, prompt: str, system: str, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {"model": model, "prompt": prompt, "system": system, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_exception_type(Exception),
)
def _call_api(
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    response_mime_type: Optional[str],
) -> dict[str, Any]:
    client = _get_client()
    cfg = genai_types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system or None,
        response_mime_type=response_mime_type,
    )
    resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
    text = resp.text or ""
    usage = getattr(resp, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def generate_text(
    model: str,
    prompt: str,
    system: str = "",
    temperature: float = 0.2,
    response_mime_type: Optional[str] = None,
) -> dict[str, Any]:
    """Call Gemini with disk caching by SHA256(model, prompt, params), retries, and token logging."""
    params = {"temperature": temperature, "response_mime_type": response_mime_type}
    key = _cache_key(model, prompt, system, params)
    cache_dir = CACHE_DIR / "llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{key}.json"

    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data["cache_hit"] = True
        logger.debug("LLM cache hit %s", key[:12])
        return data

    result = _call_api(
        model=model,
        prompt=prompt,
        system=system,
        temperature=temperature,
        response_mime_type=response_mime_type,
    )
    result["cache_hit"] = False
    cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "LLM call model=%s prompt_tokens=%d completion_tokens=%d",
        model,
        result["prompt_tokens"],
        result["completion_tokens"],
    )
    return result
