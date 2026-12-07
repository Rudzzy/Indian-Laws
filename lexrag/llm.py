from collections import defaultdict, deque
import hashlib
import json
import logging
import time
from typing import Any, Optional

from google import genai
from google.genai import types as genai_types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from lexrag.config import CACHE_DIR, GEMINI_API_KEY

logger = logging.getLogger(__name__)

_client: Optional[genai.Client] = None
_CALL_TIMESTAMPS: dict[str, deque[float]] = defaultdict(deque)


def _rpm_limit_for_model(model: str) -> int:
    """Conservative free-tier RPM budget (stays under 5 RPM Pro/3.x Flash, 10 RPM 2.5 Flash)."""
    ml = model.lower()
    if "pro" in ml or "3." in ml:
        return 4
    return 9


def _throttle(model: str) -> float:
    """Sliding-window throttle over a 62-second window on live API calls. Returns seconds slept."""
    limit = _rpm_limit_for_model(model)
    window = 62.0
    q = _CALL_TIMESTAMPS[model]
    slept = 0.0
    now = time.monotonic()
    while q and now - q[0] >= window:
        q.popleft()
    if len(q) >= limit:
        sleep_s = window - (now - q[0]) + 0.1
        if sleep_s > 0:
            logger.info("Throttling %s for %.1fs to stay under %d RPM free-tier limit", model, sleep_s, limit)
            time.sleep(sleep_s)
            slept = sleep_s
        now = time.monotonic()
        while q and now - q[0] >= window:
            q.popleft()
    q.append(time.monotonic())
    return slept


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


def _is_retryable_api_error(exc: BaseException) -> bool:
    """Retry transient rate limits / 5xx errors, but fail fast on daily quota exhaustion."""
    msg = str(exc)
    if "PerDay" in msg or "GenerateRequestsPerDay" in msg:
        return False
    return True


@retry(
    reraise=True,
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=60),
    retry=retry_if_exception(_is_retryable_api_error),
)
def _call_api_raw(
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    response_mime_type: Optional[str],
) -> dict[str, Any]:
    slept_s = _throttle(model)
    client = _get_client()
    cfg = genai_types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system or None,
        response_mime_type=response_mime_type,
    )
    try:
        resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
    except Exception as exc:
        if not _is_retryable_api_error(exc):
            raise RuntimeError(f"Non-retryable daily quota exhausted for {model}: {exc}") from exc
        raise
    text = resp.text or ""
    usage = getattr(resp, "usage_metadata", None)
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "throttle_ms": round(slept_s * 1000.0, 2),
    }


def _call_api(
    model: str,
    prompt: str,
    system: str,
    temperature: float,
    response_mime_type: Optional[str],
) -> dict[str, Any]:
    return _call_api_raw(model, prompt, system, temperature, response_mime_type)


def generate_text(
    model: str,
    prompt: str,
    system: str = "",
    temperature: float = 0.2,
    response_mime_type: Optional[str] = None,
) -> dict[str, Any]:
    """Call Gemini with disk caching by SHA256(model, prompt, params), RPM throttling, retries, and token logging."""
    params = {"temperature": temperature, "response_mime_type": response_mime_type}
    key = _cache_key(model, prompt, system, params)
    cache_dir = CACHE_DIR / "llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{key}.json"

    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data["cache_hit"] = True
        data["throttle_ms"] = 0.0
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
