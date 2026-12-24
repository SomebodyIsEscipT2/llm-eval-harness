"""Anthropic (Claude) provider, calling the Messages API directly.

Model IDs may carry an ``anthropic/`` routing prefix (``--model
anthropic/<model-id>``); it is stripped before the request is sent.
Anthropic reports token counts as ``usage.input_tokens`` and
``usage.output_tokens``.

Claude 4.7 and later models (including every Claude 5.x model) return HTTP 400
when ``temperature`` is set to anything but its default, so the harness's
temperature is only sent to the older models that accept it (Claude 3.x and
Claude 4 through 4.6). Newer and unrecognised models get no ``temperature``
and run at Anthropic's default.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Optional

import httpx

from harness.providers import register
from harness.providers.base import (
    Completion,
    Provider,
    ProviderError,
    Usage,
    http_error,
    read_json,
    tls_verify,
)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_TOKENS = 1024
API_VERSION = "2023-06-01"


def normalize_model(model: str) -> str:
    """Strip a leading ``anthropic/`` routing prefix if present."""
    prefix = "anthropic/"
    return model[len(prefix):] if model.startswith(prefix) else model


# claude-sonnet-4-20250514, claude-opus-4-1, claude-haiku-4-5-20251001, ...
_CLAUDE_4_RE = re.compile(r"^claude-(?:opus|sonnet|haiku)-4(?:-(\d{1,2}))?(?:-|$)")


def supports_temperature(model: str) -> bool:
    """True if the model accepts a non-default ``temperature``.

    Only Claude 3.x and Claude 4.0-4.6 do; 4.7+ and 5.x reject it with a 400.
    """
    model = normalize_model(model)
    if model.startswith("claude-3"):
        return True
    m = _CLAUDE_4_RE.match(model)
    if m:
        return m.group(1) is None or int(m.group(1)) <= 6
    return False


@register("anthropic")
class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
        client: Optional[httpx.AsyncClient] = None,
        verify: Any = None,
    ) -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY is not set and no api_key was provided."
            )
        self.api_key = key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None
        self.verify = tls_verify(verify)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout, verify=self.verify)
            self._owns_client = True
        return self._client

    async def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Completion:
        payload: Dict[str, Any] = {
            "model": normalize_model(model or self.model),
            "max_tokens": max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        }
        if supports_temperature(payload["model"]):
            payload["temperature"] = temperature
        if system:
            payload["system"] = system
        payload.update(kwargs)

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }

        client = self._get_client()
        started = time.perf_counter()
        try:
            resp = await client.post(
                f"{self.base_url}/messages", json=payload, headers=headers
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        if resp.status_code >= 400:
            raise http_error(
                resp, f"Anthropic returned {resp.status_code}: {resp.text[:300]}"
            )
        data = read_json(resp, "Anthropic")
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ProviderError(
                f"Unexpected Anthropic response shape: {data}",
                status_code=resp.status_code,
            )
        text = "".join(
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )

        u = data.get("usage") or {}
        prompt_tokens = int(u.get("input_tokens", 0) or 0)
        completion_tokens = int(u.get("output_tokens", 0) or 0)
        return Completion(
            text=text,
            model=data.get("model", payload["model"]),
            usage=Usage(prompt_tokens, completion_tokens, prompt_tokens + completion_tokens),
            latency_ms=latency_ms,
            raw=data,
        )

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
