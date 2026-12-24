"""Provider abstraction: one interface, many LLM backends."""

from __future__ import annotations

import abc
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Usage:
    """Token usage for a single call, when the provider reports it."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.total_tokens + other.total_tokens,
        )


@dataclass
class Completion:
    """A single provider response plus the metadata the harness records."""

    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    cost_usd: Optional[float] = None
    raw: Dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised when a provider call fails.

    ``status_code`` is the HTTP status, or None if there was no response.
    ``retry_after`` is how many seconds the server asked callers to wait.
    The runner uses both to decide whether and when to try again.
    """

    def __init__(
        self,
        message: str = "",
        *,
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def http_error(resp: Any, message: str) -> ProviderError:
    """The ProviderError for an HTTP error response."""
    retry_after = None
    if resp.status_code in (429, 503):
        try:
            seconds = float(resp.headers.get("Retry-After", ""))
        except ValueError:  # missing, or the date form
            seconds = -1.0
        if math.isfinite(seconds) and seconds >= 0:
            retry_after = seconds
    return ProviderError(message, status_code=resp.status_code, retry_after=retry_after)


def read_json(resp: Any, name: str) -> Dict[str, Any]:
    """The JSON object in an HTTP response, or ProviderError if there isn't one.

    A 200 is no guarantee: proxies and gateways answer with HTML error pages.
    """
    try:
        data = resp.json()
    except ValueError as exc:  # not JSON, or not even text
        raise ProviderError(
            f"{name} returned {resp.status_code} with a body that isn't JSON: "
            f"{resp.text[:300]!r}",
            status_code=resp.status_code,
        ) from exc
    if not isinstance(data, dict):
        raise ProviderError(
            f"Unexpected {name} response shape: {str(data)[:300]}",
            status_code=resp.status_code,
        )
    return data


def tls_verify(explicit: Any = None) -> Any:
    """The ``verify`` setting for a provider's HTTP client.

    An explicit value wins. Otherwise HARNESS_TLS_VERIFY decides: an "off"
    word disables verification and anything else is the path of a CA bundle
    (e.g. for a TLS-intercepting proxy). Unset, empty and "on" words mean the
    normal check.
    """
    if explicit is not None:
        return explicit
    env = os.environ.get("HARNESS_TLS_VERIFY", "").strip()
    if env.lower() in ("", "1", "true", "yes", "on"):
        return True
    if env.lower() in ("0", "false", "no", "off"):
        return False
    return env


class Provider(abc.ABC):
    """Base class every backend implements.

    A provider is deliberately small: given a prompt (and optional system
    message), return a ``Completion``. Everything else — scoring, retries
    across cases, reporting — belongs to the harness, not the provider.
    """

    name: str = "provider"

    @abc.abstractmethod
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
        """Return a completion for ``prompt``.

        Implementations must be side-effect free with respect to the
        harness: no retries, no scoring, no persistence.
        """
        raise NotImplementedError

    async def aclose(self) -> None:
        """Release any network resources. Safe to call more than once."""
        return None

    @property
    def models(self) -> List[str]:
        """Models this provider is known to expose. May be empty."""
        return []
