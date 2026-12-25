"""Async runner: execute cases against a provider, record structured results."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Union

from harness.eval_file import Case, EvalSuite
from harness.pricing import estimate
from harness.providers import get as get_provider
from harness.providers.base import Provider, ProviderError, Usage
from harness.scorers import build as build_scorer
from harness.scorers.base import Scorer
from harness.scorers.llm_judge import LlmJudge
from harness.version import __version__

# Longest server-requested wait to honour, so one reply can't stall a run.
MAX_RETRY_AFTER = 30.0

# Raise this when an existing artifact field changes meaning or goes away.
SCHEMA_VERSION = 1

# Shorter keys are placeholders ("none", "x") for servers that don't check
# them; removing those from messages would only garble the text.
MIN_SECRET_LENGTH = 8

UNTAGGED = "(untagged)"


def _percentile(values: List[float], percent: float) -> Optional[float]:
    """Percentile with linear interpolation, or None if there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@dataclass
class CaseResult:
    index: int
    input: str
    expected: Optional[str]
    output: Optional[str]
    passed: bool
    score: float
    detail: Optional[str]
    latency_ms: float
    usage: Usage
    tags: List[str] = field(default_factory=list)
    error: Optional[str] = None
    cost_usd: Optional[float] = None
    judge_model: Optional[str] = None
    judge_usage: Optional[Usage] = None
    response_model: Optional[str] = None  # as named in the provider's reply

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    suite: str
    model: str
    provider: str
    started_at: float
    cases: List[CaseResult]
    judges: List[Dict[str, str]] = field(default_factory=list)
    eval_file: Optional[Dict[str, str]] = None  # name and sha256
    settings: Dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def total_usage(self) -> Usage:
        total = Usage()
        for c in self.cases:
            total = total + c.usage
        return total

    @property
    def total_judge_usage(self) -> Usage:
        total = Usage()
        for c in self.cases:
            total = total + (c.judge_usage or Usage())
        return total

    @property
    def _latencies(self) -> List[float]:
        """Latency of each case the model answered. The others have none."""
        return [c.latency_ms for c in self.cases if c.output is not None]

    @property
    def avg_latency_ms(self) -> Optional[float]:
        """Average latency, or None if the model answered no case."""
        latencies = self._latencies
        return sum(latencies) / len(latencies) if latencies else None

    @property
    def latency_p50_ms(self) -> Optional[float]:
        return _percentile(self._latencies, 50)

    @property
    def latency_p95_ms(self) -> Optional[float]:
        return _percentile(self._latencies, 95)

    @property
    def by_tag(self) -> Dict[str, Dict[str, Any]]:
        """Results per tag, sorted by name; empty if no case has a tag.

        A case counts once under each of its tags.
        """
        if not any(c.tags for c in self.cases):
            return {}
        groups: Dict[str, List[bool]] = {}
        for c in self.cases:
            # YAML tags may be numbers, so compare and sort them as text
            for tag in {str(t) for t in c.tags} or {UNTAGGED}:
                groups.setdefault(tag, []).append(c.passed)
        return {
            tag: {
                "total": len(verdicts),
                "passed": sum(verdicts),
                "pass_rate": sum(verdicts) / len(verdicts),
            }
            for tag, verdicts in sorted(groups.items())
        }

    @property
    def total_cost_usd(self) -> Optional[float]:
        """Sum of per-case costs, or None if the model isn't priced."""
        costs = [c.cost_usd for c in self.cases if c.cost_usd is not None]
        if not costs:
            return None
        return sum(costs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "harness_version": __version__,
            "suite": self.suite,
            "eval_file": self.eval_file,
            "settings": self.settings,
            "model": _without_directory(self.model),
            "provider": self.provider,
            "started_at": self.started_at,
            "judges": self.judges,
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "failed": self.total - self.passed,
                "pass_rate": self.pass_rate,
                "by_tag": self.by_tag,
                "avg_latency_ms": self.avg_latency_ms,
                "latency_p50_ms": self.latency_p50_ms,
                "latency_p95_ms": self.latency_p95_ms,
                "usage": asdict(self.total_usage),
                "judge_usage": asdict(self.total_judge_usage),
                "total_cost_usd": self.total_cost_usd,
            },
            "cases": [c.to_dict() for c in self.cases],
        }


async def _run_case(
    index: int,
    case: Case,
    scorer: Union[Scorer, Exception],
    provider: Provider,
    model: Optional[str],
    sem: asyncio.Semaphore,
    retries: int,
    prices: Optional[Dict[str, Any]] = None,
) -> CaseResult:
    """Run one case. Its failures are recorded on it, never raised.

    ``except Exception`` leaves KeyboardInterrupt and CancelledError alone,
    so stopping a run still works.
    """
    result = CaseResult(
        index=index,
        input=case.input,
        expected=case.expected,
        output=None,
        passed=False,
        score=0.0,
        detail=None,
        latency_ms=0.0,
        usage=Usage(),
        tags=case.tags,
    )
    if isinstance(scorer, Exception):
        result.error = _describe(scorer)
        result.detail = f"invalid scorer: {result.error}"
        return result

    async with sem:
        completion = None
        for attempt in range(retries + 1):
            try:
                completion = await provider.complete(
                    case.input, system=case.system, model=model
                )
                break
            except ProviderError as exc:
                result.error = str(exc)
                if attempt == retries or not _is_temporary(exc):
                    break
                await asyncio.sleep(_retry_wait(exc, attempt))
            except Exception as exc:  # a bug, not an outage: retrying won't help
                result.error = _describe(exc)
                break
        if completion is None:
            result.detail = "provider error"
            return result

        result.error = None  # an earlier attempt may have failed
        result.output = completion.text
        result.response_model = _without_directory(completion.model)
        result.latency_ms = completion.latency_ms
        result.usage = completion.usage
        try:
            result.cost_usd = estimate(
                completion.model, completion.usage, prices, provider=provider.name
            )
            verdict = await scorer.ascore(
                completion.text, case.expected, **{**case.kwargs, "prompt": case.input}
            )
        except Exception as exc:
            result.error = _describe(exc)
            result.detail = f"scoring error: {result.error}"
            return result
        result.passed = verdict.passed
        result.score = verdict.score
        result.detail = verdict.detail
        result.judge_model = verdict.judge_model
        result.judge_usage = verdict.judge_usage
        result.error = verdict.error
        return result


def _is_temporary(exc: ProviderError) -> bool:
    """Whether the same request might work if sent again.

    A 4xx means the request itself was refused (bad key, unknown model), so
    repeating it can't help. The exceptions are timeout, conflict and rate
    limit. No status means a network error.
    """
    status = exc.status_code
    return status is None or status in (408, 409, 429) or not 400 <= status < 500


def _retry_wait(exc: ProviderError, attempt: int) -> float:
    """Seconds to wait: what the server asked for (capped), else backoff."""
    if exc.retry_after is not None:
        return min(exc.retry_after, MAX_RETRY_AFTER)
    return 0.4 * (2**attempt)


def _without_directory(model: Any) -> Any:
    """Local servers may name a model by its absolute path; keep the last part."""
    if isinstance(model, str):
        for path in (PurePosixPath(model), PureWindowsPath(model)):
            if path.is_absolute():
                return path.name
    return model


def _redact(result: CaseResult, providers: List[Provider]) -> None:
    """Remove API keys from a case's messages.

    Error text comes from servers and HTTP libraries, and some of them quote
    the key they were sent.
    """
    for provider in providers:
        key = str(getattr(provider, "api_key", None) or "").strip()
        if len(key) < MIN_SECRET_LENGTH:
            continue
        if result.error:
            result.error = result.error.replace(key, "[redacted]")
        if result.detail:
            result.detail = result.detail.replace(key, "[redacted]")


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _build_scorer(spec: Any) -> Union[Scorer, Exception]:
    """The scorer, or the reason its spec is bad (recorded on that case)."""
    try:
        return build_scorer(spec)
    except ProviderError:
        raise  # an unknown judge provider stops the run before it starts
    except Exception as exc:
        return exc


def _create_judge_provider(judge: LlmJudge) -> Provider:
    try:
        return get_provider(judge.provider_name)()
    except ProviderError as exc:
        raise ProviderError(
            f"can't create the judge provider {judge.provider_name!r} "
            f"for judge model {judge.model!r}: {exc}"
        ) from exc


async def run_suite(
    suite: EvalSuite,
    provider: Provider,
    *,
    model: Optional[str] = None,
    concurrency: int = 4,
    retries: int = 1,
    prices: Optional[Dict[str, Any]] = None,
) -> RunResult:
    """Run every case in ``suite`` against ``provider``.

    Providers for ``llm_judge`` cases are created here, one per backend, and
    closed at the end. If one can't be created this raises ProviderError
    before any model is called.
    """
    started = time.time()
    concurrency = max(1, concurrency)
    sem = asyncio.Semaphore(concurrency)
    scorers = [_build_scorer(c.scorer) for c in suite.cases]
    judges = [s for s in scorers if isinstance(s, LlmJudge)]
    judge_providers: Dict[str, Provider] = {}
    try:
        for judge in judges:
            if judge.provider_name not in judge_providers:
                judge_providers[judge.provider_name] = _create_judge_provider(judge)
            judge.provider = judge_providers[judge.provider_name]
        results = await asyncio.gather(
            *(
                _run_case(i, c, s, provider, model, sem, retries, prices)
                for i, (c, s) in enumerate(zip(suite.cases, scorers))
            )
        )
    finally:
        for judge_provider in judge_providers.values():
            await judge_provider.aclose()
    for result in results:
        _redact(result, [provider, *judge_providers.values()])
    eval_file = None
    if suite.file_name and suite.file_sha256:
        eval_file = {"name": suite.file_name, "sha256": suite.file_sha256}
    used = sorted({(j.model, j.provider_name) for j in judges})
    return RunResult(
        suite=suite.name,
        model=model or getattr(provider, "model", "unknown"),
        provider=provider.name,
        started_at=started,
        cases=list(results),
        judges=[{"model": m, "provider": p} for m, p in used],
        eval_file=eval_file,
        settings={"concurrency": concurrency, "retries": retries},
    )
