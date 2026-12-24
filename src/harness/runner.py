"""Async runner: execute cases against a provider, record structured results."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

from harness.eval_file import Case, EvalSuite
from harness.pricing import estimate
from harness.providers import get as get_provider
from harness.providers.base import Provider, ProviderError, Usage
from harness.scorers import build as build_scorer
from harness.scorers.base import Scorer
from harness.scorers.llm_judge import LlmJudge

# Longest server-requested wait to honour, so one reply can't stall a run.
MAX_RETRY_AFTER = 30.0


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
    def avg_latency_ms(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.latency_ms for c in self.cases) / len(self.cases)

    @property
    def total_cost_usd(self) -> Optional[float]:
        """Sum of per-case costs, or None if the model isn't priced."""
        costs = [c.cost_usd for c in self.cases if c.cost_usd is not None]
        if not costs:
            return None
        return sum(costs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite": self.suite,
            "model": self.model,
            "provider": self.provider,
            "started_at": self.started_at,
            "judges": self.judges,
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "failed": self.total - self.passed,
                "pass_rate": self.pass_rate,
                "avg_latency_ms": self.avg_latency_ms,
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
        result.latency_ms = completion.latency_ms
        result.usage = completion.usage
        try:
            result.cost_usd = estimate(completion.model, completion.usage, prices)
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
    sem = asyncio.Semaphore(max(1, concurrency))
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
    used = sorted({(j.model, j.provider_name) for j in judges})
    return RunResult(
        suite=suite.name,
        model=model or getattr(provider, "model", "unknown"),
        provider=provider.name,
        started_at=started,
        cases=list(results),
        judges=[{"model": m, "provider": p} for m, p in used],
    )
