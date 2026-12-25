"""Reporting: turn a RunResult into a CLI table."""

from __future__ import annotations

from typing import List

from harness.runner import RunResult


def _truncate(text: str, width: int = 48) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= width else text[: width - 1] + "\u2026"


def _latency_line(result: RunResult) -> str:
    if result.avg_latency_ms is None:
        return "latency    n/a (no case got an answer)"
    return (
        f"latency    {result.avg_latency_ms:.0f} ms avg, "
        f"{result.latency_p50_ms:.0f} ms p50, {result.latency_p95_ms:.0f} ms p95"
    )


def summary_table(result: RunResult) -> str:
    u = result.total_usage
    lines: List[str] = []
    lines.append(f"suite      {result.suite}")
    lines.append(f"provider   {result.provider}")
    lines.append(f"model      {result.model}")
    lines.append(
        f"pass rate  {result.passed}/{result.total} "
        f"({result.pass_rate * 100:.1f}%)"
    )
    lines.append(_latency_line(result))
    lines.append(
        f"tokens     {u.total_tokens} total "
        f"({u.prompt_tokens} prompt / {u.completion_tokens} completion)"
    )
    if result.total_cost_usd is not None:
        lines.append(f"cost       ${result.total_cost_usd:.4f} (estimated)")
    if result.judges:
        models = ", ".join(j["model"] for j in result.judges)
        lines.append(
            f"judge      {models}, {result.total_judge_usage.total_tokens} tokens"
        )
    return "\n".join(lines)


def tag_table(result: RunResult) -> str:
    """Pass rate per tag, or an empty string if no case has a tag."""
    by_tag = result.by_tag
    if not by_tag:
        return ""
    width = max(len(tag) for tag in by_tag)
    lines = ["by tag"]
    for tag, r in by_tag.items():
        lines.append(
            f"  {tag:<{width}}  {r['passed']}/{r['total']} "
            f"({r['pass_rate'] * 100:.1f}%)"
        )
    return "\n".join(lines)


def case_table(result: RunResult, *, only_failures: bool = False) -> str:
    rows = [c for c in result.cases if not only_failures or not c.passed]
    if not rows:
        return "(no cases to show)"
    header = f"{'#':>3}  {'STATUS':<6}  {'SCORE':>5}  {'MS':>7}  INPUT"
    sep = "-" * len(header)
    out = [header, sep]
    for c in rows:
        status = "PASS" if c.passed else "FAIL"
        out.append(
            f"{c.index:>3}  {status:<6}  {c.score:>5.2f}  {c.latency_ms:>7.0f}  "
            f"{_truncate(c.input)}"
        )
        if not c.passed and c.detail:
            out.append(f"{'':>3}  {'':<6}  {'':>5}  {'':>7}  \u21b3 {c.detail}")
    return "\n".join(out)


def report(result: RunResult, *, only_failures: bool = False) -> str:
    sections = [
        summary_table(result),
        tag_table(result),
        case_table(result, only_failures=only_failures),
    ]
    return "\n\n".join(s for s in sections if s)
