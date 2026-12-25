"""Tests for the reporting layer."""

import pytest

from harness.providers.base import Usage
from harness.runner import CaseResult, RunResult


def _result():
    return RunResult(
        suite="demo",
        model="fake-1",
        provider="fake",
        started_at=0.0,
        cases=[
            CaseResult(0, "2+2?", "4", "4", True, 1.0, None, 10.0, Usage(1, 1, 2), ["math"]),
            CaseResult(1, "7*6?", "42", "41", False, 0.0, "output differs", 12.0, Usage(1, 1, 2), ["math"]),
        ],
    )


def test_summary_contains_pass_rate():
    from harness.report import summary_table

    text = summary_table(_result())
    assert "1/2" in text
    assert "50.0%" in text


def test_case_table_marks_failures():
    from harness.report import case_table

    text = case_table(_result())
    assert "PASS" in text
    assert "FAIL" in text
    assert "output differs" in text


def test_failures_only_hides_passes():
    from harness.report import case_table

    text = case_table(_result(), only_failures=True)
    assert "PASS" not in text
    assert "FAIL" in text


def test_to_dict_roundtrips():
    d = _result().to_dict()
    assert d["summary"]["total"] == 2
    assert d["summary"]["passed"] == 1
    assert len(d["cases"]) == 2


def _case(i, passed=True, latency=0.0, tags=(), output="x", error=None):
    return CaseResult(
        i, f"q{i}", None, output, passed, float(passed), None, latency, Usage(), list(tags), error
    )


def _failed_call(i, tags=()):
    return _case(i, passed=False, tags=tags, output=None, error="returned 500")


def _run(*cases):
    return RunResult("demo", "fake-1", "fake", 0.0, list(cases))


def _latency_line(result):
    from harness.report import summary_table

    return next(l for l in summary_table(result).splitlines() if l.startswith("latency"))


def test_latency_average_and_percentiles():
    # sorted: 100 200 300 400 1000; p50 is the 3rd value,
    # p95 is at position 4 * 0.95 = 3.8, so 400 + 0.8 * 600 = 880
    result = _run(*(_case(i, latency=ms) for i, ms in enumerate([1000, 200, 100, 400, 300])))
    summary = result.to_dict()["summary"]
    assert summary["avg_latency_ms"] == pytest.approx(400)
    assert summary["latency_p50_ms"] == pytest.approx(300)
    assert summary["latency_p95_ms"] == pytest.approx(880)
    assert _latency_line(result) == "latency    400 ms avg, 300 ms p50, 880 ms p95"


def test_latency_of_an_even_number_of_cases():
    # p50 is halfway between 100 and 200; p95 is 100 + 0.95 * 100
    result = _run(_case(0, latency=100), _case(1, latency=200))
    assert result.latency_p50_ms == pytest.approx(150)
    assert result.latency_p95_ms == pytest.approx(195)


def test_latency_of_one_case():
    result = _run(_case(0, latency=120))
    assert _latency_line(result) == "latency    120 ms avg, 120 ms p50, 120 ms p95"


def test_failed_calls_are_left_out_of_latency():
    result = _run(_case(0, latency=100), _failed_call(1), _case(2, latency=300))
    assert _latency_line(result) == "latency    200 ms avg, 200 ms p50, 290 ms p95"


def test_answered_case_counts_even_if_scoring_failed():
    result = _run(_case(0, latency=100), _case(1, passed=False, latency=300, error="judge down"))
    assert result.avg_latency_ms == pytest.approx(200)


def test_latency_when_every_call_failed():
    result = _run(_failed_call(0), _failed_call(1))
    summary = result.to_dict()["summary"]
    assert summary["avg_latency_ms"] is None
    assert summary["latency_p50_ms"] is None
    assert summary["latency_p95_ms"] is None
    assert _latency_line(result) == "latency    n/a (no case got an answer)"


async def test_failed_calls_are_left_out_of_a_real_run():
    from harness.eval_file import Case, EvalSuite
    from harness.providers.base import Completion, Provider, ProviderError
    from harness.runner import run_suite

    class Flaky(Provider):
        name = "flaky"

        async def complete(self, prompt, *, system=None, model=None, **kwargs):
            if prompt == "down":
                raise ProviderError("down", status_code=400)
            return Completion(text="ok", model="m", latency_ms=50.0)

    suite = EvalSuite("t", [Case("up", "ok"), Case("down", "ok"), Case("up", "ok", scorer="nope")])
    result = await run_suite(suite, Flaky())
    assert result.avg_latency_ms == 50.0


def test_results_by_tag():
    from harness.report import report

    result = _run(
        _case(0, tags=["math", "easy"]),
        _case(1, passed=False, tags=["math", "math"]),  # counted once
        _case(2, tags=["math", 2024]),
        _failed_call(3),
        _case(4),
    )
    by_tag = result.to_dict()["summary"]["by_tag"]
    assert list(by_tag) == ["(untagged)", "2024", "easy", "math"]
    assert by_tag["(untagged)"] == {"total": 2, "passed": 1, "pass_rate": 0.5}
    assert by_tag["math"] == {"total": 3, "passed": 2, "pass_rate": pytest.approx(2 / 3)}
    assert (
        "\n\nby tag\n"
        "  (untagged)  1/2 (50.0%)\n"
        "  2024        1/1 (100.0%)\n"
        "  easy        1/1 (100.0%)\n"
        "  math        2/3 (66.7%)\n\n"
    ) in report(result)


def test_no_tag_section_without_tags():
    from harness.report import report

    result = _run(_case(0), _case(1))
    assert result.to_dict()["summary"]["by_tag"] == {}
    assert "tag" not in report(result)
