"""Run-level tests for llm_judge: whole suites, with mocked providers."""

import asyncio
import json
from pathlib import Path

import pytest

from harness import providers
from harness.cli import main
from harness.eval_file import Case, EvalSuite, load_suite
from harness.providers.base import Completion, Provider, ProviderError, Usage
from harness.report import report
from harness.runner import run_suite

SUMMARIZATION = Path(__file__).parent.parent / "evals" / "summarization.yaml"


class AnswerProvider(Provider):
    """The model under test: always gives the same answer."""

    name = "answers"

    def __init__(self):
        self.calls = 0

    async def complete(self, prompt, *, system=None, model=None, **kwargs):
        self.calls += 1
        return Completion("a summary", model or "tested-1", Usage(3, 4, 7), 5.0)


def make_judge(replies):
    """A judge provider class; ``replies`` maps text in the prompt to a reply."""

    class JudgeProvider(Provider):
        name = "judge"
        instances = []

        def __init__(self):
            self.prompts, self.asked_for, self.closed = [], [], False
            JudgeProvider.instances.append(self)

        async def complete(self, prompt, *, system=None, model=None, **kwargs):
            self.prompts.append(prompt)
            self.asked_for.append(model)
            reply = next(r for text, r in replies.items() if text in prompt)
            if isinstance(reply, BaseException):
                raise reply
            return Completion(reply, "judge-reported-name", Usage(100, 10, 110), 9.0)

        async def aclose(self):
            self.closed = True

    return JudgeProvider


def verdict(score):
    return json.dumps({"score": score, "reason": f"scored {score}"})


@pytest.fixture
def use_judge(monkeypatch):
    def _use(name, replies):
        cls = make_judge(replies)
        monkeypatch.setitem(providers._REGISTRY, name, cls)
        return cls

    return _use


async def test_summarization_suite_is_graded_against_the_threshold(use_judge):
    judge = use_judge(
        "openrouter", {"record revenue": verdict(0.9), "migration": verdict(0.4)}
    )
    suite = load_suite(SUMMARIZATION)
    result = await run_suite(suite, AnswerProvider(), model="tested-1")

    assert [c.passed for c in result.cases] == [True, False]
    assert [c.score for c in result.cases] == [0.9, 0.4]
    assert result.cases[1].detail == "scored 0.4"

    (instance,) = judge.instances  # one shared judge provider, closed at the end
    assert instance.closed
    assert set(instance.asked_for) == {"openai/gpt-4o-mini"}
    for case in suite.cases:
        assert any(case.input in p and case.expected in p for p in instance.prompts)


async def test_artifact_keeps_judge_usage_apart_from_the_tested_model(use_judge):
    use_judge("openrouter", {"": verdict(1.0)})
    result = await run_suite(load_suite(SUMMARIZATION), AnswerProvider())
    data = json.loads(json.dumps(result.to_dict()))

    assert data["judges"] == [{"model": "openai/gpt-4o-mini", "provider": "openrouter"}]
    assert data["summary"]["usage"]["total_tokens"] == 14
    assert data["summary"]["judge_usage"]["total_tokens"] == 220
    case = data["cases"][0]
    assert case["usage"]["total_tokens"] == 7
    assert case["judge_model"] == "openai/gpt-4o-mini"
    assert case["judge_usage"]["total_tokens"] == 110
    assert "judge      openai/gpt-4o-mini, 220 tokens" in report(result)


async def test_run_without_a_judge_records_none():
    suite = EvalSuite("t", [Case(input="q", expected="a summary")])
    result = await run_suite(suite, AnswerProvider())
    data = result.to_dict()
    assert result.passed == 1
    assert data["judges"] == []
    assert data["cases"][0]["judge_model"] is None
    assert data["cases"][0]["judge_usage"] is None
    assert "judge" not in report(result)


@pytest.mark.parametrize(
    "spec, expected_provider",
    [
        ({"judge_model": "anthropic/claude-x"}, "anthropic"),
        ({"judge_model": "openai/gpt-4o-mini"}, "openrouter"),
        ({"judge_model": "llama3.1", "judge_provider": "ollama"}, "ollama"),
        ({"judge_model": "anthropic/claude-x", "judge_provider": "openrouter"}, "openrouter"),
    ],
)
async def test_judge_provider_is_explicit_or_inferred(use_judge, spec, expected_provider):
    judges = {n: use_judge(n, {"": verdict(1.0)}) for n in ("anthropic", "openrouter", "ollama")}
    suite = EvalSuite("t", [Case(input="q", scorer={"type": "llm_judge", **spec})])
    result = await run_suite(suite, AnswerProvider())
    assert result.passed == 1
    assert [n for n, cls in judges.items() if cls.instances] == [expected_provider]


async def test_judge_failure_fails_only_that_case(use_judge):
    judge = use_judge(
        "openrouter", {"record revenue": ProviderError("down"), "migration": verdict(0.9)}
    )
    result = await run_suite(load_suite(SUMMARIZATION), AnswerProvider())
    assert [c.passed for c in result.cases] == [False, True]
    assert "judge call failed: down" in result.cases[0].detail
    # An outage, not a bad answer: it must be recorded like any provider error.
    assert result.cases[0].error == "judge call failed: down"
    assert result.cases[0].output == "a summary"
    assert result.cases[1].error is None
    assert judge.instances[0].closed


async def test_judges_are_closed_when_the_run_is_cancelled(use_judge):
    judge = use_judge("openrouter", {"": asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await run_suite(load_suite(SUMMARIZATION), AnswerProvider())
    assert judge.instances[0].closed


async def test_earlier_judge_is_closed_when_a_later_one_cannot_be_created(
    use_judge, monkeypatch
):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    judge = use_judge("ollama", {"": verdict(1.0)})
    tested = AnswerProvider()
    suite = EvalSuite(
        "t",
        [
            Case(input="a", scorer={"type": "llm_judge", "judge_provider": "ollama"}),
            Case(input="b", scorer={"type": "llm_judge", "judge_provider": "anthropic"}),
        ],
    )
    with pytest.raises(ProviderError):
        await run_suite(suite, tested)
    assert judge.instances[0].closed
    assert tested.calls == 0


@pytest.mark.parametrize(
    "judge_provider, message",
    [("anthropic", "ANTHROPIC_API_KEY is not set"), ("nope", "Unknown provider 'nope'")],
)
def test_cli_exits_2_before_any_model_call_when_judge_is_unavailable(
    tmp_path, monkeypatch, capsys, judge_provider, message
):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    tested = AnswerProvider()
    monkeypatch.setitem(providers._REGISTRY, "answers", lambda: tested)
    f = tmp_path / "s.yaml"
    f.write_text(
        "cases:\n  - input: q\n"
        f"    scorer: {{type: llm_judge, judge_model: m, judge_provider: {judge_provider}}}\n"
    )
    assert main(["run", str(f), "--provider", "answers"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "judge" in err
    assert tested.calls == 0


def test_validate_needs_no_judge_key_but_rejects_unknown_judge_provider(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    text = "cases:\n  - input: q\n    scorer: {{type: llm_judge, judge_provider: {}}}\n"
    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text(text.format("anthropic"))
    bad.write_text(text.format("nope"))
    assert main(["validate", str(good), str(bad)]) == 1
    out = capsys.readouterr().out
    assert f"OK   {good}" in out
    assert f"FAIL {bad}: case #0" in out and "Unknown provider 'nope'" in out
