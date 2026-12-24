"""One bad case or response must never lose the rest of a run."""

import asyncio
import json

import httpx
import pytest
import respx

from harness import scorers
from harness.cli import main
from harness.eval_file import Case, EvalSuite, load_suite
from harness.providers.anthropic import AnthropicProvider
from harness.providers.base import Completion, Provider, ProviderError, Usage
from harness.providers.ollama import OllamaProvider
from harness.providers.openai_compat import OpenAICompatProvider
from harness.providers.openrouter import OpenRouterProvider
from harness.runner import run_suite
from harness.scorers.base import Scorer

CHAT = {"model": "m", "choices": [{"message": {"content": "ok"}}], "usage": {}}
PROVIDERS = [
    (OpenRouterProvider, "https://openrouter.ai/api/v1/chat/completions", CHAT),
    (OpenAICompatProvider, "https://api.openai.com/v1/chat/completions", CHAT),
    (OllamaProvider, "http://localhost:11434/api/generate", {"model": "m", "response": "ok"}),
    (
        AnthropicProvider,
        "https://api.anthropic.com/v1/messages",
        {"model": "m", "content": [{"type": "text", "text": "ok"}]},
    ),
]


def make(cls):
    kwargs = {} if cls is OllamaProvider else {"api_key": "test-key"}
    return cls(client=httpx.AsyncClient(), **kwargs)


@pytest.mark.parametrize("cls, url, good", PROVIDERS)
@pytest.mark.parametrize(
    "bad",
    [
        {"text": "<html>Service busy</html>"},
        {"content": b"\xff\xfe\xfa"},
        {"json": ["not", "an", "object"]},
        {"json": None},
    ],
)
@respx.mock
async def test_bad_200_body_fails_only_its_own_case(cls, url, good, bad):
    def reply(request):
        if b"bad case" in request.content:
            return httpx.Response(200, **bad)
        return httpx.Response(200, json=good)

    respx.post(url).mock(side_effect=reply)

    with pytest.raises(ProviderError):
        await make(cls).complete("bad case")

    suite = EvalSuite("t", [Case(input=i, expected="ok") for i in ("one", "bad case", "two")])
    result = await run_suite(suite, make(cls), retries=0)
    assert [c.passed for c in result.cases] == [True, False, True]
    assert result.cases[1].error


class Echo(Provider):
    name = "echo"

    def __init__(self):
        self.calls = 0

    async def complete(self, prompt, *, system=None, model=None, **kwargs):
        self.calls += 1
        if prompt == "explode":
            raise RuntimeError("unexpected provider bug")
        return Completion(prompt, "echo-1", Usage(1, 1, 2), 5.0)


async def test_scoring_exception_is_recorded_and_output_is_kept():
    provider = Echo()
    suite = EvalSuite(
        "t",
        [
            Case(input="a", expected="a"),
            Case(input="b", scorer="contains", kwargs={"contains": [4]}),
            Case(input="c", expected="c"),
        ],
    )
    result = await run_suite(suite, provider)
    assert [c.passed for c in result.cases] == [True, False, True]
    bad = result.cases[1]
    assert "TypeError" in bad.error
    assert "scoring error" in bad.detail
    assert bad.output == "b" and bad.usage.total_tokens == 2
    assert provider.calls == 3  # a scoring bug must not re-run the model


async def test_scorer_that_cannot_be_built_fails_its_case_without_a_model_call():
    provider = Echo()
    suite = EvalSuite("t", [Case(input="a", scorer="nope"), Case(input="b", expected="b")])
    result = await run_suite(suite, provider)
    assert [c.passed for c in result.cases] == [False, True]
    assert "Unknown scorer 'nope'" in result.cases[0].error
    assert provider.calls == 1


async def test_unexpected_provider_exception_is_recorded():
    suite = EvalSuite("t", [Case(input="explode"), Case(input="b", expected="b")])
    result = await run_suite(suite, Echo())
    assert [c.passed for c in result.cases] == [False, True]
    assert "unexpected provider bug" in result.cases[0].error


async def test_cancellation_is_not_swallowed(monkeypatch):
    class Cancelled(Scorer):
        def score(self, output, expected=None, **kwargs):
            raise asyncio.CancelledError()

    monkeypatch.setitem(scorers._BUILTINS, "cancelled", Cancelled)
    with pytest.raises(asyncio.CancelledError):
        await run_suite(EvalSuite("t", [Case(input="a", scorer="cancelled")]), Echo())


def test_keyboard_interrupt_is_not_swallowed(monkeypatch):
    class Interrupted(Scorer):
        def score(self, output, expected=None, **kwargs):
            raise KeyboardInterrupt()

    monkeypatch.setitem(scorers._BUILTINS, "interrupted", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(run_suite(EvalSuite("t", [Case(input="a", scorer="interrupted")]), Echo()))


async def test_contains_list_kwarg_still_works(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("cases:\n  - input: a b\n    scorer: contains\n    kwargs: {contains: [a, b]}\n")
    assert (await run_suite(load_suite(f), Echo())).passed == 1


@pytest.mark.parametrize("raw, text", [("4", "4"), ("2.5", "2.5"), ("-3", "-3"), ('"4"', "4")])
@pytest.mark.parametrize("field", ["input", "expected"])
def test_unquoted_numbers_load_as_strings(tmp_path, raw, text, field):
    f = tmp_path / "s.yaml"
    other = "expected: x" if field == "input" else "input: x"
    f.write_text(f"cases:\n  - {field}: {raw}\n    {other}\n")
    assert getattr(load_suite(f).cases[0], field) == text


def test_number_in_json_file_and_in_defaults(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"defaults": {"expected": 4}, "cases": [{"input": "q"}]}))
    assert load_suite(f).cases[0].expected == "4"


def test_null_expected_still_means_no_expected_value(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("cases:\n  - input: q\n    expected:\n")
    assert load_suite(f).cases[0].expected is None


@pytest.mark.parametrize(
    "line, kind",
    [
        ("expected: yes", "a boolean"),
        ("expected: no", "a boolean"),
        ("expected: [a, b]", "a list"),
        ("expected: {a: b}", "a mapping"),
        ("expected: 2026-01-15", "a date"),
        ("input: yes", "a boolean"),
        ("input:", "empty"),
    ],
)
def test_ambiguous_text_is_rejected_and_names_the_case(tmp_path, capsys, line, kind):
    f = tmp_path / "s.yaml"
    other = "" if line.startswith("input") else "    input: second\n"
    f.write_text(f"cases:\n  - input: first\n  - {line}\n{other}")
    with pytest.raises(ValueError) as exc:
        load_suite(f)
    message = str(exc.value)
    assert "Case #1" in message and kind in message and "quotes" in message

    assert main(["validate", str(f)]) == 1
    assert f"FAIL {f}: Case #1" in capsys.readouterr().out
