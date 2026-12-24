"""Which failures the runner retries, and how long it waits."""

import httpx
import pytest
import respx

from harness.cli import main
from harness.eval_file import Case, EvalSuite
from harness.providers import get
from harness.providers.base import Completion, Provider, ProviderError
from harness.runner import run_suite

URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai_compat": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "ollama": "http://localhost:11434/api/generate",
}


@pytest.fixture(autouse=True)
def _keys(monkeypatch):
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "test-key")


@pytest.fixture
def waits(monkeypatch):
    """Record the runner's waits instead of sleeping."""
    seen = []

    async def fake_sleep(seconds):
        seen.append(seconds)

    monkeypatch.setattr("harness.runner.asyncio.sleep", fake_sleep)
    return seen


class Flaky(Provider):
    """Fails with each error in turn, then answers."""

    name = "flaky"

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def complete(self, prompt, *, system=None, model=None, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return Completion("ok", "m")


SUITE = EvalSuite("t", [Case(input="q", expected="ok")])


@pytest.mark.parametrize("name", sorted(URLS))
@pytest.mark.parametrize("status", [401, 429, 503])
@respx.mock
async def test_providers_report_the_status_and_never_retry(name, status):
    route = respx.post(URLS[name]).mock(
        return_value=httpx.Response(status, text="nope", headers={"Retry-After": "7"})
    )
    provider = get(name)()
    with pytest.raises(ProviderError) as exc:
        await provider.complete("hi")
    await provider.aclose()
    assert exc.value.status_code == status
    assert exc.value.retry_after == (None if status == 401 else 7.0)
    assert str(status) in str(exc.value)
    assert route.call_count == 1


@pytest.mark.parametrize("name", sorted(URLS))
@respx.mock
async def test_network_errors_have_no_status(name):
    respx.post(URLS[name]).mock(side_effect=httpx.ConnectError("refused"))
    provider = get(name)()
    with pytest.raises(ProviderError) as exc:
        await provider.complete("hi")
    await provider.aclose()
    assert exc.value.status_code is None


@pytest.mark.parametrize("status", [None, 408, 409, 429, 500, 502, 503, 529])
async def test_temporary_failures_are_retried(waits, status):
    provider = Flaky(ProviderError("x", status_code=status), ProviderError("x", status_code=status))
    result = await run_suite(SUITE, provider, retries=2)
    assert result.passed == 1 and result.cases[0].error is None
    assert provider.calls == 3
    assert waits == [0.4, 0.8]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413, 422])
async def test_other_client_errors_are_not_retried(waits, status):
    provider = Flaky(ProviderError("refused", status_code=status))
    result = await run_suite(SUITE, provider, retries=2)
    assert result.cases[0].error == "refused"
    assert provider.calls == 1
    assert waits == []


@respx.mock
def test_cli_makes_one_call_for_a_bad_key(tmp_path, waits):
    route = respx.post(URLS["openrouter"]).mock(return_value=httpx.Response(401, text="bad key"))
    f = tmp_path / "s.yaml"
    f.write_text("cases:\n  - input: q\n    expected: a\n")
    assert main(["run", str(f), "--retries", "2"]) == 1
    assert route.call_count == 1


@pytest.mark.parametrize(
    "status, header, wait",
    [
        (429, "7", 7.0),
        (503, "1.5", 1.5),
        (429, "0", 0.0),
        (429, "3600", 30.0),
        (429, None, 0.4),
        (429, "Wed, 21 Oct 2026 07:28:00 GMT", 0.4),
        (429, "-5", 0.4),
        (429, "nan", 0.4),
        (429, "inf", 0.4),
        (500, "7", 0.4),  # only 429 and 503 define it
    ],
)
@respx.mock
async def test_retry_after_sets_the_wait(waits, status, header, wait):
    good = {"model": "m", "choices": [{"message": {"content": "ok"}}]}
    respx.post(URLS["openrouter"]).mock(
        side_effect=[
            httpx.Response(status, headers={"Retry-After": header} if header else {}),
            httpx.Response(200, json=good),
        ]
    )
    provider = get("openrouter")()
    result = await run_suite(SUITE, provider, retries=1)
    await provider.aclose()
    assert result.passed == 1
    assert waits == [wait]


async def test_no_wait_after_the_last_attempt(waits):
    errors = [ProviderError("x", status_code=429, retry_after=5) for _ in range(2)]
    result = await run_suite(SUITE, Flaky(*errors), retries=1)
    assert result.cases[0].error == "x"
    assert waits == [5]


@respx.mock
async def test_unreadable_reply_is_retried(waits):
    good = {"model": "m", "choices": [{"message": {"content": "ok"}}]}
    respx.post(URLS["openrouter"]).mock(
        side_effect=[httpx.Response(200, text="<html>busy</html>"), httpx.Response(200, json=good)]
    )
    provider = get("openrouter")()
    result = await run_suite(SUITE, provider, retries=1)
    await provider.aclose()
    assert result.passed == 1 and waits == [0.4]
