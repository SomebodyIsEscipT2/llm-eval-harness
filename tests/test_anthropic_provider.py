"""Tests for the direct Anthropic (Claude) provider (mocked)."""

import json

import httpx
import pytest
import respx

from harness.cli import resolve_provider
from harness.providers import get as get_provider
from harness.providers.anthropic import AnthropicProvider
from harness.providers.base import ProviderError

URL = "https://api.anthropic.com/v1/messages"


@pytest.fixture
def provider():
    return AnthropicProvider(api_key="test-key", client=httpx.AsyncClient())


@respx.mock
async def test_anthropic_success(provider):
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "claude-sonnet-5-5",
                "content": [
                    {"type": "text", "text": "4"},
                    {"type": "tool_use", "id": "x", "name": "t", "input": {}},
                    {"type": "text", "text": "2"},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )
    )
    c = await provider.complete(
        "2+2", model="anthropic/claude-sonnet-5-5", max_tokens=64
    )

    assert route.called
    req = route.calls.last.request
    assert str(req.url) == URL
    assert req.headers["x-api-key"] == "test-key"
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert req.headers["content-type"] == "application/json"
    assert json.loads(req.content) == {
        "model": "claude-sonnet-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "2+2"}],
    }

    assert c.text == "42"
    assert c.model == "claude-sonnet-5-5"
    assert c.usage.prompt_tokens == 10
    assert c.usage.completion_tokens == 3
    assert c.usage.total_tokens == 13


@respx.mock
async def test_anthropic_default_max_tokens_and_system(provider):
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"content": [{"type": "text", "text": "ok"}], "usage": {}}
        )
    )
    c = await provider.complete("hi", system="be brief")
    body = json.loads(route.calls.last.request.content)
    assert body["max_tokens"] == 1024
    assert body["system"] == "be brief"
    assert c.text == "ok"
    assert c.usage.total_tokens == 0


@respx.mock
@pytest.mark.parametrize(
    "model",
    [
        "claude-3-5-sonnet-20241022",
        "claude-sonnet-4-20250514",
        "claude-haiku-4-5-20251001",
        "anthropic/claude-opus-4-6",
    ],
)
async def test_anthropic_sends_temperature_to_older_models(provider, model):
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"content": [{"type": "text", "text": "ok"}], "usage": {}}
        )
    )
    await provider.complete("hi", model=model)
    assert json.loads(route.calls.last.request.content)["temperature"] == 0.0
    await provider.complete("hi", model=model, temperature=0.7)
    assert json.loads(route.calls.last.request.content)["temperature"] == 0.7


@respx.mock
@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-7",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
        "anthropic/claude-haiku-5-5",
        "claude-fable-5-1",
        None,  # provider default (claude-sonnet-5-5)
    ],
)
async def test_anthropic_omits_temperature_for_models_that_reject_it(provider, model):
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json={"content": [{"type": "text", "text": "ok"}], "usage": {}}
        )
    )
    await provider.complete("hi", model=model, temperature=0.0)
    assert "temperature" not in json.loads(route.calls.last.request.content)


@respx.mock
async def test_anthropic_http_error(provider):
    respx.post(URL).mock(
        return_value=httpx.Response(401, text='{"error":"invalid x-api-key"}')
    )
    with pytest.raises(ProviderError) as exc:
        await provider.complete("hi")
    assert "401" in str(exc.value)
    assert "Anthropic" in str(exc.value)


@respx.mock
async def test_anthropic_network_error(provider):
    respx.post(URL).mock(side_effect=httpx.ConnectError("connection refused"))
    with pytest.raises(ProviderError):
        await provider.complete("hi")


def test_anthropic_missing_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError) as exc:
        AnthropicProvider(api_key=None)
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_anthropic_key_from_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert AnthropicProvider().api_key == "env-key"


def test_anthropic_model_prefix_routes_to_provider():
    assert resolve_provider(None, "anthropic/claude-sonnet-5-5") == "anthropic"
    assert get_provider("anthropic") is AnthropicProvider


def test_explicit_provider_wins_over_prefix():
    assert resolve_provider("openrouter", "anthropic/claude-sonnet-5-5") == "openrouter"
    assert resolve_provider(None, "openai/gpt-4o-mini") == "openrouter"
    assert resolve_provider(None, None) == "openrouter"
