"""Tests for cost estimation."""

import json

import pytest

from harness.pricing import Price, estimate, load_prices
from harness.providers.base import Usage


def test_price_cost_calculation():
    p = Price(0.15, 0.60)  # gpt-4o-mini
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert p.cost(usage) == pytest.approx(0.75)


def test_price_small_usage():
    p = Price(1.0, 2.0)
    usage = Usage(prompt_tokens=1000, completion_tokens=500)
    # 1000/1e6 * 1.0 + 500/1e6 * 2.0 = 0.001 + 0.001
    assert p.cost(usage) == pytest.approx(0.002)


def test_estimate_known_model():
    usage = Usage(1_000_000, 0, 1_000_000)
    cost = estimate("openai/gpt-4o-mini", usage)
    assert cost == pytest.approx(0.15)


def test_estimate_unknown_model_returns_none():
    assert estimate("mystery/model", Usage(100, 100, 200)) is None


def test_load_prices_overlay(tmp_path):
    p = tmp_path / "prices.json"
    p.write_text('{"my/model": {"prompt_per_m": 1.0, "completion_per_m": 2.0}}')
    prices = load_prices(str(p))
    assert "my/model" in prices
    assert "openai/gpt-4o-mini" in prices  # built-ins preserved


def test_load_prices_missing_file():
    with pytest.raises(FileNotFoundError):
        load_prices("/nonexistent/prices.json")


MILLION = Usage(1_000_000, 1_000_000, 2_000_000)


@pytest.mark.parametrize(
    "model, provider, cost",
    [
        ("gpt-4o-mini", "openai_compat", 0.75),
        ("gpt-4o-mini-2024-07-18", "openai_compat", 0.75),
        ("gpt-4o-2024-08-06", "openai_compat", 12.50),
        ("openai/gpt-4o-mini-2024-07-18", "openrouter", 0.75),
        ("claude-sonnet-5-5", "anthropic", 12.00),
        ("claude-opus-5-6", "anthropic", 24.00),
        ("claude-haiku-4-5-20251001", "anthropic", 6.00),
        ("claude-opus-5", "anthropic", 30.00),  # not claude-opus-5-5's 24
        ("gpt-4o-mini", None, 0.75),
        ("claude-sonnet-5-5", None, 12.00),
    ],
)
def test_native_and_dated_names_are_priced(model, provider, cost):
    assert estimate(model, MILLION, provider=provider) == pytest.approx(cost)


@pytest.mark.parametrize(
    "model, provider",
    [
        ("gpt-4o-audio", "openai_compat"),
        ("gpt-4", "openai_compat"),
        ("gpt-4o-mini-2024", "openai_compat"),
        ("gpt-4o-mini-2024-99-99", "openai_compat"),
        ("openai/gpt-4o:free", "openrouter"),
        ("other/gpt-4o-mini", "openrouter"),
        ("claude-sonnet-5-7", "anthropic"),
        ("claude-sonnet-4-20250514", "anthropic"),
        ("gpt-4o-mini", "anthropic"),
        ("llama-3.1-8b-instruct", "openai_compat"),  # that price is OpenRouter's
        ("claude-haiku-5-5", "anthropic"),  # price depends on prompt length
        ("", "openai_compat"),
    ],
)
def test_other_models_have_no_cost(model, provider):
    assert estimate(model, MILLION, provider=provider) is None


def test_gpt_4o_mini_never_gets_the_gpt_4o_price():
    only_4o = {"openai/gpt-4o": Price(2.50, 10.00)}
    for name in ("gpt-4o-mini", "gpt-4o-mini-2024-07-18", "openai/gpt-4o-mini"):
        assert estimate(name, MILLION, only_4o) is None


def _overlay(tmp_path, *models):
    """Built-in prices plus $1, $2, ... per 1M prompt tokens for ``models``."""
    spec = {m: {"prompt_per_m": i, "completion_per_m": 0} for i, m in enumerate(models, 1)}
    p = tmp_path / "prices.json"
    p.write_text(json.dumps(spec), encoding="utf-8")
    return load_prices(str(p))


def test_exact_match_wins_over_other_forms(tmp_path):
    dated = "gpt-4o-mini-2024-07-18"
    prices = _overlay(tmp_path, dated, "gpt-4o-mini", "openai/gpt-4o-mini")
    assert estimate(dated, MILLION, prices, provider="openai_compat") == 1
    assert estimate("gpt-4o-mini", MILLION, prices, provider="openai_compat") == 2
    assert estimate("openai/gpt-4o-mini", MILLION, prices, provider="openrouter") == 3


def test_overlay_price_applies_to_the_dated_reply(tmp_path):
    prices = _overlay(tmp_path, "gpt-4o-mini")
    assert estimate("gpt-4o-mini-2024-07-18", MILLION, prices, provider="openai_compat") == 1


@pytest.mark.parametrize(
    "model", ["gpt-4o-mini", "openai/gpt-4o-mini", "claude-sonnet-5-5", "gpt-4o-2024-08-06"]
)
def test_ollama_never_gets_a_built_in_price(tmp_path, model):
    assert estimate(model, MILLION, provider="ollama") is None
    prices = _overlay(tmp_path, "my-local")
    assert estimate(model, MILLION, prices, provider="ollama") is None
    assert estimate("my-local", MILLION, prices, provider="ollama") == 1
