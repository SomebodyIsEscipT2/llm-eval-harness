"""Model price table for cost estimation.

Prices are USD per 1,000,000 tokens, keyed by OpenRouter-style model ID
(``<provider>/<model>``). They are **estimates** — providers change prices,
and this table is deliberately small. A missing model yields no cost rather
than a wrong one: we never invent a number.

``estimate`` also finds the price of a name written the provider's own way
(``gpt-4o-mini``) or with a release date (``gpt-4o-mini-2024-07-18``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

from harness.providers.base import Usage


@dataclass(frozen=True)
class Price:
    prompt_per_m: float
    completion_per_m: float

    def cost(self, usage: Usage) -> float:
        return (
            usage.prompt_tokens / 1_000_000 * self.prompt_per_m
            + usage.completion_tokens / 1_000_000 * self.completion_per_m
        )


# USD per 1M tokens. Update as providers change their pricing.
DEFAULT_PRICES: Dict[str, Price] = {
    "openai/gpt-4o-mini": Price(0.15, 0.60),
    "openai/gpt-4o": Price(2.50, 10.00),
    # Claude: https://platform.claude.com/docs/en/about-claude/pricing
    # checked 2026-12-25. claude-haiku-5-5 is left out on purpose: its price
    # depends on the prompt's length, which one Price can't express.
    "anthropic/claude-fable-5-2": Price(8.00, 40.00),
    "anthropic/claude-mythos-5-2": Price(8.00, 40.00),
    "anthropic/claude-fable-5-1": Price(10.00, 50.00),
    "anthropic/claude-mythos-5-1": Price(10.00, 50.00),
    "anthropic/claude-fable-5": Price(10.00, 50.00),
    "anthropic/claude-mythos-5": Price(10.00, 50.00),
    "anthropic/claude-opus-5-6": Price(4.00, 20.00),
    "anthropic/claude-opus-5-5": Price(4.00, 20.00),
    "anthropic/claude-opus-5": Price(5.00, 25.00),
    "anthropic/claude-opus-4-8": Price(5.00, 25.00),
    "anthropic/claude-opus-4-7": Price(5.00, 25.00),
    "anthropic/claude-opus-4-6": Price(5.00, 25.00),
    "anthropic/claude-opus-4-5": Price(5.00, 25.00),
    "anthropic/claude-sonnet-5-6": Price(2.00, 10.00),
    "anthropic/claude-sonnet-5-5": Price(2.00, 10.00),
    "anthropic/claude-sonnet-5": Price(2.00, 10.00),
    "anthropic/claude-sonnet-4-6": Price(3.00, 15.00),
    "anthropic/claude-haiku-4-5": Price(1.00, 5.00),
    # Older entries, not on that page.
    "anthropic/claude-3.5-sonnet": Price(3.00, 15.00),
    "anthropic/claude-3-haiku": Price(0.25, 1.25),
    "google/gemini-1.5-flash": Price(0.075, 0.30),
    "meta-llama/llama-3.1-8b-instruct": Price(0.06, 0.06),
}


# Whose models a provider serves under bare names. Without a provider, try both.
_VENDORS = {"openai_compat": ("openai",), "anthropic": ("anthropic",)}
_ALL_VENDORS = ("openai", "anthropic")

# A release date at the end of a name: -2024-07-18 or -20251001.
_DATE_RE = re.compile(r"-20\d{2}(-?)(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])$")


def load_prices(path: Optional[str] = None) -> Dict[str, Price]:
    """Built-in table, optionally overlaid with a JSON file of the same shape."""
    prices = dict(DEFAULT_PRICES)
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Price file not found: {p}")
        overlay = json.loads(p.read_text(encoding="utf-8"))
        for model, spec in overlay.items():
            prices[model] = Price(
                float(spec["prompt_per_m"]), float(spec["completion_per_m"])
            )
    return prices


def _find_price(
    model: str, table: Dict[str, Price], provider: Optional[str]
) -> Optional[Price]:
    """The model's price. Names must match in full, never just their start."""
    if provider == "ollama":
        # Local models are free to run whatever they are called, so only a
        # price the user supplied counts, not one from the built-in table.
        price = table.get(model)
        return None if price is DEFAULT_PRICES.get(model) else price

    names = [model]
    undated = _DATE_RE.sub("", model)
    if undated != model:
        names.append(undated)
    for name in names:
        if name in table:
            return table[name]
        if "/" not in name:
            for vendor in _VENDORS.get(provider or "", _ALL_VENDORS):
                if f"{vendor}/{name}" in table:
                    return table[f"{vendor}/{name}"]
    return None


def estimate(
    model: str,
    usage: Usage,
    prices: Optional[Dict[str, Price]] = None,
    *,
    provider: Optional[str] = None,
) -> Optional[float]:
    """Estimated USD for a usage record, or None if the model isn't priced.

    ``provider`` is the name of the provider that ran the model.
    """
    table = prices if prices is not None else DEFAULT_PRICES
    price = _find_price(model, table, provider)
    return None if price is None else price.cost(usage)
