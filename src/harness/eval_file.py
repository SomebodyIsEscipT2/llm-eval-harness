"""Eval definitions and loading."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Case:
    """One thing to test a model on."""

    input: str
    expected: Optional[str] = None
    system: Optional[str] = None
    scorer: Any = "exact"
    tags: List[str] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSuite:
    """A named collection of cases."""

    name: str
    cases: List[Case]
    description: str = ""
    defaults: Dict[str, Any] = field(default_factory=dict)
    file_name: Optional[str] = None  # None for a suite not loaded from a file
    file_sha256: Optional[str] = None


def _parse(path: Path, raw: bytes) -> Dict[str, Any]:
    text = raw.decode("utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(text) or {}
    return json.loads(text)


def _as_text(value: Any, where: str) -> str:
    """Text as written, or a number as a string; anything else is a mistake.

    YAML quietly turns unquoted ``yes`` into True and ``2026-01-15`` into a
    date. The original text is gone by then, so ask for quotes, don't guess.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if value is None:
        found = "it is empty"
    else:
        kinds = {bool: "a boolean", list: "a list", dict: "a mapping"}
        kind = kinds.get(type(value), f"a {type(value).__name__}")
        found = f"it was read as {kind} ({value!r})"
    raise ValueError(f'{where} must be text, but {found}. Put the text in quotes, like "yes"')


def load_suite(path: str | Path) -> EvalSuite:
    """Load a suite from a JSON or YAML file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Eval file not found: {p}")
    raw_bytes = p.read_bytes()
    data = _parse(p, raw_bytes)

    defaults = data.get("defaults", {}) or {}
    name = data.get("name") or p.stem
    description = data.get("description", "")

    cases: List[Case] = []
    for i, raw in enumerate(data.get("cases", [])):
        if "input" not in raw:
            raise ValueError(f"Case #{i} in {p} is missing 'input'")
        expected = raw.get("expected", defaults.get("expected"))
        if expected is not None:
            expected = _as_text(expected, f"Case #{i} in {p}: 'expected'")
        cases.append(
            Case(
                input=_as_text(raw["input"], f"Case #{i} in {p}: 'input'"),
                expected=expected,
                system=raw.get("system", defaults.get("system")),
                scorer=raw.get("scorer", defaults.get("scorer", "exact")),
                tags=list(raw.get("tags", []) or []),
                kwargs=dict(raw.get("kwargs", {}) or {}),
            )
        )
    if not cases:
        raise ValueError(f"No cases found in {p}")
    return EvalSuite(
        name=name,
        cases=cases,
        description=description,
        defaults=defaults,
        file_name=p.name,
        file_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )
