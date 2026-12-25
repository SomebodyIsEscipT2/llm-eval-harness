"""Tests for what a run artifact records about the run, and what it leaves out."""

import hashlib
import json

import httpx
import pytest
import respx

from harness.cli import main
from harness.eval_file import Case, EvalSuite
from harness.providers.base import Completion, Provider, ProviderError, Usage
from harness.runner import run_suite
from harness.version import __version__

URL = "https://api.openai.com/v1/chat/completions"
FAKE_KEY = "sk-fake-0123456789abcdef"
EVAL = 'name: demo\ncases:\n  - input: "2+2?"\n    expected: "4"\n'


def _reply(text="4", model="gpt-4o-mini-2024-07-18"):
    return httpx.Response(
        200, json={"model": model, "choices": [{"message": {"content": text}}]}
    )


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run EVAL through the CLI and return the artifact's text."""
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("HARNESS_TEST_MARKER", "env-value-that-must-not-leak")

    def _run(*extra, name="demo.yaml", text=EVAL):
        eval_file = tmp_path / name
        eval_file.write_bytes(text.encode("utf-8"))
        out = tmp_path / "out.json"
        main(["run", str(eval_file), "--provider", "openai_compat", "--json", str(out), *extra])
        return out.read_text(encoding="utf-8")

    return _run


@respx.mock
def test_artifact_describes_the_run(run):
    respx.post(URL).mock(return_value=_reply())
    data = json.loads(run("--model", "gpt-4o-mini", "--concurrency", "3", "--retries", "2"))
    assert data["schema_version"] == 1
    assert data["harness_version"] == __version__
    assert data["eval_file"] == {
        "name": "demo.yaml",
        "sha256": hashlib.sha256(EVAL.encode("utf-8")).hexdigest(),
    }
    assert data["settings"] == {"concurrency": 3, "retries": 2}
    assert data["model"] == "gpt-4o-mini"
    assert data["cases"][0]["response_model"] == "gpt-4o-mini-2024-07-18"


@respx.mock
def test_artifact_has_no_key_environment_or_path(run, tmp_path):
    respx.post(URL).mock(return_value=_reply())
    text = run()
    assert FAKE_KEY not in text
    assert "env-value-that-must-not-leak" not in text
    assert str(tmp_path) not in text


@respx.mock
def test_key_quoted_in_an_error_is_redacted(run):
    respx.post(URL).mock(
        return_value=httpx.Response(401, text=f"Incorrect API key provided: {FAKE_KEY}")
    )
    text = run()
    assert FAKE_KEY not in text
    assert json.loads(text)["cases"][0]["error"] == (
        "returned 401: Incorrect API key provided: [redacted]"
    )


@respx.mock
def test_judge_key_quoted_in_an_error_is_redacted(run, monkeypatch):
    judge_key = "sk-or-fake-judge-key-42"
    monkeypatch.setenv("OPENROUTER_API_KEY", judge_key)
    respx.post(URL).mock(return_value=_reply())
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(401, text=f"bad key {judge_key}")
    )
    text = run(text=EVAL + "    scorer: {type: llm_judge, judge_model: some/judge}\n")
    assert judge_key not in text
    case = json.loads(text)["cases"][0]
    assert "bad key [redacted]" in case["error"]
    assert "bad key [redacted]" in case["detail"]


@respx.mock
@pytest.mark.parametrize("path", ["/srv/models/llama.gguf", "C:\\models\\llama.gguf"])
def test_model_named_by_path_keeps_only_the_file_name(run, path):
    respx.post(URL).mock(return_value=_reply(model=path))
    data = json.loads(run("--model", path))
    assert data["model"] == "llama.gguf"
    assert data["cases"][0]["response_model"] == "llama.gguf"


class _Provider(Provider):
    name = "fake"
    api_key = "x"

    def __init__(self, fail=False):
        self.fail = fail

    async def complete(self, prompt, *, system=None, model=None, **kwargs):
        if self.fail:
            raise ProviderError("next box is full")
        return Completion(text="1", model="openai/gpt-4o", usage=Usage())


async def test_suite_without_a_file_and_failed_case():
    suite = EvalSuite(name="t", cases=[Case(input="a", expected="1")])
    result = await run_suite(suite, _Provider(fail=True), concurrency=0, retries=0)
    data = result.to_dict()
    assert data["eval_file"] is None
    assert data["settings"] == {"concurrency": 1, "retries": 0}  # what was used
    assert data["cases"][0]["response_model"] is None
    # a one-letter placeholder key isn't cut out of messages
    assert data["cases"][0]["error"] == "next box is full"


async def test_slash_in_a_model_id_is_not_a_path():
    suite = EvalSuite(name="t", cases=[Case(input="a", expected="1")])
    data = (await run_suite(suite, _Provider(), model="openai/gpt-4o")).to_dict()
    assert data["model"] == "openai/gpt-4o"
    assert data["cases"][0]["response_model"] == "openai/gpt-4o"


NEW_FIELDS = ("schema_version", "harness_version", "eval_file", "settings")


def _diff(tmp_path, capsys, base, cand):
    for name, data in (("base", base), ("cand", cand)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "diff.json"
    capsys.readouterr()
    code = main(
        ["diff", str(tmp_path / "base.json"), str(tmp_path / "cand.json"), "--json", str(out)]
    )
    return code, capsys.readouterr().out, json.loads(out.read_text(encoding="utf-8"))


@respx.mock
def test_diff_warns_when_the_eval_file_changed(run, tmp_path, capsys):
    respx.post(URL).mock(return_value=_reply())
    base = json.loads(run())
    same = json.loads(run(name="renamed.yaml"))
    edited = json.loads(run(text=EVAL + "# edited\n"))

    code, text, data = _diff(tmp_path, capsys, base, edited)
    assert "eval file changed" in text
    assert data["eval_file_changed"] is True
    assert code == 0  # unchanged results still exit 0

    code, text, data = _diff(tmp_path, capsys, base, same)
    assert "eval file changed" not in text
    assert data["eval_file_changed"] is False
    assert code == 0


@respx.mock
@pytest.mark.parametrize("old_sides", [("base",), ("cand",), ("base", "cand")])
def test_diff_accepts_artifacts_without_the_new_fields(run, tmp_path, capsys, old_sides):
    respx.post(URL).mock(return_value=_reply())
    sides = {
        "base": json.loads(run()),
        "cand": json.loads(run(text=EVAL + "# edited\n")),
    }
    for side in old_sides:
        for key in NEW_FIELDS:
            del sides[side][key]
        del sides[side]["cases"][0]["response_model"]
    code, text, _ = _diff(tmp_path, capsys, sides["base"], sides["cand"])
    assert code == 0
    assert "\u26a0" not in text
