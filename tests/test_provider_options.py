"""Options shared by every provider: --base-url and HARNESS_TLS_VERIFY."""

import httpx
import pytest
import respx

from harness.cli import main
from harness.providers import get

KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai_compat": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": None,
}
CHAT = {"model": "m", "choices": [{"message": {"content": "4"}}], "usage": {}}
REPLIES = {
    "openrouter": ("/chat/completions", CHAT),
    "openai_compat": ("/chat/completions", CHAT),
    "anthropic": ("/messages", {"model": "m", "content": [{"type": "text", "text": "4"}]}),
    "ollama": ("/api/generate", {"model": "m", "response": "4"}),
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("HARNESS_TLS_VERIFY", raising=False)
    for key in filter(None, KEYS.values()):
        monkeypatch.setenv(key, "test-key")


@pytest.fixture
def suite(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text('cases:\n  - input: "2+2?"\n    expected: "4"\n')
    return str(f)


@pytest.mark.parametrize("name", sorted(KEYS))
@pytest.mark.parametrize("base", ["http://localhost:8000/v1", "http://localhost:8000/v1/"])
def test_base_url_reaches_the_chosen_provider(suite, name, base):
    path, reply = REPLIES[name]
    with respx.mock:  # any other URL fails the test
        route = respx.post(f"http://localhost:8000/v1{path}").mock(
            return_value=httpx.Response(200, json=reply)
        )
        assert main(["run", suite, "--provider", name, "--base-url", base]) == 0
    assert route.call_count == 1


@pytest.mark.parametrize("bad", ["localhost:8000", "", "ftp://host", "http://", "http://host:port"])
def test_base_url_that_is_not_http_is_refused_before_any_call(suite, capsys, bad):
    with respx.mock:
        assert main(["run", suite, "--provider", "ollama", "--base-url", bad]) == 2
        assert respx.calls.call_count == 0
    assert "--base-url" in capsys.readouterr().err


@pytest.mark.parametrize("name", sorted(KEYS))
@pytest.mark.parametrize(
    "env, expected",
    [
        (None, True),
        ("", True),
        ("1", True),
        ("true", True),
        ("0", False),
        ("false", False),
        ("No", False),
        (" OFF ", False),
        ("/path/to/ca.pem", "/path/to/ca.pem"),
    ],
)
def test_tls_verify_env_works_the_same_everywhere(monkeypatch, name, env, expected):
    if env is not None:
        monkeypatch.setenv("HARNESS_TLS_VERIFY", env)
    seen = []
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: seen.append(kw["verify"]))
    get(name)()._get_client()
    assert seen == [expected]


@pytest.mark.parametrize("name", sorted(KEYS))
def test_explicit_verify_wins_over_the_environment(monkeypatch, name):
    monkeypatch.setenv("HARNESS_TLS_VERIFY", "0")
    assert get(name)(verify=True).verify is True
    assert get(name)(verify="/other.pem").verify == "/other.pem"
    monkeypatch.setenv("HARNESS_TLS_VERIFY", "/path/to/ca.pem")
    assert get(name)(verify=False).verify is False
