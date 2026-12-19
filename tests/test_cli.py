"""Tests for the diff CLI subcommand argument handling."""

import pytest

from harness.cli import build_parser, main
from harness.version import __version__


def test_diff_subcommand_parses():
    parser = build_parser()
    args = parser.parse_args(["diff", "base.json", "cand.json"])
    assert args.command == "diff"
    assert args.baseline == "base.json"
    assert args.candidate == "cand.json"


def test_run_subcommand_still_works():
    parser = build_parser()
    args = parser.parse_args(["run", "evals/x.yaml", "--model", "m"])
    assert args.command == "run"
    assert args.eval_file == "evals/x.yaml"
    assert args.model == "m"


def test_diff_show_all_flag():
    parser = build_parser()
    args = parser.parse_args(["diff", "a.json", "b.json", "--show-all"])
    assert args.show_all is True


def test_diff_json_out_flag():
    parser = build_parser()
    args = parser.parse_args(["diff", "a.json", "b.json", "--json", "out.json"])
    assert args.json_out == "out.json"


def test_diff_fail_on_regression_default_true():
    parser = build_parser()
    args = parser.parse_args(["diff", "a.json", "b.json"])
    assert args.fail_on_regression is True


def test_diff_no_fail_flag():
    parser = build_parser()
    args = parser.parse_args(["diff", "a.json", "b.json", "--no-fail-on-regression"])
    assert args.fail_on_regression is False


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"llm-eval-harness {__version__}"


VALID_YAML = """\
name: ok
cases:
  - input: "2+2?"
    expected: "4"
    scorer: exact:ci
  - input: "say hi"
    scorer: {type: regex, pattern: "^hi"}
  - input: "grade me"
    scorer: {type: llm_judge, judge_model: some/model}
"""


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def boom(*a, **k):
        raise AssertionError("validate must not touch the network")

    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)


def test_validate_valid_file(tmp_path, capsys):
    f = tmp_path / "ok.yaml"
    f.write_text(VALID_YAML)
    assert main(["validate", str(f)]) == 0
    out = capsys.readouterr().out
    assert out.strip() == f"OK   {f}"


def test_validate_shipped_evals(capsys):
    from pathlib import Path

    files = sorted(str(p) for p in Path(__file__).parent.parent.glob("evals/*.yaml"))
    assert files
    assert main(["validate", *files]) == 0
    assert capsys.readouterr().out.count("OK ") == len(files)


def test_validate_bad_yaml(tmp_path, capsys):
    f = tmp_path / "bad.yaml"
    f.write_text("cases:\n  - input: [unclosed\n")
    assert main(["validate", str(f)]) == 1
    out = capsys.readouterr().out
    assert str(f) in out and "invalid YAML" in out


def test_validate_missing_cases(tmp_path, capsys):
    f = tmp_path / "empty.yaml"
    f.write_text("name: empty\n")
    assert main(["validate", str(f)]) == 1
    out = capsys.readouterr().out
    assert str(f) in out and "No cases found" in out


def test_validate_unknown_scorer(tmp_path, capsys):
    f = tmp_path / "unknown.yaml"
    f.write_text('cases:\n  - input: "x"\n    scorer: nope\n')
    assert main(["validate", str(f)]) == 1
    out = capsys.readouterr().out
    assert str(f) in out and "Unknown scorer 'nope'" in out


def test_validate_bad_regex_does_not_abort_batch(tmp_path, capsys):
    bad = tmp_path / "regex.yaml"
    bad.write_text('cases:\n  - input: "x"\n    scorer: {type: regex, pattern: "["}\n')
    good = tmp_path / "ok.yaml"
    good.write_text(VALID_YAML)
    assert main(["validate", str(bad), str(good)]) == 1
    out = capsys.readouterr().out
    assert f"FAIL {bad}: case #0: invalid scorer" in out
    assert f"OK   {good}" in out


def test_validate_directory_and_missing_file_do_not_abort_batch(tmp_path, capsys):
    good = tmp_path / "ok.yaml"
    good.write_text(VALID_YAML)
    missing = tmp_path / "missing.yaml"
    assert main(["validate", str(tmp_path), str(missing), str(good)]) == 1
    out = capsys.readouterr().out
    assert f"FAIL {tmp_path}: is a directory" in out
    assert f"FAIL {missing}: file not found" in out
    assert f"OK   {good}" in out


@pytest.mark.parametrize(
    "content",
    [
        "- just\n- a list\n",
        "cases:\n  - plain string\n",
        'cases:\n  - input: "x"\n    scorer: {pattern: "a"}\n',
        'cases:\n  - input: "x"\n    scorer: {type: exact, bogus: 1}\n',
        "cases: null\n",
    ],
)
def test_validate_malformed_shapes_report_cleanly(tmp_path, capsys, content):
    f = tmp_path / "shape.yaml"
    f.write_text(content)
    assert main(["validate", str(f)]) == 1
    assert f"FAIL {f}: " in capsys.readouterr().out
