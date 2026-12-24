"""CLI entrypoint: run an eval suite, or diff two run artifacts."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

from harness.diff import compare, format_diff, load_artifact
from harness.eval_file import load_suite
from harness.providers import resolve_provider
from harness.report import report
from harness.runner import run_suite
from harness.version import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="harness",
        description="Run structured evaluations against an LLM provider, and diff runs.",
    )
    p.add_argument(
        "--version", action="version", version=f"llm-eval-harness {__version__}"
    )
    sub = p.add_subparsers(dest="command")

    # --- run (default) ---
    run = sub.add_parser("run", help="Run an eval suite")
    run.add_argument("eval_file", help="Path to a .json/.yaml eval suite")
    run.add_argument(
        "--provider",
        default=None,
        help="Provider name (default: inferred from --model, else openrouter)",
    )
    run.add_argument("--model", default=None)
    run.add_argument(
        "--base-url",
        default=None,
        metavar="URL",
        help="Send the tested model's requests to this API base URL",
    )
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--retries", type=int, default=1)
    run.add_argument("--json", dest="json_out", default=None)
    run.add_argument("--failures-only", action="store_true")
    run.add_argument("--costs", default=None, help="JSON price-table overlay")

    # --- diff ---
    diff = sub.add_parser("diff", help="Compare two run artifacts")
    diff.add_argument("baseline")
    diff.add_argument("candidate")
    diff.add_argument("--show-all", action="store_true", help="Include unchanged cases")
    diff.add_argument("--json", dest="json_out", default=None)
    diff.add_argument(
        "--fail-on-regression",
        dest="fail_on_regression",
        action="store_true",
        default=True,
        help="Exit 1 on a regression, 2 if errored cases leave it unclear (default)",
    )
    diff.add_argument(
        "--no-fail-on-regression",
        dest="fail_on_regression",
        action="store_false",
        help="Exit 0 whatever the comparison shows",
    )

    # --- validate ---
    validate = sub.add_parser(
        "validate", help="Check eval files offline (no model or network calls)"
    )
    validate.add_argument("files", nargs="+", metavar="FILE")

    p.add_argument("legacy", nargs="?", help=argparse.SUPPRESS)
    return p


def _normalize_argv(argv: Optional[list]) -> Optional[list]:
    """Backwards compatibility: `harness eval.yaml` == `harness run eval.yaml`.

    If no known subcommand is given first, and the first argument is a file
    path, inject `run`.
    """
    if argv is None:
        argv = sys.argv[1:]
    else:
        argv = list(argv)
    known = {"run", "diff", "validate"}
    if argv and argv[0] not in known and not argv[0].startswith("-"):
        argv = ["run"] + argv
    return argv


def _is_http_url(url: str) -> bool:
    import httpx

    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.host)


async def _arun(args: argparse.Namespace) -> int:
    options = {}
    if args.base_url is not None:
        if not _is_http_url(args.base_url):
            print(
                f"error: --base-url must be an http:// or https:// URL, "
                f"got {args.base_url!r}",
                file=sys.stderr,
            )
            return 2
        options["base_url"] = args.base_url

    try:
        suite = load_suite(args.eval_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    from harness.providers import get as get_provider
    from harness.providers.base import ProviderError
    from harness.pricing import load_prices

    try:
        provider_cls = get_provider(resolve_provider(args.provider, args.model))
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        provider = provider_cls(**options)
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        prices = load_prices(getattr(args, "costs", None))
    except FileNotFoundError as exc:
        await provider.aclose()
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        result = await run_suite(
            suite,
            provider,
            model=args.model,
            concurrency=args.concurrency,
            retries=args.retries,
            prices=prices,
        )
    except ProviderError as exc:  # a judge that can't start; no model was called
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        await provider.aclose()

    print(report(result, only_failures=args.failures_only))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"\nartifact written to {args.json_out}")

    return 0 if result.passed == result.total else 1


def _run_diff(args: argparse.Namespace) -> int:
    try:
        baseline = load_artifact(args.baseline)
        candidate = load_artifact(args.candidate)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = compare(baseline, candidate)
    print(format_diff(result, show_all=args.show_all))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"\ndiff written to {args.json_out}")

    if not args.fail_on_regression:
        return 0
    if result.regressed:
        return 1
    return 2 if result.errored else 0


def _validate_file(path: str) -> Optional[str]:
    """Load one eval file and build its scorers; return a reason if invalid.

    Mirrors what a real run does (``load_suite`` + ``build_scorer`` per case)
    but never constructs a provider, so no network is touched.
    """
    import yaml

    from harness.scorers import build as build_scorer

    p = Path(path)
    if p.is_dir():
        return "is a directory, not an eval file"
    try:
        suite = load_suite(p)
    except FileNotFoundError:
        return "file not found"
    except json.JSONDecodeError as exc:
        return f"invalid JSON: {exc}"
    except yaml.YAMLError as exc:
        return f"invalid YAML: {exc}"
    except AttributeError:
        # load_suite calls dict methods on the document and on each case.
        return "expected a mapping with a 'cases' list of mappings"
    except Exception as exc:  # bad case shapes, unreadable files, ...
        return str(exc) or type(exc).__name__

    for i, case in enumerate(suite.cases):
        try:
            build_scorer(case.scorer)
        except KeyError as exc:
            msg = exc.args[0] if exc.args else ""
            if isinstance(msg, str) and msg.startswith("Unknown scorer"):
                return f"case #{i}: {msg}"
            return f"case #{i}: scorer spec missing key {msg!r}"
        except Exception as exc:  # bad regex, unexpected scorer options, ...
            return f"case #{i}: invalid scorer {case.scorer!r}: {exc}"
    return None


def _run_validate(args: argparse.Namespace) -> int:
    ok = True
    for path in args.files:
        reason = _validate_file(path)
        if reason is None:
            print(f"OK   {path}")
        else:
            ok = False
            print(f"FAIL {path}: {reason}")
    return 0 if ok else 1


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    try:
        if args.command == "diff":
            return _run_diff(args)
        if args.command == "validate":
            return _run_validate(args)
        return asyncio.run(_arun(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
