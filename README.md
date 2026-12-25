# llm-eval-harness

[![CI](https://github.com/SomebodyIsEscipT2/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/SomebodyIsEscipT2/llm-eval-harness/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Run structured evaluations against any LLM provider — and see what changed.**

`llm-eval-harness` lets you define test cases for an LLM, run them against a
provider, and get a clear report: pass rate, cost, latency, and regression
diffs between model versions. Static evals you can put in CI.

## Why

Model quality drifts. A prompt that worked yesterday can regress when a
provider updates a model. Swapping models is a decision that needs evidence.
This harness makes "is model B better than model A on *my* task?" a
one-command answer instead of a vibe.

## Quick start

```bash
pip install -e ".[dev]"

export OPENROUTER_API_KEY=sk-or-...

harness evals/arithmetic.yaml --model openrouter/openai/gpt-4o-mini
```

Example output (illustrative numbers):

```
suite      arithmetic-basics
provider   openrouter
model      openrouter/openai/gpt-4o-mini
pass rate  5/5 (100.0%)
latency    412 ms avg, 401 ms p50, 466 ms p95
tokens     186 total (95 prompt / 91 completion)
cost       $0.0001 (estimated)

by tag
  easy       3/3 (100.0%)
  math       5/5 (100.0%)
  medium     1/1 (100.0%)
  reasoning  1/1 (100.0%)

  #  STATUS  SCORE       MS  INPUT
----------------------------------
  0  PASS     1.00      380  What is 2 + 2? Reply with just the number.
  1  PASS     1.00      401  What is 7 * 6? Reply with just the number.
  2  PASS     1.00      395  What is 15 - 9? Reply with just the number.
  3  PASS     1.00      402  What is 100 / 4? Reply with just the number.
  4  PASS     1.00      482  Is 17 a prime number? Reply yes or no.
```

A case counts under each of its tags, and cases without one are listed as
`(untagged)`. If no case has tags, that section is left out. The latency
figures cover only cases where the model answered, and p50 and p95 interpolate
between cases, so with few cases p95 is close to the slowest one.

Write a JSON artifact for later comparison:

```bash
harness evals/arithmetic.yaml --json runs/baseline.json
```

### What the artifact records

Besides the `summary` and each case's result, the artifact says how the run was
made:

| Field | Meaning |
| --- | --- |
| `schema_version` | Version of the artifact format, currently `1` |
| `harness_version` | The harness version that wrote it |
| `eval_file` | The eval file's `name` and the `sha256` of its bytes |
| `settings` | The `concurrency` and `retries` used |
| `model` | The model you asked for |
| `summary.by_tag` | `total`, `passed` and `pass_rate` for each tag; empty if no case has tags |
| `summary.avg_latency_ms`, `latency_p50_ms`, `latency_p95_ms` | Latency of the cases the model answered; `null` if it answered none |
| `cases[].response_model` | The model name in the provider's reply, often a dated version; `null` if the call failed |

The harness never records environment variables. It replaces your API keys with
`[redacted]` if an error message quotes them, and keeps only the file name of
the eval file and of a model named by an absolute path. Prompts and model
outputs are saved as they are.

## Defining an eval

YAML or JSON. Each case has an input, an optional expected value, and a scorer.

```yaml
name: arithmetic-basics
defaults:
  scorer: exact:ci          # case-insensitive exact match
cases:
  - input: "What is 2 + 2? Reply with just the number."
    expected: "4"
    tags: [math]
  - input: "Is 17 prime? Reply yes or no."
    expected: "yes"
    tags: [math, reasoning]
```

Put `input` and `expected` in quotes. Unquoted numbers are turned into text
(`expected: 4` becomes `"4"`), but YAML may rewrite them first: `1.10` becomes
`"1.1"`. Unquoted `yes`, `no` and dates, and lists or mappings, are rejected
with a message naming the case.

### When a case goes wrong

One bad case never loses the rest of the run. If a provider keeps failing or
replies with something that isn't JSON, or a scorer hits an error, that case
fails with the reason in its `error` field and the other cases still finish.

`--retries` (default 1) sets how many times a failed call to the tested model is
repeated. Only failures that may pass are retried: network errors, unreadable
replies, and HTTP 408, 409, 429 and 5xx. Other 4xx errors, such as a wrong API
key, fail at once. When a 429 or 503 has a `Retry-After` header in seconds, the
harness waits that long, up to 30 seconds; otherwise it backs off from 0.4
seconds, doubling each time. Calls to an `llm_judge` model are not retried.

### Validating eval files

Check eval files before spending tokens. `validate` loads each file and builds
every case's scorer exactly as a run would, but never calls a model or the
network (no API key needed):

```bash
harness validate evals/*.yaml
```

It prints `OK   <file>` for each valid file and exits 0. For an invalid file
(bad YAML/JSON, no cases, a case missing `input`, an unquoted `yes` in
`expected`, an unknown scorer type or judge provider, an invalid regex
pattern, …) it prints `FAIL <file>: <reason>`, keeps checking the
remaining files, and exits 1.

## Architecture

```
src/harness/
  providers/     one interface, many backends (openrouter · openai_compat · ollama · anthropic)
  scorers/       exact · contains · regex · json_schema · llm_judge
  eval_file.py   YAML/JSON suite loading
  runner.py      async execution, retries, token/latency capture
  report.py      summary, per-tag and per-case tables
  cli.py         the `harness` command
```

Design notes:

- **Providers stay dumb.** A provider returns a completion; it never scores,
  retries, or persists. That keeps adding a backend to ~50 lines.
- **Scorers stay pure.** Given output and expected, return pass/fail + score.
  No network, so trivially testable. The one exception is `llm_judge`, which
  asks a model; the runner hands it a provider.
- **The runner owns the hard parts.** Concurrency, retries with backoff, and
  recording usage so a run is reproducible.

## Roadmap

- [x] Provider abstraction + OpenRouter
- [x] Scorers: exact, contains, regex
- [x] Async runner with token/latency capture
- [x] CLI report
- [x] JSON-schema scorer
- [x] LLM-as-judge scorer (fixed judge model for comparability)
- [x] `harness diff runA.json runB.json` — regression detection
- [x] OpenAI-compatible + local (Ollama) providers
- [x] Cost estimation from model price tables

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

Tests mock all network calls, so the suite runs offline and in CI.

## License

MIT — see [LICENSE](LICENSE).

## Scorers

| Scorer | Spec | Passes when |
| --- | --- | --- |
| Exact match | `exact` / `exact:ci` | Output equals expected (optionally case-insensitive) |
| Contains | `{type: contains, case_sensitive: false}` | Output contains the needle(s) |
| Regex | `{type: regex, pattern: "..."}` | Output matches the pattern |
| JSON schema | `{type: json_schema, schema: {...}}` | Output parses as JSON and satisfies the schema |
| LLM judge | `{type: llm_judge, judge_model: "...", threshold: 0.7}` | A pinned judge model grades the answer at or above the threshold |

### Structured output

Ask for JSON and assert its shape, without an extra dependency:

```yaml
defaults:
  scorer:
    type: json_schema
    schema:
      type: object
      required: [title, priority]
      properties:
        title: {type: string}
        priority: {type: string, enum: [low, medium, high]}
```

The scorer pulls JSON out of fences or prose, then checks `type`,
`required`, `properties`, `items`, and `enum`. No network, no dependency.

### Graded (open-ended) answers

For summaries and other answers with no single correct string, use a judge —
with a **pinned model** so runs stay comparable, and structured output so a
missing verdict fails loudly instead of silently passing:

```yaml
defaults:
  scorer:
    type: llm_judge
    judge_model: openai/gpt-4o-mini
    judge_provider: openrouter   # optional
    threshold: 0.7
```

`judge_provider` is any name from [Providers](#providers). Without it, the
provider is inferred from `judge_model` the same way as for `--model`: an
`anthropic/` prefix uses Anthropic directly and anything else uses OpenRouter.
The judge needs its own provider's API key, even when the tested model runs
elsewhere. If that key is missing, the run stops with exit code 2 before any
model is called.

The judge sees the case's `input`, its `expected` value if there is one, and
the answer. The JSON artifact lists the judges under `judges` and keeps their
tokens in `judge_usage`, separate from the tested model's `usage`. The
estimated cost covers the tested model only, not the judge.

## TLS-intercepting environments

If your network intercepts TLS (corporate proxy, egress gateway), Python's
SSL stack may reject the chain even where `curl` works. Point the harness at
a CA bundle, or disable verification for a trusted local proxy:

```bash
HARNESS_TLS_VERIFY=/path/to/ca-bundle.pem harness evals/arithmetic.yaml
HARNESS_TLS_VERIFY=0 harness evals/arithmetic.yaml   # trusted local proxy only
```

It applies to every provider. `0`, `false`, `no` and `off` disable verification.

## Regression diff

Run a suite twice — before and after a model or prompt change — then diff the
two artifacts. The command exits non-zero when anything regressed or couldn't
be compared, so it drops straight into CI.

```bash
harness run evals/arithmetic.yaml --model openai/gpt-4o-mini --json runs/base.json
harness run evals/arithmetic.yaml --model openai/gpt-4o     --json runs/cand.json

harness diff runs/base.json runs/cand.json
```

```
verdict    REGRESSION
baseline   openai/gpt-4o-mini  (100.0%)
candidate  openai/gpt-4o       (66.7%)
regressed  1   fixed  0   still pass  2   still fail  0   errored  0

REGRESSED (passed before, fails now)
  #1   7*6?
        ↳ output differs
```

Each case is classified as `regressed`, `fixed`, `still_pass`, `still_fail`,
`errored`, `added`, or `removed`. A case present in both runs is `errored` when
either run recorded an `error` for it, such as a provider outage or a rate
limit. That says nothing about the model, so it never counts as a regression or
a fix; the diff lists it with its error. If a case's input text changed between runs the diff
flags it (⚠), so a mis-aligned comparison is visible rather than silent.
It also warns when the two artifacts record different `eval_file` hashes, which
catches changes to an expected value or a scorer. The warning doesn't change the
exit code, and artifacts from versions that didn't record a hash get none.
Use `--show-all` to include unchanged cases and `--json out.json` to write a
machine-readable diff.

| Verdict | When | Exit code |
| --- | --- | --- |
| `REGRESSION` | At least one case regressed | 1 |
| `INCONCLUSIVE` | Nothing regressed, but at least one case errored | 2 |
| `IMPROVED` | At least one case was fixed, none regressed or errored | 0 |
| `UNCHANGED` | Anything else | 0 |

`--no-fail-on-regression` makes all four exit 0. An artifact that is missing or
unreadable always exits 2.

### CI gate

`harness run` exits 1 when any case fails, which would stop the job before the
diff. Allow that exit code, so only the comparison decides:

```yaml
- run: harness run evals/arithmetic.yaml --json runs/base.json || [ $? -eq 1 ]
- run: harness run evals/arithmetic.yaml --model "$NEW_MODEL" --json runs/cand.json || [ $? -eq 1 ]
- run: harness diff runs/base.json runs/cand.json   # fails on a regression or errors
```

## Providers

| Provider | Name | Notes |
| --- | --- | --- |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY`; model IDs like `openai/gpt-4o-mini` |
| OpenAI-compatible | `openai_compat` | `OPENAI_API_KEY`; works with Groq, Together, vLLM, LM Studio via `--base-url` |
| Ollama (local) | `ollama` | No key; talks to `http://localhost:11434` |
| Anthropic (Claude) | `anthropic` | `ANTHROPIC_API_KEY`; calls the Messages API directly. Chosen automatically for `--model anthropic/<model-id>` |

When `--provider` is omitted, an `anthropic/` model prefix selects the
Anthropic provider and anything else uses OpenRouter. To reach Claude through
OpenRouter instead, pass `--provider openrouter` explicitly.

Claude 4.7 and later models, including all Claude 5.x models, reject a
`temperature` setting. The provider therefore sends the harness's temperature
only to Claude 3.x and Claude 4.0–4.6. Newer models run at Anthropic's default
sampling, so their results can vary from run to run.

```bash
harness run evals/arithmetic.yaml --model anthropic/claude-sonnet-5-5
harness run evals/arithmetic.yaml --provider ollama --model llama3.1
harness run evals/arithmetic.yaml --provider openai_compat --model gpt-4o-mini
```

`--base-url` sends the tested model's requests to another server. It works with
every provider and replaces the default base URL, including any `/v1`:

```bash
harness run evals/arithmetic.yaml --provider openai_compat \
  --base-url http://localhost:8000/v1 --model my-model
harness run evals/arithmetic.yaml --provider ollama \
  --base-url http://192.168.1.20:11434 --model llama3.1
```

The provider's API key is sent to that server, so only use one you trust.
`openai_compat` always needs `OPENAI_API_KEY`; if your server doesn't check
keys, set it to any value. An `llm_judge` keeps its own provider's default URL.

## Cost estimation

Every case records estimated cost when the model is in the price table
(`harness/pricing.py`, USD per 1M tokens). An unpriced model yields **no**
cost rather than a guessed one.

The price is looked up by the model name in the provider's reply. An exact match
in the table or your overlay always wins. Otherwise a name without a vendor, like
`gpt-4o-mini`, matches `openai/gpt-4o-mini` (or `anthropic/…` for Claude), and a
dated name, like `gpt-4o-mini-2024-07-18`, uses the undated model's price. Nothing
else is matched, so `gpt-4o-mini` can't pick up the price of `gpt-4o`.

- Ollama models get a cost only if you price them yourself with `--costs`.
- With `openai_compat`, OpenAI's price is used for OpenAI model names even when
  `--base-url` points to another server.
- `claude-haiku-5-5` has no built-in price, because Anthropic charges more per
  token for prompts over 100,000 tokens.
- OpenRouter's own spelling of newer Claude models may differ from the table's
  (`claude-sonnet-5-5`). Those runs show no cost unless you add the name.

Overlay your own prices with `--costs`:

```json
{ "my/model": { "prompt_per_m": 1.0, "completion_per_m": 2.0 } }
```

```bash
harness run evals/arithmetic.yaml --model my/model --costs prices.json
```
