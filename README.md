# genai-unit-economics

**Status: v0.1.0, a Python package and CLI. Synthetic data only.**

Token dashboards tell you what the model cost. They don't tell you what a *resolved case* cost, where the money leaked on the way, or which budget owner should pay for it.

`genai-unit-economics` reads the telemetry an AI system already emits — OpenTelemetry GenAI spans (`gen_ai.*`) — joins it to a business outcome (resolved, escalated, reopened), and produces three things a budget owner can act on:

1. **Cost per resolved case**, end to end, including retries, tool calls, evaluation overhead and hand-offs.
2. **Leak metrics**: spend on cases that never resolved, retried and abandoned calls, cache misses, and evaluation (LLM-as-judge) overhead.
3. **A chargeback table** shaped after the FinOps FOCUS specification, keyed by team, product and budget owner.

## Why this exists

The pieces exist separately. Observability tools track tokens and cost per call; gateways attribute spend per team; FinOps tools ingest cloud bills. What's missing is the join between **cost** and **outcome** — the number that decides whether an AI workflow pays for itself.

This project is a reference implementation of that join, built on open standards:

- **OpenTelemetry GenAI semantic conventions** for spans, token usage and evaluation events — including the in-progress cost attributes being discussed by the OpenTelemetry GenAI SIG.
- **FinOps FOCUS** for the shape of the chargeback output.
- Bring-your-own pricing: a simple pricing file, or an existing community cost map, read rather than copied.

It grows out of my newsletter *AI Pilot to P&L* and three smaller reference repos: `cost-per-resolved-case` (the metric), `pilot-to-production-gates` (the readiness gates) and `llm-gateway-controls` (attribution and budgets at the gateway).

## What v0.1.0 does

- Reads OTLP JSON trace exports and normalises `gen_ai.*` spans (agents, model calls, tools, evaluations), pinned to a specific release of the GenAI semantic conventions ([docs/conventions.md](docs/conventions.md)).
- Prices every model call by token class (input, output, cache read, cache write, reasoning), and keeps a cost the telemetry already carries when it exists.
- Rolls cost up through nested agent spans **without double counting**.
- Joins spans to case outcomes and computes cost per resolved case, cost per escalation and the leak metrics.
- Exports FOCUS-aligned chargeback rows (CSV or JSONL).
- Ships a seeded synthetic trace generator, so everything runs without real data.

v0.2 (January 2027) adds an OpenTelemetry Collector processor in Go that computes the same metrics in the pipeline.

## Walkthrough

Everything below runs on synthetic data from a made-up support assistant. The
model names, prices and teams are invented. Clone the repository and install
[uv](https://docs.astral.sh/uv/) first.

### 1. Make demo traces and outcome records

```console
$ uv run gue synth -o traces.json --outcomes outcomes.csv
```

`traces.json` is an OTLP JSON export of 20 cases (150 spans): an
`invoke_agent` root per case with `chat` and `execute_tool` spans under it,
sometimes a billing sub-agent, a few rate-limited or timed-out attempts and
their retries, prompt-cache reads and writes, reasoning tokens, and on about
half the cases an LLM-judge call marked with this project's
`gue.span.purpose = evaluation`. Each agent span also repeats the token usage of
every call below it, as some instrumentations do, which is the double-counting
trap described in the design notes. The same seed always gives the same file.

`outcomes.csv` is what a ticketing system might hold for the same cases:

```text
case_id,closed,reopened,escalated
case-00001,true,false,false
case-00002,true,false,false
...
```

### 2. Analyse them

```console
$ uv run gue analyze traces.json --pricing examples/pricing.yaml --outcomes outcomes.csv \
    --ownership examples/ownership.yaml --chargeback chargeback.csv
```

This is the report it prints, unedited (a test keeps this block in step with
the code):

<!-- report:start -->
```markdown
# GenAI unit economics

Traces: `traces.json` (150 spans in 20 traces) · Pricing: `examples/pricing.yaml` (3 models) · Outcomes: `outcomes.csv` (20 records) · Ownership: `examples/ownership.yaml`

## Headline

| Metric | Value |
| --- | ---: |
| Cost per resolved case | USD 0.0382 |
| Cost per escalation | USD 0.0379 |
| Spend on cases | USD 0.6116 |
| Cases | 20 (16 resolved) |
| Model calls on cases | 66 |

Cost per resolved case divides the spend on **every** case, however it ended, by the cases that were closed and not reopened, whoever closed them.

## Outcomes

| Cases | Count | Spend | Share of spend |
| --- | ---: | ---: | ---: |
| Resolved | 16 | USD 0.4855 | 79.4% |
| Unresolved | 4 | USD 0.1261 | 20.6% |
| Outcome unknown | 0 | 0 | 0.0% |
| Escalated (any status) | 3 | USD 0.1137 | 18.6% |

Escalated cases are also counted under their status: resolved if a person closed them.

## Leaks

| Leak | Spend | Share of all spend |
| --- | ---: | ---: |
| Unresolved spend | USD 0.1261 | 20.6% |
| Failed calls, retried | USD 0.0316 | 5.2% |
| Failed calls, abandoned | 0 | 0.0% |
| Evaluation overhead | USD 0.0047 | 0.8% |
| Cache-miss premium (estimate) | USD 0.0821 | 13.4% |

These overlap (a failed judge call on an unresolved case is in three rows), so they **must not be added up**.

The cache-miss premium covers 52 of 52 work calls (28,800 prefix tokens not served from cache).

## Chargeback by owner

| Team | Product | Budget owner | Spend | Calls |
| --- | --- | --- | ---: | ---: |
| customer-support | support-assistant | support-lead | USD 0.5397 | 58 |
| payments | refunds | payments-lead | USD 0.0719 | 8 |

All model spend in the export, including spend outside any case, over 4 FOCUS-aligned rows (month charge periods).

## Data quality

Nothing to report.
```
<!-- report:end -->

How to read it:

- **Cost per resolved case** divides the spend on *all* cases by the resolved
  ones. Unresolved cases are not free; their spend is carried by the cases that
  did resolve. That is the number a budget owner should compare with the cost of
  a person handling the case.
- **The outcome records matter.** Run the same command without `--outcomes` and
  only 14 cases count as resolved, so cost per resolved case rises from
  USD 0.0382 to USD 0.0437. The difference is two escalated cases that a person
  went on to close: a trace cannot know that, a ticketing system can.
- **The leaks overlap.** They are views on the same spend, so they answer "where
  could I save" one question at a time, and are never added up.
- **Chargeback** covers all model spend in the export, including spend outside
  any case, so the owner rows add up to the bill the telemetry implies.

### 3. The chargeback file

`chargeback.csv` has one row per owner, provider, model and month, with FOCUS
column names. Selected columns from the run above:

| x_Team | ServiceName | BilledCost | ConsumedQuantity | x_BilledCalls |
| --- | --- | ---: | ---: | ---: |
| customer-support | demo-model-large | 0.358929 | 93099 | 43 |
| customer-support | demo-model-small | 0.00468225 | 15957 | 10 |
| customer-support | demo-reasoner | 0.17606 | 16189 | 5 |
| payments | demo-model-large | 0.071946 | 19978 | 8 |

It is *aligned with* FOCUS, not a conformant FOCUS dataset: telemetry knows what
each call cost at your prices, not the invoice, discounts or commitments behind
it. The column mapping is in [docs/conventions.md](docs/conventions.md#focus-chargeback-columns).

### Using your own data

- **Traces**: any OTLP JSON export, one document or one per line (the
  OpenTelemetry Collector `file` exporter writes the latter). Spans need
  `gen_ai.*` attributes from the pinned release; older names such as
  `gen_ai.usage.prompt_tokens` are read as fallbacks.
- **Cases**: put `gue.case.id` on the root span of each trace (this project's
  own attribute; the conventions have no notion of a case).
- **Prices**: a YAML file like [examples/pricing.yaml](examples/pricing.yaml),
  or `--pricing` pointed at a local copy of a community cost-map JSON. Nothing
  is downloaded.
- **Owners**: a YAML file like [examples/ownership.yaml](examples/ownership.yaml)
  that maps `service.name` and agent names to team, product and budget owner.

`gue analyze --help` lists the other options. The same steps are available as a
library: `read_otlp_json`, `roll_up`, `analyse`, `chargeback` and
`render_report` are exported from `genai_unit_economics`.

## Design notes

[docs/design.md](docs/design.md) explains the two decisions that shape the
numbers (how cost is rolled up without double counting, and how spans are
joined to outcomes) and lists open questions for the OpenTelemetry GenAI SIG.
[docs/conventions.md](docs/conventions.md) records every attribute and column
read or written, and which are this project's own.

## Plan

The build plan is in [ROADMAP.md](ROADMAP.md) and the changes in [CHANGELOG.md](CHANGELOG.md).

## Development

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```bash
uv sync                  # create the environment
uv run ruff check .      # lint
uv run ruff format .     # format
uv run mypy              # type-check (strict)
uv run pytest            # tests (including property-based tests)
```

CI runs the same checks on Python 3.11, 3.12 and 3.13 for every pull request.

## License

MIT — see [LICENSE](LICENSE).
