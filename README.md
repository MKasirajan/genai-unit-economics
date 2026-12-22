# genai-unit-economics

**Status: work in progress — v0.1.0 planned for 26 Dec 2026.**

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

## What v0.1.0 will do

- Read OTLP JSON trace exports and normalise `gen_ai.*` spans (agents, model calls, tools, evaluations).
- Price every model call by token class (input, output, cached, reasoning), and keep provider-reported cost when it exists.
- Roll cost up through nested agent spans **without double counting**.
- Join spans to case outcomes and compute cost per resolved case and the leak metrics.
- Export FOCUS-aligned chargeback rows (CSV/JSONL).
- Ship a seeded synthetic trace generator, so everything runs without real data.

v0.2 (January 2027) adds an OpenTelemetry Collector processor in Go that computes the same metrics in the pipeline.

## Try it

Everything below runs on synthetic data. `gue synth` writes demo traces and the
outcome records a ticketing system might hold for them; `gue analyze` prints a
one-page markdown report.

```bash
uv run gue synth -o traces.json --outcomes outcomes.csv
uv run gue analyze traces.json --pricing examples/pricing.yaml --outcomes outcomes.csv \
    --ownership examples/ownership.yaml --chargeback chargeback.csv
```

`--pricing` also takes a local copy of a community cost-map JSON. Without
`--outcomes`, the outcome on each trace decides (and an escalated case stays
unresolved, because a trace cannot know that a person closed it). `gue analyze
--help` lists the other options. A full walkthrough with real output comes with
v0.1.0.

## Plan

The build plan is in [ROADMAP.md](ROADMAP.md).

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
