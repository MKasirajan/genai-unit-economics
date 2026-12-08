# Roadmap

One step per pull request, reviewed and merged by me. December runs three build days a week alongside the smaller repos; January runs daily.

## v0.1.0 — Python package and CLI (Dec 2026)

- [x] **1. Project skeleton (Sat 5 Dec)** — uv, src layout, ruff (lint + format), strict mypy, pytest + hypothesis, GitHub Actions CI on Python 3.11–3.13, typed package, one test.
- [x] **2. Span model and OTLP reader (Tue 8 Dec)** — pin the `gen_ai.*` attribute names to a specific semantic-conventions-genai release (record the version and link in `docs/conventions.md`); Pydantic models for agent, model-call, tool and evaluation spans; reader for OTLP JSON trace exports; tests with hand-written fixtures.
- [ ] **3. Synthetic trace generator (Thu 10 Dec)** — seeded generator emitting realistic OTLP JSON: `invoke_agent` → `chat` / `execute_tool` trees, retries, cache hits, reasoning tokens, evaluation events, and a case outcome (resolved / escalated / reopened) on the root span. Round-trip tests through the reader.
- [ ] **4. Pricing adapter (Sat 12 Dec)** — price per token class from a YAML pricing file or a local copy of a community cost-map JSON (read, not vendored); prefer provider-reported cost when present and record `source = provider | local`, following the open OpenTelemetry cost proposal. Tests for each token class.
- [ ] **5. Cost roll-up without double counting (Tue 15 Dec)** — exclusive vs inclusive cost on nested spans; property-based tests (hypothesis) that a tree's inclusive cost equals the sum of its exclusive costs.
- [ ] **6. Outcome join and metrics (Thu 17 Dec)** — cost per resolved case (resolved = closed and not reopened, whoever closed it), cost per escalation, and leak metrics: unresolved spend, retry/abandon spend, cache-miss premium, evaluation overhead. Tests against the synthetic generator's known totals.
- [ ] **7. FOCUS-aligned chargeback export (Sat 19 Dec)** — check the current FOCUS release and record which columns are used and how they map; rows per team / product / budget owner per period; CSV and JSONL writers; tests.
- [ ] **8. CLI and report (Tue 22 Dec)** — `gue analyze traces.json --pricing pricing.yaml --outcomes outcomes.csv` printing a one-page markdown report; `gue synth` for demo data; tests.
- [ ] **9. Docs and release (Sat 26 Dec)** — README walkthrough with real output, design notes (double counting, outcome join, open questions for the OpenTelemetry GenAI SIG), CHANGELOG, version 0.1.0.

## v0.2.0 — OpenTelemetry Collector processor (Jan 2027)

Planned for January, detailed before it starts: a Go processor built with the OpenTelemetry Collector Builder that computes cost and outcome metrics in-pipeline, emits them as OTel metrics, and passes through to any backend; end-to-end example with the synthetic generator.

## Working rules

- Synthetic data only. No employer, client or production names, code, data or numbers.
- Every step keeps CI green; tests ship with the code they test.
- No AI attribution lines in commits or pull requests.
- Plain-English PR descriptions: what changed, why, how to check it.
