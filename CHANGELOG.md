# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). Until 1.0.0, minor versions may
change the API.

## [Unreleased]

## [0.1.0] - 2026-12-26

First release: a Python package and the `gue` command-line tool.

### Added

- Reader for OTLP JSON trace exports (single document or one per line) with
  typed models for agent, model-call, tool and other spans, and
  `gen_ai.evaluation.result` events. Attribute names are pinned to
  semantic-conventions-genai `v0.1.0`; older usage names are read as fallbacks.
- Seeded synthetic trace generator (`generate`, `gue synth`) covering nested
  agents, tools, retries, prompt caching, reasoning tokens, LLM-judge calls and
  case outcomes, plus matching outcome records.
- Pricing by token class from a YAML pricing file or a local copy of a
  community cost-map JSON. A cost already in the telemetry (the proposed
  `gen_ai.usage.cost.*` attributes) wins and is recorded as `source = provider`.
- Cost roll-up with exclusive and inclusive cost per span, so each model call
  is billed once however the trace nests or repeats usage.
- Outcome join and metrics: cost per resolved case, cost per escalation,
  unresolved spend, retried and abandoned failed calls, evaluation overhead and
  an estimated cache-miss premium. Outcome records from a CSV override the
  outcome on the traces.
- FOCUS-aligned chargeback rows per owner, provider, model and day or month,
  written as CSV or JSONL, with an ownership file to map services and agents to
  team, product and budget owner.
- `gue analyze`, which prints a one-page markdown report and can write the
  chargeback file.
- Documentation: README walkthrough with real output, design notes with open
  questions for the OpenTelemetry GenAI SIG, and a record of every attribute
  and column used.

### Known limits

- Only model calls have a cost. Tool fees and human handling time are not in
  the telemetry.
- Chargeback rows are aligned with FOCUS, not a conformant FOCUS dataset.
  FOCUS columns were checked against 1.4 and the 1.5 changes against the 1.5
  announcement only.
- Names under `gue.` and the cost attributes read from open proposals are not
  OpenTelemetry conventions and may change.

[Unreleased]: https://github.com/MKasirajan/genai-unit-economics/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MKasirajan/genai-unit-economics/releases/tag/v0.1.0
