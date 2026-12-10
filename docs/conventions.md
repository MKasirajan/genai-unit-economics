# Conventions this package reads

## Pinned release

| | |
|---|---|
| Specification | OpenTelemetry GenAI semantic conventions |
| Repository | [open-telemetry/semantic-conventions-genai](https://github.com/open-telemetry/semantic-conventions-genai) |
| Pinned version | **`v0.1.0`** (tag) |
| Attribute registry at the pin | [`docs/registry/attributes/gen-ai.md` @ v0.1.0](https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/v0.1.0/docs/registry/attributes/gen-ai.md) |
| Changelog at the pin | [`CHANGELOG.md` @ v0.1.0](https://raw.githubusercontent.com/open-telemetry/semantic-conventions-genai/v0.1.0/CHANGELOG.md) |
| Stability upstream | Development (every `gen_ai.*` attribute) |
| Checked on | 2026-12-08 |

The GenAI conventions now live in their own repository. The core
[semantic-conventions](https://github.com/open-telemetry/semantic-conventions)
registry (1.45.0 at the time of checking) lists the `gen_ai.*` attributes as
moved there, so this project pins to the GenAI repository rather than to a core
semconv release.

The names are defined once, in
[`src/genai_unit_economics/conventions.py`](../src/genai_unit_economics/conventions.py),
together with the pinned version string. Moving to a newer release means
re-checking this page and that module in the same pull request.

## Attributes and events read

### Span categories

The category of a span is decided only by `gen_ai.operation.name`:

| Category | `gen_ai.operation.name` values |
|---|---|
| Agent | `invoke_agent`, `create_agent`, `invoke_workflow`, and any other `invoke_*` (the agent-span convention allows `invoke_{framework_entrypoint}`) |
| Model call | `chat`, `text_completion`, `generate_content`, `embeddings`, `realtime_inference`, `fetch_response` |
| Tool | `execute_tool` |
| Other | anything else (for example `retrieval`, memory operations), and non-GenAI spans |

Spans in the "other" category are kept, so a trace tree stays connected when
an HTTP or database span sits between two GenAI spans.

### Attributes

| Attribute | Used on | Field |
|---|---|---|
| `gen_ai.operation.name` | all | `operation_name`, category |
| `gen_ai.provider.name` | agent, model call | `provider_name` |
| `gen_ai.conversation.id` | agent, model call | `conversation_id` |
| `gen_ai.request.model` | agent, model call | `request_model` |
| `gen_ai.response.model` | model call | `response_model` |
| `gen_ai.response.id` | model call | `response_id` |
| `gen_ai.response.finish_reasons` | model call | `finish_reasons` |
| `gen_ai.usage.input_tokens` | agent, model call | `usage.input_tokens` |
| `gen_ai.usage.output_tokens` | agent, model call | `usage.output_tokens` |
| `gen_ai.usage.cache_read.input_tokens` | agent, model call | `usage.cache_read_input_tokens` |
| `gen_ai.usage.cache_write.input_tokens` | agent, model call | `usage.cache_write_input_tokens` |
| `gen_ai.usage.reasoning.output_tokens` | agent, model call | `usage.reasoning_output_tokens` |
| `gen_ai.agent.id` | agent | `agent_id` |
| `gen_ai.agent.name` | agent | `agent_name` |
| `gen_ai.agent.version` | agent | `agent_version` |
| `gen_ai.tool.name` | tool | `tool_name` |
| `gen_ai.tool.type` | tool | `tool_type` |
| `gen_ai.tool.call.id` | tool | `tool_call_id` |
| `error.type` | all | `error_type` |
| `service.name` (resource) | all | `service_name` |

Token semantics follow the pinned release: `input_tokens` and `output_tokens`
are totals across modalities; the cache and reasoning counts are breakdowns
*within* those totals, not additions to them. Pricing (step 4) depends on this.

Per-modality usage attributes (`gen_ai.usage.text.*`, `.image.*`, `.audio.*`)
are kept in `attributes` but not mapped to fields yet.

### Events

| Event | Attributes read |
|---|---|
| `gen_ai.evaluation.result` | `gen_ai.evaluation.name`, `gen_ai.evaluation.score.value`, `gen_ai.evaluation.score.label`, `gen_ai.evaluation.explanation`, `gen_ai.response.id`, `error.type` |

There is no evaluation *span* operation in the pinned release. Evaluations are
events, so they appear on whichever span carries them.

### Deprecated names read as fallbacks

Older instrumentations still emit these. The current name always wins when both
are present.

| Deprecated | Current |
|---|---|
| `gen_ai.usage.prompt_tokens` | `gen_ai.usage.input_tokens` |
| `gen_ai.usage.completion_tokens` | `gen_ai.usage.output_tokens` |
| `gen_ai.usage.cache_creation.input_tokens` | `gen_ai.usage.cache_write.input_tokens` (renamed in v0.1.0) |

## Proposed, not in the pinned release

The pinned release has **no cost attributes**. Cost, cost allocation and
evaluation metadata are being discussed in the GenAI SIG. Until a proposal is
merged and released, this project treats all of them as proposals:

| Topic | Upstream discussion | How this project handles it now |
|---|---|---|
| Per-call cost (`gen_ai.usage.cost.*`) | PR #443 | Anything under the `gen_ai.usage.cost.` prefix is kept verbatim in `ModelCallSpan.proposed_cost_attributes`. No field names are assumed. |
| Cost per token class | PR #484 | Not read yet. Step 4 (pricing) revisits it. |
| Cost allocation | PR #575 | Not read yet. Step 7 (chargeback) revisits it. |
| Evaluation metadata | PR #590 | Not read yet. Only the released `gen_ai.evaluation.*` attributes are used. |

The PR numbers are the ones this project tracks; the attribute names in them
may change before merge. The test fixture uses `gen_ai.usage.cost.total` and
`gen_ai.usage.cost.currency` only as placeholder names to check the
pass-through, not as a claim about the final spelling.

## OTLP JSON input

The reader accepts the OTLP/JSON encoding of `ExportTraceServiceRequest`
(`{"resourceSpans": [...]}`), as a single document or one document per line
(the OpenTelemetry Collector `file` exporter writes the latter). Following the
OTLP/JSON rules, IDs are hex strings, 64-bit integers may be strings or
numbers, and enum fields (`kind`, `status.code`) may be integers or names.

## This project's own extensions

These names are **not** OpenTelemetry conventions. They live under the `gue.`
namespace (short for *genai-unit-economics*) so they cannot be confused with
`gen_ai.*`, and they are defined in
[`src/genai_unit_economics/extensions.py`](../src/genai_unit_economics/extensions.py).
The synthetic generator emits them; the reader keeps them in `attributes`.

| Attribute | Set on | Values | Why it exists |
|---|---|---|---|
| `gue.case.id` | root span | free-form string | Joins a trace to the business case it served. The conventions have `gen_ai.conversation.id`, but a case (ticket, claim) can span several conversations. |
| `gue.case.outcome` | root span | `resolved`, `escalated`, `reopened` | Outcome as known when the trace was recorded. Step 6 lets outcomes from a ticketing system override it. |
| `gue.span.purpose` | model-call span | `work` (default when absent), `evaluation` | Separates LLM-judge calls from calls that served the customer, so evaluation overhead can be costed. The pinned release has evaluation *events* but no way to mark the judge's own model call. |

Whether the SIG should standardise something like these is one of the open
questions for the step 9 design notes.

## Synthetic traces

`genai_unit_economics.synth.generate()` writes OTLP JSON that uses only the
attributes above (pinned `gen_ai.*` names plus the `gue.*` extensions), plus
the stable `service.name` resource attribute and `http.request.method` on plain
HTTP spans. Behaviour worth knowing when reading its output:

- Failed attempts are `chat` spans with status `ERROR` and `error.type`
  `rate_limited` (no usage reported) or `timeout` (prompt tokens reported,
  zero output). The retry is the next sibling `chat` span for the same model.
  There is no retry or attempt attribute upstream, so none is emitted.
- With caching on, a case's first call reports `cache_write.input_tokens` and
  later calls report `cache_read.input_tokens`, both as subsets of
  `input_tokens`. With caching off, the cache attributes are absent, not zero.
- `reasoning.output_tokens` is a subset of `output_tokens`.
- By default each `invoke_agent` span also reports the summed usage of every
  model call below it (including failed attempts and the judge), as some
  instrumentations do. That is deliberate: it is the double-counting case
  step 5 must handle. Turn it off with `SynthConfig(usage_on_agent_spans=False)`.
- All names are synthetic (`demo-provider`, `demo-model-large`, `support-agent`).
