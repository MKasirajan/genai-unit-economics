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
| Per-call cost (`gen_ai.usage.cost.*`) | [PR #443](https://github.com/open-telemetry/semantic-conventions-genai/pull/443) (open) | The pricing module reads `gen_ai.usage.cost.amount`, `gen_ai.usage.cost.currency` and `gen_ai.usage.cost.source` (see below). Everything under the `gen_ai.usage.cost.` prefix is also kept verbatim in `ModelCallSpan.proposed_cost_attributes`. |
| Cost per token class | [Issue #484](https://github.com/open-telemetry/semantic-conventions-genai/issues/484), [PR #607](https://github.com/open-telemetry/semantic-conventions-genai/pull/607) (open) | Not read from spans. This project computes its own per-class split (`CallCost.by_class`) when it prices a call locally. |
| Cost allocation | [Issue #575](https://github.com/open-telemetry/semantic-conventions-genai/issues/575) | Not read. The chargeback rows (step 7) allocate whole calls with this project's own ownership file instead; see "FOCUS chargeback columns" below. Whether a span attribute should carry the owner is an open question in the [design notes](design.md#4-open-questions-for-the-opentelemetry-genai-sig). |
| Evaluation metadata | PR #590 | Not read yet. Only the released `gen_ai.evaluation.*` attributes are used. |

The attribute names in open proposals may change before merge. The reader test
fixture uses `gen_ai.usage.cost.total` as a placeholder to check the
pass-through; the pricing module does **not** read it, because it is not a name
any proposal uses.

### Cost attributes read by the pricing module (proposed, PR #443)

Checked on 2026-12-12 against the PR as last published; PR #443 is still open.

| Attribute | Type in the proposal | How it is used |
|---|---|---|
| `gen_ai.usage.cost.amount` | double | Cost of the call. When present, numeric, non-negative and paired with a currency, it wins over local pricing and the call is recorded with `source = provider`. |
| `gen_ai.usage.cost.currency` | string, ISO 4217 | Required alongside the amount. An amount without a currency is ignored (it cannot be added up) and the call is priced locally, with a note. |
| `gen_ai.usage.cost.source` | enum `provider` \| `local` | Kept as `CallCost.span_reported_source`, not used for the decision. |

`CallCost.source` reuses the same two words from this package's point of view:
`provider` means *the telemetry already carried a cost* (whether the model
provider, a gateway or the emitting SDK computed it); `local` means *this
package priced the call from its token counts*. A span whose
`gen_ai.usage.cost.source` is `local` (the emitter computed it) therefore still
gets `CallCost.source = provider` here, and the span's own value is kept
alongside. Whether these two layers should be told apart upstream is one of the
open questions in the [design notes](design.md#4-open-questions-for-the-opentelemetry-genai-sig).

The per-class names proposed in #484/#607 (`gen_ai.usage.cost.input`,
`.output`, `.cache_read`, `.cache_write`, `.reasoning`, and `.tool` in #484)
are not read: the proposals do not yet pin down whether `input` includes cached
tokens, so mapping them would be a guess.

## Pricing inputs

Prices are read from local files only; nothing is downloaded.

- **YAML pricing file** (this project's own format, see
  [`examples/pricing.yaml`](../examples/pricing.yaml)): `currency`, `unit`
  (`per_token`, `per_1k_tokens` or `per_1m_tokens`) and, per model, `provider`
  plus prices for `input`, `output`, `cache_read`, `cache_write` and
  `reasoning`. A model can list several providers.
- **Community cost map**: a local copy of a file in the shape of LiteLLM's
  [`model_prices_and_context_window.json`](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json).
  Fields read: `input_cost_per_token`, `output_cost_per_token`,
  `cache_read_input_token_cost`, `cache_creation_input_token_cost`,
  `output_cost_per_reasoning_token` and `litellm_provider` (field names as
  described in LiteLLM's
  [add-model-pricing guide](https://docs.litellm.ai/docs/provider_registration/add_model_pricing),
  checked on 2026-12-12). Prices are taken as US dollars per token. Entries
  without both input and output token prices, and `sample_spec`, are skipped.
  The file is not vendored in this repository.

Token classes are disjoint, so each token is billed once: uncached input is
`input_tokens - cache_read - cache_write`, visible output is
`output_tokens - reasoning`. A missing cache price falls back to the input
price and a missing reasoning price to the output price. A model with no price
is reported as unpriced (`amount = None`), never as free; a call that reported
no tokens at all (for example a rate-limited attempt) costs zero.

## Cost roll-up rules

`genai_unit_economics.rollup.roll_up()` gives every span an *exclusive* cost
(what the span itself was billed; only model-call spans have one) and an
*inclusive* cost (its exclusive cost plus its children's inclusive cost).

| Situation in the telemetry | Rule |
|---|---|
| An agent span repeats its calls' `gen_ai.usage.*` | Never billed. Tokens beyond the billed calls below it are listed as a `UsageGap`, not priced. |
| A model-call span nested in another of the same kind, with no agent or tool span between them (for example an SDK span around a gateway span) | Treated as the same request and billed at one level: the inner calls, because they show each attempt, or the outer call when an inner one has no price or no inner one reports anything. The other level is marked `superseded`. |
| A model call made by a tool or sub-agent inside a model call; an `embeddings` call inside a chat call; a `gue.span.purpose = evaluation` call inside a work call | Separate work, billed separately. |
| The same trace ID and span ID delivered twice | The first is kept; repeats are counted in `duplicate_spans`. |
| A parent span that is not in the export | The span becomes a root of its own and still counts in the trace total. |

The first rule matches upstream guidance: PR
[#736](https://github.com/open-telemetry/semantic-conventions-genai/pull/736)
(merged upstream on 2026-11-20) says not to sum `gen_ai.usage.*` over all spans,
and to filter by `gen_ai.operation.name` instead. Whether a tagged release
includes it was not checked, so it is cited as guidance and the pin above is
unchanged.

The second rule is **this project's own heuristic**. Upstream has no rule for it
yet: the cost proposal (PR #443, open when last read) notes that two nested
inference spans can both carry a cost, and issue
[#544](https://github.com/open-telemetry/semantic-conventions-genai/issues/544)
(separate spans for a request and its inferences) says a rule is needed. It is
one of the open questions in the [design notes](design.md#4-open-questions-for-the-opentelemetry-genai-sig).

## Outcome join and metric rules

`genai_unit_economics.metrics.analyse()` assigns every billed call to a case,
joins the case outcomes and adds the spend up. Everything in this section is
**this project's own definition**; upstream has no notion of a case or of an
outcome.

**Which case a span belongs to.** The `gue.case.id` on the span itself or on the
nearest span above it. A subtree cut off from its root joins the trace's case if
the trace has exactly one. Anything else is reported as unattributed spend and
is not part of any per-case figure.

**How a case ended.** Resolved means closed and not reopened, whoever closed it.

| Evidence | Status |
|---|---|
| Outcome record (for example from a ticketing system) | Wins over the traces. Resolved if `closed` and not `reopened`, otherwise unresolved. |
| `gue.case.outcome = resolved` on the latest trace, never `reopened` | Resolved |
| `gue.case.outcome = escalated` on the latest trace | Unresolved, because a trace cannot say that the person went on to close the case. An outcome record can, and the case then counts as resolved. |
| `gue.case.outcome = reopened` on any trace | Unresolved |
| Neither | Unknown. Still part of the case spend, but reported apart from unresolved spend. |

**Outcome records file.** `gue analyze --outcomes` reads a CSV with a header
row. This format is this project's own; it is not part of any standard.

| Column | Required | Meaning |
|---|---|---|
| `case_id` | yes | Matches `gue.case.id` on the traces |
| `closed` | yes | Closed at some point, by the assistant or a person |
| `reopened` | no | Reopened at any point after being closed. Empty means `false` |
| `escalated` | no | Handed to a person. Empty means the system does not track it, so the traces decide |

Booleans are `true`/`false`, `yes`/`no` or `1`/`0`, in any case. Columns can be
in any order and other columns are ignored, so a ticketing export can be used
as is. Contradicting rows for one case are an error; identical repeats are fine.

**Metrics.**

| Metric | Definition |
|---|---|
| Cost per resolved case | Spend on all cases, however they ended, over resolved cases |
| Cost per escalation | Spend on cases that were handed to a person, over the number of those cases |
| Unresolved spend | Spend on cases known not to be resolved |
| Failed attempts (retry / abandon spend) | Cost of billed model calls that ended in an error. *Retried* if another call of the same kind started after it under the same agent or tool span, on any model; *abandoned* if not. |
| Evaluation overhead | Cost of billed calls with `gue.span.purpose = evaluation` |
| Cache-miss premium | **Estimate.** For each work call that could contain the shared prompt prefix: prefix tokens neither read from nor written to the cache, times the input price minus the cache-read price |

The leak metrics are views on the same spend and overlap, so they must not be
added up. Only model calls have a cost: tool fees and the time of the person who
takes over an escalated case are not in the telemetry.

The retry split is inferred because the conventions have no retry or attempt
attribute. Issue
[#476](https://github.com/open-telemetry/semantic-conventions-genai/issues/476)
raised how usage should be counted across attempts and was closed without adding
one (read on 2026-12-17 from a copy dated 2026-09-27).

The prefix size behind the cache-miss premium is not in the telemetry either. It
is the caller's `cacheable_prompt_tokens` or, without it, the smallest cache
read seen for the same service, agent, provider and model. Calls with no known
prefix, no price or a provider-reported cost are counted as unmeasured instead
of as zero.

## FOCUS chargeback columns

`genai_unit_economics.chargeback` writes rows whose column names come from the
FinOps Open Cost and Usage Specification (FOCUS), Cost and Usage dataset.

| | |
|---|---|
| Latest release | **FOCUS 1.5**, ratified 2026-12-03 ([announcement](https://www.finops.org/insights/introducing-focus-1-5/)) |
| Column IDs checked against | **FOCUS 1.4**, [Cost and Usage dataset](https://focus.finops.org/docs/specification/v1-4/datasets/cost-and-usage/) |
| Checked on | 2026-12-19 (columns, against 1.4); 2026-12-26 (1.5 changes, against the announcement) |

The v1.5 column pages could not be read when this was written, so the column
IDs below were checked against the 1.4 column list. Every column used here is
in that list. The 1.5 announcement adds columns (Allocated Service Name,
Principal ID, Credential ID, Requester Details, a preview SKU Price dataset)
and AI-model SKU price details (ModelId, TokenDirection, TokenCacheAction and
others), and says six changes can affect existing queries; those six were not
checked at the time.

**Re-checked for v0.1.0 on 2026-12-26**, against the FOCUS 1.5 announcement
(the 1.5 column pages still could not be read from here). The announcement
says 1.5 does not remove or rename any columns, so every column ID above is
still valid. Of the changes it lists, these touch columns used here:

| 1.5 change (as the announcement describes it) | Effect on these rows |
|---|---|
| `ContractedCost` and Contracted Unit Price no longer reflect commitment discounts; Contracted Unit Price equals List Unit Price when no negotiated terms apply | None. Telemetry sees neither negotiated terms nor commitments, so `ContractedCost` stays equal to `ListCost`. |
| A cached token is counted once in `ConsumedQuantity` when a provider reports cached tokens on their own row | Already the case: cache reads and writes are counted inside input tokens, never added again. |
| `ConsumedUnit` / `PricingUnit` gain count units such as Characters, Images, Messages and Pages | None. Rows count `Tokens`. |
| User-defined `Tags` keys must match the keys at the tag source, plus any scheme prefix | Met: the keys are the ownership file's own field names (`team`, `product`, `budget_owner`), with no prefix. |

The other changes (consumption currency, SKU price scoping, commitment
duration units, a Bare Metal service subcategory) concern columns these rows do
not use. A column-by-column check against the 1.5 pages is still to do.

The output is **aligned with** FOCUS, not a conformant FOCUS dataset: the
telemetry knows what each call cost at the prices in the pricing file, but not
the invoice, discounts or commitments behind it.

**One row** = billed model calls of one owner (team, product, budget owner),
provider, model and currency, in one charge period (a UTC day or calendar
month, by the call span's start time). Superseded calls are skipped as in the
roll-up, so the rows of a currency add up to the roll-up total. Calls with no
price are reported apart (`Chargeback.unpriced`), never as zero-cost rows.

| Column | Level in 1.4 | Value |
|---|---|---|
| `BilledCost`, `EffectiveCost`, `ListCost`, `ContractedCost` | Mandatory | All four are the computed cost (local pricing or provider-reported). Discounts and commitments are not visible in telemetry. |
| `BillingCurrency` | Mandatory | Currency of the price or reported cost |
| `BillingAccountId`, `BillingAccountName` | Mandatory | Supplied by the caller (`BillingAccount`); `unknown` by default |
| `BillingPeriodStart`, `BillingPeriodEnd` | Mandatory | Calendar month (UTC) of the charge period; end exclusive |
| `ChargePeriodStart`, `ChargePeriodEnd` | Mandatory | Day or month (UTC); end exclusive |
| `ChargeCategory` | Mandatory | `Usage` |
| `ChargeClass` | Mandatory | null (not a correction) |
| `ChargeDescription` | Mandatory | `<model> model calls via <provider>` |
| `ChargeFrequency` | Recommended | `Usage-Based` |
| `ConsumedQuantity`, `ConsumedUnit` | Conditional | Input plus output tokens, each counted once; `Tokens` |
| `PricingQuantity`, `PricingUnit` | Mandatory (nullable) | null: a row blends token classes with different prices, so there is no single pricing quantity |
| `ServiceProviderName` | Mandatory | `gen_ai.provider.name`, or `unknown` |
| `HostProviderName` | Mandatory (nullable) | null |
| `InvoiceIssuerName` | Mandatory | Same as `ServiceProviderName`. Telemetry does not show a reseller or gateway that invoices instead. |
| `ServiceCategory` | Mandatory | `AI and Machine Learning` |
| `ServiceName` | Mandatory | The model name. Telemetry names the model, not the provider's product. |
| `Tags` | Conditional | JSON object `{"team", "product", "budget_owner"}` from the ownership file (one user-defined tag scheme, so no key prefix) |

Columns of this project's own, under FOCUS's required `x_` prefix for custom
columns: `x_Team`, `x_Product`, `x_BudgetOwner` (the same values as `Tags`, so
a spreadsheet can pivot on them) and `x_BilledCalls`.

The allocation columns (`AllocatedMethodId`, `AllocatedResourceId`,
`AllocatedTags`) are not used: they describe splitting one shared charge, and
these rows assign whole calls to an owner.

CSV writes null as an empty cell and `Tags` as JSON text. JSONL writes decimals
as strings, so no precision is lost. Dates use the FOCUS format
`YYYY-MM-DDTHH:mm:ssZ`.

### Ownership file (this project's own format)

See [`examples/ownership.yaml`](../examples/ownership.yaml). Rules are tried in
order; each can match `service_name` (the `service.name` resource attribute of
the call's span), `agent_name` (`gen_ai.agent.name` of the nearest agent span
above the call), or both. Calls no rule matches are charged to an
`unallocated` owner, so nothing drops out of the totals.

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
| `gue.case.id` | root span (or the top span of each case, if a trace serves several) | free-form string | Joins a trace to the business case it served. The conventions have `gen_ai.conversation.id`, but a case (ticket, claim) can span several conversations. |
| `gue.case.outcome` | same span as `gue.case.id` | `resolved`, `escalated`, `reopened` | Outcome as known when the trace was recorded. An outcome record from a ticketing system overrides it. |
| `gue.span.purpose` | model-call span | `work` (default when absent), `evaluation` | Separates LLM-judge calls from calls that served the customer, so evaluation overhead can be costed. The pinned release has evaluation *events* but no way to mark the judge's own model call. |

Whether the SIG should standardise something like these is one of the open
questions in the [design notes](design.md#4-open-questions-for-the-opentelemetry-genai-sig).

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
  the cost roll-up must handle. Turn it off with `SynthConfig(usage_on_agent_spans=False)`.
- All names are synthetic (`demo-provider`, `demo-model-large`, `support-agent`).
