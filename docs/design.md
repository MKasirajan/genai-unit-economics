# Design notes

These notes explain the decisions that shape the numbers in a `gue analyze`
report, and the questions this project could not answer from the conventions
alone. The exact attributes, rules and columns are in
[conventions.md](conventions.md); this page is about why.

Figures quoted here come from the default synthetic demo (`gue synth`, seed 0,
20 cases) and the made-up prices in [`examples/pricing.yaml`](../examples/pricing.yaml).

## 1. Counting each model call once

### The problem

GenAI telemetry is a tree. An `invoke_agent` span contains `chat` and
`execute_tool` spans; a tool can call a sub-agent, which makes more `chat`
calls; an SDK span can wrap a gateway span that wraps the provider request.
Several of these levels may carry `gen_ai.usage.*` attributes, and some
instrumentations put the summed usage of everything below on the agent span.

Adding up `gen_ai.usage.*` over every span therefore overstates spend, and by
an amount that depends on how deep the tree is and which libraries emitted it.
In the demo traces, summing input and output tokens over every span that
reports them gives 310,424 tokens. The model calls themselves account for
145,223. The naive sum is 2.1 times the real usage, and nothing in the export
flags it.

### The rule

Only model calls are billed. Every span gets an *exclusive* cost (what that
span itself was billed, which is zero for anything that is not a model call)
and an *inclusive* cost (its exclusive cost plus its children's inclusive
cost). A trace's total is the sum of exclusive costs, and a property-based test
checks, over generated trees, that the root's inclusive cost always equals that
sum.

Three situations need more than that:

- **Agent spans that repeat their children's usage** are never priced. If an
  agent reports more tokens than the billed calls below it, the difference is
  listed as a usage gap in the report's data-quality section, not guessed at.
  This follows upstream guidance (PR #736 in the GenAI conventions repository)
  not to sum usage across all spans.
- **A model call nested directly in another model call** (no agent or tool span
  between them) is treated as the same request seen at two layers, such as an
  SDK span around a gateway span. Only one level is billed: the inner calls,
  because they show each attempt, unless one of them has no price or none of
  them reports anything, in which case the outer call. The other level is marked superseded. This is this
  project's own heuristic; upstream has no rule for it yet.
- **A model call made on behalf of a different piece of work** is billed
  separately even when it is nested: a tool or sub-agent calling a model inside
  a model call, an `embeddings` call inside a `chat` call, or an evaluation
  judge's call inside a work call.

Duplicate deliveries of the same span are dropped and counted; a span whose
parent is missing from the export becomes a root of its own, so its cost is
never lost.

### What it costs

The heuristic for nested model calls can be wrong for an instrumentation that
nests calls for some other reason. When that happens the report still adds up,
but the cost lands on a different span. A standard rule upstream (question 1
below) would remove the guess.

## 2. Joining spend to outcomes

### What "resolved" means

A case is resolved when it was closed and not reopened, whoever closed it. An
escalated case that a person goes on to close counts as resolved, because from
the budget owner's point of view the customer's problem was solved; its model
spend is still part of what the case cost.

Cost per resolved case is the spend on **all** cases divided by the resolved
ones. Spend on cases that failed is not left out: it is part of what it costs
to get the resolved ones, and leaving it out would make a system that fails
often look cheap.

### Where the outcome comes from

Telemetry knows how a case looked when the trace ended. It cannot know that a
person later closed an escalated case, or that the customer came back a week
later. A ticketing system can. So an outcome record, when given, always wins
over the trace. In the demo, the traces alone show 14 resolved cases; the
outcome records show 16, because a person closed two of the escalated ones.
Cost per resolved case moves from USD 0.0437 to USD 0.0382.

Without records, an escalated case counts as unresolved, and a case with no
outcome at all is reported as "outcome unknown", apart from unresolved spend,
so missing data is never mistaken for failure.

### Which spans belong to a case

The conventions have no notion of a case, so this project adds its own
`gue.case.id` on the top span of each case. A span belongs to the case of the
nearest span above it that carries one. `gen_ai.conversation.id` is not enough:
one case (a ticket, a claim) can span several conversations, and one
conversation can touch several cases. Spend that cannot be tied to a case is
reported as unattributed and kept out of every per-case figure, but it is still
in the chargeback totals.

### Leak metrics

Unresolved spend, failed attempts (split into retried and abandoned),
evaluation overhead and the cache-miss premium are separate views on the same
spend. A failed judge call on an unresolved case appears in three of them, so
they are never added up. Two of them are inferred: the retry split, because
there is no attempt attribute, and the cache-miss premium, because the size of
the shared prompt prefix is not in the telemetry. The report labels the premium
as an estimate and counts calls it cannot measure instead of treating them as
zero.

## 3. What v0.1.0 does not do

- Tool fees, vector-store charges and the time of the person who takes over an
  escalated case are not in the telemetry, so they are not in any figure.
  Cost per resolved case is model spend per resolved case, not total cost.
- The chargeback rows show what calls cost at your prices, not your invoice.
  Discounts, commitments and credits are not visible in telemetry, so all four
  FOCUS cost columns carry the same value.
- Prices are read from local files. Nothing is downloaded or kept up to date.

## 4. Open questions for the OpenTelemetry GenAI SIG

These are questions, not proposals. Where an upstream issue or pull request
already covers the topic it is named; the state of each is as recorded in
[conventions.md](conventions.md), and may have moved since.

1. **Nested inference spans.** When an SDK span and a gateway or provider span
   both describe one request and both carry usage (or, once cost attributes
   land, cost), which one should a consumer count? A rule, or an attribute that
   marks a span as a duplicate view of its child, would replace this project's
   heuristic. (Issue #544; noted in the cost proposal, PR #443.)
2. **Who computed a cost.** PR #443 proposes `gen_ai.usage.cost.source` with
   the values `provider` and `local`. Should a consumer be able to tell a cost
   the model provider reported from one an SDK or gateway computed from its own
   price table? They fail differently: the second goes stale when prices change.
3. **What a per-class cost covers.** Issue #484 and PR #607 propose costs per
   token class. Does the input cost include cached input? The token attributes
   already say that cache and reasoning counts are subsets of the totals; the
   cost attributes would be easier to use if they said the same thing as
   plainly.
4. **Attempts and retries.** There is no attribute that links a retry to the
   failed attempt before it, so this project infers retries from sibling spans.
   Issue #476 raised how usage should be counted across attempts and was closed
   without adding one. Is an attempt number or a link to the previous attempt in
   scope?
5. **Marking an evaluator's own model call.** Evaluation results are events, so
   the judge's verdict is recorded but the judge's model call looks like any
   other `chat` span. This project marks it with its own `gue.span.purpose`.
   Would the evaluation work (PR #590) cover the call as well as the result?
6. **Cost allocation.** Who pays for a call is decided here by an ownership
   file matched on `service.name` and agent name. Should owner information live
   on spans, on resources, or outside telemetry altogether? (Issue #575.)
7. **Business outcomes.** Is a case or outcome identifier something the GenAI
   conventions should define, or should it stay an application attribute like
   this project's `gue.case.id` and `gue.case.outcome`? Either answer helps; a
   shared convention would let outcome-based cost reports work across vendors.
8. **The cacheable prefix.** The cache-miss premium needs the size of the prompt
   prefix a call could have read from cache. Nothing reports it, so it is either
   supplied by the caller or estimated from the smallest cache read seen. Is
   that worth an attribute, or is it better left to the application?
