"""Cost per resolved case, cost per escalation and leak metrics.

:func:`analyse` prices and rolls up the spans, assigns every billed call to a
case, joins the case outcomes (:mod:`genai_unit_economics.outcomes`) and adds
the result up::

    cost per resolved case = spend on every case / cases closed and not reopened

The numerator includes cases that failed: that money was spent.

The leak metrics answer "where did the money go that bought nothing?":

* **unresolved spend** - everything spent on cases that were not resolved;
* **failed attempts** - model calls that ended in an error but still cost money,
  split into *retried* and *abandoned*;
* **evaluation overhead** - calls that graded another call's output;
* **cache-miss premium** - an *estimate* of what was paid above the cache-read
  price for a shared prompt prefix that was not served from cache.

They are views on the same spend, not slices of it. A failed judge call on an
escalated case is in three of them, so **leaks must not be added up**.

Only model calls have a cost here. Tool fees and the time of the person who
picks up an escalated case are not in the telemetry, so they are not included.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import CaseOutcome, SpanPurpose
from genai_unit_economics.outcomes import (
    CaseResult,
    CaseStatus,
    OutcomeRecord,
    decide,
    index_records,
)
from genai_unit_economics.pricing import CostSource, PriceBook, TokenClass, find_price
from genai_unit_economics.rollup import (
    CostRollup,
    CostTotal,
    SpanCost,
    SpanKey,
    request_kind,
    roll_up,
)
from genai_unit_economics.spans import AgentSpan, GenAISpan, ModelCallSpan


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CaseCost(_Frozen):
    """One case: what it cost and how it ended."""

    case_id: str
    trace_ids: tuple[str, ...]
    cost: CostTotal
    result: CaseResult


class FailedAttempts(_Frozen):
    """Spend on model calls that ended in an error.

    The telemetry has no retry attribute, so the split is inferred: a failed
    call was *retried* when another call of the same kind started after it
    under the same agent or tool span, and *abandoned* when none did.
    """

    retried: CostTotal
    abandoned: CostTotal

    @property
    def total(self) -> CostTotal:
        return CostTotal.sum([self.retried, self.abandoned])


class CacheMissPremium(_Frozen):
    """Estimated extra paid for prompt-prefix tokens that were not read from cache."""

    premium: CostTotal
    """``billed_calls`` here is the number of calls that paid a premium."""
    missed_tokens: NonNegativeInt
    measured_calls: NonNegativeInt
    unmeasured_calls: NonNegativeInt
    """Work calls left out: no known prefix, no price, or a cost reported by the
    provider (which cannot be split by token class). If non-zero, the premium
    covers only part of the spend."""


class UnitEconomics(_Frozen):
    """The result of :func:`analyse`."""

    rollup: CostRollup
    cases: tuple[CaseCost, ...]
    """Every case seen in the traces, in order of first appearance."""
    unattributed: CostTotal
    """Spend on spans with no case ID. Not part of any per-case figure."""
    failed_attempts: FailedAttempts
    evaluation: CostTotal
    cache_miss: CacheMissPremium
    records_without_traces: tuple[str, ...] = ()
    """Case IDs with an outcome record but no spans. They are left out of every
    count: adding resolved cases with no known cost would flatter the metric."""

    @property
    def case_spend(self) -> CostTotal:
        """Spend on all cases, however they ended. Check ``complete`` before quoting a ratio."""
        return CostTotal.sum(case.cost for case in self.cases)

    @property
    def unresolved_spend(self) -> CostTotal:
        """Spend on cases known not to be resolved."""
        return self._spend(CaseStatus.UNRESOLVED)

    @property
    def unknown_outcome_spend(self) -> CostTotal:
        """Spend on cases whose outcome nobody recorded. Not included in unresolved spend."""
        return self._spend(CaseStatus.UNKNOWN)

    @property
    def escalation_spend(self) -> CostTotal:
        """Spend on cases that were handed to a person, whether or not they were resolved."""
        return CostTotal.sum(case.cost for case in self.cases if case.result.escalated)

    @property
    def escalated_cases(self) -> int:
        return sum(case.result.escalated for case in self.cases)

    def count(self, status: CaseStatus | str) -> int:
        """Number of cases with ``status``."""
        return sum(case.result.status == status for case in self.cases)

    @property
    def cost_per_resolved_case(self) -> Decimal | None:
        """Spend on all cases over resolved cases; ``None`` when nothing was resolved."""
        return _ratio(self.case_spend, self.count(CaseStatus.RESOLVED))

    @property
    def cost_per_escalation(self) -> Decimal | None:
        """Average spend on a case before and after it was handed over; ``None`` without any."""
        return _ratio(self.escalation_spend, self.escalated_cases)

    def _spend(self, status: CaseStatus) -> CostTotal:
        return CostTotal.sum(case.cost for case in self.cases if case.result.status is status)


def analyse(
    spans: Iterable[GenAISpan],
    book: PriceBook,
    outcomes: Iterable[OutcomeRecord] = (),
    *,
    cacheable_prompt_tokens: int | None = None,
) -> UnitEconomics:
    """Join cost to outcome for one export.

    ``cacheable_prompt_tokens`` is the size of the prompt prefix that work calls
    share, if you know it. Without it, the prefix is taken from cache reads seen
    in the traces, so a workload that never uses the cache is reported as
    unmeasured rather than as having no premium.
    """
    if cacheable_prompt_tokens is not None and cacheable_prompt_tokens < 0:
        raise ValueError("cacheable_prompt_tokens must not be negative")
    spans = list(spans)
    records = index_records(outcomes)
    rollup = roll_up(spans, book)
    by_key: dict[SpanKey, GenAISpan] = {}
    for span in spans:
        by_key.setdefault((span.trace_id, span.span_id), span)  # first wins, as in roll_up

    context = _Context(rollup, by_key)
    cases = _cases(rollup, context, records)
    billed = [(cost, call) for cost in rollup.spans if (call := _billed_call(cost, by_key))]
    seen = {case.case_id for case in cases}
    return UnitEconomics(
        rollup=rollup,
        cases=cases,
        unattributed=CostTotal.sum(
            cost.exclusive for cost, _ in billed if _key(cost) not in context.case_of
        ),
        failed_attempts=_failed_attempts(billed, context),
        evaluation=CostTotal.sum(cost.exclusive for cost, span in billed if _is_evaluation(span)),
        cache_miss=_cache_miss(billed, context, book, cacheable_prompt_tokens),
        records_without_traces=tuple(case_id for case_id in records if case_id not in seen),
    )


# --- Internals -----------------------------------------------------------------

_BilledCall = tuple[SpanCost, ModelCallSpan]


def _key(cost: SpanCost) -> SpanKey:
    return (cost.trace_id, cost.span_id)


def _billed_call(cost: SpanCost, by_key: Mapping[SpanKey, GenAISpan]) -> ModelCallSpan | None:
    span = by_key[_key(cost)]
    return span if isinstance(span, ModelCallSpan) and not cost.superseded else None


def _ratio(total: CostTotal, count: int) -> Decimal | None:
    return total.amount / count if count else None


def _is_evaluation(span: ModelCallSpan) -> bool:
    return span.attributes.get(x.SPAN_PURPOSE) == SpanPurpose.EVALUATION


class _Context:
    """What each span inherits from the spans above it."""

    def __init__(self, rollup: CostRollup, by_key: Mapping[SpanKey, GenAISpan]) -> None:
        self.case_of: dict[SpanKey, str] = {}
        self.scope: dict[SpanKey, SpanKey] = {}
        """Nearest agent or tool span: calls under the same one belong to the same piece of work."""
        self.agent: dict[SpanKey, str | None] = {}
        self.sightings: dict[str, list[tuple[int, str, str, CaseOutcome]]] = {}
        """Outcomes found on spans, per case, with a sort key."""
        trace_cases: dict[str, set[str]] = {}

        for cost in rollup.spans:  # parents before children
            key = _key(cost)
            span = by_key[key]
            parent = (cost.trace_id, cost.parent_span_id or "")
            own_case = _case_id(span)
            case_id = own_case or self.case_of.get(parent)
            if case_id is not None:
                self.case_of[key] = case_id
                trace_cases.setdefault(cost.trace_id, set()).add(case_id)
            if own_case is not None and (outcome := _outcome(span)) is not None:
                self.sightings.setdefault(own_case, []).append(
                    (span.start_time_unix_nano, *key, outcome)
                )
            # Without an agent or tool above, siblings still share their (missing) parent.
            own_scope = cost.category in ("agent", "tool")
            self.scope[key] = key if own_scope else self.scope.get(parent, parent)
            self.agent[key] = (
                span.agent_name if isinstance(span, AgentSpan) else self.agent.get(parent)
            )

        # A subtree cut off from its root still belongs to the trace's case, if there is only one.
        for cost in rollup.spans:
            key, candidates = _key(cost), trace_cases.get(cost.trace_id, set())
            if key not in self.case_of and len(candidates) == 1:
                (self.case_of[key],) = candidates


def _case_id(span: GenAISpan) -> str | None:
    value = span.attributes.get(x.CASE_ID)
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)  # ticket numbers are often emitted as integers
    return value if isinstance(value, str) and value else None


def _outcome(span: GenAISpan) -> CaseOutcome | None:
    value = span.attributes.get(x.CASE_OUTCOME)
    return CaseOutcome(value) if value in list(CaseOutcome) else None


def _cases(
    rollup: CostRollup, context: _Context, records: Mapping[str, OutcomeRecord]
) -> tuple[CaseCost, ...]:
    costs: dict[str, list[CostTotal]] = {}
    traces: dict[str, dict[str, None]] = {}
    for cost in rollup.spans:
        case_id = context.case_of.get(_key(cost))
        if case_id is not None:
            costs.setdefault(case_id, []).append(cost.exclusive)
            traces.setdefault(case_id, {})[cost.trace_id] = None
    return tuple(
        CaseCost(
            case_id=case_id,
            trace_ids=tuple(traces[case_id]),
            cost=CostTotal.sum(totals),
            result=decide(
                records.get(case_id),
                [sighting[-1] for sighting in sorted(context.sightings.get(case_id, []))],
            ),
        )
        for case_id, totals in costs.items()
    )


def _failed_attempts(billed: Iterable[_BilledCall], context: _Context) -> FailedAttempts:
    Group = tuple[SpanKey, tuple[bool, bool]]
    groups: dict[Group, list[_BilledCall]] = {}
    for cost, span in billed:
        groups.setdefault((context.scope[_key(cost)], request_kind(span)), []).append((cost, span))

    retried: list[CostTotal] = []
    abandoned: list[CostTotal] = []
    for calls in groups.values():
        latest = max((span for _, span in calls), key=lambda span: span.start_time_unix_nano)
        for cost, span in calls:
            if span.failed:
                followed = (
                    latest is not span and latest.start_time_unix_nano >= span.end_time_unix_nano
                )
                (retried if followed else abandoned).append(cost.exclusive)
    return FailedAttempts(retried=CostTotal.sum(retried), abandoned=CostTotal.sum(abandoned))


def _cache_miss(
    billed: Iterable[_BilledCall],
    context: _Context,
    book: PriceBook,
    cacheable_prompt_tokens: int | None,
) -> CacheMissPremium:
    """Price the prefix tokens that were neither read from nor written to the cache.

    Cache writes are left out because something has to fill the cache. A call
    with fewer input tokens than the prefix cannot contain it, so it has no miss.
    """
    Group = tuple[str | None, str | None, str | None, str | None]
    work: list[tuple[SpanCost, ModelCallSpan, Group]] = []
    prefixes: dict[Group, int] = {}
    for cost, span in billed:
        if cost.call is None or cost.call.tokens.total == 0 or request_kind(span) != _WORK_KIND:
            continue
        # A cache entry is specific to a model, and a prompt prefix to the agent that sends it.
        group = (span.service_name, context.agent[_key(cost)], span.provider_name, span.model)
        work.append((cost, span, group))
        if read := cost.call.tokens.cache_read:
            # The smallest hit is the part every call shares; larger ones include history.
            prefixes[group] = min(read, prefixes.get(group, read))

    premiums: list[CostTotal] = []
    missed_tokens = measured = 0
    for cost, span, group in work:
        assert cost.call is not None
        tokens = cost.call.tokens
        prefix = prefixes.get(group) if cacheable_prompt_tokens is None else cacheable_prompt_tokens
        price = find_price(span, book) if cost.call.source is CostSource.LOCAL else None
        if prefix is None or price is None:
            continue
        measured += 1
        cached = tokens.cache_read + tokens.cache_write
        missed = prefix - cached if prefix <= tokens.input + cached else 0
        extra = price.per_token(TokenClass.INPUT) - price.per_token(TokenClass.CACHE_READ)
        if missed > 0 and extra > 0:
            missed_tokens += missed
            premiums.append(CostTotal(by_currency={price.currency: missed * extra}, billed_calls=1))
    return CacheMissPremium(
        premium=CostTotal.sum(premiums),
        missed_tokens=missed_tokens,
        measured_calls=measured,
        unmeasured_calls=len(work) - measured,
    )


_WORK_KIND = (False, False)
"""``request_kind`` of a call that is neither embeddings nor evaluation."""


__all__ = [
    "CacheMissPremium",
    "CaseCost",
    "FailedAttempts",
    "UnitEconomics",
    "analyse",
]
