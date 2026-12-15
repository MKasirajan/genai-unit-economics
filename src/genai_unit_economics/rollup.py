"""Roll model-call cost up through nested spans without double counting.

Every span gets two costs:

* **exclusive** - what this span itself was billed. Only model-call spans have
  one; agent, tool and plain spans are always zero.
* **inclusive** - its exclusive cost plus the inclusive cost of its children.

So the inclusive cost of any span equals the sum of the exclusive costs in its
subtree, and the total of an export equals the sum of its exclusive costs.
Three things in real telemetry would otherwise break that:

1. **Usage repeated on agent spans.** Many instrumentations report the summed
   usage of all model calls on the enclosing ``invoke_agent`` span. Agent usage
   is never billed. It is compared with the calls below it, and any excess is
   reported as a :class:`UsageGap` (calls missing from the export), not priced.
2. **The same request on two model-call spans.** An SDK span around a gateway
   span, for example, where both report the tokens. A model call nested in
   another with no agent or tool span between them is treated as the same
   request, and only one level is billed: the inner calls, because they show
   each attempt, unless one of them has no price and the outer call does. The
   other level is marked ``superseded``. Separate work is billed separately: a
   call made by a tool or sub-agent inside a model call, an embeddings call
   inside a chat call (a gateway's semantic cache), or an evaluation call
   inside a work call.
3. **The same span exported twice.** OTLP exporters retry, so delivery can
   repeat spans. Spans are keyed by trace and span ID; the first one wins.

Unpriced calls are carried as a count next to every total, so a total that is
missing something says so.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import SpanPurpose
from genai_unit_economics.pricing import CallCost, PriceBook, price_call
from genai_unit_economics.spans import AgentSpan, GenAISpan, ModelCallSpan, ToolSpan

SpanKey = tuple[str, str]
"""``(trace_id, span_id)``. Span IDs are only unique within a trace."""


class RollupError(ValueError):
    """The spans do not form a forest (a parent chain loops back on itself)."""


class MixedCurrencyError(ValueError):
    """A single amount was requested for costs in more than one currency."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CostTotal(_Frozen):
    """A sum of call costs, kept apart by currency."""

    by_currency: Mapping[str, Decimal] = Field(default_factory=dict)
    billed_calls: NonNegativeInt = 0
    """Model calls counted here, priced or not. Superseded calls are not counted."""
    unpriced_calls: NonNegativeInt = 0
    """How many of ``billed_calls`` had no price. If non-zero, the total is a lower bound."""

    @classmethod
    def of_call(cls, cost: CallCost) -> CostTotal:
        """The total of a single billed call."""
        by_currency: dict[str, Decimal] = {}
        # A call with no tokens and no known price is a zero without a currency.
        if cost.amount is not None and cost.currency is not None:
            by_currency[cost.currency] = cost.amount
        return cls(by_currency=by_currency, billed_calls=1, unpriced_calls=int(not cost.priced))

    @classmethod
    def sum(cls, totals: Iterable[CostTotal]) -> CostTotal:
        by_currency: dict[str, Decimal] = {}
        billed = unpriced = 0
        for total in totals:
            for currency, amount in total.by_currency.items():
                by_currency[currency] = by_currency.get(currency, Decimal(0)) + amount
            billed += total.billed_calls
            unpriced += total.unpriced_calls
        return cls(by_currency=by_currency, billed_calls=billed, unpriced_calls=unpriced)

    @property
    def amount(self) -> Decimal:
        """The total as one number; raises :class:`MixedCurrencyError` if there are several.

        Excludes unpriced calls, so check :attr:`complete` before quoting it.
        """
        if len(self.by_currency) > 1:
            raise MixedCurrencyError(f"costs are in several currencies: {sorted(self.by_currency)}")
        return next(iter(self.by_currency.values()), Decimal(0))

    @property
    def complete(self) -> bool:
        """True when every billed call had a price."""
        return self.unpriced_calls == 0


class SpanCost(_Frozen):
    """One span's place in the tree and its exclusive and inclusive cost."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    """The parent as reported, even when that span is not in the export."""
    name: str
    category: Literal["agent", "model_call", "tool", "other"]
    depth: NonNegativeInt
    """0 for a root, or for an orphan whose parent is not in the export."""
    exclusive: CostTotal
    inclusive: CostTotal
    call: CallCost | None = None
    """The priced call, for model-call spans. Kept on superseded calls for audit."""
    superseded: bool = False
    """True when this call's request was billed on another model-call span."""


class UsageGap(_Frozen):
    """An agent span reporting more tokens than the billed model calls below it.

    Usually a call that was not instrumented, was sampled out, or ran in a
    service whose spans are in another export. The gap is not priced: an agent
    span does not say which model used the tokens. Nested agents can report the
    same gap at each level, so gaps must not be added up.
    """

    trace_id: str
    span_id: str
    name: str
    reported_tokens: NonNegativeInt
    """Input plus output tokens on the agent span."""
    covered_tokens: NonNegativeInt
    """Tokens of the billed model calls below it."""


class CostRollup(_Frozen):
    """The result of :func:`roll_up`."""

    spans: tuple[SpanCost, ...]
    """Every span once, parents before children, trace by trace."""
    usage_gaps: tuple[UsageGap, ...] = ()
    duplicate_spans: NonNegativeInt = 0
    """Repeated deliveries of an already-seen span that were dropped."""

    @property
    def total(self) -> CostTotal:
        """Cost of the whole export."""
        return CostTotal.sum(span.exclusive for span in self.spans)

    def by_trace(self) -> dict[str, CostTotal]:
        """Cost per trace ID, including orphaned subtrees of that trace."""
        groups: dict[str, list[CostTotal]] = {}
        for span in self.spans:
            groups.setdefault(span.trace_id, []).append(span.exclusive)
        return {trace_id: CostTotal.sum(totals) for trace_id, totals in groups.items()}

    def get(self, trace_id: str, span_id: str) -> SpanCost | None:
        """Find one span. Linear; index ``spans`` yourself for many lookups."""
        for span in self.spans:
            if span.trace_id == trace_id and span.span_id == span_id:
                return span
        return None


def roll_up(spans: Iterable[GenAISpan], book: PriceBook) -> CostRollup:
    """Price every model call in ``spans`` and roll the cost up each trace tree."""
    tree = _Tree(spans)
    calls = {
        key: price_call(span, book)
        for key, span in tree.spans.items()
        if isinstance(span, ModelCallSpan)
    }
    billed = _billed_calls(tree, calls)

    exclusive = {
        key: CostTotal.of_call(calls[key]) if key in billed else _ZERO for key in tree.spans
    }
    inclusive: dict[SpanKey, CostTotal] = {}
    tokens: dict[SpanKey, int] = {}
    for key in reversed(tree.preorder):  # children before parents
        children = tree.children[key]
        inclusive[key] = CostTotal.sum([exclusive[key], *(inclusive[k] for k in children)])
        own_tokens = calls[key].tokens.total if key in billed else 0
        tokens[key] = own_tokens + sum(tokens[k] for k in children)

    return CostRollup(
        spans=tuple(
            SpanCost(
                trace_id=span.trace_id,
                span_id=span.span_id,
                parent_span_id=span.parent_span_id,
                name=span.name,
                category=span.category,
                depth=tree.depth[key],
                exclusive=exclusive[key],
                inclusive=inclusive[key],
                call=calls.get(key),
                superseded=key in calls and key not in billed,
            )
            for key, span in ((key, tree.spans[key]) for key in tree.preorder)
        ),
        usage_gaps=tuple(_usage_gaps(tree, tokens)),
        duplicate_spans=tree.duplicates,
    )


# --- Internals -----------------------------------------------------------------

_ZERO: Final = CostTotal()


class _Tree:
    """Spans indexed by key, with child links and a parents-first order.

    Walks are iterative so a very deep trace cannot hit the recursion limit.
    """

    def __init__(self, spans: Iterable[GenAISpan]) -> None:
        self.spans: dict[SpanKey, GenAISpan] = {}
        self.duplicates = 0
        for span in spans:
            key = (span.trace_id, span.span_id)
            if key in self.spans:
                self.duplicates += 1
            else:
                self.spans[key] = span

        self.children: dict[SpanKey, list[SpanKey]] = {key: [] for key in self.spans}
        roots: dict[str, list[SpanKey]] = {}
        for key, span in self.spans.items():
            parent = self.parent(span)
            if parent is None:
                roots.setdefault(span.trace_id, []).append(key)
            else:
                self.children[parent].append(key)

        self.depth: dict[SpanKey, int] = {}
        self.preorder: list[SpanKey] = []
        stack = [(key, 0) for keys in reversed(roots.values()) for key in reversed(keys)]
        while stack:
            key, depth = stack.pop()
            self.depth[key] = depth
            self.preorder.append(key)
            stack.extend((child, depth + 1) for child in reversed(self.children[key]))

        if len(self.preorder) != len(self.spans):
            trace_id, span_id = next(key for key in self.spans if key not in self.depth)
            raise RollupError(
                f"span {span_id!r} in trace {trace_id!r} is its own ancestor, "
                "or sits below a span that is"
            )

    def parent(self, span: GenAISpan) -> SpanKey | None:
        if span.parent_span_id is None:
            return None
        key = (span.trace_id, span.parent_span_id)
        return key if key in self.spans else None


def _billed_calls(tree: _Tree, calls: Mapping[SpanKey, CallCost]) -> set[SpanKey]:
    """Pick the model calls to bill so that each request is billed once.

    Works bottom-up. ``open_calls[key]`` holds the calls chosen in the subtree
    of ``key`` that an enclosing model call could still be repeating; an agent
    or tool span closes the list, because what runs inside it is separate work.
    """
    kinds = {
        key: _request_kind(span)
        for key, span in tree.spans.items()
        if isinstance(span, ModelCallSpan)
    }
    billed: set[SpanKey] = set()
    open_calls: dict[SpanKey, list[SpanKey]] = {}
    for key in reversed(tree.preorder):
        nested = [call for child in tree.children[key] for call in open_calls.pop(child)]
        if key in calls:
            same = [call for call in nested if kinds[call] == kinds[key]]
            separate = [call for call in nested if kinds[call] != kinds[key]]
            chosen = _choose(key, same, calls)
            billed.difference_update(same)
            billed.update(chosen)
            open_calls[key] = chosen + separate
        elif isinstance(tree.spans[key], AgentSpan | ToolSpan):
            open_calls[key] = []
        else:
            open_calls[key] = nested
    return billed


def _request_kind(span: ModelCallSpan) -> tuple[bool, bool]:
    """Nested calls can only be the same request if they are the same kind of call."""
    return (
        span.operation_name == "embeddings",
        span.attributes.get(x.SPAN_PURPOSE) == SpanPurpose.EVALUATION,
    )


def _choose(
    outer: SpanKey, nested: Sequence[SpanKey], calls: Mapping[SpanKey, CallCost]
) -> list[SpanKey]:
    """Bill either ``outer`` or the calls nested in it, never both."""
    informative = [key for key in nested if _has_evidence(calls[key])]
    if not informative:
        return [outer]
    nested_complete = all(calls[key].priced for key in informative)
    if not nested_complete and calls[outer].priced and _has_evidence(calls[outer]):
        return [outer]
    return list(nested)


def _has_evidence(cost: CallCost) -> bool:
    """True when the span says something was consumed: tokens, or a reported cost."""
    return cost.tokens.total > 0 or bool(cost.amount)


def _usage_gaps(tree: _Tree, tokens: Mapping[SpanKey, int]) -> Iterable[UsageGap]:
    for key in tree.preorder:
        span = tree.spans[key]
        if not isinstance(span, AgentSpan):
            continue
        reported = (span.usage.input_tokens or 0) + (span.usage.output_tokens or 0)
        if reported > tokens[key]:
            yield UsageGap(
                trace_id=span.trace_id,
                span_id=span.span_id,
                name=span.name,
                reported_tokens=reported,
                covered_tokens=tokens[key],
            )


__all__ = [
    "CostRollup",
    "CostTotal",
    "MixedCurrencyError",
    "RollupError",
    "SpanCost",
    "UsageGap",
    "roll_up",
]
