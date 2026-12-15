from __future__ import annotations

import random
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from genai_unit_economics import conventions as c
from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import SpanPurpose
from genai_unit_economics.otlp import parse_otlp_json
from genai_unit_economics.pricing import ModelPrice, PriceBook, price_call
from genai_unit_economics.rollup import (
    CostRollup,
    CostTotal,
    MixedCurrencyError,
    RollupError,
    SpanCost,
    roll_up,
)
from genai_unit_economics.spans import (
    AgentSpan,
    GenAISpan,
    ModelCallSpan,
    OtherSpan,
    TokenUsage,
    ToolSpan,
)
from genai_unit_economics.synth import SynthConfig, generate

EXAMPLE_PRICING = Path(__file__).parents[1] / "examples" / "pricing.yaml"

# One input token costs 1 USD, so expected totals can be read off the token counts.
BOOK = PriceBook(
    [
        ModelPrice(model="m", input=Decimal(1), output=Decimal(1)),
        ModelPrice(model="euro", currency="EUR", input=Decimal(1), output=Decimal(1)),
    ]
)


def _id(n: int) -> str:
    return f"{n:016x}"


def _trace(n: int) -> str:
    return f"{n:032x}"


def _agent(n: int, parent: int | None = None, *, tokens: int | None = None) -> AgentSpan:
    return AgentSpan(
        trace_id=_trace(1),
        span_id=_id(n),
        parent_span_id=None if parent is None else _id(parent),
        name=f"invoke_agent {n}",
        start_time_unix_nano=0,
        end_time_unix_nano=1,
        usage=TokenUsage(input_tokens=tokens),
    )


def _tool(n: int, parent: int | None = None) -> ToolSpan:
    return ToolSpan(
        trace_id=_trace(1),
        span_id=_id(n),
        parent_span_id=None if parent is None else _id(parent),
        name=f"execute_tool {n}",
        start_time_unix_nano=0,
        end_time_unix_nano=1,
    )


def _http(n: int, parent: int | None = None) -> OtherSpan:
    return OtherSpan(
        trace_id=_trace(1),
        span_id=_id(n),
        parent_span_id=None if parent is None else _id(parent),
        name="POST",
        start_time_unix_nano=0,
        end_time_unix_nano=1,
    )


def _call(
    n: int,
    parent: int | None = None,
    *,
    tokens: int | None = None,
    model: str = "m",
    trace: int = 1,
    reported: float | None = None,
    operation: str = "chat",
    purpose: SpanPurpose | None = None,
) -> ModelCallSpan:
    return ModelCallSpan(
        trace_id=_trace(trace),
        span_id=_id(n),
        parent_span_id=None if parent is None else _id(parent),
        name=f"{operation} {n}",
        operation_name=operation,
        attributes={} if purpose is None else {x.SPAN_PURPOSE: purpose.value},
        start_time_unix_nano=0,
        end_time_unix_nano=1,
        request_model=model,
        usage=TokenUsage(input_tokens=tokens),
        proposed_cost_attributes=(
            {}
            if reported is None
            else {c.PROPOSED_USAGE_COST_AMOUNT: reported, c.PROPOSED_USAGE_COST_CURRENCY: "USD"}
        ),
    )


def _get(rollup: CostRollup, n: int) -> SpanCost:
    span = rollup.get(_trace(1), _id(n))
    assert span is not None
    return span


def _billed(rollup: CostRollup) -> set[int]:
    return {int(s.span_id, 16) for s in rollup.spans if s.exclusive.billed_calls}


# --- Exclusive and inclusive ----------------------------------------------------


def test_inclusive_cost_climbs_the_tree_and_exclusive_stays_on_the_call() -> None:
    spans: list[GenAISpan] = [
        _agent(1),
        _call(2, 1, tokens=10),
        _agent(3, 1),
        _call(4, 3, tokens=5),
        _tool(5, 3),
    ]
    rollup = roll_up(spans, BOOK)
    exclusive = {n: _get(rollup, n).exclusive.amount for n in range(1, 6)}
    inclusive = {n: _get(rollup, n).inclusive.amount for n in range(1, 6)}
    assert exclusive == {1: 0, 2: 10, 3: 0, 4: 5, 5: 0}
    assert inclusive == {1: 15, 2: 10, 3: 5, 4: 5, 5: 0}
    assert rollup.total.amount == 15
    assert rollup.total.billed_calls == 2


def test_usage_on_agent_spans_is_never_billed() -> None:
    plain: list[GenAISpan] = [_agent(1), _agent(2, 1), _call(3, 2, tokens=7)]
    repeated: list[GenAISpan] = [
        _agent(1, tokens=7),
        _agent(2, 1, tokens=7),
        _call(3, 2, tokens=7),
    ]
    assert roll_up(plain, BOOK).total == roll_up(repeated, BOOK).total
    assert roll_up(repeated, BOOK).usage_gaps == ()


def test_agent_usage_beyond_its_calls_is_reported_as_a_gap_not_priced() -> None:
    rollup = roll_up([_agent(1, tokens=100), _call(2, 1, tokens=30)], BOOK)
    (gap,) = rollup.usage_gaps
    assert (gap.reported_tokens, gap.covered_tokens) == (100, 30)
    assert rollup.total.amount == 30


# --- The same request on two model-call spans ---------------------------------------


@pytest.mark.parametrize("between", [False, True], ids=["direct child", "HTTP span between"])
def test_nested_model_call_spans_for_one_request_are_billed_once(between: bool) -> None:
    link = [_http(2, 1)] if between else []
    spans: list[GenAISpan] = [_call(1, tokens=10), *link, _call(3, 2 if between else 1, tokens=10)]
    rollup = roll_up(spans, BOOK)
    assert rollup.total.amount == 10
    assert _billed(rollup) == {3}
    outer = _get(rollup, 1)
    assert outer.superseded
    assert outer.inclusive.amount == 10
    assert outer.call is not None and outer.call.amount == 10  # kept for audit


def test_three_layers_for_one_request_are_billed_once() -> None:
    spans = [_call(1, tokens=10), _call(2, 1, tokens=10), _call(3, 2, tokens=10)]
    assert _billed(roll_up(spans, BOOK)) == {3}


def test_attempts_inside_a_gateway_call_are_all_billed() -> None:
    # The outer span reports only the attempt that succeeded.
    spans = [_call(1, tokens=10), _call(2, 1, tokens=8), _call(3, 1, tokens=10)]
    assert roll_up(spans, BOOK).total.amount == 18


def test_outer_call_is_billed_when_the_inner_span_says_nothing() -> None:
    assert _billed(roll_up([_call(1, tokens=10), _call(2, 1)], BOOK)) == {1}


def test_outer_call_is_billed_when_an_inner_one_has_no_price() -> None:
    rollup = roll_up([_call(1, tokens=10), _call(2, 1, tokens=10, model="deployment-x")], BOOK)
    assert _billed(rollup) == {1}
    assert rollup.total.complete


def test_unpriced_request_is_counted_once_at_either_level() -> None:
    rollup = roll_up([_call(1, tokens=5, model="?"), _call(2, 1, tokens=5, model="?")], BOOK)
    assert (rollup.total.billed_calls, rollup.total.unpriced_calls) == (1, 1)


def test_reported_cost_without_tokens_counts_as_evidence() -> None:
    rollup = roll_up([_call(1, tokens=10), _call(2, 1, reported=0.5)], BOOK)
    assert _billed(rollup) == {2}
    assert rollup.total.amount == Decimal("0.5")


@pytest.mark.parametrize("between", [_tool(2, 1), _agent(2, 1)], ids=["tool", "agent"])
def test_calls_made_by_a_tool_or_agent_inside_a_call_are_separate_work(between: GenAISpan) -> None:
    rollup = roll_up([_call(1, tokens=10), between, _call(3, 2, tokens=4)], BOOK)
    assert rollup.total.amount == 14
    assert _get(rollup, 1).exclusive.amount == 10
    assert _get(rollup, 1).inclusive.amount == 14


@pytest.mark.parametrize(
    "inner",
    [
        _call(2, 1, tokens=4, operation="embeddings"),
        _call(2, 1, tokens=4, purpose=SpanPurpose.EVALUATION),
    ],
    ids=["embeddings", "evaluation"],
)
def test_a_different_kind_of_call_inside_a_call_is_separate_work(inner: ModelCallSpan) -> None:
    # The provider's own span for the chat request is still recognised as a repeat.
    rollup = roll_up([_call(1, tokens=10), inner, _call(3, 1, tokens=10)], BOOK)
    assert _billed(rollup) == {2, 3}
    assert rollup.total.amount == 14


# --- Messy exports ------------------------------------------------------------------


def test_repeated_delivery_of_a_span_is_dropped() -> None:
    call = _call(2, 1, tokens=10)
    rollup = roll_up([_agent(1), call, call], BOOK)
    assert rollup.total.amount == 10
    assert rollup.duplicate_spans == 1


def test_same_span_id_in_two_traces_is_two_spans() -> None:
    rollup = roll_up([_call(1, tokens=1), _call(1, tokens=2, trace=2)], BOOK)
    assert {k: v.amount for k, v in rollup.by_trace().items()} == {_trace(1): 1, _trace(2): 2}
    assert rollup.duplicate_spans == 0


def test_orphans_keep_their_cost_in_the_trace_total() -> None:
    rollup = roll_up([_agent(1), _call(2, 1, tokens=10), _call(3, 99, tokens=5)], BOOK)
    orphan = _get(rollup, 3)
    assert (orphan.depth, orphan.parent_span_id) == (0, _id(99))
    assert _get(rollup, 1).inclusive.amount == 10
    assert rollup.by_trace()[_trace(1)].amount == 15


@pytest.mark.parametrize(
    "spans",
    [[_call(1, 1, tokens=1)], [_agent(1, 2), _agent(2, 1), _call(3, 2, tokens=1)]],
    ids=["own parent", "loop of two"],
)
def test_parent_loops_are_an_error_rather_than_lost_cost(spans: list[GenAISpan]) -> None:
    with pytest.raises(RollupError, match="its own ancestor"):
        roll_up(spans, BOOK)


def test_very_deep_traces_do_not_hit_the_recursion_limit() -> None:
    spans: list[GenAISpan] = [_agent(1), *(_agent(n, n - 1) for n in range(2, 3_000))]
    spans.append(_call(3_000, 2_999, tokens=1))
    assert _get(roll_up(spans, BOOK), 1).inclusive.amount == 1


def test_no_spans() -> None:
    rollup = roll_up([], BOOK)
    assert rollup.spans == ()
    assert rollup.total == CostTotal()
    assert rollup.total.amount == 0


# --- Totals ---------------------------------------------------------------------------


def test_unpriced_calls_make_the_total_incomplete() -> None:
    rollup = roll_up([_agent(1), _call(2, 1, tokens=3), _call(3, 1, tokens=9, model="?")], BOOK)
    total = _get(rollup, 1).inclusive
    assert total.amount == 3
    assert (total.billed_calls, total.unpriced_calls, total.complete) == (2, 1, False)


def test_currencies_are_kept_apart() -> None:
    total = roll_up([_call(1, tokens=3), _call(2, tokens=4, model="euro")], BOOK).total
    assert total.by_currency == {"USD": 3, "EUR": 4}
    with pytest.raises(MixedCurrencyError):
        _ = total.amount


# --- Properties --------------------------------------------------------------------------


@st.composite
def _forests(draw: st.DrawFn) -> list[GenAISpan]:
    """Random trees of every span category, in random order, with some orphans."""
    spans: list[GenAISpan] = []
    for n in range(1, draw(st.integers(1, 25)) + 1):
        parent = draw(st.none() | st.integers(1, n - 1)) if n > 1 else None
        if parent is None and draw(st.booleans()):
            parent = 1_000 + n  # not in the export
        tokens = draw(st.none() | st.integers(0, 10_000))
        match draw(st.sampled_from(["agent", "tool", "http", "call", "call", "call"])):
            case "agent":
                spans.append(_agent(n, parent, tokens=tokens))
            case "tool":
                spans.append(_tool(n, parent))
            case "http":
                spans.append(_http(n, parent))
            case _:
                model = draw(st.sampled_from(["m", "m", "euro", "?"]))
                operation = draw(st.sampled_from(["chat", "chat", "embeddings"]))
                spans.append(_call(n, parent, tokens=tokens, model=model, operation=operation))
    return draw(st.permutations(spans))


def _ancestors(span_id: str, parents: dict[str, str | None]) -> list[str]:
    """``span_id`` and everything above it, by walking the raw parent links."""
    chain: list[str] = []
    current: str | None = span_id
    while current in parents:
        chain.append(current)
        current = parents[current]
    return chain


@given(_forests())
def test_inclusive_cost_equals_the_sum_of_exclusive_costs_in_the_subtree(
    spans: list[GenAISpan],
) -> None:
    rollup = roll_up(spans, BOOK)
    parents = {s.span_id: s.parent_span_id for s in spans}
    for span in rollup.spans:
        subtree = [s for s in rollup.spans if span.span_id in _ancestors(s.span_id, parents)]
        assert span.inclusive == CostTotal.sum(s.exclusive for s in subtree)


@given(_forests())
def test_root_inclusive_costs_add_up_to_the_total(spans: list[GenAISpan]) -> None:
    rollup = roll_up(spans, BOOK)
    assert len(rollup.spans) == len(spans)
    assert CostTotal.sum(s.inclusive for s in rollup.spans if s.depth == 0) == rollup.total
    assert CostTotal.sum(rollup.by_trace().values()) == rollup.total


@given(_forests())
def test_each_request_is_billed_exactly_once(spans: list[GenAISpan]) -> None:
    """Two billed calls of one kind on a path always have an agent or tool between them,
    and every call is billed or overlaps with one of the same kind that is."""
    rollup = roll_up(spans, BOOK)
    parents = {s.span_id: s.parent_span_id for s in spans}
    category = {s.span_id: s.category for s in spans}
    operation = {s.span_id: s.operation_name for s in spans}
    billed = {s.span_id for s in rollup.spans if s.exclusive.billed_calls}

    def overlapping_above(span_id: str) -> list[str]:
        above: list[str] = []
        for ancestor in _ancestors(span_id, parents)[1:]:
            if category[ancestor] in ("agent", "tool"):
                break
            if operation[ancestor] == operation[span_id]:
                above.append(ancestor)
        return above

    calls = [s for s in category if category[s] == "model_call"]
    for call in calls:
        above = overlapping_above(call)
        if call in billed:
            assert not billed.intersection(above)
        else:
            below = [other for other in calls if call in overlapping_above(other)]
            assert billed.intersection([*above, *below])


@given(_forests(), st.randoms(use_true_random=False))
def test_span_order_and_repeated_delivery_do_not_change_costs(
    spans: list[GenAISpan], rng: random.Random
) -> None:
    again = [*spans, *rng.sample(spans, k=len(spans) // 2)]
    rng.shuffle(again)
    before, after = roll_up(spans, BOOK), roll_up(again, BOOK)
    assert {s.span_id: s for s in before.spans} == {s.span_id: s for s in after.spans}
    assert after.duplicate_spans == len(again) - len(spans)


# --- Against the synthetic generator --------------------------------------------------------


@given(seed=st.integers(0, 10_000), repeated=st.booleans())
def test_synthetic_traces_roll_up_to_their_ground_truth(seed: int, repeated: bool) -> None:
    book = PriceBook.from_yaml(EXAMPLE_PRICING)
    synth = generate(SynthConfig(seed=seed, cases=5, retry_rate=0.3, usage_on_agent_spans=repeated))
    spans = parse_otlp_json(synth.document)
    rollup = roll_up(spans, book)
    by_id = {s.span_id: s for s in spans}
    for case in synth.cases:
        root = rollup.get(case.trace_id, case.root_span_id)
        assert root is not None
        expected = Decimal(0)
        for truth in case.model_calls:
            # Price from the generator's record of the call, not from the parsed span.
            span = by_id[truth.span_id]
            assert isinstance(span, ModelCallSpan)
            amount = price_call(span.model_copy(update={"usage": truth.usage}), book).amount
            assert amount is not None
            expected += amount
        assert root.inclusive.amount == expected
        assert root.inclusive.billed_calls == len(case.model_calls)
    assert rollup.usage_gaps == ()
    assert not any(s.superseded for s in rollup.spans)
