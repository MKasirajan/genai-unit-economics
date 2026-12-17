from __future__ import annotations

import random
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from genai_unit_economics import conventions as c
from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import CaseOutcome, SpanPurpose
from genai_unit_economics.metrics import UnitEconomics, analyse
from genai_unit_economics.otlp import parse_otlp_json
from genai_unit_economics.outcomes import CaseStatus, OutcomeRecord
from genai_unit_economics.pricing import ModelPrice, PriceBook
from genai_unit_economics.rollup import MixedCurrencyError
from genai_unit_economics.spans import (
    AgentSpan,
    AttributeValue,
    GenAISpan,
    ModelCallSpan,
    StatusCode,
    TokenUsage,
)
from genai_unit_economics.synth import (
    CaseTruth,
    ModelCallTruth,
    OutcomeMix,
    SynthConfig,
    SynthTrace,
    generate,
)

# An uncached input token costs 10, a cached one 1, a cache write 12 and an output token 20.
BOOK = PriceBook(
    [
        ModelPrice(
            model="m",
            input=Decimal(10),
            output=Decimal(20),
            cache_read=Decimal(1),
            cache_write=Decimal(12),
        ),
        ModelPrice(model="euro", currency="EUR", input=Decimal(10), output=Decimal(20)),
    ]
)


def _case(case_id: AttributeValue, outcome: str | None = None) -> dict[str, AttributeValue]:
    attributes: dict[str, AttributeValue] = {x.CASE_ID: case_id}
    if outcome is not None:
        attributes[x.CASE_OUTCOME] = outcome
    return attributes


def _agent(
    n: int,
    parent: int | None = None,
    *,
    trace: int = 1,
    start: int = 0,
    name: str = "agent",
    attributes: dict[str, AttributeValue] | None = None,
) -> AgentSpan:
    return AgentSpan(
        trace_id=f"{trace:032x}",
        span_id=f"{n:016x}",
        parent_span_id=None if parent is None else f"{parent:016x}",
        name=f"invoke_agent {name}",
        agent_name=name,
        start_time_unix_nano=start,
        end_time_unix_nano=start + 1_000,
        attributes=attributes or {},
    )


def _call(
    n: int,
    parent: int | None = None,
    *,
    tokens: int = 1,
    read: int | None = None,
    write: int | None = None,
    trace: int = 1,
    start: int = 0,
    failed: bool = False,
    model: str = "m",
    operation: str = "chat",
    purpose: SpanPurpose | None = None,
    attributes: dict[str, AttributeValue] | None = None,
    reported: float | None = None,
) -> ModelCallSpan:
    merged = dict(attributes or {})
    if purpose is not None:
        merged[x.SPAN_PURPOSE] = purpose.value
    return ModelCallSpan(
        trace_id=f"{trace:032x}",
        span_id=f"{n:016x}",
        parent_span_id=None if parent is None else f"{parent:016x}",
        name=f"{operation} {model}",
        operation_name=operation,
        request_model=model,
        start_time_unix_nano=start,
        end_time_unix_nano=start + 10,
        status=StatusCode.ERROR if failed else StatusCode.OK,
        attributes=merged,
        usage=TokenUsage(
            input_tokens=tokens, cache_read_input_tokens=read, cache_write_input_tokens=write
        ),
        proposed_cost_attributes=(
            {}
            if reported is None
            else {c.PROPOSED_USAGE_COST_AMOUNT: reported, c.PROPOSED_USAGE_COST_CURRENCY: "USD"}
        ),
    )


# --- Cost per case --------------------------------------------------------------


def test_failed_cases_stay_in_the_numerator() -> None:
    result = analyse(
        [
            _call(1, trace=1, tokens=3, attributes=_case("a", "resolved")),
            _call(1, trace=2, tokens=4, attributes=_case("b", "escalated")),
            _call(1, trace=3, tokens=5, attributes=_case("c", "reopened")),
            _call(1, trace=4, tokens=6, attributes=_case("d")),
        ],
        BOOK,
    )
    assert result.cost_per_resolved_case == 180
    assert result.cost_per_escalation == 40
    assert result.count("resolved") == result.count(CaseStatus.RESOLVED) == 1
    assert result.unresolved_spend.amount == 90
    assert result.unknown_outcome_spend.amount == 60


def test_case_closed_by_a_person_counts_once_a_record_says_so() -> None:
    spans = [
        _call(1, trace=1, tokens=3, attributes=_case("a", "resolved")),
        _call(1, trace=2, tokens=5, attributes=_case("b", "escalated")),
    ]
    assert analyse(spans, BOOK).cost_per_resolved_case == 80

    joined = analyse(spans, BOOK, [OutcomeRecord(case_id="b", closed=True)])
    assert joined.cost_per_resolved_case == 40
    assert joined.unresolved_spend.amount == 0
    assert joined.cost_per_escalation == 50  # still an escalation


def test_nothing_resolved_or_escalated_has_no_ratio() -> None:
    result = analyse([_call(1, attributes=_case("a"))], BOOK)
    assert result.cost_per_resolved_case is None
    assert result.cost_per_escalation is None


def test_no_spans() -> None:
    result = analyse([], BOOK)
    assert result.cases == ()
    assert result.cost_per_resolved_case is None
    assert result.failed_attempts.total.amount == 0


def test_traces_of_one_case_are_added_up_and_the_latest_outcome_wins() -> None:
    late = _call(1, trace=1, start=100, tokens=2, attributes=_case("a", "resolved"))
    early = _call(1, trace=2, start=0, tokens=3, attributes=_case("a", "escalated"))
    (case,) = analyse([late, early], BOOK).cases
    assert len(case.trace_ids) == 2
    assert case.cost.amount == 50
    assert case.result.status is CaseStatus.RESOLVED
    assert case.result.escalated


def test_integer_case_ids_join_to_text_records() -> None:
    result = analyse(
        [_call(1, attributes=_case(4711))], BOOK, [OutcomeRecord(case_id="4711", closed=True)]
    )
    assert result.count(CaseStatus.RESOLVED) == 1


def test_unrecognised_outcome_is_unknown() -> None:
    result = analyse([_call(1, attributes=_case("a", "done"))], BOOK)
    assert result.count(CaseStatus.UNKNOWN) == 1


def test_spend_without_a_case_is_reported_apart() -> None:
    result = analyse(
        [_call(1, trace=1, tokens=7), _call(1, trace=2, attributes=_case("a", "resolved"))], BOOK
    )
    assert result.unattributed.amount == 70
    assert result.cost_per_resolved_case == 10


def test_record_without_traces_does_not_dilute_the_metric() -> None:
    result = analyse(
        [_call(1, attributes=_case("a", "resolved"))],
        BOOK,
        [OutcomeRecord(case_id="z", closed=True)],
    )
    assert result.cost_per_resolved_case == 10
    assert result.records_without_traces == ("z",)


def test_one_trace_can_serve_several_cases() -> None:
    result = analyse(
        [
            _agent(1),
            _agent(2, 1, attributes=_case("a", "resolved")),
            _call(3, 2, tokens=2),
            _agent(4, 1, attributes=_case("b", "resolved")),
            _call(5, 4, tokens=3),
            _call(6, 1, tokens=4),
            _call(7, 99, tokens=5),
        ],
        BOOK,
    )
    assert {case.case_id: case.cost.amount for case in result.cases} == {"a": 20, "b": 30}
    assert result.unattributed.amount == 90  # which case it served cannot be told


def test_orphan_in_a_single_case_trace_belongs_to_that_case() -> None:
    result = analyse(
        [_agent(1, attributes=_case("a", "resolved")), _call(2, 1), _call(3, 99, tokens=4)], BOOK
    )
    assert result.case_spend.amount == 50
    assert result.unattributed.billed_calls == 0


def test_unpriced_calls_mark_the_spend_incomplete() -> None:
    result = analyse([_call(1, model="?", attributes=_case("a", "resolved"))], BOOK)
    assert not result.case_spend.complete


def test_ratio_over_mixed_currencies_is_an_error() -> None:
    result = analyse(
        [
            _call(1, trace=1, attributes=_case("a", "resolved")),
            _call(1, trace=2, model="euro", attributes=_case("b", "resolved")),
        ],
        BOOK,
    )
    with pytest.raises(MixedCurrencyError):
        _ = result.cost_per_resolved_case


# --- Failed attempts and evaluation -----------------------------------------------


def test_failed_attempt_is_retried_when_a_call_follows_and_abandoned_otherwise() -> None:
    result = analyse(
        [
            _agent(1),
            _call(2, 1, start=0, tokens=2, failed=True),
            _call(3, 1, start=10, tokens=3, failed=True),
            _call(4, 1, start=20, tokens=4),
            _agent(5, 1),
            _call(6, 5, start=0, tokens=5),
            _call(7, 5, start=10, tokens=6, failed=True),
        ],
        BOOK,
    )
    assert result.failed_attempts.retried.amount == 50
    assert result.failed_attempts.abandoned.amount == 60
    assert result.failed_attempts.total.amount == 110


@pytest.mark.parametrize(
    "other",
    [
        _call(3, 1, start=5),  # already running when the first one failed
        _call(3, 1, start=10, purpose=SpanPurpose.EVALUATION),
        _call(3, 1, start=10, operation="embeddings"),
    ],
    ids=["parallel", "judge", "embeddings"],
)
def test_a_different_piece_of_work_is_not_a_retry(other: ModelCallSpan) -> None:
    result = analyse([_agent(1), _call(2, 1, tokens=2, failed=True), other], BOOK)
    assert result.failed_attempts.abandoned.amount == 20


def test_retry_on_another_model_is_a_retry() -> None:
    result = analyse(
        [_agent(1), _call(2, 1, tokens=2, failed=True), _call(3, 1, start=10, model="euro")], BOOK
    )
    assert result.failed_attempts.retried.amount == 20


def test_attempts_inside_one_gateway_call_are_retries_and_counted_once() -> None:
    result = analyse(
        [
            _agent(1),
            _call(2, 1, tokens=9, failed=True),  # repeats what its attempts report
            _call(3, 2, start=0, tokens=4, failed=True),
            _call(4, 2, start=10, tokens=5),
        ],
        BOOK,
    )
    assert result.failed_attempts.retried.amount == 40
    assert result.failed_attempts.abandoned.billed_calls == 0


def test_evaluation_overhead_is_the_cost_of_judge_calls() -> None:
    result = analyse(
        [_agent(1), _call(2, 1, tokens=9), _call(3, 1, tokens=2, purpose=SpanPurpose.EVALUATION)],
        BOOK,
    )
    assert result.evaluation.amount == 20


# --- Cache-miss premium -----------------------------------------------------------


def test_premium_uses_the_smallest_hit_seen_for_the_same_agent_and_model() -> None:
    result = analyse(
        [
            _agent(1),
            _call(2, 1, tokens=100, read=0, write=40),  # fills the cache: not a miss
            _call(3, 1, tokens=100, read=40, write=0),
            _call(4, 1, tokens=200, read=90, write=0),  # prefix plus history
            _call(5, 1, tokens=100),  # misses 40
            _call(6, 1, tokens=39),  # too short to contain the prefix
            _agent(7, name="other"),
            _call(8, 7, tokens=100),  # another agent: nothing known about its prompt
        ],
        BOOK,
    ).cache_miss
    assert result.premium.amount == 40 * (10 - 1)
    assert result.premium.billed_calls == 1
    assert result.missed_tokens == 40
    assert (result.measured_calls, result.unmeasured_calls) == (5, 1)


def test_never_cached_is_unmeasured_until_the_prefix_is_given() -> None:
    spans = [_call(1, tokens=100), _call(2, tokens=100, read=30)]
    uncached = analyse(spans[:1], BOOK).cache_miss
    assert uncached.premium.amount == 0
    assert uncached.unmeasured_calls == 1

    told = analyse(spans, BOOK, cacheable_prompt_tokens=50).cache_miss
    assert told.missed_tokens == 50 + 20
    assert told.premium.amount == 70 * 9
    assert told.unmeasured_calls == 0


def test_premium_is_counted_once_for_one_request_on_two_spans() -> None:
    result = analyse(
        [_call(1, tokens=100), _call(2, 1, tokens=100)], BOOK, cacheable_prompt_tokens=50
    ).cache_miss
    assert (result.missed_tokens, result.measured_calls) == (50, 1)


def test_calls_the_premium_cannot_cover_are_counted() -> None:
    result = analyse(
        [
            _call(1, tokens=100, reported=0.5),
            _call(2, tokens=100, model="?"),
            _call(3, tokens=100, purpose=SpanPurpose.EVALUATION),  # not work, so not counted
        ],
        BOOK,
        cacheable_prompt_tokens=50,
    ).cache_miss
    assert (result.measured_calls, result.unmeasured_calls) == (0, 2)


def test_no_cache_discount_means_no_premium() -> None:
    result = analyse([_call(1, tokens=100, model="euro")], BOOK, cacheable_prompt_tokens=50)
    assert result.cache_miss.premium.by_currency == {}
    assert result.cache_miss.missed_tokens == 0


def test_negative_prefix_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        analyse([], BOOK, cacheable_prompt_tokens=-1)


# --- Against the synthetic generator's ground truth ---------------------------------

EXAMPLE_PRICING = Path(__file__).parents[1] / "examples" / "pricing.yaml"
SYSTEM_PROMPT_TOKENS = 1_200

# The example prices again, written out (per million tokens) so that the expected totals
# do not go through the pricing module: input, cache read, cache write, output.
PRICES = {
    "demo-model-large": ("3.00", "0.30", "3.75", "15.00"),
    "demo-reasoner": ("5.00", "0.50", "6.25", "20.00"),
    "demo-model-small": ("0.25", "0.25", "0.25", "1.25"),
}


def _true_cost(call: ModelCallTruth) -> Decimal:
    uncached, read, write, output = (Decimal(p) / 1_000_000 for p in PRICES[call.model])
    usage = call.usage
    cached = usage.cache_read_input_tokens or 0
    written = usage.cache_write_input_tokens or 0
    return (
        uncached * ((usage.input_tokens or 0) - cached - written)
        + read * cached
        + write * written
        + output * (usage.output_tokens or 0)
    )


def _true_spend(
    cases: tuple[CaseTruth, ...],
    *,
    case: Callable[[CaseTruth], bool] = lambda _: True,
    call: Callable[[ModelCallTruth], bool] = lambda _: True,
) -> Decimal:
    return sum(
        (_true_cost(m) for t in cases if case(t) for m in t.model_calls if call(m)), Decimal(0)
    )


def _analyse(trace: SynthTrace, cacheable_prompt_tokens: int | None = None) -> UnitEconomics:
    spans = parse_otlp_json(trace.document)
    random.Random(0).shuffle(spans)
    book = PriceBook.from_yaml(EXAMPLE_PRICING)
    return analyse(spans, book, cacheable_prompt_tokens=cacheable_prompt_tokens)


@settings(deadline=None, max_examples=30)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    retry_rate=st.sampled_from([0.0, 0.2, 0.9]),
    usage_on_agents=st.booleans(),
)
def test_synthetic_metrics_match_the_ground_truth(
    seed: int, retry_rate: float, usage_on_agents: bool
) -> None:
    trace = generate(
        SynthConfig(
            seed=seed, cases=15, retry_rate=retry_rate, usage_on_agent_spans=usage_on_agents
        )
    )
    truth = trace.cases
    result = _analyse(trace, cacheable_prompt_tokens=SYSTEM_PROMPT_TOKENS)

    total = _true_spend(truth)
    resolved = sum(t.outcome is CaseOutcome.RESOLVED for t in truth)
    escalated = sum(t.outcome is CaseOutcome.ESCALATED for t in truth)
    assert result.case_spend.amount == total
    assert result.unattributed.billed_calls == 0
    assert {case.case_id: case.cost.amount for case in result.cases} == {
        t.case_id: _true_spend((t,)) for t in truth
    }
    assert result.cost_per_resolved_case == (total / resolved if resolved else None)
    assert result.cost_per_escalation == (
        _true_spend(truth, case=lambda t: t.outcome is CaseOutcome.ESCALATED) / escalated
        if escalated
        else None
    )
    assert result.unresolved_spend.amount == _true_spend(
        truth, case=lambda t: t.outcome is not CaseOutcome.RESOLVED
    )

    # The generator always retries a failed attempt until one succeeds.
    assert result.failed_attempts.retried.amount == _true_spend(truth, call=lambda m: m.failed)
    assert result.failed_attempts.abandoned.billed_calls == 0
    assert result.evaluation.amount == _true_spend(
        truth, call=lambda m: m.purpose is SpanPurpose.EVALUATION
    )

    # In a case without caching, every work call with tokens pays full price for the prompt.
    missed = [
        m
        for t in truth
        if not t.used_cache
        for m in t.model_calls
        if m.purpose is SpanPurpose.WORK and m.usage.input_tokens
    ]
    premium = {"demo-model-large": Decimal("2.70"), "demo-reasoner": Decimal("4.50")}
    assert result.cache_miss.missed_tokens == SYSTEM_PROMPT_TOKENS * len(missed)
    assert result.cache_miss.premium.amount == sum(
        (premium[m.model] * SYSTEM_PROMPT_TOKENS / 1_000_000 for m in missed), Decimal(0)
    )


def test_prefix_seen_in_synthetic_traces_matches_the_generator() -> None:
    """Without being told the prefix size, the premium comes out the same where hits exist."""
    trace = generate(SynthConfig(seed=3, cases=40, reasoning_rate=0.0, subagent_rate=0.0))
    assert _analyse(trace).cache_miss == _analyse(trace, cacheable_prompt_tokens=1_200).cache_miss


def test_outcome_records_change_the_denominator_and_not_the_spend() -> None:
    trace = generate(
        SynthConfig(seed=5, cases=30, outcomes=OutcomeMix(resolved=1, escalated=1, reopened=1))
    )
    spans: list[GenAISpan] = parse_otlp_json(trace.document)
    book = PriceBook.from_yaml(EXAMPLE_PRICING)
    closed_by_people = [
        OutcomeRecord(case_id=t.case_id, closed=True)
        for t in trace.cases
        if t.outcome is CaseOutcome.ESCALATED
    ]
    before, after = analyse(spans, book), analyse(spans, book, closed_by_people)
    assert closed_by_people
    assert after.case_spend == before.case_spend
    assert after.count(CaseStatus.RESOLVED) == before.count(CaseStatus.RESOLVED) + len(
        closed_by_people
    )
    assert after.cost_per_escalation == before.cost_per_escalation
