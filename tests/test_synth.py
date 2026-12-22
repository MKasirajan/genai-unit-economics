from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import CaseOutcome, SpanPurpose
from genai_unit_economics.otlp import parse_otlp_text, read_otlp_json
from genai_unit_economics.spans import (
    AgentSpan,
    GenAISpan,
    ModelCallSpan,
    OtherSpan,
    StatusCode,
    TokenUsage,
    ToolSpan,
)
from genai_unit_economics.synth import (
    JUDGE_MODEL,
    REASONING_MODEL,
    CaseTruth,
    OutcomeMix,
    SynthConfig,
    SynthTrace,
    generate,
    sum_usage,
    ticket_records,
)


def _by_trace(spans: list[GenAISpan]) -> dict[str, list[GenAISpan]]:
    grouped: dict[str, list[GenAISpan]] = defaultdict(list)
    for span in spans:
        grouped[span.trace_id].append(span)
    return grouped


def _descendants(span_id: str, spans: list[GenAISpan]) -> list[GenAISpan]:
    children: dict[str | None, list[GenAISpan]] = defaultdict(list)
    for s in spans:
        children[s.parent_span_id].append(s)
    found: list[GenAISpan] = []
    stack = list(children[span_id])
    while stack:
        current = stack.pop()
        found.append(current)
        stack.extend(children[current.span_id])
    return found


def _check_round_trip(trace: SynthTrace) -> None:
    """Every invariant the reader and later steps rely on, checked on parsed spans."""
    spans = parse_otlp_text(trace.to_json())
    grouped = _by_trace(spans)
    assert set(grouped) == {case.trace_id for case in trace.cases}

    for case in trace.cases:
        trace_spans = grouped[case.trace_id]
        by_id = {s.span_id: s for s in trace_spans}
        assert len(by_id) == len(trace_spans) == case.span_count

        # One root, an agent span carrying the case id and outcome.
        roots = [s for s in trace_spans if s.is_root]
        assert [r.span_id for r in roots] == [case.root_span_id]
        root = roots[0]
        assert isinstance(root, AgentSpan)
        assert root.attributes[x.CASE_ID] == case.case_id
        assert root.attributes[x.CASE_OUTCOME] == case.outcome.value

        # A connected tree whose children sit inside their parent's time window.
        for span in trace_spans:
            assert span.start_time_unix_nano < span.end_time_unix_nano
            if span.parent_span_id is not None:
                parent = by_id[span.parent_span_id]
                assert parent.start_time_unix_nano <= span.start_time_unix_nano
                assert span.end_time_unix_nano <= parent.end_time_unix_nano

        # Model-call spans match the ground truth one for one.
        calls = [s for s in trace_spans if isinstance(s, ModelCallSpan)]
        assert {s.span_id for s in calls} == {m.span_id for m in case.model_calls}
        for truth in case.model_calls:
            span = by_id[truth.span_id]
            assert isinstance(span, ModelCallSpan)
            assert span.usage == truth.usage
            assert span.failed is truth.failed
            assert span.error_type == truth.error_type
            assert span.request_model == truth.model
            purpose = span.attributes.get(x.SPAN_PURPOSE, SpanPurpose.WORK.value)
            assert purpose == truth.purpose.value
            # Breakdowns are subsets of the totals, never additions to them.
            usage = span.usage
            if usage.input_tokens is not None:
                cached = (usage.cache_read_input_tokens or 0) + (
                    usage.cache_write_input_tokens or 0
                )
                assert cached <= usage.input_tokens
            if usage.output_tokens is not None:
                assert (usage.reasoning_output_tokens or 0) <= usage.output_tokens

        assert sum(isinstance(s, ToolSpan) for s in trace_spans) == case.tool_calls
        assert sum(len(s.evaluations) for s in trace_spans) == case.evaluations

        # When enabled, agent-span usage is the sum over its descendant model calls.
        for agent in (s for s in trace_spans if isinstance(s, AgentSpan)):
            below = _descendants(agent.span_id, trace_spans)
            expected = sum_usage(d.usage for d in below if isinstance(d, ModelCallSpan))
            if trace.config.usage_on_agent_spans:
                assert agent.usage == expected
            else:
                assert agent.usage == TokenUsage()


def test_default_trace_round_trips_through_the_reader() -> None:
    _check_round_trip(generate())


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(min_value=0, max_value=2**32),
    cases=st.integers(min_value=1, max_value=8),
    retry_rate=st.floats(min_value=0.0, max_value=1.0),
    rates=st.tuples(*(st.sampled_from([0.0, 0.5, 1.0]) for _ in range(4))),
    usage_on_agent_spans=st.booleans(),
)
def test_any_config_round_trips_through_the_reader(
    seed: int,
    cases: int,
    retry_rate: float,
    rates: tuple[float, float, float, float],
    usage_on_agent_spans: bool,
) -> None:
    cache, reasoning, subagent, evaluation = rates
    config = SynthConfig(
        seed=seed,
        cases=cases,
        retry_rate=retry_rate,
        cache_rate=cache,
        reasoning_rate=reasoning,
        subagent_rate=subagent,
        evaluation_rate=evaluation,
        usage_on_agent_spans=usage_on_agent_spans,
    )
    _check_round_trip(generate(config))


def test_same_seed_gives_identical_output_and_different_seeds_differ() -> None:
    assert generate(SynthConfig(seed=7)).to_json() == generate(SynthConfig(seed=7)).to_json()
    assert generate(SynthConfig(seed=7)).to_json() != generate(SynthConfig(seed=8)).to_json()


def test_write_and_read_back(tmp_path: Path) -> None:
    trace = generate(SynthConfig(seed=3, cases=5))
    path = trace.write(tmp_path / "traces.json", indent=2)
    spans = read_otlp_json(path)
    assert len(spans) == sum(case.span_count for case in trace.cases)
    assert {s.service_name for s in spans} == {"demo-support-assistant"}


def test_default_mix_exercises_every_feature() -> None:
    trace = generate(SynthConfig(seed=0, cases=60))
    spans = parse_otlp_text(trace.to_json())
    outcomes = Counter(case.outcome for case in trace.cases)
    assert set(outcomes) == set(CaseOutcome)

    calls = [s for s in spans if isinstance(s, ModelCallSpan)]
    assert any(s.status is StatusCode.ERROR for s in calls), "retries"
    assert any((s.usage.cache_read_input_tokens or 0) > 0 for s in calls), "cache hits"
    assert any((s.usage.cache_write_input_tokens or 0) > 0 for s in calls), "cache writes"
    assert any((s.usage.reasoning_output_tokens or 0) > 0 for s in calls), "reasoning"
    assert any(s.request_model == JUDGE_MODEL for s in calls), "evaluation calls"
    assert any(s.evaluations for s in spans), "evaluation events"
    assert any(isinstance(s, OtherSpan) for s in spans), "non-GenAI spans"
    nested = [s for s in spans if isinstance(s, AgentSpan) and not s.is_root]
    assert nested, "sub-agents"


def test_escalated_cases_hand_off_and_others_do_not() -> None:
    trace = generate(SynthConfig(seed=11, cases=40))
    grouped = _by_trace(parse_otlp_text(trace.to_json()))
    for case in trace.cases:
        handoffs = [
            s
            for s in grouped[case.trace_id]
            if isinstance(s, ToolSpan) and s.tool_name == "handoff_to_human"
        ]
        assert len(handoffs) == (1 if case.outcome is CaseOutcome.ESCALATED else 0)


def test_failed_attempts_are_followed_by_a_success() -> None:
    trace = generate(SynthConfig(seed=5, cases=30, retry_rate=0.6))
    assert any(case.failed_attempts for case in trace.cases)
    for case in trace.cases:
        for previous, current in zip(case.model_calls, case.model_calls[1:], strict=False):
            if previous.failed:
                assert current.attempt == previous.attempt + 1
                assert current.model == previous.model
        assert not case.model_calls[-1].failed
        for call in case.model_calls:
            if call.error_type == "rate_limited":
                assert call.usage == TokenUsage()


def test_rates_of_zero_and_one_switch_features_off_and_on() -> None:
    off = generate(
        SynthConfig(
            cases=10,
            retry_rate=0,
            cache_rate=0,
            reasoning_rate=0,
            subagent_rate=0,
            evaluation_rate=0,
        )
    )
    for case in off.cases:
        assert case.failed_attempts == 0
        assert not case.used_cache and not case.used_subagent and case.evaluations == 0
        assert all(m.model != REASONING_MODEL for m in case.model_calls)
        assert case.usage().cache_read_input_tokens is None

    on = generate(
        SynthConfig(cases=10, cache_rate=1, reasoning_rate=1, subagent_rate=1, evaluation_rate=1)
    )
    for case in on.cases:
        assert case.used_cache and case.used_subagent and case.evaluations == 1
        assert case.model_calls[0].model == REASONING_MODEL
        assert case.usage(SpanPurpose.EVALUATION).input_tokens


def test_outcome_mix_can_force_one_outcome() -> None:
    trace = generate(
        SynthConfig(cases=15, outcomes=OutcomeMix(resolved=0, escalated=0, reopened=1))
    )
    assert {case.outcome for case in trace.cases} == {CaseOutcome.REOPENED}


def test_case_usage_splits_by_purpose() -> None:
    case: CaseTruth = generate(SynthConfig(seed=2, cases=1, evaluation_rate=1)).cases[0]
    work = case.usage(SpanPurpose.WORK)
    judge = case.usage(SpanPurpose.EVALUATION)
    assert sum_usage([work, judge]) == case.usage()


def test_sum_usage_keeps_absent_fields_absent() -> None:
    assert sum_usage([]) == TokenUsage()
    total = sum_usage([TokenUsage(input_tokens=5), TokenUsage(input_tokens=7, output_tokens=0)])
    assert total == TokenUsage(input_tokens=12, output_tokens=0)


def test_invalid_configs_are_rejected() -> None:
    with pytest.raises(ValidationError):
        SynthConfig(cases=0)
    with pytest.raises(ValidationError):
        SynthConfig(retry_rate=1.5)
    with pytest.raises(ValidationError, match="at least one outcome weight"):
        OutcomeMix(resolved=0, escalated=0, reopened=0)


# --- Ticket records ----------------------------------------------------------------


@pytest.mark.parametrize("rate", [0.0, 0.5, 1.0])
def test_ticket_records_agree_with_the_traces(rate: float) -> None:
    trace = generate(SynthConfig(seed=5, cases=40))
    records = ticket_records(trace, human_close_rate=rate)
    assert [r.case_id for r in records] == [case.case_id for case in trace.cases]
    escalated_closed = []
    for case, record in zip(trace.cases, records, strict=True):
        assert record.escalated is (case.outcome is CaseOutcome.ESCALATED)
        assert record.reopened is (case.outcome is CaseOutcome.REOPENED)
        if record.escalated:
            escalated_closed.append(record.closed)
        else:
            assert record.closed
    assert escalated_closed, "seed 5 should produce escalations"
    if rate in (0.0, 1.0):
        assert set(escalated_closed) == {bool(rate)}
    assert ticket_records(trace, human_close_rate=rate) == records


def test_ticket_records_reject_bad_rates() -> None:
    with pytest.raises(ValueError, match="human_close_rate"):
        ticket_records(generate(SynthConfig(cases=1)), human_close_rate=1.5)
