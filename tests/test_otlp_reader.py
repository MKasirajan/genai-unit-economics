from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from genai_unit_economics.otlp import (
    OTLPFormatError,
    decode_any_value,
    parse_otlp_json,
    parse_otlp_text,
    read_otlp_json,
)
from genai_unit_economics.spans import (
    AgentSpan,
    AttributeValue,
    GenAISpan,
    ModelCallSpan,
    OtherSpan,
    SpanKind,
    StatusCode,
    TokenUsage,
    ToolSpan,
    classify_operation,
)

FIXTURES = Path(__file__).parent / "fixtures"
TRACE_ID = "5b8efff798038103d269b633813fc60c"


@pytest.fixture(scope="module")
def support_spans() -> dict[str, GenAISpan]:
    spans = read_otlp_json(FIXTURES / "support_case_trace.json")
    return {s.span_id: s for s in spans}


def test_reads_every_span_and_classifies_it(support_spans: dict[str, GenAISpan]) -> None:
    categories = {span_id: s.category for span_id, s in support_spans.items()}
    assert categories == {
        "eee19b7ec3c1b174": "agent",
        "a1a1a1a1a1a1a1a1": "model_call",
        "b2b2b2b2b2b2b2b2": "model_call",
        "c3c3c3c3c3c3c3c3": "tool",
        "d4d4d4d4d4d4d4d4": "other",
        "e5e5e5e5e5e5e5e5": "model_call",
    }
    assert all(s.trace_id == TRACE_ID for s in support_spans.values())
    assert all(s.service_name == "demo-support-assistant" for s in support_spans.values())


def test_agent_span(support_spans: dict[str, GenAISpan]) -> None:
    root = support_spans["eee19b7ec3c1b174"]
    assert isinstance(root, AgentSpan)
    assert root.is_root
    assert root.parent_span_id is None
    assert root.agent_name == "triage-agent"
    assert root.agent_id == "agent-001"
    assert root.agent_version == "1.2.0"
    assert root.conversation_id == "conv-0001"
    assert root.kind is SpanKind.INTERNAL
    assert root.status is StatusCode.OK
    assert root.duration_ns == 6_500_000_000
    # Agent-level usage is kept as reported; roll-up decides what to do with it.
    assert root.usage == TokenUsage(input_tokens=3300, output_tokens=540)


def test_evaluation_events_are_read_and_other_events_ignored(
    support_spans: dict[str, GenAISpan],
) -> None:
    root = support_spans["eee19b7ec3c1b174"]
    assert len(root.evaluations) == 1
    evaluation = root.evaluations[0]
    assert evaluation.name == "groundedness"
    assert evaluation.score_value == pytest.approx(0.92)
    assert evaluation.score_label == "pass"
    assert evaluation.response_id == "resp-0003"
    assert evaluation.time_unix_nano == 1_765_180_806_400_000_000
    assert evaluation.explanation is not None


def test_failed_model_call(support_spans: dict[str, GenAISpan]) -> None:
    span = support_spans["a1a1a1a1a1a1a1a1"]
    assert isinstance(span, ModelCallSpan)
    assert span.kind is SpanKind.CLIENT  # enum given by name
    assert span.status is StatusCode.ERROR
    assert span.error_type == "rate_limit_exceeded"
    assert span.failed
    assert span.model == "demo-model-large"  # no response model: fall back to request
    assert span.usage == TokenUsage(input_tokens=1200, output_tokens=0)


def test_model_call_with_cache_and_reasoning(support_spans: dict[str, GenAISpan]) -> None:
    span = support_spans["b2b2b2b2b2b2b2b2"]
    assert isinstance(span, ModelCallSpan)
    assert not span.failed
    assert span.status is StatusCode.UNSET
    assert span.provider_name == "demo-provider"
    assert span.model == "demo-model-large-2026-01"
    assert span.finish_reasons == ("tool_calls",)
    assert span.usage == TokenUsage(
        input_tokens=1200,
        output_tokens=180,
        cache_read_input_tokens=1000,
        reasoning_output_tokens=120,
    )
    assert span.proposed_cost_attributes == {}


def test_proposed_cost_attributes_are_passed_through_verbatim(
    support_spans: dict[str, GenAISpan],
) -> None:
    span = support_spans["e5e5e5e5e5e5e5e5"]
    assert isinstance(span, ModelCallSpan)
    # The fixture's cost attribute names are placeholders under the proposed prefix,
    # not names from any merged convention.
    assert span.proposed_cost_attributes == {
        "gen_ai.usage.cost.total": 0.0123,
        "gen_ai.usage.cost.currency": "USD",
    }
    assert span.usage.cache_write_input_tokens == 400


def test_tool_span_and_non_genai_child(support_spans: dict[str, GenAISpan]) -> None:
    tool = support_spans["c3c3c3c3c3c3c3c3"]
    assert isinstance(tool, ToolSpan)
    assert (tool.tool_name, tool.tool_type, tool.tool_call_id) == (
        "lookup_order",
        "function",
        "call-0001",
    )
    http = support_spans["d4d4d4d4d4d4d4d4"]
    assert isinstance(http, OtherSpan)
    assert http.operation_name is None
    assert http.parent_span_id == tool.span_id
    assert http.attributes["http.response.status_code"] == 200


def test_jsonl_and_deprecated_usage_names() -> None:
    spans = read_otlp_json(FIXTURES / "legacy_attributes.jsonl")
    assert [s.span_id for s in spans] == ["b7ad6b7169203331", "c8be7c827a314442"]
    chat, embeddings = spans
    assert isinstance(chat, ModelCallSpan)
    assert chat.usage == TokenUsage(
        input_tokens=250, output_tokens=75, cache_write_input_tokens=200
    )
    assert chat.start_time_unix_nano == 1_765_180_900_000_000_000  # numeric, not string
    assert isinstance(embeddings, ModelCallSpan)
    # Current attribute name wins over the deprecated one.
    assert embeddings.usage.input_tokens == 64


def test_empty_input_gives_no_spans() -> None:
    assert parse_otlp_text("  \n") == []
    assert parse_otlp_json({"resourceSpans": []}) == []


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "JSON object"),
        ({"spans": []}, "resourceSpans"),
        ({"resourceSpans": {}}, "must be an array"),
        (
            {"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "zz", "spanId": "1"}]}]}]},
            "is not valid",
        ),
        (
            {
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {"traceId": "a" * 32, "spanId": "b" * 16, "kind": "SIDEWAYS"}
                                ]
                            }
                        ]
                    }
                ]
            },
            "unknown value",
        ),
    ],
)
def test_rejects_malformed_documents(document: object, message: str) -> None:
    with pytest.raises(OTLPFormatError, match=message):
        parse_otlp_json(document)


def test_reports_bad_jsonl_line() -> None:
    with pytest.raises(OTLPFormatError, match="line 2"):
        parse_otlp_text('{"resourceSpans": []}\n{not json}\n')


@pytest.mark.parametrize(
    ("operation", "category"),
    [
        ("chat", "model_call"),
        ("embeddings", "model_call"),
        ("generate_content", "model_call"),
        ("execute_tool", "tool"),
        ("invoke_agent", "agent"),
        ("create_agent", "agent"),
        ("invoke_workflow", "agent"),
        ("invoke_my_framework_entrypoint", "agent"),
        ("retrieval", "other"),
        (None, "other"),
    ],
)
def test_classify_operation(operation: str | None, category: str) -> None:
    assert classify_operation(operation) == category


# --- Property-based: AnyValue decoding -------------------------------------------

_scalars: st.SearchStrategy[AttributeValue] = st.one_of(
    st.text(),
    st.booleans(),
    st.integers(min_value=-(2**63), max_value=2**63 - 1),
    st.floats(allow_nan=False),
)
_values: st.SearchStrategy[AttributeValue] = st.recursive(
    _scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=8), children, max_size=4),
    ),
    max_leaves=12,
)


def _encode(value: AttributeValue, *, int_as_string: bool) -> dict[str, object]:
    """Encode a value the way an OTLP/JSON exporter would."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value) if int_as_string else value}
    if isinstance(value, float):
        return {"doubleValue": value if math.isfinite(value) else str(value)}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_encode(v, int_as_string=int_as_string) for v in value]}}
    if isinstance(value, dict):
        return {
            "kvlistValue": {
                "values": [
                    {"key": k, "value": _encode(v, int_as_string=int_as_string)}
                    for k, v in value.items()
                ]
            }
        }
    raise AssertionError(f"unexpected value {value!r}")


def _same(a: AttributeValue, b: AttributeValue) -> bool:
    # bool is a subclass of int; compare types too so True != 1.
    if type(a) is not type(b):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


@given(_values, st.booleans())
def test_any_value_round_trips(value: AttributeValue, int_as_string: bool) -> None:
    encoded = _encode(value, int_as_string=int_as_string)
    # Go through real JSON text so the test sees what a file would hold.
    decoded = decode_any_value(json.loads(json.dumps(encoded)))
    assert _same(decoded, value)


@given(
    st.integers(min_value=0, max_value=10**7),
    st.integers(min_value=0, max_value=10**7),
    st.integers(min_value=0, max_value=10**7),
)
def test_token_counts_survive_string_or_number_encoding(
    input_tokens: int, output_tokens: int, cache_read: int
) -> None:
    def attr(key: str, n: int, as_string: bool) -> dict[str, object]:
        return {"key": key, "value": {"intValue": str(n) if as_string else n}}

    span = {
        "traceId": "a" * 32,
        "spanId": "b" * 16,
        "name": "chat",
        "startTimeUnixNano": "0",
        "endTimeUnixNano": "1",
        "attributes": [
            {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
            attr("gen_ai.usage.input_tokens", input_tokens, True),
            attr("gen_ai.usage.output_tokens", output_tokens, False),
            attr("gen_ai.usage.cache_read.input_tokens", cache_read, True),
        ],
    }
    (parsed,) = parse_otlp_json({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]})
    assert isinstance(parsed, ModelCallSpan)
    assert parsed.usage == TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=cache_read,
    )
