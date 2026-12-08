"""Read OTLP JSON trace exports into :mod:`genai_unit_economics.spans` models.

Accepts the OTLP/JSON encoding of ``ExportTraceServiceRequest``
(``{"resourceSpans": [...]}``), which is what the OpenTelemetry Collector's
``file`` exporter and most OTLP/HTTP JSON dumps produce. A file may hold one
JSON document or one document per line (JSON Lines), as the ``file`` exporter
writes.

OTLP/JSON rules that matter here (from the OTLP specification):

* ``traceId`` / ``spanId`` / ``parentSpanId`` are lowercase hex strings.
  An empty ``parentSpanId`` means "no parent".
* 64-bit integers (``intValue``, ``*TimeUnixNano``) may be encoded as JSON
  strings or numbers; both are accepted.
* Field names are lowerCamelCase; enum values such as ``kind`` may be
  integers or the enum's name.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import ValidationError

from genai_unit_economics import conventions as c
from genai_unit_economics.spans import (
    AgentSpan,
    AttributeValue,
    EvaluationResult,
    GenAISpan,
    ModelCallSpan,
    OtherSpan,
    SpanKind,
    StatusCode,
    TokenUsage,
    ToolSpan,
    classify_operation,
)

_E = TypeVar("_E", SpanKind, StatusCode)


class OTLPFormatError(ValueError):
    """Raised when input is not a valid OTLP JSON trace export."""


_SPAN_KINDS: dict[int | str, SpanKind] = {
    0: SpanKind.UNSPECIFIED,
    1: SpanKind.INTERNAL,
    2: SpanKind.SERVER,
    3: SpanKind.CLIENT,
    4: SpanKind.PRODUCER,
    5: SpanKind.CONSUMER,
    "SPAN_KIND_UNSPECIFIED": SpanKind.UNSPECIFIED,
    "SPAN_KIND_INTERNAL": SpanKind.INTERNAL,
    "SPAN_KIND_SERVER": SpanKind.SERVER,
    "SPAN_KIND_CLIENT": SpanKind.CLIENT,
    "SPAN_KIND_PRODUCER": SpanKind.PRODUCER,
    "SPAN_KIND_CONSUMER": SpanKind.CONSUMER,
}

_STATUS_CODES: dict[int | str, StatusCode] = {
    0: StatusCode.UNSET,
    1: StatusCode.OK,
    2: StatusCode.ERROR,
    "STATUS_CODE_UNSET": StatusCode.UNSET,
    "STATUS_CODE_OK": StatusCode.OK,
    "STATUS_CODE_ERROR": StatusCode.ERROR,
}


# --- Public API --------------------------------------------------------------


def read_otlp_json(path: str | Path) -> list[GenAISpan]:
    """Read an OTLP JSON (or JSON Lines) trace export from ``path``."""
    return parse_otlp_text(Path(path).read_text(encoding="utf-8"))


def parse_otlp_text(text: str) -> list[GenAISpan]:
    """Parse OTLP JSON text: a single document or one document per line."""
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return parse_otlp_json(json.loads(stripped))
    except json.JSONDecodeError:
        pass
    spans: list[GenAISpan] = []
    for lineno, line in enumerate(stripped.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            document = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OTLPFormatError(f"line {lineno}: not valid JSON ({exc.msg})") from exc
        spans.extend(parse_otlp_json(document))
    return spans


def parse_otlp_json(document: object) -> list[GenAISpan]:
    """Parse one decoded ``ExportTraceServiceRequest`` JSON document."""
    if not isinstance(document, Mapping):
        raise OTLPFormatError("expected a JSON object with a 'resourceSpans' array")
    if "resourceSpans" not in document:
        raise OTLPFormatError("missing 'resourceSpans'")
    return list(_iter_spans(document))


def decode_any_value(value: object) -> AttributeValue:
    """Decode an OTLP/JSON ``AnyValue`` object into a plain Python value."""
    if not isinstance(value, Mapping) or not value:
        return None
    if "stringValue" in value:
        return str(value["stringValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        return _to_int(value["intValue"], "intValue")
    if "doubleValue" in value:
        return _to_float(value["doubleValue"])
    if "bytesValue" in value:
        return base64.b64decode(str(value["bytesValue"]))
    if "arrayValue" in value:
        items = _as_sequence(value["arrayValue"].get("values", []), "arrayValue.values")
        return [decode_any_value(item) for item in items]
    if "kvlistValue" in value:
        return decode_attributes(value["kvlistValue"].get("values", []))
    raise OTLPFormatError(f"unknown AnyValue type: {sorted(value)}")


def decode_attributes(key_values: object) -> dict[str, AttributeValue]:
    """Decode an OTLP/JSON ``KeyValue`` list into a dict."""
    result: dict[str, AttributeValue] = {}
    for kv in _as_sequence(key_values, "attributes"):
        if not isinstance(kv, Mapping) or "key" not in kv:
            raise OTLPFormatError("attribute entry without a 'key'")
        result[str(kv["key"])] = decode_any_value(kv.get("value"))
    return result


# --- Internals ---------------------------------------------------------------


def _iter_spans(document: Mapping[str, Any]) -> Iterator[GenAISpan]:
    for resource_spans in _as_sequence(document["resourceSpans"], "resourceSpans"):
        resource = resource_spans.get("resource") or {}
        resource_attrs = decode_attributes(resource.get("attributes", []))
        service_name = _opt_str(resource_attrs.get(c.SERVICE_NAME))
        for scope_spans in _as_sequence(resource_spans.get("scopeSpans", []), "scopeSpans"):
            for raw in _as_sequence(scope_spans.get("spans", []), "spans"):
                yield _build_span(raw, service_name)


def _build_span(raw: object, service_name: str | None) -> GenAISpan:
    if not isinstance(raw, Mapping):
        raise OTLPFormatError("span entry must be a JSON object")
    try:
        return _build_span_model(raw, service_name)
    except ValidationError as exc:
        span_id = raw.get("spanId", "?")
        raise OTLPFormatError(f"span {span_id!r} is not valid: {exc}") from exc


def _build_span_model(raw: Mapping[str, Any], service_name: str | None) -> GenAISpan:
    attrs = decode_attributes(raw.get("attributes", []))
    operation = _opt_str(attrs.get(c.OPERATION_NAME))
    status = raw.get("status") or {}
    common: dict[str, Any] = {
        "trace_id": _hex_id(raw.get("traceId"), "traceId"),
        "span_id": _hex_id(raw.get("spanId"), "spanId"),
        "parent_span_id": _hex_id(raw.get("parentSpanId"), "parentSpanId") or None,
        "name": str(raw.get("name", "")),
        "kind": _enum(raw.get("kind", 0), _SPAN_KINDS, "kind"),
        "start_time_unix_nano": _to_int(raw.get("startTimeUnixNano", 0), "startTimeUnixNano"),
        "end_time_unix_nano": _to_int(raw.get("endTimeUnixNano", 0), "endTimeUnixNano"),
        "status": _enum(status.get("code", 0), _STATUS_CODES, "status.code"),
        "operation_name": operation,
        "service_name": service_name,
        "error_type": _opt_str(attrs.get(c.ERROR_TYPE)),
        "evaluations": tuple(_evaluations(raw.get("events", []))),
        "attributes": attrs,
    }
    match classify_operation(operation):
        case "model_call":
            return ModelCallSpan(
                **common,
                provider_name=_opt_str(attrs.get(c.PROVIDER_NAME)),
                request_model=_opt_str(attrs.get(c.REQUEST_MODEL)),
                response_model=_opt_str(attrs.get(c.RESPONSE_MODEL)),
                response_id=_opt_str(attrs.get(c.RESPONSE_ID)),
                conversation_id=_opt_str(attrs.get(c.CONVERSATION_ID)),
                finish_reasons=_str_tuple(attrs.get(c.RESPONSE_FINISH_REASONS)),
                usage=_usage(attrs),
                proposed_cost_attributes={
                    k: v for k, v in attrs.items() if k.startswith(c.PROPOSED_USAGE_COST_PREFIX)
                },
            )
        case "agent":
            return AgentSpan(
                **common,
                agent_id=_opt_str(attrs.get(c.AGENT_ID)),
                agent_name=_opt_str(attrs.get(c.AGENT_NAME)),
                agent_version=_opt_str(attrs.get(c.AGENT_VERSION)),
                conversation_id=_opt_str(attrs.get(c.CONVERSATION_ID)),
                provider_name=_opt_str(attrs.get(c.PROVIDER_NAME)),
                request_model=_opt_str(attrs.get(c.REQUEST_MODEL)),
                usage=_usage(attrs),
            )
        case "tool":
            return ToolSpan(
                **common,
                tool_name=_opt_str(attrs.get(c.TOOL_NAME)),
                tool_type=_opt_str(attrs.get(c.TOOL_TYPE)),
                tool_call_id=_opt_str(attrs.get(c.TOOL_CALL_ID)),
            )
        case _:
            return OtherSpan(**common)


def _usage(attrs: Mapping[str, AttributeValue]) -> TokenUsage:
    def first(*keys: str) -> int | None:
        for key in keys:
            value = attrs.get(key)
            if value is not None:
                return _to_int(value, key)
        return None

    return TokenUsage(
        input_tokens=first(c.USAGE_INPUT_TOKENS, c.DEPRECATED_USAGE_PROMPT_TOKENS),
        output_tokens=first(c.USAGE_OUTPUT_TOKENS, c.DEPRECATED_USAGE_COMPLETION_TOKENS),
        cache_read_input_tokens=first(c.USAGE_CACHE_READ_INPUT_TOKENS),
        cache_write_input_tokens=first(
            c.USAGE_CACHE_WRITE_INPUT_TOKENS, c.DEPRECATED_USAGE_CACHE_CREATION_INPUT_TOKENS
        ),
        reasoning_output_tokens=first(c.USAGE_REASONING_OUTPUT_TOKENS),
    )


def _evaluations(events: object) -> Iterator[EvaluationResult]:
    for event in _as_sequence(events, "events"):
        if not isinstance(event, Mapping) or event.get("name") != c.EVALUATION_RESULT_EVENT:
            continue
        attrs = decode_attributes(event.get("attributes", []))
        score = attrs.get(c.EVALUATION_SCORE_VALUE)
        yield EvaluationResult(
            name=_opt_str(attrs.get(c.EVALUATION_NAME)),
            score_value=None if score is None else _to_float(score),
            score_label=_opt_str(attrs.get(c.EVALUATION_SCORE_LABEL)),
            explanation=_opt_str(attrs.get(c.EVALUATION_EXPLANATION)),
            response_id=_opt_str(attrs.get(c.RESPONSE_ID)),
            error_type=_opt_str(attrs.get(c.ERROR_TYPE)),
            time_unix_nano=_to_int(event.get("timeUnixNano", 0), "timeUnixNano"),
        )


def _as_sequence(value: object, where: str) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return value
    raise OTLPFormatError(f"'{where}' must be an array")


def _to_int(value: object, where: str) -> int:
    if isinstance(value, bool):
        raise OTLPFormatError(f"'{where}' must be an integer, got a boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise OTLPFormatError(f"'{where}' must be an integer, got {value!r}")


def _to_float(value: object) -> float:
    if isinstance(value, bool):
        raise OTLPFormatError("expected a number, got a boolean")
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        # OTLP/JSON may spell non-finite doubles as "NaN", "Infinity", "-Infinity".
        try:
            return float(value)
        except ValueError:
            pass
    raise OTLPFormatError(f"expected a number, got {value!r}")


def _hex_id(value: object, where: str) -> str:
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise OTLPFormatError(f"'{where}' must be a hex string")
    return value.lower()


def _enum(value: object, table: Mapping[int | str, _E], where: str) -> _E:
    key: int | str
    if isinstance(value, str) and value.isdigit():
        key = int(value)
    elif isinstance(value, int | str) and not isinstance(value, bool):
        key = value
    else:
        raise OTLPFormatError(f"'{where}' has an invalid value {value!r}")
    try:
        return table[key]
    except KeyError:
        raise OTLPFormatError(f"'{where}' has an unknown value {value!r}") from None


def _opt_str(value: AttributeValue) -> str | None:
    return None if value is None else str(value)


def _str_tuple(value: AttributeValue) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, list):
        return tuple(str(v) for v in value)
    return (str(value),)
