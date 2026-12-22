"""Seeded generator of synthetic OTLP JSON traces for a support assistant.

Each generated trace is one customer case handled by a ``support-agent``:

.. code-block:: text

    invoke_agent support-agent             root; carries gue.case.id / gue.case.outcome
    ├── chat demo-reasoner|demo-model-large   plan the reply (may fail and be retried)
    ├── execute_tool lookup_order
    │   └── GET /orders/{id}                  plain HTTP span, no gen_ai attributes
    ├── invoke_agent billing-agent            optional sub-agent with its own calls
    │   ├── chat demo-model-large
    │   └── execute_tool issue_refund
    ├── execute_tool handoff_to_human         only when the case is escalated
    ├── chat demo-model-large                 compose the reply
    └── chat demo-model-small                 optional LLM judge, gue.span.purpose=evaluation

The generator also returns the ground truth for every case (token totals,
failed attempts, outcome), so later steps can test their roll-ups and metrics
against known answers instead of re-deriving them from the same spans.

Everything is synthetic: model, provider, agent and tool names start with
``demo`` or describe a generic support flow. The same seed and config always
produce byte-identical output.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from genai_unit_economics import conventions as c
from genai_unit_economics import extensions as x
from genai_unit_economics.extensions import CaseOutcome, SpanPurpose
from genai_unit_economics.outcomes import OutcomeRecord
from genai_unit_economics.spans import TokenUsage

PROVIDER = "demo-provider"
WORK_MODEL = "demo-model-large"
REASONING_MODEL = "demo-reasoner"
JUDGE_MODEL = "demo-model-small"

_SYSTEM_PROMPT_TOKENS = 1_200
"""Size of the shared prompt prefix that prompt caching can serve."""

_MAX_ATTEMPTS = 3
"""A model call is tried at most this many times; the last attempt always succeeds."""

_NS_PER_MS = 1_000_000

# 2026-12-01T00:00:00Z: a fixed default so output never depends on the wall clock.
DEFAULT_START_TIME_UNIX_NANO = 1_796_083_200_000_000_000


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Configuration -------------------------------------------------------------


class OutcomeMix(_Frozen):
    """Relative weights of the three case outcomes (they need not sum to 1)."""

    resolved: NonNegativeFloat = 0.7
    escalated: NonNegativeFloat = 0.2
    reopened: NonNegativeFloat = 0.1

    @model_validator(mode="after")
    def _some_weight(self) -> OutcomeMix:
        if self.resolved + self.escalated + self.reopened <= 0:
            raise ValueError("at least one outcome weight must be positive")
        return self


class SynthConfig(_Frozen):
    """Knobs for :func:`generate`. Every default is chosen to exercise each feature."""

    seed: int = 0
    cases: PositiveInt = 20
    start_time_unix_nano: NonNegativeInt = DEFAULT_START_TIME_UNIX_NANO
    case_interval_ms: PositiveInt = 90_000
    """Gap between the start of one case and the next."""
    service_name: str = "demo-support-assistant"
    outcomes: OutcomeMix = OutcomeMix()
    retry_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    """Chance that any one attempt at a model call fails and is retried."""
    cache_rate: float = Field(default=0.6, ge=0.0, le=1.0)
    """Chance that a case uses prompt caching (first call writes, later calls read)."""
    reasoning_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    """Chance that a case plans with the reasoning model."""
    subagent_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    """Chance that a case delegates to the billing sub-agent."""
    evaluation_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    """Chance that a case's reply is graded by an LLM judge."""
    usage_on_agent_spans: bool = True
    """Also report the summed usage of descendant model calls on each agent span.

    The sum covers every model call below the agent, including failed attempts
    and the evaluation judge, which is what a naive instrumentation would add up.

    Some instrumentations do this. It is the double-counting trap that the
    cost roll-up has to avoid, so it is on by default.
    """


# --- Ground truth ----------------------------------------------------------------


class ModelCallTruth(_Frozen):
    """One model-call span as generated."""

    span_id: str
    model: str
    purpose: SpanPurpose
    attempt: PositiveInt
    """1 for the first try, 2 for the first retry, and so on."""
    failed: bool
    error_type: str | None = None
    usage: TokenUsage


class CaseTruth(_Frozen):
    """What the generator put into one trace, for tests to compare against."""

    case_id: str
    trace_id: str
    root_span_id: str
    outcome: CaseOutcome
    span_count: PositiveInt
    model_calls: tuple[ModelCallTruth, ...]
    tool_calls: NonNegativeInt
    evaluations: NonNegativeInt
    used_subagent: bool
    used_cache: bool

    @property
    def failed_attempts(self) -> int:
        return sum(1 for call in self.model_calls if call.failed)

    def usage(self, purpose: SpanPurpose | None = None) -> TokenUsage:
        """Token totals over the case's model calls, optionally for one purpose."""
        calls = [m for m in self.model_calls if purpose is None or m.purpose is purpose]
        return sum_usage(call.usage for call in calls)


class SynthTrace(_Frozen):
    """Output of :func:`generate`: an OTLP JSON document plus its ground truth."""

    config: SynthConfig
    cases: tuple[CaseTruth, ...]
    document: dict[str, Any]
    """An ``ExportTraceServiceRequest`` in OTLP/JSON encoding."""

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.document, indent=indent, sort_keys=False)

    def write(self, path: str | Path, *, indent: int | None = None) -> Path:
        """Write the OTLP JSON document to ``path`` and return the path."""
        target = Path(path)
        target.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return target


def sum_usage(usages: Iterable[TokenUsage]) -> TokenUsage:
    """Add token usages field by field. A field stays ``None`` only if it is ``None`` everywhere."""
    fields = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_write_input_tokens",
        "reasoning_output_tokens",
    )
    totals: dict[str, int | None] = dict.fromkeys(fields)
    for usage in usages:
        for name in fields:
            value: int | None = getattr(usage, name)
            if value is not None:
                totals[name] = (totals[name] or 0) + value
    return TokenUsage(**totals)


# --- Public API ------------------------------------------------------------------


def generate(config: SynthConfig | None = None) -> SynthTrace:
    """Generate ``config.cases`` traces, one per case, deterministically from ``config.seed``."""
    config = config or SynthConfig()
    rng = random.Random(config.seed)
    spans: list[dict[str, Any]] = []
    cases: list[CaseTruth] = []
    for index in range(config.cases):
        start = config.start_time_unix_nano + index * config.case_interval_ms * _NS_PER_MS
        builder = _CaseBuilder(rng, config, index, start)
        cases.append(builder.build())
        spans.extend(builder.spans)
    document: dict[str, Any] = {
        "resourceSpans": [
            {
                "resource": {"attributes": [_kv(c.SERVICE_NAME, config.service_name)]},
                "scopeSpans": [
                    {
                        "scope": {"name": "genai_unit_economics.synth", "version": "0.1.0"},
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    return SynthTrace(config=config, cases=tuple(cases), document=document)


def ticket_records(trace: SynthTrace, *, human_close_rate: float = 0.5) -> list[OutcomeRecord]:
    """Outcome records a ticketing system might hold for the generated cases.

    They agree with the outcome on each trace, and add the one thing a trace
    cannot know: whether the person who picked up an escalated case went on to
    close it. Each escalated case is closed with probability
    ``human_close_rate``, drawn from a generator seeded with the trace's seed,
    so the records are as reproducible as the traces.
    """
    if not 0.0 <= human_close_rate <= 1.0:
        raise ValueError("human_close_rate must be between 0 and 1")
    rng = random.Random(f"tickets-{trace.config.seed}")
    records: list[OutcomeRecord] = []
    for case in trace.cases:
        escalated = case.outcome is CaseOutcome.ESCALATED
        closed = rng.random() < human_close_rate if escalated else True
        records.append(
            OutcomeRecord(
                case_id=case.case_id,
                closed=closed,
                reopened=case.outcome is CaseOutcome.REOPENED,
                escalated=escalated,
            )
        )
    return records


# --- Internals -------------------------------------------------------------------

_KIND_INTERNAL = 1
_KIND_CLIENT = 3
_STATUS_OK = 1
_STATUS_ERROR = 2


def _kv(key: str, value: str | int | float | bool | list[str]) -> dict[str, Any]:
    """Encode one attribute as an OTLP/JSON ``KeyValue``."""
    encoded: dict[str, Any]
    if isinstance(value, bool):
        encoded = {"boolValue": value}
    elif isinstance(value, int):
        encoded = {"intValue": str(value)}  # OTLP/JSON encodes int64 as a string
    elif isinstance(value, float):
        encoded = {"doubleValue": value}
    elif isinstance(value, list):
        encoded = {"arrayValue": {"values": [{"stringValue": v} for v in value]}}
    else:
        encoded = {"stringValue": value}
    return {"key": key, "value": encoded}


class _Span:
    """A span under construction. Children are added before the span is closed."""

    def __init__(self, span_id: str, parent: _Span | None, name: str, kind: int, start: int):
        self.span_id = span_id
        self.parent = parent
        self.name = name
        self.kind = kind
        self.start = start
        self.end = start
        self.status = _STATUS_OK
        self.status_message = ""
        self.attributes: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.usage: list[TokenUsage] = []
        """Usage of this span's descendant model calls (for agent-span roll-ups)."""

    def add(self, key: str, value: str | int | float | bool | list[str]) -> None:
        self.attributes.append(_kv(key, value))

    def add_usage(self, usage: TokenUsage) -> None:
        for name, key in (
            ("input_tokens", c.USAGE_INPUT_TOKENS),
            ("output_tokens", c.USAGE_OUTPUT_TOKENS),
            ("cache_read_input_tokens", c.USAGE_CACHE_READ_INPUT_TOKENS),
            ("cache_write_input_tokens", c.USAGE_CACHE_WRITE_INPUT_TOKENS),
            ("reasoning_output_tokens", c.USAGE_REASONING_OUTPUT_TOKENS),
        ):
            value: int | None = getattr(usage, name)
            if value is not None:
                self.add(key, value)

    def to_otlp(self, trace_id: str) -> dict[str, Any]:
        status: dict[str, Any] = {"code": self.status}
        if self.status_message:
            status["message"] = self.status_message
        span: dict[str, Any] = {
            "traceId": trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent.span_id if self.parent else "",
            "name": self.name,
            "kind": self.kind,
            "startTimeUnixNano": str(self.start),
            "endTimeUnixNano": str(self.end),
            "status": status,
            "attributes": self.attributes,
        }
        if self.events:
            span["events"] = self.events
        return span


class _CaseBuilder:
    """Builds the spans and ground truth for one case."""

    def __init__(self, rng: random.Random, config: SynthConfig, index: int, start: int):
        self.rng = rng
        self.config = config
        self.index = index
        self.clock = start
        self.trace_id = self._new_id(128, set())
        self._span_ids: set[str] = set()
        self._open: list[_Span] = []
        self._closed: list[_Span] = []
        self.model_calls: list[ModelCallTruth] = []
        self.tool_calls = 0
        self.turn = 0
        self.case_id = f"case-{index + 1:05d}"
        self.used_cache = rng.random() < config.cache_rate
        self._cache_written = False

    @property
    def spans(self) -> list[dict[str, Any]]:
        return [s.to_otlp(self.trace_id) for s in sorted(self._closed, key=lambda s: s.start)]

    # -- structure ----------------------------------------------------------------

    def build(self) -> CaseTruth:
        rng, config = self.rng, self.config
        outcome = self._pick_outcome()
        reasoning = rng.random() < config.reasoning_rate
        subagent = rng.random() < config.subagent_rate
        evaluate = rng.random() < config.evaluation_rate

        root = self._open_agent("support-agent", "agent-support", "2.3.0")
        root.add(c.CONVERSATION_ID, f"conv-{self.index + 1:05d}")
        root.add(x.CASE_ID, self.case_id)
        root.add(x.CASE_OUTCOME, outcome.value)

        self._model_call(REASONING_MODEL if reasoning else WORK_MODEL, finish="tool_call")
        self._tool("lookup_order", http_path="/orders/{id}")
        if subagent:
            self._open_agent("billing-agent", "agent-billing", "1.0.4")
            self._model_call(WORK_MODEL, finish="tool_call")
            self._tool("issue_refund", http_path="/refunds")
            self._close_agent()
        if outcome is CaseOutcome.ESCALATED:
            self._tool("handoff_to_human")
        reply_id = self._model_call(WORK_MODEL, finish="stop")
        evaluations = 0
        if evaluate:
            self._model_call(JUDGE_MODEL, finish="stop", purpose=SpanPurpose.EVALUATION)
            self._evaluation_event(root, reply_id)
            evaluations = 1
        self._close_agent()

        return CaseTruth(
            case_id=self.case_id,
            trace_id=self.trace_id,
            root_span_id=root.span_id,
            outcome=outcome,
            span_count=len(self._closed),
            model_calls=tuple(self.model_calls),
            tool_calls=self.tool_calls,
            evaluations=evaluations,
            used_subagent=subagent,
            used_cache=self.used_cache,
        )

    def _pick_outcome(self) -> CaseOutcome:
        mix = self.config.outcomes
        (outcome,) = self.rng.choices(
            [CaseOutcome.RESOLVED, CaseOutcome.ESCALATED, CaseOutcome.REOPENED],
            weights=[mix.resolved, mix.escalated, mix.reopened],
        )
        return outcome

    # -- spans --------------------------------------------------------------------

    def _new_id(self, bits: int, taken: set[str]) -> str:
        while True:
            value = self.rng.getrandbits(bits)
            text = f"{value:0{bits // 4}x}"
            if value and text not in taken:
                taken.add(text)
                return text

    def _open_span(self, name: str, kind: int) -> _Span:
        self._tick(1, 5)
        parent = self._open[-1] if self._open else None
        span = _Span(self._new_id(64, self._span_ids), parent, name, kind, self.clock)
        self._open.append(span)
        return span

    def _close_span(self) -> _Span:
        self._tick(1, 5)
        span = self._open.pop()
        span.end = self.clock
        self._closed.append(span)
        if span.parent is not None:
            span.parent.usage.extend(span.usage)
        return span

    def _tick(self, low_ms: int, high_ms: int) -> None:
        self.clock += self.rng.randint(low_ms, high_ms) * _NS_PER_MS

    def _open_agent(self, name: str, agent_id: str, version: str) -> _Span:
        span = self._open_span(f"invoke_agent {name}", _KIND_INTERNAL)
        span.add(c.OPERATION_NAME, "invoke_agent")
        span.add(c.AGENT_NAME, name)
        span.add(c.AGENT_ID, agent_id)
        span.add(c.AGENT_VERSION, version)
        span.add(c.PROVIDER_NAME, PROVIDER)
        return span

    def _close_agent(self) -> None:
        span = self._open[-1]
        if self.config.usage_on_agent_spans and span.usage:
            span.add_usage(sum_usage(span.usage))
        self._close_span()

    def _model_call(
        self, model: str, *, finish: str, purpose: SpanPurpose = SpanPurpose.WORK
    ) -> str:
        """Emit one logical model call, with failed attempts before it. Returns the response id."""
        self.turn += 1
        attempt = 1
        while attempt < _MAX_ATTEMPTS and self.rng.random() < self.config.retry_rate:
            self._attempt(model, attempt, purpose, finish=None)
            attempt += 1
        return self._attempt(model, attempt, purpose, finish=finish)

    def _attempt(
        self, model: str, attempt: int, purpose: SpanPurpose, *, finish: str | None
    ) -> str:
        span = self._open_span(f"chat {model}", _KIND_CLIENT)
        span.add(c.OPERATION_NAME, "chat")
        span.add(c.PROVIDER_NAME, PROVIDER)
        span.add(c.REQUEST_MODEL, model)
        if purpose is not SpanPurpose.WORK:
            span.add(x.SPAN_PURPOSE, purpose.value)
        response_id = ""
        error_type: str | None = None
        if finish is None:
            # A failed attempt. Rate limits are rejected before any work; timeouts
            # are cut off mid-stream after the prompt was processed.
            error_type = self.rng.choice(["rate_limited", "timeout"])
            if error_type == "rate_limited":
                self._tick(50, 400)
            else:
                self._tick(8_000, 15_000)
            usage = (
                TokenUsage()
                if error_type == "rate_limited"
                else self._usage(model, purpose, output=False)
            )
            span.status = _STATUS_ERROR
            span.status_message = error_type.replace("_", " ")
            span.add(c.ERROR_TYPE, error_type)
        else:
            usage = self._usage(model, purpose, output=True)
            self._tick(300, 4_000)
            response_id = f"resp-{self.index + 1:05d}-{self.turn:02d}-{attempt}"
            span.add(c.RESPONSE_MODEL, model)
            span.add(c.RESPONSE_ID, response_id)
            span.add(c.RESPONSE_FINISH_REASONS, [finish])
        span.add_usage(usage)
        span.usage.append(usage)
        self._close_span()
        self.model_calls.append(
            ModelCallTruth(
                span_id=span.span_id,
                model=model,
                purpose=purpose,
                attempt=attempt,
                failed=finish is None,
                error_type=error_type,
                usage=usage,
            )
        )
        return response_id

    def _usage(self, model: str, purpose: SpanPurpose, *, output: bool) -> TokenUsage:
        rng = self.rng
        if purpose is SpanPurpose.EVALUATION:
            # The judge sees the conversation once and returns a short verdict; no cache.
            return TokenUsage(
                input_tokens=rng.randint(900, 2_500),
                output_tokens=rng.randint(30, 120) if output else 0,
            )
        input_tokens = _SYSTEM_PROMPT_TOKENS + 350 * self.turn + rng.randint(50, 600)
        cache_read: int | None = None
        cache_write: int | None = None
        if self.used_cache:
            if self._cache_written:
                cache_read, cache_write = _SYSTEM_PROMPT_TOKENS, 0
            else:
                cache_read, cache_write = 0, _SYSTEM_PROMPT_TOKENS
                self._cache_written = True
        output_tokens = 0
        reasoning: int | None = None
        if output:
            output_tokens = rng.randint(60, 450)
            if model == REASONING_MODEL:
                reasoning = rng.randint(200, 1_800)
                output_tokens += reasoning  # reasoning is a subset of output tokens
        elif model == REASONING_MODEL:
            reasoning = 0
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_write_input_tokens=cache_write,
            reasoning_output_tokens=reasoning,
        )

    def _tool(self, name: str, *, http_path: str | None = None) -> None:
        self.tool_calls += 1
        span = self._open_span(f"execute_tool {name}", _KIND_INTERNAL)
        span.add(c.OPERATION_NAME, "execute_tool")
        span.add(c.TOOL_NAME, name)
        span.add(c.TOOL_TYPE, "function")
        span.add(c.TOOL_CALL_ID, f"call-{self.index + 1:05d}-{self.tool_calls:02d}")
        if http_path is not None:
            http = self._open_span(f"GET {http_path}", _KIND_CLIENT)
            http.add("http.request.method", "GET")
            self._tick(20, 300)
            self._close_span()
        self._tick(5, 50)
        self._close_span()

    def _evaluation_event(self, root: _Span, response_id: str) -> None:
        score = round(self.rng.uniform(0.4, 1.0), 2)
        root.events.append(
            {
                "name": c.EVALUATION_RESULT_EVENT,
                "timeUnixNano": str(self.clock),
                "attributes": [
                    _kv(c.EVALUATION_NAME, "groundedness"),
                    _kv(c.EVALUATION_SCORE_VALUE, score),
                    _kv(c.EVALUATION_SCORE_LABEL, "pass" if score >= 0.7 else "fail"),
                    _kv(c.RESPONSE_ID, response_id),
                ],
            }
        )
