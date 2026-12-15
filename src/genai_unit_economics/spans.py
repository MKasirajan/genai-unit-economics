"""Typed models for OpenTelemetry GenAI spans.

A trace export holds many spans; only some are GenAI spans. Each span is
normalised into one of four categories, decided by ``gen_ai.operation.name``:

* :class:`AgentSpan` - ``invoke_agent``, ``create_agent``, ``invoke_workflow``
  and other ``invoke_*`` framework entry points.
* :class:`ModelCallSpan` - ``chat``, ``text_completion``, ``generate_content``,
  ``embeddings`` and the other inference operations.
* :class:`ToolSpan` - ``execute_tool``.
* :class:`OtherSpan` - any other span, GenAI or not. Kept so that parent/child
  links stay intact when a non-GenAI span sits between two GenAI spans.

Evaluation results are not a span category upstream: they are
``gen_ai.evaluation.result`` events, so they appear as
:class:`EvaluationResult` entries on whichever span carries them.

The models only hold what the telemetry says. Pricing, roll-ups and outcome
joins come in later modules.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt
from typing_extensions import TypeAliasType

from genai_unit_economics import conventions as c

AttributeValue = TypeAliasType(
    "AttributeValue",
    "str | bool | int | float | bytes | list[AttributeValue] | dict[str, AttributeValue] | None",
)
"""A decoded OTLP ``AnyValue``."""


class SpanKind(StrEnum):
    """OTLP span kind."""

    UNSPECIFIED = "unspecified"
    INTERNAL = "internal"
    SERVER = "server"
    CLIENT = "client"
    PRODUCER = "producer"
    CONSUMER = "consumer"


class StatusCode(StrEnum):
    """OTLP span status code."""

    UNSET = "unset"
    OK = "ok"
    ERROR = "error"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TokenUsage(_Frozen):
    """Token counts reported on a span.

    ``input_tokens`` and ``output_tokens`` are totals. The cache and reasoning
    counts are subsets of those totals, not additions to them: a call with
    1,000 input tokens of which 800 were read from cache reports
    ``input_tokens=1000, cache_read_input_tokens=800``.

    ``None`` means the attribute was absent, which is different from zero.
    """

    input_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt | None = None
    cache_read_input_tokens: NonNegativeInt | None = None
    cache_write_input_tokens: NonNegativeInt | None = None
    reasoning_output_tokens: NonNegativeInt | None = None

    @property
    def is_empty(self) -> bool:
        """True when no token attribute was present at all."""
        return all(
            v is None
            for v in (
                self.input_tokens,
                self.output_tokens,
                self.cache_read_input_tokens,
                self.cache_write_input_tokens,
                self.reasoning_output_tokens,
            )
        )


class EvaluationResult(_Frozen):
    """One ``gen_ai.evaluation.result`` event."""

    name: str | None = None
    score_value: float | None = None
    score_label: str | None = None
    explanation: str | None = None
    response_id: str | None = None
    error_type: str | None = None
    time_unix_nano: NonNegativeInt


class _SpanBase(_Frozen):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    parent_span_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    name: str
    kind: SpanKind = SpanKind.UNSPECIFIED
    start_time_unix_nano: NonNegativeInt
    end_time_unix_nano: NonNegativeInt
    status: StatusCode = StatusCode.UNSET
    operation_name: str | None = None
    service_name: str | None = None
    error_type: str | None = None
    evaluations: tuple[EvaluationResult, ...] = ()
    attributes: Mapping[str, AttributeValue] = Field(default_factory=dict)
    """All span attributes, decoded but otherwise untouched."""

    @property
    def duration_ns(self) -> int:
        """Span duration in nanoseconds (zero if the end precedes the start)."""
        return max(0, self.end_time_unix_nano - self.start_time_unix_nano)

    @property
    def is_root(self) -> bool:
        return self.parent_span_id is None

    @property
    def failed(self) -> bool:
        """True when the span recorded an error by status or ``error.type``."""
        return self.status is StatusCode.ERROR or self.error_type is not None


class AgentSpan(_SpanBase):
    """An agent or workflow invocation."""

    category: Literal["agent"] = "agent"
    agent_id: str | None = None
    agent_name: str | None = None
    agent_version: str | None = None
    conversation_id: str | None = None
    provider_name: str | None = None
    request_model: str | None = None
    usage: TokenUsage = TokenUsage()
    """Usage reported on the agent span itself.

    Instrumentations may report usage here that *also* appears on the child
    model-call spans. Cost roll-up must not add both; see :mod:`genai_unit_economics.rollup`.
    """


class ModelCallSpan(_SpanBase):
    """A single model inference call."""

    category: Literal["model_call"] = "model_call"
    provider_name: str | None = None
    request_model: str | None = None
    response_model: str | None = None
    response_id: str | None = None
    conversation_id: str | None = None
    finish_reasons: tuple[str, ...] = ()
    usage: TokenUsage = TokenUsage()
    proposed_cost_attributes: Mapping[str, AttributeValue] = Field(default_factory=dict)
    """Attributes under the proposed ``gen_ai.usage.cost.`` prefix, kept verbatim.

    Not part of the pinned conventions release; see ``docs/conventions.md``.
    """

    @property
    def model(self) -> str | None:
        """The model that actually served the call, falling back to the requested one."""
        return self.response_model or self.request_model


class ToolSpan(_SpanBase):
    """A tool execution."""

    category: Literal["tool"] = "tool"
    tool_name: str | None = None
    tool_type: str | None = None
    tool_call_id: str | None = None


class OtherSpan(_SpanBase):
    """Any span that is not an agent, model-call or tool span."""

    category: Literal["other"] = "other"


GenAISpan = Annotated[
    AgentSpan | ModelCallSpan | ToolSpan | OtherSpan, Field(discriminator="category")
]
"""Any normalised span, discriminated by ``category``."""


def classify_operation(
    operation_name: str | None,
) -> Literal["agent", "model_call", "tool", "other"]:
    """Map a ``gen_ai.operation.name`` value to a span category."""
    if operation_name is None:
        return "other"
    if operation_name in c.MODEL_CALL_OPERATIONS:
        return "model_call"
    if operation_name in c.TOOL_OPERATIONS:
        return "tool"
    if operation_name in c.AGENT_OPERATIONS or operation_name.startswith(c.AGENT_OPERATION_PREFIX):
        return "agent"
    return "other"
