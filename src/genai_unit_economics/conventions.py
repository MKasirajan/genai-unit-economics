"""OpenTelemetry GenAI attribute names this package reads.

Every name here comes from the OpenTelemetry GenAI semantic conventions,
pinned to one release so the reader does not drift silently when the
conventions change. See ``docs/conventions.md`` for the pin, the source links
and the list of proposed (not yet merged) attributes.

All GenAI conventions are still at *Development* stability upstream.
"""

from __future__ import annotations

from typing import Final

SEMCONV_GENAI_REPOSITORY: Final = "https://github.com/open-telemetry/semantic-conventions-genai"
SEMCONV_GENAI_VERSION: Final = "v0.1.0"

# --- Operation -------------------------------------------------------------
OPERATION_NAME: Final = "gen_ai.operation.name"
PROVIDER_NAME: Final = "gen_ai.provider.name"
CONVERSATION_ID: Final = "gen_ai.conversation.id"

# --- Model request / response ----------------------------------------------
REQUEST_MODEL: Final = "gen_ai.request.model"
RESPONSE_MODEL: Final = "gen_ai.response.model"
RESPONSE_ID: Final = "gen_ai.response.id"
RESPONSE_FINISH_REASONS: Final = "gen_ai.response.finish_reasons"

# --- Token usage -----------------------------------------------------------
# ``input_tokens`` and ``output_tokens`` are totals across modalities; the
# cache and reasoning attributes are breakdowns *within* those totals.
USAGE_INPUT_TOKENS: Final = "gen_ai.usage.input_tokens"
USAGE_OUTPUT_TOKENS: Final = "gen_ai.usage.output_tokens"
USAGE_CACHE_READ_INPUT_TOKENS: Final = "gen_ai.usage.cache_read.input_tokens"
USAGE_CACHE_WRITE_INPUT_TOKENS: Final = "gen_ai.usage.cache_write.input_tokens"
USAGE_REASONING_OUTPUT_TOKENS: Final = "gen_ai.usage.reasoning.output_tokens"

# Deprecated spellings still emitted by older instrumentations. Read as
# fallbacks only; the current name always wins when both are present.
DEPRECATED_USAGE_PROMPT_TOKENS: Final = "gen_ai.usage.prompt_tokens"
DEPRECATED_USAGE_COMPLETION_TOKENS: Final = "gen_ai.usage.completion_tokens"
DEPRECATED_USAGE_CACHE_CREATION_INPUT_TOKENS: Final = "gen_ai.usage.cache_creation.input_tokens"

# --- Agents ----------------------------------------------------------------
AGENT_ID: Final = "gen_ai.agent.id"
AGENT_NAME: Final = "gen_ai.agent.name"
AGENT_VERSION: Final = "gen_ai.agent.version"

# --- Tools -----------------------------------------------------------------
TOOL_NAME: Final = "gen_ai.tool.name"
TOOL_TYPE: Final = "gen_ai.tool.type"
TOOL_CALL_ID: Final = "gen_ai.tool.call.id"

# --- Evaluation (event ``gen_ai.evaluation.result``) ------------------------
EVALUATION_RESULT_EVENT: Final = "gen_ai.evaluation.result"
EVALUATION_NAME: Final = "gen_ai.evaluation.name"
EVALUATION_SCORE_VALUE: Final = "gen_ai.evaluation.score.value"
EVALUATION_SCORE_LABEL: Final = "gen_ai.evaluation.score.label"
EVALUATION_EXPLANATION: Final = "gen_ai.evaluation.explanation"

# --- General (non-GenAI) attributes ----------------------------------------
ERROR_TYPE: Final = "error.type"
SERVICE_NAME: Final = "service.name"

# --- Proposed, not in the pinned release -----------------------------------
# Cost attributes are under discussion in the GenAI SIG (see docs/conventions.md).
# Their names are not final, so the reader keeps anything under this prefix
# verbatim instead of mapping it to fields.
PROPOSED_USAGE_COST_PREFIX: Final = "gen_ai.usage.cost."

# Names from the open PR #443 ("Add per-operation cost conventions"). The
# pricing module reads them when present; they may still change before merge.
PROPOSED_USAGE_COST_AMOUNT: Final = "gen_ai.usage.cost.amount"
PROPOSED_USAGE_COST_CURRENCY: Final = "gen_ai.usage.cost.currency"
PROPOSED_USAGE_COST_SOURCE: Final = "gen_ai.usage.cost.source"

# --- Well-known ``gen_ai.operation.name`` values, grouped by span category ---
# The agent-span convention also allows ``invoke_{framework_entrypoint}``, so
# any operation starting with ``invoke_`` is treated as an agent span.
AGENT_OPERATIONS: Final = frozenset({"invoke_agent", "create_agent", "invoke_workflow"})
AGENT_OPERATION_PREFIX: Final = "invoke_"
MODEL_CALL_OPERATIONS: Final = frozenset(
    {
        "chat",
        "text_completion",
        "generate_content",
        "embeddings",
        "realtime_inference",
        "fetch_response",
    }
)
TOOL_OPERATIONS: Final = frozenset({"execute_tool"})
