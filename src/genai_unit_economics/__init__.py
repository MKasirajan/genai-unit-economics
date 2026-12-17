"""GenAI unit economics from OpenTelemetry GenAI telemetry.

Reads ``gen_ai.*`` spans, joins them to case outcomes, and reports cost per
resolved case, leak metrics and FOCUS-aligned chargeback rows.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("genai-unit-economics")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

from genai_unit_economics.extensions import CaseOutcome, SpanPurpose
from genai_unit_economics.metrics import (
    CacheMissPremium,
    CaseCost,
    FailedAttempts,
    UnitEconomics,
    analyse,
)
from genai_unit_economics.otlp import OTLPFormatError, parse_otlp_json, read_otlp_json
from genai_unit_economics.outcomes import (
    CaseResult,
    CaseStatus,
    OutcomeError,
    OutcomeRecord,
    OutcomeSource,
)
from genai_unit_economics.pricing import (
    CallCost,
    CostSource,
    ModelPrice,
    PriceBook,
    PricingError,
    TokenClass,
    price_call,
    price_calls,
)
from genai_unit_economics.rollup import (
    CostRollup,
    CostTotal,
    MixedCurrencyError,
    RollupError,
    SpanCost,
    UsageGap,
    roll_up,
)
from genai_unit_economics.spans import (
    AgentSpan,
    EvaluationResult,
    GenAISpan,
    ModelCallSpan,
    OtherSpan,
    TokenUsage,
    ToolSpan,
)
from genai_unit_economics.synth import SynthConfig, SynthTrace, generate

__all__ = [
    "AgentSpan",
    "CacheMissPremium",
    "CallCost",
    "CaseCost",
    "CaseOutcome",
    "CaseResult",
    "CaseStatus",
    "CostRollup",
    "CostSource",
    "CostTotal",
    "EvaluationResult",
    "FailedAttempts",
    "GenAISpan",
    "MixedCurrencyError",
    "ModelCallSpan",
    "ModelPrice",
    "OTLPFormatError",
    "OtherSpan",
    "OutcomeError",
    "OutcomeRecord",
    "OutcomeSource",
    "PriceBook",
    "PricingError",
    "RollupError",
    "SpanCost",
    "SpanPurpose",
    "SynthConfig",
    "SynthTrace",
    "TokenClass",
    "TokenUsage",
    "ToolSpan",
    "UnitEconomics",
    "UsageGap",
    "__version__",
    "analyse",
    "generate",
    "parse_otlp_json",
    "price_call",
    "price_calls",
    "read_otlp_json",
    "roll_up",
]
