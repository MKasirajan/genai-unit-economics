"""GenAI unit economics from OpenTelemetry GenAI telemetry.

Reads ``gen_ai.*`` spans, joins them to case outcomes, and reports cost per
resolved case, leak metrics and FOCUS-aligned chargeback rows.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("genai-unit-economics")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

__all__ = ["__version__"]
