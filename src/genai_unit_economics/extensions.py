"""Attributes this project adds on top of the OpenTelemetry GenAI conventions.

None of these names exist upstream. They live under the ``gue.`` namespace
(short for *genai-unit-economics*) so they can never be mistaken for
``gen_ai.*`` attributes, and they are listed in ``docs/conventions.md`` under
"This project's own extensions".

They exist because unit economics needs two facts the conventions do not
carry today: which business case a trace served and how that case ended, and
whether a model call did the product's work or graded it.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

NAMESPACE: Final = "gue."

CASE_ID: Final = "gue.case.id"
"""Identifier of the business case (ticket, claim, order query) a trace served.

Set on the root span. Several traces may share one case id. If one trace serves
several cases, set it on the top span of each case's subtree instead.
"""

CASE_OUTCOME: Final = "gue.case.outcome"
"""How the case ended, as seen when the trace was recorded. See :class:`CaseOutcome`.

Set on the same span as :data:`CASE_ID`. Outcomes can also arrive later from a
ticketing system; :mod:`genai_unit_economics.outcomes` lets those win over this attribute.
"""

SPAN_PURPOSE: Final = "gue.span.purpose"
"""Why a model call ran. See :class:`SpanPurpose`. Absent means ``work``."""


class CaseOutcome(StrEnum):
    """Values of ``gue.case.outcome``."""

    RESOLVED = "resolved"
    """Closed by the assistant and not reopened."""
    ESCALATED = "escalated"
    """Handed to a person. Does not say whether that person went on to close it."""
    REOPENED = "reopened"
    """Closed, then reopened by the customer."""


class SpanPurpose(StrEnum):
    """Values of ``gue.span.purpose``."""

    WORK = "work"
    """The call served the customer's request."""
    EVALUATION = "evaluation"
    """The call graded another call's output (for example an LLM judge)."""
