"""Decide how each case ended, from outcome records and from the traces.

A case is **resolved** when it was closed and not reopened, whoever closed it.
Two sources can say how a case ended:

* an :class:`OutcomeRecord`, typically exported from a ticketing system. It is
  written after the fact, so it wins;
* the ``gue.case.outcome`` attribute on the trace, which only knows what had
  happened by the time the trace was recorded.

The difference matters most for escalations. A trace can say that a case was
handed to a person, but not that the person closed it. So an escalated case is
unresolved until an outcome record says it was closed, and then it counts as
resolved like any other.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from genai_unit_economics.extensions import CaseOutcome


class OutcomeError(ValueError):
    """The outcome records contradict each other."""


class CaseStatus(StrEnum):
    """Whether a case counts towards the denominator of cost per resolved case."""

    RESOLVED = "resolved"
    """Closed and not reopened, whoever closed it."""
    UNRESOLVED = "unresolved"
    """Known not to be resolved: still open, reopened, or handed over with no closure on record."""
    UNKNOWN = "unknown"
    """Neither an outcome record nor the traces say how the case ended."""


class OutcomeSource(StrEnum):
    """Where a case's outcome came from."""

    RECORD = "record"
    TRACE = "trace"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OutcomeRecord(_Frozen):
    """How one case ended, according to the system that tracks cases."""

    case_id: str = Field(min_length=1)
    closed: bool
    """Closed at some point, by the assistant or by a person."""
    reopened: bool = False
    """Reopened at any point after being closed, even if it was closed again later."""
    escalated: bool | None = None
    """Handed to a person. ``None`` when the system does not track it; the traces then decide."""


class CaseResult(_Frozen):
    """The outcome of one case after the join."""

    status: CaseStatus
    escalated: bool = False
    reopened: bool = False
    source: OutcomeSource | None = None
    """``None`` exactly when the status is ``unknown``."""


def index_records(records: Iterable[OutcomeRecord]) -> dict[str, OutcomeRecord]:
    """Index records by case ID. Identical repeats are fine, contradictions are an error."""
    index: dict[str, OutcomeRecord] = {}
    for record in records:
        if index.setdefault(record.case_id, record) != record:
            raise OutcomeError(f"case {record.case_id!r} has conflicting outcome records")
    return index


def decide(record: OutcomeRecord | None, seen: Sequence[CaseOutcome]) -> CaseResult:
    """Join one case's outcome record with the outcomes on its traces, oldest first.

    Without a record, the latest trace decides whether the case is closed, but
    "escalated" and "reopened" stick once any trace has said so.
    """
    escalated = CaseOutcome.ESCALATED in seen
    if record is not None:
        closed, reopened = record.closed, record.reopened
        if record.escalated is not None:
            escalated = record.escalated
    elif seen:
        closed, reopened = seen[-1] is not CaseOutcome.ESCALATED, CaseOutcome.REOPENED in seen
    else:
        return CaseResult(status=CaseStatus.UNKNOWN)
    return CaseResult(
        status=CaseStatus.RESOLVED if closed and not reopened else CaseStatus.UNRESOLVED,
        escalated=escalated,
        reopened=reopened,
        source=OutcomeSource.TRACE if record is None else OutcomeSource.RECORD,
    )


__all__ = [
    "CaseResult",
    "CaseStatus",
    "OutcomeError",
    "OutcomeRecord",
    "OutcomeSource",
    "decide",
    "index_records",
]
