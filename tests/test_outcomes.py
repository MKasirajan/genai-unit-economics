from __future__ import annotations

import pytest
from pydantic import ValidationError

from genai_unit_economics.extensions import CaseOutcome
from genai_unit_economics.outcomes import (
    CaseStatus,
    OutcomeError,
    OutcomeRecord,
    OutcomeSource,
    decide,
    index_records,
)

RESOLVED, ESCALATED, REOPENED = (
    CaseOutcome.RESOLVED,
    CaseOutcome.ESCALATED,
    CaseOutcome.REOPENED,
)


@pytest.mark.parametrize(
    ("seen", "status", "escalated", "reopened"),
    [
        ([RESOLVED], CaseStatus.RESOLVED, False, False),
        # A trace knows about the hand-over, not about what the person did next.
        ([ESCALATED], CaseStatus.UNRESOLVED, True, False),
        ([REOPENED], CaseStatus.UNRESOLVED, False, True),
        # The latest trace decides whether the case is closed ...
        ([ESCALATED, RESOLVED], CaseStatus.RESOLVED, True, False),
        ([RESOLVED, ESCALATED], CaseStatus.UNRESOLVED, True, False),
        # ... but a reopened case stays reopened.
        ([REOPENED, RESOLVED], CaseStatus.UNRESOLVED, False, True),
    ],
)
def test_outcome_from_traces_alone(
    seen: list[CaseOutcome], status: CaseStatus, escalated: bool, reopened: bool
) -> None:
    result = decide(None, seen)
    assert (result.status, result.escalated, result.reopened) == (status, escalated, reopened)
    assert result.source is OutcomeSource.TRACE


@pytest.mark.parametrize(
    ("closed", "reopened", "status"),
    [
        (True, False, CaseStatus.RESOLVED),
        (True, True, CaseStatus.UNRESOLVED),
        (False, False, CaseStatus.UNRESOLVED),
        (False, True, CaseStatus.UNRESOLVED),
    ],
)
@pytest.mark.parametrize("seen", [[], [RESOLVED], [ESCALATED], [REOPENED]])
def test_outcome_record_wins_over_the_traces(
    closed: bool, reopened: bool, status: CaseStatus, seen: list[CaseOutcome]
) -> None:
    result = decide(OutcomeRecord(case_id="a", closed=closed, reopened=reopened), seen)
    assert (result.status, result.reopened) == (status, reopened)
    assert result.source is OutcomeSource.RECORD


@pytest.mark.parametrize(("recorded", "expected"), [(None, True), (True, True), (False, False)])
def test_record_without_escalation_field_keeps_what_the_trace_saw(
    recorded: bool | None, expected: bool
) -> None:
    record = OutcomeRecord(case_id="a", closed=True, escalated=recorded)
    result = decide(record, [ESCALATED])
    assert result.escalated is expected
    assert result.status is CaseStatus.RESOLVED  # closed by a person still counts


def test_no_evidence_is_unknown_not_unresolved() -> None:
    result = decide(None, [])
    assert result.status is CaseStatus.UNKNOWN
    assert result.source is None


def test_conflicting_records_are_rejected_and_repeats_are_not() -> None:
    closed = OutcomeRecord(case_id="a", closed=True)
    assert index_records([closed, closed]) == {"a": closed}
    with pytest.raises(OutcomeError, match="'a' has conflicting"):
        index_records([closed, OutcomeRecord(case_id="a", closed=False)])


def test_record_needs_a_case_id() -> None:
    with pytest.raises(ValidationError):
        OutcomeRecord(case_id="", closed=True)
