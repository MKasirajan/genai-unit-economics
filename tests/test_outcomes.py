from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from genai_unit_economics.extensions import CaseOutcome
from genai_unit_economics.outcomes import (
    CaseStatus,
    OutcomeError,
    OutcomeRecord,
    OutcomeSource,
    decide,
    index_records,
    read_outcomes_csv,
    write_outcomes_csv,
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


# --- CSV ---------------------------------------------------------------------------


def test_read_outcomes_csv_accepts_ticket_exports(tmp_path: Path) -> None:
    source = tmp_path / "tickets.csv"
    source.write_text(
        "\ufeffpriority, case_id ,closed,reopened,escalated\n"
        "high,T-1,TRUE,no,yes\n"
        "low,T-2,0,,\n"
        ",,,,\n"
        "\n"
        "low,T-3,Yes,1,N\n",
        encoding="utf-8",
    )
    assert read_outcomes_csv(source) == [
        OutcomeRecord(case_id="T-1", closed=True, reopened=False, escalated=True),
        OutcomeRecord(case_id="T-2", closed=False, reopened=False, escalated=None),
        OutcomeRecord(case_id="T-3", closed=True, reopened=True, escalated=False),
    ]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("case_id,reopened\nT-1,true\n", "missing column(s) closed"),
        ("closed\ntrue\n", "missing column(s) case_id"),
        ("case_id,closed\nT-1,\n", "line 2: closed is empty"),
        ("case_id,closed,escalated\nT-1,true,maybe\n", "escalated must be true or false"),
        ("case_id,closed\n,true\n", "line 2: "),
    ],
)
def test_read_outcomes_csv_rejects_bad_rows(text: str, message: str) -> None:
    with pytest.raises(OutcomeError, match=re.escape(message)):
        read_outcomes_csv(io.StringIO(text))


def test_read_outcomes_csv_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(OutcomeError, match="cannot read outcomes file"):
        read_outcomes_csv(tmp_path / "missing.csv")


case_ids = st.text(
    alphabet=st.characters(exclude_categories=["Cs"], exclude_characters="\r\n"),
    min_size=1,
).filter(lambda s: s.strip() == s)
records = st.builds(
    OutcomeRecord,
    case_id=case_ids,
    closed=st.booleans(),
    reopened=st.booleans(),
    escalated=st.none() | st.booleans(),
)


@given(st.lists(records, max_size=20))
def test_outcomes_csv_round_trips(original: list[OutcomeRecord]) -> None:
    buffer = io.StringIO()
    write_outcomes_csv(original, buffer)
    buffer.seek(0)
    assert read_outcomes_csv(buffer) == original
