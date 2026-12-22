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

import csv
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import IO, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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


# --- CSV ---------------------------------------------------------------------------

CSV_COLUMNS: Final = ("case_id", "closed", "reopened", "escalated")
"""Columns of an outcomes CSV. Only ``case_id`` and ``closed`` are required."""

_TRUE: Final = frozenset({"true", "yes", "y", "1"})
_FALSE: Final = frozenset({"false", "no", "n", "0"})


def read_outcomes_csv(source: str | Path | IO[str]) -> list[OutcomeRecord]:
    """Read outcome records from a CSV file with a header row.

    Columns are ``case_id``, ``closed``, ``reopened`` and ``escalated``, in any
    order; other columns are ignored, so a ticketing export can be used as is.
    Booleans are ``true``/``false``, ``yes``/``no`` or ``1``/``0``, in any case.
    An empty ``reopened`` means false; an empty ``escalated`` means the system
    does not track it, so the traces decide. Blank lines are skipped.
    """
    where = "<stream>" if not isinstance(source, str | Path) else str(source)
    try:
        with _open_read(source) as stream:
            reader = csv.DictReader(stream)
            header = [name.strip() for name in reader.fieldnames or ()]
            missing = [name for name in ("case_id", "closed") if name not in header]
            if missing:
                raise OutcomeError(f"{where}: missing column(s) {', '.join(missing)}")
            reader.fieldnames = header
            return [
                _record(row, f"{where}: line {reader.line_num}")
                for row in reader
                if any((value or "").strip() for value in row.values() if isinstance(value, str))
            ]
    except OSError as exc:
        raise OutcomeError(f"cannot read outcomes file {where}: {exc}") from exc


def write_outcomes_csv(records: Iterable[OutcomeRecord], target: str | Path | IO[str]) -> None:
    """Write records in the format :func:`read_outcomes_csv` reads."""

    def cell(value: bool | None) -> str:
        return "" if value is None else str(value).lower()

    with _open_write(target) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for record in records:
            writer.writerow(
                (record.case_id, cell(record.closed), cell(record.reopened), cell(record.escalated))
            )


def _record(row: dict[str, str | None], where: str) -> OutcomeRecord:
    def flag(name: str, *, required: bool = False) -> bool | None:
        text = (row.get(name) or "").strip().lower()
        if not text:
            if required:
                raise OutcomeError(f"{where}: {name} is empty")
            return None
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise OutcomeError(f"{where}: {name} must be true or false, got {text!r}")

    try:
        return OutcomeRecord(
            case_id=(row.get("case_id") or "").strip(),
            closed=bool(flag("closed", required=True)),
            reopened=bool(flag("reopened")),
            escalated=flag("escalated"),
        )
    except ValidationError as exc:
        raise OutcomeError(f"{where}: {exc.errors()[0]['msg']}") from exc


@contextmanager
def _open_read(source: str | Path | IO[str]) -> Iterator[IO[str]]:
    if isinstance(source, str | Path):
        with Path(source).open(encoding="utf-8-sig", newline="") as stream:
            yield stream
    else:
        yield source


@contextmanager
def _open_write(target: str | Path | IO[str]) -> Iterator[IO[str]]:
    if isinstance(target, str | Path):
        with Path(target).open("w", encoding="utf-8", newline="") as stream:
            yield stream
    else:
        yield target


__all__ = [
    "CSV_COLUMNS",
    "CaseResult",
    "CaseStatus",
    "OutcomeError",
    "OutcomeRecord",
    "OutcomeSource",
    "decide",
    "index_records",
    "read_outcomes_csv",
    "write_outcomes_csv",
]
