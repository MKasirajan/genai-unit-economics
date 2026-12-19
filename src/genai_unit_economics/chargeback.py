"""FOCUS-aligned chargeback rows: who owes what for model calls, per period.

:func:`chargeback` takes every billed model call from the cost roll-up
(:mod:`genai_unit_economics.rollup`), decides which team, product and budget
owner it belongs to (:class:`OwnershipMap`), and adds the calls up into one
row per period, owner, provider, model and currency. :func:`write_csv` and
:func:`write_jsonl` write the rows with column names taken from the FinOps
FOCUS specification; ``docs/conventions.md`` lists the release checked and how
each column is filled.

The rows are *aligned with* FOCUS, not a conformant FOCUS dataset. The
telemetry knows what each call cost at the prices in the pricing file, but not
the invoice, discounts or commitments behind it, so several mandatory FOCUS
columns are filled with the same number or with a value the caller supplies.

Three rules keep the rows honest:

* **They add up to the roll-up.** Superseded calls are skipped, exactly as in
  :func:`~genai_unit_economics.rollup.roll_up`, so the rows of a currency sum
  to the export's total in that currency.
* **Nothing is dropped silently.** Calls with no owner go to an
  ``unallocated`` owner rather than disappearing; calls with no price are
  reported in :attr:`Chargeback.unpriced` instead of as zero-cost rows.
* **The period is the call's start time, in UTC.**
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import IO, Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

from genai_unit_economics.pricing import PriceBook
from genai_unit_economics.rollup import CostRollup, SpanKey, roll_up
from genai_unit_economics.spans import AgentSpan, GenAISpan, ModelCallSpan

FOCUS_VERSION: Final = "1.4"
"""The FOCUS release whose column list was checked. See ``docs/conventions.md``."""

UNALLOCATED: Final = "unallocated"
UNKNOWN: Final = "unknown"


class OwnershipError(ValueError):
    """An ownership file could not be read."""


class Granularity(StrEnum):
    """Length of a charge period."""

    DAY = "day"
    MONTH = "month"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Ownership -------------------------------------------------------------------


class Owner(_Frozen):
    """Who pays for a call."""

    team: str = Field(min_length=1)
    product: str = Field(min_length=1)
    budget_owner: str = Field(min_length=1)


UNALLOCATED_OWNER: Final = Owner(team=UNALLOCATED, product=UNALLOCATED, budget_owner=UNALLOCATED)


class OwnershipRule(_Frozen):
    """Match a call by service and agent. A condition left out matches anything."""

    service_name: str | None = None
    """The ``service.name`` resource attribute of the call's span."""
    agent_name: str | None = None
    """``gen_ai.agent.name`` of the nearest agent span above the call."""
    owner: Owner

    def matches(self, service_name: str | None, agent_name: str | None) -> bool:
        return (self.service_name is None or self.service_name == service_name) and (
            self.agent_name is None or self.agent_name == agent_name
        )


class OwnershipMap:
    """Ordered rules; the first one that matches a call decides its owner.

    Put specific rules (service and agent) before broad ones (service only),
    and a rule with no conditions last if you want a catch-all.
    """

    def __init__(self, rules: Iterable[OwnershipRule] = ()) -> None:
        self.rules: tuple[OwnershipRule, ...] = tuple(rules)

    def owner_of(self, service_name: str | None, agent_name: str | None) -> Owner:
        """The first matching owner, or the ``unallocated`` owner."""
        for rule in self.rules:
            if rule.matches(service_name, agent_name):
                return rule.owner
        return UNALLOCATED_OWNER

    @classmethod
    def from_yaml(cls, path: str | Path) -> OwnershipMap:
        """Load an ownership file. See ``examples/ownership.yaml``."""
        try:
            document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise OwnershipError(f"cannot read ownership file {path}: {exc}") from exc
        return cls.from_yaml_document(document, where=str(path))

    @classmethod
    def from_yaml_document(cls, document: object, *, where: str = "<document>") -> OwnershipMap:
        if not isinstance(document, Mapping) or not isinstance(document.get("owners"), list):
            raise OwnershipError(f"{where}: expected a mapping with an 'owners' list")
        rules: list[OwnershipRule] = []
        for index, entry in enumerate(document["owners"]):
            if not isinstance(entry, Mapping):
                raise OwnershipError(f"{where}: owners[{index}] must be a mapping")
            match = entry.get("match") or {}
            if not isinstance(match, Mapping):
                raise OwnershipError(f"{where}: owners[{index}].match must be a mapping")
            owner = {key: value for key, value in entry.items() if key != "match"}
            try:
                rules.append(OwnershipRule(**match, owner=Owner(**owner)))
            except (TypeError, ValidationError) as exc:
                raise OwnershipError(f"{where}: owners[{index}]: {exc}") from exc
        return cls(rules)


# --- Rows ------------------------------------------------------------------------


class ChargebackRow(_Frozen):
    """Billed model calls of one owner, provider, model and currency in one period."""

    charge_period_start: datetime
    charge_period_end: datetime
    """Exclusive, as in FOCUS."""
    billing_period_start: datetime
    billing_period_end: datetime
    """Exclusive. Billing periods are calendar months."""
    owner: Owner
    provider: str | None
    model: str | None
    currency: str
    cost: Decimal
    tokens: NonNegativeInt
    """Input plus output tokens of the calls, each counted once."""
    billed_calls: NonNegativeInt

    def to_focus(self, account: BillingAccount) -> dict[str, Any]:
        """The row as FOCUS column IDs (plus ``x_`` custom columns), in a fixed order."""
        provider = self.provider or UNKNOWN
        model = self.model or UNKNOWN
        values: dict[str, Any] = {
            "BilledCost": self.cost,
            "EffectiveCost": self.cost,
            "ListCost": self.cost,
            "ContractedCost": self.cost,
            "BillingCurrency": self.currency,
            "BillingAccountId": account.id,
            "BillingAccountName": account.name,
            "BillingPeriodStart": self.billing_period_start,
            "BillingPeriodEnd": self.billing_period_end,
            "ChargePeriodStart": self.charge_period_start,
            "ChargePeriodEnd": self.charge_period_end,
            "ChargeCategory": "Usage",
            "ChargeClass": None,
            "ChargeDescription": f"{model} model calls via {provider}",
            "ChargeFrequency": "Usage-Based",
            "ConsumedQuantity": self.tokens,
            "ConsumedUnit": "Tokens",
            "PricingQuantity": None,
            "PricingUnit": None,
            "ServiceProviderName": provider,
            "HostProviderName": None,
            "InvoiceIssuerName": provider,
            "ServiceCategory": "AI and Machine Learning",
            "ServiceName": model,
            "Tags": {
                "team": self.owner.team,
                "product": self.owner.product,
                "budget_owner": self.owner.budget_owner,
            },
            "x_Team": self.owner.team,
            "x_Product": self.owner.product,
            "x_BudgetOwner": self.owner.budget_owner,
            "x_BilledCalls": self.billed_calls,
        }
        return values


FOCUS_COLUMNS: Final = (
    "BilledCost",
    "EffectiveCost",
    "ListCost",
    "ContractedCost",
    "BillingCurrency",
    "BillingAccountId",
    "BillingAccountName",
    "BillingPeriodStart",
    "BillingPeriodEnd",
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "ChargeCategory",
    "ChargeClass",
    "ChargeDescription",
    "ChargeFrequency",
    "ConsumedQuantity",
    "ConsumedUnit",
    "PricingQuantity",
    "PricingUnit",
    "ServiceProviderName",
    "HostProviderName",
    "InvoiceIssuerName",
    "ServiceCategory",
    "ServiceName",
    "Tags",
    "x_Team",
    "x_Product",
    "x_BudgetOwner",
    "x_BilledCalls",
)
"""Output columns, in order. Names starting with ``x_`` are this project's own."""


class BillingAccount(_Frozen):
    """Fills FOCUS's mandatory billing-account columns, which telemetry cannot know."""

    id: str = Field(default=UNKNOWN, min_length=1)
    name: str = Field(default=UNKNOWN, min_length=1)


class UnpricedUsage(_Frozen):
    """Calls that could not be priced, grouped like a row. They have no cost to charge."""

    charge_period_start: datetime
    charge_period_end: datetime
    owner: Owner
    provider: str | None
    model: str | None
    tokens: NonNegativeInt
    calls: NonNegativeInt


class Chargeback(_Frozen):
    """The result of :func:`chargeback`."""

    granularity: Granularity
    rows: tuple[ChargebackRow, ...]
    """Sorted by period, owner, provider, model and currency."""
    unpriced: tuple[UnpricedUsage, ...] = ()
    """Usage with no price. If not empty, the rows understate the spend."""
    calls_without_cost: NonNegativeInt = 0
    """Calls that reported no tokens and had no price (for example a rate-limited
    attempt). They cost nothing, so they are in no row."""

    def totals(self) -> dict[str, Decimal]:
        """Sum of the rows per currency. Equals the roll-up's total per currency."""
        totals: dict[str, Decimal] = {}
        for row in self.rows:
            totals[row.currency] = totals.get(row.currency, Decimal(0)) + row.cost
        return totals


def chargeback(
    spans: Iterable[GenAISpan],
    book: PriceBook,
    ownership: OwnershipMap | None = None,
    *,
    granularity: Granularity | str = Granularity.MONTH,
    rollup: CostRollup | None = None,
) -> Chargeback:
    """Group the billed model calls in ``spans`` into chargeback rows.

    Pass ``rollup`` if you already have the roll-up of the same spans and book,
    to avoid pricing them twice.
    """
    granularity = Granularity(granularity)
    spans = list(spans)
    ownership = ownership or OwnershipMap()
    rollup = rollup if rollup is not None else roll_up(spans, book)
    by_key: dict[SpanKey, GenAISpan] = {}
    for span in spans:
        by_key.setdefault((span.trace_id, span.span_id), span)  # first wins, as in roll_up

    groups: dict[_GroupKey, _Group] = {}
    unpriced: dict[_GroupKey, _Group] = {}
    without_cost = 0
    agent_of: dict[SpanKey, str | None] = {}
    for cost in rollup.spans:  # parents before children
        key = (cost.trace_id, cost.span_id)
        span = by_key[key]
        parent = agent_of.get((cost.trace_id, cost.parent_span_id or ""))
        agent_of[key] = span.agent_name if isinstance(span, AgentSpan) else parent
        call = cost.call
        if not isinstance(span, ModelCallSpan) or call is None or cost.superseded:
            continue
        period = _period(span.start_time_unix_nano, granularity)
        owner = ownership.owner_of(span.service_name, agent_of[key])
        if call.amount is None:
            group_key = _GroupKey(period, owner, call.provider, call.model, "")
            unpriced.setdefault(group_key, _Group()).add(Decimal(0), call.tokens.total)
        elif call.currency is None:
            without_cost += 1  # priced at zero because it reported no tokens
        else:
            group_key = _GroupKey(period, owner, call.provider, call.model, call.currency)
            groups.setdefault(group_key, _Group()).add(call.amount, call.tokens.total)

    rows = [
        ChargebackRow(
            charge_period_start=k.period[0],
            charge_period_end=k.period[1],
            billing_period_start=_month(k.period[0])[0],
            billing_period_end=_month(k.period[0])[1],
            owner=k.owner,
            provider=k.provider,
            model=k.model,
            currency=k.currency,
            cost=g.cost,
            tokens=g.tokens,
            billed_calls=g.calls,
        )
        for k, g in sorted(groups.items(), key=lambda item: item[0].sort_key)
    ]
    return Chargeback(
        granularity=granularity,
        rows=tuple(rows),
        unpriced=tuple(
            UnpricedUsage(
                charge_period_start=k.period[0],
                charge_period_end=k.period[1],
                owner=k.owner,
                provider=k.provider,
                model=k.model,
                tokens=g.tokens,
                calls=g.calls,
            )
            for k, g in sorted(unpriced.items(), key=lambda item: item[0].sort_key)
        ),
        calls_without_cost=without_cost,
    )


# --- Writers ---------------------------------------------------------------------


def write_csv(
    result: Chargeback, target: str | Path | IO[str], account: BillingAccount | None = None
) -> None:
    """Write the rows as CSV with a header. Empty cells are nulls; Tags is a JSON object."""
    account = account or BillingAccount()
    with _open(target) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FOCUS_COLUMNS)
        for row in result.rows:
            writer.writerow(_csv_cell(value) for value in row.to_focus(account).values())


def write_jsonl(
    result: Chargeback, target: str | Path | IO[str], account: BillingAccount | None = None
) -> None:
    """Write one JSON object per row. Decimals are strings so no precision is lost."""
    account = account or BillingAccount()
    with _open(target) as stream:
        for row in result.rows:
            record = {key: _json_value(value) for key, value in row.to_focus(account).items()}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")


# --- Internals -------------------------------------------------------------------

_Period = tuple[datetime, datetime]


@dataclass(frozen=True)
class _GroupKey:
    period: _Period
    owner: Owner
    provider: str | None
    model: str | None
    currency: str

    @property
    def sort_key(self) -> tuple[datetime, str, str, str, str, str, str]:
        owner = self.owner
        return (
            self.period[0],
            owner.team,
            owner.product,
            owner.budget_owner,
            self.provider or "",
            self.model or "",
            self.currency,
        )


@dataclass
class _Group:
    cost: Decimal = Decimal(0)
    tokens: int = 0
    calls: int = 0

    def add(self, cost: Decimal, tokens: int) -> None:
        self.cost += cost
        self.tokens += tokens
        self.calls += 1


def _period(unix_nano: int, granularity: Granularity) -> _Period:
    moment = datetime.fromtimestamp(unix_nano // 1_000_000_000, tz=UTC)
    if granularity is Granularity.MONTH:
        return _month(moment)
    start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1)


def _month(moment: datetime) -> _Period:
    start = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = (
        start.replace(year=start.year + 1, month=1)
        if start.month == 12
        else start.replace(month=start.month + 1)
    )
    return start, end


def _format_datetime(value: datetime) -> str:
    """FOCUS date/time format: ISO 8601 extended, UTC, ``YYYY-MM-DDTHH:mm:ssZ``."""
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_decimal(value: Decimal) -> str:
    """Plain notation, never ``1E-7``, with trailing zeros removed."""
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return _format_decimal(value)
    if isinstance(value, datetime):
        return _format_datetime(value)
    return value


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(_json_value(value))


@contextmanager
def _open(target: str | Path | IO[str]) -> Iterator[IO[str]]:
    """Open a path for writing, or use a stream the caller already opened."""
    if isinstance(target, str | Path):
        with Path(target).open("w", encoding="utf-8", newline="") as stream:
            yield stream
    else:
        yield target


__all__ = [
    "FOCUS_COLUMNS",
    "FOCUS_VERSION",
    "UNALLOCATED_OWNER",
    "BillingAccount",
    "Chargeback",
    "ChargebackRow",
    "Granularity",
    "Owner",
    "OwnershipError",
    "OwnershipMap",
    "OwnershipRule",
    "UnpricedUsage",
    "chargeback",
    "write_csv",
    "write_jsonl",
]
