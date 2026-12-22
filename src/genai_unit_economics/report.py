"""A one-page markdown report of one analysis.

:func:`render_report` turns a :class:`~genai_unit_economics.metrics.UnitEconomics`
result (and, optionally, a :class:`~genai_unit_economics.chargeback.Chargeback`)
into markdown that reads well in a terminal, a pull request or a wiki page.

The report never hides a caveat to make a number look cleaner:

* an amount that leaves out unpriced calls is marked as a lower bound;
* spend in more than one currency is shown per currency, never added up;
* leak metrics overlap, so the report says so and gives no leak total;
* everything the analysis could not account for is listed under *Data quality*.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from genai_unit_economics.chargeback import Chargeback, Owner
from genai_unit_economics.metrics import UnitEconomics
from genai_unit_economics.outcomes import CaseStatus
from genai_unit_economics.rollup import CostTotal

LOWER_BOUND_MARK = "≥ "
"""Put in front of an amount that leaves out unpriced calls."""


class ReportSource(BaseModel):
    """One input file, for the header of the report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    """What the file is, for example ``Traces``."""
    path: str
    detail: str | None = None
    """A short note, for example ``3 models``."""


def render_report(
    result: UnitEconomics,
    *,
    chargeback: Chargeback | None = None,
    sources: Sequence[ReportSource] = (),
    title: str = "GenAI unit economics",
    places: int = 4,
) -> str:
    """Render ``result`` as markdown. ``places`` is the number of decimals in amounts."""
    money = _Money(places)
    lines = [f"# {title}", ""]
    if sources:
        lines += [
            " · ".join(
                f"{s.label}: `{s.path}`" + (f" ({s.detail})" if s.detail else "") for s in sources
            ),
            "",
        ]
    lines += _headline(result, money)
    lines += _outcomes(result, money)
    lines += _leaks(result, money)
    if chargeback is not None:
        lines += _chargeback(chargeback, money)
    lines += _data_quality(result, chargeback)
    return "\n".join(lines).rstrip() + "\n"


# --- Sections ------------------------------------------------------------------------


def _headline(result: UnitEconomics, money: _Money) -> list[str]:
    spend = result.case_spend
    resolved = result.count(CaseStatus.RESOLVED)
    rows = [
        ("Cost per resolved case", money.per(spend, resolved)),
        ("Cost per escalation", money.per(result.escalation_spend, result.escalated_cases)),
        ("Spend on cases", money.total(spend)),
        ("Cases", f"{len(result.cases):,} ({resolved:,} resolved)"),
        ("Model calls on cases", f"{spend.billed_calls:,}"),
    ]
    return [
        "## Headline",
        "",
        *_table(("Metric", "Value"), rows),
        "",
        "Cost per resolved case divides the spend on **every** case, however it ended, by the "
        "cases that were closed and not reopened, whoever closed them.",
        "",
    ]


def _outcomes(result: UnitEconomics, money: _Money) -> list[str]:
    spend = result.case_spend
    rows = []
    for status, label in (
        (CaseStatus.RESOLVED, "Resolved"),
        (CaseStatus.UNRESOLVED, "Unresolved"),
        (CaseStatus.UNKNOWN, "Outcome unknown"),
    ):
        part = CostTotal.sum(c.cost for c in result.cases if c.result.status is status)
        rows.append((label, f"{result.count(status):,}", money.total(part), _share(part, spend)))
    escalated = result.escalation_spend
    rows.append(
        (
            "Escalated (any status)",
            f"{result.escalated_cases:,}",
            money.total(escalated),
            _share(escalated, spend),
        )
    )
    return [
        "## Outcomes",
        "",
        *_table(("Cases", "Count", "Spend", "Share of spend"), rows, right=(1, 2, 3)),
        "",
        "Escalated cases are also counted under their status: resolved if a person closed them.",
        "",
    ]


def _leaks(result: UnitEconomics, money: _Money) -> list[str]:
    spend = result.case_spend
    failed = result.failed_attempts
    cache = result.cache_miss
    rows = [
        ("Unresolved spend", result.unresolved_spend),
        ("Failed calls, retried", failed.retried),
        ("Failed calls, abandoned", failed.abandoned),
        ("Evaluation overhead", result.evaluation),
        ("Cache-miss premium (estimate)", cache.premium),
    ]
    base = CostTotal.sum([spend, result.unattributed])
    lines = [
        "## Leaks",
        "",
        *_table(
            ("Leak", "Spend", "Share of all spend"),
            [(name, money.total(total), _share(total, base)) for name, total in rows],
            right=(1, 2),
        ),
        "",
        "These overlap (a failed judge call on an unresolved case is in three rows), so they "
        "**must not be added up**.",
        "",
    ]
    total_calls = cache.measured_calls + cache.unmeasured_calls
    if total_calls:
        lines.append(
            f"The cache-miss premium covers {cache.measured_calls:,} of {total_calls:,} work "
            f"calls ({cache.missed_tokens:,} prefix tokens not served from cache)."
        )
        lines.append("")
    return lines


def _chargeback(result: Chargeback, money: _Money) -> list[str]:
    by_owner: dict[Owner, dict[str, Decimal]] = {}
    calls: dict[Owner, int] = {}
    for row in result.rows:
        amounts = by_owner.setdefault(row.owner, {})
        amounts[row.currency] = amounts.get(row.currency, Decimal(0)) + row.cost
        calls[row.owner] = calls.get(row.owner, 0) + row.billed_calls
    for usage in result.unpriced:
        by_owner.setdefault(usage.owner, {})
        calls[usage.owner] = calls.get(usage.owner, 0) + usage.calls
    unpriced_owners = {usage.owner for usage in result.unpriced}
    ordered = sorted(by_owner, key=lambda o: (-_sort_amount(by_owner[o]), o.team, o.product))
    rows = [
        (
            owner.team,
            owner.product,
            owner.budget_owner,
            (LOWER_BOUND_MARK if owner in unpriced_owners else "") + money.amounts(by_owner[owner]),
            f"{calls[owner]:,}",
        )
        for owner in ordered
    ]
    return [
        "## Chargeback by owner",
        "",
        *_table(("Team", "Product", "Budget owner", "Spend", "Calls"), rows, right=(3, 4)),
        "",
        f"All model spend in the export, including spend outside any case, over "
        f"{len(result.rows):,} FOCUS-aligned rows ({result.granularity.value} charge periods).",
        "",
    ]


def _data_quality(result: UnitEconomics, chargeback: Chargeback | None) -> list[str]:
    notes: list[str] = []
    total = CostTotal.sum([result.case_spend, result.unattributed])
    if total.unpriced_calls:
        notes.append(
            f"{total.unpriced_calls:,} billed model call(s) had no price, so amounts marked "
            f"`{LOWER_BOUND_MARK.strip()}` are lower bounds. Add the models to the pricing file."
        )
    if len(total.by_currency) > 1:
        notes.append(
            "Spend is in several currencies; ratios and shares are shown per currency or left out."
        )
    if result.unattributed.billed_calls:
        notes.append(
            f"{result.unattributed.billed_calls:,} model call(s) had no `gue.case.id`; their "
            "spend is in no per-case figure."
        )
    unknown = result.count(CaseStatus.UNKNOWN)
    if unknown:
        notes.append(
            f"{unknown:,} case(s) had no outcome on the traces or in the outcome records; "
            "they are neither resolved nor unresolved."
        )
    if result.records_without_traces:
        notes.append(
            f"{len(result.records_without_traces):,} outcome record(s) matched no trace and were "
            f"left out of every count (for example `{result.records_without_traces[0]}`)."
        )
    if result.rollup.usage_gaps:
        notes.append(
            f"{len(result.rollup.usage_gaps):,} agent span(s) reported more tokens than the model "
            "calls below them; those tokens are not priced. Check for uninstrumented calls."
        )
    if result.rollup.duplicate_spans:
        notes.append(f"{result.rollup.duplicate_spans:,} duplicate span(s) were dropped.")
    if result.cache_miss.unmeasured_calls:
        notes.append(
            f"The cache-miss premium leaves out {result.cache_miss.unmeasured_calls:,} work "
            "call(s) with no known prompt prefix or a provider-reported cost."
        )
    if chargeback is not None and chargeback.calls_without_cost:
        notes.append(
            f"{chargeback.calls_without_cost:,} call(s) reported no tokens and no price; "
            "they are in no chargeback row."
        )
    body = [f"- {note}" for note in notes] if notes else ["Nothing to report."]
    return ["## Data quality", "", *body, ""]


# --- Formatting ----------------------------------------------------------------------


class _Money:
    def __init__(self, places: int) -> None:
        if places < 0:
            raise ValueError("places must not be negative")
        self.quantum = Decimal(1).scaleb(-places)

    def amounts(self, by_currency: Mapping[str, Decimal]) -> str:
        if not by_currency:
            return "0"
        return "; ".join(
            f"{currency} {amount.quantize(self.quantum):,}"
            for currency, amount in sorted(by_currency.items())
        )

    def total(self, total: CostTotal) -> str:
        mark = LOWER_BOUND_MARK if total.unpriced_calls else ""
        return mark + self.amounts(total.by_currency)

    def per(self, total: CostTotal, count: int) -> str:
        if not count:
            return "n/a"
        divided = {currency: amount / count for currency, amount in total.by_currency.items()}
        return (LOWER_BOUND_MARK if total.unpriced_calls else "") + self.amounts(divided)


def _share(part: CostTotal, whole: CostTotal) -> str:
    """``part`` as a percentage of ``whole``; a dash when that is not one number."""
    if len(whole.by_currency) != 1:
        return "—"
    ((currency, denominator),) = whole.by_currency.items()
    if set(part.by_currency) - {currency} or not denominator:
        return "—"
    return f"{part.by_currency.get(currency, Decimal(0)) / denominator:.1%}"


def _sort_amount(by_currency: Mapping[str, Decimal]) -> Decimal:
    return sum(by_currency.values(), Decimal(0))


def _table(
    header: Sequence[str], rows: Iterable[Sequence[str]], *, right: Iterable[int] = (1,)
) -> list[str]:
    aligned = set(right)
    rule = ["---:" if i in aligned else "---" for i in range(len(header))]
    return [_row(header), _row(rule), *(_row(row) for row in rows)]


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"


__all__ = ["LOWER_BOUND_MARK", "ReportSource", "render_report"]
