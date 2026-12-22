from __future__ import annotations

import re
from decimal import Decimal

import pytest

from genai_unit_economics.chargeback import Owner as ChargeOwner
from genai_unit_economics.chargeback import OwnershipMap, OwnershipRule, chargeback
from genai_unit_economics.metrics import UnitEconomics, analyse
from genai_unit_economics.otlp import parse_otlp_json
from genai_unit_economics.outcomes import CaseStatus
from genai_unit_economics.pricing import ModelPrice, PriceBook
from genai_unit_economics.report import LOWER_BOUND_MARK, ReportSource, render_report
from genai_unit_economics.synth import (
    JUDGE_MODEL,
    PROVIDER,
    REASONING_MODEL,
    WORK_MODEL,
    SynthConfig,
    generate,
    ticket_records,
)

PER_M = Decimal(1_000_000)


def price(model: str, currency: str = "USD") -> ModelPrice:
    return ModelPrice(
        model=model,
        provider=PROVIDER,
        currency=currency,
        input=Decimal(3) / PER_M,
        output=Decimal(15) / PER_M,
        cache_read=Decimal("0.3") / PER_M,
    )


FULL_BOOK = PriceBook(price(m) for m in (WORK_MODEL, REASONING_MODEL, JUDGE_MODEL))


def economics(book: PriceBook = FULL_BOOK, *, seed: int = 1, records: bool = True) -> UnitEconomics:
    trace = generate(SynthConfig(seed=seed, cases=15))
    outcomes = ticket_records(trace) if records else []
    return analyse(parse_otlp_json(trace.document), book, outcomes)


def table_rows(report: str, heading: str) -> dict[str, list[str]]:
    """First column -> remaining cells, for the table under ``heading``."""
    section = report.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, list[str]] = {}
    table = [line for line in section.splitlines() if line.startswith("| ")]
    for line in table[2:]:  # skip the header and the rule
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        rows[cells[0]] = cells[1:]
    return rows


def money(text: str) -> Decimal:
    match = re.fullmatch(r"(?:≥ )?USD ([\d,]+\.\d+)", text)
    assert match, text
    return Decimal(match.group(1).replace(",", ""))


def test_headline_and_outcome_figures_match_the_result() -> None:
    result = economics()
    report = render_report(result)
    headline = table_rows(report, "Headline")
    per_case = result.cost_per_resolved_case
    assert per_case is not None
    assert money(headline["Cost per resolved case"][0]) == per_case.quantize(Decimal("0.0001"))
    resolved = result.count(CaseStatus.RESOLVED)
    assert headline["Cases"] == [f"{len(result.cases)} ({resolved} resolved)"]

    outcomes = table_rows(report, "Outcomes")
    assert outcomes["Resolved"][0] == str(resolved)
    assert outcomes["Unresolved"][0] == str(result.count(CaseStatus.UNRESOLVED))
    assert outcomes["Escalated (any status)"][0] == str(result.escalated_cases)
    # Resolved and unresolved shares add up to the whole when no outcome is unknown.
    shares = [Decimal(outcomes[k][2].rstrip("%")) for k in ("Resolved", "Unresolved")]
    assert abs(sum(shares, Decimal(0)) - 100) <= Decimal("0.1")


def test_leaks_are_listed_with_a_do_not_add_warning() -> None:
    result = economics()
    report = render_report(result)
    leaks = table_rows(report, "Leaks")
    assert money(leaks["Unresolved spend"][0]) == result.unresolved_spend.amount.quantize(
        Decimal("0.0001")
    )
    assert money(leaks["Evaluation overhead"][0]) == result.evaluation.amount.quantize(
        Decimal("0.0001")
    )
    assert "must not be added up" in report
    assert "Total" not in leaks


def test_a_clean_run_has_nothing_to_report() -> None:
    trace = generate(SynthConfig(seed=1, cases=15))
    # With the prefix size given, every work call can be measured for cache misses.
    result = analyse(
        parse_otlp_json(trace.document),
        FULL_BOOK,
        ticket_records(trace),
        cacheable_prompt_tokens=1_200,
    )
    report = render_report(result)
    assert report.split("## Data quality\n\n", 1)[1] == "Nothing to report.\n"
    assert LOWER_BOUND_MARK not in report


def test_unmeasured_cache_calls_are_reported() -> None:
    result = economics()
    assert result.cache_miss.unmeasured_calls
    assert "The cache-miss premium leaves out" in render_report(result)


def test_unpriced_calls_mark_amounts_as_lower_bounds() -> None:
    result = economics(PriceBook([price(WORK_MODEL)]))
    assert not result.case_spend.complete
    report = render_report(result)
    assert table_rows(report, "Headline")["Spend on cases"][0].startswith(LOWER_BOUND_MARK)
    assert "had no price" in report


def test_several_currencies_are_never_added_up() -> None:
    book = PriceBook(
        [price(WORK_MODEL), price(REASONING_MODEL), price(JUDGE_MODEL, currency="EUR")]
    )
    result = economics(book)
    report = render_report(result)
    spend = table_rows(report, "Headline")["Spend on cases"][0]
    assert spend.startswith("EUR ")
    assert "; USD " in spend
    assert table_rows(report, "Outcomes")["Resolved"][2] == "—"
    assert "several currencies" in report


def test_without_records_escalations_stay_unresolved() -> None:
    with_records = economics(seed=4)
    traces_only = economics(seed=4, records=False)
    assert traces_only.count(CaseStatus.RESOLVED) <= with_records.count(CaseStatus.RESOLVED)
    report = render_report(traces_only)
    assert "| Cost per escalation |" in report


def test_nothing_resolved_gives_n_a() -> None:
    trace = generate(SynthConfig(seed=0, cases=3))
    result = analyse(parse_otlp_json(trace.document), FULL_BOOK, [])
    resolved = result.count(CaseStatus.RESOLVED)
    report = render_report(result)
    value = table_rows(report, "Headline")["Cost per resolved case"][0]
    assert (value == "n/a") is (resolved == 0)


def test_empty_export() -> None:
    report = render_report(analyse([], FULL_BOOK))
    headline = table_rows(report, "Headline")
    assert headline["Cost per resolved case"] == ["n/a"]
    assert headline["Spend on cases"] == ["0"]
    assert table_rows(report, "Outcomes")["Resolved"] == ["0", "0", "—"]


def test_chargeback_section_lists_owners_largest_first() -> None:
    trace = generate(SynthConfig(seed=2, cases=15, subagent_rate=0.8))
    spans = parse_otlp_json(trace.document)
    result = analyse(spans, FULL_BOOK, ticket_records(trace))
    support = ChargeOwner(team="support", product="assistant", budget_owner="support-lead")
    billing = ChargeOwner(team="payments", product="refunds", budget_owner="payments-lead")
    ownership = OwnershipMap(
        [OwnershipRule(agent_name="billing-agent", owner=billing), OwnershipRule(owner=support)]
    )
    charges = chargeback(spans, FULL_BOOK, ownership, rollup=result.rollup)
    rows = table_rows(render_report(result, chargeback=charges), "Chargeback by owner")
    assert list(rows) == ["support", "payments"]
    total = sum(money(cells[2]) for cells in rows.values())
    assert abs(total - charges.totals()["USD"]) <= Decimal("0.0001")


def test_sources_title_and_places() -> None:
    report = render_report(
        economics(),
        sources=[ReportSource(label="Traces", path="t.json", detail="9 spans")],
        title="Demo",
        places=2,
    )
    assert report.startswith("# Demo\n\nTraces: `t.json` (9 spans)\n")
    assert re.search(r"Cost per resolved case \| USD \d+\.\d{2} \|", report)
    with pytest.raises(ValueError, match="places"):
        render_report(economics(), places=-1)


def test_pipes_in_names_do_not_break_tables() -> None:
    trace = generate(SynthConfig(seed=0, cases=2))
    spans = parse_otlp_json(trace.document)
    result = analyse(spans, FULL_BOOK)
    owner = ChargeOwner(team="a|b", product="p", budget_owner="o")
    charges = chargeback(spans, FULL_BOOK, OwnershipMap([OwnershipRule(owner=owner)]))
    assert "| a\\|b | p | o |" in render_report(result, chargeback=charges)
