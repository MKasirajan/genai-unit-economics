from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from genai_unit_economics import conventions as c
from genai_unit_economics.chargeback import (
    FOCUS_COLUMNS,
    UNALLOCATED_OWNER,
    BillingAccount,
    Chargeback,
    Granularity,
    Owner,
    OwnershipError,
    OwnershipMap,
    OwnershipRule,
    chargeback,
    write_csv,
    write_jsonl,
)
from genai_unit_economics.otlp import parse_otlp_json
from genai_unit_economics.pricing import ModelPrice, PriceBook
from genai_unit_economics.rollup import roll_up
from genai_unit_economics.spans import AgentSpan, GenAISpan, ModelCallSpan, TokenUsage
from genai_unit_economics.synth import OutcomeMix, SynthConfig, generate

EXAMPLES = Path(__file__).parent.parent / "examples"

# An input token costs 10, an output token 20.
BOOK = PriceBook(
    [
        ModelPrice(model="m", input=Decimal(10), output=Decimal(20)),
        ModelPrice(model="euro", currency="EUR", input=Decimal(1), output=Decimal(2)),
    ]
)

SUPPORT = Owner(team="support", product="assistant", budget_owner="support-lead")
PAYMENTS = Owner(team="payments", product="refunds", budget_owner="payments-lead")
OWNERSHIP = OwnershipMap(
    [
        OwnershipRule(service_name="svc", agent_name="billing", owner=PAYMENTS),
        OwnershipRule(service_name="svc", owner=SUPPORT),
    ]
)

DEC_1 = 1_796_083_200_000_000_000  # 2026-12-01T00:00:00Z
DAY_NS = 86_400 * 1_000_000_000


def _agent(n: int, parent: int | None = None, *, name: str, trace: int = 1) -> AgentSpan:
    return AgentSpan(
        trace_id=f"{trace:032x}",
        span_id=f"{n:016x}",
        parent_span_id=None if parent is None else f"{parent:016x}",
        name=f"invoke_agent {name}",
        operation_name="invoke_agent",
        agent_name=name,
        service_name="svc",
        start_time_unix_nano=DEC_1,
        end_time_unix_nano=DEC_1 + 1,
    )


def _call(
    n: int,
    parent: int | None = None,
    *,
    trace: int = 1,
    start: int = DEC_1,
    model: str = "m",
    provider: str | None = "p",
    service: str | None = "svc",
    input_tokens: int = 1,
    output_tokens: int = 0,
    reported: float | None = None,
) -> ModelCallSpan:
    return ModelCallSpan(
        trace_id=f"{trace:032x}",
        span_id=f"{n:016x}",
        parent_span_id=None if parent is None else f"{parent:016x}",
        name=f"chat {model}",
        operation_name="chat",
        provider_name=provider,
        request_model=model,
        service_name=service,
        start_time_unix_nano=start,
        end_time_unix_nano=start + 1,
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        proposed_cost_attributes=(
            {}
            if reported is None
            else {c.PROPOSED_USAGE_COST_AMOUNT: reported, c.PROPOSED_USAGE_COST_CURRENCY: "USD"}
        ),
    )


# --- Ownership -------------------------------------------------------------------


def test_nearest_agent_decides_and_first_rule_wins() -> None:
    result = chargeback(
        [
            _agent(1, name="support"),
            _call(2, 1, input_tokens=3),
            _agent(3, 1, name="billing"),
            _call(4, 3, input_tokens=5),
        ],
        BOOK,
        OWNERSHIP,
    )
    costs = {row.owner: row.cost for row in result.rows}
    assert costs == {SUPPORT: Decimal(30), PAYMENTS: Decimal(50)}


def test_calls_with_no_owner_are_charged_to_unallocated() -> None:
    result = chargeback([_call(1, service="other"), _call(2, trace=2)], BOOK, OWNERSHIP)
    assert [row.owner for row in result.rows] == [SUPPORT, UNALLOCATED_OWNER]
    assert chargeback([_call(1)], BOOK).rows[0].owner == UNALLOCATED_OWNER


def test_ownership_yaml_example_loads() -> None:
    ownership = OwnershipMap.from_yaml(EXAMPLES / "ownership.yaml")
    assert ownership.owner_of("demo-support-assistant", "billing-agent").team == "payments"
    assert ownership.owner_of("demo-support-assistant", "support-agent").team == (
        "customer-support"
    )
    assert ownership.owner_of("another-service", None) == UNALLOCATED_OWNER


_OWNER = {"team": "t", "product": "p", "budget_owner": "b"}


@pytest.mark.parametrize(
    "document",
    [
        None,
        {"owners": "x"},
        {"owners": ["x"]},
        {"owners": [{"match": "svc", **_OWNER}]},
        {
            "owners": [
                {"match": {"colour": "red"}, "team": "t", "product": "p", "budget_owner": "b"}
            ]
        },
        {"owners": [{"team": "t", "product": "p"}]},
        {"owners": [{"team": "", "product": "p", "budget_owner": "b"}]},
    ],
)
def test_bad_ownership_documents_are_rejected(document: object) -> None:
    with pytest.raises(OwnershipError):
        OwnershipMap.from_yaml_document(document)


def test_missing_ownership_file_is_an_ownership_error(tmp_path: Path) -> None:
    with pytest.raises(OwnershipError):
        OwnershipMap.from_yaml(tmp_path / "missing.yaml")


# --- Grouping --------------------------------------------------------------------


def test_rows_split_by_period_model_and_currency() -> None:
    result = chargeback(
        [
            _call(1, trace=1, start=DEC_1),
            _call(1, trace=2, start=DEC_1 + 2 * DAY_NS),
            _call(1, trace=3, start=DEC_1 + 31 * DAY_NS),  # 2027-01-01
            _call(1, trace=4, model="euro", input_tokens=7),
        ],
        BOOK,
        OWNERSHIP,
    )
    summary = [
        (row.charge_period_start.date().isoformat(), row.model, row.currency, row.cost)
        for row in result.rows
    ]
    assert summary == [
        ("2026-12-01", "euro", "EUR", Decimal(7)),
        ("2026-12-01", "m", "USD", Decimal(20)),
        ("2027-01-01", "m", "USD", Decimal(10)),
    ]
    december = result.rows[1]
    assert december.billed_calls == 2
    assert december.charge_period_end == datetime(2027, 1, 1, tzinfo=UTC)
    assert december.billing_period_end == datetime(2027, 1, 1, tzinfo=UTC)
    assert result.totals() == {"USD": Decimal(30), "EUR": Decimal(7)}


def test_daily_periods_sit_inside_monthly_billing_periods() -> None:
    result = chargeback(
        [_call(1, trace=1), _call(1, trace=2, start=DEC_1 + 2 * DAY_NS + 5)],
        BOOK,
        OWNERSHIP,
        granularity="day",
    )
    assert result.granularity is Granularity.DAY
    starts = [row.charge_period_start.day for row in result.rows]
    ends = [row.charge_period_end.day for row in result.rows]
    assert (starts, ends) == ([1, 3], [2, 4])
    assert {row.billing_period_start for row in result.rows} == {datetime(2026, 12, 1, tzinfo=UTC)}


def test_superseded_calls_are_not_charged_twice() -> None:
    # An SDK span around a gateway span, both reporting the same request.
    spans = [_call(1, input_tokens=4), _call(2, 1, input_tokens=4)]
    result = chargeback(spans, BOOK, OWNERSHIP)
    assert [(row.cost, row.billed_calls, row.tokens) for row in result.rows] == [
        (Decimal(40), 1, 4)
    ]


def test_unpriced_and_costless_calls_are_kept_out_of_the_rows() -> None:
    result = chargeback(
        [
            _call(1, trace=1, model="no-price", input_tokens=9),
            _call(1, trace=2, model="no-price", input_tokens=0),
            _call(1, trace=3),
        ],
        BOOK,
        OWNERSHIP,
    )
    assert [row.model for row in result.rows] == ["m"]
    assert [(u.model, u.tokens, u.calls) for u in result.unpriced] == [("no-price", 9, 1)]
    assert result.calls_without_cost == 1


def test_provider_reported_cost_is_charged_as_reported() -> None:
    result = chargeback([_call(1, reported=0.25, input_tokens=100)], BOOK, OWNERSHIP)
    assert result.rows[0].cost == Decimal("0.25")


def test_a_given_rollup_is_reused() -> None:
    spans = [_call(1, input_tokens=2)]
    rollup = roll_up(spans, BOOK)
    assert chargeback(spans, PriceBook(), OWNERSHIP, rollup=rollup).rows[0].cost == 20


def test_no_spans() -> None:
    result = chargeback([], BOOK)
    assert result == Chargeback(granularity=Granularity.MONTH, rows=())
    assert result.totals() == {}


# --- Writers ---------------------------------------------------------------------


def _demo() -> Chargeback:
    return chargeback(
        [_agent(1, name="billing"), _call(2, 1, input_tokens=1, output_tokens=2)],
        PriceBook([ModelPrice(model="m", input=Decimal("1E-7"), output=Decimal("0.0000005"))]),
        OWNERSHIP,
    )


def test_focus_columns_are_in_a_fixed_order_and_custom_ones_are_prefixed() -> None:
    row = _demo().rows[0].to_focus(BillingAccount())
    assert tuple(row) == FOCUS_COLUMNS
    assert all(name[0].isupper() or name.startswith("x_") for name in FOCUS_COLUMNS)
    assert row["ServiceCategory"] == "AI and Machine Learning"
    assert row["ChargeCategory"] == "Usage"
    assert row["Tags"] == {
        "team": "payments",
        "product": "refunds",
        "budget_owner": "payments-lead",
    }


def test_csv_output() -> None:
    stream = io.StringIO()
    write_csv(_demo(), stream, BillingAccount(id="acct-1", name="Demo account"))
    rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert len(rows) == 1
    row = rows[0]
    assert tuple(row) == FOCUS_COLUMNS
    assert row["BilledCost"] == "0.0000011"  # plain notation, never 1.1E-6
    assert row["ChargePeriodStart"] == "2026-12-01T00:00:00Z"
    assert row["ChargePeriodEnd"] == "2027-01-01T00:00:00Z"
    assert row["ChargeClass"] == ""
    assert row["BillingAccountId"] == "acct-1"
    assert row["ConsumedQuantity"] == "3"
    assert json.loads(row["Tags"])["team"] == "payments"


def test_jsonl_output(tmp_path: Path) -> None:
    path = tmp_path / "chargeback.jsonl"
    write_jsonl(_demo(), path)
    (record,) = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert list(record) == list(FOCUS_COLUMNS)
    assert record["EffectiveCost"] == "0.0000011"
    assert record["ChargeClass"] is None
    assert record["ConsumedQuantity"] == 3
    assert record["Tags"]["budget_owner"] == "payments-lead"
    assert record["BillingAccountName"] == "unknown"


def test_csv_to_a_path_writes_only_a_header_when_there_are_no_rows(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    write_csv(chargeback([], BOOK), path)
    assert path.read_text(encoding="utf-8") == ",".join(FOCUS_COLUMNS) + "\n"


# --- Against the synthetic generator ----------------------------------------------


def _synthetic(seed: int, cases: int, interval_ms: int) -> list[GenAISpan]:
    config = SynthConfig(
        seed=seed,
        cases=cases,
        case_interval_ms=interval_ms,
        outcomes=OutcomeMix(resolved=1, escalated=1, reopened=1),
    )
    return parse_otlp_json(generate(config).document)


@settings(deadline=None, max_examples=25)
@given(
    seed=st.integers(0, 10_000),
    cases=st.integers(1, 12),
    interval_ms=st.sampled_from([60_000, 3_600_000 * 7, 86_400_000 * 9]),
    granularity=st.sampled_from(list(Granularity)),
    split_billing_agent=st.booleans(),
)
def test_rows_reconcile_with_the_rollup(
    seed: int, cases: int, interval_ms: int, granularity: Granularity, split_billing_agent: bool
) -> None:
    spans = _synthetic(seed, cases, interval_ms)
    book = PriceBook.from_yaml(EXAMPLES / "pricing.yaml")
    rules = [OwnershipRule(service_name="demo-support-assistant", owner=SUPPORT)]
    if split_billing_agent:
        rules.insert(0, OwnershipRule(agent_name="billing-agent", owner=PAYMENTS))
    rollup = roll_up(spans, book)

    result = chargeback(spans, book, OwnershipMap(rules), granularity=granularity)

    # Every billed call is in exactly one row, so the rows add up to the roll-up.
    assert result.totals() == dict(rollup.total.by_currency)
    billed = [s for s in rollup.spans if s.call is not None and not s.superseded]
    priced = [s for s in billed if s.call is not None and s.call.currency is not None]
    assert sum(row.billed_calls for row in result.rows) == len(priced)
    assert sum(row.tokens for row in result.rows) == sum(
        s.call.tokens.total for s in priced if s.call is not None
    )
    assert result.calls_without_cost == len(billed) - len(priced)
    assert result.unpriced == ()
    assert all(row.owner != UNALLOCATED_OWNER for row in result.rows)
    assert (PAYMENTS in {row.owner for row in result.rows}) <= split_billing_agent
    # Each row's call falls inside its charge period, which sits inside its billing period.
    for row in result.rows:
        assert row.billing_period_start <= row.charge_period_start
        assert row.charge_period_end <= row.billing_period_end
