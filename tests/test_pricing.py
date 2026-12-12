from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from genai_unit_economics import conventions as c
from genai_unit_economics.otlp import parse_otlp_json, read_otlp_json
from genai_unit_economics.pricing import (
    CallCost,
    CostSource,
    ModelPrice,
    PriceBook,
    PricingError,
    TokenBreakdown,
    TokenClass,
    price_call,
    price_calls,
)
from genai_unit_economics.spans import AttributeValue, ModelCallSpan, TokenUsage
from genai_unit_economics.synth import SynthConfig, generate

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLE_PRICING = ROOT / "examples" / "pricing.yaml"
COST_MAP = FIXTURES / "cost_map_sample.json"

M = Decimal(1_000_000)

# Distinct prices per class (per million tokens) so a class billed at the wrong
# price shows up as a wrong total.
PRICE = ModelPrice(
    model="m",
    provider="p",
    input=Decimal(3) / M,
    output=Decimal(15) / M,
    cache_read=Decimal("0.3") / M,
    cache_write=Decimal("3.75") / M,
    reasoning=Decimal(20) / M,
)
BOOK = PriceBook([PRICE])


def _span(
    usage: TokenUsage | None = None,
    *,
    model: str | None = "m",
    response_model: str | None = None,
    provider: str | None = "p",
    cost: dict[str, AttributeValue] | None = None,
) -> ModelCallSpan:
    return ModelCallSpan(
        trace_id="0" * 31 + "1",
        span_id="0" * 15 + "1",
        name="chat m",
        start_time_unix_nano=0,
        end_time_unix_nano=1,
        operation_name="chat",
        request_model=model,
        response_model=response_model,
        provider_name=provider,
        usage=usage or TokenUsage(),
        proposed_cost_attributes=cost or {},
    )


# --- Token classes ------------------------------------------------------------


def test_cache_and_reasoning_are_subsets_of_their_totals() -> None:
    usage = TokenUsage(
        input_tokens=1_000,
        cache_read_input_tokens=600,
        cache_write_input_tokens=300,
        output_tokens=500,
        reasoning_output_tokens=200,
    )
    tokens = TokenBreakdown.from_usage(usage)
    assert (tokens.input, tokens.cache_read, tokens.cache_write) == (100, 600, 300)
    assert (tokens.output, tokens.reasoning) == (300, 200)
    assert tokens.total == 1_500
    assert not tokens.inconsistent


@pytest.mark.parametrize(
    ("usage", "token_class", "per_million"),
    [
        (TokenUsage(input_tokens=1_000_000), TokenClass.INPUT, Decimal(3)),
        (
            TokenUsage(input_tokens=1_000_000, cache_read_input_tokens=1_000_000),
            TokenClass.CACHE_READ,
            Decimal("0.3"),
        ),
        (
            TokenUsage(input_tokens=1_000_000, cache_write_input_tokens=1_000_000),
            TokenClass.CACHE_WRITE,
            Decimal("3.75"),
        ),
        (TokenUsage(output_tokens=1_000_000), TokenClass.OUTPUT, Decimal(15)),
        (
            TokenUsage(output_tokens=1_000_000, reasoning_output_tokens=1_000_000),
            TokenClass.REASONING,
            Decimal(20),
        ),
    ],
)
def test_each_token_class_is_billed_at_its_own_price(
    usage: TokenUsage, token_class: TokenClass, per_million: Decimal
) -> None:
    cost = price_call(_span(usage), BOOK)
    assert cost.source is CostSource.LOCAL
    assert cost.currency == "USD"
    assert cost.amount == per_million
    assert cost.by_class[token_class] == per_million
    assert all(v == 0 for tc, v in cost.by_class.items() if tc is not token_class)


def test_mixed_call_adds_up_class_by_class() -> None:
    usage = TokenUsage(
        input_tokens=10_000,
        cache_read_input_tokens=8_000,
        output_tokens=2_000,
        reasoning_output_tokens=500,
    )
    cost = price_call(_span(usage), BOOK)
    expected = (2_000 * 3 + 8_000 * Decimal("0.3") + 1_500 * 15 + 500 * 20) / M
    assert cost.amount == expected
    assert sum(cost.by_class.values()) == expected


def test_missing_cache_and_reasoning_prices_fall_back_to_base_prices() -> None:
    plain = ModelPrice(model="m", input=Decimal(1), output=Decimal(2))
    assert plain.per_token(TokenClass.CACHE_READ) == 1
    assert plain.per_token(TokenClass.CACHE_WRITE) == 1
    assert plain.per_token(TokenClass.REASONING) == 2


def test_inconsistent_breakdown_is_clamped_and_flagged() -> None:
    usage = TokenUsage(input_tokens=100, cache_read_input_tokens=150, output_tokens=10)
    cost = price_call(_span(usage), BOOK)
    assert cost.tokens.input == 0
    assert cost.tokens.cache_read == 150
    assert cost.tokens.inconsistent
    assert cost.note is not None and "clamped" in cost.note
    assert cost.amount == (150 * Decimal("0.3") + 10 * 15) / M


# --- Provider-reported cost ---------------------------------------------------


def test_provider_reported_cost_wins_over_local_pricing() -> None:
    cost = price_call(
        _span(
            TokenUsage(input_tokens=1_000_000),
            cost={
                c.PROPOSED_USAGE_COST_AMOUNT: 0.0123,
                c.PROPOSED_USAGE_COST_CURRENCY: "usd",
                c.PROPOSED_USAGE_COST_SOURCE: "provider",
            },
        ),
        BOOK,
    )
    assert cost.source is CostSource.PROVIDER
    assert cost.amount == Decimal("0.0123")
    assert cost.currency == "USD"
    assert cost.by_class == {}
    assert cost.span_reported_source == "provider"
    # The tokens are still recorded, so later steps can compare the two.
    assert cost.tokens.input == 1_000_000


def test_cost_computed_by_the_emitter_still_counts_as_reported() -> None:
    # #443's ``local`` means the *recording component* computed it. To this
    # package it is still a cost that came with the telemetry.
    cost = price_call(
        _span(
            cost={
                c.PROPOSED_USAGE_COST_AMOUNT: 2,
                c.PROPOSED_USAGE_COST_CURRENCY: "EUR",
                c.PROPOSED_USAGE_COST_SOURCE: "local",
            }
        ),
        BOOK,
    )
    assert cost.source is CostSource.PROVIDER
    assert cost.amount == Decimal(2)
    assert cost.currency == "EUR"
    assert cost.span_reported_source == "local"


@pytest.mark.parametrize(
    ("attrs", "reason"),
    [
        ({c.PROPOSED_USAGE_COST_AMOUNT: 0.5}, "no currency"),
        ({c.PROPOSED_USAGE_COST_AMOUNT: -1.0, c.PROPOSED_USAGE_COST_CURRENCY: "USD"}, "negative"),
        ({c.PROPOSED_USAGE_COST_AMOUNT: "n/a", c.PROPOSED_USAGE_COST_CURRENCY: "USD"}, "number"),
        ({c.PROPOSED_USAGE_COST_AMOUNT: True, c.PROPOSED_USAGE_COST_CURRENCY: "USD"}, "number"),
    ],
)
def test_unusable_provider_cost_falls_back_to_local_pricing(
    attrs: dict[str, AttributeValue], reason: str
) -> None:
    cost = price_call(_span(TokenUsage(input_tokens=1_000_000), cost=attrs), BOOK)
    assert cost.source is CostSource.LOCAL
    assert cost.amount == 3
    assert cost.note is not None and reason in cost.note


def test_unrecognised_cost_attribute_names_are_not_guessed() -> None:
    # The reader fixture uses the placeholder ``gen_ai.usage.cost.total``; only
    # the names from #443 are read, so this call is priced locally.
    spans = read_otlp_json(FIXTURES / "support_case_trace.json")
    calls = [s for s in spans if isinstance(s, ModelCallSpan) and s.proposed_cost_attributes]
    assert calls
    book = PriceBook([ModelPrice(model=calls[0].model or "", input=Decimal(0), output=Decimal(0))])
    cost = price_call(calls[0], book)
    assert cost.source is CostSource.LOCAL


# --- Lookup ---------------------------------------------------------------------


def test_unknown_model_is_reported_unpriced_not_free() -> None:
    cost = price_call(_span(TokenUsage(input_tokens=10), model="nope"), BOOK)
    assert not cost.priced
    assert cost.source is None
    assert cost.note is not None and "no price for model 'nope'" in cost.note


def test_call_without_tokens_costs_nothing_even_when_unpriced() -> None:
    cost = price_call(_span(model="nope"), BOOK)
    assert cost.amount == 0
    assert cost.source is CostSource.LOCAL
    assert cost.note == "no tokens reported"


def test_dated_response_model_falls_back_to_request_model() -> None:
    cost = price_call(
        _span(TokenUsage(output_tokens=1_000_000), response_model="m-2026-11-01"), BOOK
    )
    assert cost.amount == 15
    assert cost.model == "m-2026-11-01"


def test_response_model_is_preferred_when_priced() -> None:
    book = PriceBook([PRICE, ModelPrice(model="m-mini", input=Decimal(0), output=Decimal(0))])
    cost = price_call(_span(TokenUsage(output_tokens=1_000_000), response_model="m-mini"), book)
    assert cost.amount == 0


def test_lookup_prefers_matching_provider() -> None:
    a = ModelPrice(model="m", provider="a", input=Decimal(1), output=Decimal(1))
    b = ModelPrice(model="m", provider="b", input=Decimal(2), output=Decimal(2))
    book = PriceBook([a, b])
    assert book.lookup("m", "b") is b
    assert book.lookup("m", "a") is a
    assert book.lookup("m", "z") is None  # ambiguous
    assert book.lookup("m") is None


def test_lookup_uses_provider_prefixed_key_and_single_entry() -> None:
    prefixed = ModelPrice(model="gw/m", provider="gw", input=Decimal(1), output=Decimal(1))
    only = ModelPrice(model="m", provider="a", input=Decimal(2), output=Decimal(2))
    book = PriceBook([prefixed, only])
    assert book.lookup("m", "gw") is prefixed
    assert book.lookup("m", "other") is only
    assert book.lookup("m") is only


def test_duplicate_price_is_rejected() -> None:
    with pytest.raises(PricingError, match="duplicate"):
        PriceBook([PRICE, PRICE])


# --- YAML pricing file ------------------------------------------------------------


def test_example_pricing_file_loads() -> None:
    book = PriceBook.from_yaml(EXAMPLE_PRICING)
    assert len(book) == 3
    large = book.lookup("demo-model-large", "demo-provider")
    assert large is not None
    assert large.input == Decimal(3) / M
    assert large.per_token(TokenClass.REASONING) == Decimal(15) / M
    small = book.lookup("demo-model-small")
    assert small is not None and small.per_token(TokenClass.CACHE_READ) == small.input


@pytest.mark.parametrize(
    ("unit", "divisor"), [("per_token", 1), ("per_1k_tokens", 1_000), ("per_1m_tokens", 1_000_000)]
)
def test_yaml_units(unit: str, divisor: int) -> None:
    book = PriceBook.from_yaml_document(
        {"unit": unit, "models": {"m": {"input": 2, "output": "4.5"}}}
    )
    price = book.lookup("m")
    assert price is not None
    assert price.input == Decimal(2) / divisor
    assert price.output == Decimal("4.5") / divisor


def test_yaml_model_can_list_several_providers() -> None:
    book = PriceBook.from_yaml_document(
        {
            "models": {
                "m": [
                    {"provider": "a", "input": 1, "output": 1},
                    {"provider": "b", "input": 2, "output": 2, "currency": "EUR"},
                ]
            }
        }
    )
    b = book.lookup("m", "b")
    assert b is not None and b.currency == "EUR"


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "mapping at the top level"),
        ({"models": {}}, "non-empty"),
        ({"unit": "per_hour", "models": {"m": {"input": 1, "output": 1}}}, "unit must be"),
        ({"models": {"m": {"input": 1, "output": 1, "cached": 1}}}, "unknown keys"),
        ({"models": {"m": {"input": -1, "output": 1}}}, "non-negative"),
        ({"models": {"m": {"input": "cheap", "output": 1}}}, "expected a number"),
        ({"models": {"m": {"input": 1}}}, "invalid price"),
        ({"models": {"m": {"input": 1, "output": 1, "currency": "dollars"}}}, "invalid price"),
        ({"models": {"m": 3}}, "must map to a mapping"),
    ],
)
def test_bad_yaml_documents_are_rejected(document: Any, message: str) -> None:
    with pytest.raises(PricingError, match=message):
        PriceBook.from_yaml_document(document)


def test_unreadable_yaml_file(tmp_path: Path) -> None:
    with pytest.raises(PricingError, match="cannot read"):
        PriceBook.from_yaml(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [unclosed", encoding="utf-8")
    with pytest.raises(PricingError, match="cannot read"):
        PriceBook.from_yaml(bad)


# --- Community cost map -------------------------------------------------------------


def test_cost_map_keeps_token_priced_entries_only() -> None:
    book = PriceBook.from_cost_map(COST_MAP)
    models = sorted(p.model for p in book)
    assert models == ["demo-model-large", "demo-reasoner", "other-gateway/demo-model-large"]
    large = book.lookup("demo-model-large", "demo-provider")
    assert large is not None
    assert large.cache_read == Decimal("3e-07")
    assert large.cache_write == Decimal("3.75e-06")
    assert large.reasoning is None
    reasoner = book.lookup("demo-reasoner")
    assert reasoner is not None and reasoner.reasoning == Decimal("2e-05")
    gateway = book.lookup("demo-model-large", "other-gateway")
    assert gateway is not None and gateway.model == "other-gateway/demo-model-large"


def test_cost_map_and_yaml_agree_on_shared_prices() -> None:
    yaml_book = PriceBook.from_yaml(EXAMPLE_PRICING)
    map_book = PriceBook.from_cost_map(COST_MAP)
    for model in ("demo-model-large", "demo-reasoner"):
        a = yaml_book.lookup(model, "demo-provider")
        b = map_book.lookup(model, "demo-provider")
        assert a is not None and b is not None
        for tc in (TokenClass.INPUT, TokenClass.OUTPUT, TokenClass.REASONING):
            assert a.per_token(tc) == b.per_token(tc)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "JSON object"),
        ({"sample_spec": {"input_cost_per_token": 0, "output_cost_per_token": 0}}, "no entries"),
        ({"m": {"input_cost_per_token": "x", "output_cost_per_token": 1}}, "expected a number"),
    ],
)
def test_bad_cost_maps_are_rejected(document: Any, message: str) -> None:
    with pytest.raises(PricingError, match=message):
        PriceBook.from_cost_map_document(document)


def test_unreadable_cost_map(tmp_path: Path) -> None:
    bad = tmp_path / "map.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(PricingError, match="cannot read"):
        PriceBook.from_cost_map(bad)


# --- Synthetic traces ---------------------------------------------------------------


def test_every_synthetic_call_is_priced_from_the_example_file() -> None:
    synth = generate(SynthConfig(seed=7, cases=30))
    spans = parse_otlp_json(synth.document)
    book = PriceBook.from_yaml(EXAMPLE_PRICING)
    costs = {cost.span_id: cost for cost in price_calls(spans, book)}

    truth_calls = [call for case in synth.cases for call in case.model_calls]
    assert set(costs) == {call.span_id for call in truth_calls}
    for call in truth_calls:
        cost = costs[call.span_id]
        price = book.lookup(call.model, "demo-provider")
        assert price is not None
        tokens = TokenBreakdown.from_usage(call.usage)
        expected = sum((price.per_token(tc) * tokens.count(tc) for tc in TokenClass), Decimal(0))
        assert cost.source is CostSource.LOCAL
        assert cost.amount == expected
        assert not cost.tokens.inconsistent
        if call.failed and call.usage.is_empty:
            assert cost.amount == 0


# --- Properties -----------------------------------------------------------------------

_counts = st.integers(min_value=0, max_value=5_000_000)


@st.composite
def _usages(draw: st.DrawFn) -> TokenUsage:
    cache_read = draw(_counts)
    cache_write = draw(_counts)
    uncached = draw(_counts)
    reasoning = draw(_counts)
    visible = draw(_counts)
    return TokenUsage(
        input_tokens=uncached + cache_read + cache_write,
        cache_read_input_tokens=cache_read,
        cache_write_input_tokens=cache_write,
        output_tokens=visible + reasoning,
        reasoning_output_tokens=reasoning,
    )


@given(_usages())
def test_breakdown_covers_every_token_exactly_once(usage: TokenUsage) -> None:
    tokens = TokenBreakdown.from_usage(usage)
    assert not tokens.inconsistent
    assert tokens.total == (usage.input_tokens or 0) + (usage.output_tokens or 0)


@given(_usages())
def test_class_costs_add_up_to_the_call_cost(usage: TokenUsage) -> None:
    cost = price_call(_span(usage), BOOK)
    assert cost.amount is not None and cost.amount >= 0
    assert sum(cost.by_class.values(), Decimal(0)) == cost.amount


@given(_usages(), _usages())
def test_local_cost_is_additive_over_usage(a: TokenUsage, b: TokenUsage) -> None:
    from genai_unit_economics.synth import sum_usage

    def amount(u: TokenUsage) -> Decimal:
        result: CallCost = price_call(_span(u), BOOK)
        assert result.amount is not None
        return result.amount

    assert amount(sum_usage([a, b])) == amount(a) + amount(b)
