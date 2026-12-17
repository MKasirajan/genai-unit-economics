"""Price model calls by token class.

Prices come from one of two places, both read from local files:

* a **YAML pricing file** written by hand (see ``examples/pricing.yaml``), or
* a **local copy of a community cost map** in the shape of LiteLLM's
  ``model_prices_and_context_window.json``. The file is read from disk, never
  downloaded and never vendored into this package.

Every model call gets a :class:`CallCost`. When the span already carries a cost
under the *proposed* OpenTelemetry attribute ``gen_ai.usage.cost.amount``
(semantic-conventions-genai PR #443, not released), that amount wins and the
cost records ``source = provider``. Otherwise the call is priced from its
token counts and the cost records ``source = local``. The two values mirror
the ``provider`` / ``local`` enum proposed in #443 for
``gen_ai.usage.cost.source``, seen from this package's side: *provider* means
"the telemetry already had a cost", *local* means "this package computed it".

Token classes are disjoint, so each token is billed exactly once:

=================  ==========================================================
Class              Tokens
=================  ==========================================================
``input``          ``input_tokens - cache_read - cache_write`` (uncached input)
``cache_read``     ``cache_read.input_tokens``
``cache_write``    ``cache_write.input_tokens``
``output``         ``output_tokens - reasoning.output_tokens``
``reasoning``      ``reasoning.output_tokens``
=================  ==========================================================

This split follows the pinned conventions, where cache and reasoning counts
are breakdowns *within* the input and output totals.

Money is held as :class:`decimal.Decimal` throughout, so sums over thousands
of calls do not drift.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from genai_unit_economics import conventions as c
from genai_unit_economics.spans import AttributeValue, ModelCallSpan, TokenUsage

_PER_UNIT: Final[Mapping[str, Decimal]] = {
    "per_token": Decimal(1),
    "per_1k_tokens": Decimal(1_000),
    "per_1m_tokens": Decimal(1_000_000),
}
"""Allowed values of ``unit`` in a YAML pricing file, and tokens per priced unit."""

_LITELLM_FIELDS: Final[Mapping[str, str]] = {
    "input": "input_cost_per_token",
    "output": "output_cost_per_token",
    "cache_read": "cache_read_input_token_cost",
    "cache_write": "cache_creation_input_token_cost",
    "reasoning": "output_cost_per_reasoning_token",
}
"""Our token class -> per-token cost field in a LiteLLM-style cost map."""


class PricingError(ValueError):
    """A pricing file could not be read."""


class TokenClass(StrEnum):
    """Disjoint classes of tokens, each with its own price."""

    INPUT = "input"
    CACHE_READ = "cache_read"
    CACHE_WRITE = "cache_write"
    OUTPUT = "output"
    REASONING = "reasoning"


class CostSource(StrEnum):
    """Where a call's cost came from."""

    PROVIDER = "provider"
    """The span already carried a cost (from the provider, a gateway or the SDK)."""
    LOCAL = "local"
    """This package computed the cost from token counts and a price book."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TokenBreakdown(_Frozen):
    """Token counts split into disjoint classes. See the module docstring."""

    input: NonNegativeInt = 0
    cache_read: NonNegativeInt = 0
    cache_write: NonNegativeInt = 0
    output: NonNegativeInt = 0
    reasoning: NonNegativeInt = 0
    inconsistent: bool = False
    """True when a breakdown exceeded its total (for example more cached tokens
    than input tokens). The class counts are then clamped so that no class is
    negative, and the excess is billed at the breakdown's own price."""

    @classmethod
    def from_usage(cls, usage: TokenUsage) -> TokenBreakdown:
        """Split a span's reported usage into disjoint classes."""
        cache_read = usage.cache_read_input_tokens or 0
        cache_write = usage.cache_write_input_tokens or 0
        reasoning = usage.reasoning_output_tokens or 0
        input_total = usage.input_tokens or 0
        output_total = usage.output_tokens or 0
        uncached = input_total - cache_read - cache_write
        visible_output = output_total - reasoning
        return cls(
            input=max(0, uncached),
            cache_read=cache_read,
            cache_write=cache_write,
            output=max(0, visible_output),
            reasoning=reasoning,
            inconsistent=uncached < 0 or visible_output < 0,
        )

    def count(self, token_class: TokenClass) -> int:
        count: int = getattr(self, token_class.value)
        return count

    @property
    def total(self) -> int:
        return sum(self.count(tc) for tc in TokenClass)


class ModelPrice(_Frozen):
    """Per-token prices for one model, in one currency.

    ``input`` and ``output`` are required. A missing cache or reasoning price
    falls back to the base price of the same side: cache reads and writes to
    ``input``, reasoning to ``output``. That is how providers that do not
    discount cached tokens, or that bill reasoning as ordinary output, behave.
    """

    model: str
    provider: str | None = None
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    input: Decimal = Field(ge=0)
    output: Decimal = Field(ge=0)
    cache_read: Decimal | None = Field(default=None, ge=0)
    cache_write: Decimal | None = Field(default=None, ge=0)
    reasoning: Decimal | None = Field(default=None, ge=0)

    def per_token(self, token_class: TokenClass) -> Decimal:
        """Price of one token of ``token_class``, after fallbacks."""
        match token_class:
            case TokenClass.INPUT:
                return self.input
            case TokenClass.OUTPUT:
                return self.output
            case TokenClass.CACHE_READ:
                return self.input if self.cache_read is None else self.cache_read
            case TokenClass.CACHE_WRITE:
                return self.input if self.cache_write is None else self.cache_write
            case TokenClass.REASONING:
                return self.output if self.reasoning is None else self.reasoning


class CallCost(_Frozen):
    """The cost of one model-call span.

    ``amount`` is ``None`` only when the call could not be priced (no provider
    cost and no matching price); ``note`` then says why. An unpriced call is
    reported, not silently treated as free.
    """

    span_id: str
    trace_id: str
    model: str | None
    provider: str | None
    source: CostSource | None
    amount: Decimal | None
    currency: str | None
    by_class: Mapping[TokenClass, Decimal] = Field(default_factory=dict)
    """Cost per token class. Filled for ``local`` costs only: a provider-reported
    total is kept as reported and not split."""
    tokens: TokenBreakdown = TokenBreakdown()
    span_reported_source: str | None = None
    """The span's own ``gen_ai.usage.cost.source`` value (proposed), if any."""
    note: str | None = None

    @property
    def priced(self) -> bool:
        return self.amount is not None


class PriceBook:
    """Model prices, looked up by model name and, when needed, provider."""

    def __init__(self, prices: Iterable[ModelPrice] = ()) -> None:
        self._by_model: dict[str, list[ModelPrice]] = {}
        for price in prices:
            self.add(price)

    def add(self, price: ModelPrice) -> None:
        entries = self._by_model.setdefault(price.model, [])
        if any(existing.provider == price.provider for existing in entries):
            raise PricingError(
                f"duplicate price for model {price.model!r} (provider {price.provider!r})"
            )
        entries.append(price)

    def __len__(self) -> int:
        return sum(len(entries) for entries in self._by_model.values())

    def __iter__(self) -> Iterator[ModelPrice]:
        for entries in self._by_model.values():
            yield from entries

    def lookup(self, model: str, provider: str | None = None) -> ModelPrice | None:
        """Find the price for ``model``.

        Order: an entry for this exact model and provider; then an entry keyed
        ``"<provider>/<model>"`` (the community cost map's habit); then, if the
        model has exactly one entry, that entry whatever its provider. Several
        entries and no provider match is ambiguous and returns ``None``.
        """
        entries = self._by_model.get(model, [])
        if provider is not None:
            for entry in entries:
                if entry.provider == provider:
                    return entry
            prefixed = self._by_model.get(f"{provider}/{model}", [])
            if len(prefixed) == 1:
                return prefixed[0]
        for entry in entries:
            if entry.provider is None:
                return entry
        if len(entries) == 1:
            return entries[0]
        return None

    # --- Loaders -------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> PriceBook:
        """Load a hand-written YAML pricing file. See ``examples/pricing.yaml``."""
        try:
            document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise PricingError(f"cannot read pricing file {path}: {exc}") from exc
        return cls.from_yaml_document(document, where=str(path))

    @classmethod
    def from_yaml_document(cls, document: object, *, where: str = "<document>") -> PriceBook:
        if not isinstance(document, Mapping):
            raise PricingError(f"{where}: expected a mapping at the top level")
        unit = document.get("unit", "per_1m_tokens")
        if unit not in _PER_UNIT:
            raise PricingError(f"{where}: unit must be one of {sorted(_PER_UNIT)}, got {unit!r}")
        divisor = _PER_UNIT[unit]
        currency = document.get("currency", "USD")
        models = document.get("models")
        if not isinstance(models, Mapping) or not models:
            raise PricingError(f"{where}: 'models' must be a non-empty mapping")
        book = cls()
        for name, entry in models.items():
            for spec in entry if isinstance(entry, list) else [entry]:
                if not isinstance(spec, Mapping):
                    raise PricingError(f"{where}: model {name!r} must map to a mapping")
                unknown = set(spec) - {"provider", "currency", *TokenClass}
                if unknown:
                    raise PricingError(
                        f"{where}: model {name!r} has unknown keys {sorted(unknown)}"
                    )
                prices = {
                    tc.value: _decimal(spec[tc.value], f"{where}: {name}.{tc.value}") / divisor
                    for tc in TokenClass
                    if spec.get(tc.value) is not None
                }
                book.add(
                    _model_price(
                        where,
                        model=str(name),
                        provider=spec.get("provider"),
                        currency=spec.get("currency", currency),
                        **prices,
                    )
                )
        return book

    @classmethod
    def from_cost_map(cls, path: str | Path) -> PriceBook:
        """Load a local copy of a LiteLLM-style ``model_prices_and_context_window.json``.

        Only entries with both ``input_cost_per_token`` and
        ``output_cost_per_token`` are kept; the ``sample_spec`` entry and
        entries without token prices (image, audio, search models) are skipped.
        The cost map states prices in US dollars per token.
        """
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"), parse_float=Decimal)
        except (OSError, json.JSONDecodeError) as exc:
            raise PricingError(f"cannot read cost map {path}: {exc}") from exc
        return cls.from_cost_map_document(document, where=str(path))

    @classmethod
    def from_cost_map_document(cls, document: object, *, where: str = "<document>") -> PriceBook:
        if not isinstance(document, Mapping):
            raise PricingError(f"{where}: expected a JSON object at the top level")
        book = cls()
        for name, entry in document.items():
            if name == "sample_spec" or not isinstance(entry, Mapping):
                continue
            if entry.get("input_cost_per_token") is None:
                continue
            if entry.get("output_cost_per_token") is None:
                continue
            prices = {
                ours: _decimal(entry[theirs], f"{where}: {name}.{theirs}")
                for ours, theirs in _LITELLM_FIELDS.items()
                if entry.get(theirs) is not None
            }
            provider = entry.get("litellm_provider")
            book.add(
                _model_price(
                    where,
                    model=str(name),
                    provider=provider if isinstance(provider, str) else None,
                    currency="USD",
                    **prices,
                )
            )
        if not len(book):
            raise PricingError(f"{where}: no entries with per-token prices")
        return book


# --- Pricing a call ------------------------------------------------------------


def price_call(span: ModelCallSpan, book: PriceBook) -> CallCost:
    """Cost one model-call span: provider-reported cost if present, else local pricing."""
    tokens = TokenBreakdown.from_usage(span.usage)
    base: dict[str, Any] = {
        "span_id": span.span_id,
        "trace_id": span.trace_id,
        "model": span.model,
        "provider": span.provider_name,
        "tokens": tokens,
    }
    reported = span.proposed_cost_attributes
    reported_source = _opt_str(reported.get(c.PROPOSED_USAGE_COST_SOURCE))
    base["span_reported_source"] = reported_source

    provider_cost, provider_note = _provider_cost(reported)
    if provider_cost is not None:
        amount, currency = provider_cost
        return CallCost(**base, source=CostSource.PROVIDER, amount=amount, currency=currency)

    notes = [provider_note] if provider_note else []
    if tokens.inconsistent:
        notes.append("token breakdown exceeded its total; classes clamped at zero")

    price = find_price(span, book)
    if price is None:
        if tokens.total == 0:
            # Nothing was billed in tokens (for example a rate-limited attempt), so
            # the call costs nothing whatever its model's price would have been.
            notes.append("no tokens reported")
            return CallCost(
                **base,
                source=CostSource.LOCAL,
                amount=Decimal(0),
                currency=None,
                note="; ".join(notes),
            )
        notes.append(f"no price for model {span.model!r}")
        return CallCost(**base, source=None, amount=None, currency=None, note="; ".join(notes))

    by_class = {tc: price.per_token(tc) * tokens.count(tc) for tc in TokenClass}
    if span.usage.is_empty:
        notes.append("no tokens reported")
    return CallCost(
        **base,
        source=CostSource.LOCAL,
        amount=sum(by_class.values(), Decimal(0)),
        currency=price.currency,
        by_class=by_class,
        note="; ".join(notes) or None,
    )


def price_calls(spans: Iterable[object], book: PriceBook) -> list[CallCost]:
    """Price every :class:`ModelCallSpan` in ``spans``; other spans are skipped."""
    return [price_call(span, book) for span in spans if isinstance(span, ModelCallSpan)]


# --- Internals -----------------------------------------------------------------


def find_price(span: ModelCallSpan, book: PriceBook) -> ModelPrice | None:
    """The price entry :func:`price_call` uses for ``span``, or ``None``."""
    # The response model is what served the call, but it is often a dated
    # snapshot name that a pricing file does not list; fall back to the request.
    for model in (span.response_model, span.request_model):
        if model:
            price = book.lookup(model, span.provider_name)
            if price is not None:
                return price
    return None


def _provider_cost(
    reported: Mapping[str, AttributeValue],
) -> tuple[tuple[Decimal, str] | None, str | None]:
    """Read the proposed ``gen_ai.usage.cost.amount`` / ``.currency`` pair.

    Returns ``((amount, currency), None)`` when usable, or ``(None, note)``
    when a cost was present but unusable (the call is then priced locally).
    """
    raw_amount = reported.get(c.PROPOSED_USAGE_COST_AMOUNT)
    if raw_amount is None:
        return None, None
    if isinstance(raw_amount, bool) or not isinstance(raw_amount, int | float | str):
        return None, "reported cost amount is not a number; priced locally"
    try:
        amount = Decimal(str(raw_amount))
    except InvalidOperation:
        return None, "reported cost amount is not a number; priced locally"
    if not amount.is_finite() or amount < 0:
        return None, "reported cost amount is negative or not finite; priced locally"
    currency = _opt_str(reported.get(c.PROPOSED_USAGE_COST_CURRENCY))
    if currency is None:
        # #443 makes the currency conditionally required with the amount; an
        # amount in an unknown currency cannot be added up, so it is not used.
        return None, "reported cost has no currency; priced locally"
    return (amount, currency.upper()), None


def _model_price(where: str, **fields: Any) -> ModelPrice:
    try:
        return ModelPrice(**fields)
    except ValueError as exc:
        raise PricingError(f"{where}: invalid price for {fields.get('model')!r}: {exc}") from exc


def _decimal(value: object, where: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | float | str | Decimal):
        raise PricingError(f"{where}: expected a number, got {value!r}")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise PricingError(f"{where}: expected a number, got {value!r}") from exc
    if not number.is_finite() or number < 0:
        raise PricingError(f"{where}: price must be a finite, non-negative number")
    return number


def _opt_str(value: AttributeValue) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "CallCost",
    "CostSource",
    "ModelPrice",
    "PriceBook",
    "PricingError",
    "TokenBreakdown",
    "TokenClass",
    "price_call",
    "price_calls",
]
