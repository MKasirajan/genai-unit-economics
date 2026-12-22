"""The ``gue`` command line.

.. code-block:: text

    gue synth -o traces.json --outcomes outcomes.csv
    gue analyze traces.json --pricing pricing.yaml --outcomes outcomes.csv

``analyze`` prints a one-page markdown report (see :mod:`genai_unit_economics.report`);
``synth`` writes seeded demo traces, and optionally matching outcome records,
so the whole pipeline runs without real data.

Exit codes: 0 on success, 1 when an input file cannot be read or is invalid,
2 for a usage error.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from genai_unit_economics import __version__
from genai_unit_economics.chargeback import (
    Chargeback,
    Granularity,
    OwnershipError,
    OwnershipMap,
    chargeback,
    write_csv,
    write_jsonl,
)
from genai_unit_economics.metrics import analyse
from genai_unit_economics.otlp import OTLPFormatError, read_otlp_json
from genai_unit_economics.outcomes import OutcomeError, read_outcomes_csv, write_outcomes_csv
from genai_unit_economics.pricing import PriceBook, PricingError
from genai_unit_economics.report import ReportSource, render_report
from genai_unit_economics.synth import SynthConfig, generate, ticket_records

PROG = "gue"

_INPUT_ERRORS = (OTLPFormatError, PricingError, OutcomeError, OwnershipError, OSError)


class CLIError(Exception):
    """An input problem to report as one line, without a traceback."""


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """Run the CLI and return its exit code."""
    out = stdout if stdout is not None else sys.stdout
    args = _parser().parse_args(argv)
    try:
        if args.command == "analyze":
            return _analyze(args, out)
        return _synth(args, out)
    except (CLIError, *_INPUT_ERRORS) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Cost per resolved case, leak metrics and chargeback from "
        "OpenTelemetry GenAI traces.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    analyze = commands.add_parser(
        "analyze",
        help="print a one-page markdown report for an OTLP JSON trace export",
        description="Price the model calls in an OTLP JSON trace export, join them to case "
        "outcomes and print a one-page markdown report.",
    )
    analyze.add_argument("traces", type=Path, help="OTLP JSON trace export")
    analyze.add_argument(
        "--pricing",
        type=Path,
        required=True,
        help="YAML pricing file, or a local copy of a community cost-map JSON (*.json)",
    )
    analyze.add_argument(
        "--outcomes",
        type=Path,
        help="CSV of case outcomes (case_id, closed, reopened, escalated); "
        "without it the outcome on each trace decides",
    )
    analyze.add_argument(
        "--ownership", type=Path, help="YAML ownership file; adds a chargeback section"
    )
    analyze.add_argument(
        "--chargeback",
        type=Path,
        metavar="FILE",
        help="also write FOCUS-aligned chargeback rows to FILE (.csv or .jsonl)",
    )
    analyze.add_argument(
        "--granularity",
        choices=[g.value for g in Granularity],
        default=Granularity.MONTH.value,
        help="charge period for chargeback rows (default: %(default)s)",
    )
    analyze.add_argument(
        "--cacheable-prompt-tokens",
        type=_non_negative_int,
        metavar="N",
        help="size of the prompt prefix work calls share, if known",
    )
    analyze.add_argument(
        "-o", "--output", type=Path, metavar="FILE", help="write the report to FILE, not stdout"
    )
    analyze.add_argument("--title", default="GenAI unit economics", help="report title")

    synth = commands.add_parser(
        "synth",
        help="write seeded synthetic demo traces",
        description="Write synthetic OTLP JSON traces of a demo support assistant. The same "
        "seed always gives the same output.",
    )
    synth.add_argument(
        "-o", "--output", type=Path, metavar="FILE", help="write traces to FILE, not stdout"
    )
    synth.add_argument("--cases", type=_positive_int, default=20, help="default: %(default)s")
    synth.add_argument("--seed", type=int, default=0, help="default: %(default)s")
    synth.add_argument(
        "--outcomes",
        type=Path,
        metavar="FILE",
        help="also write matching outcome records, as a ticketing system would, to FILE",
    )
    synth.add_argument(
        "--human-close-rate",
        type=_probability,
        default=0.5,
        metavar="P",
        help="chance that a person closes an escalated case, in the outcome records "
        "(default: %(default)s)",
    )
    synth.add_argument("--indent", type=_non_negative_int, help="pretty-print the JSON")
    return parser


def _analyze(args: argparse.Namespace, out: TextIO) -> int:
    if args.chargeback and args.chargeback.suffix.lower() not in _CHARGEBACK_WRITERS:
        raise CLIError(f"--chargeback must end in .csv or .jsonl, got {args.chargeback}")
    spans = read_otlp_json(args.traces)
    if args.pricing.suffix.lower() == ".json":
        book = PriceBook.from_cost_map(args.pricing)
    else:
        book = PriceBook.from_yaml(args.pricing)
    records = read_outcomes_csv(args.outcomes) if args.outcomes else []
    result = analyse(spans, book, records, cacheable_prompt_tokens=args.cacheable_prompt_tokens)

    charges: Chargeback | None = None
    if args.ownership or args.chargeback:
        ownership = OwnershipMap.from_yaml(args.ownership) if args.ownership else None
        charges = chargeback(
            spans, book, ownership, granularity=args.granularity, rollup=result.rollup
        )
    if args.chargeback and charges is not None:
        _CHARGEBACK_WRITERS[args.chargeback.suffix.lower()](charges, args.chargeback)

    sources = [
        ReportSource(
            label="Traces",
            path=str(args.traces),
            detail=f"{len(spans):,} spans in {len(result.rollup.by_trace()):,} traces",
        ),
        ReportSource(label="Pricing", path=str(args.pricing), detail=f"{len(book):,} models"),
    ]
    if args.outcomes:
        sources.append(
            ReportSource(
                label="Outcomes", path=str(args.outcomes), detail=f"{len(records):,} records"
            )
        )
    if args.ownership:
        sources.append(ReportSource(label="Ownership", path=str(args.ownership)))
    report = render_report(result, chargeback=charges, sources=sources, title=args.title)
    _emit(report, args.output, out)
    return 0


def _synth(args: argparse.Namespace, out: TextIO) -> int:
    trace = generate(SynthConfig(seed=args.seed, cases=args.cases))
    _emit(trace.to_json(indent=args.indent) + "\n", args.output, out)
    if args.outcomes:
        write_outcomes_csv(
            ticket_records(trace, human_close_rate=args.human_close_rate), args.outcomes
        )
    return 0


_CHARGEBACK_WRITERS: dict[str, Callable[[Chargeback, Path], None]] = {
    ".csv": write_csv,
    ".jsonl": write_jsonl,
    ".ndjson": write_jsonl,
}


def _emit(text: str, target: Path | None, out: TextIO) -> None:
    if target is None:
        out.write(text)
    else:
        target.write_text(text, encoding="utf-8")


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _probability(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
