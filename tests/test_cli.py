from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pytest

from genai_unit_economics.cli import main
from genai_unit_economics.metrics import analyse
from genai_unit_economics.otlp import read_otlp_json
from genai_unit_economics.outcomes import read_outcomes_csv
from genai_unit_economics.pricing import PriceBook
from genai_unit_economics.synth import SynthConfig, generate

EXAMPLES = Path(__file__).parent.parent / "examples"
PRICING = EXAMPLES / "pricing.yaml"
OWNERSHIP = EXAMPLES / "ownership.yaml"
QUANTUM = Decimal("0.0001")  # the report's default four decimal places


def run(*argv: str | int | Path) -> tuple[int, str]:
    out = io.StringIO()
    code = main([str(arg) for arg in argv], stdout=out)
    return code, out.getvalue()


@pytest.fixture
def demo(tmp_path: Path) -> tuple[Path, Path]:
    traces, outcomes = tmp_path / "traces.json", tmp_path / "outcomes.csv"
    code, _ = run("synth", "-o", traces, "--outcomes", outcomes, "--cases", 12, "--seed", 3)
    assert code == 0
    return traces, outcomes


def test_synth_matches_the_library_and_is_reproducible(tmp_path: Path) -> None:
    code, first = run("synth", "--cases", 5, "--seed", 9)
    assert code == 0
    assert json.loads(first) == generate(SynthConfig(cases=5, seed=9)).document
    assert run("synth", "--cases", 5, "--seed", 9)[1] == first

    target = tmp_path / "t.json"
    assert run("synth", "--cases", 5, "--seed", 9, "-o", target) == (0, "")
    assert target.read_text(encoding="utf-8") == first


def test_synth_outcomes_cover_every_case(demo: tuple[Path, Path]) -> None:
    traces, outcomes = demo
    records = read_outcomes_csv(outcomes)
    case_ids = {span.attributes.get("gue.case.id") for span in read_otlp_json(traces)}
    assert {r.case_id for r in records} == case_ids - {None}


def test_analyze_prints_a_report_matching_the_library(demo: tuple[Path, Path]) -> None:
    traces, outcomes = demo
    code, report = run("analyze", traces, "--pricing", PRICING, "--outcomes", outcomes)
    assert code == 0

    result = analyse(
        read_otlp_json(traces), PriceBook.from_yaml(PRICING), read_outcomes_csv(outcomes)
    )
    per_case = result.cost_per_resolved_case
    assert per_case is not None
    assert f"| Cost per resolved case | USD {per_case.quantize(QUANTUM):,} |" in report
    for heading in ("## Headline", "## Outcomes", "## Leaks", "## Data quality"):
        assert heading in report
    assert "## Chargeback by owner" not in report
    assert "Outcomes: " in report


def test_outcome_records_change_the_answer(demo: tuple[Path, Path]) -> None:
    """Escalated cases a person closed count as resolved only with the records."""
    traces, outcomes = demo
    rows = list(csv.DictReader(outcomes.open(encoding="utf-8")))
    with outcomes.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "closed": "true", "reopened": "false"})
    _, with_records = run("analyze", traces, "--pricing", PRICING, "--outcomes", outcomes)
    _, traces_only = run("analyze", traces, "--pricing", PRICING)
    assert "| Cases | 12 (12 resolved) |" in with_records
    assert "| Cases | 12 (12 resolved) |" not in traces_only


def test_analyze_with_ownership_and_chargeback_export(
    demo: tuple[Path, Path], tmp_path: Path
) -> None:
    traces, _ = demo
    export = tmp_path / "rows.jsonl"
    report_file = tmp_path / "report.md"
    code, printed = run(
        "analyze",
        traces,
        "--pricing",
        PRICING,
        "--ownership",
        OWNERSHIP,
        "--chargeback",
        export,
        "--granularity",
        "day",
        "-o",
        report_file,
    )
    assert (code, printed) == (0, "")
    report = report_file.read_text(encoding="utf-8")
    assert "## Chargeback by owner" in report
    assert "| customer-support | support-assistant | support-lead |" in report
    assert "(day charge periods)" in report
    rows = [json.loads(line) for line in export.read_text(encoding="utf-8").splitlines()]
    assert rows
    assert {row["x_Team"] for row in rows} <= {"customer-support", "payments"}


def test_chargeback_csv_without_ownership_is_unallocated(
    demo: tuple[Path, Path], tmp_path: Path
) -> None:
    traces, _ = demo
    export = tmp_path / "rows.csv"
    code, report = run("analyze", traces, "--pricing", PRICING, "--chargeback", export)
    assert code == 0
    teams = {row["x_Team"] for row in csv.DictReader(export.open(encoding="utf-8"))}
    assert teams == {"unallocated"}
    assert "| unallocated | unallocated | unallocated |" in report


def test_cost_map_pricing_is_read_by_extension(demo: tuple[Path, Path], tmp_path: Path) -> None:
    traces, _ = demo
    cost_map = tmp_path / "prices.json"
    cost_map.write_text(
        json.dumps(
            {
                name: {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}
                for name in ("demo-model-large", "demo-reasoner", "demo-model-small")
            }
        ),
        encoding="utf-8",
    )
    code, report = run("analyze", traces, "--pricing", cost_map)
    assert code == 0
    assert "(3 models)" in report


@pytest.mark.parametrize(
    ("make_args", "message"),
    [
        (lambda t: ["analyze", t, "--pricing", "missing.yaml"], "cannot read pricing file"),
        (lambda t: ["analyze", "missing.json", "--pricing", PRICING], "missing.json"),
        (
            lambda t: ["analyze", t, "--pricing", PRICING, "--chargeback", "rows.parquet"],
            "--chargeback must end in .csv or .jsonl",
        ),
    ],
)
def test_input_errors_exit_1_with_one_line(
    demo: tuple[Path, Path],
    make_args: Callable[[Path], list[str | int | Path]],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    traces, _ = demo
    code, out = run(*make_args(traces))
    err = capsys.readouterr().err
    assert (code, out) == (1, "")
    assert err.startswith("gue: error: ")
    assert message in err
    assert "Traceback" not in err


def test_bad_outcomes_file_is_an_input_error(
    demo: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    traces, _ = demo
    bad = tmp_path / "bad.csv"
    bad.write_text("case_id,closed\ncase-1,maybe\n", encoding="utf-8")
    code, _ = run("analyze", traces, "--pricing", PRICING, "--outcomes", bad)
    assert code == 1
    assert "line 2: closed must be true or false" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["analyze"],
        ["analyze", "t.json"],  # --pricing is required
        ["synth", "--cases", "0"],
        ["synth", "--human-close-rate", "1.5"],
        ["analyze", "t.json", "--pricing", "p.yaml", "--granularity", "week"],
    ],
)
def test_usage_errors_exit_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.startswith("gue ")
