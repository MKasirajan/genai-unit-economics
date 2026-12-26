"""Keep the README walkthrough honest: its report block must be real output."""

from __future__ import annotations

import io
import re
import shutil
from pathlib import Path

import pytest

from genai_unit_economics.cli import main

ROOT = Path(__file__).parent.parent
README = ROOT / "README.md"
REPORT_BLOCK = re.compile(
    r"<!-- report:start -->\n```markdown\n(?P<report>.*?)\n```\n<!-- report:end -->", re.DOTALL
)


def run(*argv: str) -> str:
    out = io.StringIO()
    assert main(list(argv), stdout=out) == 0
    return out.getvalue()


def test_readme_report_matches_the_walkthrough_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    match = REPORT_BLOCK.search(README.read_text(encoding="utf-8"))
    assert match, "README.md has no report block between the report markers"

    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    monkeypatch.chdir(tmp_path)
    run("synth", "-o", "traces.json", "--outcomes", "outcomes.csv")
    report = run(
        "analyze",
        "traces.json",
        "--pricing",
        "examples/pricing.yaml",
        "--outcomes",
        "outcomes.csv",
        "--ownership",
        "examples/ownership.yaml",
        "--chargeback",
        "chargeback.csv",
    )

    assert report.rstrip("\n") == match["report"]
    assert (tmp_path / "chargeback.csv").is_file()
