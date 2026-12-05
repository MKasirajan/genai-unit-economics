import genai_unit_economics


def test_package_exposes_version() -> None:
    assert genai_unit_economics.__version__.startswith("0.")
