from pathlib import Path

from genai_unit_economics import conventions as c

DOCS = Path(__file__).parents[1] / "docs" / "conventions.md"


def test_docs_record_the_pinned_release() -> None:
    text = DOCS.read_text(encoding="utf-8")
    assert f"**`{c.SEMCONV_GENAI_VERSION}`**" in text
    assert c.SEMCONV_GENAI_REPOSITORY in text


def test_every_genai_attribute_constant_is_documented() -> None:
    text = DOCS.read_text(encoding="utf-8")
    names = [
        value
        for key, value in vars(c).items()
        if key.isupper() and isinstance(value, str) and value.startswith("gen_ai.")
    ]
    assert names
    missing = [n for n in names if f"`{n}`" not in text]
    assert missing == []
