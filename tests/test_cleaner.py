from financial_intelligence.document_processing.cleaner import (
    clean_text,
)


def test_remove_excessive_blank_lines():

    text = "Revenue\n\n\n\nIncome"

    assert clean_text(text) == (
        "Revenue\n\nIncome"
    )


def test_preserve_financial_values():

    text = "Revenue: $40,000\nLoss: ($1,500)"

    assert clean_text(text) == text


def test_preserve_table_spacing():

    text = "Revenue    2024    2023"

    assert clean_text(text) == text


def test_normalize_line_endings():

    text = "Revenue\r\nIncome"

    assert clean_text(text) == "Revenue\nIncome"


def test_empty_text():

    assert clean_text("") == ""


def test_cleaning_is_idempotent():

    text = "Revenue   \n\n\n\nIncome"

    cleaned = clean_text(text)

    assert clean_text(cleaned) == cleaned