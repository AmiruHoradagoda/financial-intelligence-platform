from financial_intelligence.document_processing.cleaner import (
    clean_page,
)
from financial_intelligence.document_processing.models import DocumentPage


def make_page(text: str) -> DocumentPage:
    return DocumentPage(
        document_id="test_doc",
        source="test.pdf",
        page_number=1,
        text=text,
    )


def test_remove_excessive_blank_lines():

    text = "Revenue\n\n\n\nIncome"

    assert clean_page(make_page(text)).text == (
        "Revenue\n\nIncome"
    )


def test_preserve_financial_values():

    text = "Revenue: $40,000\nLoss: ($1,500)"

    assert clean_page(make_page(text)).text == text


def test_normalize_table_spacing():

    text = "Revenue    2024    2023"

    assert clean_page(make_page(text)).text == "Revenue  2024  2023"


def test_normalize_line_endings():

    text = "Revenue\r\nIncome"

    assert clean_page(make_page(text)).text == "Revenue\nIncome"


def test_empty_text():

    assert clean_page(make_page("")).text == ""


def test_cleaning_is_idempotent():

    text = "Revenue   \n\n\n\nIncome"

    cleaned = clean_page(make_page(text)).text

    assert clean_page(make_page(cleaned)).text == cleaned