from decimal import Decimal

from financial_intelligence.data_factory.dataset_validator import (
    extract_numbers,
    find_unverified_numbers,
    evidence_exists,
)


def test_extract_financial_numbers():

    text = "Revenue was $43,978 million in 2024."

    assert extract_numbers(text) == {
        Decimal("43978"),
        Decimal("2024"),
    }


def test_detect_unverified_number():

    result = find_unverified_numbers(
        answer="Revenue was $999 million.",
        source_text="Revenue was $100 million.",
    )

    assert result == {Decimal("999")}


def test_accept_existing_numbers():

    result = find_unverified_numbers(
        answer="Revenue was $100 million.",
        source_text="Revenue was $100 million.",
    )

    assert result == set()


def test_reject_fabricated_evidence():

    assert not evidence_exists(
        evidence=["Revenue was $999 million."],
        source_text="Revenue was $100 million.",
    )


def test_evidence_whitespace_normalization():

    assert evidence_exists(
        evidence=["Revenue  $100 million"],
        source_text="Revenue     $100 million",
    )