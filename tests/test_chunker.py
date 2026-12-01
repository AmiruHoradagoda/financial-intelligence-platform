
import pytest
from pydantic import ValidationError

from financial_intelligence.document_processing.models import (
    DocumentPage,
)

from financial_intelligence.document_processing.chunker import (
    chunk_pages,
)


@pytest.fixture
def metadata():
    return {
        "company_name": "Example",
        "legal_name": "Example Inc.",
        "fiscal_year": "FY2024",
        "period_end_date": "December 31, 2024",
    }


def make_page(number: int, text: str) -> DocumentPage:

    return DocumentPage(
        document_id="test_doc",
        source="test.pdf",
        page_number=number,
        text=text,
    )


def test_fixed_size_chunking(metadata):

    pages = [
        make_page(1, "ABCDEFGHIJ")
    ]

    chunks = chunk_pages(pages, chunk_size=4, metadata=metadata)

    assert len(chunks) == 3

    assert [chunk.text for chunk in chunks] == [
        "ABCD",
        "EFGH",
        "IJ",
    ]


def test_cross_page_metadata(metadata):

    pages = [
        make_page(1, "ABCDE"),
        make_page(2, "FGHIJ"),
    ]

    chunks = chunk_pages(pages, chunk_size=8, metadata=metadata)

    assert chunks[0].text == "ABCDE\n\nF"

    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2

    assert chunks[1].page_start == 2
    assert chunks[1].page_end == 2


def test_skip_empty_pages(metadata):

    pages = [
        make_page(1, ""),
        make_page(2, "Hello"),
    ]

    chunks = chunk_pages(pages, metadata=metadata)

    assert len(chunks) == 1
    assert chunks[0].page_start == 2


def test_empty_document(metadata):

    assert chunk_pages([], metadata=metadata) == []


def test_invalid_chunk_size(metadata):

    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=0, metadata=metadata)


def test_preserve_content(metadata):

    pages = [
        make_page(1, "Revenue: $40,000"),
        make_page(2, "Loss: ($1,500)"),
    ]

    chunks = chunk_pages(pages, chunk_size=10, metadata=metadata)

    reconstructed = "".join(
        chunk.text for chunk in chunks
    )

    assert reconstructed == "\n\n".join(
        page.text for page in pages
    )


@pytest.mark.parametrize("empty_document", [False, True])
@pytest.mark.parametrize(
    "field",
    ["company_name", "legal_name", "fiscal_year", "period_end_date"],
)
@pytest.mark.parametrize("invalid_value", [None, ""])
def test_reject_invalid_metadata(metadata, field, invalid_value, empty_document):
    metadata[field] = invalid_value
    pages = [] if empty_document else [make_page(1, "Revenue increased.")]
    with pytest.raises(ValidationError) as exc:
        chunk_pages(pages, metadata=metadata)
    assert any(error["loc"] == (field,) for error in exc.value.errors())


@pytest.mark.parametrize(
    "field",
    ["company_name", "legal_name", "fiscal_year", "period_end_date"],
)
def test_reject_missing_metadata_field(metadata, field):
    del metadata[field]
    with pytest.raises(ValidationError):
        chunk_pages([make_page(1, "Revenue increased.")], metadata=metadata)


def test_chunk_metadata_serialization(metadata):
    chunks = chunk_pages([make_page(1, "ABCDEFGHIJ")], chunk_size=4, metadata=metadata)
    assert all(chunk.model_dump(mode="json")["metadata"] == metadata for chunk in chunks)
    chunks[0].metadata.company_name = "Changed"
    assert chunks[1].metadata.company_name == "Example"
    assert metadata["company_name"] == "Example"
