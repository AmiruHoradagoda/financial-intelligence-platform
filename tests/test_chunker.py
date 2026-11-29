
import pytest

from financial_intelligence.document_processing.models import (
    DocumentPage,
)

from financial_intelligence.document_processing.chunker import (
    chunk_pages,
)


def make_page(number: int, text: str) -> DocumentPage:

    return DocumentPage(
        document_id="test_doc",
        source="test.pdf",
        page_number=number,
        text=text,
    )


def test_fixed_size_chunking():

    pages = [
        make_page(1, "ABCDEFGHIJ")
    ]

    chunks = chunk_pages(pages, chunk_size=4)

    assert len(chunks) == 3

    assert [chunk.text for chunk in chunks] == [
        "ABCD",
        "EFGH",
        "IJ",
    ]


def test_cross_page_metadata():

    pages = [
        make_page(1, "ABCDE"),
        make_page(2, "FGHIJ"),
    ]

    chunks = chunk_pages(pages, chunk_size=8)

    assert chunks[0].text == "ABCDE\n\nF"

    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 2

    assert chunks[1].page_start == 2
    assert chunks[1].page_end == 2


def test_skip_empty_pages():

    pages = [
        make_page(1, ""),
        make_page(2, "Hello"),
    ]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    assert chunks[0].page_start == 2


def test_empty_document():

    assert chunk_pages([]) == []


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=0)


def test_preserve_content():

    pages = [
        make_page(1, "Revenue: $40,000"),
        make_page(2, "Loss: ($1,500)"),
    ]

    chunks = chunk_pages(pages, chunk_size=10)

    reconstructed = "".join(
        chunk.text for chunk in chunks
    )

    assert reconstructed == "\n\n".join(
        page.text for page in pages
    )
