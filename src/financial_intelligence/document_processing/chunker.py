from financial_intelligence.document_processing.models import (
    DocumentPage,
    DocumentChunk,
    FilingMetadata,
)

def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int = 1500,
    *,
    metadata: dict,
) -> list[DocumentChunk]:
    
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    filing_metadata = FilingMetadata.model_validate(metadata)

    if not pages:
        return []
    # Ensure all pages belong to the same document
    if any(
        page.document_id != pages[0].document_id
        or page.source != pages[0].source
        for page in pages
    ):
        raise ValueError("Pages must belong to one document")

    # Ensure pages are in the correct order
    if any(
        current.page_number >= following.page_number
        for current, following in zip(pages, pages[1:])
    ):
        raise ValueError("Pages must be in ascending order")
    
    document_text, page_spans = _build_document_text(pages)

    chunks: list[DocumentChunk] = []

    for start in range(0, len(document_text), chunk_size):

        end = min(
            start + chunk_size,
            len(document_text),
        )

        chunk_text = document_text[start:end]

        if not chunk_text.strip():
            continue

        page_start, page_end = _get_page_range(
            start,
            end,
            page_spans,
        )

        chunk = DocumentChunk(
            chunk_id=(
                f"{pages[0].document_id}"
                f"_chunk_{len(chunks) + 1:04d}"
            ),
            document_id=pages[0].document_id,
            source=pages[0].source,
            page_start=page_start,
            page_end=page_end,
            metadata=filing_metadata.model_copy(),
            text=chunk_text,
        )

        chunks.append(chunk)

    return chunks


def _build_document_text(
    pages: list[DocumentPage],
) -> tuple[str, list[tuple[int, int, int]]]:

    parts = []
    page_spans = []
    offset = 0

    for page in pages:

        if not page.text.strip():
            continue

        if parts:
            parts.append("\n\n")
            offset += 2

        start = offset

        parts.append(page.text)
        offset += len(page.text)

        end = offset

        page_spans.append(
            (start, end, page.page_number)
        )

    return "".join(parts), page_spans

def _get_page_range(
    chunk_start: int,
    chunk_end: int,
    page_spans: list[tuple[int, int, int]],
) -> tuple[int, int]:

    matching_pages = [
        page_number
        for start, end, page_number in page_spans
        if start < chunk_end and end > chunk_start
    ]

    return min(matching_pages), max(matching_pages)
