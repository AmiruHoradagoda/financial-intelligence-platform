
from pathlib import Path

import pymupdf

from financial_intelligence.document_processing.models import (
    DocumentPage,
)


def load_pdf(
    file_path: str | Path,
    document_id: str,
) -> list[DocumentPage]:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {path}")

    pages: list[DocumentPage] = []

    with pymupdf.open(path) as document:

        for page in document:

            text = page.get_text("text", sort=True)

            document_page = DocumentPage(
                document_id=document_id,
                source=path.name,
                page_number=page.number + 1,
                text=text,
            )

            pages.append(document_page)

    return pages
