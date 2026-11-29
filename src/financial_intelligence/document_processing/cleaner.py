
import re
import unicodedata

from financial_intelligence.document_processing.models import (
    DocumentPage,
)


def clean_pages(
    pages: list[DocumentPage],
    header_patterns: list[str] | None = None,
    footer_patterns: list[str] | None = None,
) -> list[DocumentPage]:

    return [
        clean_page(
            page,
            header_patterns,
            footer_patterns,
        )
        for page in pages
    ]


def clean_page(
    page: DocumentPage,
    header_patterns: list[str] | None = None,
    footer_patterns: list[str] | None = None,
) -> DocumentPage:

    cleaned_text = _clean_text(
        page.text,
        header_patterns,
        footer_patterns,
    )

    return page.model_copy(
        update={"text": cleaned_text}
    )


def _clean_text(
    text: str,
    header_patterns: list[str] | None = None,
    footer_patterns: list[str] | None = None,
) -> str:

    # Normalize Unicode
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove trailing whitespace
    text = "\n".join(
        line.rstrip()
        for line in text.split("\n")
    )

    # Normalize excessive horizontal whitespace
    text = re.sub(r"[ \t]{3,}", "  ", text)

    # Normalize excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove optional boundary noise
    text = _remove_boundary_noise(
        text,
        header_patterns,
        footer_patterns,
    )

    return text.strip("\n")


def _remove_boundary_noise(
    text: str,
    header_patterns: list[str] | None = None,
    footer_patterns: list[str] | None = None,
) -> str:

    lines = text.split("\n")

    def is_match(
        line: str,
        patterns: list[str],
    ) -> bool:

        return any(
            re.fullmatch(
                pattern,
                line.strip(),
                re.IGNORECASE,
            )
            for pattern in patterns
        )

    while lines and not lines[0].strip():
        lines.pop(0)

    while lines and not lines[-1].strip():
        lines.pop()

    if lines and is_match(
        lines[0],
        header_patterns or [],
    ):
        lines.pop(0)

    if lines and is_match(
        lines[-1],
        footer_patterns or [],
    ):
        lines.pop()

    return "\n".join(lines).strip("\n")
