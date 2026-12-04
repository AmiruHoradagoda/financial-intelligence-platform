
from pathlib import Path
from collections import Counter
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
            _normalize_page_orientation(page)
            text = page.get_text("text", sort=True)

            document_page = DocumentPage(
                document_id=document_id,
                source=path.name,
                page_number=page.number + 1,
                text=text,
            )

            pages.append(document_page)

    return pages

def _normalize_page_orientation(page: pymupdf.Page) -> None:
    """
    Ensures text on the page is horizontally oriented (left-to-right)
    before extraction, handling both rotated PDF pages and portrait pages
    containing sideways (90°/270°) landscape tables.
    """
    # 1. If the PDF page itself carries a rotation flag, normalize it to 0°
    if page.rotation != 0:
        page.set_rotation(0)

    # 2. Detect dominant text writing direction via span direction vectors
    # (1, 0) = horizontal LTR, (0, -1) = rotated 90° CCW, (0, 1) = rotated 90° CW, (-1, 0) = 180°
    text_dict = page.get_text("dict")
    direction_weights: Counter[tuple[int, int]] = Counter()

    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:  # skip non-text blocks
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            rounded_dir = (round(dx), round(dy))
            char_count = sum(
                len(span.get("text", "").strip())
                for span in line.get("spans", [])
            )
            if char_count > 0:
                direction_weights[rounded_dir] += char_count

    if not direction_weights:
        return

    dominant_dir, _ = direction_weights.most_common(1)[0]

    # Rotate page so dominant sideways text becomes horizontal (1, 0)
    rotation_map = {
        (0, -1): 90,   # sideways reading bottom-to-top -> rotate 90° CW
        (0, 1): 270,   # sideways reading top-to-bottom -> rotate 270° CW
        (-1, 0): 180,  # upside down -> rotate 180°
    }
    correction = rotation_map.get(dominant_dir, 0)
    if correction:
        page.set_rotation((page.rotation + correction) % 360)