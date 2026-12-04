import re

from collections import Counter
from decimal import Decimal

from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
    ValidationResult,
)

from financial_intelligence.document_processing.models import (
    DocumentChunk,
)


# Validate an individual Q/A pair
def validate_qa_pair(
    pair: GeneratedQAPair,
    chunk: DocumentChunk | None,
    original_question: GeneratedQuestion | None,
) -> ValidationResult:

    errors = []
    warnings = []

    # 1. Required fields
    if not pair.question_id.strip():
        errors.append("EMPTY_QUESTION_ID")

    if not pair.question.strip():
        errors.append("EMPTY_QUESTION")

    if not pair.answer.strip():
        errors.append("EMPTY_ANSWER")

    # 2. Verify the original question
    if original_question is None:

        errors.append("UNKNOWN_QUESTION_ID")

    else:

        if (
            pair.question != original_question.question
            or pair.category != original_question.category
            or pair.chunk_id != original_question.chunk_id
            or pair.question_evidence != original_question.evidence
        ):
            errors.append("QUESTION_DATA_MISMATCH")

    # 3. Verify source and evidence
    if chunk is None:

        errors.append("UNKNOWN_CHUNK")

    else:

        if (
            pair.chunk_id != chunk.chunk_id
            or pair.document_id != chunk.document_id
            or pair.source != chunk.source
            or pair.page_start != chunk.page_start
            or pair.page_end != chunk.page_end
        ):
            errors.append("SOURCE_METADATA_MISMATCH")

        if not evidence_exists(
            pair.question_evidence,
            chunk.text,
            ignore_pipes=True,
        ):
            errors.append("INVALID_QUESTION_EVIDENCE")

        if not evidence_exists(
            pair.answer_evidence,
            chunk.text,
            ignore_pipes=True,
        ):
            errors.append("INVALID_ANSWER_EVIDENCE")

        # 4. Numerical screening (Chunk text + Metadata numbers allowed)
        metadata_text = f"{chunk.metadata.fiscal_year} {chunk.metadata.period_end_date or ''}"
        unverified_numbers = find_unverified_numbers(
            answer=pair.answer,
            source_text=f"{chunk.text} {metadata_text}",
        )

        if unverified_numbers:
            values = ", ".join(
                str(value)
                for value in sorted(unverified_numbers)
            )

            warnings.append(
                f"UNVERIFIED_NUMERIC_VALUES: {values}"
            )

    # 5. Context-dependent questions
    if re.search(
        r"\b(?:this excerpt|the above text|"
        r"the provided text|the provided data|"
        r"the provided table)\b",
        pair.question,
        flags=re.IGNORECASE,
    ):
        warnings.append("CONTEXT_DEPENDENT_QUESTION")

    # 6. Determine status
    status = (
        "FAIL" if errors
        else "REVIEW" if warnings
        else "PASS_INITIAL_CHECKS"
    )

    return ValidationResult(
        question_id=pair.question_id,
        chunk_id=pair.chunk_id,
        status=status,
        errors=errors,
        warnings=warnings,
    )


def validate_dataset(
    pairs: list[GeneratedQAPair],
    chunks: list[DocumentChunk],
    questions: list[GeneratedQuestion],
) -> list[ValidationResult]:

    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    question_lookup = {
        question.question_id: question
        for question in questions
    }

    if len(chunk_lookup) != len(chunks):
        raise ValueError("Duplicate source chunk IDs")

    if len(question_lookup) != len(questions):
        raise ValueError("Duplicate original question IDs")

    id_counts = Counter(
        pair.question_id for pair in pairs
    )

    question_counts = Counter(
        normalize_text(pair.question).casefold()
        for pair in pairs
    )

    results = []

    for pair in pairs:

        result = validate_qa_pair(
            pair=pair,
            chunk=chunk_lookup.get(pair.chunk_id),
            original_question=question_lookup.get(
                pair.question_id
            ),
        )

        if id_counts[pair.question_id] > 1:
            result.errors.append(
                "DUPLICATE_QUESTION_ID"
            )

        question_key = normalize_text(
            pair.question
        ).casefold()

        if question_counts[question_key] > 1:
            result.warnings.append(
                "DUPLICATE_QUESTION_TEXT"
            )

        if result.errors:
            result.status = "FAIL"
        elif result.warnings:
            result.status = "REVIEW"
        else:
            result.status = "PASS_INITIAL_CHECKS"

        results.append(result)

    return results

# =================== Implement numerical screening=========================
NUMBER_PATTERN = re.compile(
    r"\d+(?:,\d{3})*(?:\.\d+)?"
)

def extract_numbers(text: str) -> set[Decimal]:

    return {
        Decimal(match.replace(",", ""))
        for match in NUMBER_PATTERN.findall(text)
    }

def find_unverified_numbers(
    answer: str,
    source_text: str,
) -> set[Decimal]:

    answer_numbers = extract_numbers(answer)
    source_numbers = extract_numbers(source_text)

    return answer_numbers - source_numbers

#================ Implement grounding validation ===============================
def normalize_text(text: str) -> str:
    cleaned = re.sub(r"-\s*\n\s*", "-", text)
    cleaned = re.sub(r"\n\s*\d{1,4}\s*\n", " ", cleaned)
    cleaned = cleaned.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(cleaned.split())


def evidence_exists(
    evidence: list[str],
    source_text: str,
    *,
    ignore_pipes: bool = False,
) -> bool:

    def normalize(text: str) -> str:

        if ignore_pipes:
            text = text.replace("|", " ")

        return normalize_text(text)

    normalized_source = normalize(source_text)

    if not evidence:
        return False

    return all(
        normalize(quote)
        and normalize(quote) in normalized_source
        for quote in evidence
    )