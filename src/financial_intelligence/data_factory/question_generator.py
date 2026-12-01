import re
from financial_intelligence.data_factory.models import (
    QuestionBatch,
    GeneratedQuestion,
)

from financial_intelligence.data_factory.prompts import (
    build_question_prompt,
)

from financial_intelligence.document_processing.models import (
    DocumentChunk,
)

from financial_intelligence.utils.llm_client import (
    GeminiClient,
)

from financial_intelligence.utils.config import (
    QUESTION_MODEL,
)


def generate_questions(
    chunk: DocumentChunk,
    llm: GeminiClient,
    model: str = QUESTION_MODEL,
    num_questions: int = 10,
) -> list[GeneratedQuestion]:

    if num_questions <= 0:
        raise ValueError(
            "Number of questions must be positive"
        )

    prompt = build_question_prompt(
        chunk=chunk.model_dump(mode="json"),
        num_questions=num_questions,
    )
    # Read the company name from the validated chunk metadata.
    company_name = chunk.metadata.company_name

    # Allow two total attempts when generation or validation raises ValueError.
    for attempt in range(2):
        try:
            batch = llm.generate_structured(
                prompt=prompt,
                model=model,
                schema=QuestionBatch,
                max_output_tokens=4096,
            )

            _validate_questions(
                batch=batch,
                chunk_text=chunk.text,
                expected_count=num_questions,
                company_name=company_name,
            )
            break
        except ValueError:
            # Propagate the error if the second attempt also fails.
            if attempt == 1:
                raise

    return [
        GeneratedQuestion(
            question_id=(
                f"{chunk.chunk_id}_q{index:02d}"
            ),
            chunk_id=chunk.chunk_id,
            question=item.question.strip(),
            category=item.category,
            evidence=item.evidence,
        )
        for index, item in enumerate(
            batch.questions,
            start=1,
        )
    ]



def _validate_questions(
    batch: QuestionBatch,
    chunk_text: str,
    expected_count: int,
    company_name: str | None = None,
) -> None:

    if len(batch.questions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} questions, "
            f"received {len(batch.questions)}"
        )

    seen_questions = set()
    normalized_chunk = _normalize_text(chunk_text)

    for item in batch.questions:

        # Replace generic company references with the filing's company name.
        if company_name:
            item.question = re.sub(
                r"\bthe company's\b",
                lambda match: f"{company_name}'s",
                item.question,
                flags=re.IGNORECASE,
            )
            item.question = re.sub(
                r"\bthe company\b",
                lambda match: company_name,
                item.question,
                flags=re.IGNORECASE,
            )

        question = _normalize_text(item.question)

        if not question:
            raise ValueError("Empty question detected")
        
        # Reject relative time expressions while preserving common financial terms.
        if re.search(
            r"\b(?:currently|today|now|recently|"
            r"current(?!\s+(?:assets|liabilities|ratios?)\b))\b",
            question,
            flags=re.IGNORECASE,
        ):
            raise ValueError(f"Relative time expression: {question}")
        question_key = question.casefold()

        if question_key in seen_questions:
            raise ValueError(
                f"Duplicate question: {question}"
            )

        seen_questions.add(question_key)

        if not item.evidence:
            raise ValueError(
                f"Missing evidence: {question}"
            )

        for evidence in item.evidence:

            normalized_evidence = _normalize_text(evidence)

            if (
                not normalized_evidence
                or normalized_evidence not in normalized_chunk
            ):
                raise ValueError(
                    f"Invalid source evidence: {evidence}"
                )
            
def _normalize_text(text: str) -> str:
    """
    Normalizes whitespace and strips table pipe delimiters ('|') so extracted
    evidence strings match reliably against chunk text regardless of formatting.
    """
    # Replace Markdown/PDF table column separators with spaces to prevent false-negative substring checks
    cleaned = text.replace("|", " ")
    return " ".join(cleaned.split())


