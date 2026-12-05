import re
from financial_intelligence.data_factory.models import (
    GeneratedQuestion,
    AnswerDraft,
    AnswerBatch,
    GeneratedQAPair,
)

from financial_intelligence.data_factory.prompts import (
    build_answer_prompt,
)

from financial_intelligence.document_processing.models import (
    DocumentChunk,
)

from financial_intelligence.utils.config import (
    ANSWER_MODEL,
)

from financial_intelligence.utils.llm_client import (
    GeminiClient,
)


def generate_answers(
    chunk: DocumentChunk,
    questions: list[GeneratedQuestion],
    llm: GeminiClient,
    model: str = ANSWER_MODEL,
    expected_count: int = 10,
    max_retries: int = 3,
) -> list[GeneratedQAPair]:

    _validate_input_questions(
        chunk=chunk,
        questions=questions,
        expected_count=expected_count,
    )

    if max_retries <= 0:
        raise ValueError(
            "Maximum attempts must be positive"
        )

    base_prompt = build_answer_prompt(
        chunk=chunk,
        questions=questions,
    )

    last_error = ""

    for _attempt in range(max_retries):

        current_prompt = base_prompt

        if last_error:
            current_prompt += (
                "\n\nPREVIOUS ATTEMPT FAILED VALIDATION:\n"
                f"{last_error}\n"
                "Correct these issues and return a complete "
                "grounded answer batch."
            )

        try:
            batch = llm.generate_structured(
                prompt=current_prompt,
                model=model,
                schema=AnswerBatch,
                max_output_tokens=8192,
            )

            answers_by_id = _validate_answers(
                batch=batch,
                questions=questions,
                chunk_text=chunk.text,
            )

        except (ValueError, InsufficientContextError) as error:
            last_error = str(error)
            continue

        return [
            GeneratedQAPair(
                question_id=question.question_id,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                source=chunk.source,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                category=question.category,
                question=question.question,
                answer=answers_by_id[
                    question.question_id
                ].answer.strip(),
                question_evidence=question.evidence,
                answer_evidence=answers_by_id[
                    question.question_id
                ].evidence,
            )
            for question in questions
            if question.question_id in answers_by_id
        ]

    raise RuntimeError(
        f"Answer generation failed for {chunk.chunk_id}: "
        f"{last_error}"
    )

def _validate_input_questions(
    chunk: DocumentChunk,
    questions: list[GeneratedQuestion],
    expected_count: int,
) -> None:

    if expected_count <= 0:
        raise ValueError(
            "Expected count must be positive"
        )

    if len(questions) != expected_count:
        raise ValueError(
            f"Expected {expected_count} questions, "
            f"received {len(questions)}"
        )

    if any(
        question.chunk_id != chunk.chunk_id
        for question in questions
    ):
        raise ValueError(
            "Questions belong to different chunks"
        )

    question_ids = {
        question.question_id
        for question in questions
    }

    if len(question_ids) != len(questions):
        raise ValueError("Duplicate question IDs")

    if any(
        not question.question_id.strip()
        or not question.question.strip()
        for question in questions
    ):
        raise ValueError("Empty question or question ID")

def _normalize_text(text: str, *, ignore_pipes: bool = True) -> str:
    cleaned = re.sub(r"-\s*\n\s*", "-", text)
    cleaned = re.sub(r"\n\s*\d{1,4}\s*\n", " ", cleaned)
    cleaned = cleaned.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    if ignore_pipes:
        cleaned = cleaned.replace("|", " ")
    return " ".join(cleaned.split())

def _validate_answers(
    batch: AnswerBatch,
    questions: list[GeneratedQuestion],
    chunk_text: str,
) -> dict[str, AnswerDraft]:

    expected_ids = {
        question.question_id
        for question in questions
    }

    received_ids = [
        item.question_id
        for item in batch.answers
    ]

    received_id_set = set(received_ids)

    if len(received_ids) != len(received_id_set):
        raise ValueError("Duplicate answer IDs")

    missing_ids = expected_ids - received_id_set
    unknown_ids = received_id_set - expected_ids

    if missing_ids or unknown_ids:
        raise ValueError(
            f"Missing IDs: {sorted(missing_ids)}; "
            f"Unknown IDs: {sorted(unknown_ids)}"
        )

    normalized_chunk = _normalize_text(chunk_text)

    insufficient_ids = []
    validated_answers = {}

    for item in batch.answers:

        if item.status == "insufficient_context":

            if item.answer.strip() or item.evidence:
                raise ValueError(
                    f"Invalid insufficient-context response: "
                    f"{item.question_id}"
                )

            insufficient_ids.append(item.question_id)
            continue

        if not item.answer.strip():
            raise ValueError(
                f"Empty answer: {item.question_id}"
            )

        if not item.evidence:
            raise ValueError(
                f"Missing evidence: {item.question_id}"
            )

        for quote in item.evidence:

            normalized_quote = _normalize_text(quote)

            if (
                not normalized_quote
                or normalized_quote not in normalized_chunk
            ):
                raise ValueError(
                    f"Invalid evidence for "
                    f"{item.question_id}: {quote}"
                )

        validated_answers[item.question_id] = item

    if insufficient_ids:
        raise InsufficientContextError(
            f"Questions marked insufficient_context: {insufficient_ids}. "
            "Every question was generated from <source>; re-read <source> carefully "
            "and answer all 10 questions using only facts explicitly stated in <source>."
        )
    if not validated_answers:
        raise InsufficientContextError(
            f"All questions lacked sufficient context: {insufficient_ids}"
        )

    return validated_answers

class InsufficientContextError(RuntimeError):
    """One or more questions cannot be answered from the chunk."""
