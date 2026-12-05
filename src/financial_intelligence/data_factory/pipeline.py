import json
from collections import defaultdict
from pathlib import Path

from financial_intelligence.data_factory.answer_generator import (
    InsufficientContextError,
    generate_answers,
)
from financial_intelligence.data_factory.dataset_validator import (
    validate_dataset,
)
from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
)
from financial_intelligence.document_processing.models import (
    DocumentChunk,
)
from financial_intelligence.utils.config import ANSWER_MODEL
from financial_intelligence.utils.file_io import (
    read_jsonl,
    write_jsonl_atomic,
)
from financial_intelligence.utils.llm_client import GeminiClient


def run_answer_pipeline(
    chunks: list[DocumentChunk],
    questions: list[GeneratedQuestion],
    llm: GeminiClient,
    output_path: str | Path,
    dlq_path: str | Path,
    model: str = ANSWER_MODEL,
    expected_count: int = 10,
) -> None:

    output_file = Path(output_path)

    if expected_count <= 0:
        raise ValueError("Expected count must be positive")

    if len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Duplicate input question IDs")

    questions_by_chunk = defaultdict(list)

    for question in questions:
        questions_by_chunk[question.chunk_id].append(question)

    saved_pairs: list[GeneratedQAPair] = []

    if output_file.exists():
        saved_pairs = [
            GeneratedQAPair.model_validate(record)
            for record in read_jsonl(output_file)
        ]

    pairs_by_chunk = defaultdict(list)

    for pair in saved_pairs:
        pairs_by_chunk[pair.chunk_id].append(pair)

    total_chunks = len(chunks)

    for index, chunk in enumerate(chunks, start=1):

        chunk_id = chunk.chunk_id

        chunk_questions = questions_by_chunk[chunk_id]
        existing_pairs = pairs_by_chunk[chunk_id]

        if len(chunk_questions) != expected_count:

            error = ValueError(
                f"Expected {expected_count} questions, "
                f"received {len(chunk_questions)}"
            )

            _log_failure(dlq_path, chunk_id, error)

            print(
                f"[{index}/{total_chunks}] "
                f"[MISSING QUESTIONS] {chunk_id}"
            )

            continue

        if _is_complete_batch(
            pairs=existing_pairs,
            questions=chunk_questions,
            chunk=chunk,
            expected_count=expected_count,
        ):

            print(
                f"[{index}/{total_chunks}] "
                f"[SKIPPED] {chunk_id}"
            )

            continue

        try:

            new_pairs = generate_answers(
                chunk=chunk,
                questions=chunk_questions,
                llm=llm,
                model=model,
                expected_count=expected_count,
            )

            if not _is_complete_batch(
                pairs=new_pairs,
                questions=chunk_questions,
                chunk=chunk,
                expected_count=expected_count,
            ):
                raise ValueError(
                    "Generated batch failed validation"
                )

        except (ValueError, RuntimeError, InsufficientContextError) as error:

            _log_failure(
                dlq_path=dlq_path,
                chunk_id=chunk_id,
                error=error,
            )

            print(
                f"[{index}/{total_chunks}] "
                f"[FAILED] {chunk_id}: {error}"
            )

            continue

        checkpoint = [
            pair
            for pair in saved_pairs
            if pair.chunk_id != chunk_id
        ] + new_pairs

        write_jsonl_atomic(
            checkpoint,
            output_file,
        )

        saved_pairs = checkpoint
        pairs_by_chunk[chunk_id] = new_pairs

        print(
            f"[{index}/{total_chunks}] "
            f"[SUCCESS] {chunk_id}: "
            f"{len(new_pairs)} Q/A pairs"
        )


def _log_failure(
    dlq_path: str | Path,
    chunk_id: str,
    error: Exception,
) -> None:

    path = Path(dlq_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "chunk_id": chunk_id,
        "error_type": type(error).__name__,
        "error": str(error),
    }

    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


def is_complete_answer_batch(
    pairs: list[GeneratedQAPair],
    questions: list[GeneratedQuestion],
    chunk: DocumentChunk,
    expected_count: int = 10,
) -> bool:
    """Check batch size, IDs, source grounding, and alignment with current questions."""

    if len(questions) != expected_count or len(pairs) != expected_count:
        return False

    question_ids = {question.question_id for question in questions}
    pair_ids = {pair.question_id for pair in pairs}

    if len(question_ids) != expected_count or pair_ids != question_ids:
        return False

    results = validate_dataset(
        pairs=pairs,
        chunks=[chunk],
        questions=questions,
    )

    return len(results) == expected_count and all(
        result.status != "FAIL" for result in results
    )

# Retain the existing private name for callers and legacy notebooks.
_is_complete_batch = is_complete_answer_batch
