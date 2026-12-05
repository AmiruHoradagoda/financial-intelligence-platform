"""Answer-only checkpoint inspection and explicit failed-answer recovery."""

from collections import defaultdict
from pathlib import Path

from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
)
from financial_intelligence.data_factory.pipeline import (
    is_complete_answer_batch,
    run_answer_pipeline,
)
from financial_intelligence.data_factory.question_recovery import (
    RECOVERY_INTERRUPTION_ERRORS,
    completed_question_ids,
)
from financial_intelligence.document_processing.models import DocumentChunk
from financial_intelligence.utils.config import ANSWER_MODEL
from financial_intelligence.utils.file_io import (
    load_jsonl_models,
    reconcile_jsonl_failures,
)
from financial_intelligence.utils.llm_client import GeminiClient


def completed_answer_ids(
    chunks: list[DocumentChunk],
    questions: list[GeneratedQuestion],
    pairs: list[GeneratedQAPair],
    expected_count: int = 10,
) -> set[str]:
    """Require complete questions and valid pairs aligned to the latest question data."""
    ready = completed_question_ids(chunks, questions, expected_count)
    grouped_questions, grouped_pairs = defaultdict(list), defaultdict(list)
    for question in questions:
        grouped_questions[question.chunk_id].append(question)
    for pair in pairs:
        grouped_pairs[pair.chunk_id].append(pair)
    return {
        chunk.chunk_id
        for chunk in chunks
        if chunk.chunk_id in ready
        and is_complete_answer_batch(
            grouped_pairs[chunk.chunk_id],
            grouped_questions[chunk.chunk_id],
            chunk,
            expected_count,
        )
    }


def reconcile_answer_failures(
    chunks: list[DocumentChunk],
    questions_path: str | Path,
    qa_path: str | Path,
    dlq_path: str | Path,
    expected_count: int = 10,
    *,
    write: bool = False,
) -> tuple[set[str], list[dict]]:
    """Inspect the answer DLQ; reconciliation writes require explicit opt-in."""
    questions = load_jsonl_models(questions_path, GeneratedQuestion, missing_ok=True)
    pairs = load_jsonl_models(qa_path, GeneratedQAPair, missing_ok=True)
    complete = completed_answer_ids(chunks, questions, pairs, expected_count)
    return reconcile_jsonl_failures(dlq_path, complete, write=write)


def recover_failed_answers(
    chunks: list[DocumentChunk],
    llm: GeminiClient,
    questions_path: str | Path,
    qa_path: str | Path,
    dlq_path: str | Path,
    model: str = ANSWER_MODEL,
    expected_count: int = 10,
) -> dict:
    """Retry answer-ready failures without generating or writing questions.

    The caller explicitly opts in and owns/closes the client. Unknown failures
    and failures blocked by missing questions remain in the active DLQ.
    """
    if expected_count <= 0:
        raise ValueError("Expected count must be positive")
    lookup = {chunk.chunk_id: chunk for chunk in chunks}
    if len(lookup) != len(chunks):
        raise ValueError("Duplicate source chunk IDs")
    questions = load_jsonl_models(questions_path, GeneratedQuestion, missing_ok=True)
    ready = completed_question_ids(chunks, questions, expected_count)
    resolved_before, failures = reconcile_answer_failures(
        chunks,
        questions_path,
        qa_path,
        dlq_path,
        expected_count,
        write=True,
    )
    failure_ids = {record["chunk_id"] for record in failures}
    unknown = sorted(failure_ids - lookup.keys())
    blocked = sorted((failure_ids & lookup.keys()) - ready)
    pending = [
        lookup[record["chunk_id"]]
        for record in failures
        if record["chunk_id"] in lookup and record["chunk_id"] in ready
    ]
    interruption = None
    try:
        if pending:
            run_answer_pipeline(
                chunks=pending,
                questions=questions,
                llm=llm,
                output_path=qa_path,
                dlq_path=dlq_path,
                model=model,
                expected_count=expected_count,
            )
    except RECOVERY_INTERRUPTION_ERRORS as error:
        interruption = {
            "type": type(error).__name__,
            "code": getattr(error, "code", None),
        }
    finally:
        resolved_after, remaining = reconcile_answer_failures(
            chunks,
            questions_path,
            qa_path,
            dlq_path,
            expected_count,
            write=True,
        )
    return {
        "resolved_before": sorted(resolved_before),
        "resolved_after": sorted(resolved_after),
        "retried_chunk_ids": [chunk.chunk_id for chunk in pending],
        "unknown_chunk_ids": unknown,
        "blocked_chunk_ids": blocked,
        "remaining_failures": remaining,
        "interruption": interruption,
    }
