"""Question checkpoint inspection and explicit, single-writer DLQ recovery."""

from collections import defaultdict
from pathlib import Path

import httpx
from google.genai import errors as genai_errors

from financial_intelligence.data_factory.models import GeneratedQuestion
from financial_intelligence.data_factory.question_generator import (
    is_complete_question_batch,
    run_batch_pipeline,
)
from financial_intelligence.document_processing.models import DocumentChunk
from financial_intelligence.utils.config import QUESTION_MODEL
from financial_intelligence.utils.file_io import (
    load_jsonl_models,
    reconcile_jsonl_failures,
)
from financial_intelligence.utils.llm_client import GeminiClient

# The installed GenAI SDK may use either HTTPX transport implementation.
RECOVERY_INTERRUPTION_ERRORS = (
    genai_errors.APIError,
    httpx.TransportError,
    ConnectionError,
    TimeoutError,
)
try:
    import httpx2
except ImportError:
    pass
else:
    RECOVERY_INTERRUPTION_ERRORS += (httpx2.TransportError,)


def completed_question_ids(
    chunks: list[DocumentChunk],
    questions: list[GeneratedQuestion],
    expected_count: int = 10,
) -> set[str]:
    """Find saved batches with the expected IDs and valid questions/evidence."""
    grouped = defaultdict(list)
    for question in questions:
        grouped[question.chunk_id].append(question)
    return {
        chunk.chunk_id
        for chunk in chunks
        if is_complete_question_batch(chunk, grouped[chunk.chunk_id], expected_count)
    }


def reconcile_question_failures(
    chunks: list[DocumentChunk],
    questions_path: str | Path,
    dlq_path: str | Path,
    expected_count: int = 10,
    *,
    write: bool = False,
) -> tuple[set[str], list[dict]]:
    """Inspect resolved failures; write a deduplicated active DLQ only on opt-in."""
    questions = load_jsonl_models(questions_path, GeneratedQuestion, missing_ok=True)
    complete = completed_question_ids(chunks, questions, expected_count)
    return reconcile_jsonl_failures(dlq_path, complete, write=write)


def recover_failed_questions(
    chunks: list[DocumentChunk],
    llm: GeminiClient,
    questions_path: str | Path,
    dlq_path: str | Path,
    model: str = QUESTION_MODEL,
    expected_count: int = 10,
) -> dict:
    """Retry only known unresolved failures and reconcile even after interruption.

    This is a mutating operation. The caller opts in and owns/closes the client.
    API/network interruptions stop the run while preserving saved checkpoints.
    """
    if expected_count <= 0:
        raise ValueError("Expected count must be positive")
    lookup = {chunk.chunk_id: chunk for chunk in chunks}
    if len(lookup) != len(chunks):
        raise ValueError("Duplicate source chunk IDs")
    resolved_before, failures = reconcile_question_failures(
        chunks,
        questions_path,
        dlq_path,
        expected_count,
        write=True,
    )
    pending = [
        lookup[record["chunk_id"]]
        for record in failures
        if record["chunk_id"] in lookup
    ]
    unknown = sorted({record["chunk_id"] for record in failures} - lookup.keys())
    interruption = None
    try:
        if pending:
            run_batch_pipeline(
                chunks=pending,
                llm=llm,
                output_path=str(questions_path),
                dlq_path=str(dlq_path),
                model=model,
                num_questions=expected_count,
            )
    except RECOVERY_INTERRUPTION_ERRORS as error:
        # Do not expose request headers, credentials, or API response payloads.
        interruption = {
            "type": type(error).__name__,
            "code": getattr(error, "code", None),
        }
    finally:
        resolved_after, remaining = reconcile_question_failures(
            chunks,
            questions_path,
            dlq_path,
            expected_count,
            write=True,
        )
    return {
        "resolved_before": sorted(resolved_before),
        "resolved_after": sorted(resolved_after),
        "retried_chunk_ids": [chunk.chunk_id for chunk in pending],
        "unknown_chunk_ids": unknown,
        "remaining_failures": remaining,
        "interruption": interruption,
    }
