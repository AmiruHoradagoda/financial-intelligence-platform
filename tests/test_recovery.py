from unittest.mock import Mock, patch

import httpx
import pytest
from google.genai import errors as genai_errors

from financial_intelligence.data_factory.answer_recovery import (
    completed_answer_ids,
    reconcile_answer_failures,
    recover_failed_answers,
)
from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
)
from financial_intelligence.data_factory.question_recovery import (
    completed_question_ids,
    reconcile_question_failures,
    recover_failed_questions,
)
from financial_intelligence.document_processing.models import DocumentChunk
from financial_intelligence.utils.file_io import (
    load_jsonl_models,
    read_jsonl,
    write_jsonl_atomic,
)


@pytest.fixture
def chunk():
    return DocumentChunk(
        chunk_id="example_chunk_0001",
        document_id="example",
        source="example.pdf",
        page_start=1,
        page_end=1,
        text="\n".join(f"Segment {i} revenue was ${i} million." for i in range(1, 11)),
        metadata={
            "company_name": "Example",
            "legal_name": "Example Inc.",
            "fiscal_year": "FY2024",
            "period_end_date": "December 31, 2024",
        },
    )


def questions_for(chunk):
    return [
        GeneratedQuestion(
            question_id=f"{chunk.chunk_id}_q{i:02d}",
            chunk_id=chunk.chunk_id,
            category="hard_fact",
            question=f"What was Example's segment {i} revenue in FY2024?",
            evidence=[f"Segment {i} revenue was ${i} million."],
        )
        for i in range(1, 11)
    ]


def pairs_for(chunk, questions):
    return [
        GeneratedQAPair(
            question_id=q.question_id,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source=chunk.source,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            category=q.category,
            question=q.question,
            answer=q.evidence[0],
            question_evidence=q.evidence,
            answer_evidence=q.evidence,
        )
        for q in questions
    ]


def paths(tmp_path):
    return (
        tmp_path / "questions.jsonl",
        tmp_path / "pairs.jsonl",
        tmp_path / "failures.jsonl",
    )


def test_question_recovery_skips_completed_and_deduplicates(chunk, tmp_path):
    questions_path, _, dlq = paths(tmp_path)
    write_jsonl_atomic(questions_for(chunk), questions_path)
    write_jsonl_atomic(
        [
            {"chunk_id": chunk.chunk_id, "error": "old"},
            {"chunk_id": chunk.chunk_id, "error": "latest"},
            {"chunk_id": "unknown", "error": "first"},
            {"chunk_id": "unknown", "error": "latest unknown"},
        ],
        dlq,
    )
    before = questions_path.read_bytes()
    dlq_before = dlq.read_bytes()
    resolved, remaining = reconcile_question_failures([chunk], questions_path, dlq)
    assert resolved == {chunk.chunk_id}
    assert remaining == [{"chunk_id": "unknown", "error": "latest unknown"}]
    assert dlq.read_bytes() == dlq_before  # Default inspection is read-only.
    with patch(
        "financial_intelligence.data_factory.question_recovery.run_batch_pipeline"
    ) as runner:
        report = recover_failed_questions([chunk], Mock(), questions_path, dlq)
    runner.assert_not_called()
    assert report["unknown_chunk_ids"] == ["unknown"]
    assert read_jsonl(dlq) == remaining
    assert questions_path.read_bytes() == before


def test_question_completeness_checks_expected_ids_and_validation(chunk):
    questions = questions_for(chunk)
    assert completed_question_ids([chunk], questions) == {chunk.chunk_id}
    invalid_id = [q.model_copy() for q in questions]
    invalid_id[0].question_id = "wrong_q01"
    assert not completed_question_ids([chunk], invalid_id)
    invalid_evidence = [q.model_copy() for q in questions]
    invalid_evidence[0].evidence = ["Fabricated revenue of $999 million."]
    assert not completed_question_ids([chunk], invalid_evidence)


def test_question_recovery_removes_only_successes(chunk, tmp_path):
    question_path, _, dlq = paths(tmp_path)
    unresolved = chunk.model_copy(update={"chunk_id": "example_chunk_0002"})
    write_jsonl_atomic(
        [
            {"chunk_id": chunk.chunk_id, "error": "old"},
            {"chunk_id": unresolved.chunk_id, "error": "still fails"},
            {"chunk_id": "unknown", "error": "investigate"},
        ],
        dlq,
    )

    def run(**kwargs):
        write_jsonl_atomic(questions_for(chunk), question_path)

    with patch(
        "financial_intelligence.data_factory.question_recovery.run_batch_pipeline",
        side_effect=run,
    ):
        report = recover_failed_questions(
            [chunk, unresolved], Mock(), question_path, dlq
        )
    assert report["resolved_after"] == [chunk.chunk_id]
    assert {row["chunk_id"] for row in read_jsonl(dlq)} == {
        unresolved.chunk_id,
        "unknown",
    }


@pytest.mark.parametrize(
    "interruption",
    [
        genai_errors.APIError(429, {"error": {"message": "quota"}}),
        httpx.ConnectError("offline"),
        KeyboardInterrupt(),
    ],
)
def test_question_interruption_reconciles_completed_checkpoints(
    chunk, tmp_path, interruption
):
    question_path, _, dlq = paths(tmp_path)
    other = chunk.model_copy(update={"chunk_id": "example_chunk_0002"})
    write_jsonl_atomic(
        [{"chunk_id": chunk.chunk_id}, {"chunk_id": other.chunk_id}], dlq
    )

    def run(**kwargs):
        write_jsonl_atomic(questions_for(chunk), question_path)
        raise interruption

    with patch(
        "financial_intelligence.data_factory.question_recovery.run_batch_pipeline",
        side_effect=run,
    ):
        if isinstance(interruption, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                recover_failed_questions([chunk, other], Mock(), question_path, dlq)
        else:
            report = recover_failed_questions(
                [chunk, other], Mock(), question_path, dlq
            )
            assert report["interruption"]["type"] == type(interruption).__name__
    assert len(read_jsonl(question_path)) == 10
    assert [row["chunk_id"] for row in read_jsonl(dlq)] == [other.chunk_id]


def test_answer_recovery_skips_valid_completed_batches(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    write_jsonl_atomic(pairs_for(chunk, questions), qa_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}] * 2, dlq)
    before = qa_path.read_bytes()
    with patch(
        "financial_intelligence.data_factory.answer_recovery.run_answer_pipeline"
    ) as runner:
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    runner.assert_not_called()
    assert report["resolved_before"] == [chunk.chunk_id]
    assert read_jsonl(dlq) == []
    assert qa_path.read_bytes() == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "What segment revenue did Example disclose in FY2024?"),
        ("category", "strategic_summary"),
        ("evidence", ["Segment 2 revenue was $2 million."]),
        ("question_id", "incorrect_id"),
    ],
)
def test_stale_answers_do_not_count_as_complete(chunk, field, value):
    old_questions = questions_for(chunk)
    pairs = pairs_for(chunk, old_questions)
    latest = [q.model_copy() for q in old_questions]
    setattr(latest[0], field, value)
    assert not completed_answer_ids([chunk], latest, pairs)


def test_answer_recovery_retains_blocked_and_unknown_failures(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    write_jsonl_atomic(questions_for(chunk)[:1], question_path)
    write_jsonl_atomic(
        [
            {"chunk_id": chunk.chunk_id, "error": "first"},
            {"chunk_id": chunk.chunk_id, "error": "latest"},
            {"chunk_id": "unknown", "error": "investigate"},
        ],
        dlq,
    )
    original = question_path.read_bytes()
    with patch(
        "financial_intelligence.data_factory.answer_recovery.run_answer_pipeline"
    ) as runner:
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    runner.assert_not_called()
    assert report["blocked_chunk_ids"] == [chunk.chunk_id]
    assert report["unknown_chunk_ids"] == ["unknown"]
    assert len(read_jsonl(dlq)) == 2
    assert question_path.read_bytes() == original


def test_answer_recovery_replaces_stale_answers_and_removes_failure(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    stale_pairs = pairs_for(chunk, questions)
    stale_pairs[0].question = "An outdated question"
    write_jsonl_atomic(stale_pairs, qa_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}], dlq)
    original_questions = question_path.read_bytes()
    with patch(
        "financial_intelligence.data_factory.pipeline.generate_answers",
        return_value=pairs_for(chunk, questions),
    ):
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    assert report["resolved_after"] == [chunk.chunk_id]
    assert read_jsonl(dlq) == []
    assert question_path.read_bytes() == original_questions


@pytest.mark.parametrize(
    "error",
    [
        genai_errors.APIError(429, {"error": {"message": "quota"}}),
        httpx.ReadError("connection lost"),
    ],
)
def test_answer_interruption_preserves_checkpoints(chunk, tmp_path, error):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    write_jsonl_atomic(pairs_for(chunk, questions)[:1], qa_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}], dlq)
    before = qa_path.read_bytes()
    with patch(
        "financial_intelligence.data_factory.pipeline.generate_answers",
        side_effect=error,
    ):
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    assert report["interruption"] is not None
    assert qa_path.read_bytes() == before
    assert [row["chunk_id"] for row in read_jsonl(dlq)] == [chunk.chunk_id]


def test_failed_answer_validation_keeps_successful_records(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    existing = pairs_for(chunk, questions)[:1]
    write_jsonl_atomic(existing, qa_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}], dlq)
    before = qa_path.read_bytes()
    invalid = pairs_for(chunk, questions)
    invalid[0].answer_evidence = ["Fabricated evidence"]
    with patch(
        "financial_intelligence.data_factory.pipeline.generate_answers",
        return_value=invalid,
    ):
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    assert qa_path.read_bytes() == before
    assert report["remaining_failures"][0]["chunk_id"] == chunk.chunk_id


def test_checkpoint_loader_reports_missing_required_inputs(tmp_path):
    missing = tmp_path / "missing.jsonl"
    assert load_jsonl_models(missing, GeneratedQuestion, missing_ok=True) == []
    with pytest.raises(FileNotFoundError, match="preceding Data Factory stage"):
        load_jsonl_models(missing, GeneratedQuestion)


def test_atomic_jsonl_failure_preserves_original(tmp_path):
    path = tmp_path / "records.jsonl"
    write_jsonl_atomic([{"value": "original"}], path)
    original = path.read_bytes()
    with pytest.raises(TypeError):
        write_jsonl_atomic([{"value": object()}], path)
    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_answer_inspection_is_read_only(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    write_jsonl_atomic(pairs_for(chunk, questions), qa_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}] * 2, dlq)
    original = dlq.read_bytes()
    resolved, failures = reconcile_answer_failures([chunk], question_path, qa_path, dlq)
    assert resolved == {chunk.chunk_id} and failures == []
    assert dlq.read_bytes() == original


def test_sdk_httpx2_interruption_keeps_answer_failure(chunk, tmp_path):
    httpx2 = pytest.importorskip("httpx2")
    question_path, qa_path, dlq = paths(tmp_path)
    write_jsonl_atomic(questions_for(chunk), question_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}], dlq)
    with patch(
        "financial_intelligence.data_factory.pipeline.generate_answers",
        side_effect=httpx2.ReadError("offline"),
    ):
        report = recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    assert report["interruption"]["type"] == "ReadError"
    assert not qa_path.exists()
    assert read_jsonl(dlq)[0]["chunk_id"] == chunk.chunk_id


def test_answer_keyboard_interrupt_still_reconciles(chunk, tmp_path):
    question_path, qa_path, dlq = paths(tmp_path)
    questions = questions_for(chunk)
    write_jsonl_atomic(questions, question_path)
    write_jsonl_atomic([{"chunk_id": chunk.chunk_id}] * 2, dlq)

    def interrupted(**kwargs):
        write_jsonl_atomic(pairs_for(chunk, questions), qa_path)
        raise KeyboardInterrupt()

    with patch(
        "financial_intelligence.data_factory.answer_recovery.run_answer_pipeline",
        side_effect=interrupted,
    ), pytest.raises(KeyboardInterrupt):
        recover_failed_answers([chunk], Mock(), question_path, qa_path, dlq)
    assert read_jsonl(dlq) == []
    assert len(read_jsonl(qa_path)) == 10
