from unittest.mock import Mock

import httpx
import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from financial_intelligence.data_factory import pipeline
from financial_intelligence.data_factory.answer_generator import (
    InsufficientContextError,
)
from financial_intelligence.data_factory.dataset_validator import validate_dataset
from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
)
from financial_intelligence.document_processing.models import DocumentChunk
from financial_intelligence.utils.file_io import read_jsonl, write_jsonl_atomic


@pytest.fixture
def chunk():
    return DocumentChunk(
        chunk_id="example_chunk_0001",
        document_id="example",
        source="example.pdf",
        page_start=8,
        page_end=8,
        text="\n".join(
            f"Segment {number} revenue was ${number} million."
            for number in range(1, 11)
        ),
        metadata={
            "company_name": "Example",
            "legal_name": "Example Inc.",
            "fiscal_year": "FY2024",
            "period_end_date": "December 31, 2024",
        },
    )


def make_questions(chunk):
    return [
        GeneratedQuestion(
            question_id=f"{chunk.chunk_id}_q{number:02d}",
            chunk_id=chunk.chunk_id,
            category="hard_fact",
            question=f"What was Example's segment {number} revenue in FY2024?",
            evidence=[f"Segment {number} revenue was ${number} million."],
        )
        for number in range(1, 11)
    ]


def make_pairs(chunk, questions):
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
            answer=question.evidence[0],
            question_evidence=question.evidence,
            answer_evidence=question.evidence,
        )
        for question in questions
    ]


@pytest.fixture
def questions(chunk):
    return make_questions(chunk)


@pytest.fixture
def pairs(chunk, questions):
    return make_pairs(chunk, questions)


@pytest.fixture
def paths(tmp_path):
    return (
        tmp_path / "checkpoints" / "qa_pairs.jsonl",
        tmp_path / "errors" / "failed.jsonl",
    )


@pytest.fixture
def generate(monkeypatch, pairs):
    mocked = Mock(return_value=pairs)
    monkeypatch.setattr(pipeline, "generate_answers", mocked)
    return mocked


def serialized(pairs):
    return [pair.model_dump(mode="json") for pair in pairs]


def test_generate_and_save_complete_batch(chunk, questions, pairs, paths, generate):
    output, dlq = paths
    llm = Mock()

    pipeline.run_answer_pipeline(
        [chunk],
        questions,
        llm,
        output,
        dlq,
        model="test-answer-model",
        expected_count=10,
    )

    assert read_jsonl(output) == serialized(pairs)
    assert not dlq.exists()
    generate.assert_called_once_with(
        chunk=chunk,
        questions=questions,
        llm=llm,
        model="test-answer-model",
        expected_count=10,
    )


def test_skip_completed_valid_batch(chunk, questions, pairs, paths, generate):
    output, dlq = paths
    write_jsonl_atomic(pairs, output)
    original = output.read_bytes()

    pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    generate.assert_not_called()
    assert output.read_bytes() == original
    assert not dlq.exists()


def test_replace_partial_batch_without_duplicate_records(
    chunk, questions, pairs, paths, generate
):
    output, dlq = paths
    write_jsonl_atomic(pairs[:3], output)

    pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    generate.assert_called_once()
    records = read_jsonl(output)
    assert records == serialized(pairs)
    assert len({record["question_id"] for record in records}) == 10
    assert not dlq.exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("question", "An outdated question"),
        ("category", "strategic_summary"),
        ("question_evidence", ["Segment 2 revenue was $2 million."]),
        ("source", "another.pdf"),
        ("page_end", 99),
        ("answer_evidence", ["Fabricated revenue of $999 million."]),
    ],
)
def test_regenerate_stale_or_invalid_saved_batch(
    chunk, questions, pairs, paths, generate, field, value
):
    output, dlq = paths
    stale = [pair.model_copy(deep=True) for pair in pairs]
    setattr(stale[0], field, value)
    write_jsonl_atomic(stale, output)

    pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    generate.assert_called_once()
    assert read_jsonl(output) == serialized(pairs)
    assert not dlq.exists()


@pytest.mark.parametrize("count", [0, 9, 11])
def test_incorrect_question_count_is_logged_without_generation(
    chunk, questions, paths, generate, count
):
    output, dlq = paths
    supplied = questions[:count]
    if count == 11:
        supplied = questions + [
            questions[0].model_copy(update={"question_id": "extra_q11"})
        ]

    pipeline.run_answer_pipeline([chunk], supplied, Mock(), output, dlq)

    generate.assert_not_called()
    assert not output.exists()
    failures = read_jsonl(dlq)
    assert failures == [
        {
            "chunk_id": chunk.chunk_id,
            "error_type": "ValueError",
            "error": f"Expected 10 questions, received {count}",
        }
    ]


@pytest.mark.parametrize("expected_count", [0, -1])
def test_reject_nonpositive_expected_count(
    chunk, questions, paths, generate, expected_count
):
    output, dlq = paths

    with pytest.raises(ValueError, match="Expected count must be positive"):
        pipeline.run_answer_pipeline(
            [chunk], questions, Mock(), output, dlq, expected_count=expected_count
        )

    generate.assert_not_called()
    assert not output.exists() and not dlq.exists()


def test_reject_duplicate_input_question_ids(chunk, questions, paths, generate):
    output, dlq = paths

    with pytest.raises(ValueError, match="Duplicate input question IDs"):
        pipeline.run_answer_pipeline(
            [chunk], questions + [questions[0]], Mock(), output, dlq
        )

    generate.assert_not_called()
    assert not output.exists() and not dlq.exists()


@pytest.mark.parametrize(
    "problem",
    [
        "incomplete",
        "oversized",
        "duplicate_id",
        "unknown_id",
        "wrong_chunk",
        "invalid_evidence",
        "mismatched_question",
        "empty_answer",
    ],
)
def test_reject_invalid_generated_batch_without_overwriting_checkpoint(
    chunk, questions, pairs, paths, generate, problem
):
    output, dlq = paths
    write_jsonl_atomic(pairs[:1], output)
    original = output.read_bytes()
    invalid = [pair.model_copy(deep=True) for pair in pairs]
    if problem == "incomplete":
        invalid.pop()
    elif problem == "oversized":
        invalid.append(invalid[0].model_copy(update={"question_id": "extra_q11"}))
    elif problem == "duplicate_id":
        invalid[1].question_id = invalid[0].question_id
    elif problem == "unknown_id":
        invalid[0].question_id = "unknown_q01"
    elif problem == "wrong_chunk":
        invalid[0].chunk_id = "another_chunk"
    elif problem == "invalid_evidence":
        invalid[0].answer_evidence = ["Revenue was $999 million."]
    elif problem == "mismatched_question":
        invalid[0].question = "Not the original question"
    elif problem == "empty_answer":
        invalid[0].answer = " "
    generate.return_value = invalid

    pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    assert output.read_bytes() == original
    assert read_jsonl(dlq) == [
        {
            "chunk_id": chunk.chunk_id,
            "error_type": "ValueError",
            "error": "Generated batch failed validation",
        }
    ]


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Invalid answer evidence"),
        RuntimeError("Attempts exhausted"),
        InsufficientContextError("Missing source context"),
    ],
)
def test_generation_failure_is_logged_and_next_chunk_continues(
    chunk, questions, pairs, paths, generate, error
):
    output, dlq = paths
    next_chunk = chunk.model_copy(update={"chunk_id": "example_chunk_0002"})
    next_questions = make_questions(next_chunk)
    next_pairs = make_pairs(next_chunk, next_questions)
    write_jsonl_atomic(pairs[:1], output)
    existing_failure = {"chunk_id": "historical_chunk", "error": "retain this record"}
    write_jsonl_atomic([existing_failure], dlq)
    generate.side_effect = [error, next_pairs]

    pipeline.run_answer_pipeline(
        [chunk, next_chunk], questions + next_questions, Mock(), output, dlq
    )

    assert read_jsonl(output) == serialized(pairs[:1] + next_pairs)
    assert read_jsonl(dlq) == [
        existing_failure,
        {
            "chunk_id": chunk.chunk_id,
            "error_type": type(error).__name__,
            "error": str(error),
        },
    ]
    assert generate.call_count == 2


@pytest.mark.parametrize(
    "error",
    [
        genai_errors.APIError(429, {"error": {"message": "quota exceeded"}}),
        httpx.ReadError("Network connection interrupted"),
        KeyboardInterrupt(),
    ],
)
def test_interruption_keeps_previously_saved_successes(
    chunk, questions, pairs, paths, generate, error
):
    output, dlq = paths
    next_chunk = chunk.model_copy(update={"chunk_id": "example_chunk_0002"})
    next_questions = make_questions(next_chunk)
    generate.side_effect = [pairs, error]

    with pytest.raises(type(error)) as caught:
        pipeline.run_answer_pipeline(
            [chunk, next_chunk], questions + next_questions, Mock(), output, dlq
        )

    assert caught.value is error
    assert read_jsonl(output) == serialized(pairs)
    assert not dlq.exists()


def test_checkpoint_write_failure_propagates_and_keeps_original(
    chunk, questions, pairs, paths, generate, monkeypatch
):
    output, dlq = paths
    write_jsonl_atomic(pairs[:1], output)
    original = output.read_bytes()
    monkeypatch.setattr(
        pipeline, "write_jsonl_atomic", Mock(side_effect=OSError("Disk full"))
    )

    with pytest.raises(OSError, match="Disk full"):
        pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    assert output.read_bytes() == original
    assert not dlq.exists()


def test_repeated_chunk_is_not_generated_twice(
    chunk, questions, pairs, paths, generate
):
    output, dlq = paths

    pipeline.run_answer_pipeline([chunk, chunk], questions, Mock(), output, dlq)

    generate.assert_called_once()
    assert read_jsonl(output) == serialized(pairs)


def test_review_warnings_do_not_invalidate_complete_batch(chunk, questions, pairs):
    pairs[0].answer = "Example reported $999 million."
    results = validate_dataset(pairs, [chunk], questions)

    assert results[0].status == "REVIEW"
    assert pipeline.is_complete_answer_batch(pairs, questions, chunk)


def test_malformed_checkpoint_is_not_silently_overwritten(
    chunk, questions, paths, generate
):
    output, dlq = paths
    output.parent.mkdir(parents=True)
    output.write_text('{"chunk_id": "incomplete_record"}\n', encoding="utf-8")
    original = output.read_bytes()

    with pytest.raises(ValidationError):
        pipeline.run_answer_pipeline([chunk], questions, Mock(), output, dlq)

    generate.assert_not_called()
    assert output.read_bytes() == original
    assert not dlq.exists()
