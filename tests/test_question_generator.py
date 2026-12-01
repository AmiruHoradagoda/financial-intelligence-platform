import json
from unittest.mock import Mock

import pytest

from financial_intelligence.data_factory.models import QuestionBatch, QuestionDraft
from financial_intelligence.data_factory.question_generator import (
    generate_questions,
    run_batch_pipeline,
)
from financial_intelligence.document_processing.models import DocumentChunk


@pytest.fixture
def chunk():
    return DocumentChunk(
        chunk_id="test_chunk_0001",
        document_id="test",
        source="test.pdf",
        page_start=8,
        page_end=8,
        text="\n".join(f"Segment {i} revenue was ${i} million." for i in range(1, 12)),
        metadata={
            "company_name": "Example",
            "legal_name": "Example Inc.",
            "fiscal_year": "FY2024",
            "period_end_date": "December 31, 2024",
        },
    )


def make_batch(count=10):
    return QuestionBatch(questions=[
        QuestionDraft(
            question=f"What was Example's segment {i} revenue in FY2024?",
            category="hard_fact",
            evidence=[f"Segment {i} revenue was ${i} million."],
        )
        for i in range(1, count + 1)
    ])


def saved_records(chunk, count=10):
    return [
        {
            "question_id": f"{chunk.chunk_id}_q{i:02d}",
            "chunk_id": chunk.chunk_id,
            **item.model_dump(),
        }
        for i, item in enumerate(make_batch(count).questions, start=1)
    ]


def write_records(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_accept_exact_question_count(chunk):
    llm = Mock()
    llm.generate_structured.return_value = make_batch()

    questions = generate_questions(chunk, llm=llm, model="test-model", num_questions=10)

    assert [q.model_dump() for q in questions] == saved_records(chunk)
    llm.generate_structured.assert_called_once()
    call = llm.generate_structured.call_args.kwargs
    assert call["schema"] is QuestionBatch
    assert call["model"] == "test-model"
    assert "Example" in call["prompt"] and "FY2024" in call["prompt"]


def test_reject_incomplete_batch(chunk):
    llm = Mock()
    llm.generate_structured.return_value = make_batch(9)

    with pytest.raises(RuntimeError, match="Expected 10 valid questions, received 9"):
        generate_questions(chunk, llm=llm, num_questions=10, max_retries=3)

    assert llm.generate_structured.call_count == 3


def test_recover_from_oversized_batch(chunk):
    llm = Mock()
    llm.generate_structured.side_effect = [make_batch(11), make_batch(10)]

    questions = generate_questions(chunk, llm=llm, num_questions=10)

    assert [q.model_dump() for q in questions] == saved_records(chunk)
    assert llm.generate_structured.call_count == 2
    retry_prompt = llm.generate_structured.call_args_list[1].kwargs["prompt"]
    assert "Expected 10 valid questions, received 11" in retry_prompt


def test_retry_with_validation_feedback(chunk):
    invalid = make_batch()
    invalid.questions[0].evidence = ["A fabricated fact absent from the source."]
    llm = Mock()
    llm.generate_structured.side_effect = [invalid, make_batch()]

    questions = generate_questions(chunk, llm=llm, num_questions=10)

    assert len(questions) == 10
    assert llm.generate_structured.call_count == 2
    first_prompt = llm.generate_structured.call_args_list[0].kwargs["prompt"]
    retry_prompt = llm.generate_structured.call_args_list[1].kwargs["prompt"]
    assert "PREVIOUS ATTEMPT FAILED VALIDATION" not in first_prompt
    assert retry_prompt.startswith(first_prompt)
    assert "Invalid source evidence" in retry_prompt
    assert "A fabricated fact absent from the source." in retry_prompt


def test_reject_invalid_evidence(chunk):
    invalid = make_batch()
    for question in invalid.questions:
        question.evidence = ["Revenue was $999 billion."]
    llm = Mock()
    llm.generate_structured.return_value = invalid

    with pytest.raises(RuntimeError, match="Invalid source evidence"):
        generate_questions(chunk, llm=llm, num_questions=10, max_retries=2)

    assert llm.generate_structured.call_count == 2


def test_resume_incomplete_chunk(chunk, tmp_path):
    output = tmp_path / "questions.jsonl"
    dlq = tmp_path / "dlq.jsonl"
    write_records(output, saved_records(chunk, count=1))
    llm = Mock()
    llm.generate_structured.return_value = make_batch()

    run_batch_pipeline([chunk], llm, str(output), str(dlq), num_questions=10)

    llm.generate_structured.assert_called_once()
    records = read_records(output)
    assert len(records) == 10
    assert len({record["question_id"] for record in records}) == 10
    assert records == saved_records(chunk)
    assert not dlq.exists()


def test_skip_completed_chunk(chunk, tmp_path):
    output = tmp_path / "questions.jsonl"
    dlq = tmp_path / "dlq.jsonl"
    write_records(output, saved_records(chunk))
    original = output.read_bytes()
    llm = Mock()

    run_batch_pipeline([chunk], llm, str(output), str(dlq), num_questions=10)

    llm.generate_structured.assert_not_called()
    assert output.read_bytes() == original
    assert not dlq.exists()


def test_log_failed_chunk_to_dlq(chunk, tmp_path):
    output = tmp_path / "output" / "questions.jsonl"
    dlq = tmp_path / "errors" / "dlq.jsonl"
    following_chunk = chunk.model_copy(update={"chunk_id": "test_chunk_0002"})
    llm = Mock()
    llm.generate_structured.side_effect = [ValueError("Model unavailable")] * 3 + [make_batch()]

    run_batch_pipeline(
        [chunk, following_chunk], llm, str(output), str(dlq), num_questions=10
    )

    failures = read_records(dlq)
    assert len(failures) == 1
    assert failures[0]["chunk_id"] == chunk.chunk_id
    assert "Model unavailable" in failures[0]["error"]
    assert read_records(output) == saved_records(following_chunk)
    assert llm.generate_structured.call_count == 4


def test_resume_preserves_other_chunks(chunk, tmp_path):
    output = tmp_path / "questions.jsonl"
    dlq = tmp_path / "dlq.jsonl"
    completed = chunk.model_copy(update={"chunk_id": "completed_chunk"})
    write_records(output, saved_records(completed) + saved_records(chunk, count=1))
    llm = Mock()
    llm.generate_structured.return_value = make_batch()

    run_batch_pipeline([completed, chunk, chunk], llm, str(output), str(dlq))

    llm.generate_structured.assert_called_once()
    assert read_records(output) == saved_records(completed) + saved_records(chunk)
    assert not dlq.exists()


def test_failed_resume_preserves_partial_records(chunk, tmp_path):
    output = tmp_path / "questions.jsonl"
    dlq = tmp_path / "dlq.jsonl"
    write_records(output, saved_records(chunk, count=1))
    original = output.read_bytes()
    llm = Mock()
    llm.generate_structured.side_effect = ValueError("Invalid model response")

    run_batch_pipeline([chunk], llm, str(output), str(dlq))

    assert output.read_bytes() == original
    assert llm.generate_structured.call_count == 3
    assert read_records(dlq)[0]["chunk_id"] == chunk.chunk_id


def test_regenerate_saved_batch_with_duplicate_ids(chunk, tmp_path):
    output = tmp_path / "questions.jsonl"
    dlq = tmp_path / "dlq.jsonl"
    records = saved_records(chunk)
    records[1]["question_id"] = records[0]["question_id"]
    write_records(output, records)
    llm = Mock()
    llm.generate_structured.return_value = make_batch()

    run_batch_pipeline([chunk], llm, str(output), str(dlq))

    llm.generate_structured.assert_called_once()
    assert read_records(output) == saved_records(chunk)
