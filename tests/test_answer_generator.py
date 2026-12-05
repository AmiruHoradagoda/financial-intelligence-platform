from unittest.mock import Mock

import pytest

from financial_intelligence.data_factory.answer_generator import (
    generate_answers,
)
from financial_intelligence.data_factory.models import (
    AnswerBatch,
    AnswerDraft,
    GeneratedQuestion,
)
from financial_intelligence.document_processing.models import (
    DocumentChunk,
)


@pytest.fixture
def chunk():
    return DocumentChunk(
        chunk_id="test_chunk_001",
        document_id="test",
        source="test.pdf",
        page_start=1,
        page_end=1,
        text=(
            "Example reported revenue of $100 million "
            "and profit of $20 million in 2024."
        ),
        metadata={
            "company_name": "Example",
            "legal_name": "Example Inc.",
            "fiscal_year": "FY2024",
            "period_end_date": "December 31, 2024",
        },
    )


@pytest.fixture
def question(chunk):
    return GeneratedQuestion(
        question_id="test_chunk_001_q01",
        chunk_id=chunk.chunk_id,
        category="hard_fact",
        question="What was Example's revenue in 2024?",
        evidence=[chunk.text],
    )


# Test 1 — Successful answer generation
def test_generate_answers(chunk, question):

    llm = Mock()

    llm.generate_structured.return_value = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="answered",
                answer="Example reported $100 million in revenue.",
                evidence=[chunk.text],
            )
        ]
    )

    results = generate_answers(
        chunk=chunk,
        questions=[question],
        llm=llm,
        expected_count=1,
    )

    assert len(results) == 1
    assert results[0].question_id == question.question_id
    assert results[0].question == question.question
    assert results[0].chunk_id == chunk.chunk_id
    assert results[0].answer_evidence == [chunk.text]

    llm.generate_structured.assert_called_once()


@pytest.mark.parametrize("max_retries", [1, 3])
def test_insufficient_context(chunk, question, max_retries):
    """Persistent insufficient context exhausts the configured attempt budget."""
    llm = Mock()
    llm.generate_structured.return_value = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="insufficient_context",
                answer="",
                evidence=[],
            )
        ]
    )

    with pytest.raises(RuntimeError, match="Answer generation failed") as failure:
        generate_answers(
            chunk=chunk,
            questions=[question],
            llm=llm,
            expected_count=1,
            max_retries=max_retries,
        )

    assert llm.generate_structured.call_count == max_retries
    assert question.question_id in str(failure.value)
    assert "insufficient_context" in str(failure.value)
    if max_retries > 1:
        retry_prompt = llm.generate_structured.call_args_list[-1].kwargs["prompt"]
        assert "PREVIOUS ATTEMPT FAILED VALIDATION" in retry_prompt
        assert "insufficient_context" in retry_prompt


def test_recover_after_insufficient_context(chunk, question):
    """A grounded response on the second attempt is returned unchanged."""
    insufficient = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="insufficient_context",
                answer="",
                evidence=[],
            )
        ]
    )
    valid = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="answered",
                answer="Example reported $100 million in revenue.",
                evidence=[chunk.text],
            )
        ]
    )
    llm = Mock()
    llm.generate_structured.side_effect = [insufficient, valid]

    result = generate_answers(
        chunk=chunk,
        questions=[question],
        llm=llm,
        expected_count=1,
        max_retries=3,
    )

    assert llm.generate_structured.call_count == 2
    assert len(result) == 1
    assert result[0].question_id == question.question_id
    assert result[0].answer == valid.answers[0].answer
    assert result[0].question_evidence == question.evidence
    assert result[0].answer_evidence == [chunk.text]
    initial_prompt, retry_prompt = [
        call.kwargs["prompt"] for call in llm.generate_structured.call_args_list
    ]
    assert "PREVIOUS ATTEMPT FAILED VALIDATION" not in initial_prompt
    assert retry_prompt.startswith(initial_prompt)
    assert "insufficient_context" in retry_prompt


def test_insufficient_context_recovery_still_rejects_fabricated_evidence(
    chunk, question
):
    """Retrying missing context must not allow an ungrounded answer through."""
    llm = Mock()
    llm.generate_structured.side_effect = [
        AnswerBatch(
            answers=[
                AnswerDraft(
                    question_id=question.question_id,
                    status="insufficient_context",
                    answer="",
                    evidence=[],
                )
            ]
        ),
        AnswerBatch(
            answers=[
                AnswerDraft(
                    question_id=question.question_id,
                    status="answered",
                    answer="Revenue was $999 million.",
                    evidence=["Revenue was $999 million."],
                )
            ]
        ),
        AnswerBatch(
            answers=[
                AnswerDraft(
                    question_id=question.question_id,
                    status="answered",
                    answer="Revenue was $100 million.",
                    evidence=[chunk.text],
                )
            ]
        ),
    ]

    result = generate_answers(
        chunk=chunk,
        questions=[question],
        llm=llm,
        expected_count=1,
        max_retries=3,
    )

    assert llm.generate_structured.call_count == 3
    assert result[0].answer == "Revenue was $100 million."
    assert result[0].answer_evidence == [chunk.text]
    assert (
        "Invalid evidence" in llm.generate_structured.call_args_list[2].kwargs["prompt"]
    )


# Test 3 — Retry invalid evidence
def test_retry_invalid_evidence(chunk, question):

    invalid_batch = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="answered",
                answer="Revenue was $999 million.",
                evidence=["Revenue was $999 million."],
            )
        ]
    )

    valid_batch = AnswerBatch(
        answers=[
            AnswerDraft(
                question_id=question.question_id,
                status="answered",
                answer="Revenue was $100 million.",
                evidence=[chunk.text],
            )
        ]
    )

    llm = Mock()

    llm.generate_structured.side_effect = [
        invalid_batch,
        valid_batch,
    ]

    results = generate_answers(
        chunk=chunk,
        questions=[question],
        llm=llm,
        expected_count=1,
    )

    assert results[0].answer == "Revenue was $100 million."
    assert llm.generate_structured.call_count == 2

    retry_prompt = llm.generate_structured.call_args_list[1].kwargs["prompt"]

    assert "PREVIOUS ATTEMPT FAILED VALIDATION" in retry_prompt
    assert "Invalid evidence" in retry_prompt
