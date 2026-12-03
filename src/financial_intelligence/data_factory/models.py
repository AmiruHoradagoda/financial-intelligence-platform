from typing import Literal

from pydantic import BaseModel, Field


QuestionCategory = Literal[
    "hard_fact",
    "strategic_summary",
    "stylistic_creative",
]


class QuestionDraft(BaseModel):

    question: str = Field(min_length=1)
    category: QuestionCategory
    evidence: list[str]


class QuestionBatch(BaseModel):

    questions: list[QuestionDraft]


class GeneratedQuestion(BaseModel):

    question_id: str
    chunk_id: str
    category: QuestionCategory
    question: str
    evidence: list[str]


# ===============================================================================================

AnswerStatus = Literal[
    "answered",
    "insufficient_context",
]


class AnswerDraft(BaseModel):

    question_id: str
    status: AnswerStatus
    answer: str
    evidence: list[str]


class AnswerBatch(BaseModel):

    answers: list[AnswerDraft]


class GeneratedQAPair(BaseModel):

    question_id: str
    chunk_id: str
    document_id: str
    source: str

    page_start: int
    page_end: int

    category: QuestionCategory
    question: str
    answer: str

    question_evidence: list[str]
    answer_evidence: list[str]

# ============================================================================================

ValidationStatus = Literal[
    "PASS_INITIAL_CHECKS",
    "REVIEW",
    "FAIL",
]


class ValidationResult(BaseModel):

    question_id: str
    chunk_id: str
    status: ValidationStatus
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)