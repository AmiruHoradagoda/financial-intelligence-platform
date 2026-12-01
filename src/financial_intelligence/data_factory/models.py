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