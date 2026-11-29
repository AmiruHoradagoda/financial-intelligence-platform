from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str = Field(min_length=1)

    @property
    def char_count(self) -> int:
        return len(self.text)

class ConceptExplanation(BaseModel):
    concept: str
    definition: str
    example: str