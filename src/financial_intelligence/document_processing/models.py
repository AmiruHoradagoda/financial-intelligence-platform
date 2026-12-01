from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)

class FilingMetadata(BaseModel):
    company_name: str = Field(min_length=1)
    legal_name: str = Field(min_length=1)
    fiscal_year: str = Field(min_length=1)
    period_end_date: str = Field(min_length=1)
class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    source: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    metadata: FilingMetadata
    text: str = Field(min_length=1)

    @property
    def char_count(self) -> int:
        return len(self.text)
        
#for testing pourpose
class ConceptExplanation(BaseModel):
    concept: str
    definition: str
    example: str