from pydantic import BaseModel, Field


class DocumentPage(BaseModel):
    document_id: str
    source: str
    page_number: int = Field(ge=1)
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)