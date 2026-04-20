from pydantic import BaseModel


class RawDocumentResponse(BaseModel):
    doc_id: str
    url: str
    title: str
    raw_markdown_key: str
    raw_metadata_key: str | None = None
    markdown: str
    metadata: dict | None = None

