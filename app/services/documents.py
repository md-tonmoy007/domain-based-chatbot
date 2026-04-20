from fastapi import HTTPException

from app.clients.qdrant_client import QdrantServiceClient
from app.schemas.documents import RawDocumentResponse
from app.services.raw_storage import RawPageStorageService


class DocumentService:
    def __init__(self) -> None:
        self.qdrant = QdrantServiceClient()
        self.storage = RawPageStorageService()

    def get_raw_document(self, doc_id: str) -> RawDocumentResponse:
        payload = self.qdrant.get_index_payload(doc_id)
        if not payload:
            raise HTTPException(status_code=404, detail="Document not found")

        markdown_key = payload.get("raw_markdown_key")
        metadata_key = payload.get("raw_metadata_key")
        if not markdown_key:
            raise HTTPException(status_code=404, detail="Raw content not archived for this document")

        content = self.storage.get_page_content(markdown_key, metadata_key)
        return RawDocumentResponse(
            doc_id=str(payload.get("doc_id", doc_id)),
            url=str(payload.get("url", "")),
            title=str(payload.get("title", "")),
            raw_markdown_key=str(markdown_key),
            raw_metadata_key=str(metadata_key) if metadata_key else None,
            markdown=content["markdown"],
            metadata=content.get("metadata"),
        )

