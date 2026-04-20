from fastapi import APIRouter

from app.schemas.documents import RawDocumentResponse
from app.services.documents import DocumentService


router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("/{doc_id}/raw", response_model=RawDocumentResponse)
async def get_raw_document(doc_id: str) -> RawDocumentResponse:
    return DocumentService().get_raw_document(doc_id)

