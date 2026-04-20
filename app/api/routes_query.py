from fastapi import APIRouter

from app.schemas.query import QueryRequest, QueryResponse
from app.services.query import QueryService


router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    return QueryService().run(request)

