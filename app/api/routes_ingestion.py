from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.schemas.ingestion import (
    IngestionAcceptedResponse,
    IngestionRequest,
    IngestionStatusResponse,
)
from app.services.ingestion import IngestionService
from app.services.job_store import job_store
from app.utils.ids import stable_hash
from datetime import datetime, timezone


router = APIRouter(prefix="/ingestions", tags=["ingestion"])


@router.post("", response_model=IngestionAcceptedResponse)
async def create_ingestion(
    request: IngestionRequest,
    background_tasks: BackgroundTasks,
) -> IngestionAcceptedResponse:
    job_id = stable_hash(
        f"{request.domain}:{request.max_pages}:{request.force_recrawl}:{datetime.now(timezone.utc).isoformat()}"
    )[:16]
    job_store.create(job_id=job_id, domain=request.domain)
    background_tasks.add_task(IngestionService().run, job_id, request)
    return IngestionAcceptedResponse(job_id=job_id, status="queued", domain=request.domain)


@router.get("/{job_id}", response_model=IngestionStatusResponse)
async def get_ingestion(job_id: str) -> IngestionStatusResponse:
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return job.to_response()
