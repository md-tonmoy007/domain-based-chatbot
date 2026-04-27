from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile
from fastapi import Form

from app.schemas.pdf_ingestion import PdfIngestionAcceptedResponse, PdfIngestionStatusResponse
from app.services.job_store import job_store
from app.services.pdf_ingestion import PdfIngestionService
from app.utils.ids import stable_hash
from app.utils.url import domain_from_url, normalize_domain


router = APIRouter(prefix="/documents/pdf", tags=["pdf-ingestion"])


@router.post("", response_model=PdfIngestionAcceptedResponse, status_code=202)
async def ingest_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile,
    domain: str = Form(...),
    force_reingest: bool = Form(default=False),
) -> PdfIngestionAcceptedResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    domain = domain_from_url(normalize_domain(domain))
    filename = file.filename
    job_id = stable_hash(
        f"{domain}:{filename}:{force_reingest}:{datetime.now(timezone.utc).isoformat()}"
    )[:16]

    job_store.create(job_id=job_id, domain=domain)
    background_tasks.add_task(
        PdfIngestionService().run,
        job_id,
        domain,
        file_bytes,
        filename,
        force_reingest,
    )
    return PdfIngestionAcceptedResponse(
        job_id=job_id,
        status="queued",
        domain=domain,
        filename=filename,
    )


@router.get("/{job_id}", response_model=PdfIngestionStatusResponse)
async def get_pdf_ingestion(job_id: str) -> PdfIngestionStatusResponse:
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="PDF ingestion job not found")
    return job.to_pdf_response()
