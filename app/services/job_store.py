from dataclasses import dataclass, field
from threading import Lock

from app.schemas.ingestion import IngestionStatusResponse
from app.schemas.pdf_ingestion import PdfIngestionStatusResponse


@dataclass
class IngestionJob:
    job_id: str
    domain: str
    status: str = "queued"
    # URL ingestion fields
    pages_discovered: int = 0
    pages_indexed: int = 0
    # PDF ingestion fields
    filename: str | None = None
    sections_discovered: int = 0
    sections_indexed: int = 0
    # shared
    chunks_indexed: int = 0
    failed_urls: list[str] = field(default_factory=list)
    error: str | None = None

    def to_response(self) -> IngestionStatusResponse:
        return IngestionStatusResponse(
            job_id=self.job_id,
            domain=self.domain,
            status=self.status,  # type: ignore[arg-type]
            pages_discovered=self.pages_discovered,
            pages_indexed=self.pages_indexed,
            chunks_indexed=self.chunks_indexed,
            failed_urls=self.failed_urls,
            error=self.error,
        )

    def to_pdf_response(self) -> PdfIngestionStatusResponse:
        return PdfIngestionStatusResponse(
            job_id=self.job_id,
            domain=self.domain,
            filename=self.filename,
            status=self.status,  # type: ignore[arg-type]
            sections_discovered=self.sections_discovered,
            sections_indexed=self.sections_indexed,
            chunks_indexed=self.chunks_indexed,
            error=self.error,
        )


class IngestionJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, IngestionJob] = {}
        self._lock = Lock()

    def create(self, job_id: str, domain: str) -> IngestionJob:
        with self._lock:
            job = IngestionJob(job_id=job_id, domain=domain)
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> IngestionJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **fields: object) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in fields.items():
                setattr(job, key, value)


job_store = IngestionJobStore()
