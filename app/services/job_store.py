from dataclasses import asdict, dataclass, field
from threading import Lock

from app.schemas.ingestion import IngestionStatusResponse


@dataclass
class IngestionJob:
    job_id: str
    domain: str
    status: str = "queued"
    pages_discovered: int = 0
    pages_indexed: int = 0
    chunks_indexed: int = 0
    failed_urls: list[str] = field(default_factory=list)
    error: str | None = None

    def to_response(self) -> IngestionStatusResponse:
        return IngestionStatusResponse(**asdict(self))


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

