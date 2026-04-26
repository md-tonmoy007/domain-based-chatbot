from typing import Literal

from pydantic import BaseModel


class PdfIngestionAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    domain: str
    filename: str


class PdfIngestionStatusResponse(BaseModel):
    job_id: str
    domain: str
    filename: str | None = None
    status: Literal["queued", "running", "completed", "failed"]
    sections_discovered: int = 0
    sections_indexed: int = 0
    chunks_indexed: int = 0
    error: str | None = None
