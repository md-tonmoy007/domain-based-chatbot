from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.utils.url import domain_from_url, normalize_domain


class IngestionRequest(BaseModel):
    domain: str
    max_pages: int | None = Field(default=100, ge=1, le=1000)
    force_recrawl: bool = False

    @field_validator("domain")
    @classmethod
    def normalize(cls, v: str) -> str:
        return domain_from_url(normalize_domain(v))


class IngestionAcceptedResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    domain: str


class IngestionStatusResponse(BaseModel):
    job_id: str
    domain: str
    status: Literal["queued", "running", "completed", "failed"]
    pages_discovered: int = 0
    pages_indexed: int = 0
    chunks_indexed: int = 0
    failed_urls: list[str] = []
    error: str | None = None

