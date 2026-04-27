from pydantic import BaseModel, Field, field_validator

from app.utils.url import domain_from_url, normalize_domain


class QueryRequest(BaseModel):
    question: str
    domain: str | None = None
    top_pages: int = Field(default=10, ge=1, le=10)
    top_chunks: int = Field(default=20, ge=1, le=40)
    debug: bool = False
    max_semantic_variants: int = Field(default=3, ge=1, le=3)

    @field_validator("domain")
    @classmethod
    def normalize(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return domain_from_url(normalize_domain(v))


class RetrievalHit(BaseModel):
    id: str
    url: str
    title: str
    score: float
    semantic_score: float | None = None
    keyword_score: float | None = None
    lane_rank: int | None = None
    source_lane: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, str]]
    matched_pages: list[RetrievalHit]
    matched_chunks: list[RetrievalHit]
    debug: dict | None = None
