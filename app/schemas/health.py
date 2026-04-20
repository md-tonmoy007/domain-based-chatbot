from pydantic import BaseModel


class DependencyStatus(BaseModel):
    ok: bool
    message: str


class HealthResponse(BaseModel):
    app: str
    qdrant: DependencyStatus
    keyword_index: DependencyStatus
    firecrawl: DependencyStatus
    openai: DependencyStatus
    s3: DependencyStatus
