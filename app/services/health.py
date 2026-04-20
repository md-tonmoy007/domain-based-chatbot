from app.clients.firecrawl_client import FirecrawlClient
from app.clients.keyword_index_client import KeywordIndexClient
from app.clients.openai_client import OpenAIServiceClient
from app.clients.qdrant_client import QdrantServiceClient
from app.clients.s3_client import S3StorageClient
from app.core.config import get_settings
from app.schemas.health import DependencyStatus, HealthResponse


async def gather_health() -> HealthResponse:
    settings = get_settings()
    qdrant_ok, qdrant_message = QdrantServiceClient().validate()
    keyword_ok, keyword_message = KeywordIndexClient().validate()
    firecrawl_ok, firecrawl_message = FirecrawlClient().validate()
    openai_ok, openai_message = OpenAIServiceClient().validate()
    s3_ok, s3_message = S3StorageClient().validate()

    return HealthResponse(
        app=settings.app_name,
        qdrant=DependencyStatus(ok=qdrant_ok, message=qdrant_message),
        keyword_index=DependencyStatus(ok=keyword_ok, message=keyword_message),
        firecrawl=DependencyStatus(ok=firecrawl_ok, message=firecrawl_message),
        openai=DependencyStatus(ok=openai_ok, message=openai_message),
        s3=DependencyStatus(ok=s3_ok, message=s3_message),
    )
