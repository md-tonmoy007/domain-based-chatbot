from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = Field(default="rag-chatbot", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    firecrawl_api_key: str | None = Field(default=None, alias="FIRECRAWL_API_KEY")
    firecrawl_api_url: str = Field(
        default="https://api.firecrawl.dev", alias="FIRECRAWL_API_URL"
    )

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_BASE_URL"
    )
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="EMBEDDING_MODEL"
    )
    llm_model: str = Field(default="gpt-4.1-mini", alias="LLM_MODEL")
    vector_size: int = Field(default=1536, alias="VECTOR_SIZE")

    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")
    qdrant_timeout_seconds: float = Field(default=10.0, alias="QDRANT_TIMEOUT_SECONDS")
    qdrant_collection_index: str = Field(
        default="ingestion-index-table", alias="QDRANT_COLLECTION_INDEX"
    )
    qdrant_collection_content: str = Field(
        default="ingestion-content-table", alias="QDRANT_COLLECTION_CONTENT"
    )
    qdrant_collection_pdf_document: str = Field(
        default="pdf-document-index", alias="QDRANT_COLLECTION_PDF_DOCUMENT"
    )
    qdrant_collection_pdf_section: str = Field(
        default="pdf-section-index", alias="QDRANT_COLLECTION_PDF_SECTION"
    )
    qdrant_collection_pdf_chunks: str = Field(
        default="pdf-content-chunks", alias="QDRANT_COLLECTION_PDF_CHUNKS"
    )
    s3_bucket: str | None = Field(default=None, alias="S3_BUCKET")
    s3_region: str = Field(default="auto", alias="S3_REGION")
    s3_endpoint_url: str | None = Field(default=None, alias="S3_ENDPOINT_URL")
    s3_access_key_id: str | None = Field(default=None, alias="S3_ACCESS_KEY_ID")
    s3_secret_access_key: str | None = Field(default=None, alias="S3_SECRET_ACCESS_KEY")
    s3_public_base_url: str | None = Field(default=None, alias="S3_PUBLIC_BASE_URL")
    chunk_target_size: int = Field(default=1600, alias="CHUNK_TARGET_SIZE")
    chunk_min_size: int = Field(default=500, alias="CHUNK_MIN_SIZE")
    chunk_merge_similarity: float = Field(default=0.92, alias="CHUNK_MERGE_SIMILARITY")
    lexical_index_path: str = Field(
        default="data/keyword_index.db", alias="LEXICAL_INDEX_PATH"
    )
    query_shortlist_pages: int = Field(default=10, alias="QUERY_SHORTLIST_PAGES")
    query_semantic_page_limit: int = Field(default=30, alias="QUERY_SEMANTIC_PAGE_LIMIT")
    query_keyword_chunk_limit: int = Field(default=40, alias="QUERY_KEYWORD_CHUNK_LIMIT")
    query_semantic_chunk_limit: int = Field(default=40, alias="QUERY_SEMANTIC_CHUNK_LIMIT")
    query_final_prompt_chunks: int = Field(default=20, alias="QUERY_FINAL_PROMPT_CHUNKS")
    query_max_semantic_variants: int = Field(
        default=3, alias="QUERY_MAX_SEMANTIC_VARIANTS"
    )
    query_max_keywords: int = Field(default=5, alias="QUERY_MAX_KEYWORDS")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
