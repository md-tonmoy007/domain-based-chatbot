import logging
from datetime import datetime, timezone

from app.clients.firecrawl_client import FirecrawlClient
from app.clients.keyword_index_client import KeywordIndexClient
from app.clients.openai_client import OpenAIServiceClient
from app.clients.qdrant_client import QdrantServiceClient
from app.core.config import get_settings
from app.models.documents import ChunkDocument, DraftChunk, PageDocument
from app.pipelines.chunking import build_structured_chunks, semantic_merge_chunks
from app.pipelines.lexical_indexing import build_page_lexical_fields
from app.schemas.ingestion import IngestionRequest
from app.services.job_store import job_store
from app.services.raw_storage import RawPageStorageService
from app.utils.ids import stable_hash
from app.utils.text import rough_token_count


logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.firecrawl = FirecrawlClient()
        self.openai = OpenAIServiceClient()
        self.qdrant = QdrantServiceClient()
        self.keyword_index = KeywordIndexClient()
        self.raw_storage = RawPageStorageService()

    def run(self, job_id: str, request: IngestionRequest) -> None:
        job_store.update(job_id, status="running")
        try:
            self.qdrant.ensure_collections()
            self.keyword_index.ensure_tables()
            pages = self.firecrawl.crawl_domain(request.domain, request.max_pages)
            job_store.update(job_id, pages_discovered=len(pages))
            pages_indexed = 0
            chunks_indexed = 0

            for page in pages:
                existing = None if request.force_recrawl else self.qdrant.get_index_payload(page.doc_id)
                if existing and existing.get("page_hash") == page.page_hash:
                    continue

                summary = self.openai.summarize_page(page.title, page.url, page.markdown)
                summary_vector = self.openai.embed_texts([summary])[0]
                raw_storage = self.raw_storage.archive_page(
                    page,
                    job_id,
                    request.domain,
                )

                draft_chunks = build_structured_chunks(
                    page.markdown,
                    target_size=self.settings.chunk_target_size,
                )
                if not draft_chunks:
                    continue
                draft_vectors = self.openai.embed_texts([chunk.text for chunk in draft_chunks])
                merged_chunks = semantic_merge_chunks(
                    draft_chunks,
                    draft_vectors,
                    min_size=self.settings.chunk_min_size,
                    merge_threshold=self.settings.chunk_merge_similarity,
                )

                chunk_documents = self._build_chunk_documents(page, merged_chunks)
                chunk_vectors = self.openai.embed_texts(
                    [chunk.chunk_text for chunk in chunk_documents]
                )

                self.qdrant.replace_page(
                    page=page,
                    summary=summary,
                    summary_vector=summary_vector,
                    chunk_count=len(chunk_documents),
                    crawl_job_id=job_id,
                    raw_storage=raw_storage,
                )
                self.qdrant.replace_chunks(page.doc_id, chunk_documents, chunk_vectors)
                heading_text, body_text = build_page_lexical_fields(page.markdown, summary)
                self.keyword_index.replace_page(page, summary, heading_text, body_text)
                self.keyword_index.replace_chunks(chunk_documents)
                pages_indexed += 1
                chunks_indexed += len(chunk_documents)

            job_store.update(
                job_id,
                status="completed",
                pages_indexed=pages_indexed,
                chunks_indexed=chunks_indexed,
            )
        except Exception as exc:
            logger.exception("Ingestion job %s failed", job_id)
            job_store.update(
                job_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    def _build_chunk_documents(
        self,
        page: PageDocument,
        chunks: list[DraftChunk],
    ) -> list[ChunkDocument]:
        crawled_at = page.last_crawled_at or datetime.now(timezone.utc).isoformat()
        documents: list[ChunkDocument] = []
        for index, chunk in enumerate(chunks):
            chunk_hash = stable_hash(f"{page.doc_id}:{index}:{chunk.text}")
            documents.append(
                ChunkDocument(
                    chunk_id=chunk_hash,
                    doc_id=page.doc_id,
                    domain=page.domain,
                    url=page.url,
                    title=page.title,
                    chunk_index=index,
                    chunk_text=chunk.text,
                    chunk_markdown=chunk.text,
                    heading_path=chunk.heading_path,
                    token_count=rough_token_count(chunk.text),
                    last_crawled_at=crawled_at,
                )
            )
        return documents
