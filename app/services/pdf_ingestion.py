import logging
from collections import Counter
from datetime import datetime, timezone

from app.clients.keyword_index_client import KeywordIndexClient
from app.clients.openai_client import OpenAIServiceClient
from app.clients.pdf_parser_client import PdfParserClient, PdfSectionRaw
from app.clients.qdrant_client import QdrantServiceClient
from app.clients.s3_client import S3StorageClient
from app.core.config import get_settings
from app.models.documents import PdfChunk, PdfDocument, PdfSection
from app.pipelines.chunking import build_structured_chunks
from app.pipelines.pdf_chunking import build_pdf_section_chunks
from app.services.job_store import job_store
from app.utils.ids import stable_hash
from app.utils.text import rough_token_count
from app.utils.url import domain_from_url, normalize_domain


logger = logging.getLogger(__name__)


class PdfIngestionService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.parser = PdfParserClient()
        self.openai = OpenAIServiceClient()
        self.qdrant = QdrantServiceClient()
        self.keyword_index = KeywordIndexClient()
        self.s3 = S3StorageClient()

    def run(
        self,
        job_id: str,
        domain: str,
        file_bytes: bytes,
        filename: str,
        force_reingest: bool = False,
    ) -> None:
        # Normalize to bare hostname ("shouroukmedia.com") so it matches
        # the domain field used in URL-based collections and query filters.
        domain = domain_from_url(normalize_domain(domain))

        logger.info(
            "[job:%s] Starting PDF ingestion — file=%s domain=%s size=%d bytes force_reingest=%s",
            job_id, filename, domain, len(file_bytes), force_reingest,
        )
        job_store.update(job_id, status="running", filename=filename)
        try:
            self.qdrant.ensure_pdf_collections()
            self.keyword_index.ensure_pdf_tables()
            logger.debug("[job:%s] PDF collections and FTS5 tables ensured", job_id)

            doc_id = stable_hash(f"{domain}/{filename}")
            file_hash = stable_hash(file_bytes.hex())

            # Duplicate check
            if not force_reingest:
                existing = self.qdrant.get_pdf_document_payload(doc_id)
                if existing and existing.get("file_hash") == file_hash:
                    logger.info(
                        "[job:%s] Skipping %s — file hash unchanged, already indexed",
                        job_id, filename,
                    )
                    job_store.update(job_id, status="completed", sections_indexed=0, chunks_indexed=0)
                    return
                if existing:
                    logger.info(
                        "[job:%s] File %s changed (hash mismatch) — re-ingesting",
                        job_id, filename,
                    )
                else:
                    logger.info("[job:%s] New file %s — ingesting for the first time", job_id, filename)

            # Archive to S3 (optional — skipped if not configured)
            self._archive_to_s3(job_id, domain, filename, file_bytes, doc_id, file_hash)

            # Parse PDF
            logger.info("[job:%s] Parsing PDF: %s", job_id, filename)
            parse_result = self.parser.parse(file_bytes)
            logger.info(
                "[job:%s] Parsed '%s': %d page(s), %d section(s) detected",
                job_id, parse_result.title, parse_result.page_count, len(parse_result.sections),
            )
            job_store.update(job_id, sections_discovered=len(parse_result.sections))

            # Document-level summary
            logger.info("[job:%s] Generating document summary for '%s'", job_id, parse_result.title)
            condensed = self._condense_for_summary(parse_result)
            doc_summary = self.openai.summarize_pdf_document(parse_result.title, condensed)
            doc_summary_vector = self.openai.embed_texts([doc_summary])[0]

            pdf_doc = PdfDocument(
                doc_id=doc_id,
                domain=domain,
                filename=filename,
                title=parse_result.title,
                page_count=parse_result.page_count,
                file_hash=file_hash,
                last_ingested_at=datetime.now(timezone.utc).isoformat(),
            )
            self.qdrant.replace_pdf_document(pdf_doc, doc_summary, doc_summary_vector)
            logger.debug("[job:%s] Document record stored in Qdrant (pdf-document-index)", job_id)

            sections_indexed = 0
            chunks_indexed = 0
            total_sections = len(parse_result.sections)

            all_sections: list[PdfSection] = []
            all_section_summaries: list[str] = []
            all_section_vectors: list[list[float]] = []

            now = datetime.now(timezone.utc).isoformat()

            for sec_num, raw_section in enumerate(parse_result.sections, start=1):
                result = self._process_section(
                    job_id=job_id,
                    sec_num=sec_num,
                    total_sections=total_sections,
                    raw_section=raw_section,
                    doc_id=doc_id,
                    domain=domain,
                    filename=filename,
                    doc_title=parse_result.title,
                    now=now,
                )
                if result is None:
                    continue
                section, section_summary, section_vector, chunk_count = result
                all_sections.append(section)
                all_section_summaries.append(section_summary)
                all_section_vectors.append(section_vector)
                sections_indexed += 1
                chunks_indexed += chunk_count

            # Batch-store all section summaries
            if all_sections:
                self.qdrant.replace_pdf_sections(
                    doc_id, all_sections, all_section_summaries, all_section_vectors
                )
                logger.debug(
                    "[job:%s] %d section summary vector(s) stored in Qdrant (pdf-section-index)",
                    job_id, len(all_sections),
                )

            job_store.update(
                job_id,
                status="completed",
                sections_indexed=sections_indexed,
                chunks_indexed=chunks_indexed,
            )
            logger.info(
                "[job:%s] Completed — %d/%d section(s) indexed, %d chunk(s) total",
                job_id, sections_indexed, total_sections, chunks_indexed,
            )
        except Exception as exc:
            logger.exception("[job:%s] PDF ingestion failed: %s", job_id, exc)
            job_store.update(job_id, status="failed", error=f"{type(exc).__name__}: {exc}")

    def _process_section(
        self,
        job_id: str,
        sec_num: int,
        total_sections: int,
        raw_section: PdfSectionRaw,
        doc_id: str,
        domain: str,
        filename: str,
        doc_title: str,
        now: str,
    ) -> tuple[PdfSection, str, list[float], int] | None:
        """Process one PDF section end-to-end.

        Returns (section, summary, summary_vector, chunk_count) or None if skipped.
        """
        logger.info(
            "[job:%s] [%d/%d] Section: '%s' (pages %d–%d) — %d text block(s), %d image(s), %d table(s)",
            job_id, sec_num, total_sections,
            raw_section.section_title,
            raw_section.page_start + 1, raw_section.page_end + 1,
            len(raw_section.text_blocks),
            len(raw_section.images),
            len(raw_section.tables),
        )

        section_id = stable_hash(f"{doc_id}:{raw_section.section_title}:{raw_section.page_start}")
        section = PdfSection(
            section_id=section_id,
            doc_id=doc_id,
            domain=domain,
            filename=filename,
            title=doc_title,
            section_title=raw_section.section_title,
            page_start=raw_section.page_start,
            page_end=raw_section.page_end,
            heading_path=raw_section.heading_path,
            last_ingested_at=now,
        )

        # Describe images via GPT Vision
        image_descriptions: list[str] = []
        if raw_section.images:
            logger.debug(
                "[job:%s]   Describing %d image(s) via GPT Vision",
                job_id, len(raw_section.images),
            )
            for img_idx, img_bytes in enumerate(raw_section.images, start=1):
                desc = self.openai.describe_image(img_bytes, context=raw_section.section_title)
                image_descriptions.append(desc)
                logger.debug(
                    "[job:%s]   Image %d/%d described (%d chars)",
                    job_id, img_idx, len(raw_section.images), len(desc),
                )

        # Pre-embed text blocks for semantic merge
        section_text = "\n\n".join(raw_section.text_blocks)
        text_only_embeddings: list[list[float]] | None = None
        draft_text_chunks = build_structured_chunks(section_text, self.settings.chunk_target_size)
        if draft_text_chunks:
            text_only_embeddings = self.openai.embed_texts([c.text for c in draft_text_chunks])
            logger.debug(
                "[job:%s]   Text pre-chunked into %d block(s) for semantic merge",
                job_id, len(draft_text_chunks),
            )

        # Build final typed chunks (text + images + tables)
        draft_chunks = build_pdf_section_chunks(
            section=raw_section,
            image_descriptions=image_descriptions,
            target_size=self.settings.chunk_target_size,
            min_size=self.settings.chunk_min_size,
            text_embeddings=text_only_embeddings,
            merge_threshold=self.settings.chunk_merge_similarity,
        )
        if not draft_chunks:
            logger.debug(
                "[job:%s]   No chunks produced for section '%s' — skipping",
                job_id, raw_section.section_title,
            )
            return None

        type_counts = Counter(c.chunk_type for c in draft_chunks)
        logger.debug(
            "[job:%s]   %d chunk(s) built — text=%d image=%d table=%d",
            job_id, len(draft_chunks),
            type_counts.get("text", 0), type_counts.get("image", 0), type_counts.get("table", 0),
        )

        chunk_docs = self._build_chunk_documents(section, draft_chunks, now)
        chunk_vectors = self.openai.embed_texts([c.chunk_text for c in chunk_docs])
        logger.debug("[job:%s]   Embedded %d chunk vector(s)", job_id, len(chunk_docs))

        # Section summary + vector
        section_summary = self.openai.summarize_pdf_section(
            section.section_title, section.heading_path, section_text[:12000]
        )
        section_vector = self.openai.embed_texts([section_summary])[0]
        logger.debug(
            "[job:%s]   Section summary generated (%d chars)", job_id, len(section_summary)
        )

        # Persist chunks and keyword index
        self.qdrant.replace_pdf_chunks(section_id, chunk_docs, chunk_vectors)
        heading_text = " > ".join(raw_section.heading_path)
        self.keyword_index.replace_pdf_section(section, section_summary, heading_text, section_text)
        self.keyword_index.replace_pdf_chunks(chunk_docs)

        logger.info(
            "[job:%s]   Section '%s' indexed: %d chunk(s) [text=%d image=%d table=%d]",
            job_id, raw_section.section_title, len(chunk_docs),
            type_counts.get("text", 0), type_counts.get("image", 0), type_counts.get("table", 0),
        )
        return section, section_summary, section_vector, len(chunk_docs)

    def _build_chunk_documents(
        self,
        section: PdfSection,
        draft_chunks: list,
        now: str,
    ) -> list[PdfChunk]:
        docs: list[PdfChunk] = []
        for index, chunk in enumerate(draft_chunks):
            chunk_id = stable_hash(f"{section.section_id}:{index}:{chunk.text}")
            docs.append(
                PdfChunk(
                    chunk_id=chunk_id,
                    section_id=section.section_id,
                    doc_id=section.doc_id,
                    domain=section.domain,
                    filename=section.filename,
                    title=section.title,
                    section_title=section.section_title,
                    chunk_index=index,
                    chunk_text=chunk.text,
                    chunk_type=chunk.chunk_type,
                    heading_path=chunk.heading_path,
                    page_number=chunk.page_number,
                    token_count=rough_token_count(chunk.text),
                    last_ingested_at=now,
                )
            )
        return docs

    def _condense_for_summary(self, parse_result) -> str:
        section_titles = [s.section_title for s in parse_result.sections]
        first_text = ""
        for section in parse_result.sections:
            if section.text_blocks:
                first_text = " ".join(section.text_blocks)[:2000]
                break
        return f"Sections: {', '.join(section_titles)}\n\n{first_text}"

    def _archive_to_s3(
        self,
        job_id: str,
        domain: str,
        filename: str,
        file_bytes: bytes,
        doc_id: str,
        file_hash: str,
    ) -> None:
        if not self.s3.is_configured():
            logger.debug("[job:%s] S3 not configured — skipping archive", job_id)
            return
        safe_name = filename.replace("/", "-").replace("\\", "-")
        base_key = f"raw_pdfs/{job_id}/{domain}/{safe_name}"
        self.s3.upload_bytes(f"{base_key}.pdf", file_bytes, content_type="application/pdf")
        self.s3.upload_json(
            f"{base_key}.json",
            {
                "doc_id": doc_id,
                "domain": domain,
                "filename": filename,
                "file_hash": file_hash,
                "job_id": job_id,
            },
        )
        logger.debug("[job:%s] Archived to S3: %s.pdf / .json", job_id, base_key)
