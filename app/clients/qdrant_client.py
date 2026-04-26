from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx

from app.core.config import get_settings
from app.models.documents import ChunkDocument, PageDocument, PdfChunk, PdfDocument, PdfSection
from app.utils.ids import stable_hash


@dataclass
class QdrantHit:
    id: str
    score: float
    payload: dict[str, Any] | None = None


class QdrantServiceClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        headers = {}
        if self.settings.qdrant_api_key:
            headers["api-key"] = self.settings.qdrant_api_key
        self.client = httpx.Client(
            base_url=self.settings.qdrant_url.rstrip("/"),
            headers=headers,
            timeout=self.settings.qdrant_timeout_seconds,
            follow_redirects=True,
        )

    def ensure_collections(self) -> list[str]:
        ensured: list[str] = []
        response = self._request("GET", "/collections")
        existing_collections = {
            collection["name"] for collection in response.get("result", {}).get("collections", [])
        }
        for collection_name in (
            self.settings.qdrant_collection_index,
            self.settings.qdrant_collection_content,
        ):
            if collection_name not in existing_collections:
                self._request(
                    "PUT",
                    f"/collections/{collection_name}",
                    {
                        "vectors": {
                            "size": self.settings.vector_size,
                            "distance": "Cosine",
                        }
                    },
                )
            ensured.append(collection_name)
        return ensured

    def validate(self) -> tuple[bool, str]:
        try:
            collections = self._request("GET", "/collections")
            count = len(collections.get("result", {}).get("collections", []))
            return True, f"Qdrant reachable with {count} collection(s)"
        except Exception as exc:  # pragma: no cover - network path
            return False, f"Qdrant connection failed: {exc}"

    def get_index_payload(self, doc_id: str) -> dict[str, Any] | None:
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_index}/points/scroll",
            {
                "filter": _must_filter([_match_value_condition("doc_id", doc_id)]),
                "limit": 1,
                "with_payload": True,
                "with_vector": False,
            },
        )
        points = response.get("result", {}).get("points", [])
        if not points:
            return None
        return points[0].get("payload")

    def replace_page(
        self,
        page: PageDocument,
        summary: str,
        summary_vector: list[float],
        chunk_count: int,
        crawl_job_id: str,
        raw_storage: dict[str, str | None] | None = None,
    ) -> None:
        raw_storage = raw_storage or {}
        self._request(
            "PUT",
            f"/collections/{self.settings.qdrant_collection_index}/points",
            {
                "wait": True,
                "points": [
                    {
                        "id": _point_id(page.doc_id),
                        "vector": summary_vector,
                        "payload": {
                            "doc_id": page.doc_id,
                            "domain": page.domain,
                            "url": page.url,
                            "canonical_url": page.canonical_url,
                            "title": page.title,
                            "summary": summary,
                            "page_hash": page.page_hash,
                            "chunk_count": chunk_count,
                            "last_crawled_at": page.last_crawled_at,
                            "crawl_job_id": crawl_job_id,
                            "raw_markdown_key": raw_storage.get("raw_markdown_key"),
                            "raw_metadata_key": raw_storage.get("raw_metadata_key"),
                            "raw_markdown_url": raw_storage.get("raw_markdown_url"),
                            "raw_metadata_url": raw_storage.get("raw_metadata_url"),
                        },
                    }
                ],
            },
        )

    def replace_chunks(self, doc_id: str, chunks: list[ChunkDocument], vectors: list[list[float]]) -> None:
        self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_content}/points/delete",
            {
                "wait": True,
                "filter": _must_filter([_match_value_condition("doc_id", doc_id)]),
            },
        )
        if not chunks:
            return

        points: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                {
                    "id": _point_id(chunk.chunk_id),
                    "vector": vector,
                    "payload": {
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "domain": chunk.domain,
                        "url": chunk.url,
                        "title": chunk.title,
                        "chunk_index": chunk.chunk_index,
                        "chunk_text": chunk.chunk_text,
                        "chunk_markdown": chunk.chunk_markdown,
                        "heading_path": chunk.heading_path,
                        "token_count": chunk.token_count,
                        "last_crawled_at": chunk.last_crawled_at,
                    },
                }
            )

        self._request(
            "PUT",
            f"/collections/{self.settings.qdrant_collection_content}/points",
            {
                "wait": True,
                "points": points,
            },
        )

    def ensure_pdf_collections(self) -> list[str]:
        ensured: list[str] = []
        response = self._request("GET", "/collections")
        existing_collections = {
            collection["name"] for collection in response.get("result", {}).get("collections", [])
        }
        for collection_name in (
            self.settings.qdrant_collection_pdf_document,
            self.settings.qdrant_collection_pdf_section,
            self.settings.qdrant_collection_pdf_chunks,
        ):
            if collection_name not in existing_collections:
                self._request(
                    "PUT",
                    f"/collections/{collection_name}",
                    {
                        "vectors": {
                            "size": self.settings.vector_size,
                            "distance": "Cosine",
                        }
                    },
                )
            ensured.append(collection_name)
        return ensured

    def get_pdf_document_payload(self, doc_id: str) -> dict[str, Any] | None:
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_pdf_document}/points/scroll",
            {
                "filter": _must_filter([_match_value_condition("doc_id", doc_id)]),
                "limit": 1,
                "with_payload": True,
                "with_vector": False,
            },
        )
        points = response.get("result", {}).get("points", [])
        if not points:
            return None
        return points[0].get("payload")

    def replace_pdf_document(
        self,
        doc: PdfDocument,
        summary: str,
        summary_vector: list[float],
    ) -> None:
        self._request(
            "PUT",
            f"/collections/{self.settings.qdrant_collection_pdf_document}/points",
            {
                "wait": True,
                "points": [
                    {
                        "id": _point_id(doc.doc_id),
                        "vector": summary_vector,
                        "payload": {
                            "doc_id": doc.doc_id,
                            "domain": doc.domain,
                            "filename": doc.filename,
                            "title": doc.title,
                            "page_count": doc.page_count,
                            "file_hash": doc.file_hash,
                            "last_ingested_at": doc.last_ingested_at,
                            "url": f"pdf://{doc.domain}/{doc.filename}",
                            "summary": summary,
                        },
                    }
                ],
            },
        )

    def replace_pdf_sections(
        self,
        doc_id: str,
        sections: list[PdfSection],
        summaries: list[str],
        vectors: list[list[float]],
    ) -> None:
        self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_pdf_section}/points/delete",
            {
                "wait": True,
                "filter": _must_filter([_match_value_condition("doc_id", doc_id)]),
            },
        )
        if not sections:
            return
        points: list[dict[str, Any]] = []
        for section, summary, vector in zip(sections, summaries, vectors):
            points.append(
                {
                    "id": _point_id(section.section_id),
                    "vector": vector,
                    "payload": {
                        "section_id": section.section_id,
                        "doc_id": section.doc_id,
                        "domain": section.domain,
                        "filename": section.filename,
                        "title": section.title,
                        "section_title": section.section_title,
                        "page_start": section.page_start,
                        "page_end": section.page_end,
                        "heading_path": section.heading_path,
                        "last_ingested_at": section.last_ingested_at,
                        "url": f"pdf://{section.domain}/{section.filename}",
                        "summary": summary,
                    },
                }
            )
        self._request(
            "PUT",
            f"/collections/{self.settings.qdrant_collection_pdf_section}/points",
            {"wait": True, "points": points},
        )

    def replace_pdf_chunks(
        self,
        section_id: str,
        chunks: list[PdfChunk],
        vectors: list[list[float]],
    ) -> None:
        self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_pdf_chunks}/points/delete",
            {
                "wait": True,
                "filter": _must_filter([_match_value_condition("section_id", section_id)]),
            },
        )
        if not chunks:
            return
        points: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                {
                    "id": _point_id(chunk.chunk_id),
                    "vector": vector,
                    "payload": {
                        "chunk_id": chunk.chunk_id,
                        "section_id": chunk.section_id,
                        "doc_id": chunk.doc_id,
                        "domain": chunk.domain,
                        "filename": chunk.filename,
                        "title": chunk.title,
                        "section_title": chunk.section_title,
                        "chunk_index": chunk.chunk_index,
                        "chunk_text": chunk.chunk_text,
                        "chunk_type": chunk.chunk_type,
                        "heading_path": chunk.heading_path,
                        "page_number": chunk.page_number,
                        "token_count": chunk.token_count,
                        "last_ingested_at": chunk.last_ingested_at,
                        "url": f"pdf://{chunk.domain}/{chunk.filename}",
                    },
                }
            )
        self._request(
            "PUT",
            f"/collections/{self.settings.qdrant_collection_pdf_chunks}/points",
            {"wait": True, "points": points},
        )

    def query_pdf_sections(
        self,
        vector: list[float],
        domain: str | None,
        limit: int,
    ) -> list[QdrantHit]:
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_pdf_section}/points/query",
            {
                "query": vector,
                "filter": _domain_filter(domain),
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
        )
        return _parse_hits(response)

    def query_pdf_chunks(
        self,
        vector: list[float],
        section_ids: list[str],
        domain: str | None,
        limit: int,
    ) -> list[QdrantHit]:
        filters: list[dict[str, Any]] = [_match_any_condition("section_id", section_ids)]
        if domain:
            filters.append(_match_value_condition("domain", domain))
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_pdf_chunks}/points/query",
            {
                "query": vector,
                "filter": _must_filter(filters),
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
        )
        return _parse_hits(response)

    def query_index(self, vector: list[float], domain: str | None, limit: int) -> list[QdrantHit]:
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_index}/points/query",
            {
                "query": vector,
                "filter": _domain_filter(domain),
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
        )
        return _parse_hits(response)

    def query_chunks(
        self,
        vector: list[float],
        doc_ids: list[str],
        domain: str | None,
        limit: int,
    ) -> list[QdrantHit]:
        filters: list[dict[str, Any]] = [_match_any_condition("doc_id", doc_ids)]
        if domain:
            filters.append(_match_value_condition("domain", domain))
        response = self._request(
            "POST",
            f"/collections/{self.settings.qdrant_collection_content}/points/query",
            {
                "query": vector,
                "filter": _must_filter(filters),
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            },
        )
        return _parse_hits(response)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        response = self.client.request(method, path, json=payload)
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = response.text.strip()
            if detail:
                raise httpx.HTTPStatusError(
                    f"{exc}. Response body: {detail}",
                    request=exc.request,
                    response=exc.response,
                ) from exc
            raise
        if not response.content:
            return {}
        return response.json()


def _parse_hits(response: dict[str, Any]) -> list[QdrantHit]:
    points = response.get("result", {}).get("points", [])
    hits: list[QdrantHit] = []
    for point in points:
        payload = point.get("payload")
        logical_id = ""
        if isinstance(payload, dict):
            logical_id = str(payload.get("chunk_id") or payload.get("doc_id") or "")
        hits.append(
            QdrantHit(
                id=logical_id or str(point.get("id", "")),
                score=float(point.get("score", 0.0)),
                payload=payload,
            )
        )
    return hits


def _domain_filter(domain: str | None) -> dict[str, Any] | None:
    if not domain:
        return None
    return _must_filter([_match_value_condition("domain", domain)])


def _must_filter(conditions: list[dict[str, Any]]) -> dict[str, Any]:
    return {"must": conditions}


def _match_value_condition(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "match": {"value": value}}


def _match_any_condition(key: str, values: list[str]) -> dict[str, Any]:
    return {"key": key, "match": {"any": values}}


def _point_id(value: str) -> str:
    return str(UUID(stable_hash(value)[:32]))
