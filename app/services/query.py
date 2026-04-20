from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.clients.keyword_index_client import KeywordIndexClient
from app.clients.openai_client import OpenAIServiceClient
from app.clients.qdrant_client import QdrantHit, QdrantServiceClient
from app.core.config import get_settings
from app.models.documents import DraftChunk
from app.schemas.query import QueryRequest, QueryResponse, RetrievalHit
from app.services.hybrid_fusion import HybridFusionService, RankedChunk
from app.services.query_expander import QueryExpander
from app.services.query_preprocessor import ProcessedQuery, QueryPreprocessor
from app.utils.text import lexical_similarity, token_counter
from app.utils.url import domain_from_url, normalize_domain


class QueryService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.openai = OpenAIServiceClient()
        self.qdrant = QdrantServiceClient()
        self.keyword_index = KeywordIndexClient()
        self.preprocessor = QueryPreprocessor()
        self.expander = QueryExpander()
        self.fusion = HybridFusionService()

    def run(self, request: QueryRequest) -> QueryResponse:
        normalized_domain = (
            domain_from_url(normalize_domain(request.domain)) if request.domain else None
        )
        self.keyword_index.ensure_tables()
        processed = self.preprocessor.process(request.question)
        semantic_queries = self.expander.expand(
            request.question,
            processed,
            limit=request.max_semantic_variants,
        )

        semantic_pages = self._search_semantic_pages(semantic_queries, normalized_domain)
        keyword_pages = self._search_keyword_pages(processed, normalized_domain)
        shortlisted_pages = self.fusion.fuse_pages(
            semantic_pages=semantic_pages,
            keyword_pages=keyword_pages,
            shortlist_size=min(request.top_pages, self.settings.query_shortlist_pages),
        )
        shortlisted_doc_ids = [page.doc_id for page in shortlisted_pages]

        keyword_chunks = self._search_keyword_chunks(
            processed=processed,
            doc_ids=shortlisted_doc_ids,
            domain=normalized_domain,
        )
        semantic_chunks = self._search_semantic_chunks(
            semantic_queries=semantic_queries,
            doc_ids=shortlisted_doc_ids,
            domain=normalized_domain,
            shortlisted_pages=shortlisted_pages,
        )
        chunk_pool = self.fusion.build_chunk_pool(
            keyword_chunks=keyword_chunks,
            semantic_chunks=semantic_chunks,
            keyword_limit=self.settings.query_keyword_chunk_limit,
            semantic_limit=self.settings.query_semantic_chunk_limit,
        )
        final_chunks = self._select_final_prompt_chunks(
            chunk_pool=chunk_pool,
            limit=min(request.top_chunks, self.settings.query_final_prompt_chunks),
        )

        context_chunks = [
            DraftChunk(
                text=chunk.chunk_text,
                heading_path=chunk.heading_text.split(" > ") if chunk.heading_text else [],
            )
            for chunk in final_chunks
        ]
        source_urls = [chunk.url for chunk in final_chunks]
        answer = self.openai.answer_question(request.question, context_chunks, source_urls)
        sources = self._build_sources(final_chunks)

        return QueryResponse(
            answer=answer,
            sources=sources,
            matched_pages=[
                RetrievalHit(
                    id=page.doc_id,
                    url=page.url,
                    title=page.title,
                    score=page.fused_score,
                    semantic_score=page.semantic_score,
                    keyword_score=page.keyword_score,
                )
                for page in shortlisted_pages
            ],
            matched_chunks=[
                RetrievalHit(
                    id=chunk.chunk_id,
                    url=chunk.url,
                    title=chunk.title,
                    score=chunk.fused_score,
                    semantic_score=chunk.semantic_score or None,
                    keyword_score=chunk.keyword_score or None,
                    lane_rank=chunk.lane_rank,
                    source_lane=",".join(chunk.matched_by) if chunk.matched_by else chunk.source_lane,
                )
                for chunk in final_chunks
            ],
            debug=(
                {
                    "keywords": processed.keyword_tokens,
                    "keyword_phrases": processed.keyword_phrases,
                    "semantic_queries": semantic_queries,
                    "page_shortlist": [
                        {
                            "doc_id": page.doc_id,
                            "url": page.url,
                            "semantic_score": page.semantic_score,
                            "keyword_score": page.keyword_score,
                            "fused_score": page.fused_score,
                            "debug": page.debug,
                        }
                        for page in shortlisted_pages
                    ],
                    "chunk_pool_size": len(chunk_pool),
                    "final_prompt_chunk_ids": [chunk.chunk_id for chunk in final_chunks],
                }
                if request.debug
                else None
            ),
        )

    def _search_semantic_pages(
        self,
        semantic_queries: list[str],
        domain: str | None,
    ) -> list[dict[str, Any]]:
        vectors = self.openai.embed_texts(semantic_queries)
        hits_by_doc: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=len(vectors) or 1) as executor:
            futures = [
                executor.submit(
                    self.qdrant.query_index,
                    vector,
                    domain,
                    self.settings.query_semantic_page_limit,
                )
                for vector in vectors
            ]
        for query_index, future in enumerate(futures):
            hits = future.result()
            for rank, hit in enumerate(hits, start=1):
                payload = hit.payload or {}
                doc_id = str(payload.get("doc_id", hit.id))
                vector_score = self._normalize_qdrant_score(hit.score)
                title_bonus = lexical_similarity(semantic_queries[0], str(payload.get("title", ""))) * 0.12
                summary_bonus = lexical_similarity(
                    semantic_queries[0],
                    str(payload.get("summary", "")),
                ) * 0.18
                entry = hits_by_doc.setdefault(
                    doc_id,
                    {
                        "doc_id": doc_id,
                        "url": str(payload.get("url", "")),
                        "title": str(payload.get("title", "")),
                        "variant_hits": [],
                        "best_vector_score": 0.0,
                    },
                )
                entry["variant_hits"].append(
                    {
                        "query_index": query_index,
                        "rank": rank,
                        "vector_score": vector_score,
                    }
                )
                entry["best_vector_score"] = max(entry["best_vector_score"], vector_score)
                entry["title_bonus"] = max(entry.get("title_bonus", 0.0), title_bonus)
                entry["summary_bonus"] = max(entry.get("summary_bonus", 0.0), summary_bonus)

        ranked: list[dict[str, Any]] = []
        for entry in hits_by_doc.values():
            hits = entry["variant_hits"]
            original_supported = any(item["query_index"] == 0 for item in hits)
            multi_query_bonus = 0.1 * max(0, len(hits) - 1)
            duplicate_penalty = 0.05 if not original_supported and len(hits) == 1 else 0.0
            entry["semantic_score"] = (
                entry["best_vector_score"]
                + entry.get("title_bonus", 0.0)
                + entry.get("summary_bonus", 0.0)
                + multi_query_bonus
                - duplicate_penalty
            )
            ranked.append(entry)
        return sorted(ranked, key=lambda item: item["semantic_score"], reverse=True)

    def _search_keyword_pages(
        self,
        processed: ProcessedQuery,
        domain: str | None,
    ) -> list[dict[str, Any]]:
        rows = self.keyword_index.search_pages(processed.keyword_terms, domain, limit=50)
        ranked: list[dict[str, Any]] = []
        for row in rows:
            title = str(row.get("title", ""))
            text = " ".join(
                [
                    title,
                    str(row.get("summary", "")),
                    str(row.get("heading_text", "")),
                    str(row.get("body_text", "")),
                ]
            )
            score, details = self._keyword_score(text, title, processed.keyword_terms)
            ranked.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "url": str(row["url"]),
                    "title": title,
                    "keyword_score": score,
                    **details,
                }
            )
        return sorted(ranked, key=lambda item: item["keyword_score"], reverse=True)

    def _search_keyword_chunks(
        self,
        processed: ProcessedQuery,
        doc_ids: list[str],
        domain: str | None,
    ) -> list[dict[str, Any]]:
        rows = self.keyword_index.search_chunks(
            processed.keyword_terms,
            doc_ids,
            domain,
            limit=120,
        )
        ranked: list[dict[str, Any]] = []
        for row in rows:
            heading_text = str(row.get("heading_text", ""))
            chunk_text = str(row.get("chunk_text", ""))
            score, details = self._keyword_score(
                f"{heading_text} {chunk_text}",
                f"{row.get('title', '')} {heading_text}",
                processed.keyword_terms,
                heading_text=heading_text,
            )
            ranked.append(
                {
                    "chunk_id": str(row["chunk_id"]),
                    "doc_id": str(row["doc_id"]),
                    "url": str(row["url"]),
                    "title": str(row["title"]),
                    "heading_text": heading_text,
                    "chunk_text": chunk_text,
                    "keyword_score": score,
                    **details,
                }
            )
        return sorted(ranked, key=lambda item: item["keyword_score"], reverse=True)

    def _search_semantic_chunks(
        self,
        semantic_queries: list[str],
        doc_ids: list[str],
        domain: str | None,
        shortlisted_pages: list[Any],
    ) -> list[dict[str, Any]]:
        if not doc_ids:
            return []
        page_scores = {page.doc_id: page.semantic_score for page in shortlisted_pages}
        vectors = self.openai.embed_texts(semantic_queries)
        hits_by_chunk: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=len(vectors) or 1) as executor:
            futures = [
                executor.submit(
                    self.qdrant.query_chunks,
                    vector,
                    doc_ids,
                    domain,
                    self.settings.query_semantic_chunk_limit,
                )
                for vector in vectors
            ]
        for query_index, future in enumerate(futures):
            for rank, hit in enumerate(future.result(), start=1):
                payload = hit.payload or {}
                chunk_id = str(payload.get("chunk_id", hit.id))
                heading_text = " > ".join(payload.get("heading_path", [])) if isinstance(payload.get("heading_path"), list) else str(payload.get("heading_path", ""))
                vector_score = self._normalize_qdrant_score(hit.score)
                heading_bonus = lexical_similarity(semantic_queries[0], heading_text) * 0.1
                page_support_bonus = min(page_scores.get(str(payload.get("doc_id", "")), 0.0), 1.0) * 0.08
                entry = hits_by_chunk.setdefault(
                    chunk_id,
                    {
                        "chunk_id": chunk_id,
                        "doc_id": str(payload.get("doc_id", "")),
                        "url": str(payload.get("url", "")),
                        "title": str(payload.get("title", "")),
                        "heading_text": heading_text,
                        "chunk_text": str(payload.get("chunk_text", "")),
                        "variant_hits": [],
                        "best_vector_score": 0.0,
                    },
                )
                entry["variant_hits"].append({"query_index": query_index, "rank": rank})
                entry["best_vector_score"] = max(entry["best_vector_score"], vector_score)
                entry["heading_bonus"] = max(entry.get("heading_bonus", 0.0), heading_bonus)
                entry["page_support_bonus"] = max(entry.get("page_support_bonus", 0.0), page_support_bonus)

        ranked: list[dict[str, Any]] = []
        for entry in hits_by_chunk.values():
            multi_query_bonus = 0.08 * max(0, len(entry["variant_hits"]) - 1)
            redundancy_penalty = 0.03 if len(entry["chunk_text"]) < 80 else 0.0
            entry["semantic_score"] = (
                entry["best_vector_score"]
                + entry.get("heading_bonus", 0.0)
                + entry.get("page_support_bonus", 0.0)
                + multi_query_bonus
                - redundancy_penalty
            )
            ranked.append(entry)
        return sorted(ranked, key=lambda item: item["semantic_score"], reverse=True)

    def _keyword_score(
        self,
        text: str,
        title_text: str,
        terms: list[str],
        heading_text: str = "",
    ) -> tuple[float, dict[str, Any]]:
        lowered_text = text.lower()
        lowered_title = title_text.lower()
        heading_lower = heading_text.lower()
        token_counts = token_counter(lowered_text)
        matched_unique = 0
        balanced_tf_score = 0.0
        spam_penalty = 0.0
        title_bonus = 0.0
        heading_bonus = 0.0
        term_frequencies: dict[str, int] = {}

        for term in terms:
            frequency = self._term_frequency(term, lowered_text, token_counts)
            term_frequencies[term] = frequency
            if frequency > 0:
                matched_unique += 1
            balanced_tf_score += min(frequency, 4) * 3.0
            spam_penalty += max(frequency - 8, 0) * 2.0
            if term in lowered_title:
                title_bonus += 8.0
            if heading_lower and term in heading_lower:
                heading_bonus += 5.0

        coverage_ratio = matched_unique / max(1, len(terms))
        coverage_score = 100 * coverage_ratio + (40 if matched_unique == len(terms) and terms else 0)
        max_tf = max(term_frequencies.values(), default=0)
        if max_tf >= 12 and matched_unique == 1:
            spam_penalty += 10.0
        score = coverage_score + balanced_tf_score + title_bonus + heading_bonus - spam_penalty
        normalized_score = max(score / 170.0, 0.0)
        return normalized_score, {
            "matched_unique_terms": matched_unique,
            "term_frequencies": term_frequencies,
            "spam_penalty": spam_penalty,
        }

    def _term_frequency(self, term: str, lowered_text: str, token_counts: Counter[str]) -> int:
        if " " in term:
            return lowered_text.count(term.lower())
        return token_counts.get(term.lower(), 0)

    def _normalize_qdrant_score(self, score: float) -> float:
        return max(min((score + 1.0) / 2.0, 1.0), 0.0)

    def _select_final_prompt_chunks(
        self,
        chunk_pool: list[RankedChunk],
        limit: int,
    ) -> list[RankedChunk]:
        selected: list[RankedChunk] = []
        per_doc_counts: defaultdict[str, int] = defaultdict(int)
        for chunk in chunk_pool:
            if len(selected) >= limit:
                break
            if per_doc_counts[chunk.doc_id] >= 3 and len(selected) < max(4, limit - 4):
                continue
            if len(chunk.matched_by) > 1:
                chunk.fused_score += 0.1
            selected.append(chunk)
            per_doc_counts[chunk.doc_id] += 1
        if len(selected) < limit:
            seen_ids = {chunk.chunk_id for chunk in selected}
            for chunk in chunk_pool:
                if len(selected) >= limit:
                    break
                if chunk.chunk_id in seen_ids:
                    continue
                selected.append(chunk)
        return selected

    def _build_sources(self, chunks: list[RankedChunk]) -> list[dict[str, str]]:
        deduped_sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for chunk in chunks:
            if not chunk.url or chunk.url in seen_urls:
                continue
            seen_urls.add(chunk.url)
            deduped_sources.append({"url": chunk.url, "title": chunk.title})
        return deduped_sources
