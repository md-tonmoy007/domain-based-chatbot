from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RankedPage:
    doc_id: str
    url: str
    title: str
    fused_score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    source_type: str = "url"   # "url" | "pdf"
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RankedChunk:
    chunk_id: str
    doc_id: str
    url: str
    title: str
    chunk_text: str
    heading_text: str
    fused_score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    lane_rank: int | None = None
    source_lane: str = ""
    matched_by: list[str] = field(default_factory=list)


class HybridFusionService:
    def fuse_pages(
        self,
        semantic_pages: list[dict[str, Any]],
        keyword_pages: list[dict[str, Any]],
        shortlist_size: int,
    ) -> list[RankedPage]:
        by_doc: dict[str, RankedPage] = {}
        for rank, item in enumerate(semantic_pages, start=1):
            doc_id = str(item["doc_id"])
            record = by_doc.setdefault(
                doc_id,
                RankedPage(
                    doc_id=doc_id,
                    url=str(item["url"]),
                    title=str(item["title"]),
                    fused_score=0.0,
                    source_type=str(item.get("source_type", "url")),
                ),
            )
            record.semantic_score = float(item["semantic_score"])
            record.semantic_rank = rank
            record.debug["semantic"] = item
        for rank, item in enumerate(keyword_pages, start=1):
            doc_id = str(item["doc_id"])
            record = by_doc.setdefault(
                doc_id,
                RankedPage(
                    doc_id=doc_id,
                    url=str(item["url"]),
                    title=str(item["title"]),
                    fused_score=0.0,
                    source_type=str(item.get("source_type", "url")),
                ),
            )
            record.keyword_score = float(item["keyword_score"])
            record.keyword_rank = rank
            record.debug["keyword"] = item
        for record in by_doc.values():
            agreement_bonus = 0.08 if record.semantic_score and record.keyword_score else 0.0
            record.fused_score = record.semantic_score * 0.55 + record.keyword_score * 0.45 + agreement_bonus
        return sorted(by_doc.values(), key=lambda item: item.fused_score, reverse=True)[:shortlist_size]

    def build_chunk_pool(
        self,
        keyword_chunks: list[dict[str, Any]],
        semantic_chunks: list[dict[str, Any]],
        keyword_limit: int,
        semantic_limit: int,
    ) -> list[RankedChunk]:
        selected_keyword = keyword_chunks[:keyword_limit]
        semantic_target = semantic_limit + max(0, keyword_limit - len(selected_keyword))
        selected_semantic = semantic_chunks[:semantic_target]

        pool: dict[str, RankedChunk] = {}
        lane_sequence = [
            ("keyword", selected_keyword),
            ("semantic", selected_semantic),
        ]
        for lane, items in lane_sequence:
            for rank, item in enumerate(items, start=1):
                chunk_id = str(item["chunk_id"])
                record = pool.get(chunk_id)
                if record is None:
                    record = RankedChunk(
                        chunk_id=chunk_id,
                        doc_id=str(item["doc_id"]),
                        url=str(item["url"]),
                        title=str(item["title"]),
                        chunk_text=str(item["chunk_text"]),
                        heading_text=str(item.get("heading_text", "")),
                        fused_score=float(item.get(f"{lane}_score", 0.0)),
                        source_lane=lane,
                        lane_rank=rank,
                    )
                    pool[chunk_id] = record
                record.matched_by = sorted(set([*record.matched_by, lane]))
                if lane == "keyword":
                    record.keyword_score = float(item["keyword_score"])
                else:
                    record.semantic_score = float(item["semantic_score"])
                record.fused_score = max(
                    record.fused_score,
                    record.semantic_score + record.keyword_score + (0.1 if len(record.matched_by) > 1 else 0.0),
                )

        return sorted(pool.values(), key=lambda item: item.fused_score, reverse=True)
