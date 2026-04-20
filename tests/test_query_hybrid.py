from app.services.hybrid_fusion import HybridFusionService
from app.services.query_preprocessor import QueryPreprocessor


def test_query_preprocessor_preserves_meaningful_phrase() -> None:
    processed = QueryPreprocessor().process(
        "Do I need english proficiency and IELTS requirements for admission?"
    )
    assert "english proficiency" in processed.keyword_phrases
    assert "ielts" in processed.keyword_tokens
    assert "requirement" in processed.keyword_tokens


def test_chunk_pool_backfills_from_semantic_lane() -> None:
    service = HybridFusionService()
    keyword_chunks = [
        {
            "chunk_id": "k1",
            "doc_id": "doc-a",
            "url": "https://example.com/a",
            "title": "A",
            "chunk_text": "keyword chunk",
            "heading_text": "Keyword",
            "keyword_score": 0.9,
        }
    ]
    semantic_chunks = [
        {
            "chunk_id": f"s{index}",
            "doc_id": f"doc-{index}",
            "url": f"https://example.com/{index}",
            "title": f"Doc {index}",
            "chunk_text": f"semantic chunk {index}",
            "heading_text": "Semantic",
            "semantic_score": 0.8 - (index * 0.01),
        }
        for index in range(1, 60)
    ]

    pool = service.build_chunk_pool(
        keyword_chunks=keyword_chunks,
        semantic_chunks=semantic_chunks,
        keyword_limit=40,
        semantic_limit=40,
    )

    assert len(pool) == 60
    assert pool[0].chunk_id == "k1"
    assert sum(1 for item in pool if "semantic" in item.matched_by) == 59


def test_chunk_pool_deduplicates_dual_lane_matches() -> None:
    service = HybridFusionService()
    keyword_chunks = [
        {
            "chunk_id": "shared",
            "doc_id": "doc-a",
            "url": "https://example.com/a",
            "title": "A",
            "chunk_text": "shared chunk",
            "heading_text": "Keyword",
            "keyword_score": 0.9,
        }
    ]
    semantic_chunks = [
        {
            "chunk_id": "shared",
            "doc_id": "doc-a",
            "url": "https://example.com/a",
            "title": "A",
            "chunk_text": "shared chunk",
            "heading_text": "Semantic",
            "semantic_score": 0.85,
        }
    ]

    pool = service.build_chunk_pool(
        keyword_chunks=keyword_chunks,
        semantic_chunks=semantic_chunks,
        keyword_limit=40,
        semantic_limit=40,
    )

    assert len(pool) == 1
    assert pool[0].matched_by == ["keyword", "semantic"]
    assert pool[0].keyword_score == 0.9
    assert pool[0].semantic_score == 0.85
