import pytest

from app.main import root
from app.pipelines.chunking import build_structured_chunks, semantic_merge_chunks
from app.models.documents import PageDocument
from app.services.raw_storage import RawPageStorageService
from app.utils.url import is_content_url


@pytest.mark.asyncio
async def test_root_route() -> None:
    response = await root()
    assert response["message"].endswith("is running")


def test_is_content_url_filters_static_assets() -> None:
    assert is_content_url("https://example.com/docs/getting-started")
    assert not is_content_url("https://example.com/logo.svg")
    assert not is_content_url("https://example.com/feed.xml")


def test_chunking_respects_structure() -> None:
    markdown = """
# Getting Started

Intro paragraph.

## Install

Step one.

Step two.

## Usage

Use it like this.
""".strip()

    chunks = build_structured_chunks(markdown, target_size=40)
    assert len(chunks) >= 2
    assert chunks[0].heading_path[0] == "Getting Started"


def test_semantic_merge_merges_small_chunks() -> None:
    chunks = build_structured_chunks(
        "# Title\n\nShort.\n\n## More\n\nAnother short block.",
        target_size=20,
    )
    merged = semantic_merge_chunks(
        chunks,
        embeddings=None,
        min_size=50,
        merge_threshold=0.99,
    )
    assert len(merged) == 1


def test_raw_storage_key_shape() -> None:
    service = RawPageStorageService()
    page = PageDocument(
        doc_id="doc123",
        domain="example.com",
        url="https://example.com/docs/getting-started",
        canonical_url="https://example.com/docs/getting-started",
        title="Example",
        markdown="# Title",
        page_hash="hash456",
        last_crawled_at="2026-04-20T00:00:00+00:00",
    )
    markdown_key, metadata_key = service.build_object_keys(
        page,
        "job789",
        "https://astateqatar.com/",
    )
    assert markdown_key == "raw_pages/job789/astateqatar.com/docs-getting-started.md"
    assert metadata_key == "raw_pages/job789/astateqatar.com/docs-getting-started.json"


def test_raw_storage_key_uses_index_for_root_url() -> None:
    service = RawPageStorageService()
    page = PageDocument(
        doc_id="doc123",
        domain="example.com",
        url="https://example.com/",
        canonical_url="https://example.com/",
        title="Example",
        markdown="# Title",
        page_hash="hash456",
        last_crawled_at="2026-04-20T00:00:00+00:00",
    )
    markdown_key, metadata_key = service.build_object_keys(page, "job789", "example.com")
    assert markdown_key == "raw_pages/job789/example.com/index.md"
    assert metadata_key == "raw_pages/job789/example.com/index.json"
