from dataclasses import dataclass, field


@dataclass(slots=True)
class PageDocument:
    doc_id: str
    domain: str
    url: str
    canonical_url: str
    title: str
    markdown: str
    page_hash: str
    last_crawled_at: str


@dataclass(slots=True)
class DraftChunk:
    text: str
    heading_path: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class ChunkDocument:
    chunk_id: str
    doc_id: str
    domain: str
    url: str
    title: str
    chunk_index: int
    chunk_text: str
    chunk_markdown: str
    heading_path: list[str]
    token_count: int
    last_crawled_at: str

