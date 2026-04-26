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


# --- PDF document hierarchy ---


@dataclass(slots=True)
class PdfDocument:
    doc_id: str
    domain: str
    filename: str
    title: str
    page_count: int
    file_hash: str
    last_ingested_at: str


@dataclass(slots=True)
class PdfSection:
    section_id: str
    doc_id: str
    domain: str
    filename: str
    title: str          # PDF document title
    section_title: str  # heading of this section
    page_start: int
    page_end: int
    heading_path: list[str]
    last_ingested_at: str


@dataclass(slots=True)
class PdfDraftChunk:
    """Intermediate chunk produced during PDF parsing — not persisted directly."""
    text: str
    heading_path: list[str]
    chunk_type: str   # "text" | "image" | "table"
    page_number: int

    @property
    def size(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class PdfChunk:
    chunk_id: str
    section_id: str
    doc_id: str
    domain: str
    filename: str
    title: str
    section_title: str
    chunk_index: int
    chunk_text: str
    chunk_type: str   # "text" | "image" | "table"
    heading_path: list[str]
    page_number: int
    token_count: int
    last_ingested_at: str

