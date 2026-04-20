import re

from app.models.documents import ChunkDocument
from app.utils.text import clean_text


MARKDOWN_SYNTAX_RE = re.compile(r"[#*_>`~\[\]\(\)\-]{1,}")
HEADING_RE = re.compile(r"(?m)^#{1,6}\s+(.+)$")


def build_page_lexical_fields(markdown: str, summary: str) -> tuple[str, str]:
    heading_text = " | ".join(
        clean_text(match.group(1)) for match in HEADING_RE.finditer(markdown) if match.group(1).strip()
    )
    body_text = clean_text(MARKDOWN_SYNTAX_RE.sub(" ", markdown))
    return heading_text, clean_text(f"{summary} {body_text}")


def build_chunk_heading_text(chunk: ChunkDocument) -> str:
    return clean_text(" > ".join(chunk.heading_path))
