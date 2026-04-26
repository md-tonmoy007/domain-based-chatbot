"""
Parses a PDF byte stream into sections with typed content (text, images, tables).
Uses pymupdf for text/image extraction and pdfplumber for table extraction.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import fitz  # pymupdf
import pdfplumber


@dataclass
class PdfSectionRaw:
    section_title: str
    heading_path: list[str]
    page_start: int   # 0-based page index
    page_end: int     # inclusive
    text_blocks: list[str] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)   # raw PNG/JPEG bytes
    tables: list[str] = field(default_factory=list)     # markdown-formatted tables


@dataclass
class PdfParseResult:
    title: str
    page_count: int
    sections: list[PdfSectionRaw]


class PdfParserClient:
    # Pages per synthetic section when no outline is found
    _FALLBACK_PAGES_PER_SECTION = 10

    def parse(self, file_bytes: bytes) -> PdfParseResult:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        title = doc.metadata.get("title") or ""
        page_count = doc.page_count

        boundaries = self._extract_section_boundaries(doc)
        sections = self._build_sections(doc, boundaries, file_bytes)

        doc.close()
        if not title:
            title = sections[0].section_title if sections else "Untitled"
        return PdfParseResult(title=title, page_count=page_count, sections=sections)

    # ------------------------------------------------------------------
    # Section boundary detection
    # ------------------------------------------------------------------

    def _extract_section_boundaries(
        self, doc: fitz.Document
    ) -> list[tuple[str, list[str], int]]:
        """Return list of (section_title, heading_path, page_index) from TOC or heuristics."""
        toc = doc.get_toc(simple=False)
        if toc:
            return self._boundaries_from_toc(toc, doc.page_count)
        boundaries = self._boundaries_from_headings(doc)
        if boundaries:
            return boundaries
        return self._boundaries_fallback(doc.page_count)

    def _boundaries_from_toc(
        self,
        toc: list,
        page_count: int,
    ) -> list[tuple[str, list[str], int]]:
        boundaries: list[tuple[str, list[str], int]] = []
        heading_stack: list[str] = []
        for entry in toc:
            level, title, page = entry[0], entry[1], entry[2] - 1  # 0-based
            page = max(0, min(page, page_count - 1))
            title = title.strip() or f"Section {len(boundaries) + 1}"
            heading_stack = heading_stack[: level - 1]
            heading_stack.append(title)
            boundaries.append((title, list(heading_stack), page))
        return boundaries

    def _boundaries_from_headings(
        self, doc: fitz.Document
    ) -> list[tuple[str, list[str], int]]:
        """Detect section headings by looking for large/bold text spans."""
        boundaries: list[tuple[str, list[str], int]] = []
        heading_stack: list[str] = []
        body_size: float = self._estimate_body_font_size(doc)

        for page_index in range(doc.page_count):
            page = doc[page_index]
            blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE).get("blocks", [])
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        size = span.get("size", 0)
                        flags = span.get("flags", 0)
                        is_bold = bool(flags & 2**4)
                        is_large = size >= body_size * 1.2
                        if text and (is_large or is_bold) and len(text) < 120:
                            level = 1 if size >= body_size * 1.5 else 2
                            heading_stack = heading_stack[: level - 1]
                            heading_stack.append(text)
                            boundaries.append((text, list(heading_stack), page_index))
                            break
        return boundaries

    def _estimate_body_font_size(self, doc: fitz.Document) -> float:
        sizes: list[float] = []
        for page_index in range(min(5, doc.page_count)):
            page = doc[page_index]
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        sizes.append(span.get("size", 12.0))
        if not sizes:
            return 12.0
        sizes.sort()
        return sizes[len(sizes) // 2]

    def _boundaries_fallback(
        self, page_count: int
    ) -> list[tuple[str, list[str], int]]:
        step = self._FALLBACK_PAGES_PER_SECTION
        boundaries = []
        for start in range(0, page_count, step):
            title = f"Pages {start + 1}–{min(start + step, page_count)}"
            boundaries.append((title, [title], start))
        return boundaries

    # ------------------------------------------------------------------
    # Section content extraction
    # ------------------------------------------------------------------

    def _build_sections(
        self,
        doc: fitz.Document,
        boundaries: list[tuple[str, list[str], int]],
        file_bytes: bytes,
    ) -> list[PdfSectionRaw]:
        if not boundaries:
            boundaries = self._boundaries_fallback(doc.page_count)

        sections: list[PdfSectionRaw] = []
        for idx, (title, heading_path, page_start) in enumerate(boundaries):
            page_end = (
                boundaries[idx + 1][2] - 1 if idx + 1 < len(boundaries) else doc.page_count - 1
            )
            page_end = max(page_start, page_end)

            text_blocks, images, tables = self._extract_page_range(
                doc, file_bytes, page_start, page_end
            )
            sections.append(
                PdfSectionRaw(
                    section_title=title,
                    heading_path=heading_path,
                    page_start=page_start,
                    page_end=page_end,
                    text_blocks=text_blocks,
                    images=images,
                    tables=tables,
                )
            )
        return sections

    def _extract_page_range(
        self,
        doc: fitz.Document,
        file_bytes: bytes,
        page_start: int,
        page_end: int,
    ) -> tuple[list[str], list[bytes], list[str]]:
        text_blocks: list[str] = []
        images: list[bytes] = []
        tables: list[str] = []

        # Text and inline images via pymupdf
        for page_index in range(page_start, page_end + 1):
            page = doc[page_index]
            text = page.get_text("text").strip()
            if text:
                text_blocks.append(text)
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    img_bytes = base_image.get("image")
                    if img_bytes and len(img_bytes) > 1024:  # skip tiny icons
                        images.append(img_bytes)
                except Exception:
                    pass

        # Tables via pdfplumber
        tables.extend(self._extract_tables(file_bytes, page_start, page_end))

        return text_blocks, images, tables

    def _extract_tables(
        self, file_bytes: bytes, page_start: int, page_end: int
    ) -> list[str]:
        markdown_tables: list[str] = []
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page_index in range(page_start, min(page_end + 1, len(pdf.pages))):
                    page = pdf.pages[page_index]
                    for table in page.extract_tables():
                        md = self._table_to_markdown(table)
                        if md:
                            markdown_tables.append(md)
        except Exception:
            pass
        return markdown_tables

    def _table_to_markdown(self, table: list[list[str | None]]) -> str:
        if not table:
            return ""
        rows = [[cell or "" for cell in row] for row in table if any(cell for cell in row)]
        if not rows:
            return ""
        header = rows[0]
        separator = ["---"] * len(header)
        body = rows[1:]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(separator) + " |",
        ]
        for row in body:
            # pad/truncate row to header width
            padded = row + [""] * max(0, len(header) - len(row))
            lines.append("| " + " | ".join(padded[: len(header)]) + " |")
        return "\n".join(lines)
