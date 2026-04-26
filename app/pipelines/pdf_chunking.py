from app.clients.pdf_parser_client import PdfSectionRaw
from app.models.documents import DraftChunk, PdfDraftChunk
from app.pipelines.chunking import build_structured_chunks, semantic_merge_chunks


def build_pdf_section_chunks(
    section: PdfSectionRaw,
    image_descriptions: list[str],
    target_size: int,
    min_size: int,
    text_embeddings: list[list[float]] | None = None,
    merge_threshold: float = 0.92,
) -> list[PdfDraftChunk]:
    """
    Convert a parsed PDF section into typed PdfDraftChunks.

    Text chunks are semantically merged (same logic as the URL pipeline).
    Image and table chunks are kept as single units and never merged.
    Result is ordered: merged text chunks first, then images, then tables
    (all anchored to section.page_start — fine-grained page tracking
    is not available after section-level parsing).
    """
    result: list[PdfDraftChunk] = []

    # --- Text ---
    combined_text = "\n\n".join(block.strip() for block in section.text_blocks if block.strip())
    if combined_text:
        draft_chunks: list[DraftChunk] = build_structured_chunks(combined_text, target_size)
        if draft_chunks:
            merged = semantic_merge_chunks(
                draft_chunks,
                text_embeddings,
                min_size=min_size,
                merge_threshold=merge_threshold,
            )
            for chunk in merged:
                result.append(
                    PdfDraftChunk(
                        text=chunk.text,
                        heading_path=chunk.heading_path or section.heading_path,
                        chunk_type="text",
                        page_number=section.page_start,
                    )
                )

    # --- Images ---
    for description in image_descriptions:
        if not description.strip():
            continue
        # Split long descriptions the same way text is split
        sub_chunks = build_structured_chunks(description, target_size)
        for sub in sub_chunks:
            result.append(
                PdfDraftChunk(
                    text=sub.text,
                    heading_path=section.heading_path,
                    chunk_type="image",
                    page_number=section.page_start,
                )
            )

    # --- Tables ---
    for table_md in section.tables:
        if not table_md.strip():
            continue
        result.append(
            PdfDraftChunk(
                text=table_md,
                heading_path=section.heading_path,
                chunk_type="table",
                page_number=section.page_start,
            )
        )

    return result
