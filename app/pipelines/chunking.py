from app.models.documents import DraftChunk
from app.utils.text import clean_text, cosine_similarity, lexical_similarity


def split_markdown_into_blocks(markdown: str) -> list[DraftChunk]:
    heading_stack: list[str] = []
    blocks: list[DraftChunk] = []
    paragraph_lines: list[str] = []
    in_code_block = False

    def flush_paragraph() -> None:
        if not paragraph_lines:
            return
        text = clean_text("\n".join(paragraph_lines))
        paragraph_lines.clear()
        if text:
            blocks.append(DraftChunk(text=text, heading_path=list(heading_stack)))

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            paragraph_lines.append(line)
            continue
        if in_code_block:
            paragraph_lines.append(line)
            continue
        if line.startswith("#"):
            flush_paragraph()
            heading_level = len(line) - len(line.lstrip("#"))
            heading_text = clean_text(line.lstrip("#"))
            if not heading_text:
                continue
            heading_stack[:] = heading_stack[: max(0, heading_level - 1)]
            heading_stack.append(heading_text)
            continue
        if not line.strip():
            flush_paragraph()
            continue
        paragraph_lines.append(line)

    flush_paragraph()
    return blocks


def build_structured_chunks(
    markdown: str,
    target_size: int,
) -> list[DraftChunk]:
    blocks = split_markdown_into_blocks(markdown)
    if not blocks:
        return []

    chunks: list[DraftChunk] = []
    current = DraftChunk(text="", heading_path=blocks[0].heading_path)

    for block in blocks:
        candidate = block.text if not current.text else f"{current.text}\n\n{block.text}"
        if current.text and len(candidate) > target_size:
            chunks.append(current)
            current = DraftChunk(text=block.text, heading_path=block.heading_path)
            continue
        current.text = candidate
        current.heading_path = current.heading_path or block.heading_path

    if current.text:
        chunks.append(current)
    return chunks


def merge_chunk_pair(left: DraftChunk, right: DraftChunk) -> DraftChunk:
    heading_path = left.heading_path or right.heading_path
    if left.heading_path and right.heading_path and left.heading_path != right.heading_path:
        common: list[str] = []
        for left_heading, right_heading in zip(left.heading_path, right.heading_path):
            if left_heading != right_heading:
                break
            common.append(left_heading)
        heading_path = common or heading_path
    return DraftChunk(
        text=clean_text(f"{left.text}\n\n{right.text}"),
        heading_path=heading_path,
    )


def semantic_merge_chunks(
    chunks: list[DraftChunk],
    embeddings: list[list[float]] | None,
    min_size: int,
    merge_threshold: float,
) -> list[DraftChunk]:
    merged = list(chunks)
    vectors = list(embeddings) if embeddings else None

    def similarity(index_left: int, index_right: int) -> float:
        if vectors:
            return cosine_similarity(vectors[index_left], vectors[index_right])
        return lexical_similarity(merged[index_left].text, merged[index_right].text)

    changed = True
    while changed and len(merged) > 1:
        changed = False

        for index, chunk in enumerate(list(merged)):
            if chunk.size >= min_size:
                continue
            left_score = similarity(index - 1, index) if index > 0 else -1.0
            right_score = similarity(index, index + 1) if index < len(merged) - 1 else -1.0
            if left_score < 0 and right_score < 0:
                continue
            if right_score > left_score and index < len(merged) - 1:
                merged[index : index + 2] = [merge_chunk_pair(merged[index], merged[index + 1])]
                if vectors:
                    vectors = None
                changed = True
                break
            if index > 0:
                merged[index - 1 : index + 1] = [merge_chunk_pair(merged[index - 1], merged[index])]
                if vectors:
                    vectors = None
                changed = True
                break

        if changed:
            continue

        best_index = -1
        best_score = merge_threshold
        for index in range(len(merged) - 1):
            score = similarity(index, index + 1)
            if score >= best_score:
                best_score = score
                best_index = index
        if best_index >= 0:
            merged[best_index : best_index + 2] = [
                merge_chunk_pair(merged[best_index], merged[best_index + 1])
            ]
            if vectors:
                vectors = None
            changed = True

    return merged
