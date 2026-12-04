from typing import List
import logfire


def _split_oversized_block(block: str, chunk_size: int) -> List[str]:
    """Split a block larger than chunk_size by single newlines, then hard-slice if needed."""
    lines = block.split("\n")
    parts: List[str] = []
    curr = ""

    for line in lines:
        if len(line) > chunk_size:
            if curr.strip():
                parts.append(curr.strip())
                curr = ""
            for i in range(0, len(line), chunk_size):
                piece = line[i : i + chunk_size].strip()
                if piece:
                    parts.append(piece)
        elif len(curr) + len(line) + 1 <= chunk_size:
            curr = f"{curr}\n{line}" if curr else line
        else:
            if curr.strip():
                parts.append(curr.strip())
            curr = line

    if curr.strip():
        parts.append(curr.strip())
    return parts


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    Paragraph-aware chunker that splits by double newlines and falls back to
    single-newline / fixed-size splitting for dense HTML or text blocks.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        paragraphs = text.split("\n\n")
        chunks: List[str] = []
        current_chunk = ""

        for p in paragraphs:
            if len(p) > chunk_size:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                chunks.extend(_split_oversized_block(p, chunk_size))
            elif len(current_chunk) + len(p) + 2 <= chunk_size:
                current_chunk = f"{current_chunk}\n\n{p}" if current_chunk else p
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = p

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        valid_chunks = [c for c in chunks if c.strip()]
        logfire.info(f"✅ Generated {len(valid_chunks)} chunks")
        return valid_chunks
