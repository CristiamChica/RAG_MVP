def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    """ Split cleaned text into overlapping chunks for embedding."""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

import re

import re

def chunk_by_paragraphs(text: str, max_chunk_size: int = 900, overlap_paragraphs: int = 1) -> list:
    """Chunk text by grouping whole paragraphs, respecting a maximum character size.

    Behavior:
    - Splits by blank lines first (paragraph separators).
    - If that produces a single huge paragraph, falls back to fixed-size chunking.
    - If individual paragraphs exceed max_chunk_size, they are broken into sub-chunks.
    """
    # 1. Split into paragraphs (handles double newlines)
    paragraphs = [p.strip() for p in re.split(r'(?:\r?\n){2,}', text) if p.strip()]

    # If no blank-line paragraphing found and the single paragraph is huge, fall back
    if len(paragraphs) == 1 and len(paragraphs[0]) > max_chunk_size:
        # Use the simple fixed-size chunker to break large monolithic text
        return chunk_text(paragraphs[0], chunk_size=max_chunk_size, overlap=0)

    chunks = []
    current_chunk = ""

    for para in paragraphs:
        # If a single paragraph is larger than max_chunk_size, break it into subchunks first
        if len(para) > max_chunk_size:
            sub_paras = chunk_text(para, chunk_size=max_chunk_size, overlap=0)
        else:
            sub_paras = [para]

        for sp in sub_paras:
            # If adding this paragraph/sub-paragraph would exceed chunk size → start new chunk
            if len(current_chunk) + (1 if current_chunk else 0) + len(sp) > max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                # Create overlap: include last N paragraphs from the last saved chunk (if any)
                if overlap_paragraphs > 0 and len(chunks) > 0:
                    last_chunk = chunks[-1]
                    last_paras = [p for p in last_chunk.split("\n") if p.strip()]
                    keep = last_paras[-overlap_paragraphs:] if last_paras else []
                    current_chunk = "\n".join(keep + [sp]).strip()
                else:
                    current_chunk = sp
            else:
                # Otherwise keep adding paragraphs/sub-paragraphs to the same chunk
                if current_chunk:
                    current_chunk += "\n" + sp
                else:
                    current_chunk = sp

    # Add the final chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks
