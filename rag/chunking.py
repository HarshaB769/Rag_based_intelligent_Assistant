
import re

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150
):

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = min(
            start + chunk_size,
            len(text)
        )

        # Find a natural sentence or word boundary
        if end < len(text):

            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
                text.rfind(" ", start, end)
            )

            if boundary > start + int(chunk_size * 0.6):
                end = boundary + 1

        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        # Maintain overlap between chunks
        start = max(
            end - overlap,
            start + 1
        )

    return chunks

def make_chunks(documents):

    all_chunks = []

    for document in documents:

        pieces = chunk_text(
            document["text"]
        )

        for index, piece in enumerate(pieces):

            all_chunks.append({

                "text": piece,

                "source": document["source"],

                "source_type": document["source_type"],

                "page": int(document["page"]),

                "title": document["title"],

                "chunk_index": index

            })

    return all_chunks