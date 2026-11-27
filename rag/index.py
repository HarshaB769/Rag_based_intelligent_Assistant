
import hashlib
import json

import chromadb
from sentence_transformers import SentenceTransformer

from .config import (
    CHROMA_DIR,
    CHUNKS_FILE,
    EMBEDDING_MODEL
)

def stable_id(item):

    raw = (
        item["source"]
        + "|"
        + str(item["page"])
        + "|"
        + str(item["chunk_index"])
        + "|"
        + item["text"]
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()

def build_index(chunks):

    if not chunks:

        raise ValueError(
            "No text extracted. Add PDFs or webpage URLs first."
        )

    print(
        f"Loading embedding model: {EMBEDDING_MODEL}"
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Rebuild existing collection
    try:

        client.delete_collection(
            "document_chunks"
        )

    except Exception:
        pass

    collection = client.create_collection(

        name="document_chunks",

        metadata={
            "hnsw:space": "cosine"
        }

    )

    texts = [
        item["text"]
        for item in chunks
    ]

    # Generate embeddings
    embeddings = model.encode(

        texts,

        normalize_embeddings=True,

        show_progress_bar=True

    ).tolist()

    ids = [
        stable_id(item)
        for item in chunks
    ]

    metadatas = [

        {
            "source": item["source"],

            "source_type": item["source_type"],

            "page": item["page"],

            "title": item["title"],

            "chunk_index": item["chunk_index"]
        }

        for item in chunks

    ]

    # Store in batches
    batch_size = 100

    for start in range(
        0,
        len(chunks),
        batch_size
    ):

        end = start + batch_size

        collection.add(

            ids=ids[start:end],

            documents=texts[start:end],

            embeddings=embeddings[start:end],

            metadatas=metadatas[start:end]

        )

    # Save chunks for BM25 retrieval
    CHUNKS_FILE.write_text(

        json.dumps(
            chunks,
            ensure_ascii=False,
            indent=2
        ),

        encoding="utf-8"

    )

    print(
        f"Successfully indexed {len(chunks)} chunks."
    )