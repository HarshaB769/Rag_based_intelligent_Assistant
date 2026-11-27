
import json
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import (
    CHROMA_DIR,
    CHUNKS_FILE,
    EMBEDDING_MODEL
)

from .index import stable_id

def tokenize(text):

    return re.findall(
        r"[a-zA-Z0-9_]+",
        text.lower()
    )

def retrieve(query: str, top_k: int = 6):

    if not CHUNKS_FILE.exists():

        raise RuntimeError(
            "Index not found. Run: python ingest.py"
        )

    # Load stored chunks
    chunks = json.loads(
        CHUNKS_FILE.read_text(
            encoding="utf-8"
        )
    )

    if not chunks:
        return []

    # -----------------------------
    # 1. Dense Retrieval
    # -----------------------------

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        "document_chunks"
    )

    query_embedding = model.encode(

        [query],

        normalize_embeddings=True

    ).tolist()

    dense_result = collection.query(

        query_embeddings=query_embedding,

        n_results=min(
            top_k * 3,
            len(chunks)
        ),

        include=[
            "documents",
            "metadatas"
        ]

    )

    # -----------------------------
    # 2. BM25 Keyword Retrieval
    # -----------------------------

    corpus = [

        tokenize(item["text"])

        for item in chunks

    ]

    bm25 = BM25Okapi(corpus)

    lexical_scores = bm25.get_scores(
        tokenize(query)
    )

    lexical_order = sorted(

        range(len(chunks)),

        key=lambda i: lexical_scores[i],

        reverse=True

    )[:min(top_k * 3, len(chunks))]

    # -----------------------------
    # 3. Hybrid Retrieval - RRF
    # -----------------------------

    rrf_scores = {}

    chunk_by_id = {

        stable_id(item): item

        for item in chunks

    }

    # Dense ranking
    dense_ids = dense_result.get(
        "ids",
        [[]]
    )[0]

    for rank, chunk_id in enumerate(
        dense_ids,
        start=1
    ):

        rrf_scores[chunk_id] = (

            rrf_scores.get(
                chunk_id,
                0.0
            )

            + 1 / (60 + rank)

        )

    # BM25 ranking
    for rank, position in enumerate(
        lexical_order,
        start=1
    ):

        chunk_id = stable_id(
            chunks[position]
        )

        rrf_scores[chunk_id] = (

            rrf_scores.get(
                chunk_id,
                0.0
            )

            + 1 / (60 + rank)

        )

    # Sort using combined ranking scores
    ranked_ids = sorted(

        rrf_scores,

        key=rrf_scores.get,

        reverse=True

    )

    results = [

        chunk_by_id[chunk_id]

        for chunk_id in ranked_ids[:top_k]

        if chunk_id in chunk_by_id

    ]

    return results