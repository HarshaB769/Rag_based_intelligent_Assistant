
from rag.loaders import (
    load_pdfs,
    load_webpages
)

from rag.chunking import make_chunks

from rag.index import build_index

def main():

    print("\n=== Document ingestion started ===")

    # Step 1: Extract PDF documents
    pdf_documents = load_pdfs()

    # Step 2: Extract external webpages
    web_documents = load_webpages()

    print(
        f"PDF pages with text: {len(pdf_documents)}"
    )

    print(
        f"Webpages with text: {len(web_documents)}"
    )

    # Step 3: Combine documents
    documents = (
        pdf_documents + web_documents
    )

    # Step 4: Create chunks
    chunks = make_chunks(
        documents
    )

    print(
        f"Total chunks created: {len(chunks)}"
    )

    if not chunks:

        print(
            "No documents found. Add PDFs to "
            "data/pdfs and URLs to data/urls.txt."
        )

        return

    # Step 5: Generate embeddings
    # Step 6: Store vectors in ChromaDB
    build_index(chunks)

    print(
        "=== Ingestion completed successfully ===\n"
    )

if __name__ == "__main__":

    main()