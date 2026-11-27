
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from .config import PDF_DIR, URLS_FILE

def load_pdfs():
    documents = []

    # Read all PDF files from the folder
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):

        try:
            reader = PdfReader(str(pdf_path))

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                if text.strip():

                    documents.append({
                        "text": text,
                        "source": pdf_path.name,
                        "source_type": "pdf",
                        "page": page_number,
                        "title": pdf_path.stem
                    })

            print(f"Read PDF: {pdf_path.name}")

        except Exception as exc:
            print(
                f"Could not read {pdf_path.name}: {exc}"
            )

    return documents

def read_urls():

    if not URLS_FILE.exists():
        return []

    urls = []

    for line in URLS_FILE.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if line and not line.startswith("#"):
            urls.append(line)

    return urls

def load_webpages():

    documents = []

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; DocumentRAGBot/1.0)"
    }

    for url in read_urls():

        parsed = urlparse(url)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            print(f"Skipping invalid URL: {url}")
            continue

        try:

            response = requests.get(
                url,
                headers=headers,
                timeout=20
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            # Only process HTML webpages
            if "text/html" not in content_type:

                print(f"Skipping non-HTML URL: {url}")
                continue

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            title = (
                soup.title.get_text(" ", strip=True)
                if soup.title else url
            )

            # Remove unnecessary webpage elements
            for element in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "noscript"
            ]):

                element.decompose()

            main = (
                soup.find("main")
                or soup.find("article")
                or soup.body
                or soup
            )

            text = main.get_text(
                separator="\n",
                strip=True
            )

            if text.strip():

                documents.append({
                    "text": text,
                    "source": url,
                    "source_type": "web",
                    "page": 1,
                    "title": title
                })

                print(f"Read webpage: {url}")

            else:
                print(f"No readable text found: {url}")

        except Exception as exc:

            print(
                f"Could not read {url}: {exc}"
            )

    return documents