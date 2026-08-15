import os
from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "data" / "docs"
PINECONE_INDEX_NAME = "finai-docs"


def load_environment() -> None:
    load_dotenv(BASE_DIR / ".env")

    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("PINECONE_API_KEY"):
        missing.append("PINECONE_API_KEY")

    if missing:
        raise ValueError(
            "Missing required environment variables: "
            + ", ".join(missing)
            + ". Add them to the .env file first."
        )


def get_first_pdf() -> Path | None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    return pdf_files[0] if pdf_files else None


def extract_pdf_text(pdf_path: Path) -> str:
    all_pages_text = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                all_pages_text.append(page_text.strip())

    text = "\n\n".join(all_pages_text)
    if not text.strip():
        raise ValueError(f"No text could be extracted from: {pdf_path.name}")

    return text


def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    return splitter.split_text(text)


def get_or_create_index() -> object:
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    response = pc.list_indexes()
    index_names = []
    indexes = getattr(response, "indexes", None) or response.get("indexes", [])
    for item in indexes:
        if isinstance(item, dict):
            index_names.append(item.get("name"))
        else:
            index_names.append(getattr(item, "name", None))

    if PINECONE_INDEX_NAME not in index_names:
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        print(f"Created Pinecone index: {PINECONE_INDEX_NAME}")

    return pc.Index(PINECONE_INDEX_NAME)


def store_chunks_in_pinecone(chunks: list[str], pdf_path: Path) -> int:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    index = get_or_create_index()

    vectors = []
    for i, chunk in enumerate(chunks):
        vectors.append(
            {
                "id": f"{pdf_path.stem}-{i}",
                "values": embeddings.embed_query(chunk),
                "metadata": {
                    "source": pdf_path.name,
                    "chunk_index": i,
                    "text": chunk,
                },
            }
        )

    index.upsert(vectors=vectors)
    return len(vectors)


def main() -> None:
    print("FinAI ingestion pipeline starting...")
    load_environment()

    pdf_path = get_first_pdf()
    if pdf_path is None:
        print(f"No PDF files found in: {DOCS_DIR}")
        return

    print(f"Processing first PDF: {pdf_path.name}")
    raw_text = extract_pdf_text(pdf_path)
    chunks = chunk_text(raw_text)
    print(f"Extracted {len(chunks)} chunks from the document.")

    count = store_chunks_in_pinecone(chunks, pdf_path)
    print(f"Stored {count} embeddings in Pinecone index '{PINECONE_INDEX_NAME}'.")


if __name__ == "__main__":
    main()
