import os
from pathlib import Path

import pdfplumber
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "data" / "docs"
VECTOR_DB_DIR = BASE_DIR / "data" / "vector_db"
EMBEDDING_MODEL = "text-embedding-3-small"


def load_environment() -> None:
    load_dotenv(BASE_DIR / ".env", override=True)

    missing = []
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "your_openai_api_key_here":
        missing.append("OPENAI_API_KEY")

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


def store_chunks_in_faiss(chunks: list[str], pdf_path: Path) -> int:
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    metadata = [
        {"source": pdf_path.name, "chunk_index": i}
        for i in range(len(chunks))
    ]
    vector_store = FAISS.from_texts(chunks, embeddings, metadatas=metadata)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(VECTOR_DB_DIR))
    return len(chunks)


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

    count = store_chunks_in_faiss(chunks, pdf_path)
    print(f"Stored {count} embeddings in local FAISS database: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    main()
