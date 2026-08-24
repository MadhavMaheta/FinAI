from pathlib import Path

import streamlit as st

from chat import answer_question
from ingest import (
    chunk_text,
    extract_pdf_text,
    get_first_pdf,
    load_environment,
    store_chunks_in_faiss,
)

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "data" / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def unique_upload_path(directory: Path, filename: str) -> Path:
    """Return a unique file path for the uploaded file name."""
    original = Path(filename)
    candidate = directory / original.name
    counter = 1

    while candidate.exists():
        candidate = directory / f"{original.stem}_{counter}{original.suffix}"
        counter += 1

    return candidate


st.set_page_config(page_title="FinAI", page_icon="📄")
st.title("FinAI")
st.caption("Ask questions about the first indexed financial PDF.")

uploaded_file = st.file_uploader(
    "Upload a company financial PDF",
    type=["pdf"],
    help="Select a PDF to store locally in the data/docs directory.",
)

if uploaded_file is not None:
    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.get("last_upload") != upload_key:
        destination = unique_upload_path(DOCS_DIR, uploaded_file.name)
        destination.write_bytes(uploaded_file.getvalue())
        st.session_state.last_upload = upload_key
        st.success(f"Saved successfully: {destination.relative_to(BASE_DIR)}")

if st.button("Process first PDF", type="primary"):
    try:
        load_environment()
        pdf_path = get_first_pdf()
        if pdf_path is None:
            st.warning("Upload a PDF first.")
        else:
            chunks = chunk_text(extract_pdf_text(pdf_path))
            count = store_chunks_in_faiss(chunks, pdf_path)
            st.success(f"Indexed {count} chunks from {pdf_path.name}.")
    except Exception as error:
        st.error(str(error))

st.subheader("Saved PDFs")
files = sorted(DOCS_DIR.glob("*.pdf"))

if files:
    for file_path in files:
        st.write(f"- {file_path.name}")
else:
    st.write("No PDFs uploaded yet.")

st.subheader("Financial Q&A")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask about the indexed financial document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            try:
                answer, sources = answer_question(question)
                st.write(answer)
                if sources:
                    st.caption("Source: " + ", ".join(sources))
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception as error:
                st.error(str(error))
