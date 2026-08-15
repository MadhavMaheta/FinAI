from pathlib import Path

import streamlit as st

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
st.title("FinAI - Financial Document Upload")
st.caption("Phase 1: upload a PDF and save it under the local docs folder.")

uploaded_file = st.file_uploader(
    "Upload a company financial PDF",
    type=["pdf"],
    help="Select a PDF to store locally in the data/docs directory.",
)

if uploaded_file is not None:
    destination = unique_upload_path(DOCS_DIR, uploaded_file.name)

    with destination.open("wb") as file:
        file.write(uploaded_file.getvalue())

    st.success(f"Saved successfully: {destination.relative_to(BASE_DIR)}")
    st.info(f"File size: {len(uploaded_file.getvalue()) / 1024:.1f} KB")

st.subheader("Saved PDFs")
files = sorted(DOCS_DIR.glob("*.pdf"))

if files:
    for file_path in files:
        st.write(f"- {file_path.name}")
else:
    st.write("No PDFs uploaded yet.")
