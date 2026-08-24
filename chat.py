from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from ingest import EMBEDDING_MODEL, VECTOR_DB_DIR, load_environment

CHAT_MODEL = "gpt-4o-mini"


def retrieve_context(question: str, top_k: int = 4) -> list[dict[str, str]]:
    """Retrieve the most relevant indexed chunks for a user question."""
    load_environment()
    index_file = VECTOR_DB_DIR / "index.faiss"
    if not index_file.exists():
        raise ValueError("No FAISS index found. Process the first PDF before chatting.")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    vector_store = FAISS.load_local(
        str(VECTOR_DB_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    matches = vector_store.similarity_search(question, k=top_k)
    context = []
    for document in matches:
        context.append(
            {
                "text": document.page_content,
                "source": document.metadata.get("source", "unknown source"),
            }
        )
    return context


def answer_question(question: str, top_k: int = 4) -> tuple[str, list[str]]:
    """Answer only from retrieved document context and return source names."""
    context = retrieve_context(question, top_k=top_k)
    if not context:
        return "I could not find relevant information in the indexed document.", []

    formatted_context = "\n\n".join(
        f"Source: {item['source']}\n{item['text']}" for item in context
    )
    prompt = f"""You answer questions about a company's financial documents.
Use only the context below. If the answer is not present, say that you cannot
find it in the document. Do not invent figures or facts. Be concise and include
the relevant period when one is available.

Context:
{formatted_context}

Question: {question}
Answer:"""

    model = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    response = model.invoke(prompt)
    answer = response.content if isinstance(response.content, str) else str(response.content)
    sources = sorted({item["source"] for item in context})
    return answer, sources


def main() -> None:
    question = input("Ask a question: ").strip()
    if not question:
        print("Please enter a question.")
        return

    answer, sources = answer_question(question)
    print(f"\n{answer}")
    if sources:
        print("\nSources: " + ", ".join(sources))


if __name__ == "__main__":
    main()
