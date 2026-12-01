from pathlib import Path
import os
import sys

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_embeddings import get_embeddings


def main() -> None:
    # Reads OPENROUTER_API_KEY / CHAT_MODEL from class-6/.env (git-ignored).
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    # Load the earlier lesson's chunker explicitly; no module name collision.
    import importlib.util
    support_path = Path(__file__).resolve().parents[1] / "step-03-search-keywords" / "step_02_support.py"
    spec = importlib.util.spec_from_file_location("lesson_support", support_path)
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    make_chunks = support.make_chunks

    from pypdf import PdfReader
    repo_root = Path(__file__).resolve().parents[1]
    pdf_path = repo_root / "Grandma's Bag of Stories by Sudha Murthy.pdf"
    reader = PdfReader(str(pdf_path))
    page_chunks = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = " ".join((page.extract_text() or "").split())  # collapse tabs and runs of spaces
        if text:
            page_chunks.extend((page_number, t) for t in make_chunks(text, 700, 80))
    docs = [Document(page_content=t, metadata={"chunk": i, "page": page}) for i, (page, t) in enumerate(page_chunks)]
    store = FAISS.from_documents(docs, get_embeddings())

    question = input("Ask a question about the book: ").strip() or "What did the girl learn by sharing food?"
    sources = store.similarity_search(question, k=10)
    context = "\n\n".join(doc.page_content for doc in sources)

    # The prompt gives the model evidence and a rule for handling missing facts.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer using only the context. If it is insufficient, say so."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    llm = ChatOpenAI(
        model=os.environ.get("CHAT_MODEL", "openai/gpt-4o-mini"),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        temperature=0.2,
        max_tokens=500,  # cap the reply so OpenRouter does not reserve credits for the model maximum
    )
    answer = (prompt | llm).invoke({"context": context, "question": question}).content
    print(f"Answer:\n{answer}\n\nSources:")
    for doc in sources:
        print(f"- Page {doc.metadata['page']}, chunk {doc.metadata['chunk']}: {doc.page_content[:180]}")


if __name__ == "__main__":
    main()
