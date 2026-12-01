from pathlib import Path
import sys

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_embeddings import get_embeddings


def main() -> None:
    # Import this track's shared teaching utilities from an adjacent lesson.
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
    chunks = []
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.extend((page_number, chunk) for chunk in make_chunks(text, 700, 80))
    chunks = [chunk for _, chunk in pages]

    # Each passage is a Document: text plus metadata that can become citations.
    documents = [
        Document(page_content=chunk, metadata={"chunk": i, "page": pages[i][0]})
        for i, chunk in enumerate(chunks)
    ]
    store = FAISS.from_documents(documents, get_embeddings())
    question = input("Ask a question about the book: ").strip() or "How did generosity affect the girl?"
    for document in store.similarity_search(question, k=2):
        print(f"Page {document.metadata['page']}, chunk {document.metadata['chunk']}:\n{document.page_content}\n")


if __name__ == "__main__":
    main()
