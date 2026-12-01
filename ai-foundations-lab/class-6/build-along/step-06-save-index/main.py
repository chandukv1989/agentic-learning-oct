from pathlib import Path
import sys

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_embeddings import get_embeddings


def main() -> None:
    import importlib.util
    support_path = Path(__file__).resolve().parents[1] / "step-03-search-keywords" / "step_02_support.py"
    spec = importlib.util.spec_from_file_location("lesson_support", support_path)
    support = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(support)
    make_chunks = support.make_chunks

    root = Path(__file__).resolve().parents[1]
    runtime = root / ".runtime" / "faiss_index"
    index_file = runtime / "index.faiss"

    if index_file.exists():
        # Reload vectors created by this teaching program.
        store = FAISS.load_local(str(runtime), get_embeddings(), allow_dangerous_deserialization=True)
        print("Loaded saved index")
    else:
        from pypdf import PdfReader
        pdf_path = root / "Grandma's Bag of Stories by Sudha Murthy.pdf"
        reader = PdfReader(str(pdf_path))
        page_chunks = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                page_chunks.extend((page_number, t) for t in make_chunks(text, 700, 80))
        docs = [Document(page_content=t, metadata={"chunk": i, "page": page}) for i, (page, t) in enumerate(page_chunks)]
        store = FAISS.from_documents(docs, get_embeddings())
        runtime.mkdir(parents=True, exist_ok=True)
        store.save_local(str(runtime))
        print("Built and saved index")

    question = input("Ask a question about the book: ").strip() or "Who did the rabbit help?"
    for doc in store.similarity_search(question, k=2):
        print(f"\nPage {doc.metadata.get('page')}: {doc.page_content}")


if __name__ == "__main__":
    main()
