from pathlib import Path
import re

from step_02_support import make_chunks
from step_02_support import extract_pages


def words(text: str) -> set[str]:
    """Normalize a sentence into lowercase word tokens."""
    return set(re.findall(r"[a-z]+", text.lower()))


def search(question: str, chunks: list[str], limit: int = 2) -> list[tuple[int, str]]:
    """Rank chunks by the number of question words they contain."""
    question_words = words(question)
    scored = []
    for index, chunk in enumerate(chunks):
        score = len(question_words & words(chunk))
        if score:
            scored.append((score, index, chunk))
    scored.sort(reverse=True)  # Highest overlap first.
    return [(index, chunk) for _, index, chunk in scored[:limit]]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pdf_path = repo_root / "Grandma's Bag of Stories by Sudha Murthy.pdf"
    chunks = []
    for page_number, page_text in extract_pages(pdf_path):
        chunks.extend((page_number, chunk) for chunk in make_chunks(page_text, 700, 80))
    question = input("Ask a question about the book: ").strip() or "What does the girl learn by sharing food?"
    print(f"Question: {question}")
    indexed_chunks = [chunk for _, chunk in chunks]
    for index, chunk in search(question, indexed_chunks):
        print(f"\nRetrieved page {chunks[index][0]} (chunk {index}):\n{chunk}")


if __name__ == "__main__":
    main()
