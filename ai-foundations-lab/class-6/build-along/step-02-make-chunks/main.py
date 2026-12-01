from pathlib import Path

from pypdf import PdfReader


def make_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one page's text into fixed-width pieces with shared context."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > overlap >= 0")

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap  # Revisit a few characters in the next piece.
    return chunks


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    pdf_path = repo_root / "Grandma's Bag of Stories by Sudha Murthy.pdf"
    reader = PdfReader(str(pdf_path))
    print(f"PDF: {pdf_path.name}")
    print(f"PDF pages: {len(reader.pages)}")
    for page_number, page in enumerate(reader.pages[:2], start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        chunks = make_chunks(text, chunk_size=500, overlap=60)
        print(f"\nPage {page_number}: {len(chunks)} chunks")
        for number, chunk in enumerate(chunks, start=1):
            print(f"\nChunk {number} ({len(chunk)} characters):\n{chunk[:240]}")


if __name__ == "__main__":
    main()
