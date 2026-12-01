"""Small copy of the previous lesson's chunker, so this lesson runs alone."""

from pathlib import Path

from pypdf import PdfReader


def make_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract readable page text from the supplied book PDF."""
    reader = PdfReader(str(pdf_path))
    return [
        (number, text)
        for number, page in enumerate(reader.pages, start=1)
        if (text := (page.extract_text() or "").strip())
    ]
