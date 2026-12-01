from pathlib import Path

from pypdf import PdfReader


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return (one-based page number, extracted text) for readable pages."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "NO TEXT FOUND").strip()
        if text:
            pages.append((page_number, text))
    return pages


def main() -> None:
    # The PDF is stored in build-along/, one level above this script.
    build_along_dir = Path(__file__).resolve().parents[1]
    pdf_path = build_along_dir / "Grandma's Bag of Stories by Sudha Murthy.pdf"
    pages = extract_pages(pdf_path)
    print(f"PDF: {pdf_path.name}")
    print(f"Pages with extracted text: {len(pages)}")
    for page_number, text in pages[:5]:
        print(f"\n--- Page {page_number} ({len(text)} characters) ---\n{text[:500]}")


if __name__ == "__main__":
    main()
