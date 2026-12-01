# Step 1 — Extract text from the project PDF

**Goal:** open the supplied book PDF, extract text page by page, and inspect the result.

Install `backend/requirements.txt`, then run from the repository root: `python build-along/step-01-load-text/main.py`.

**Try:** print a different page, or count pages with no extractable text. This first lesson uses `pypdf` directly to make the input-to-text step visible.

**Production connection:** `backend/app/services/document_processor.py` reads PDF bytes and tries pdfplumber, pypdf, PyMuPDF, then OCR. This lesson demonstrates the core extraction idea with pypdf only; it does not include production fallbacks.
