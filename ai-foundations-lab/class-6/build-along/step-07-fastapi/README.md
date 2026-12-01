# Step 7 — Put the pipeline behind an API

**Goal:** create HTTP endpoints for health, document ingestion, and question answering. This checkpoint intentionally calls the production service functions so students can focus on HTTP, validation, and response shape.

From `backend/`, start the app with `python -m uvicorn app.main:app --reload`. Open `http://localhost:8000/docs`. Upload the supplied `../Grandma's Bag of Stories by Sudha Murthy.pdf`, then query with the returned `document_id`.

For a code-along, first have students sketch a route that accepts a question and returns JSON, then compare with the actual implementation. Unlike steps 1–6, this step deliberately uses the production API and services instead of reimplementing them.

**Production connection:** `backend/app/main.py` assembles FastAPI; `routes/upload.py` validates and ingests a PDF; `routes/query.py` calls RAG; `models.py` defines validated request and response contracts. The API here is the real production API, not a second implementation.
