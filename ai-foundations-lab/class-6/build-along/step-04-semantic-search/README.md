# Step 4 — Search by meaning

**Goal:** use an embedding model to find related text even when question and passage use different words.

Install the backend requirements, create `backend/.env` using the root README, then run from the repo root: `python build-along/step-04-semantic-search/main.py`. First run downloads the local embedding model. No LLM key is needed for embeddings.

**Try:** ask a question about any story in the book. Change `k` to retrieve more or fewer passages. The extracted page number is kept with each chunk for citations.

**Production connection:** `backend/app/services/embeddings.py` wraps the same local embedding model; `document_processor.py` creates a FAISS store; `rag_pipeline.py` calls similarity search.
