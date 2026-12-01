# Step 3 — Retrieve with a keyword baseline

**Goal:** given a question, rank chunks by shared words. This baseline is simple and lets students see retrieval before learning embeddings.

Install backend requirements, then run: `python build-along/step-03-search-keywords/main.py`. Ask a question about the book when prompted.

**Try:** ask about generosity, then ask about a word absent from the sample. Print scores and explain why a zero-score result is weak.

**Production connection:** `rag_pipeline.py` retrieves candidates from FAISS by vector similarity. It can also filter candidates by `document_id`.
