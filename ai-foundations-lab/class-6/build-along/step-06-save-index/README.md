# Step 6 — Save and reload the index

**Goal:** avoid recomputing embeddings each time the program starts.

Run: `python build-along/step-06-save-index/main.py`. It writes its teaching index to `build-along/.runtime/`.

**Try:** run once to build and again to load. Delete the index folder and observe the build path. Keep indexes from untrusted sources out of production: FAISS pickle-based metadata loading has security implications.

**Production connection:** `document_processor.py` persists the FAISS index; `load_vector_store()` reloads it. The production app uses a configured index path and adds a document ID to metadata.
