# Step 2 — Split extracted PDF text into chunks

**Goal:** make each extracted PDF page into passages small enough to search and send as context.

First install the project dependencies from the repository root: `python -m pip install -r backend/requirements.txt`. Then run `python build-along/step-02-make-chunks/main.py`. Use the same Python environment for both commands. The script processes the first two PDF pages and prints their chunks.

**Try:** change `chunk_size` and `overlap`. Print adjacent chunks to see why overlap keeps boundary context. This simple character splitter is pedagogical; it doesn't preserve sentences as well as the production splitter.

**Production connection:** `document_processor.py` uses `RecursiveCharacterTextSplitter`, preserves page metadata, and applies configured chunk size and overlap.
