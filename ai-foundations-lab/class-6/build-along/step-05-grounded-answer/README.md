# Step 5 — Generate an answer from retrieved evidence

**Goal:** retrieve passages from the supplied book PDF, put them in a prompt, and return both answer and source pages. The API call uses the configured OpenRouter key and may incur account usage.

Run from the repository root: `python build-along/step-05-grounded-answer/main.py`. Configure `backend/.env` as in the root README.

**Try:** ask a question not answered by the sample. Add an instruction to the prompt to admit when context is insufficient. Compare the returned sources with the answer.

**Production connection:** `backend/app/services/rag_pipeline.py` builds a stricter grounded prompt, retries model calls, reranks results, and returns source snippets. Request/response shapes are in `backend/app/models.py`.
