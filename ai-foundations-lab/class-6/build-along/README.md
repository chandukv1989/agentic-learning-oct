# Build a document question-answering app, one step at a time

In this track students write a small working version before comparing each idea with the production application. Start in `build-along/` and complete one numbered folder at a time. Each folder has its own README and a finished reference implementation; for a live class, have students type it themselves or remove the function body and fill the TODOs together. Every runnable ingestion/search lesson reads the repository PDF `Grandma's Bag of Stories by Sudha Murthy.pdf`.

The build progresses from PDF text extraction and chunking to keyword and semantic search, a grounded LLM answer, persistence, and an API. Early functions are deliberately simplified teaching implementations; they are not drop-in replacements for production services. The production application additionally handles parser fallbacks/OCR, page-aware chunking, document isolation, query rewriting, reranking, errors, evaluation, and deployment.

## Setup

Use Python 3.11+. Install `backend/requirements.txt` in the backend environment. Run each script from the repository root as shown in its lesson. PDF extraction and semantic search use backend dependencies; answer generation also needs `backend/.env` with `OPENROUTER_API_KEY`. Never put API keys in source code.

## Sequence

1. [Extract PDF text](step-01-load-text/README.md) — read the supplied PDF and inspect extracted pages.
2. [Make chunks](step-02-make-chunks/README.md) — divide extracted page text into overlapping pieces.
3. [Search keywords](step-03-search-keywords/README.md) — retrieve likely passages with a simple baseline.
4. [Semantic search](step-04-semantic-search/README.md) — replace word overlap with embeddings and FAISS.
5. [Ground an answer](step-05-grounded-answer/README.md) — pass retrieved evidence to an LLM and return sources.
6. [Save the index](step-06-save-index/README.md) — persist and reload the retrieval index.
7. [Build an API](step-07-fastapi/README.md) — expose upload and query endpoints.
8. [Connect the frontend](step-08-connect-frontend/README.md) — map API calls to the existing web app.

## Teaching rhythm

For each step, ask students to predict the input and output, write one function, run it, inspect the result, and change one parameter. Then trace the **Production connection** in that lesson. Keep the finished implementation hidden until students have attempted the step.
