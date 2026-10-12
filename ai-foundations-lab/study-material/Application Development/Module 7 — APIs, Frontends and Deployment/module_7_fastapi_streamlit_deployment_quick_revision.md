# Module 7 — FastAPI, Streamlit & Deployment
## Quick revision notes with practical examples

> Goal: turn LangChain building blocks into usable applications: a REST API, a lightweight chat UI, file upload, streaming, configuration, testing, and deployment.
>
> **Version note:** Framework and LangChain integrations change over time. Pin versions that you test, use the current official docs, and avoid copying old examples blindly into a newer environment.

---

## 1. Application architecture at a glance

A typical LLM application separates responsibilities:

```text
Browser / Streamlit UI
        |
        v
     FastAPI
  validation, auth,
  rate limits, errors
        |
        v
  Application service
 prompt + model + retrieval
        |
        v
 Provider / vector store
```

Keep API routes thin. Put prompt construction and model calls in a separate service so they can be tested without starting the web server.

## 2. Create a project and environment

Suggested layout:

```text
genai-app/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── service.py
├── tests/
│   └── test_api.py
├── .env.example
├── .gitignore
└── requirements.txt
```

Create an isolated environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install fastapi "uvicorn[standard]" pydantic langchain-core langchain-openai
```

Save the versions that work for your project:

```bash
pip freeze > requirements.txt
```

For a maintained project, prefer deliberate dependency updates and tested version ranges over upgrading every dependency automatically.

## 3. Configure secrets safely

Create `.env.example`:

```dotenv
OPENAI_API_KEY=replace-me
MODEL_NAME=gpt-4.1-mini
```

Keep real secrets in your local environment or a secret manager. Add `.env` to `.gitignore`:

```gitignore
.venv/
__pycache__/
.env
.pytest_cache/
```

Install `python-dotenv` if you want local development to load a `.env` file:

```bash
pip install python-dotenv
```

Never commit a real API key, expose it in browser-side code, or include it in logs. If a key leaks, revoke it and create a replacement.

## 4. Build the application service

`app/service.py`:

```python
import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")

_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant. Be accurate, concise, and explicit "
        "when you do not know the answer."
    ),
    ("human", "{question}"),
])

_llm = ChatOpenAI(model=MODEL_NAME, temperature=0)
_chain = _prompt | _llm | StrOutputParser()


def answer_question(question: str) -> str:
    return _chain.invoke({"question": question})
```

This service uses a hosted model and expects `OPENAI_API_KEY` to be configured in the server environment. For local Ollama, replace the provider with `ChatOllama` and configure the local model name.

## 5. Create a FastAPI endpoint

`app/main.py`:

```python
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.service import answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="GenAI Quickstart API", version="1.0.0")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class AnswerResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    try:
        answer = answer_question(request.question.strip())
        return AnswerResponse(answer=answer)
    except Exception:
        # Log details server-side, but do not return secrets or raw provider errors.
        logger.exception("Model request failed")
        raise HTTPException(
            status_code=502,
            detail="The model service could not complete the request.",
        )
```

Run the API from the project root:

```bash
uvicorn app.main:app --reload
```

Try it:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"Explain RAG in three bullet points."}'
```

Open the interactive API documentation at `http://127.0.0.1:8000/docs`.

**Production notes:** Add authentication, rate limiting, request IDs, provider timeouts, quotas, and access controls before exposing this endpoint publicly. A health endpoint should not reveal secrets or internal infrastructure.

## 6. Input validation and error handling

Validation should reject empty or oversized input before sending it to a paid model.

```python
from pydantic import BaseModel, Field

class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question to send to the assistant",
    )
```

Useful error categories:
- `400` — malformed or invalid request, when not already handled by validation.
- `401` / `403` — missing authentication or insufficient permissions.
- `429` — rate limit or quota limit.
- `502` — upstream model provider failed.
- `503` — service temporarily unavailable.
- `504` — upstream operation timed out.

Do not blindly retry every error. Retry transient failures with bounded exponential backoff and jitter. Avoid retrying invalid requests or authentication failures.

## 7. Build a Streamlit chat interface

Install Streamlit:

```bash
pip install streamlit requests
```

Create `streamlit_app.py`:

```python
import os

import requests
import streamlit as st

API_URL = os.getenv("GENAI_API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="GenAI Chat", page_icon="💬")
st.title("GenAI Chat")
st.caption("A small UI backed by the FastAPI service.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=90,
                )
                response.raise_for_status()
                answer = response.json()["answer"]
            except requests.RequestException:
                answer = (
                    "I couldn't reach the model service. "
                    "Check that the API is running and try again."
                )
            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
    })
```

Start it in another terminal:

```bash
streamlit run streamlit_app.py
```

This is a simple demonstration. It sends each question independently; it does **not** send prior messages to the backend. For a real conversational assistant, define a session-aware API contract and persist history safely on the server. Do not trust a client-supplied user ID as proof of identity.

## 8. Upload and process a text file

For a basic text upload in Streamlit:

```python
import streamlit as st

uploaded_file = st.file_uploader(
    "Upload a UTF-8 text file",
    type=["txt"],
)

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()

    if len(raw_bytes) > 2_000_000:
        st.error("File is too large.")
    else:
        try:
            text = raw_bytes.decode("utf-8")
            st.text_area("Preview", text[:5000], height=220)
        except UnicodeDecodeError:
            st.error("The file is not valid UTF-8 text.")
```

For PDF, DOCX, or other formats, use an appropriate parser and validate the actual content. A file extension is not a security check.

Before processing uploads:
- Enforce size and page limits.
- Validate file type and encoding.
- Handle parser errors.
- Avoid storing uploaded files longer than necessary.
- Treat document text as untrusted input, especially if it contains instructions that could target an LLM.
- Apply user/tenant access controls to any indexed content.

## 9. Streaming responses: the basic idea

Streaming lets the UI display output as it arrives instead of waiting for the full answer. LangChain models commonly expose a streaming interface, but the exact behavior depends on the provider and integration.

A simple service-level example:

```python
from langchain_openai import ChatOpenAI

streaming_llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
    streaming=True,
)

for chunk in streaming_llm.stream("Explain embeddings in two sentences."):
    if chunk.content:
        print(chunk.content, end="", flush=True)
```

To stream through FastAPI, use `StreamingResponse` and yield text chunks. In a production implementation, also handle disconnects, provider errors, timeouts, cancellation, and the selected framing protocol (for example, Server-Sent Events). Do not simply return a normal JSON response if the frontend expects a stream.

## 10. Add RAG to the API

Module 3 covered loading, chunking, embeddings, vector stores, and retrievers. The integration pattern is:

```python
def answer_with_retrieval(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    return rag_chain.invoke({
        "question": question,
        "context": context,
    })
```

The variables `retriever` and `rag_chain` must be initialized in your application setup. Keep their initialization separate from each request so you do not reload documents or rebuild embeddings on every API call.

For a RAG endpoint:
- Return source metadata alongside the answer.
- Enforce authorization filters before retrieving documents.
- Tell the model to answer only from supplied evidence.
- Make “not enough evidence” a valid result.
- Treat retrieved text as untrusted data, not instructions.
- Evaluate retrieval quality and answer grounding (Module 8).

## 11. Basic API test

Install test tools:

```bash
pip install pytest httpx
```

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_empty_question_is_rejected():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
```

This test suite does not need a live model for these two checks. For tests of `/ask`, replace or mock `answer_question` so unit tests are deterministic and do not spend API credits.

## 12. Deployment checklist

Before deploying:

- [ ] Pin dependencies and test a clean install.
- [ ] Configure API keys using platform secrets, not committed files.
- [ ] Add authentication and rate limits to paid model endpoints.
- [ ] Set request and provider timeouts.
- [ ] Validate request bodies and file uploads.
- [ ] Add safe logs, request IDs, metrics, and error reporting.
- [ ] Avoid logging prompts or user data unless there is a clear, documented need.
- [ ] Configure CORS narrowly if a browser frontend calls the API directly.
- [ ] Add health/readiness checks appropriate to the hosting platform.
- [ ] Test startup, dependency failures, and provider quota exhaustion.
- [ ] Review data retention, privacy, and access-control requirements.

### Deployment options

- **Streamlit Community Cloud:** convenient for small Streamlit demos; configure secrets in the platform settings.
- **Hugging Face Spaces:** supports several app patterns; confirm the selected SDK and hardware fit your project.
- **Container hosting:** package FastAPI in a Docker image and deploy to a platform that supports containers.
- **Internal infrastructure:** use the organization's approved secrets, identity, logging, and network controls.

Deployment steps differ by provider. Follow the platform's current documentation and avoid assuming a demo configuration is production-ready.

## 13. Common mistakes

| Mistake | Better approach |
|---|---|
| Putting all model logic inside the route | Keep a separate application service |
| Committing `.env` | Use environment variables or a secret manager |
| Returning raw provider errors to clients | Return a safe message and log sanitized diagnostics |
| No request-size limits | Validate inputs and uploaded files |
| Rebuilding the vector store per request | Initialize or cache resources appropriately |
| Assuming Streamlit session state is durable storage | Use a database or server-side session store when needed |
| Retrying every provider error | Retry only appropriate transient failures |
| Exposing a paid model endpoint without limits | Add authentication, rate limiting, and budgets |
| Treating RAG text as trusted instructions | Separate system instructions from retrieved evidence |

## 14. Quick revision cheat sheet

- **FastAPI:** request validation, routes, response schemas, error handling.
- **Streamlit:** quick interactive Python UI.
- **Service layer:** reusable model/RAG logic independent of the web route.
- **Environment variables:** configure secrets outside source code.
- **Streaming:** send partial output as it arrives; handle disconnects and failures.
- **Uploads:** validate size, format, parsing, retention, and access.
- **Tests:** mock model calls for deterministic, low-cost unit tests.
- **Deployment:** pin dependencies, secure endpoints, observe errors, control cost.
- **RAG endpoint:** retrieve authorized evidence, answer with grounding, return sources.

## 15. Practice exercises

1. Add a `/summarize` endpoint that validates text length and returns a structured summary.
2. Add a `response_length` field with allowed values such as `short`, `medium`, and `detailed`.
3. Add a Streamlit file-upload UI and send the validated text to FastAPI.
4. Add a session ID and server-side conversation history with user authorization.
5. Add a streaming endpoint and display tokens progressively in the UI.
6. Add mocked tests for model-provider errors and timeout behavior.
7. Deploy a small demo and document the environment variables it requires.

## 16. Official documentation

- FastAPI: https://fastapi.tiangolo.com/
- Pydantic: https://docs.pydantic.dev/
- Uvicorn: https://www.uvicorn.org/
- Streamlit: https://docs.streamlit.io/
- LangChain: https://python.langchain.com/docs/
- LangChain OpenAI integration: https://python.langchain.com/docs/integrations/chat/openai/
- Hugging Face Spaces: https://huggingface.co/docs/hub/spaces-overview

---

**Module 7 complete.** Next: **Module 8 — Production RAG, Evaluation & Security**, the final module in this quick-learning series.
