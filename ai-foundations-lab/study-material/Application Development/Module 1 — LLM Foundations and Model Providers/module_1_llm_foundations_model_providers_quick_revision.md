# Module 1 — LLM Foundations and Model Providers
## Quick-learning notes with practical Python examples

**Goal:** Understand core LLM concepts and call hosted and local models from Python. Prompts/LCEL, RAG, conversation history, and agents are covered in later modules.

## 1. What is an LLM?

A large language model (LLM) is trained to process and generate sequences such as text. Chat models use this capability to respond to instructions and conversation messages.

Common uses: summarization, text transformation, extraction, Q&A, code generation, classification, and tool calling.

Important limitations:
- An LLM can produce plausible but incorrect answers (hallucinations).
- Its built-in knowledge may be incomplete or out of date.
- It sees only the context supplied to it, plus state your application explicitly provides.
- Output is not automatically verified or safe to execute.

**Rule:** Treat model output as a candidate answer. Validate it when correctness matters.

## 2. Essential terminology

| Term | Meaning |
|---|---|
| Model | The trained system generating output |
| Provider/runtime | Service or software that runs a model |
| Inference | Running the model to generate a response |
| Token | A unit of text processed by the model; not always a whole word |
| Context window | Limit on the context and output the model can handle |
| System message | High-level behavior instructions |
| User message | The user's request or information |
| Assistant message | The model's response |
| Temperature | A setting that influences output variation |
| Streaming | Receiving output incrementally |
| Latency | Time taken to receive a response |
| Rate limit | Limit on request/token throughput |
| Embedding | Numeric vector representing content; used later for semantic retrieval |
| Tool call | Structured request for application code to execute a tool |

Tokens are used by instructions, user messages, conversation history, retrieved documents, and output. Large prompts can increase cost and latency or exceed the context limit. A rough English estimate is around 0.75 words per token, but it varies substantially.

## 3. Hosted models vs local models

**Hosted inference:** Your app sends requests to a provider.
- Advantages: managed infrastructure, easy access, often easier scaling.
- Trade-offs: network dependency, credentials, costs/rate limits, and data-sharing considerations.

**Local inference:** A model runs on your machine/server, for example using Ollama.
- Advantages: local experimentation and potentially keeping prompts on your machine.
- Trade-offs: hardware/RAM/VRAM needs, model downloads, runtime management, and potentially slower inference.

| Option | Typical use | Credentials |
|---|---|---|
| OpenAI API | Hosted general-purpose models | API key |
| Groq API | Hosted inference for supported models | API key |
| Ollama | Run supported models locally | Usually no cloud API key for local use |
| Hugging Face | Hosted endpoints or local model loading | Depends on the path/model |

Model IDs, prices, limits, and supported features change. Verify current provider documentation.

## 4. Set up a Python project safely

Suggested layout:

```text
llm-foundations/
├── .env
├── .gitignore
├── requirements.txt
└── app.py
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\\Scripts\\Activate.ps1
```

Install common integrations:

```bash
pip install python-dotenv langchain-core langchain-openai langchain-groq langchain-ollama
```

Example `.env`:

```dotenv
OPENAI_API_KEY=replace_with_your_key
GROQ_API_KEY=replace_with_your_key
```

Example `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
*.pyc
```

Never commit API keys. If a key is exposed, revoke or rotate it. Do not print secret values while debugging.

## 5. First LLM call: OpenAI

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY in .env")

model = ChatOpenAI(
    model="gpt-4.1-mini",  # Example; verify current availability.
    temperature=0,
)

response = model.invoke("Explain an API in three simple sentences.")
print(response.content)
```

**What happens:** load configuration → configure chat model → send request with `invoke()` → read `response.content`.

`temperature=0` usually reduces variation; it does not guarantee truth or perfect determinism.

Common errors:
- **401:** missing/invalid/revoked key or authentication issue.
- **429:** rate limit or quota issue.
- **Timeout/connection error:** network or provider availability issue.
- **Model not found:** verify model ID and account access.

## 6. Run a model locally with Ollama

Install Ollama using its official instructions, start its service, and pull a model. Example:

```bash
ollama pull llama3.2
ollama list
```

Install the LangChain integration:

```bash
pip install langchain-ollama
```

Python:

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2", temperature=0)
response = model.invoke("Explain a REST API with one example.")
print(response.content)
```

Troubleshooting:
- Ensure the Ollama service is running.
- Confirm the model exists using `ollama list`.
- Use the exact model tag installed.
- Large models can be slow or exceed available memory.
- Secure remote Ollama endpoints; do not expose an unauthenticated endpoint publicly.

Local inference can keep prompts on your machine if configured locally. Requests sent to a remote Ollama server leave your machine.

## 7. Call Groq-hosted models

Groq provides hosted inference for models supported by its service; it is not the same as running a model on your own machine.

```bash
pip install langchain-groq
```

Set `GROQ_API_KEY` in `.env`:

```python
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Set GROQ_API_KEY in .env")

model = ChatGroq(
    model="YOUR_CURRENT_SUPPORTED_GROQ_MODEL",
    temperature=0,
)

response = model.invoke("Give three practical uses for RAG.")
print(response.content)
```

Replace the placeholder with a model currently supported by your account. Old tutorials may reference retired model IDs.

## 8. Select a provider through configuration

Keep provider selection separate from application logic:

```python
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()
provider = os.getenv("LLM_PROVIDER", "ollama").lower()

if provider == "openai":
    model = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        temperature=0,
    )
elif provider == "groq":
    model = ChatGroq(
        model=os.environ["GROQ_MODEL"],  # Current supported model ID.
        temperature=0,
    )
elif provider == "ollama":
    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        temperature=0,
    )
else:
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

print(model.invoke("Explain embeddings in plain English.").content)
```

Example configuration:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2

# For OpenAI, use:
# LLM_PROVIDER=openai
# OPENAI_MODEL=gpt-4.1-mini
# OPENAI_API_KEY=...

# For Groq, use:
# LLM_PROVIDER=groq
# GROQ_MODEL=YOUR_CURRENT_SUPPORTED_GROQ_MODEL
# GROQ_API_KEY=...
```

In production, validate configuration at startup, define timeouts, handle provider-specific errors, and avoid logging sensitive prompts or credentials.

## 9. Hugging Face: hosted vs local

Hugging Face is an ecosystem of models, datasets, libraries, and hosted services.

**Hosted inference:** call a hosted endpoint. Authentication, pricing, supported models, and APIs depend on the selected service.

**Local inference:** use Transformers for compatible models. This example is a basic text-generation demo, not a full chat model:

```bash
pip install transformers torch
```

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="distilgpt2",  # Small demonstration model, not a production chatbot.
)

result = generator(
    "Machine learning is useful because",
    max_new_tokens=40,
    do_sample=False,
)
print(result[0]["generated_text"])
```

Chat templates, GPU support, memory requirements, tool calling, and model access differ by model. Start with a small model; do not assume every model supports the same chat or tool-call features.

## 10. Streaming output

`invoke()` waits for a complete response. Streaming yields chunks as they arrive, useful for responsive interfaces.

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2", temperature=0)

for chunk in model.stream("Explain vector databases in simple terms."):
    if chunk.content:
        print(chunk.content, end="", flush=True)

print()
```

Chunk formats and streaming support vary. Streaming changes delivery, not necessarily total generation time or cost.

## 11. Important parameters

| Parameter | Purpose | Guidance |
|---|---|---|
| `temperature` | Output variation | Lower for consistency; higher for variety |
| Output token limit | Caps generated output | Set a sensible maximum; parameter names vary |
| `timeout` | Maximum wait for a request | Configure for the application |
| `stop` | Stops generation at configured sequences | Use only when appropriate for the output format |
| Streaming | Incremental output | Useful for interactive apps |

Accepted parameter names and ranges vary by provider/model. Check integration docs rather than copying settings blindly.

## 12. Error handling and reliability

A basic learning example:

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2", temperature=0)

try:
    response = model.invoke("Explain model inference.")
    print(response.content)
except TimeoutError:
    print("Request timed out. Check model availability and try again.")
except Exception as exc:
    # Learning example only; production code should classify errors.
    print(f"Request failed: {type(exc).__name__}: {exc}")
```

Production checklist:
- Set timeouts.
- Retry transient failures with bounded exponential backoff.
- Do not endlessly retry invalid credentials or malformed requests.
- Add rate limits to public endpoints.
- Use fallbacks only when the alternative model is suitable.
- Log safe metadata and request IDs, not secrets.
- Avoid returning internal exception details to end users.

## 13. Choosing a model

Before selecting a model, consider:
1. **Task:** chat, extraction, coding, summarization, classification, or embeddings?
2. **Quality:** how accurate must it be?
3. **Context:** how much input must fit in one request?
4. **Latency:** how quickly must it respond?
5. **Cost:** what is the expected request volume?
6. **Privacy:** can data be sent to an external provider?
7. **Hardware:** can a local model run efficiently?
8. **Features:** do you need structured output, streaming, or tool calls?
9. **Evaluation:** have you tested representative examples?

Compare models on your own test set instead of choosing from one impressive demo.

## 14. Common mistakes

- Hardcoding keys or committing `.env`.
- Assuming LLM output is factually correct.
- Using a huge model for every small task.
- Assuming local inference has zero operational cost.
- Copying obsolete model IDs from old tutorials.
- Assuming providers expose identical parameters and features.
- Ignoring timeouts, quotas, and rate limits.
- Sending sensitive data without checking policies.
- Treating a demo script as production-ready.

## 15. Quick revision cheat sheet

- **LLM:** generates output from supplied context.
- **Provider/runtime:** service/software exposing inference.
- **Hosted inference:** request goes to a remote provider.
- **Local inference:** model runs on hardware you control.
- **Token:** unit processed by the model.
- **Context window:** limit on usable context and output.
- **Temperature:** influences variation, not truth.
- **Streaming:** receive output incrementally.
- **Embedding:** numeric representation used for semantic similarity.
- **Tool calling:** model requests an action; application code validates and executes it.
- **OpenAI/Groq:** hosted inference providers.
- **Ollama:** local model runtime by default.
- **Hugging Face:** ecosystem with hosted and local options.

### Five-minute practice

1. Run one prompt through Ollama.
2. Run the same prompt through a hosted provider.
3. Compare quality, latency, and formatting.
4. Change temperature and observe differences.
5. Try streaming.
6. Test a missing key in a safe environment and observe the error handling.

## What comes next?

**Module 2 — Prompts, Structured Output and LCEL:** reusable prompt templates, chat messages, Pydantic schemas, output parsers, chains, runnables, parallel execution, and conditional workflows.

## Official documentation

- OpenAI API: https://platform.openai.com/docs
- LangChain: https://python.langchain.com/docs/
- LangChain OpenAI integration: https://python.langchain.com/docs/integrations/chat/openai/
- LangChain Groq integration: https://python.langchain.com/docs/integrations/chat/groq/
- LangChain Ollama integration: https://python.langchain.com/docs/integrations/chat/ollama/
- Ollama: https://ollama.com/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Hugging Face Hub: https://huggingface.co/docs/hub/

**Version note:** APIs and model availability change. Use a virtual environment, pin versions you test, and verify current integration documentation before deployment.
