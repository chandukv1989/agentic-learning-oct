# Module 2 — Prompts, Structured Output and LCEL
## Quick-learning notes with practical Python examples

**Goal:** Learn to build reusable, composable LLM workflows. This module covers prompt templates, chat messages, output validation, parsers, chains, runnables, parallel/conditional execution, and a small FastAPI-ready pipeline.

> **Setup:** Examples use LangChain's current-style packages. Provider model IDs and APIs can change, so verify the current docs and pin versions you test.

---

## 1. What is prompting?

A prompt is the instruction and context sent to a model. A useful prompt states:
- **Task:** what the model should do
- **Context:** facts or input it should use
- **Constraints:** what it must or must not do
- **Output format:** what shape the answer should have
- **Uncertainty handling:** what to do when information is missing

Weak prompt: `Tell me about this customer.`

Better prompt:
- Classify the customer's message into one category.
- Use only the message provided.
- If the category is unclear, return `unknown`.
- Return a short summary and a priority.
- Do not invent facts.

Prompts improve consistency but do not guarantee correctness. Validate important outputs in code.

## 2. `PromptTemplate` vs `ChatPromptTemplate`

`PromptTemplate` is useful for a simple text prompt. `ChatPromptTemplate` is designed for chat messages with roles such as system and human.

```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

text_prompt = PromptTemplate.from_template(
    "Explain {concept} in {sentences} sentences."
)
print(text_prompt.format(concept="embeddings", sentences=2))

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a clear technical tutor. Do not invent facts."),
    ("human", "Explain {concept} with one practical example.")
])
messages = chat_prompt.format_messages(concept="vector search")
print(messages)
```

### Important concepts
- `{variable}` marks a value to be supplied at runtime.
- Keep variable names clear and consistent.
- Do not concatenate untrusted user input into system instructions.
- Prompt templates format instructions; they do not call a model by themselves.

## 3. Message roles and `MessagesPlaceholder`

Chat applications often send a sequence of messages rather than one large string.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer clearly and use the conversation when relevant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

messages = prompt.format_messages(
    history=[
        HumanMessage(content="I am learning RAG."),
        AIMessage(content="RAG retrieves documents before answering."),
    ],
    question="Why are embeddings useful?"
)

for message in messages:
    print(message.type, message.content)
```

`MessagesPlaceholder` inserts a list of prior messages. It does not store the history; your application must retrieve and supply it.

## 4. Structured output with Pydantic

When downstream code needs predictable fields, define a schema and validate the model's result.

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class TicketAnalysis(BaseModel):
    category: str = Field(description="Short category")
    priority: str = Field(description="low, medium, or high")
    summary: str

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
structured_model = model.with_structured_output(TicketAnalysis)

result = structured_model.invoke(
    "Production login is failing for every customer."
)

print(result.category)
print(result.priority)
print(result.model_dump())
```

### What Pydantic provides
- Field definitions and types
- Required fields and optional fields
- Validation rules
- JSON serialization via `model_dump()` / `model_dump_json()`

**Important:** A valid schema does not prove that the content is factually correct. Validate business rules separately.

### Add field constraints

```python
from pydantic import BaseModel, Field

class ProductReview(BaseModel):
    sentiment: str = Field(description="positive, neutral, or negative")
    score: int = Field(ge=1, le=5)
    summary: str = Field(min_length=1, max_length=300)
```

Pydantic validates the shape and constraints after data is parsed. For strict enumerated values, use `Literal` or an `Enum` rather than relying on a free-form string.

## 5. Structured output vs output parsers

These are related but different approaches.

- **Native structured output:** ask the model integration to produce data matching a schema, where supported.
- **Output parser:** converts a model response into a target representation.
- **Manual JSON parsing:** can fail if the response includes invalid JSON or extra text.

Prefer schema-aware structured output when supported. Use parsers when appropriate for the integration or when working with an existing text-output chain.

### `StrOutputParser`

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} to a new developer in two sentences."
)
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

chain = prompt | model | StrOutputParser()
answer = chain.invoke({"topic": "LCEL"})
print(answer)
```

`StrOutputParser` extracts a plain text representation from a model message. It does not validate facts or enforce a business schema.

## 6. JSON and Pydantic output parsers

A parser can request and validate a particular shape, but parser behavior depends on the model and integration.

Example with a Pydantic output parser:

```python
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI

class MeetingNotes(BaseModel):
    summary: str
    action_items: list[str] = Field(default_factory=list)

parser = PydanticOutputParser(pydantic_object=MeetingNotes)

prompt = PromptTemplate(
    template=(
        "Summarize these meeting notes and extract action items.\n"
        "{format_instructions}\n\nNotes:\n{notes}"
    ),
    input_variables=["notes"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
chain = prompt | model | parser

result = chain.invoke({
    "notes": "Maya will send the draft Friday. Arun will schedule review."
})
print(result.model_dump())
```

If parsing fails, handle the error and consider a bounded correction/retry strategy. Never assume that adding “return JSON” alone guarantees valid JSON.

## 7. What are chains?

A **chain** combines components into a repeatable workflow, such as:

`input → prompt → model → parser → output`

Each component has a defined role. Composing components makes the workflow easier to test and reuse.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "Write concise, accurate explanations."),
    ("human", "Explain {topic} for a beginner.")
])
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

explanation_chain = prompt | model | StrOutputParser()

print(explanation_chain.invoke({"topic": "vector databases"}))
```

This is a chain built from runnable components; the word “chain” does not necessarily mean a legacy chain class.

## 8. LCEL and the pipe operator

**LCEL** means LangChain Expression Language. The pipe operator `|` connects components so the output from one becomes the input to the next.

```python
chain = prompt | model | StrOutputParser()
```

Conceptually:
1. The prompt receives a dictionary.
2. The prompt creates chat messages.
3. The model returns an AI message.
4. The parser extracts text.

LCEL-based workflows can commonly support `invoke`, `batch`, `stream`, and asynchronous operations when their components support them.

```python
# Same chain, multiple inputs
results = explanation_chain.batch([
    {"topic": "embeddings"},
    {"topic": "semantic search"},
])
for result in results:
    print(result)
```

Batching behavior and concurrency limits depend on components and provider configuration.

## 9. What is a Runnable?

A Runnable is a component that follows LangChain's standard execution interface. It helps different components compose consistently.

Common methods:
- `invoke(input)` — one input
- `batch(inputs)` — multiple inputs
- `stream(input)` — incremental output
- `ainvoke(input)` — asynchronous invocation
- `abatch(inputs)` — asynchronous batch
- `astream(input)` — asynchronous streaming

Not every integration behaves identically in every mode. Test the methods you use.

## 10. Parallel execution with `RunnableParallel`

Use parallel execution when multiple branches can process the same input independently.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
parser = StrOutputParser()

summary_chain = (
    ChatPromptTemplate.from_template("Summarize in one sentence: {text}")
    | model
    | parser
)

category_chain = (
    ChatPromptTemplate.from_template(
        "Classify this text as bug, feature, question, or other. "
        "Return only the category:\n{text}"
    )
    | model
    | parser
)

analysis_chain = RunnableParallel({
    "original_text": RunnablePassthrough(),
    "summary": summary_chain,
    "category": category_chain,
})

result = analysis_chain.invoke({
    "text": "The save button spins forever after I upload a file."
})
print(result)
```

Each branch receives the same input. `RunnableParallel` returns a dictionary containing branch results. Parallel model calls may use more provider quota and can increase cost.

## 11. Conditional workflows with `RunnableBranch`

A branch selects a route based on an input condition. This is useful for simple deterministic routing.

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

def answer_billing(data):
    return f"Billing team route: {data['question']}"

def answer_technical(data):
    return f"Technical support route: {data['question']}"

def answer_general(data):
    return f"General support route: {data['question']}"

router = RunnableBranch(
    (
        lambda x: x["category"] == "billing",
        RunnableLambda(answer_billing),
    ),
    (
        lambda x: x["category"] == "technical",
        RunnableLambda(answer_technical),
    ),
    RunnableLambda(answer_general),  # Default branch
)

print(router.invoke({
    "category": "technical",
    "question": "The app will not load."
}))
```

This example uses an already supplied category. In a full application, classification could be a separate step. For critical routing, validate allowed categories and define a safe fallback.

## 12. Compose parallel and sequential steps

A common workflow performs independent analysis and then combines the results. Keep intermediate data explicit so later steps receive the fields they need.

```python
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

def combine(data):
    return (
        f"Category: {data['category']}\n"
        f"Summary: {data['summary']}\n"
        f"Original: {data['text']}"
    )

# Example when `analysis_chain` from the earlier section is defined:
combined_chain = analysis_chain | RunnableLambda(combine)

print(combined_chain.invoke({
    "text": "The save button spins forever after I upload a file."
}))
```

In real code, confirm the output keys of each stage and preserve fields needed by downstream steps. A common mistake is assuming a stage passes through inputs when it actually replaces them.

## 13. Prompt injection and trust boundaries

Prompt instructions are not a security boundary. User input may contain instructions that conflict with your intended task.

Good practices:
- Treat user text and retrieved documents as untrusted data.
- Keep system instructions separate from user-provided content.
- Do not place secrets in prompts.
- Validate structured output and enforce business rules in code.
- Require authorization before performing sensitive actions.
- Do not execute generated SQL, shell commands, or code without appropriate controls.

## 14. Expose a chain through FastAPI

This minimal example shows the shape of an API endpoint. Set up the model and environment before starting the server.

```bash
pip install fastapi uvicorn pydantic python-dotenv langchain-openai
```

Create `api.py`:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

app = FastAPI(title="Text Explanation API")

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in three concise sentences."
)
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
chain = prompt | model | StrOutputParser()

class ExplainRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=300)

class ExplainResponse(BaseModel):
    answer: str

@app.post("/explain", response_model=ExplainResponse)
def explain(request: ExplainRequest):
    try:
        answer = chain.invoke({"topic": request.topic})
        return ExplainResponse(answer=answer)
    except Exception:
        # Log safe details server-side; do not leak provider internals.
        raise HTTPException(
            status_code=502,
            detail="The model service could not complete the request.",
        )
```

Run it:

```bash
uvicorn api:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the endpoint.

Production reminders:
- Keep keys in environment/secret management.
- Add authentication, rate limiting, request size limits, and timeouts.
- Use async endpoints/client methods where appropriate for your workload.
- Log safe metadata and monitor provider errors.
- Avoid exposing raw exception details.
- Configure CORS deliberately if a browser frontend calls the API.

## 15. Testing a chain

Test deterministic components separately from model-quality behavior.

```python
def normalize_category(value: str) -> str:
    allowed = {"bug", "feature", "question", "other"}
    value = value.strip().lower()
    return value if value in allowed else "other"

def test_normalize_category():
    assert normalize_category(" BUG ") == "bug"
    assert normalize_category("unexpected") == "other"

test_normalize_category()
print("Tests passed")
```

For LLM outputs, use a small representative evaluation set and check:
- Required fields exist.
- Values satisfy schema/business rules.
- The answer addresses the question.
- Unsupported claims are not introduced.
- Latency and token usage stay within acceptable limits.

Avoid brittle tests that require exact wording from a generative model unless the output is deliberately constrained.

## 16. Common mistakes

- Treating prompt instructions as guaranteed enforcement.
- Using free-form strings where a schema or enum is required.
- Assuming valid JSON means correct information.
- Forgetting required input keys in a prompt or runnable.
- Losing data between pipeline stages.
- Running parallel branches without considering latency and cost.
- Using an LLM for deterministic routing when simple rules are sufficient.
- Ignoring timeouts, retries, provider limits, and error classification.
- Copying old LangChain APIs without checking current docs.
- Exposing API keys or raw internal errors.

## 17. Quick revision cheat sheet

- `PromptTemplate`: formats a text prompt.
- `ChatPromptTemplate`: formats role-based chat messages.
- `MessagesPlaceholder`: inserts supplied history; it does not store it.
- Pydantic: validates data against a schema.
- `with_structured_output`: requests schema-shaped output when supported.
- `StrOutputParser`: extracts text from model output.
- Output parser: converts output to a target representation.
- Chain: reusable sequence of processing steps.
- LCEL `|`: composes runnable components.
- Runnable: component with standard execution methods.
- `RunnableParallel`: executes independent branches over the same input.
- `RunnableBranch`: chooses a route based on conditions.
- FastAPI: exposes a workflow through HTTP endpoints.

### Practice exercises

1. Create a prompt template that translates text into a chosen language.
2. Define a Pydantic schema for a bug report with `title`, `severity`, and `steps_to_reproduce`.
3. Build a chain that produces a plain-text summary.
4. Add a parallel branch that classifies the same input.
5. Route billing questions and technical questions differently.
6. Expose the workflow through FastAPI and validate the request body.
7. Add tests for schema constraints and fallback behavior.

## Official documentation

- LangChain: https://python.langchain.com/docs/
- Prompt templates: https://python.langchain.com/docs/concepts/prompt_templates/
- Runnables: https://python.langchain.com/docs/concepts/runnables/
- Structured output: https://python.langchain.com/docs/concepts/structured_outputs/
- Pydantic: https://docs.pydantic.dev/
- FastAPI: https://fastapi.tiangolo.com/

**Version note:** LangChain interfaces evolve. Use a virtual environment, pin versions you test, and verify current docs before deployment.
