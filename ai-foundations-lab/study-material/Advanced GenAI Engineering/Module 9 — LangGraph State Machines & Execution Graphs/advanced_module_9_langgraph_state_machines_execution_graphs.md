# Advanced Module 9 — LangGraph State Machines & Execution Graphs

> **Goal:** Model a multi-step AI workflow as an explicit state machine with typed state, nodes, edges, conditional routing, bounded loops, and tests.
>
> **Prerequisites:** Python, LangChain basics, tool calling, and structured output.
>
> **Core idea:** A reliable agent is a workflow with observable state and controlled transitions—not just a prompt that asks an LLM to “figure everything out.”

---

## 1. Why use LangGraph?

A simple chain is usually linear:

```text
Input → Prompt → Model → Output
```

Real workflows often branch and loop:

```text
                 ┌───────────────┐
                 ▼               │
Input → Retrieve → Grade evidence ├─ insufficient → Rewrite query
                 │               │
                 ▼               │
             Generate answer ────┘
                 │
                 ▼
               Output
```

LangGraph represents the workflow as a graph:
- **State:** data carried between steps.
- **Node:** a function that reads state and returns updates.
- **Edge:** a transition to another node.
- **Conditional edge:** selects the next node based on state.
- **Checkpoint:** persisted state that allows recovery or resumption (covered in detail in Module 10).

Use a graph when the workflow has meaningful branches, loops, approval steps, or resumable state. A simple linear operation may be clearer as an ordinary function or LCEL chain.

## 2. Install and define state

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U langgraph typing-extensions
```

LangGraph APIs evolve, so pin a tested version in your project lockfile.

For a small workflow, use a `TypedDict` to define the state contract:

```python
from typing import TypedDict


class ResearchState(TypedDict, total=False):
    question: str
    query: str
    documents: list[str]
    evidence_ok: bool
    answer: str
    attempts: int
    status: str
```

The `total=False` setting means fields are optional in the static type definition. In a production workflow, validate required input fields at the entry boundary and document which nodes are responsible for each state key.

## 3. Implement nodes as small, testable functions

Each node receives the current state and returns a dictionary of updates. Prefer small, deterministic nodes wherever possible.

```python
def prepare_query(state: ResearchState) -> dict:
    question = state.get("question", "").strip()
    if not question:
        return {"status": "invalid_input", "query": ""}
    return {"query": question, "attempts": state.get("attempts", 0)}


def retrieve(state: ResearchState) -> dict:
    query = state["query"]
    # Replace this deterministic stub with your vector/hybrid retriever.
    docs = [
        "Refunds are available within 30 days for unused items.",
        "Submit the order number and reason through the support portal.",
    ] if "refund" in query.lower() else []
    return {"documents": docs}


def grade_evidence(state: ResearchState) -> dict:
    docs = state.get("documents", [])
    # Demonstration heuristic only; use a reviewed relevance model or rules in a real app.
    useful = bool(docs) and any(
        term in " ".join(docs).lower()
        for term in ("refund", "return", "order")
    )
    return {"evidence_ok": useful}


def generate_answer(state: ResearchState) -> dict:
    docs = state.get("documents", [])
    if not docs:
        return {
            "answer": "I could not find enough evidence to answer this question.",
            "status": "insufficient_evidence",
        }
    return {
        "answer": "Based on the available evidence: " + " ".join(docs),
        "status": "completed",
    }
```

The example intentionally uses deterministic stubs instead of a live model so you can learn graph control flow without API credentials. Replace retrieval, grading, and generation with your application components after the graph tests pass.

## 4. Build a graph with conditional routing

```python
from langgraph.graph import StateGraph, START, END

def route_after_prepare(state: ResearchState) -> str:
    return "retrieve" if state.get("status") != "invalid_input" else "finish"

def route_after_grade(state: ResearchState) -> str:
    if state.get("evidence_ok"):
        return "generate"
    if state.get("attempts", 0) < 1:
        return "rewrite"
    return "finish"

def rewrite_query(state: ResearchState) -> dict:
    # A deterministic placeholder. A model-based rewrite should preserve key identifiers.
    return {
        "query": state.get("question", ""),
        "attempts": state.get("attempts", 0) + 1,
    }

def finish(state: ResearchState) -> dict:
    if state.get("status") == "invalid_input":
        return {"answer": "Please provide a non-empty question."}
    if not state.get("answer"):
        return {
            "answer": "I could not find sufficient evidence after the allowed attempts.",
            "status": "insufficient_evidence",
        }
    return {}

builder = StateGraph(ResearchState)
builder.add_node("prepare", prepare_query)
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade_evidence)
builder.add_node("rewrite", rewrite_query)
builder.add_node("generate", generate_answer)
builder.add_node("finish", finish)

builder.add_edge(START, "prepare")
builder.add_conditional_edges(
    "prepare",
    route_after_prepare,
    {"retrieve": "retrieve", "finish": "finish"},
)
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges(
    "grade",
    route_after_grade,
    {"generate": "generate", "rewrite": "rewrite", "finish": "finish"},
)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)
builder.add_edge("finish", END)

graph = builder.compile()

result = graph.invoke({
    "question": "How do I request a refund?",
    "attempts": 0,
})
print(result["status"])
print(result["answer"])
```

This graph retries retrieval at most once. The retry counter is part of state, which makes the limit explicit and testable.

### Important API note

LangGraph is updated regularly. If you see a version-specific import or type issue, check the official documentation for your pinned release. Keep the graph logic and tests independent from provider-specific model setup.

## 5. Understand state updates and reducers

Nodes generally return **updates**, not a replacement for the entire state. Keys omitted from a node's return are usually left unchanged.

For example:

```python
def add_status(state: ResearchState) -> dict:
    return {"status": "reviewed"}
```

This updates `status` while preserving other state keys.

For list-like state that multiple nodes update, define reducer behavior intentionally. Without a reducer, updates may replace the existing value; with an append reducer, the workflow can accumulate messages or events. Avoid blindly appending all retrieved content—deduplicate and enforce size limits.

Example append reducer:

```python
import operator
from typing import Annotated, TypedDict

class EventState(TypedDict):
    events: Annotated[list[str], operator.add]
```

Use reducer-backed state only when accumulation is the desired behavior. For large histories, use summaries or external storage rather than letting state grow indefinitely.

## 6. Add a bounded retry policy

Loops need explicit limits. A graph that retries until an LLM says it is satisfied can become expensive or never terminate.

Useful state fields:
- `attempts`,
- `max_attempts`,
- `last_error`,
- `status`,
- `deadline` or remaining time budget.

A transition should choose a safe terminal outcome when the retry budget is exhausted.

```python
def retry_route(state: ResearchState) -> str:
    if state.get("evidence_ok"):
        return "continue"
    if state.get("attempts", 0) < 2:
        return "retry"
    return "stop"
```

Keep `max_attempts` configurable, and also enforce an overall wall-clock timeout at the service boundary. A step count alone does not bound a slow external API call.

## 7. Keep deterministic policy outside the LLM

The model can suggest a query rewrite, grade evidence, or draft an answer. Application code should enforce:
- maximum retries,
- permitted tools,
- authorization,
- schema validation,
- maximum context size,
- timeout and cost budgets,
- terminal fallback behavior.

For example, the LLM may recommend “search all customer records,” but the graph must not allow that unless the authenticated user's policy permits it.

Do not let a model-generated field such as `authorized=True` establish authorization. Authorization comes from trusted application identity and policy evaluation.

## 8. Visualize and inspect the graph

LangGraph can expose a graph representation for debugging. One option is to render the compiled graph's Mermaid representation:

```python
print(graph.get_graph().draw_mermaid())
```

You can copy the output into a Mermaid renderer or the Mermaid Live Editor. Depending on your installed version, image rendering helpers may require additional packages.

A useful graph review asks:
- Does every node have a clear responsibility?
- Can every branch reach a terminal state?
- Are loops bounded?
- What happens on an exception?
- Which state keys contain sensitive data?
- Is the final answer grounded in source evidence?
- Can an execution be resumed safely after a process failure?

## 9. Add error handling

External retrieval and model calls can fail. Decide which errors are retryable and which should stop the workflow.

```python
def safe_retrieve(state: ResearchState) -> dict:
    try:
        return retrieve(state)
    except TimeoutError:
        return {
            "documents": [],
            "status": "retrieval_timeout",
            "last_error": "retrieval_timeout",
        }
    except Exception:
        # Log detailed diagnostics securely on the server.
        # Do not return stack traces, credentials, or internal URLs to the user.
        return {
            "documents": [],
            "status": "retrieval_error",
            "last_error": "retrieval_error",
        }
```

If using this node, add `last_error` to the `ResearchState` type. In production, do not catch every exception and continue as if nothing happened; define explicit failure routes and alert on unexpected errors.

## 10. Test transitions, not just final answers

Unit-test node functions and route decisions separately. Then test graph-level behavior.

```python
def test_empty_question():
    state = prepare_query({"question": "   "})
    assert state["status"] == "invalid_input"


def test_retry_is_bounded():
    assert retry_route({"evidence_ok": False, "attempts": 0}) == "retry"
    assert retry_route({"evidence_ok": False, "attempts": 2}) == "stop"


def test_evidence_route():
    assert route_after_grade({"evidence_ok": True, "attempts": 0}) == "generate"
```

For a full graph test, inject fake retrievers and model functions. Avoid requiring live API calls for every unit test. Add separate integration tests for provider behavior, timeouts, and checkpoint recovery.

## 11. Mini-project: a controlled research workflow

Build a workflow with these nodes:

1. `validate_input`
2. `rewrite_query`
3. `retrieve_evidence`
4. `grade_evidence`
5. `retrieve_again` (optional, bounded)
6. `generate_answer`
7. `validate_citations`
8. `finish` or `abstain`

Requirements:
- State has a documented schema.
- Each node returns a minimal state update.
- Conditional edges are covered by tests.
- Retry count and service timeout are bounded.
- Authorization is checked outside the LLM.
- Evidence and citations are preserved.
- Failures have a safe terminal state.
- Logs capture node name, duration, status, and trace/correlation ID without logging secrets.

### Acceptance checklist

- [ ] The graph compiles and the happy path succeeds.
- [ ] Invalid input reaches a safe terminal state.
- [ ] Insufficient evidence reaches an abstention path.
- [ ] Retry loops stop at the configured limit.
- [ ] Every branch has a defined destination.
- [ ] Nodes can be unit-tested independently.
- [ ] Exceptions do not leak internal details to users.
- [ ] Sensitive state is minimized and access-controlled.
- [ ] Graph visualization matches the intended workflow.
- [ ] Tests do not depend on a live model for deterministic behavior.

## 12. Common mistakes

- **Using an agent for a simple chain:** choose the simplest architecture that meets the requirements.
- **Unbounded loops:** every retry needs a limit and terminal fallback.
- **Nodes with too many responsibilities:** smaller nodes are easier to test and recover.
- **Hidden state assumptions:** document required inputs and output updates.
- **Accumulating huge histories:** summarize or store large artifacts externally.
- **Model-controlled permissions:** enforce authorization in trusted code.
- **Testing only the final response:** route and error paths need direct tests.
- **No failure policy:** distinguish transient errors from invalid input and insufficient evidence.
- **Assuming checkpoints are automatic durability:** persistence needs an explicit checkpointer and storage configuration (covered next module).

## 13. Quick revision

- State is the shared workflow data.
- Nodes perform small operations and return state updates.
- Edges control execution; conditional edges implement branching.
- Every loop must have a retry budget and terminal outcome.
- Keep authorization, validation, and resource limits in deterministic code.
- Test transitions, error paths, and terminal states—not only generated text.
- Use checkpoints and persistence deliberately when resumability is required.

## 14. Official documentation

- LangGraph overview: https://docs.langchain.com/oss/python/langgraph/overview
- LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph thinking in LangGraph: https://docs.langchain.com/oss/python/langgraph/thinking-in-langgraph
- LangChain tools: https://docs.langchain.com/oss/python/langchain/tools
- pytest: https://docs.pytest.org/

**Next module:** Advanced Module 10 — Persistence, Checkpoints & Context Management: save graph state, resume interrupted runs, isolate threads, and control long-running context.
