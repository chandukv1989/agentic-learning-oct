# Advanced Module 10 — Persistence, Checkpoints & Context Management

> **Goal:** Make LangGraph workflows resumable and safe across multiple turns by persisting graph state, isolating conversation threads, controlling context growth, and testing recovery behavior.
>
> **Prerequisites:** Advanced Module 9 and basic database concepts.
>
> **Core distinction:** A checkpoint saves workflow state. It does not automatically make every external side effect safe to repeat.

---

## 1. Why persistence matters

A stateless workflow starts from scratch each time. That is simple, but it cannot naturally resume a multi-step investigation or preserve an approval state across requests.

A persistent graph can support:
- conversation continuity,
- resuming after a timeout or process restart,
- human approval before a sensitive action,
- long-running investigations,
- debugging and audit of intermediate state.

Persistence also introduces new responsibilities: thread isolation, retention, encryption, migrations, access control, and safe replay of side effects.

## 2. Checkpoints and threads

In LangGraph, a **checkpointer** stores state snapshots as the graph runs. A **thread ID** groups checkpoints for one workflow instance or conversation.

```text
Request 1 ──► Graph(thread_id="session-A")
                    │
                    ▼
               Checkpoint 1
                    │
Request 2 ──► Resume same thread
                    │
                    ▼
               Checkpoint 2

User B ─────► Graph(thread_id="session-B")
```

Use a stable thread ID for a conversation, but do not trust a user-supplied thread ID as proof of authorization. The server must verify that the authenticated user is permitted to access that thread.

A thread is a state namespace, not an access-control system.

## 3. Install and build a persistent graph

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U langgraph
```

For local learning, LangGraph includes an in-memory saver. It is useful for testing but does not survive a process restart and is not a production persistence layer.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


class CounterState(TypedDict, total=False):
    user_input: str
    turns: int
    summary: str


def update_state(state: CounterState) -> dict:
    return {
        "turns": state.get("turns", 0) + 1,
        "summary": f"Last input: {state.get('user_input', '')}",
    }


builder = StateGraph(CounterState)
builder.add_node("update", update_state)
builder.add_edge(START, "update")
builder.add_edge("update", END)

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "demo-thread-001"}}

first = graph.invoke({"user_input": "Investigate error 503"}, config=config)
second = graph.invoke({"user_input": "Now compare with yesterday"}, config=config)

print(first["turns"])   # 1
print(second["turns"])  # 2
print(second["summary"])
```

This demonstrates thread-scoped state continuity. Exact class names may vary by LangGraph version; use the API for your pinned release.

### Important behavior

When invoking an already checkpointed thread, LangGraph merges the new input into the saved graph state according to its state/update semantics. Test what should be preserved and what should be replaced. Do not assume every key resets between calls.

## 4. Durable checkpoint storage

For production, use a supported persistent checkpointer and database configuration. LangGraph provides checkpointer integrations for common stores; the package and setup differ by backend and version.

A PostgreSQL-backed setup is conceptually:

```python
# Illustrative outline. Install the PostgreSQL checkpointer package
# and follow its current official setup instructions.
from langgraph.checkpoint.postgres import PostgresSaver

DB_URI = load_secret("LANGGRAPH_CHECKPOINT_DATABASE_URL")

with PostgresSaver.from_conn_string(DB_URI) as checkpointer:
    checkpointer.setup()

    graph = builder.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "conversation-123"}}
    result = graph.invoke({"user_input": "Review the incident"}, config=config)
```

`load_secret` is intentionally a placeholder for your secret manager/environment configuration. Do not hard-code credentials.

Follow the backend's current documentation for dependency installation, connection-pool settings, schema setup, migrations, and lifecycle management. Do not copy a production database URI into a notebook or commit it to Git.

## 5. Thread isolation and authorization

Never allow a client to read or resume arbitrary threads just by changing `thread_id`.

A safe request flow is:

1. Authenticate the user.
2. Resolve the requested conversation/thread in your application database.
3. Verify ownership or explicit access.
4. Map the authorized conversation to its internal graph thread ID.
5. Invoke the graph using that server-resolved ID.
6. Apply tenant and document permissions again during retrieval.

Example boundary:

```python
def resolve_thread_id(authenticated_user_id: str, conversation_id: str) -> str:
    # Replace with a real database query.
    conversation = load_conversation(conversation_id)

    if conversation is None:
        raise PermissionError("Conversation not found or not accessible")

    if conversation.owner_user_id != authenticated_user_id:
        raise PermissionError("Conversation not accessible")

    return conversation.graph_thread_id
```

Do not expose internal checkpoint IDs or raw checkpoint state to clients unless the API has an explicit, authorized reason to do so.

## 6. State is not the same as chat history

A graph state may contain:
- latest user input,
- conversation messages,
- retrieved document references,
- tool results,
- current workflow step,
- retry counters,
- approval status,
- summaries,
- trace IDs.

Chat history is only one possible state field. Storing every retrieved document and full tool output indefinitely is usually a bad idea.

Prefer storing:
- compact summaries,
- stable source IDs,
- structured tool results,
- workflow status,
- references to large artifacts in protected storage.

Retrieve full source text only when needed and after re-checking access permissions.

## 7. Manage context growth

LLM context is finite and expensive. Long-running conversations can become slow, costly, and less reliable if every message is passed to every model call.

A practical strategy:

1. Keep the most recent messages verbatim.
2. Summarize older turns into a compact, factual memory.
3. Preserve important identifiers, constraints, decisions, and unresolved questions.
4. Store provenance for remembered facts.
5. Retrieve source evidence again when a fact must be verified.
6. Drop irrelevant tool output and repeated content.
7. Track approximate token use before each model call.

Example state design:

```python
from typing import TypedDict

class ConversationState(TypedDict, total=False):
    user_id: str
    thread_id: str
    recent_messages: list[dict]
    summary: str
    open_questions: list[str]
    source_refs: list[str]
    current_task: str
```

Do not treat an LLM-written summary as perfect memory. Summaries can omit qualifiers or turn uncertainty into certainty. For important facts, keep structured values and source references alongside the summary.

## 8. Summarize older messages carefully

A summary should preserve information that will matter later rather than compressing every sentence equally.

Suggested summary fields:
- user goal,
- confirmed constraints,
- decisions already made,
- important IDs/names/dates,
- unresolved questions,
- source references,
- uncertainty or conflicting information.

Example summary schema:

```python
from pydantic import BaseModel, Field

class ConversationSummary(BaseModel):
    goal: str
    confirmed_constraints: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    important_identifiers: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
```

When a summary is generated by an LLM, validate its structure and test whether it preserves critical facts. Never let a summary override access control, system policy, or verified application state.

## 9. Checkpoints and side effects: the replay problem

Suppose a graph:
1. charges a payment,
2. writes “payment complete” to state,
3. crashes before checkpointing.

When resumed, the graph may attempt the payment again unless the external operation is idempotent or has a reliable completion record.

Use these patterns:
- **Idempotency keys:** send the same stable key to a payment/API provider for retries.
- **Operation ledger:** persist the intent and result of external actions.
- **Outbox pattern:** atomically store an event with a database change, then dispatch it safely.
- **Reconciliation:** check the external system before repeating an uncertain action.
- **Human approval:** pause before irreversible or high-impact operations.

A checkpoint alone does not provide exactly-once execution for external systems. Treat retries and resume behavior as distributed-systems problems.

For consequential actions, separate “propose” from “execute,” require policy checks and approval, and record the operation's idempotency key and outcome.

## 10. Interrupts and human approval

A workflow may need to pause for review before a write action or sensitive decision. LangGraph supports interrupt/resume patterns when configured with a checkpointer.

Conceptual flow:

```text
Prepare proposed action
        │
        ▼
Validate policy and inputs
        │
        ▼
Interrupt for human review
        │
        ├── rejected ──► stop safely
        │
        └── approved ──► execute idempotently
                              │
                              ▼
                          record result
```

Use the official interrupt API for your pinned version. Resume with an explicit, validated human decision; never interpret a missing response as approval.

Approval must bind to the exact proposed action and relevant parameters. If the action changes after approval, require a new approval.

## 11. Retention, privacy, and data lifecycle

Checkpoint data can contain prompts, tool results, user information, and retrieved private content. Treat it like application data, not harmless logs.

Define:
- retention duration,
- deletion behavior,
- encryption at rest and in transit,
- access controls for support/debugging,
- tenant isolation,
- backup and restore requirements,
- schema migration/versioning,
- redaction of sensitive fields,
- handling of user deletion and legal retention requirements.

If the graph stores references to documents, re-check document permissions before retrieval. A thread may outlive the permission that existed when its checkpoint was created.

## 12. Testing persistence and recovery

Test more than whether a second call remembers a counter.

Recommended cases:
- Same thread resumes state as intended.
- Different threads never share state.
- Unauthorized users cannot resume another user's thread.
- A new input overwrites or appends each field according to documented semantics.
- Process restart can recover state from durable storage.
- Checkpoint schema upgrades are handled.
- A failed external call can retry safely.
- An uncertain side-effect result triggers reconciliation rather than blind repetition.
- Deleted or newly unauthorized source documents are not exposed through old state.
- Large state is summarized or externalized before exceeding limits.

Example isolation test for the in-memory demo:

```python
config_a = {"configurable": {"thread_id": "thread-a"}}
config_b = {"configurable": {"thread_id": "thread-b"}}

a1 = graph.invoke({"user_input": "A"}, config=config_a)
b1 = graph.invoke({"user_input": "B"}, config=config_b)

assert a1["turns"] == 1
assert b1["turns"] == 1
```

Run these tests against your pinned LangGraph version and the actual checkpointer backend before production use.

## 13. Mini-project: resumable research assistant

Build a workflow that:
1. accepts a research question,
2. retrieves evidence,
3. stores source references and an interim summary,
4. pauses for review when evidence conflicts or an action needs approval,
5. resumes from the saved thread,
6. maintains a compact conversation summary,
7. logs node status and trace ID,
8. enforces user/thread authorization.

### Acceptance checklist

- [ ] The graph uses a checkpointer.
- [ ] Repeated calls on the same thread follow documented state semantics.
- [ ] Different users/threads are isolated.
- [ ] Production state is stored in a durable, supported backend.
- [ ] Checkpoint secrets and private data are protected.
- [ ] Context size is bounded and summaries preserve critical facts.
- [ ] External side effects use idempotency or reconciliation.
- [ ] Approval binds to the exact proposed action.
- [ ] Old source references are re-authorized before use.
- [ ] Recovery and failure paths are tested.

## 14. Common mistakes

- **Using in-memory storage in production:** it is not durable across process restarts.
- **Treating thread IDs as authorization:** always verify ownership on the server.
- **Assuming checkpoints guarantee exactly-once actions:** external side effects need idempotency and reconciliation.
- **Saving the entire history forever:** state grows in size, cost, and privacy risk.
- **Trusting summaries as facts:** preserve structured data and provenance.
- **Ignoring schema evolution:** persisted state may outlive code changes.
- **Resuming with stale permissions:** re-check authorization for documents and tools.
- **Defaulting missing approval to approve:** fail closed.
- **Testing only a happy path:** simulate restart, partial failure, and uncertain external outcomes.

## 15. Quick revision

- Checkpoints persist graph state; thread IDs group a workflow's state history.
- In-memory checkpointers are for learning/tests, not durable production storage.
- Resolve thread access through authenticated application logic.
- Keep state compact and re-authorize stored source references.
- Summarize older conversation context without losing critical facts or uncertainty.
- Checkpoint recovery does not guarantee exactly-once external side effects.
- Use idempotency, operation ledgers, approval, and reconciliation for consequential actions.

## 16. Official documentation

- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts
- LangGraph memory: https://docs.langchain.com/oss/python/langgraph/add-memory
- LangGraph Postgres checkpointer: https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-postgres
- PostgreSQL: https://www.postgresql.org/docs/current/
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/

**Next module:** Advanced Module 11 — Tool Execution, Guardrails & Human Approval: validate tool inputs, enforce policy, isolate permissions, and add approval gates around consequential actions.
