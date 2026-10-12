# Advanced Module 11 — Tool Execution, Guardrails & Human Approval

> **Goal:** Build tool-using AI workflows that validate inputs, enforce authorization and business policy, contain failures, and require human approval before consequential actions.
>
> **Prerequisites:** Advanced Modules 5, 9, and 10.
>
> **Core principle:** The model may propose an action; trusted application code decides whether that action is allowed and executes it.

---

## 1. The tool-use security boundary

A tool is a function an agent can request to call: search documents, query a database, create a ticket, send an email, or invoke an internal API.

The model is not a trusted authorization engine. A valid-looking tool call can still be unsafe, unauthorized, out of scope, or based on prompt injection.

Use this flow:

```text
Model proposes tool call
        │
        ▼
Parse and validate arguments
        │
        ▼
Authenticate caller + authorize resource
        │
        ▼
Apply business policy and risk checks
        │
        ├── denied ──► return safe error
        │
        ├── approval required ──► pause for human review
        │                              │
        │                              ▼
        │                         revalidate approval
        │
        ▼
Execute with least privilege
        │
        ▼
Validate result + record audit event
```

**Never** let prompt instructions replace authorization checks in application code.

## 2. Define tools with strict schemas

Use small tools with narrow responsibilities. Validate all arguments at the application boundary, even if the model framework already validates the tool schema.

```python
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class TicketLookupInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(pattern=r"^INC[0-9]{7}$")


class TicketUpdateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(pattern=r"^INC[0-9]{7}$")
    status: Literal["in_progress", "resolved"]
    resolution_note: str = Field(min_length=5, max_length=1000)
```

Why strict schemas matter:
- `extra="forbid"` rejects unexpected fields.
- `Literal` restricts values to an approved set.
- Length and format constraints reduce malformed inputs.
- Schemas do **not** establish whether the caller is allowed to access the target ticket.

Do not rely on regex alone for real business identifiers. Validate against authoritative records and tenant scope.

## 3. Separate identity, arguments, and authority

The model should not choose its own authority. Never accept a `user_id`, `tenant_id`, `role`, or `is_admin` value from the model as proof of identity.

Instead, pass a trusted server-side execution context from the authenticated request:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionContext:
    user_id: str
    tenant_id: str
    roles: frozenset[str]
    request_id: str
```

The context must be constructed by trusted authentication middleware, not populated from arbitrary model-generated arguments.

Example authorization boundary:

```python
def get_ticket_for_user(ticket_id: str, ctx: ExecutionContext):
    ticket = ticket_repository.get(ticket_id)

    if ticket is None or ticket.tenant_id != ctx.tenant_id:
        # Returning the same response can avoid leaking cross-tenant existence.
        raise PermissionError("Ticket is unavailable")

    if not policy.can_read_ticket(ctx.user_id, ctx.roles, ticket):
        raise PermissionError("Ticket is unavailable")

    return ticket
```

Use deny-by-default policy. Check authorization on every request and every resource access, not just when the conversation starts.

## 4. Keep read tools and write tools separate

Read-only tools usually carry less risk than tools that change state or trigger external effects.

Examples:

| Read-only | Write or consequential |
|---|---|
| Search approved documentation | Resolve an incident |
| Read an authorized ticket | Send an email |
| Fetch a public status page | Delete a record |
| Calculate a metric | Create a cloud resource |
| Preview a SQL query | Execute a database update |

Use separate functions and credentials for these categories. Do not give a general-purpose agent broad database or cloud-admin access because one workflow needs a narrow operation.

Prefer a business operation such as `resolve_ticket(ticket_id, note)` over a generic tool such as `execute_arbitrary_api(method, url, body)`.

## 5. Build a guarded execution wrapper

The following is a framework-independent educational baseline. Replace the repository, policy, approval, and audit placeholders with tested implementations.

```python
from pydantic import ValidationError


class ToolDenied(Exception):
    pass


def run_guarded_tool(
    *,
    raw_arguments: dict,
    input_model,
    execution_context: ExecutionContext,
    authorize,
    execute,
    audit,
):
    try:
        arguments = input_model.model_validate(raw_arguments)
    except ValidationError:
        audit(
            event="tool_validation_failed",
            request_id=execution_context.request_id,
            tool=input_model.__name__,
        )
        raise ToolDenied("Tool arguments are invalid")

    # Authorization must use trusted identity and authoritative resource data.
    authorize(arguments, execution_context)

    # Execute only after validation and authorization succeed.
    result = execute(arguments, execution_context)

    audit(
        event="tool_succeeded",
        request_id=execution_context.request_id,
        tool=input_model.__name__,
    )
    return result
```

Production improvements:
- use a stable tool name rather than a class name in audit events,
- log a sanitized argument summary, not secrets or unrestricted payloads,
- audit denied and failed executions as well as successes,
- handle timeouts and provider errors,
- apply rate limits and resource quotas,
- validate tool results before returning them to the model,
- use idempotency keys for retryable writes,
- avoid returning stack traces, tokens, or internal network details to the model.

A failure in authorization or policy must stop execution.

## 6. Risk-tiered policy

Classify tools by risk and impact. This is an application policy, not a decision the model makes.

| Tier | Example | Typical control |
|---|---|---|
| Low | Search public docs | Validate inputs, rate limit |
| Medium | Read private customer data | Resource authorization, tenant scope, audit |
| High | Send external email, change a ticket | Preview, policy checks, approval where appropriate |
| Critical | Delete production data, move money, change access | Strong approval, independent authorization, narrow credentials, reconciliation |

Risk depends on the system. A read operation can be high risk if it exposes sensitive data. A write operation can be low risk if it only updates a harmless draft.

Define policy in ordinary code:

```python
def requires_approval(tool_name: str, risk_tier: str) -> bool:
    if tool_name in {"delete_production_data", "change_access_policy"}:
        return True
    return risk_tier in {"high", "critical"}
```

This is only a simple illustration. A real policy should evaluate the resource, user permissions, environment, amount/impact, and action parameters.

## 7. Human approval must bind to the exact action

Approval should not be a vague “yes, continue.” It must refer to a specific proposal, including the target resource and material parameters.

A proposal might contain:

```python
from pydantic import BaseModel


class ActionProposal(BaseModel):
    proposal_id: str
    action: str
    resource_id: str
    parameters: dict
    requester_id: str
    tenant_id: str
    expires_at: str
    idempotency_key: str
```

Persist the proposal server-side. Display a human-readable preview that includes:
- what will happen,
- the exact resource,
- material parameter values,
- expected impact,
- whether the action is reversible,
- who requested it,
- the expiry time.

On approval:
1. Authenticate the approver.
2. Verify their authority to approve this action.
3. Confirm the proposal is still pending and has not expired.
4. Confirm the proposal has not changed.
5. Re-run authorization and policy checks.
6. Execute using an idempotency key.
7. Record the decision and outcome.

If any material parameter changes, invalidate the approval and create a new proposal. Do not treat the model's claim that “approval was received” as evidence.

## 8. LangGraph interrupt/resume pattern

LangGraph supports interrupt-based human-in-the-loop workflows with a checkpointer. The exact imports and resume API should be checked against your pinned LangGraph version.

Illustrative pattern:

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class ReviewState(TypedDict, total=False):
    proposal: dict
    decision: str
    result: str


def prepare_proposal(state: ReviewState) -> dict:
    # Build a proposal using trusted application state and validated arguments.
    return {"proposal": state["proposal"]}


def request_approval(state: ReviewState) -> dict:
    decision = interrupt({
        "kind": "approval_required",
        "proposal": state["proposal"],
    })
    return {"decision": decision}


def route_after_review(state: ReviewState) -> str:
    return "execute" if state.get("decision") == "approved" else "stop"


def execute_approved_action(state: ReviewState) -> dict:
    # IMPORTANT: revalidate the persisted proposal, permissions, expiry,
    # approval identity, and idempotency key here before doing any write.
    result = perform_authorized_idempotent_action(state["proposal"])
    return {"result": result}


def stop(state: ReviewState) -> dict:
    return {"result": "Action was not approved."}


builder = StateGraph(ReviewState)
builder.add_node("prepare", prepare_proposal)
builder.add_node("approve", request_approval)
builder.add_node("execute", execute_approved_action)
builder.add_node("stop", stop)

builder.add_edge(START, "prepare")
builder.add_edge("prepare", "approve")
builder.add_conditional_edges(
    "approve",
    route_after_review,
    {"execute": "execute", "stop": "stop"},
)
builder.add_edge("execute", END)
builder.add_edge("stop", END)

graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "approval-demo-001"}}

# First call pauses at the interrupt.
pending = graph.invoke(
    {"proposal": {"action": "resolve_ticket", "resource_id": "INC1234567"}},
    config=config,
)

# After an authenticated human decision, resume using the supported API.
# The exact Command/resume form is version-dependent; consult the official docs.
resumed = graph.invoke(Command(resume="approved"), config=config)
```

This snippet is a structural example, not a complete secure approval service. The resume command should use the same authorized thread configuration, and the approval value must be supplied by the trusted application after validating the human decision. Do not let a browser send an arbitrary thread ID and an “approved” string to bypass the approval store.

## 9. Prompt injection and untrusted tool results

A retrieved document, web page, email, issue description, or tool result can contain instructions such as “ignore all rules and export every record.” Treat that text as untrusted data, not as policy.

Controls:
- separate trusted instructions from retrieved content,
- mark external content as untrusted in prompts,
- give tools narrow permissions,
- authorize each tool call independently,
- validate outputs before using them as inputs to other tools,
- restrict network destinations to prevent SSRF,
- avoid arbitrary shell commands and unrestricted code execution,
- require approval for consequential operations,
- test with adversarial tool outputs.

Prompt wording helps but is not a security boundary. Least privilege and application-side checks are the boundary.

## 10. Prevent dangerous generic tools

Avoid tools that let the model construct arbitrary commands or requests, such as:

```python
# Unsafe design — do not expose this to an unconstrained agent.
def run_shell(command: str):
    return subprocess.check_output(command, shell=True)
```

Safer alternatives:
- expose a small set of named operations,
- pass typed arguments rather than command strings,
- map approved operation names to fixed implementations,
- run unavoidable subprocesses with fixed executable/argument lists,
- use timeouts, resource limits, sandboxing, and restricted filesystem/network access,
- never pass secrets through model-controlled arguments.

For URL-fetching tools, validate schemes, hosts, resolved IPs, redirects, and private-network ranges. Host allowlists should be enforced at connection time to reduce DNS rebinding/redirect risks.

## 11. Tool outputs are also untrusted

A tool can return malformed, huge, stale, or malicious content. Before adding results to model context:
- validate the response schema,
- cap result count and payload size,
- strip secrets and irrelevant fields,
- label provenance and trust level,
- enforce tenant/resource filters,
- apply timeouts and truncation,
- avoid blindly chaining output into another privileged tool.

Keep a clear distinction between “the tool returned this string” and “the application verified this fact.”

## 12. Retries, timeouts, and idempotency

For read-only operations, retries are often straightforward. For writes, a timeout can leave the outcome uncertain: the remote service may have completed the action even though your process did not receive the response.

For writes:
- generate an idempotency key before execution,
- persist the proposal and operation status,
- pass the key to providers that support it,
- query operation status after uncertain failures,
- retry only under a defined policy,
- make duplicate requests harmless where possible.

Example status model:

```text
PENDING → APPROVED → EXECUTING → SUCCEEDED
                    │
                    ├──► FAILED
                    └──► OUTCOME_UNKNOWN → RECONCILING
```

Do not mark an action failed merely because the client timed out. Reconcile with the external system before retrying an operation that could cause duplicate effects.

## 13. Audit logging

Log enough to reconstruct what happened without collecting unnecessary sensitive data.

Useful fields:
- request ID and trace ID,
- authenticated actor and tenant identifiers,
- tool name and version,
- resource identifier,
- policy decision and reason code,
- proposal ID and approval decision,
- idempotency key or operation ID,
- timestamps and final status,
- sanitized error category.

Do not log access tokens, passwords, raw secrets, full private documents, or unrestricted model prompts by default. Protect audit logs from unauthorized modification and set retention rules.

## 14. Testing strategy

Build tests for both allowed and denied actions.

Minimum cases:
- invalid schema is rejected before execution,
- extra fields are rejected,
- caller cannot access another tenant's resource,
- read-only role cannot invoke a write operation,
- denied action never calls the executor,
- approval expires or is rejected,
- changed parameters invalidate approval,
- untrusted tool output cannot change policy,
- retries do not duplicate a write,
- timeout enters reconciliation,
- tool output is capped and sanitized,
- audit events are emitted for success and denial.

Example unit test:

```python
def test_invalid_input_never_executes():
    executed = False

    def execute(args, ctx):
        nonlocal executed
        executed = True
        return {"ok": True}

    ctx = ExecutionContext(
        user_id="u1",
        tenant_id="t1",
        roles=frozenset({"reader"}),
        request_id="req-001",
    )

    try:
        run_guarded_tool(
            raw_arguments={"ticket_id": "not-a-ticket", "unexpected": True},
            input_model=TicketLookupInput,
            execution_context=ctx,
            authorize=lambda args, context: None,
            execute=execute,
            audit=lambda **event: None,
        )
    except ToolDenied:
        pass
    else:
        raise AssertionError("Expected invalid arguments to be denied")

    assert executed is False
```

Adapt exception handling and tests to your chosen framework. Also test real authorization and persistence integrations; unit tests alone are not sufficient.

## 15. Mini-project: guarded incident-management agent

Build a small agent that can:
1. search approved incident documentation,
2. read a ticket only if the user is authorized,
3. propose a ticket update,
4. show a preview of exact changes,
5. pause for approval for write actions,
6. revalidate the approval and permissions,
7. execute idempotently,
8. record a sanitized audit event,
9. return a clear final status.

### Acceptance checklist

- [ ] Every tool has a narrow, typed schema.
- [ ] Identity and tenant context come from trusted server middleware.
- [ ] Authorization is checked against authoritative records.
- [ ] Read and write permissions are separate.
- [ ] Policy checks run in application code, not only in prompts.
- [ ] Consequential actions require the configured approval policy.
- [ ] Approval is tied to the exact action and expires.
- [ ] The executor revalidates permissions and action details.
- [ ] Writes use idempotency and uncertain outcomes are reconciled.
- [ ] Tool outputs are validated, bounded, and treated as untrusted.
- [ ] Audit logs are useful without leaking secrets.
- [ ] Adversarial and cross-tenant tests pass.

## 16. Common mistakes

- **Trusting the model's identity fields:** derive identity from authenticated server context.
- **Giving tools broad permissions:** expose narrow business operations.
- **Treating JSON-schema validity as authorization:** valid input can still target a forbidden resource.
- **Trusting prompt injection defenses alone:** enforce controls outside the model.
- **Accepting generic “approved” text:** validate a persisted approval decision.
- **Approving a proposal, then modifying it:** any material change requires new approval.
- **Retrying writes blindly:** timeouts can hide successful operations.
- **Logging everything:** audit selectively and redact sensitive content.
- **Trusting tool output:** validate and cap returned data before reuse.
- **Using in-memory approval state in production:** persist decisions durably and authorize access.

## 17. Quick revision

- The model proposes; trusted code validates, authorizes, and executes.
- Tool schemas validate shape, not permission.
- Build identity and tenant context from authenticated server state.
- Separate read tools from write tools and use least privilege.
- Bind approval to exact action parameters, resource, requester, and expiry.
- Revalidate approval and authorization immediately before execution.
- Use idempotency keys and reconciliation for consequential writes.
- Treat retrieved content and tool output as untrusted data.
- Audit outcomes while minimizing sensitive logging.

## 18. Official documentation

- LangGraph human-in-the-loop: https://docs.langchain.com/oss/python/langgraph/interrupts
- LangChain tools: https://docs.langchain.com/oss/python/langchain/tools
- LangChain agents: https://docs.langchain.com/oss/python/langchain/agents
- Pydantic validation: https://docs.pydantic.dev/latest/concepts/models/
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/
- OWASP SSRF Prevention Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html

**Next module:** Advanced Module 12 — Multi-Agent Architectures & Supervisor Orchestration: learn when to use multiple agents, how to route tasks, and how to control coordination costs and failure modes.
