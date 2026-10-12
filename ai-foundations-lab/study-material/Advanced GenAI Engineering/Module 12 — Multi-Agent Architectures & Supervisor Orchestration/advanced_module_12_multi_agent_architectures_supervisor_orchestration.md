# Advanced Module 12 — Multi-Agent Architectures & Supervisor Orchestration

> **Goal:** Design multi-agent systems where specialist agents cooperate through explicit contracts, bounded delegation, shared evidence, and controlled orchestration.
>
> **Prerequisites:** Advanced Modules 5, 9, 10, and 11.
>
> **Core principle:** Use multiple agents only when specialization or parallelism creates measurable value. A well-designed single agent is often simpler, cheaper, and more reliable.

---

## 1. What is a multi-agent system?

A multi-agent system separates work across multiple model-driven roles or workflows. For example, a research workflow might use:
- a **planner** to decompose a question,
- a **retriever** to gather evidence,
- an **analyst** to compare evidence,
- a **critic** to identify gaps,
- a **supervisor** to decide what happens next,
- a **synthesizer** to produce the final response.

These roles can be separate agents, ordinary deterministic functions, or a mix. Do not turn every step into an agent: retrieval, validation, sorting, authorization, and schema checks are often better as normal code.

## 2. Choose the simplest architecture that works

<box>
  <text weight="medium">Architecture selection guide</text>
  <divider />
  **Single agent with tools**

  Best when one model can handle the task and tool calls are straightforward.
  <divider />
  **Sequential pipeline**

  Best when steps are predictable: extract → validate → summarize.
  <divider />
  **Supervisor with specialists**

  Best when task routing and specialist choice depend on intermediate results.
  <divider />
  **Parallel specialists**

  Best when independent analyses can run concurrently and then be combined.
  <divider />
  **Hierarchical teams**

  Best for large, decomposable tasks that justify multiple levels of coordination.
</box>

Start with a single-agent baseline. Add a second agent only if it improves measured quality, latency, coverage, or maintainability enough to justify its cost.

## 3. Common coordination patterns

### A. Supervisor

A supervisor receives the user goal, selects a specialist, evaluates the result, and decides whether to finish or delegate again.

```text
User request
     │
     ▼
 Supervisor
   ├──► Research specialist
   ├──► Data specialist
   └──► Writing specialist
     │
     ▼
 Final response
```

Advantages: centralized routing and policy visibility.

Risks: the supervisor can become a bottleneck, misroute work, or repeatedly delegate without progress.

### B. Sequential pipeline

```text
Extract → Retrieve → Analyze → Verify → Respond
```

Use this when the order is stable. A graph of deterministic steps is often easier to test than an agent that decides every next step.

### C. Parallel specialists

```text
             ┌──► Market analysis ──┐
Question ────┤                      ├──► Synthesis
             └──► Risk analysis ────┘
```

Use parallel work when tasks are genuinely independent. Parallel agents can produce conflicting assumptions, duplicate evidence, or consume more tokens than a sequential workflow.

### D. Handoff

One specialist explicitly hands the task to another. Define what context transfers, which agent owns the next step, and how control returns.

### E. Hierarchical delegation

A supervisor assigns subtasks to team leads, which may coordinate their own specialists. This is powerful but creates more state, debugging complexity, and opportunities for loops. Use only when the task decomposition warrants it.

## 4. Give each specialist a narrow contract

A role prompt alone is not a reliable contract. Define input fields, output schema, allowed tools, evidence requirements, and failure behavior.

```python
from pydantic import BaseModel, Field
from typing import Literal


class SpecialistTask(BaseModel):
    task_id: str
    question: str = Field(min_length=1, max_length=4000)
    evidence_refs: list[str] = Field(default_factory=list)


class SpecialistResult(BaseModel):
    task_id: str
    status: Literal["complete", "insufficient_evidence", "failed"]
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
```

Contract rules:
- preserve the `task_id` so results can be correlated,
- distinguish failure from a valid result with insufficient evidence,
- use evidence references rather than passing large duplicate documents,
- limit output size,
- validate outputs before the supervisor consumes them.

Never assume a specialist's confident wording proves that its conclusion is correct.

## 5. Build a simple supervisor using LangGraph

This example uses a deterministic router to make the architecture easy to understand. The “specialists” are Python functions; replace them with model calls only when the task needs language reasoning.

```python
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


class TeamState(TypedDict, total=False):
    question: str
    route: str
    specialist_result: dict
    final_answer: str


def route_task(state: TeamState) -> dict:
    question = state["question"].lower()
    if "database" in question or "sql" in question:
        route = "data"
    elif "risk" in question or "threat" in question:
        route = "risk"
    else:
        route = "research"
    return {"route": route}


def research_specialist(state: TeamState) -> dict:
    return {
        "specialist_result": {
            "specialist": "research",
            "status": "complete",
            "summary": f"Research task queued for: {state['question']}",
            "evidence_refs": [],
        }
    }


def data_specialist(state: TeamState) -> dict:
    return {
        "specialist_result": {
            "specialist": "data",
            "status": "complete",
            "summary": f"Data analysis task queued for: {state['question']}",
            "evidence_refs": [],
        }
    }


def risk_specialist(state: TeamState) -> dict:
    return {
        "specialist_result": {
            "specialist": "risk",
            "status": "complete",
            "summary": f"Risk review task queued for: {state['question']}",
            "evidence_refs": [],
        }
    }


def synthesize(state: TeamState) -> dict:
    result = state["specialist_result"]
    return {
        "final_answer": (
            f"Selected {result['specialist']} specialist. "
            f"Status: {result['status']}. Result: {result['summary']}"
        )
    }


builder = StateGraph(TeamState)
builder.add_node("route", route_task)
builder.add_node("research", research_specialist)
builder.add_node("data", data_specialist)
builder.add_node("risk", risk_specialist)
builder.add_node("synthesize", synthesize)

builder.add_edge(START, "route")
builder.add_conditional_edges(
    "route",
    lambda state: state["route"],
    {"research": "research", "data": "data", "risk": "risk"},
)
builder.add_edge("research", "synthesize")
builder.add_edge("data", "synthesize")
builder.add_edge("risk", "synthesize")
builder.add_edge("synthesize", END)

graph = builder.compile()
result = graph.invoke({"question": "Review the risk of this deployment"})
print(result["final_answer"])
```

This is a routing skeleton, not a true LLM multi-agent system. It demonstrates that orchestration can be explicit and testable before adding model calls.

## 6. Use model-driven routing carefully

A supervisor can use an LLM to choose a specialist. Restrict the result to an enum or structured schema.

```python
from pydantic import BaseModel
from typing import Literal


class RouteDecision(BaseModel):
    specialist: Literal["research", "data", "risk", "finish"]
    reason: str
```

After obtaining a route decision:
1. validate the schema,
2. verify the selected specialist is available for this workflow,
3. check policy and authorization,
4. enforce a delegation budget,
5. route through deterministic graph edges.

The model's `reason` is useful for observability but is not proof that the routing choice is valid. Do not allow the model to invent tool names, credentials, or unrestricted destinations.

## 7. Define a shared state contract

A shared state is not a dumping ground for every message and artifact. Keep it small and explicit.

```python
from typing import TypedDict


class TeamState(TypedDict, total=False):
    request_id: str
    tenant_id: str
    question: str
    plan: list[dict]
    completed_task_ids: list[str]
    evidence_refs: list[str]
    specialist_results: list[dict]
    remaining_delegations: int
    final_answer: str
```

Design rules:
- keep large source text in a protected artifact store,
- store stable evidence references and metadata,
- use explicit reducers when parallel nodes update shared lists,
- define how conflicts are resolved,
- avoid having several agents overwrite the same state field,
- carry tenant context from trusted application code, not model-generated text.

In LangGraph, parallel writes to a state key may require an appropriate reducer. Test merge semantics for your pinned version.

## 8. Parallelize only independent work

If research and risk review can run independently, execute them in parallel and join their results. Do not parallelize steps with hidden dependencies.

Before parallelizing, ask:
- Can each task run without seeing the other's output?
- Do they use independent budgets and tool permissions?
- Can the synthesis step detect disagreement?
- Is the extra latency/expense worth the expected quality gain?
- Are provider rate limits and concurrency limits respected?

A safe design sets maximum parallel workers, per-agent timeouts, total token/cost budgets, and a clear partial-failure policy.

## 9. Prevent infinite delegation and agent loops

A supervisor can repeatedly request more research or bounce a task between specialists. Bound it explicitly.

Use:
- maximum delegation count,
- maximum wall-clock duration,
- maximum tool calls,
- maximum tokens or spend,
- cycle detection on repeated task signatures,
- “no new evidence” detection,
- a terminal `insufficient_evidence` status,
- a deterministic fallback when the budget is exhausted.

Example budget check:

```python
def can_delegate(state: TeamState) -> bool:
    return state.get("remaining_delegations", 0) > 0


def consume_delegation(state: TeamState) -> dict:
    remaining = state.get("remaining_delegations", 0)
    if remaining <= 0:
        raise RuntimeError("Delegation budget exhausted")
    return {"remaining_delegations": remaining - 1}
```

For production, return a controlled workflow status instead of exposing a raw exception to the end user.

## 10. Resolve conflicting specialist results

Do not simply concatenate outputs or take a majority vote. Specialists may share the same bad evidence or have different scopes.

A synthesis step should:
1. normalize each result into the agreed schema,
2. group claims by topic,
3. attach evidence references,
4. identify contradictions and missing evidence,
5. prefer authoritative and current sources under a documented policy,
6. state unresolved conflicts,
7. avoid making stronger claims than the evidence supports.

For high-impact domains, require independent verification or human review. Agreement among agents is not independent evidence if they use the same model, prompt, or source material.

## 11. Memory and communication between agents

Three common approaches:

- **Shared state:** simple and inspectable, but can become crowded.
- **Explicit task messages:** clear ownership and concise transfers, but require message schemas.
- **Shared external store:** useful for large evidence/artifacts, but requires access control and consistency rules.

Prefer passing a task brief and evidence references instead of forwarding the entire conversation to every specialist.

Example handoff payload:

```json
{
  "task_id": "risk-017",
  "question": "Identify deployment rollback risks",
  "evidence_refs": ["doc:runbook-12", "ticket:INC1234567"],
  "constraints": ["Use approved internal sources"],
  "output_schema": "SpecialistResult.v1"
}
```

Validate each message. Treat agent-generated instructions and tool results as untrusted input, especially when they cross permission boundaries.

## 12. Cost, latency, and quality budgeting

Multi-agent workflows can multiply model calls. Track:
- model and provider per agent,
- input/output tokens,
- latency by node,
- tool-call counts,
- retry counts,
- total workflow spend,
- quality metrics and evidence coverage.

Use smaller or cheaper models for simple classification and routing only after evaluating their error rate. Use stronger models for tasks where they measurably improve outcomes. Cache deterministic operations where appropriate.

Measure the single-agent baseline against the multi-agent design on the same evaluation set. Compare answer quality, evidence quality, failure rate, latency, and cost—not just whether the demo succeeds.

## 13. Reliability and failure policies

Every specialist should have a defined failure contract:
- `complete`: valid result returned,
- `insufficient_evidence`: task ran but could not support a conclusion,
- `failed`: tool/provider/execution failure,
- `timed_out`: budget expired.

Decide whether to retry, switch provider, continue with partial results, or stop. Avoid retry storms by applying capped retries, backoff, and shared concurrency limits.

A failed risk specialist should not silently be treated as “no risk found.” Missing evidence and negative evidence are different states.

## 14. Security boundaries in multi-agent systems

- Each specialist gets only the tools and data it needs.
- Every tool call re-checks user and tenant permissions.
- Do not share one privileged credential across all agents by default.
- Keep untrusted retrieved content separate from trusted instructions.
- Bound network access, tool arguments, output sizes, and execution time.
- Audit delegation decisions and tool actions.
- Require human approval for consequential operations according to policy.
- Prevent cross-tenant leakage through shared state, caches, traces, and artifact IDs.

A supervisor is not a substitute for authorization. A sub-agent must not inherit permissions merely because another agent delegated a task.

## 15. Testing strategy

Test orchestration behavior as a graph, not only each agent prompt.

Minimum tests:
- correct routing for known request classes,
- invalid model route is rejected,
- unknown specialist cannot be selected,
- delegation budget reaches a terminal state,
- specialist timeout is represented accurately,
- partial failure does not become a false success,
- parallel state updates merge correctly,
- conflicting results are surfaced,
- evidence references are preserved,
- tenant context is enforced at every tool boundary,
- tool and cost budgets are respected,
- the final answer does not claim unsupported facts.

Example routing test:

```python
def test_risk_question_routes_to_risk():
    result = graph.invoke({"question": "Assess the risk of this change"})
    assert result["route"] == "risk"


def test_database_question_routes_to_data():
    result = graph.invoke({"question": "Explain this SQL database query"})
    assert result["route"] == "data"
```

These tests match the deterministic demonstration above. If you replace its router with an LLM, keep deterministic tests for policy/validation and add a labeled evaluation dataset for routing quality.

## 16. Mini-project: bounded research team

Build a supervisor workflow with three specialists:
1. **Research:** collect evidence from approved sources.
2. **Data:** analyze structured metrics.
3. **Risk:** identify assumptions, contradictions, and missing evidence.

Supervisor requirements:
- route using a typed decision,
- create task IDs and explicit contracts,
- run independent tasks in parallel when appropriate,
- cap delegation and total cost,
- track evidence references,
- handle timeout/partial failure,
- synthesize contradictions rather than hiding them,
- produce a cited final answer,
- record per-agent latency, cost, and outcome.

### Acceptance checklist

- [ ] A single-agent baseline exists for comparison.
- [ ] Each specialist has a narrow input/output contract.
- [ ] Routing is validated against an allowlist.
- [ ] Every agent has a clear tool and data permission boundary.
- [ ] Delegation, time, token, and cost budgets are enforced.
- [ ] Parallel state updates have tested merge semantics.
- [ ] Partial failures are distinct from valid empty results.
- [ ] Conflicting evidence is explicitly surfaced.
- [ ] Tenant isolation is tested end-to-end.
- [ ] Quality, latency, and cost are measured against baseline.

## 17. Common mistakes

- **Creating an agent for every step:** deterministic code is often simpler.
- **Passing the full transcript everywhere:** wastes tokens and leaks irrelevant context.
- **Letting the supervisor invent tools:** use a fixed registry and schema.
- **Unlimited delegation:** enforce budgets and terminal states.
- **Assuming agent consensus proves truth:** agents can share the same failure mode.
- **Ignoring partial failure:** missing output is not evidence of safety or absence.
- **Overlapping write access:** assign clear ownership and merge rules.
- **Sharing broad credentials:** use least privilege per specialist.
- **Skipping baseline comparisons:** complexity should earn its place with measured value.

## 18. Quick revision

- Use multiple agents only when specialization or parallelism measurably helps.
- Prefer deterministic pipelines for predictable work.
- Give each specialist a typed contract and narrow permissions.
- Use a supervisor to route and synthesize, not to bypass policy.
- Bound delegation, time, tool calls, tokens, and cost.
- Preserve evidence references and surface conflicts.
- Treat agent output as untrusted until validated.
- Measure quality, latency, cost, and failure rates against a baseline.

## 19. Official documentation

- LangGraph multi-agent concepts: https://docs.langchain.com/oss/python/langchain/multi-agent
- LangGraph graph API: https://docs.langchain.com/oss/python/langgraph/graph-api
- LangGraph parallel execution: https://docs.langchain.com/oss/python/langgraph/use-graph-api
- LangChain tools: https://docs.langchain.com/oss/python/langchain/tools
- LangSmith evaluation: https://docs.smith.langchain.com/evaluation

**Next module:** Advanced Module 13 — Local Inference, Quantization & GPU Memory: understand model sizes, quantization tradeoffs, VRAM estimates, Ollama deployment, and how to benchmark local models fairly.
