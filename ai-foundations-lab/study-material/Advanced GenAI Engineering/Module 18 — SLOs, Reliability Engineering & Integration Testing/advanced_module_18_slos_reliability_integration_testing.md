# Advanced Module 18 — SLOs, Reliability Engineering & Integration Testing

> **Goal:** Define measurable service objectives for a GenAI system, reason about error budgets, design graceful degradation, and test the complete workflow across model providers, retrieval, tools, persistence, and APIs.
>
> **Prerequisites:** Advanced Modules 8, 14, 15, 16, and 17.
>
> **Core principle:** “It worked once” is not a reliability strategy. Define what good service means, measure it, and test the failure paths deliberately.

---

## 1. Reliability in GenAI systems

Traditional APIs often have relatively predictable behavior. GenAI applications add variable generation time, non-deterministic outputs, external provider dependencies, retrieval quality, tool execution, and model-specific limits.

Reliability therefore has several dimensions:
- **Availability:** can a user reach the service?
- **Latency:** does it respond within a useful time?
- **Correctness:** does the result satisfy the task?
- **Grounding:** are claims supported by the evidence?
- **Safety and policy compliance:** does it avoid unauthorized actions and data exposure?
- **Recoverability:** can it resume or degrade safely after failures?
- **Cost control:** does usage remain within a sustainable budget?

A successful HTTP response does not necessarily mean the AI task succeeded. Track technical and task-level outcomes separately.

## 2. SLIs, SLOs, and SLAs

- **SLI (Service Level Indicator):** a measured property, such as successful requests or p95 latency.
- **SLO (Service Level Objective):** a target for an SLI over a defined window.
- **SLA (Service Level Agreement):** a commitment to customers, often with explicit remedies or consequences.

Example:

| SLI | Example SLO | Measurement notes |
|---|---|---|
| API availability | 99.9% over 30 days | Define which responses count as eligible |
| Interactive latency | p95 under 5 seconds | Define start/end and route class |
| Successful completion | 98% of eligible tasks | Include task-level failure criteria |
| Citation validity | 99% on evaluation set | Use a fixed test protocol |
| Unauthorized disclosure | Zero known events | Monitor and test; never treat as guaranteed |
| Cost per task | Within budget | Define average and tail limits |

These are illustrative values, not universal recommendations. Set targets from user needs, current baselines, provider contracts, and the cost of failure.

## 3. Define a meaningful request outcome

Avoid a single ambiguous “success” metric. A request can return HTTP 200 while producing a hallucinated answer or an incomplete stream.

Consider recording separate outcomes:

```json
{
  "http_status": 200,
  "workflow_status": "completed",
  "answer_status": "insufficient_evidence",
  "policy_status": "allowed",
  "citation_status": "valid",
  "provider_status": "success"
}
```

Use enumerated values and versioned schemas in real systems. Distinguish:
- technical success,
- task completion,
- valid abstention,
- policy denial,
- partial result,
- provider failure,
- timeout,
- invalid output.

A safe refusal or evidence-based abstention may be a correct task outcome, not a service failure.

## 4. Design SLIs with clear denominators

A metric is only useful when its definition is precise.

For example, availability could be:

\[
\text{Availability} =
\frac{\text{eligible successful requests}}
{\text{eligible total requests}}
\]

Document what is excluded, such as client authentication failures or invalid requests. Avoid excluding server errors merely because they are inconvenient.

For latency, define:
- start event (e.g., server accepts request),
- end event (e.g., final response event is delivered),
- route and workload class,
- timeout/cancellation handling,
- whether queue time is included.

For streaming systems, measure both time to first token and full completion time.

## 5. Percentiles and tail latency

Average latency can hide a poor user experience. If most requests take two seconds but a small fraction take 40 seconds, the average may not communicate the problem well.

Track:
- p50 for typical requests,
- p95 for slow requests,
- p99 for the tail,
- time to first token for streaming,
- queue wait and provider time separately.

Break down metrics by low-cardinality dimensions such as route, model family, region, and outcome. Avoid using raw prompts, user IDs, or request IDs as metric labels.

## 6. Error budgets

An error budget is the amount of unreliability allowed by an SLO over its measurement window.

If an illustrative SLO is 99.9% availability, the budget is 0.1% of eligible requests or time, depending on the chosen SLI. Do not mix request-based and time-based budgets.

Error budgets help answer:
- Is the service becoming less reliable?
- Should a release be paused?
- Should the team prioritize reliability work over new features?
- Is a provider dependency consuming too much of the budget?

Define a policy before incidents occur. For example, if the budget is burning unusually fast, pause risky releases and prioritize remediation.

## 7. Burn rate and alerting

An alert based only on a single error spike can be noisy. Burn rate measures how quickly the system is consuming its error budget relative to the target.

Use multiple alert windows:
- a fast window for severe incidents,
- a slower window for sustained degradation,
- a separate threshold for critical security or data-integrity events.

Do not alert on every model variation. Alert on actionable symptoms, such as elevated failure rate, latency SLO breach, provider outage, rising queue depth, or suspected cross-tenant leakage.

Security incidents and unauthorized data access should have dedicated immediate escalation paths, independent of availability error budgets.

## 8. Map the dependency chain

A GenAI request may depend on:

```text
Client
  │
  ▼
API / Authentication
  │
  ▼
Queue / Concurrency gate
  │
  ├──► Vector store
  ├──► Keyword search
  ├──► Reranker
  ├──► Model provider
  ├──► Tools / internal APIs
  └──► Checkpoint or cache store
  │
  ▼
Validation / Citation checks
  │
  ▼
Response
```

For every dependency, define:
- timeout,
- retry policy,
- fallback behavior,
- health signal,
- capacity limit,
- error classification,
- owner and escalation route.

A dependency's failure should not automatically become a misleading success in the final response.

## 9. Graceful degradation

Degradation means delivering a reduced but honest service when a dependency is unavailable.

Examples:
- if semantic cache is unavailable, bypass it if capacity allows;
- if a reranker is down, use a tested baseline retrieval path;
- if the model provider is down, use an eligible fallback or return a controlled unavailable response;
- if retrieval is down, do not fabricate a grounded answer;
- if a required authorization service is unavailable, fail closed for protected data;
- if checkpoint storage is unavailable, avoid claiming that progress was durably saved.

Fallbacks must preserve privacy, policy, output contract, and task-quality requirements. “Any model is better than an error” is not a safe universal policy.

## 10. Retries, deadlines, and circuit breakers

Retries should be bounded and reserved for transient failures. Use a total request deadline so nested retries do not keep work alive indefinitely.

A practical request budget can be allocated among:
- queue wait,
- retrieval,
- reranking,
- model call,
- tool calls,
- validation and response.

Ensure the sum fits within the end-to-end deadline. Apply jittered backoff, respect provider retry guidance, and avoid retrying invalid inputs or authentication failures.

Use circuit breakers to stop repeatedly calling an unhealthy dependency. Combine them with a documented fallback or fail-fast behavior.

For writes, remember that a timeout does not prove the action failed. Use idempotency and reconciliation.

## 11. Define workload-specific SLOs

Different workloads need different targets.

| Workload | Useful indicators |
|---|---|
| Interactive chat | TTFT, full latency, completion rate |
| RAG Q&A | retrieval recall, citation validity, groundedness |
| Batch summarization | throughput, completion within deadline, failure rate |
| Tool-using agent | successful task rate, tool correctness, policy compliance |
| Background research | completion time, resumability, cost per task |
| Critical write workflow | authorization correctness, idempotency, audit completeness |

Do not combine all workloads into one average. A slow batch job can distort interactive latency, and a high-volume low-risk route can hide failure in a critical workflow.

## 12. Integration testing strategy

Unit tests verify individual functions. Integration tests verify that components work together with realistic boundaries.

Useful test layers:
1. unit tests for policy, schemas, and transformations,
2. component tests for retriever/model/tool adapters,
3. API integration tests with dependency fakes,
4. database and checkpointer integration tests,
5. provider contract tests,
6. end-to-end tests with a controlled evaluation set,
7. load and soak tests,
8. chaos/fault-injection tests in a controlled environment.

Use deterministic fakes for most CI runs. Reserve live provider tests for a small, explicitly configured suite because they can cost money and fail due to external service variability.

## 13. Test the whole RAG path

A RAG integration test should cover:
- document ingestion and metadata,
- chunk IDs and source provenance,
- tenant and ACL filters,
- retrieval ranking,
- reranking and context packing,
- prompt assembly,
- model response validation,
- citation/source validation,
- safe abstention when evidence is missing.

Keep a small golden dataset with expected source IDs and acceptable answers. Test retrieval quality separately from answer generation so failures are diagnosable.

Do not make tests brittle by requiring a hosted model to generate identical prose. Prefer schema checks, source IDs, required claims, forbidden claims, and rubric-based evaluation.

## 14. Fault injection and recovery tests

Simulate failures deliberately:
- provider timeout,
- provider rate limit,
- malformed structured output,
- empty retrieval,
- vector store outage,
- cache outage,
- checkpoint write failure,
- tool timeout after remote execution may have succeeded,
- client disconnect during streaming,
- process restart during a durable job,
- authorization service unavailable,
- ACL changes between retrieval and citation response.

For each fault, assert:
- expected terminal status,
- bounded latency and retry count,
- no unauthorized disclosure,
- no false success,
- no duplicate side effect,
- useful sanitized telemetry,
- recoverability where supported.

Run fault injection in a controlled environment. Avoid disrupting production systems without a reviewed plan.

## 15. Contract tests for model providers

Provider APIs and model behavior can change. Maintain tests for:
- authentication and configuration,
- response schema,
- streaming event shape,
- tool-call argument structure,
- usage metadata,
- timeout behavior,
- error classification,
- structured-output adherence.

Keep provider-specific code behind a small adapter interface. A fallback provider should pass the same contract tests for the capabilities your workload needs.

## 16. Release gates and regression budgets

Before release, run a repeatable suite that checks:
- build and static checks,
- unit and integration tests,
- security/tenant-isolation tests,
- retrieval-quality thresholds,
- citation correctness,
- trajectory policy checks,
- latency and cost budgets,
- migration and recovery behavior.

A release gate should fail on critical regressions even if the demo appears to work. Keep the test dataset and scoring rubric versioned. When thresholds change, document why and require review.

## 17. Mini-project: reliability certification suite

Build a small certification suite for a RAG/agent API.

Required pieces:
1. define SLOs and precise SLIs,
2. record per-stage latency and outcome,
3. create a deterministic fake provider,
4. create a golden retrieval dataset,
5. test tenant isolation and citations,
6. inject provider and storage failures,
7. test retry/deadline behavior,
8. test idempotent write recovery,
9. produce a machine-readable test report,
10. block release on critical policy or quality failures.

### Acceptance checklist

- [ ] SLI definitions have explicit denominators and time windows.
- [ ] Task success is separate from HTTP success.
- [ ] p50/p95/p99 and TTFT are tracked where relevant.
- [ ] Error-budget and burn-rate policies are documented.
- [ ] Every dependency has a timeout and failure policy.
- [ ] Fallbacks preserve authorization and output contracts.
- [ ] Golden-set retrieval and citation tests exist.
- [ ] Tenant-isolation and ACL-revocation tests pass.
- [ ] Provider failures and partial streaming are tested.
- [ ] Checkpoint and job recovery are tested.
- [ ] Write retries cannot duplicate consequential actions.
- [ ] Critical regressions block release.
- [ ] Telemetry is actionable and avoids sensitive data exposure.

## 18. Common mistakes

- **Treating HTTP 200 as task success:** measure answer and policy outcomes separately.
- **Using only averages:** tail latency matters.
- **Setting SLOs without a baseline:** targets should reflect user needs and actual capacity.
- **Excluding inconvenient failures:** define denominators before incidents.
- **Retrying everything:** retries can amplify overload.
- **Failing open when authorization is unavailable:** protected data should fail closed.
- **Using live providers for every test:** deterministic CI is faster and more reliable.
- **Testing only the happy path:** partial failures are normal in distributed systems.
- **Using exact prose as a brittle test:** test behavior, evidence, schema, and policy.
- **Ignoring cost:** a reliable service can still be financially unsustainable.

## 19. Quick revision

- Define measurable SLIs before setting SLOs.
- Keep technical availability separate from task quality and policy correctness.
- Track percentiles and per-stage latency.
- Use error budgets to make reliability tradeoffs explicit.
- Every dependency needs timeouts, retry limits, and a failure policy.
- Degrade honestly; never fabricate evidence when retrieval fails.
- Test full workflows with deterministic fakes and controlled fault injection.
- Use release gates for security, quality, reliability, and cost regressions.

## 20. Official documentation

- Google SRE workbook: https://sre.google/workbook/table-of-contents/
- Google SRE book: https://sre.google/sre-book/table-of-contents/
- FastAPI testing: https://fastapi.tiangolo.com/tutorial/testing/
- pytest: https://docs.pytest.org/en/stable/
- OpenTelemetry: https://opentelemetry.io/docs/
- LangSmith evaluation: https://docs.smith.langchain.com/evaluation
- PostgreSQL reliability and monitoring docs: https://www.postgresql.org/docs/current/monitoring.html

**Next module:** Advanced Module 19 — Docker, Load Testing & Production Operations: containerize the application, test real concurrency, size resources, and prepare repeatable operational runbooks.
