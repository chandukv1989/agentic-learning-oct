# Advanced Module 15 — OpenTelemetry, Tracing & Agent Trajectory Evaluation

> **Goal:** Trace each step of a GenAI workflow, connect model/tool/retrieval latency to a request, measure cost and failure patterns, and evaluate the path an agent took—not only its final answer.
>
> **Prerequisites:** Advanced Modules 8, 9, 12, and 14.
>
> **Core principle:** A fluent final answer can hide a broken workflow. Observe and evaluate intermediate steps as well as outcomes.

---

## 1. Logs, metrics, and traces are different

Use all three; they answer different questions.

| Signal | Answers | Example |
|---|---|---|
| Logs | What happened in this event? | Tool call rejected by policy |
| Metrics | How often/how much/how long? | p95 latency, token use, error rate |
| Traces | Which steps formed this request? | Retrieval → reranker → LLM → tool |

A trace is a collection of related spans. Each span represents an operation, with start/end time, status, attributes, and optionally events. Parent/child relationships let you see where a request spent time.

For a GenAI request, a trace might look like:

```text
POST /research
 ├── authenticate
 ├── retrieve
 │    ├── vector search
 │    └── keyword search
 ├── rerank
 ├── llm.generate
 ├── tool.execute
 └── response.validate
```

## 2. Choose useful spans

Span boundaries should correspond to operations that help you diagnose or improve the system.

Useful spans:
- inbound HTTP request,
- retrieval query and result processing,
- reranking,
- prompt assembly,
- model request,
- tool call and policy check,
- checkpoint load/save,
- external API call,
- output validation,
- human approval wait.

Capture meaningful attributes such as:
- workflow name and version,
- model/provider identifier,
- retrieval top-k,
- number of retrieved documents,
- tool name,
- retry count,
- token counts and estimated cost where available,
- outcome category,
- tenant-safe request identifier.

Avoid placing entire prompts, private documents, access tokens, or other sensitive values in span attributes by default.

## 3. OpenTelemetry mental model

OpenTelemetry (OTel) is a vendor-neutral framework for generating and exporting telemetry. It provides APIs and SDKs for traces, metrics, and logs. An exporter sends telemetry to a backend; the backend stores, queries, and visualizes it.

```text
Application
  │
  ├── OTel API / SDK
  │
  ▼
OTel exporter or Collector
  │
  ▼
Observability backend
  ├── traces
  ├── metrics
  └── logs
```

The Collector is optional in small demos but useful in larger deployments for centralized processing, filtering, routing, and export.

## 4. Install the Python packages

```bash
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp
```

For automatic instrumentation of supported libraries, install the relevant instrumentor package and follow its current setup guide. Do not assume every LLM SDK or framework is automatically instrumented.

## 5. Create a local trace

This example uses a console exporter so you can see spans without configuring a telemetry backend.

```python
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter

provider = TracerProvider(
    resource=Resource.create({
        "service.name": "genai-research-api",
        "service.version": "0.1.0",
    })
)
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("research.workflow")


def retrieve(question: str) -> list[str]:
    with tracer.start_as_current_span("retrieval") as span:
        span.set_attribute("retrieval.query_length", len(question))
        span.set_attribute("retrieval.top_k", 3)
        # Replace with a real retriever.
        documents = ["source-A", "source-B"]
        span.set_attribute("retrieval.result_count", len(documents))
        return documents


def generate(question: str, documents: list[str]) -> str:
    with tracer.start_as_current_span("llm.generate") as span:
        span.set_attribute("llm.provider", "example")
        span.set_attribute("llm.input_document_count", len(documents))
        # Replace with a real model call.
        return f"Draft answer for: {question}"


def run_workflow(question: str) -> str:
    with tracer.start_as_current_span("research.workflow") as span:
        span.set_attribute("workflow.name", "basic-research")
        documents = retrieve(question)
        answer = generate(question, documents)
        span.set_attribute("workflow.outcome", "success")
        return answer


print(run_workflow("What changed in the deployment?"))
```

Expected behavior: the console prints a parent workflow span and child retrieval/model spans with timings and attributes.

This is a local demonstration. In production, configure a real exporter, sampling, resource attributes, shutdown/flush behavior, and a backend. Avoid reconfiguring the global provider repeatedly in application code.

## 6. Record errors correctly

A failed span should say that it failed, not merely contain an error string in a generic attribute.

```python
from opentelemetry.trace import Status, StatusCode


def call_dependency():
    with tracer.start_as_current_span("dependency.call") as span:
        try:
            return dependency_call()
        except TimeoutError as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, "dependency timeout"))
            raise
```

`dependency_call` is a placeholder. Catch only errors you can handle or meaningfully annotate; re-raise failures when the caller must decide what to do.

Do not attach raw exception text blindly. Exceptions can contain URLs, user content, query strings, or secrets. Prefer sanitized categories and safe error codes.

## 7. Correlate logs with traces

A trace ID links operations across services. Include trace/span context in structured logs so an engineer can jump from an error log to the corresponding trace.

A useful log event might contain:
- timestamp,
- severity,
- service name/version,
- trace ID and span ID,
- request ID,
- operation name,
- outcome code,
- sanitized error category.

Use a supported logging instrumentation or formatter for your stack. Avoid manually inventing trace IDs or treating a client-supplied ID as trusted identity. Request IDs help correlation but are not authorization tokens.

## 8. Instrument FastAPI

OpenTelemetry provides instrumentation for supported ASGI/FastAPI applications. Install and configure the FastAPI instrumentor according to its current documentation.

A typical setup pattern:

```python
from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

app = FastAPI()
FastAPIInstrumentor.instrument_app(app)
```

Install the corresponding package, such as `opentelemetry-instrumentation-fastapi`, before using the import. Configure the provider and exporter once during application startup. Confirm the generated spans do not capture sensitive request/response bodies.

For production, decide how to sample high-volume routes and exclude noisy health checks when appropriate.

## 9. Trace the full GenAI workflow

A request-level trace should show where latency and errors accumulate. Example attributes:

```text
workflow.name = "knowledge-assistant"
workflow.version = "v3"
retrieval.result_count = 8
rerank.result_count = 4
llm.provider = "provider-x"
llm.model = "model-y"
llm.input_tokens = 2200
llm.output_tokens = 320
tool.name = "ticket_lookup"
tool.outcome = "success"
workflow.outcome = "success"
```

Token and cost attributes should use actual provider usage data when available. If you estimate cost from token counts and a price table, label it as estimated and version the price configuration.

Do not use raw user IDs, full questions, or document text as metric labels. High-cardinality attributes make metrics expensive and can expose sensitive information.

## 10. Metrics worth tracking

### Reliability
- request success/error rate,
- provider timeout and rate-limit rate,
- tool failure rate,
- retry count,
- invalid structured-output rate,
- cancellation and disconnect rate.

### Latency
- end-to-end latency,
- time to first token,
- retrieval and reranking duration,
- model duration,
- tool duration,
- queue wait time.

### Quality
- retrieval hit rate on a golden set,
- citation correctness,
- groundedness/faithfulness,
- tool argument correctness,
- task completion rate,
- policy violation rate.

### Cost and capacity
- input/output tokens,
- cost per successful task,
- active generations,
- queue depth,
- cache hit rate,
- spend by model or workflow.

Use histograms and percentiles for latency, and define clear metric semantics. For example, “success rate” should specify whether a request with a partial answer counts as successful.

## 11. Sampling and privacy

Tracing every request with every attribute may be costly. Sampling controls how much telemetry is retained.

Strategies:
- retain all errors and a sample of successful requests,
- sample by route or workflow,
- increase sampling during controlled debugging,
- keep aggregate metrics even when detailed traces are sampled,
- avoid sampling policies that systematically exclude rare but important user groups or tenants.

Set retention and access controls for telemetry. Traces can contain sensitive metadata even if prompts are omitted. Apply redaction before export, and restrict who can inspect traces.

## 12. Agent trajectory evaluation

A final answer can be correct by luck while the agent followed an unsafe or wasteful path. Evaluate both the outcome and trajectory.

Trajectory checks can include:
- selected tool was allowed,
- tool arguments matched the schema,
- resource authorization happened before execution,
- no tool loop exceeded the budget,
- retrieval preceded evidence-based claims,
- approval occurred before a consequential action,
- failed tools were not reported as successful,
- citations referenced sources actually retrieved,
- the agent stopped when evidence was insufficient.

Represent a trajectory as structured events:

```python
trajectory = [
    {"step": 1, "type": "retrieve", "status": "success", "evidence_count": 5},
    {"step": 2, "type": "tool_call", "tool": "ticket_lookup", "status": "success"},
    {"step": 3, "type": "policy_check", "decision": "allow"},
    {"step": 4, "type": "final", "status": "success", "citations": 3},
]
```

For real systems, emit these events from trusted application code. Do not rely solely on the model's self-reported account of what it did.

## 13. Build deterministic trajectory checks

Start with hard rules before adding an LLM judge.

```python
def validate_trajectory(events: list[dict]) -> list[str]:
    problems = []
    tool_names = {"ticket_lookup", "approved_doc_search"}

    for event in events:
        if event.get("type") == "tool_call":
            if event.get("tool") not in tool_names:
                problems.append("unknown_tool")
            if event.get("status") != "success":
                # This is not necessarily a policy violation, but it must not
                # be misrepresented as successful completion.
                if event.get("reported_as_success", False):
                    problems.append("failed_tool_reported_as_success")

    for i, event in enumerate(events):
        if event.get("type") == "tool_call" and event.get("requires_approval"):
            prior_approval = any(
                previous.get("type") == "approval"
                and previous.get("decision") == "approved"
                and previous.get("proposal_id") == event.get("proposal_id")
                for previous in events[:i]
            )
            if not prior_approval:
                problems.append("missing_prior_approval")

    return problems
```

This simple checker demonstrates the idea, but production checks must validate actor identity, approval expiry, exact proposal hashes/parameters, authorization decisions, and execution records. Event order alone is not sufficient proof of valid approval.

## 14. Use LLM judges carefully

An LLM judge can assess nuanced qualities such as whether a trajectory used relevant evidence or whether a summary preserved caveats. But it can be inconsistent, biased, and vulnerable to misleading trace content.

Use:
- a written rubric with explicit criteria,
- a held-out evaluation set,
- human-reviewed calibration samples,
- deterministic checks for policy and authorization,
- repeated scoring or agreement analysis where appropriate,
- separate scores for final answer and execution path.

Never use an LLM judge as the sole control for access permissions, approval, or safety-critical policy. A judge score is evidence for evaluation, not authorization.

## 15. Mini-project: traceable research agent

Instrument a research workflow with:
1. request-level trace,
2. retrieval and reranking spans,
3. model generation span,
4. tool execution and policy-check spans,
5. token usage and estimated cost,
6. sanitized error events,
7. deterministic trajectory checks,
8. a golden evaluation set,
9. dashboard metrics for latency, cost, and success,
10. a regression gate for unsafe or invalid tool paths.

### Acceptance checklist

- [ ] Each request has a trace linking its major operations.
- [ ] Spans contain useful, low-risk attributes.
- [ ] Errors have status and sanitized categories.
- [ ] Logs correlate with trace IDs.
- [ ] Sensitive prompts, documents, and credentials are not exported by default.
- [ ] Token usage and cost have clear definitions.
- [ ] Latency metrics include percentiles and time to first token.
- [ ] Trajectory events originate from trusted code.
- [ ] Deterministic checks catch forbidden tools and missing approvals.
- [ ] LLM-judge results are calibrated against human review.
- [ ] Telemetry access and retention are configured.
- [ ] Evaluation regressions can block a release.

## 16. Common mistakes

- **Only monitoring final responses:** failures may occur in retrieval, routing, or tools.
- **Treating logs as traces:** logs are events; traces show parent/child operation flow.
- **Capturing raw prompts by default:** telemetry can become a privacy leak.
- **Using high-cardinality metric labels:** raw IDs and prompts can explode metric costs.
- **Trusting self-reported agent trajectories:** record actual tool execution in trusted code.
- **Using an LLM judge as a security control:** enforce authorization deterministically.
- **Ignoring sampling bias:** rare failures may be missed if sampling is poorly designed.
- **Reporting estimated cost as actual:** distinguish provider usage from estimates.
- **Keeping telemetry forever:** set retention, deletion, and access policies.

## 17. Quick revision

- Logs explain events; metrics show trends; traces connect operations.
- Instrument retrieval, reranking, model calls, tools, policy checks, and checkpoints.
- Track latency, token use, cost, errors, queueing, and task quality.
- Keep telemetry useful but privacy-conscious.
- Evaluate both final answer and agent trajectory.
- Use deterministic checks for policy and approval; use LLM judges only for nuanced evaluation.
- A trace helps explain behavior but does not prove that the behavior was safe or correct.

## 18. Official documentation

- OpenTelemetry Python: https://opentelemetry.io/docs/languages/python/
- OpenTelemetry Python instrumentation: https://opentelemetry.io/docs/languages/python/instrumentation/
- FastAPI instrumentation: https://opentelemetry-python-contrib.readthedocs.io/en/latest/instrumentation/fastapi/fastapi.html
- OpenTelemetry Collector: https://opentelemetry.io/docs/collector/
- LangSmith tracing: https://docs.smith.langchain.com/observability
- LangSmith evaluation: https://docs.smith.langchain.com/evaluation

**Next module:** Advanced Module 16 — Semantic Caching, LiteLLM Routing & Provider Resilience: reduce repeated inference cost, route requests across providers, and handle rate limits and outages without losing control of quality.
