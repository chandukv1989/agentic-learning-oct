# Advanced Module 14 — Async FastAPI, Streaming, Queues & Backpressure

> **Goal:** Build responsive GenAI APIs that handle concurrent requests, stream partial output, enforce timeouts, and protect application/provider capacity under load.
>
> **Prerequisites:** FastAPI basics, Python async/await, and Modules 7, 8, and 13.
>
> **Core principle:** Async improves how a service waits; it does not make a slow model faster or create unlimited provider capacity.

---

## 1. Why concurrency matters in GenAI APIs

A request can spend time waiting on:
- an LLM provider,
- a local model server,
- a vector database,
- a search service,
- a document parser,
- an external tool.

If the application blocks its event loop while waiting, unrelated requests may stall. Async I/O helps the server serve other work while an awaited operation is pending.

But concurrency still consumes resources: provider quotas, open connections, memory, CPU, GPU capacity, database connections, and queue slots. An unbounded number of async tasks can overload the system just as surely as synchronous code.

## 2. Sync versus async

```python
# Synchronous: blocks the current thread while waiting.
def answer_sync(question: str) -> str:
    return blocking_llm_call(question)


# Asynchronous: yields control while awaiting I/O.
async def answer_async(question: str) -> str:
    return await async_llm_call(question)
```

Use async clients for network I/O where supported. Calling a blocking SDK directly inside `async def` still blocks the event loop.

If a library is synchronous-only, options include:
- run the operation in a worker thread,
- use a framework-supported threadpool helper,
- isolate CPU-heavy work in a process or worker service.

Do not use `asyncio.to_thread` as a universal solution for GPU inference or heavy CPU computation; measure and choose an appropriate execution model.

## 3. Minimal async FastAPI endpoint

Install the basics:

```bash
pip install fastapi uvicorn httpx
```

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import httpx

app = FastAPI()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class AskResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": "replace-with-your-model-tag",
                    "messages": [{"role": "user", "content": request.question}],
                    "stream": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
            return AskResponse(answer=payload["message"]["content"])
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Model request timed out")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Model service unavailable")
```

Run locally:

```bash
uvicorn app:app --reload
```

For production, reuse a long-lived `httpx.AsyncClient` through FastAPI lifespan management instead of creating a new client for every request. Also validate provider response schemas, add authentication and quotas, and avoid returning sensitive internal errors.

## 4. Manage client lifecycle

Creating a new HTTP client for each request can waste connection setup and prevent effective connection pooling. A simplified lifespan pattern:

```python
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Request


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=5.0),
        limits=httpx.Limits(
            max_connections=100,
            max_keepalive_connections=20,
        ),
    )
    try:
        yield
    finally:
        await app.state.http.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/example")
async def example(request: Request):
    response = await request.app.state.http.get("https://example.com")
    response.raise_for_status()
    return {"status_code": response.status_code}
```

Choose connection limits based on downstream capacity and worker count. A per-process pool limit is multiplied by the number of worker processes.

## 5. Streaming: first token versus complete response

Streaming sends chunks as they are generated. It can reduce perceived latency, but introduces more lifecycle states: the client may disconnect, the provider may fail mid-stream, or the stream may be cancelled.

A robust streaming endpoint should:
- propagate cancellation where possible,
- close upstream connections,
- handle disconnects and provider errors,
- emit a clear terminal event,
- avoid treating partial text as a completed answer,
- set limits on generation duration and output length.

## 6. Stream from Ollama through FastAPI

The following example forwards Ollama's newline-delimited JSON stream as Server-Sent Events (SSE). It is a learning baseline; production deployments need authentication, concurrency controls, and careful cancellation/error handling.

```python
import json
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

app = FastAPI()


class StreamRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.post("/stream")
async def stream_answer(body: StreamRequest, request: Request):
    async def events():
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(180.0, connect=5.0)
            ) as client:
                async with client.stream(
                    "POST",
                    "http://localhost:11434/api/chat",
                    json={
                        "model": "replace-with-your-model-tag",
                        "messages": [{"role": "user", "content": body.question}],
                        "stream": True,
                    },
                ) as upstream:
                    upstream.raise_for_status()

                    async for line in upstream.aiter_lines():
                        if await request.is_disconnected():
                            return
                        if not line:
                            continue

                        chunk = json.loads(line)
                        text = chunk.get("message", {}).get("content", "")
                        if text:
                            yield "data: " + json.dumps(
                                {"type": "token", "text": text}
                            ) + "\n\n"

                        if chunk.get("done"):
                            yield "data: " + json.dumps({"type": "done"}) + "\n\n"
                            return

            yield "data: " + json.dumps(
                {"type": "error", "message": "Model stream ended unexpectedly"}
            ) + "\n\n"
        except Exception:
            # Do not expose provider details or stack traces to clients.
            yield "data: " + json.dumps(
                {"type": "error", "message": "Generation failed"}
            ) + "\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
```

Notes:
- SSE uses `data: ...` followed by a blank line.
- This example creates a client per stream for clarity; production code should use a lifecycle-managed client and ensure the upstream response closes on cancellation.
- `request.is_disconnected()` checks client disconnection, but cancellation behavior should be tested with your ASGI server and proxy.
- A stream may already have started when a provider error occurs. In that case, send a terminal error event instead of attempting to change the HTTP status.
- Use a documented event schema so clients can distinguish token, done, and error events.

## 7. Bound concurrency with a semaphore

If your provider or local model supports only a limited number of active generations, put a bound around the expensive operation.

```python
import asyncio
from fastapi import HTTPException

generation_slots = asyncio.Semaphore(8)


async def generate_with_limit(question: str) -> str:
    try:
        await asyncio.wait_for(generation_slots.acquire(), timeout=2.0)
    except TimeoutError:
        raise HTTPException(status_code=429, detail="Generation capacity is busy")

    try:
        return await call_model_async(question)
    finally:
        generation_slots.release()
```

Important:
- `call_model_async` is a placeholder for your actual async client.
- This semaphore is per process. Four worker processes with eight slots each may permit up to 32 concurrent generations.
- A semaphore limits active work but does not provide a durable queue, fairness, or cross-instance coordination.
- Ensure cancellation releases capacity; the `finally` block is important.

## 8. Timeouts, cancellation, and deadlines

Use layered timeouts:
- connection timeout,
- read/idle timeout,
- total request deadline,
- queue-wait deadline,
- tool-specific timeout.

A request deadline should cover the entire workflow, not just the final model call. If the caller's deadline expires, cancel work that is safe to cancel. For writes with uncertain completion, use the reconciliation strategy from Module 11 rather than blindly retrying.

Python's `asyncio.wait_for` cancels the awaited task on timeout, but cancellation is cooperative. A client library or remote provider may still be processing work. Confirm cancellation semantics for your provider.

## 9. Backpressure: make overload visible

Backpressure means slowing, rejecting, or buffering new work when downstream capacity is constrained.

Useful controls:
- bounded active concurrency,
- bounded queue length,
- queue-wait timeout,
- request-size limits,
- per-user and per-tenant quotas,
- rate limits,
- load shedding,
- circuit breakers for unhealthy providers.

Do not create an unbounded in-memory list of waiting prompts. It can exhaust RAM and create huge latency spikes.

A clear overload response is often better than accepting work that will time out later. Use `429 Too Many Requests` for client/tenant rate limits and `503 Service Unavailable` for temporary service capacity problems, with retry guidance where appropriate.

## 10. When to use a job queue

Use an external durable queue for work that:
- takes minutes rather than seconds,
- must survive API process restarts,
- needs retries and dead-letter handling,
- should run independently of the client's connection,
- requires explicit progress tracking.

Common architecture:

```text
Client ──► FastAPI ──► Job record + queue ──► Worker ──► LLM/tools
   │            │                                  │
   │            └── returns job_id                 └── stores progress/result
   │
   └──► polls status or subscribes to events
```

The API should return a job identifier and status. Workers need idempotency, retry limits, visibility timeouts or leases, dead-letter handling, and durable result storage. The queue is not a replacement for authorization; check access on status and result endpoints too.

## 11. Rate limiting and provider quotas

Provider quotas can be based on requests per minute, tokens per minute, concurrent requests, or daily usage. A system that controls request count but ignores token volume can still exceed quotas.

Track:
- requests and tokens per tenant,
- model/provider limits,
- concurrency,
- retry rate,
- `429` responses,
- estimated and actual cost.

Use exponential backoff with jitter for retryable rate limits, but cap retries and honor `Retry-After` when supplied. Do not retry non-retryable validation/authentication errors. Retries increase load, so coordinate them with a circuit breaker and global budget.

## 12. Async pitfalls

### Calling synchronous work inside `async def`

```python
@app.get("/bad")
async def bad():
    return blocking_model_sdk_call()  # Blocks the event loop.
```

Use an async client or an appropriate worker execution strategy.

### Unbounded task creation

```python
# Risky for a large/unbounded collection:
tasks = [asyncio.create_task(process(item)) for item in millions_of_items]
```

Use bounded worker pools, semaphores, or a queue.

### Swallowing cancellation

Do not catch every exception and continue indefinitely. Handle expected provider failures and allow cancellation to propagate where appropriate.

### Sharing mutable request state

Do not put per-user conversation state in a mutable global variable. Use explicit request/session identifiers and protected storage.

### Assuming multiple workers share memory

A Python semaphore, cache, or in-memory session store is local to a process. Use a shared service or distributed coordination when limits must apply across instances.

## 13. Observability for concurrent requests

Attach a request ID and trace ID to each request and propagate them to model calls, retrieval, and tool executions.

Track:
- request rate,
- active generations,
- queue depth and queue wait,
- time to first token,
- end-to-end latency,
- tokens per second,
- timeouts and cancellations,
- provider errors and retries,
- token usage and cost,
- client disconnects,
- event-loop lag.

Use histograms and percentiles, not only averages. Avoid putting prompts or sensitive outputs into metrics labels; high-cardinality labels can also overwhelm monitoring systems.

## 14. Testing strategy

Test the service under realistic concurrency and failure conditions.

Minimum cases:
- two simultaneous requests both complete,
- concurrency never exceeds the configured bound,
- queue wait times out predictably,
- provider timeout maps to a controlled error,
- upstream error after streaming begins emits a terminal error event,
- client disconnect closes upstream resources,
- cancellation releases semaphore capacity,
- rate limits apply per user/tenant,
- large requests are rejected before expensive work,
- one worker's local limit is not mistaken for a global limit,
- long-running jobs survive API restarts when using durable queues.

A lightweight concurrency test can use an async fake rather than a live model:

```python
import asyncio


async def concurrency_demo():
    active = 0
    maximum_active = 0
    semaphore = asyncio.Semaphore(3)

    async def work():
        nonlocal active, maximum_active
        async with semaphore:
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.05)
            active -= 1

    await asyncio.gather(*(work() for _ in range(20)))
    assert maximum_active <= 3
    print("Maximum active tasks:", maximum_active)


asyncio.run(concurrency_demo())
```

Expected result: `Maximum active tasks: 3` or less.

## 15. Mini-project: streaming GenAI gateway

Build a FastAPI gateway that:
1. accepts a validated question,
2. authenticates the caller,
3. enforces request and tenant limits,
4. acquires a bounded generation slot,
5. streams model output through SSE,
6. emits a terminal success or error event,
7. closes upstream resources on cancellation,
8. records latency, tokens, and provider errors,
9. rejects overload instead of queuing unlimited work,
10. routes long jobs to a durable worker queue.

### Acceptance checklist

- [ ] Async network clients are used for async endpoints.
- [ ] HTTP clients are reused through application lifespan where appropriate.
- [ ] Connection and request deadlines are configured.
- [ ] Active generations and queue size are bounded.
- [ ] Cancellation releases resources.
- [ ] SSE event types and terminal behavior are documented.
- [ ] Client and tenant quotas are enforced.
- [ ] Provider retry behavior is bounded and observable.
- [ ] Long-running work uses durable job tracking.
- [ ] Logs/metrics avoid leaking private prompts or secrets.
- [ ] Concurrent and failure tests pass.

## 16. Common mistakes

- **Assuming async means faster model generation:** it primarily improves I/O concurrency.
- **Blocking the event loop:** a synchronous SDK inside `async def` can stall all requests.
- **Unbounded concurrency:** can overwhelm providers and exhaust RAM.
- **Per-process limit mistaken for global limit:** multiply by worker/replica count.
- **No queue deadline:** users wait indefinitely for work that cannot start.
- **Ignoring stream cancellation:** upstream inference can continue after the client disconnects.
- **Retry storms:** repeated retries can worsen overload.
- **Returning raw exceptions:** leaks internals and complicates clients.
- **Using memory queues for durable jobs:** process restarts can lose work.
- **Measuring only average latency:** tail latency reveals overload.

## 17. Quick revision

- Async allows a service to handle other I/O while awaiting network operations.
- Streaming improves perceived latency but requires cancellation and terminal-event handling.
- Bound active work and queue length.
- Use layered timeouts and explicit overload responses.
- Use durable queues for long-running jobs.
- Provider retries must be bounded, jittered, and quota-aware.
- Track queue wait, TTFT, latency percentiles, token use, errors, and cancellation.
- Test concurrency and failure behavior with fakes before load-testing live providers.

## 18. Official documentation

- FastAPI async: https://fastapi.tiangolo.com/async/
- FastAPI lifespan: https://fastapi.tiangolo.com/advanced/events/
- Starlette responses and streaming: https://www.starlette.io/responses/
- HTTPX async support: https://www.python-httpx.org/async/
- Python asyncio tasks and timeouts: https://docs.python.org/3/library/asyncio-task.html
- Ollama API: https://docs.ollama.com/api

**Next module:** Advanced Module 15 — OpenTelemetry, Tracing & Agent Trajectory Evaluation: trace every node and tool call, measure where latency and cost accumulate, and evaluate whether agents follow the right path—not just whether their final answer looks plausible.
