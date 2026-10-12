# Advanced Module 19 — Docker, Load Testing & Production Operations

> **Goal:** Package a GenAI application reproducibly, test it under realistic concurrency, understand resource limits, and operate it with repeatable deployment and incident procedures.
>
> **Prerequisites:** Advanced Modules 14, 15, 16, and 18.
>
> **Core principle:** A container that starts is not necessarily a production-ready service. Reproducibility, capacity, observability, safe shutdown, and recovery all need to be tested.

---

## 1. What this module covers

You will build a small FastAPI service and prepare it for deployment. The same techniques apply to RAG and agent applications, but the production workload must also account for model latency, retrieval dependencies, token usage, tool calls, and per-tenant limits.

By the end, you should be able to:
- build a small and repeatable Docker image;
- run the service with explicit configuration and health checks;
- distinguish readiness from liveness;
- load-test latency, throughput, errors, and concurrency;
- recognize bottlenecks and overload behavior;
- set CPU, memory, and worker limits based on measurements;
- plan safe deployments, rollback, and incident response.

## 2. Container fundamentals

A container image packages an application, its runtime, and required dependencies. A running container is an instance of that image.

Important concepts:
- **Image:** immutable build artifact, identified by a tag and preferably a digest.
- **Container:** running process created from an image.
- **Layer:** cached build step; order affects build efficiency.
- **Volume:** persistent or externally managed data mount.
- **Network:** controlled communication between services.
- **Registry:** place where images are stored and distributed.

Do not put secrets inside an image. Anything copied into a build layer may remain in the image history even if removed in a later layer. Inject secrets at runtime using your platform's secret manager.

## 3. Minimal FastAPI application

Create `app/main.py`:

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="GenAI Service")

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

class AskResponse(BaseModel):
    answer: str
    mode: str

@app.get("/health/live")
async def liveness():
    # Indicates that the process/event loop can respond.
    return {"status": "alive"}

@app.get("/health/ready")
async def readiness():
    # Replace with real dependency checks if required.
    # Do not expose credentials or internal connection details.
    return {"status": "ready"}

@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    # Replace this deterministic stub with your RAG/model pipeline.
    return AskResponse(
        answer=f"Received: {request.question}",
        mode="demo",
    )
```

Install dependencies in `requirements.txt`:

```text
fastapi
uvicorn[standard]
```

For a real project, pin and lock dependencies using your preferred dependency manager. The unpinned list above is for a minimal demonstration, not a reproducible production lockfile.

Run locally:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## 4. Liveness versus readiness

- **Liveness** asks whether the process is alive enough to continue running.
- **Readiness** asks whether it should receive traffic right now.

Do not make liveness fail every time a provider or vector store has a brief outage; that can create restart loops. Readiness can consider critical dependencies, but use short timeouts and avoid making every optional dependency a hard requirement.

For a RAG service, define critical dependencies explicitly:
- If the model provider is required and no safe fallback exists, the service may be unready.
- If a cache is optional, its outage may not affect readiness.
- If authorization cannot be verified for protected data, fail closed rather than serving unfiltered results.

Never return API keys, database URLs, tenant details, or raw exception text from health endpoints.

## 5. A minimal Dockerfile

Create `.dockerignore`:

```text
.git
.venv
__pycache__
*.py[cod]
.env
.env.*
.pytest_cache
.mypy_cache
.ruff_cache
```

Create `Dockerfile`:

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies separately so source changes can reuse this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Avoid running the app as root.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:

```bash
docker build -t genai-service:local .
docker run --rm -p 8000:8000 genai-service:local
```

Check it:

```bash
curl -fsS http://localhost:8000/health/live
curl -fsS http://localhost:8000/health/ready
curl -fsS -X POST http://localhost:8000/ask \
  -H 'content-type: application/json' \
  -d '{"question":"What is RAG?"}'
```

For production, pin the base image by digest where your update process supports it, scan dependencies and images, generate an SBOM, and rebuild regularly for security updates.

## 6. Runtime configuration and secrets

Use environment variables for non-secret configuration such as port, feature flags, and timeouts. Use a secret manager for credentials.

Rules:
1. Never commit `.env` files.
2. Never copy `.env` into the image.
3. Validate required configuration at startup.
4. Redact secrets from logs and traces.
5. Rotate credentials and keep permissions minimal.
6. Use separate credentials for development, staging, and production.

A configuration check can fail fast:

```python
import os

def get_required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Required configuration is missing: {name}")
    return value
```

Avoid logging `value` in the exception. If a credential is missing, report the setting name only.

## 7. Resource limits and process model

Resource sizing should follow measurements, not guesswork.

Track:
- CPU utilization and throttling;
- resident memory and peak memory;
- open file descriptors and sockets;
- request concurrency and queue depth;
- provider connection-pool saturation;
- vector-store and database connection usage;
- container restarts and out-of-memory kills.

A single Uvicorn worker can be a useful baseline for a small service. Multiple workers create separate processes and may multiply memory use and connection pools. Do not assume that adding workers always improves performance—benchmark your workload.

For local model inference, model weights and KV cache may dominate memory. For hosted model APIs, network concurrency, request limits, queueing, and downstream dependencies may dominate instead.

## 8. Concurrency is not throughput

- **Concurrency:** requests in progress at the same time.
- **Throughput:** completed requests per unit time.
- **Latency:** time a request takes.
- **Queueing:** work waiting for available capacity.

Increasing concurrency may improve utilization until a bottleneck saturates. Beyond that point, latency and timeouts can grow sharply.

Use bounded concurrency and bounded queues. An unbounded queue can turn overload into rising latency and memory exhaustion. Reject, shed, or defer work when capacity is exhausted, with a clear response contract.

For GenAI, set separate limits for expensive operations where appropriate:
- model calls,
- embedding calls,
- reranking,
- tool execution,
- per-tenant active requests,
- background jobs.

## 9. Establish a load-test baseline

Before testing:
1. define the workload mix;
2. choose representative input sizes;
3. use a test environment and synthetic/non-sensitive data;
4. record the image version and configuration;
5. warm up the service if the real deployment will be warm;
6. define stop conditions;
7. verify that test traffic cannot trigger real external side effects.

Start with the deterministic `/ask` stub. Later test retrieval and model dependencies separately, then together.

Measure:
- requests per second;
- success and error rates;
- p50, p95, and p99 latency;
- timeout and cancellation rate;
- CPU and memory;
- queue depth and saturation;
- token usage and cost for real model workloads.

Do not publish benchmark numbers without the workload, environment, and configuration that produced them.

## 10. Example load test with Locust

Install Locust in your test environment:

```bash
pip install locust
```

Create `locustfile.py`:

```python
from locust import HttpUser, task, between

class GenAIUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task
    def ask(self):
        with self.client.post(
            "/ask",
            json={"question": "Explain retrieval-augmented generation."},
            name="/ask",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Unexpected HTTP status: {response.status_code}")
                return

            try:
                body = response.json()
                if not body.get("answer"):
                    response.failure("Missing answer")
            except ValueError:
                response.failure("Response was not valid JSON")
```

Run a small test against the local service:

```bash
locust -H http://127.0.0.1:8000
```

Open the Locust web UI, start with a small number of users, and increase gradually. In CI, use a non-interactive run with explicit user count, spawn rate, duration, and an exit threshold supported by your installed Locust version.

Do not point a load test at a real provider or production system without authorization, budget limits, and safeguards against tool side effects.

## 11. Capacity experiments

Run controlled experiments rather than changing many settings at once.

Example experiment plan:

| Experiment | Change | Observe |
|---|---|---|
| Baseline | Low concurrency | Baseline latency and errors |
| Concurrency ramp | Increase users gradually | Saturation point |
| Payload size | Small versus large prompts | Latency, memory, token cost |
| Provider delay | Inject artificial delay | Queue growth and deadline behavior |
| Provider outage | Return timeout/503 from fake | Fallback and error contract |
| Long soak | Steady traffic for longer | Memory leaks and resource drift |

Record one result row per run with image digest, commit, environment, workload, configuration, and metrics.

## 12. A basic API integration test

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_liveness():
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"

def test_ask_returns_contract():
    response = client.post("/ask", json={"question": "What is RAG?"})
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["answer"], str)
    assert body["mode"] == "demo"

def test_empty_question_is_rejected():
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
```

Add test dependencies such as `pytest` and `httpx` to your development dependency group. Run:

```bash
pytest -q
```

These tests validate the demo contract. For a real RAG service, override the model and retriever dependencies with fakes in ordinary CI, then add a smaller number of controlled integration tests against real infrastructure.

## 13. Shutdown, cancellation, and long-running jobs

A deployment may stop a container while requests are in flight.

Plan for:
- graceful shutdown with a bounded grace period;
- cancellation propagation to async tasks;
- closing database and HTTP client pools;
- draining queued work or persisting it durably;
- idempotent job execution;
- recovery after process termination.

Do not rely on in-memory queues for work that must survive a restart. Use a durable queue or job store and define what happens to jobs in `queued`, `running`, `completed`, and `failed` states.

For streaming responses, decide how clients learn that a stream ended early and whether the client can safely retry. A disconnected client should not cause an irreversible tool action to run twice.

## 14. Deployment and rollback

A safe deployment sequence:
1. build an immutable image;
2. run unit, integration, security, and quality tests;
3. scan the image and dependencies;
4. deploy to a staging environment;
5. run smoke tests;
6. shift a small amount of traffic if canary deployment is supported;
7. compare error rate, latency, cost, and quality indicators;
8. continue rollout only if the release gates pass;
9. roll back if a critical threshold is breached.

Use immutable version tags or image digests. Avoid deploying a mutable `latest` tag as the only way to identify a release.

Database migrations need an explicit compatibility plan. Prefer backward-compatible expand-and-contract migrations when old and new application versions may run simultaneously.

## 15. Operational runbooks

A runbook should be short enough to use during an incident. Include:
- symptom and alert name;
- customer impact;
- dashboards and logs to inspect;
- first safe diagnostic actions;
- mitigation and rollback options;
- actions that must not be taken;
- escalation owner;
- recovery verification;
- post-incident follow-up.

Example: **model-provider outage**
1. Confirm the alert and provider status.
2. Inspect timeout/rate-limit counts and recent deployments.
3. Check whether the approved fallback is healthy and suitable.
4. If no safe fallback exists, return a controlled unavailable response.
5. Avoid retry storms; honor deadlines and circuit-breaker state.
6. Verify recovery with a small smoke test.
7. Record impact, duration, and follow-up actions.

Never “fix” a provider outage by disabling authorization, evidence validation, or safety controls.

## 16. Production-readiness checklist

- [ ] Image is reproducible and identifiable by version/digest.
- [ ] Secrets are injected at runtime and never baked into the image.
- [ ] Process runs as a non-root user where practical.
- [ ] Liveness and readiness have distinct meanings.
- [ ] Dependency timeouts and concurrency limits are configured.
- [ ] Queues are bounded; critical jobs are durable.
- [ ] Resource usage is measured under representative load.
- [ ] p50/p95/p99, error rates, and saturation are monitored.
- [ ] RAG quality, citations, and policy outcomes have separate checks.
- [ ] Integration tests use deterministic fakes where possible.
- [ ] Failure and recovery paths have been tested.
- [ ] Graceful shutdown and cancellation behavior are verified.
- [ ] Rollback and migration strategy are documented.
- [ ] Runbooks and escalation paths exist.
- [ ] Load tests are authorized and isolated from unsafe side effects.

## 17. Common mistakes

- **Only testing a happy path:** inject timeouts, overload, and storage failures.
- **Treating health as one endpoint:** readiness and liveness answer different questions.
- **Scaling workers blindly:** measure memory, connection pools, and saturation.
- **Using unbounded concurrency:** overload can become a queue and memory incident.
- **Running live provider calls in every test:** use fakes for deterministic CI and controlled live tests.
- **Putting secrets in the image:** runtime injection is safer.
- **No rollback plan:** deployment is incomplete without recovery.
- **Ignoring quality during load tests:** a fast response that lacks evidence is not a good RAG result.
- **Testing against production casually:** load tests can incur cost or trigger real side effects.

## 18. Quick revision

- Build immutable, reproducible images and inject secrets at runtime.
- Use separate liveness and readiness checks.
- Measure real workload behavior before setting capacity.
- Concurrency, throughput, and latency are different metrics.
- Bound queues, retries, and expensive operations.
- Test shutdown, recovery, and rollback—not just startup.
- Monitor both infrastructure health and GenAI task quality.
- Keep a practical runbook for common failure modes.

## 19. Official documentation

- Docker build best practices: https://docs.docker.com/build/building/best-practices/
- Docker Compose: https://docs.docker.com/compose/
- FastAPI in containers: https://fastapi.tiangolo.com/deployment/docker/
- FastAPI testing: https://fastapi.tiangolo.com/tutorial/testing/
- Locust documentation: https://docs.locust.io/
- pytest: https://docs.pytest.org/en/stable/
- Google SRE Workbook: https://sre.google/workbook/table-of-contents/
- OpenTelemetry: https://opentelemetry.io/docs/

**Next module:** Advanced Module 20 — GCP Architecture & Cloud Run Deployment: design a deployable GenAI architecture with secure configuration, managed services, scaling, observability, and cost controls.
