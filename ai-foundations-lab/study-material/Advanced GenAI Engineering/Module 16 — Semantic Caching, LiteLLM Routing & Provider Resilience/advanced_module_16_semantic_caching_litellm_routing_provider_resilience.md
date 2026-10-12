# Advanced Module 16 — Semantic Caching, LiteLLM Routing & Provider Resilience

> **Goal:** Reduce repeated inference cost, route requests across model providers, and handle timeouts, rate limits, and outages without losing control of quality or security.
>
> **Prerequisites:** Advanced Modules 8, 13, 14, and 15.
>
> **Core principle:** A cache hit or provider fallback is only successful if it preserves the correctness, privacy, and policy requirements of the request.

---

## 1. Why caching and routing matter

LLM-backed systems can be expensive and unpredictable because they depend on external providers, rate limits, model availability, and variable output lengths.

Three useful controls:
- **Caching:** reuse a previous result when it is safe and relevant.
- **Routing:** choose a provider/model based on task requirements and measured behavior.
- **Resilience:** fail gracefully when a provider is slow, unavailable, or rate-limited.

These controls solve different problems. Caching avoids repeated work. Routing selects a model. Resilience manages failures. None replaces evaluation, authorization, or budget enforcement.

## 2. Exact cache versus semantic cache

### Exact cache

An exact cache uses a stable key based on the request and relevant configuration. It is generally the safer starting point.

Good key inputs may include:
- normalized prompt or request payload,
- model and model version,
- system prompt version,
- generation parameters,
- tool/schema version,
- retrieval index/version,
- tenant and permission scope when applicable.

### Semantic cache

A semantic cache embeds a new query and searches for a sufficiently similar previous query. It can match paraphrases, but similar wording does not guarantee equivalent intent.

Example:
- “How do I reset my test password?” and “How do I reset my production admin password?” are semantically close but require different answers and permissions.

Use semantic caching only for well-defined workloads, with conservative thresholds and a correctness evaluation set. For high-impact or personalized requests, exact caching—or no cache—is often safer.

## 3. Cache only when the full context matches

A cache key that contains only the user question can leak or return incorrect data.

For private or retrieval-augmented answers, consider:
- tenant and user permission scope,
- document/index version,
- authorization policy version,
- model and prompt version,
- locale and response format,
- time-sensitive data version,
- tool state or other material inputs.

Re-check authorization before returning cached private content. A cached answer must not preserve access that has since been revoked.

Do not put raw private prompts in cache keys if doing so creates a data exposure risk. Use a stable cryptographic digest over a canonicalized payload and keep cache access controlled.

## 4. Implement a small exact cache

This in-memory example is for learning only. It is process-local, non-durable, unbounded, and unsuitable for production without limits and access controls.

```python
import hashlib
import json
from typing import Any


def stable_cache_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


cache: dict[str, str] = {}


def get_cached_answer(
    *,
    question: str,
    model: str,
    prompt_version: str,
    tenant_scope: str,
) -> str | None:
    key = stable_cache_key({
        "question": question.strip(),
        "model": model,
        "prompt_version": prompt_version,
        "tenant_scope": tenant_scope,
    })
    return cache.get(key)


def store_answer(
    *,
    question: str,
    model: str,
    prompt_version: str,
    tenant_scope: str,
    answer: str,
) -> None:
    key = stable_cache_key({
        "question": question.strip(),
        "model": model,
        "prompt_version": prompt_version,
        "tenant_scope": tenant_scope,
    })
    cache[key] = answer
```

This example demonstrates deterministic keys. A production cache also needs expiration, bounded size, concurrency handling, tenant-aware access, invalidation, monitoring, and a suitable backend such as Redis where appropriate.

## 5. Cache invalidation and TTL

A time-to-live (TTL) limits how long a cached value can be reused. TTL alone is not enough when data changes immediately or permissions are revoked.

Useful invalidation strategies:
- TTL for naturally expiring data,
- versioned keys for prompt/model/index changes,
- explicit invalidation on source updates,
- namespace changes on policy updates,
- no caching for requests requiring live data,
- authorization checks on every read.

Choose TTL according to the data's freshness requirement, not just convenience. “What is the current price?” and “Explain a stable programming concept” need different caching policies.

## 6. Semantic cache architecture

A semantic cache typically:
1. validates and normalizes the request,
2. checks exact cache,
3. embeds the query,
4. retrieves similar prior queries within an authorized namespace,
5. applies similarity and eligibility thresholds,
6. checks freshness and policy constraints,
7. returns a cache hit or calls the model,
8. evaluates misses and false hits to improve the policy.

The threshold is not a universal constant. Tune it against a labeled set of equivalent and non-equivalent query pairs. Measure both:
- **hit rate:** fraction of requests served from cache,
- **false-hit rate:** fraction of hits that should not have reused the old answer.

A high hit rate with a high false-hit rate is a failure.

## 7. Use semantic caching selectively

Good candidates:
- repeated questions about stable public documentation,
- normalized FAQ answers,
- deterministic transformations,
- repeated internal knowledge questions when authorization and index versions match.

Poor candidates:
- user-specific private data without strict scope,
- rapidly changing prices or operational status,
- action/tool execution requests,
- queries where a small difference changes the answer,
- requests that depend on current identity, time, or permissions.

Never treat a cached response as authorization to execute an action. Cache read results separately from action execution and revalidate all write operations.

## 8. LiteLLM: one interface across providers

LiteLLM offers a common interface for calling multiple model providers and can be used as a library or proxy. It can simplify provider configuration, routing, retries, and usage tracking, but behavior depends on version and configuration.

Install:

```bash
pip install litellm
```

Example library call:

```python
import os
from litellm import completion

response = completion(
    model="openai/<model-name>",
    messages=[
        {"role": "user", "content": "Explain semantic caching in two bullets."}
    ],
    api_key=os.environ["OPENAI_API_KEY"],
)

print(response.choices[0].message.content)
```

Replace `<model-name>` with a currently supported model identifier. Store keys in a secret manager or environment configuration, not source code. Provider identifiers and parameters vary; check the current LiteLLM documentation for your chosen provider.

## 9. Centralize routing policy

A routing policy should express requirements rather than arbitrary model preferences.

Example policy inputs:
- task category,
- required structured-output capability,
- context length,
- latency target,
- cost budget,
- data residency/privacy constraint,
- provider health,
- recent error rate,
- required quality score.

A simple conceptual policy:

```python
def choose_model(task: str, privacy: str, budget: str) -> str:
    if privacy == "local_only":
        return "ollama/<approved-local-model>"
    if task == "complex_reasoning" and budget == "premium":
        return "openai/<approved-strong-model>"
    return "openai/<approved-default-model>"
```

This is an illustrative policy, not a complete router. Model names are placeholders. Validate that the selected model supports the required context, output format, and tools. Enforce privacy constraints independently of model selection.

## 10. Fallbacks are not automatically equivalent

If provider A fails and provider B succeeds, the request is available—but its semantics may have changed.

Potential differences:
- instruction-following quality,
- structured output adherence,
- context limits,
- tool-call format,
- safety behavior,
- latency and cost,
- data residency and retention terms.

Define fallback eligibility per workload. Validate the fallback response against the same schema and policy. For high-impact tasks, return a controlled failure rather than silently downgrading to a model that cannot meet the requirement.

## 11. Timeouts, retries, and circuit breakers

A resilient provider layer generally needs:
- connection and total deadlines,
- limited retries for transient failures,
- exponential backoff with jitter,
- respect for `Retry-After` where provided,
- circuit breaking after repeated failures,
- half-open probes to test recovery,
- a clear fallback or fail-fast policy.

Do not retry authentication errors, invalid requests, or policy denials as if they were transient. Retries consume quotas and can worsen an outage.

Circuit breaker states are commonly:
- **Closed:** calls are allowed.
- **Open:** calls fail fast or route elsewhere.
- **Half-open:** a limited probe tests recovery.

Use a library or well-tested implementation for production rather than relying on a few ad hoc counters.

## 12. Idempotency and retries

Retries are safer for read-only model calls than for actions with side effects. If a tool call sends an email, creates a payment, or modifies a record, a timeout may occur after the remote action succeeded.

For consequential writes:
- use stable idempotency keys,
- record operation status,
- reconcile uncertain outcomes,
- separate model generation from action execution,
- require approval where policy demands it.

Do not automatically replay tool execution merely because a model-provider request was retried.

## 13. Cache and router observability

Track:
- exact and semantic cache hit rates,
- semantic false-hit rate,
- cache latency and storage errors,
- model/provider chosen,
- fallback frequency,
- timeout and rate-limit rates,
- retries per request,
- input/output tokens and estimated cost,
- end-to-end quality and latency,
- error rate by provider and model.

Do not log raw prompts or sensitive cache values by default. Use low-cardinality metric labels; raw user IDs and question strings are poor metric labels.

## 14. Testing cache correctness

Test cache behavior as a correctness feature, not only a performance optimization.

Required tests:
- identical request and configuration hit the exact cache,
- changed model/prompt/index version causes a miss,
- different tenant scopes never share private answers,
- revoked access prevents returning old cached content,
- time-sensitive data obeys freshness policy,
- semantically similar but materially different questions do not collide,
- cache outage falls back safely,
- cached results preserve citations and provenance,
- write tools still perform authorization and idempotency checks.

Example:

```python
def test_cache_key_changes_with_tenant():
    base = {
        "question": "How do I access the dashboard?",
        "model": "model-a",
        "prompt_version": "v1",
    }
    tenant_a = stable_cache_key({**base, "tenant_scope": "tenant-a"})
    tenant_b = stable_cache_key({**base, "tenant_scope": "tenant-b"})
    assert tenant_a != tenant_b
```

## 15. Testing provider resilience

Create a deterministic test matrix with fake providers:
- primary succeeds,
- primary times out,
- primary returns a retryable rate limit,
- primary returns a non-retryable authentication error,
- fallback succeeds,
- all providers fail,
- fallback output violates the required schema,
- circuit breaker is open,
- circuit breaker probes recovery.

Assertions should cover both result and path: selected provider, retry count, latency budget, emitted trace events, and whether the final result satisfies the workload's quality requirements.

## 16. Mini-project: resilient model gateway

Build a service that:
1. validates a request and identifies the task class,
2. checks an exact cache with versioned keys,
3. optionally checks a semantic cache for eligible requests,
4. chooses a provider using a central policy,
5. enforces timeout and retry budgets,
6. uses a circuit breaker for repeated provider failures,
7. validates fallback output,
8. records usage, cache decisions, and provider outcomes,
9. enforces tenant/privacy boundaries,
10. compares quality and cost against a no-cache baseline.

### Acceptance checklist

- [ ] Cache keys include all material request/configuration dimensions.
- [ ] Tenant and authorization scope are enforced.
- [ ] Cache entries have TTL and invalidation rules.
- [ ] Semantic cache is evaluated for false hits.
- [ ] Dynamic or action-based requests bypass unsafe caching.
- [ ] Provider routing follows explicit privacy/quality/cost constraints.
- [ ] Retries are capped and limited to retryable failures.
- [ ] Circuit breaker and fallback behavior are tested.
- [ ] Fallback responses pass schema and policy checks.
- [ ] Side-effecting actions use idempotency and reconciliation.
- [ ] Telemetry distinguishes cache hits, retries, and provider outcomes.
- [ ] Quality, latency, and cost are compared with a baseline.

## 17. Common mistakes

- **Caching only by user question:** omits model, prompt, permissions, and data versions.
- **Treating semantic similarity as equivalence:** close wording can hide different intent.
- **Ignoring invalidation:** old answers can outlive changed facts or permissions.
- **Failing over blindly:** another model may not meet the same quality or privacy requirements.
- **Retrying every error:** auth and validation failures usually will not improve with retries.
- **Retry storms:** retries without backoff can amplify provider outages.
- **Caching action execution:** cached text must never stand in for reauthorized execution.
- **Reporting cache hits without quality:** false hits can quietly corrupt answers.
- **Ignoring provider data terms:** routing is also a privacy and compliance decision.

## 18. Quick revision

- Start with exact caching; add semantic caching only after false-hit evaluation.
- Include all material context and authorization dimensions in cache eligibility.
- Use TTL and explicit invalidation, and re-check permissions on reads.
- Centralize provider routing policy around privacy, quality, latency, and budget.
- Fallbacks must satisfy the same output and safety requirements.
- Use bounded retries, circuit breakers, and clear deadlines.
- Make side-effecting operations idempotent and reconcile uncertain outcomes.
- Measure cache correctness and end-to-end task quality, not just hit rate.

## 19. Official documentation

- LiteLLM documentation: https://docs.litellm.ai/
- LiteLLM routing: https://docs.litellm.ai/docs/routing
- LiteLLM retries/fallbacks: https://docs.litellm.ai/docs/proxy/reliability
- Redis documentation: https://redis.io/docs/latest/
- OpenTelemetry Python: https://opentelemetry.io/docs/languages/python/
- Python asyncio: https://docs.python.org/3/library/asyncio-task.html

**Next module:** Advanced Module 17 — Multi-Tenant Knowledge Systems & Enterprise RBAC: design tenant-isolated retrieval, enforce document-level permissions, and prevent data leakage through indexes, caches, traces, and agent memory.
