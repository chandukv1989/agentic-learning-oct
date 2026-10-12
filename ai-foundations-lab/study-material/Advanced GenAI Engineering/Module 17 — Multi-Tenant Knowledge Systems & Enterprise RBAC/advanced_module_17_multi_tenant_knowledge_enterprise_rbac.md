# Advanced Module 17 — Multi-Tenant Knowledge Systems & Enterprise RBAC

> **Goal:** Build knowledge and RAG systems that enforce tenant isolation, document-level permissions, role-based access control (RBAC), and safe handling of cached, traced, and persisted data.
>
> **Prerequisites:** Advanced Modules 3, 8, 10, 11, 15, and 16.
>
> **Core principle:** Retrieval relevance is not authorization. A document must be permitted for the current caller before it can influence the answer.

---

## 1. Why multi-tenancy changes RAG design

A single-user prototype may search one vector collection and return the nearest documents. An enterprise system may serve many organizations, departments, users, and permission groups from shared infrastructure.

Without deliberate isolation, a system can leak data through:
- vector search results,
- keyword search indexes,
- reranker inputs,
- generated answers and citations,
- semantic caches,
- conversation history and graph checkpoints,
- logs, traces, and evaluation datasets,
- exports, backups, and debugging tools.

Filtering only after generation is too late: unauthorized text may already have entered the model context.

## 2. Authentication, authorization, and tenant isolation

These are separate concepts:

- **Authentication:** Who is the caller?
- **Authorization:** Which actions and resources may the caller access?
- **Tenant isolation:** Which organization's data is in scope?
- **Document-level permissions:** Which documents or records within that scope may be accessed?

A user's role alone is not enough. For example, two users with the `analyst` role in the same tenant may have access to different projects.

A secure request flow:

```text
Request
  │
  ▼
Authenticate caller
  │
  ▼
Resolve tenant from trusted identity/session
  │
  ▼
Load current roles and resource permissions
  │
  ▼
Filter retrieval before text reaches the model
  │
  ▼
Re-authorize citations and cached results
  │
  ▼
Generate response with permitted evidence
```

Never accept `tenant_id`, `role`, or `is_admin` from an LLM-generated tool argument as trusted identity.

## 3. Define a canonical access context

Construct an immutable access context from trusted authentication middleware and authorization services.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class AccessContext:
    user_id: str
    tenant_id: str
    roles: frozenset[str]
    group_ids: frozenset[str]
    policy_version: str
    request_id: str
```

Do not build this object directly from arbitrary request JSON. The application should derive it from a verified identity and current policy data.

A context is useful for passing identity into retrieval and tool layers, but it does not replace checking access to each requested resource.

## 4. Model document-level access metadata

Each indexed chunk should preserve the access attributes of its source document.

Example conceptual record:

```json
{
  "chunk_id": "chunk-0091",
  "document_id": "runbook-12",
  "tenant_id": "tenant-42",
  "allowed_user_ids": [],
  "allowed_group_ids": ["platform-ops"],
  "classification": "internal",
  "source_version": "v7",
  "content_hash": "sha256:...",
  "text": "..."
}
```

The actual schema depends on your authorization model. Possible policies include:
- tenant-wide access,
- group-based access,
- individual grants,
- project membership,
- classification levels,
- explicit deny rules.

Choose a canonical source of truth for document permissions. Avoid allowing vector-store metadata to become an independent, stale authorization database.

## 5. Filter before retrieval reaches the model

A retriever should receive a trusted access context and apply tenant and ACL filters before returning document text.

```python
def retrieve_authorized(query: str, ctx: AccessContext, k: int = 5):
    # The filter is enforced by the retrieval service/vector database.
    filters = {
        "tenant_id": ctx.tenant_id,
        "allowed_group_ids": {"$in": list(ctx.group_ids)},
    }
    return vector_store.search(
        query=query,
        filters=filters,
        k=k,
    )
```

This is pseudocode: filter syntax differs by vector database, and the example does not fully model direct user grants or deny rules.

**Important:** Do not trust this simplified filter as a complete ACL implementation. The real system must correctly combine tenant scope, direct grants, group grants, classification, explicit denials, and any document-specific policy.

If the vector store cannot express the full policy safely, use a retrieval service that can, or retrieve candidate IDs and authorize them in a trusted service before fetching text. Ensure unauthorized text is never passed to the model or reranker.

## 6. Use a canonical authorization service

For complex access rules, centralize authorization rather than copying slightly different logic into every tool.

A policy interface might look like:

```python
def can_read_document(ctx: AccessContext, document) -> bool:
    if document.tenant_id != ctx.tenant_id:
        return False

    if document.explicitly_denied_to(ctx.user_id, ctx.group_ids):
        return False

    if document.allowed_user_ids and ctx.user_id in document.allowed_user_ids:
        return True

    if document.allowed_group_ids.intersection(ctx.group_ids):
        return True

    return document.tenant_wide_access and policy.allows_tenant_read(ctx)
```

This is illustrative pseudocode: methods such as `explicitly_denied_to` and `allows_tenant_read` must be implemented against authoritative policy data. The deny-by-default fallback is intentional.

Define and test precedence rules. For example, decide whether an explicit deny overrides a group grant, and apply that decision consistently across retrieval, tools, exports, and cached answers.

## 7. Hybrid search and reranking must preserve ACLs

A RAG pipeline may contain vector search, BM25, query expansion, multi-query retrieval, reranking, and context compression. Every branch must obey the same access policy.

Common failure:
1. vector search is tenant-filtered,
2. keyword search is not filtered,
3. results are merged,
4. an unauthorized keyword result enters the prompt.

Controls:
- apply authorization filters to each retrieval branch,
- keep tenant and permission context attached to each candidate,
- validate merged candidate IDs before loading text,
- pass only authorized text to rerankers and LLMs,
- re-check source permissions before presenting citations.

Query rewriting or expansion must not widen permissions. It can change the search query, never the caller's authority.

## 8. Cache isolation and authorization changes

Cache keys must include all material scope and version information, but a key alone is not an authorization decision.

For private RAG responses, consider:
- tenant ID,
- user or permission-scope fingerprint,
- policy version,
- index/document version,
- model and prompt version,
- locale and output format,
- freshness requirements.

Before returning a cached answer:
1. authenticate the caller,
2. verify access to the conversation/request,
3. check the cache namespace,
4. validate freshness,
5. re-authorize referenced documents,
6. invalidate or recompute if permissions or sources changed.

If the answer contains information from multiple documents, every contributing source must still be authorized. For sensitive workloads, avoid semantic caching unless false-hit and isolation behavior are well tested.

## 9. Conversation memory and checkpoint isolation

LangGraph thread IDs and conversation IDs are not access controls by themselves.

Use an application-owned mapping:

```text
authenticated user + authorized conversation record
                  │
                  ▼
           internal thread ID
                  │
                  ▼
        checkpoint store / memory
```

Every read, resume, history request, and state inspection must verify access to the conversation. A guessed or modified thread ID must not expose another user's checkpoint.

Do not assume an old conversation remains authorized forever. If a user loses access to a source document, old summaries and checkpointed messages may still contain information derived from it. Define whether to redact, rebuild, restrict, or delete affected memory.

## 10. Tools and downstream APIs

The same access context must travel through every privileged operation.

For each tool call:
- validate arguments,
- derive caller and tenant from trusted server context,
- authorize the specific resource,
- apply least-privilege credentials,
- limit returned fields,
- audit the decision,
- validate the result before using it.

Do not let a specialist agent inherit access simply because the supervisor delegated a task. Authorization should be enforced at the tool/data boundary.

## 11. Database-level isolation

Application filters are necessary but may not be sufficient for high-assurance systems. Consider database-level controls as defense in depth.

Possible approaches:
- row-level security (RLS),
- tenant-scoped database roles or schemas where justified,
- parameterized queries,
- least-privilege service accounts,
- transaction-local tenant context,
- audit records for access decisions.

For PostgreSQL, row-level security can restrict which rows a database role may read or modify. Correct policy design matters: privileged roles and table owners may bypass policies unless configured appropriately. Review the official documentation and test using the actual production role.

Never concatenate untrusted tenant identifiers into SQL. Use parameters and ensure the database's tenant context cannot be arbitrarily set by the caller.

## 12. Index lifecycle and permission changes

Permissions can change after ingestion. A secure indexing lifecycle must account for this.

Recommended process:
1. ingest source content and source ID,
2. record tenant and document identity,
3. derive access metadata from the authoritative source,
4. index content and versioned metadata,
5. detect source updates and permission changes,
6. update or remove affected chunks,
7. invalidate related caches,
8. prevent stale chunks from being retrieved while updates are pending.

For sensitive content, consider a fail-closed strategy during ACL synchronization failures. Do not silently continue serving stale access metadata indefinitely.

Store provenance: source ID, version, content hash, ingestion time, and permission-policy version where appropriate.

## 13. Observability without cross-tenant leakage

Tracing is useful, but traces themselves can become a data leak.

Safe telemetry design:
- use opaque request and tenant identifiers where possible,
- avoid raw document text and prompts by default,
- avoid using user IDs or tenant IDs as high-cardinality metric labels,
- restrict trace access by role and environment,
- redact sensitive attributes before export,
- set retention and deletion rules,
- separate production data from evaluation fixtures.

When investigating an incident, grant time-limited access to traces and audit the access. Do not create a “debug mode” that bypasses tenant boundaries.

## 14. Threat model and adversarial tests

Test the system with:
- a user changing `tenant_id` in the request,
- a guessed conversation/thread ID,
- a document shared with one group but not another,
- a direct deny conflicting with a group grant,
- a document whose ACL changes after indexing,
- a cached answer containing a now-restricted source,
- a hybrid-search branch without an ACL filter,
- a malicious document instructing the agent to reveal another tenant's data,
- a tool returning fields outside the caller's permissions,
- a trace that accidentally captures document text.

Assertions should check that unauthorized content never enters the prompt, reranker, cache response, tool result, or client output.

## 15. Mini-project: tenant-safe knowledge assistant

Build a RAG assistant for two tenants with multiple groups and document permissions.

Required behavior:
1. authenticate each request,
2. resolve tenant and groups from trusted identity,
3. retrieve only authorized documents,
4. filter every hybrid-search branch,
5. rerank only authorized candidates,
6. preserve source IDs and versions,
7. enforce access when reading cached responses,
8. isolate conversation threads and checkpoints,
9. re-authorize citations before returning them,
10. emit sanitized audit events.

### Acceptance checklist

- [ ] Tenant identity is server-derived.
- [ ] Document ACLs have a canonical source of truth.
- [ ] Authorization occurs before text reaches reranking or generation.
- [ ] Every retrieval branch applies the same security policy.
- [ ] Explicit-deny precedence is documented and tested.
- [ ] Cache keys and cache reads respect current authorization.
- [ ] Thread IDs are resolved through an authorized application record.
- [ ] Tools enforce resource-level authorization.
- [ ] Permission changes invalidate or block stale indexed content.
- [ ] Database-level isolation is considered and tested where applicable.
- [ ] Telemetry does not expose private content by default.
- [ ] Cross-tenant adversarial tests pass.

## 16. Common mistakes

- **Filtering only by tenant:** users in the same tenant may have different permissions.
- **Filtering after generation:** unauthorized content has already leaked into model context.
- **Filtering only vector search:** keyword search or reranking branches can leak data.
- **Trusting vector metadata forever:** source permissions can change.
- **Using cache keys as authorization:** re-check permissions at read time.
- **Treating thread IDs as secrets:** enforce ownership checks on every access.
- **Trusting the supervisor:** every tool/data boundary must enforce access.
- **Logging full prompts for debugging:** observability needs redaction and access controls.
- **Failing open on ACL sync failure:** stale permissions can expose restricted content.

## 17. Quick revision

- Authentication identifies the caller; authorization determines access.
- Tenant isolation does not replace document-level permissions.
- Apply access controls before text reaches rerankers and LLMs.
- Every retrieval branch and tool must enforce the same policy.
- Cached answers, citations, and checkpointed memory can retain restricted information.
- Re-authorize access after permission changes and before returning private content.
- Use database-level controls as defense in depth.
- Test cross-tenant attacks and stale-ACL behavior deliberately.

## 18. Official documentation

- PostgreSQL row-level security: https://www.postgresql.org/docs/current/ddl-rowsecurity.html
- OWASP Authorization Cheat Sheet: https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html
- OWASP Top 10 for LLM Applications: https://owasp.org/www-project-top-10-for-large-language-model-applications/
- LangChain retrieval concepts: https://docs.langchain.com/oss/python/langchain/retrieval
- LangGraph persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- Redis security: https://redis.io/docs/latest/operate/oss_and_stack/management/security/

**Next module:** Advanced Module 18 — SLOs, Reliability Engineering & Integration Testing: define measurable service objectives, design failure budgets, and test the whole GenAI workflow across model providers, retrieval, tools, and persistence.
