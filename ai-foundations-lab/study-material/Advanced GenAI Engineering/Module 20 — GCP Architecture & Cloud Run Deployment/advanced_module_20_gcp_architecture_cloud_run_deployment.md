# Advanced Module 20 — GCP Architecture & Cloud Run Deployment

> **Goal:** Design and deploy a containerized GenAI service on Google Cloud with secure configuration, autoscaling, managed infrastructure, observability, and cost controls.
>
> **Prerequisites:** Advanced Modules 14–19.
>
> **Core principle:** Cloud deployment is not just “put the container online.” It is an explicit design for identity, network access, data protection, scaling, reliability, and cost.

---

## 1. Reference architecture

A practical starting architecture for a RAG or agent API:

```text
Client
  │ HTTPS
  ▼
Cloud Run service
  ├── Authentication / authorization
  ├── Request limits and validation
  ├── RAG / agent orchestration
  ├── Logs, metrics, traces
  │
  ├── Secret Manager ──► provider credentials
  ├── Cloud SQL / managed database ──► application metadata
  ├── Vector store ──► embeddings and document chunks
  ├── Cloud Storage ──► source files and artifacts
  ├── Cloud Tasks / Pub/Sub ──► durable asynchronous work
  └── Model provider / Vertex AI ──► inference
```

This is a reference, not a requirement to use every service. Start with the smallest architecture that meets the product's security, latency, durability, and budget requirements.

Choose the vector store based on scale, filtering requirements, operational skills, and existing infrastructure. Cloud SQL with a suitable vector extension, a managed vector database, or a separately operated service may all be valid choices.

## 2. Choose the right execution service

**Cloud Run services** are a good fit for stateless HTTP APIs and streaming endpoints. They scale based on configured limits and observed demand, and can scale down when idle depending on configuration.

**Cloud Run jobs** suit finite tasks that run to completion, such as ingestion, backfills, evaluation suites, or batch summarization.

**Cloud Tasks** can deliver scheduled or rate-controlled HTTP tasks with retries. **Pub/Sub** suits event-driven messaging and fan-out patterns. These services solve different problems; do not treat an in-memory queue inside a web container as a durable job system.

Use another compute platform if you need long-running GPU workloads, specialized hardware, custom networking, or process behavior that does not fit the Cloud Run execution model. Verify current product limits before committing to an architecture.

## 3. Separate environments and projects

Create distinct development, staging, and production environments. For larger systems, separate Google Cloud projects provide clearer IAM and billing boundaries.

Recommended controls:
- least-privilege IAM roles;
- separate service accounts for deployment and runtime;
- separate secrets and data stores by environment;
- budgets and billing alerts;
- restricted production access;
- documented retention and deletion policies.

Avoid using a personal owner account as the runtime identity. Do not grant broad project-wide roles to the application simply to make a deployment work.

## 4. Enable only the required APIs

The exact set depends on your architecture. A basic Cloud Run deployment commonly needs the Cloud Run and Artifact Registry APIs; secret access, logging, database, storage, or Vertex AI APIs are needed only when used.

Example commands:

```bash
gcloud config set project YOUR_PROJECT_ID

gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com
```

Enable other APIs intentionally. Organization policies, quotas, region selection, and billing configuration may affect what you can deploy.

## 5. Build and publish the image

Create an Artifact Registry Docker repository in a region appropriate for your workload:

```bash
gcloud artifacts repositories create genai-images \
  --repository-format=docker \
  --location=YOUR_REGION \
  --description="GenAI application images"
```

Configure Docker authentication for that region, then build and push an identifiable image:

```bash
gcloud auth configure-docker YOUR_REGION-docker.pkg.dev

export PROJECT_ID="$(gcloud config get-value project)"
export REGION="YOUR_REGION"
export IMAGE="$REGION-docker.pkg.dev/$PROJECT_ID/genai-images/genai-api:v1"

docker build -t "$IMAGE" .
docker push "$IMAGE"
```

Use an immutable release identifier such as a commit SHA or version tag. For higher assurance, record and deploy the image digest. Keep secrets out of the Docker build context and image layers.

For production CI/CD, use a controlled build identity, dependency and image scanning, an SBOM where appropriate, and a reviewable promotion process from staging to production.

## 6. Create a dedicated runtime service account

Create a service account for the application:

```bash
gcloud iam service-accounts create genai-runtime \
  --display-name="GenAI Cloud Run runtime"
```

Grant only the permissions the application needs. Examples might include:
- reading specific secrets;
- accessing a designated Cloud Storage bucket;
- connecting to a designated database;
- invoking a specific model service.

The exact roles depend on the services selected. Prefer resource-level IAM bindings where available instead of broad project-wide grants.

The deployer identity and runtime identity should be separate. A service account that deploys infrastructure does not need to be the identity that serves every user request.

## 7. Store credentials in Secret Manager

Create a secret without putting its value in shell history:

```bash
gcloud secrets create MODEL_API_KEY \
  --replication-policy=automatic
```

Add a secret version using a secure workflow appropriate for your environment. Avoid typing production credentials directly into shared terminals or committing them to a repository.

Grant the runtime service account access to only the required secret:

```bash
gcloud secrets add-iam-policy-binding MODEL_API_KEY \
  --member="serviceAccount:genai-runtime@$PROJECT_ID.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"
```

Cloud Run can expose a secret as an environment variable or mounted file. Choose a versioning and rotation strategy deliberately. If a secret is exposed as an environment variable, a new revision may be required for the new value to be used; verify the behavior of your chosen configuration.

Never log secret values. Keep local `.env` files out of source control and out of container images.

## 8. Deploy the Cloud Run service

A minimal example:

```bash
gcloud run deploy genai-api \
  --image="$IMAGE" \
  --region="$REGION" \
  --service-account="genai-runtime@$PROJECT_ID.iam.gserviceaccount.com" \
  --port=8000 \
  --memory=1Gi \
  --cpu=1 \
  --concurrency=20 \
  --timeout=60 \
  --min=0 \
  --max=10 \
  --no-allow-unauthenticated
```

This is a starting configuration, not a universal production setting. Validate the currently supported flag names in your installed `gcloud` version and tune memory, CPU, concurrency, timeout, minimum instances, and maximum instances using load tests.

The `--no-allow-unauthenticated` option requires callers to authenticate. It does not replace application-level authorization: your service must still verify what each caller is allowed to access.

For a public application, choose an explicit identity model, rate limiting, abuse protection, and tenant authorization strategy rather than enabling anonymous access by default.

## 9. Authentication and authorization

Think in layers:

1. **Transport security:** HTTPS for client traffic.
2. **Service invocation:** who can call the Cloud Run endpoint?
3. **Application identity:** which user or service is making the request?
4. **Resource authorization:** which tenant, document, table, or tool may they access?
5. **Action authorization:** which operations may execute, and which require approval?

An authenticated caller is not automatically authorized to access every document. Apply tenant and ACL filters before retrieved content reaches reranking or generation. Recheck authorization at the point of consequential actions.

For service-to-service invocation, use supported Google Cloud identity mechanisms rather than passing long-lived static credentials between services.

## 10. Configure autoscaling and concurrency

Cloud Run instance concurrency controls how many requests can be handled by one instance at once. Higher concurrency may improve utilization, but can increase memory pressure and queueing for model or database dependencies.

Tune using representative tests:
- request size and output length;
- model-provider latency;
- vector-store latency;
- number of simultaneous tool calls;
- streaming duration;
- per-instance memory and CPU;
- connection-pool limits.

Set a maximum instance count to help bound cost and protect downstream services. However, too low a maximum can cause queueing and timeouts. Capacity planning must include the limits of external providers and databases, not just Cloud Run.

If a local model is running inside the container, its memory and hardware requirements may make a different hosting approach more suitable.

## 11. Request deadlines and streaming

Use a consistent end-to-end deadline across the client, Cloud Run, application, and downstream dependencies. The shortest applicable timeout can end the request.

For a streaming endpoint:
- send valid events and appropriate headers;
- flush chunks promptly;
- handle client disconnects;
- stop unnecessary upstream work after cancellation;
- define how partial completion is represented;
- avoid retrying a non-idempotent tool call merely because the stream disconnected.

Long-lived streams consume capacity while open. Load-test the actual streaming route rather than assuming that ordinary JSON benchmarks predict streaming behavior.

## 12. Durable asynchronous work

For expensive or long-running tasks, use a durable queue or job service rather than relying on a request process to stay alive.

A typical pattern:

```text
Client → API → create job record → enqueue job
                         │
                         ▼
                  return job ID
                         │
                         ▼
                 worker processes job
                         │
                         ▼
                persist status and result
```

Model the job lifecycle explicitly: `queued`, `running`, `completed`, `failed`, and optionally `cancelled`. Make task handling idempotent. If a worker retries after a timeout, it should not duplicate external side effects.

Store durable state outside the container filesystem. Local files inside a container should not be treated as durable shared storage across instances or revisions.

## 13. Observability and operational signals

Use structured logs, metrics, and traces. Include a correlation ID and safe operational metadata, but avoid logging raw prompts, credentials, sensitive document content, or personal data by default.

Useful signals:
- request rate and status codes;
- p50/p95/p99 latency and time to first token;
- instance count and saturation;
- provider timeout/rate-limit rates;
- retrieval latency and empty-result rate;
- citation validity and task completion;
- queue age and job retries;
- token consumption and cost per completed task.

Create alerts that map to actions. A dashboard with no owner or response procedure is not an incident-management plan.

## 14. Cost controls

Cloud cost can come from compute, minimum instances, network traffic, database capacity, storage, model inference, embeddings, reranking, and retries.

Controls to consider:
- budgets and billing alerts;
- maximum instance limits;
- per-user and per-tenant quotas;
- request and token limits;
- bounded retries and queue length;
- caching with correct tenant scope;
- model routing based on task requirements;
- scheduled scale-down for non-production environments;
- lifecycle policies for stored artifacts;
- cost-per-successful-task tracking.

Budget alerts are not necessarily hard spending caps. Implement application-level limits and clear overload behavior where required.

## 15. Network and data security

Review:
- whether the service should be public or authenticated;
- ingress restrictions;
- private connectivity to databases where required;
- outbound egress needs;
- encryption and key-management requirements;
- secret rotation;
- backup and restore;
- data residency and retention;
- audit-log access;
- tenant isolation in retrieval and caches.

Avoid making a database publicly reachable simply because it simplifies the first deployment. Confirm network configuration with your platform's current documentation and your organization's security policy.

## 16. CI/CD and release strategy

A reliable pipeline should:
1. run formatting, type checks, and unit tests;
2. run integration and security tests;
3. build the container;
4. scan dependencies and the image;
5. publish an identifiable image;
6. deploy to staging;
7. run smoke tests and representative quality checks;
8. deploy a new revision to production;
9. monitor the release against defined SLOs;
10. shift traffic or roll back according to explicit gates.

Cloud Run revisions and traffic splitting can support gradual rollout. Validate the current behavior and CLI options for your deployment. A rollback must consider database compatibility and background jobs, not only HTTP traffic.

## 17. Mini-project: deploy a protected RAG API

Build a small RAG service with:
- Cloud Run for the API;
- Artifact Registry for the image;
- Secret Manager for model credentials;
- a managed or appropriately hosted vector store;
- Cloud Storage for source documents if needed;
- a runtime service account with least privilege;
- structured logs and request correlation IDs;
- authentication and tenant-aware authorization;
- a durable job path for ingestion or batch work;
- health checks and a rollback procedure.

Start with a deterministic fake model in staging. Add the real provider only after the service contract, permissions, and failure behavior are verified.

### Acceptance checklist

- [ ] Project, region, billing, and required APIs are configured intentionally.
- [ ] Image is versioned and traceable to a commit.
- [ ] Runtime uses a dedicated least-privilege service account.
- [ ] Secrets are stored outside the image and source repository.
- [ ] Service invocation policy is explicit.
- [ ] Application authorization enforces tenant and resource boundaries.
- [ ] Concurrency, timeout, memory, and maximum instances are load-tested.
- [ ] Critical data is stored outside ephemeral container storage.
- [ ] Long-running work uses a durable job mechanism.
- [ ] Logs and traces exclude secrets and unnecessary sensitive content.
- [ ] Cost alerts and application-level quotas are configured.
- [ ] Smoke tests, SLO gates, and rollback instructions exist.
- [ ] Backup, restore, retention, and deletion behavior are documented.

## 18. Common mistakes

- **Making the service public to fix an authentication problem:** configure caller identity deliberately.
- **Using the deployer as the runtime identity:** separate privileges.
- **Embedding credentials in the image:** use Secret Manager or another approved secret system.
- **Setting concurrency by guesswork:** benchmark the real dependency chain.
- **Ignoring database connection limits:** instance scaling can multiply connections.
- **Using container disk for durable state:** use managed persistent storage.
- **Assuming autoscaling solves overload:** model providers and databases have their own limits.
- **Logging full prompts by default:** minimize sensitive data collection.
- **Treating billing alerts as hard caps:** enforce quotas and workload limits in the application.
- **Deploying without rollback:** a successful build is not a safe release.

## 19. Quick revision

- Cloud Run services fit stateless HTTP APIs; jobs fit finite background tasks.
- Use dedicated runtime identities and least-privilege IAM.
- Keep secrets outside source control and container images.
- Authenticate callers and separately authorize data and actions.
- Tune concurrency and scaling from load-test evidence.
- Use durable queues and external storage for work that must survive restarts.
- Observe both infrastructure health and GenAI task quality.
- Define budgets, release gates, and rollback procedures before production.

## 20. Official documentation

- Cloud Run documentation: https://cloud.google.com/run/docs
- Deploying containers to Cloud Run: https://cloud.google.com/run/docs/deploying
- Cloud Run security: https://cloud.google.com/run/docs/securing
- Cloud Run autoscaling: https://cloud.google.com/run/docs/about-instance-autoscaling
- Artifact Registry: https://cloud.google.com/artifact-registry/docs
- Secret Manager: https://cloud.google.com/secret-manager/docs
- Google Cloud IAM: https://cloud.google.com/iam/docs
- Cloud Tasks: https://cloud.google.com/tasks/docs
- Pub/Sub: https://cloud.google.com/pubsub/docs
- Google Cloud Architecture Framework: https://cloud.google.com/architecture/framework

---

## Track completion: what next?

You have completed the planned 20-module advanced engineering track, from retrieval and evaluation through orchestration, reliability, containers, and cloud deployment.

The most valuable next step is to **apply the modules to one real project**. Choose a single RAG or agent application and create an implementation plan with a baseline, measurable acceptance criteria, test gates, and a production deployment path. Avoid starting another broad learning track before integrating the skills you've built.
