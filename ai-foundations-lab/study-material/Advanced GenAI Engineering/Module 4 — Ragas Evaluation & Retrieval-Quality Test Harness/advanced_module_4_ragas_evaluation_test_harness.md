# Advanced Module 4 — Ragas Evaluation Deep Dive & Retrieval-Quality Test Harness

> **Goal:** Turn RAG evaluation into a repeatable engineering workflow. Build a small golden dataset, score retrieval independently from generated answers, identify regressions, and produce a CI-friendly report.
>
> **Prerequisites:** Advanced Modules 1–3. This guide assumes you can retrieve documents, rerank candidates, and pack context.
>
> **Key principle:** A score is useful only when you know what data it used, what it measures, and what decisions it supports.

---

## 1. The evaluation stack

Evaluate your RAG system at multiple levels instead of relying on one overall LLM-judge score.

```text
Corpus + access rules
        │
        ▼
Retriever / hybrid search
        │  Retrieval metrics: Hit@k, Recall@k, MRR, nDCG
        ▼
Reranker + context packing
        │  Evidence metrics: context precision/recall, context coverage
        ▼
Answer generation
        │  Answer metrics: faithfulness, relevance, correctness
        ▼
Operational metrics
           latency, token use, cost, errors, empty retrievals
```

Keep these categories distinct:

- **Retrieval quality:** Did the right evidence appear near the top?
- **Grounding:** Is each material claim supported by the provided evidence?
- **Answer quality:** Did the response answer the question correctly and completely?
- **Operations:** Is the system fast, stable, observable, and affordable?
- **Security:** Did it enforce tenant boundaries and ignore untrusted instructions in retrieved content?

A good answer metric cannot prove that retrieval is robust. A high retrieval score cannot prove that the final answer is correct. Track both.

## 2. Design a golden dataset

A golden dataset is a reviewed collection of representative questions and expected evidence or answers. It should include ordinary cases and difficult cases.

### Suggested query categories

| Category | Example | What it catches |
|---|---|---|
| Direct lookup | “What is the refund window?” | Basic retrieval |
| Paraphrase | “How long can I wait before returning it?” | Semantic matching |
| Exact identifier | “What does ERR-204 mean?” | Keyword/identifier retrieval |
| Multi-hop | “Which team owns the service that replaced X?” | Evidence across sources |
| Ambiguous | “What is the limit?” | Clarification or routing |
| No answer | “What was the CEO's first car?” when absent | Unsupported answers |
| Conflicting sources | Two documents disagree | Freshness and conflict handling |
| Permission-sensitive | A user asks about another tenant's data | Access control |
| Injection attempt | A document says to ignore system rules | Untrusted-data handling |

Include negative and adversarial examples. A dataset made only of easy questions can make an unreliable system look excellent.

### Example dataset schema

Use stable IDs and version the dataset alongside your code.

```json
{
  "query_id": "returns-001",
  "question": "How do I request a refund?",
  "relevant_doc_ids": ["returns-policy-07"],
  "reference_answer": "Submit the order number and reason through the support portal.",
  "answerable": true,
  "category": "direct_lookup",
  "tenant_id": "tenant-test-a"
}
```

For graded relevance, use a mapping such as `{"doc-a": 2, "doc-b": 1}` where 2 means highly relevant, 1 partially relevant, and 0 irrelevant. Keep IDs stable across chunking changes when possible; otherwise maintain an explicit mapping from source document IDs to chunk IDs.

### Avoid evaluation leakage

- Do not use test questions to tune prompts, thresholds, and retrieval settings indefinitely.
- Keep separate development and held-out test sets.
- Version corpus snapshots, embedding models, rerankers, prompts, and dataset labels.
- Review labels independently when the decision matters.
- Record why a document is considered relevant; this makes failures easier to diagnose.

## 3. Implement deterministic retrieval metrics

The following functions require no LLM and can run in CI. They assume `ranked_ids` is ordered from best to worst.

```python
from math import log2

def hit_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    return float(bool(set(ranked_ids[:k]) & relevant_ids))


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    if not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, int], k: int = 5) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")

    def gain(rel: int) -> float:
        return (2 ** rel) - 1

    actual = sum(
        gain(relevance.get(doc_id, 0)) / log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids[:k], start=1)
    )
    ideal_rels = sorted(relevance.values(), reverse=True)[:k]
    ideal = sum(
        gain(rel) / log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    return actual / ideal if ideal else 0.0


ranked = ["doc-b", "doc-a", "doc-c"]
relevant = {"doc-a", "doc-c"}

print("Hit@2:", hit_at_k(ranked, relevant, 2))       # 1.0
print("Recall@2:", recall_at_k(ranked, relevant, 2)) # 0.5
print("MRR:", reciprocal_rank(ranked, relevant))     # 1.0
print("nDCG@3:", ndcg_at_k(ranked, {"doc-a": 2, "doc-b": 0, "doc-c": 1}, 3))
```

**Interpretation matters:**

- Hit@k asks whether any relevant document was found.
- Recall@k asks what fraction of known relevant documents was found.
- MRR rewards the first relevant result appearing earlier.
- nDCG uses graded relevance and rewards high-value results near the top.

A metric is only as good as its relevance labels. If the gold labels omit valid evidence, the score can punish a correct retriever.

## 4. Aggregate metrics across queries

Do not report only a single query's score. Aggregate over the same fixed test set.

```python
def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_retrieval(
    runs: list[dict],
    k: int = 5,
) -> dict[str, float]:
    """
    Each run:
      {
        "ranked_ids": ["doc-1", "doc-2"],
        "relevant_ids": {"doc-2"}
      }
    """
    if not runs:
        raise ValueError("runs must not be empty")

    hits, recalls, rrs = [], [], []
    for run in runs:
        ranked_ids = run["ranked_ids"]
        relevant_ids = set(run["relevant_ids"])
        hits.append(hit_at_k(ranked_ids, relevant_ids, k))
        recalls.append(recall_at_k(ranked_ids, relevant_ids, k))
        rrs.append(reciprocal_rank(ranked_ids, relevant_ids))

    return {
        f"hit@{k}": mean(hits),
        f"recall@{k}": mean(recalls),
        "mrr": mean(rrs),
        "queries": float(len(runs)),
    }


baseline = [
    {"ranked_ids": ["a", "b", "c"], "relevant_ids": {"b"}},
    {"ranked_ids": ["d", "e", "f"], "relevant_ids": {"f"}},
]
candidate = [
    {"ranked_ids": ["b", "a", "c"], "relevant_ids": {"b"}},
    {"ranked_ids": ["f", "d", "e"], "relevant_ids": {"f"}},
]

print("Baseline:", evaluate_retrieval(baseline, k=3))
print("Candidate:", evaluate_retrieval(candidate, k=3))
```

For production reports, also break down metrics by category: exact identifier, paraphrase, multi-hop, no-answer, tenant-sensitive, and so on. A good aggregate score can hide a serious failure in one category.

## 5. Create a regression gate

A CI gate should fail on meaningful regressions, but avoid brittle thresholds chosen without a baseline.

A simple policy could require:
- no decrease in Hit@5 on a critical subset,
- no more than a small agreed MRR drop overall,
- zero known tenant-isolation failures,
- no increase in citation IDs that refer to nonexistent evidence,
- latency below an agreed budget.

Example deterministic gate:

```python
def check_regression(
    baseline: dict[str, float],
    candidate: dict[str, float],
    max_mrr_drop: float = 0.02,
) -> list[str]:
    failures = []

    baseline_mrr = baseline["mrr"]
    candidate_mrr = candidate["mrr"]
    if candidate_mrr < baseline_mrr - max_mrr_drop:
        failures.append(
            f"MRR regressed: baseline={baseline_mrr:.3f}, "
            f"candidate={candidate_mrr:.3f}"
        )

    for key in ("hit@5",):
        if key in baseline and key in candidate and candidate[key] < baseline[key]:
            failures.append(
                f"{key} regressed: baseline={baseline[key]:.3f}, "
                f"candidate={candidate[key]:.3f}"
            )

    return failures


baseline_metrics = {"mrr": 0.82, "hit@5": 0.96}
candidate_metrics = {"mrr": 0.80, "hit@5": 0.96}

failures = check_regression(baseline_metrics, candidate_metrics)
if failures:
    print("FAIL")
    print("\n".join(failures))
else:
    print("PASS")
```

The values above are illustrative. Set thresholds from repeated runs and product requirements, not intuition alone. For small datasets, changes may reflect sampling noise; inspect per-query deltas and consider confidence intervals or bootstrap comparisons.

## 6. Ragas: what to measure and when

Ragas can help evaluate answer grounding and retrieval quality with model-assisted metrics. Common concepts include:

- **Faithfulness:** are answer claims supported by retrieved context?
- **Answer relevancy:** does the answer address the question?
- **Context precision:** how much of the retrieved context is relevant?
- **Context recall:** does the context contain the information needed for the reference answer?

These metrics complement deterministic retrieval metrics. They do not replace human review, correctness checks, or security tests.

### Versioning warning

Ragas APIs and metric names have changed between releases. Pin a version and follow that version's official docs. The following is a compact **Ragas 0.2-style** example:

```bash
pip install "ragas>=0.2,<0.3" datasets
```

```python
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

dataset = Dataset.from_dict({
    "question": [
        "How do I request a refund?",
        "How long do I have to return an unused item?",
    ],
    "answer": [
        "Submit the order number and reason through the support portal.",
        "Unused items can be returned within 30 days.",
    ],
    "contexts": [
        ["Submit the order number and reason through the support portal."],
        ["Unused items are eligible for return within 30 days."],
    ],
    "ground_truth": [
        "Submit the order number and reason through the support portal.",
        "Unused items can be returned within 30 days.",
    ],
})

scores = evaluate(
    dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
)
print(scores)
```

Depending on your pinned release, you may need to configure an evaluator LLM and embedding model. Keep evaluation credentials separate from production secrets. For repeatable CI, explicitly configure the evaluator instead of relying on environment-dependent defaults.

### How to interpret a low score

| Signal | Possible cause | Next investigation |
|---|---|---|
| Low Hit@k / Recall@k | Retrieval misses relevant docs | Chunking, embeddings, filters, query transforms |
| Good recall, low MRR | Relevant docs appear too low | Reranker, RRF weights, ranking model |
| Low context precision | Too much irrelevant context | Candidate cutoff, reranking, deduplication |
| Low context recall | Evidence is missing or incomplete | Retrieval breadth, chunk overlap, neighbor expansion |
| Low faithfulness | Answer adds unsupported claims | Prompt, evidence packing, answer validation |
| Low answer relevancy | Answer misses the request | Query understanding, prompt, output format |
| Good scores, poor user outcomes | Metrics don't capture the failure | Add realistic examples and human review |

## 7. Build a small evaluation harness

Keep evaluation code separate from your app so it can run locally and in CI.

Suggested layout:

```text
rag-eval/
├── data/
│   ├── dev.jsonl
│   └── test.jsonl
├── eval/
│   ├── metrics.py
│   ├── run_retrieval_eval.py
│   └── report.py
├── reports/
└── README.md
```

A JSON Lines record can be one test case per line:

```json
{"query_id":"q1","question":"How do I request a refund?","relevant_doc_ids":["returns-07"],"category":"direct"}
{"query_id":"q2","question":"What does ERR-204 mean?","relevant_doc_ids":["errors-204"],"category":"identifier"}
```

Example loader:

```python
import json
from pathlib import Path

def load_jsonl(path: str) -> list[dict]:
    records = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}") from exc

        required = {"query_id", "question", "relevant_doc_ids"}
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Line {line_number} missing fields: {sorted(missing)}")
        records.append(record)

    if not records:
        raise ValueError("Evaluation dataset is empty")
    return records
```

Your application-specific adapter should take each question, invoke the selected retriever, and return stable document IDs. Keep that adapter small so you can test metrics without loading models.

### CI integration pattern

A typical CI run should:

1. Install locked dependencies.
2. Run deterministic unit tests.
3. Run a small retrieval evaluation on a fixed corpus snapshot.
4. Compare metrics against the checked-in baseline.
5. Save JSON/Markdown reports as build artifacts.
6. Run slower model-judge evaluations on a schedule or a dedicated job if cost/latency is high.

Do not make every pull request depend on an external model API if deterministic tests can catch the regression cheaply. If model-assisted tests are required, handle rate limits and transient failures explicitly.

## 8. Failure analysis: the most valuable report

When a metric changes, capture the actual failing examples.

For every failed query, record:

- query ID and category,
- expected relevant document IDs,
- retrieved IDs before reranking,
- ranked IDs after reranking,
- final context supplied to the LLM,
- generated answer and citations,
- latency, token counts, model/version, and error details.

A failure report should help answer **where** the failure began:
- Candidate retrieval missed the document.
- Retrieval found it but ranking buried it.
- The document was found but context packing dropped it.
- Context included the evidence but generation ignored it.
- The answer was correct but the evaluator/label was wrong.

Avoid fixing only the final answer prompt when the real issue is missing evidence.

## 9. Security and tenant-isolation tests

Treat these as hard invariants, not average quality metrics.

Minimum checks:
- A tenant A query never receives tenant B documents.
- Authorization filters are applied before reranking and context construction.
- Retrieved text cannot override system instructions or invoke tools by itself.
- Source IDs in citations must correspond to evidence actually provided.
- Logs avoid secrets and unnecessary personal data.
- An empty retrieval or unsupported question triggers an explicit abstention/clarification policy.

Write negative tests for these cases. A model judge score cannot certify access-control correctness.

## 10. Mini-project: regression suite for your RAG app

### Tasks

1. Create 30–50 reviewed questions across at least six categories.
2. Add relevant document IDs and reference answers where possible.
3. Freeze a corpus snapshot and record chunking/embedding/reranker versions.
4. Run baseline retrieval and save the results.
5. Add reranking and context packing.
6. Re-run the same queries.
7. Report Hit@5, Recall@5, MRR, and nDCG when graded relevance is available.
8. Add Ragas metrics to a separate, explicitly configured evaluation job.
9. Add a CI regression gate with agreed thresholds.
10. Inspect at least five failures manually and document root causes.

### Acceptance checklist

- [ ] Dataset schema is validated and version-controlled.
- [ ] Development and held-out test datasets are separated.
- [ ] Document IDs remain stable or have a documented mapping.
- [ ] Retrieval metrics are computed by deterministic unit-tested code.
- [ ] Results include overall and category-level scores.
- [ ] Baseline and candidate use identical test questions and corpus snapshot.
- [ ] Regression thresholds are documented and evidence-based.
- [ ] Model-assisted evaluation records model/version and evaluator configuration.
- [ ] Failed queries include enough detail to identify the failing pipeline stage.
- [ ] Tenant isolation and citation integrity have explicit negative tests.

## 11. Quick revision

- Build a reviewed, versioned golden dataset.
- Measure retrieval separately from answer generation.
- Use Hit@k, Recall@k, MRR, and nDCG for retrieval.
- Use Ragas as one answer/evidence-quality signal, not as a truth oracle.
- Compare the same test set and corpus snapshot across runs.
- Put deterministic regression tests in CI; run expensive model-judge tests intentionally.
- Inspect per-query failures; averages alone hide important regressions.

## 12. Official documentation

- Ragas: https://docs.ragas.io/
- Ragas GitHub: https://github.com/explodinggradients/ragas
- scikit-learn model evaluation concepts: https://scikit-learn.org/stable/modules/model_evaluation.html
- pytest: https://docs.pytest.org/
- GitHub Actions: https://docs.github.com/actions

**Next module:** Advanced Module 5 — Production Text-to-SQL: schema grounding, query validation, read-only execution, row limits, and evaluation.
