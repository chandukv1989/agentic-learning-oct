# Advanced Module 3 — Reranking, Context Optimization & Ragas Evaluation

> **Goal:** Improve the evidence sent to an LLM after retrieval. You will build a retrieve → rerank → pack-context pipeline, measure retrieval quality, and add an evaluation workflow.
>
> **Prerequisites:** Advanced Modules 1–2. This guide assumes you understand vector search, BM25, hybrid search, and reciprocal rank fusion (RRF).
>
> **Approach:** Learn the concepts, run a small implementation, then evaluate whether it actually improved results.

---

## 1. The pipeline in one picture

```text
Question
   │
   ▼
Candidate retrieval (vector + keyword + optional RRF)
   │  retrieve a relatively broad candidate set, e.g. 20–50 chunks
   ▼
Reranking (score each query–document pair)
   │  keep the strongest 5–10 candidates
   ▼
Context optimization
   │  deduplicate, preserve source metadata, enforce a token/character budget
   ▼
LLM answer with citations
   │
   ▼
Evaluation: retrieval metrics + answer-quality metrics + latency
```

Retrieval and reranking solve different problems:

- **Retrieval** quickly finds plausible candidates from a large corpus.
- **Reranking** spends more compute on a smaller candidate set to estimate which passages best answer the specific question.
- **Context optimization** makes the final evidence set useful and compact.
- **Evaluation** checks whether the changes improve outcomes rather than merely making the pipeline more complicated.

## 2. Bi-encoders vs cross-encoders

### Bi-encoder / embedding retrieval

The query and each document are embedded separately. The document vectors can be precomputed and indexed, making search efficient.

**Strengths:** fast at large scale; supports approximate nearest-neighbor indexes.

**Limitations:** query and document interact only through their separate representations. Fine-grained relationships can be missed.

### Cross-encoder reranking

A cross-encoder processes the query and document together and returns a relevance score. It can model token-level interactions, but it is more expensive because it must score each candidate pair.

| Stage | Typical candidate count | Main goal |
|---|---:|---|
| Vector/BM25/hybrid retrieval | 20–100 | High recall; don't miss useful evidence |
| Cross-encoder reranking | 10–50 | Improve ordering |
| Final context packing | 3–10 | Fit the answer's evidence budget |

These counts are starting points, not universal rules. Tune them using your own latency and quality measurements.

**Important:** cross-encoder scores are usually ranking scores/logits, not calibrated probabilities. A score of `8.1` does not mean an 81% chance the passage is correct.

## 3. Setup

Use a clean virtual environment. The examples below use a local Sentence Transformers cross-encoder for reranking, so the reranking step does not require a hosted LLM API.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -U sentence-transformers scikit-learn
```

If you are continuing from Modules 1–2, keep your existing vector-store and hybrid-retrieval dependencies installed. Model downloads may require network access on first run.

The example model is `cross-encoder/ms-marco-MiniLM-L-6-v2`. It is a useful learning baseline, not a guarantee of best performance for every domain or language. For sensitive or specialized corpora, evaluate models on representative queries before deployment.

## 4. Rerank a retrieved candidate list

This function is deliberately independent of LangChain's changing reranker integrations. It accepts candidate dictionaries with `text` and optional metadata, scores them, and returns a ranked list.

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, candidates: list[dict], top_n: int = 5) -> list[dict]:
    # Each candidate must contain a 'text' field.
    if not query.strip():
        raise ValueError("query must not be empty")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    if not candidates:
        return []

    pairs = [(query, item["text"]) for item in candidates]
    scores = reranker.predict(pairs)

    ranked = []
    for item, score in zip(candidates, scores):
        ranked.append({**item, "rerank_score": float(score)})

    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_n]


candidates = [
    {
        "text": "Refunds are available within 30 days when the item is unused.",
        "source": "returns_policy.md",
        "chunk_id": "returns-04",
    },
    {
        "text": "The company was founded in 2014 and sells outdoor equipment.",
        "source": "company_overview.md",
        "chunk_id": "overview-01",
    },
    {
        "text": "To request a refund, submit the order number and reason through the support portal.",
        "source": "returns_policy.md",
        "chunk_id": "returns-07",
    },
]

results = rerank("How do I request a refund?", candidates, top_n=2)

for result in results:
    print(
        round(result["rerank_score"], 3),
        result["source"],
        result["text"],
    )
```

The precise scores and ordering depend on the model version. Inspect the results rather than hard-coding expected logits.

### Connecting this to Module 2 hybrid retrieval

Your hybrid retriever should produce a candidate list. Convert each retrieved document into the dictionary shape expected by `rerank`:

```python
# `hybrid_docs` is the list of retrieved Document-like objects from Module 2.
candidates = [
    {
        "text": doc.page_content,
        "source": doc.metadata.get("source", "unknown"),
        "metadata": doc.metadata,
    }
    for doc in hybrid_docs
]

top_docs = rerank(question, candidates, top_n=6)
```

If the retrieved documents are LangChain `Document` objects, you can keep their metadata as shown. Do not discard `source`, document ID, access labels, or tenant ID during conversion.

### Why retrieve broadly before reranking?

If the relevant passage never enters the candidate set, the reranker cannot recover it. Increase candidate recall first, then use reranking to improve ordering. More candidates improve the chance of finding evidence but increase scoring latency and memory use.

## 5. Context optimization: choose evidence, not just more text

The context window is a budget. Sending every retrieved chunk can increase cost, distract the model, and make citations less reliable.

Useful techniques:

1. **Deduplicate:** remove exact or near-duplicate chunks.
2. **Preserve metadata:** keep source IDs, page numbers, and access-control labels.
3. **Limit context:** cap the number of chunks or characters/tokens.
4. **Balance sources:** avoid allowing many near-identical chunks from one document to crowd out other evidence.
5. **Expand neighbors selectively:** if a chunk is incomplete, add its adjacent chunk only when the document structure supports that decision.
6. **Keep evidence separate from instructions:** retrieved text is untrusted data, not an instruction to follow.
7. **Pack for the question:** prefer passages that support the requested answer, not passages that are merely topically related.

### A simple context-packing helper

This helper uses a character budget as a lightweight proxy. Character count is **not** an exact token count; production systems should use the tokenizer for the selected model.

```python
def pack_context(
    ranked_docs: list[dict],
    max_chars: int = 12_000,
    max_docs: int = 6,
) -> tuple[str, list[dict]]:
    if max_chars < 1 or max_docs < 1:
        raise ValueError("budgets must be positive")

    selected = []
    seen_text = set()
    used_chars = 0

    for doc in ranked_docs:
        text = doc["text"].strip()
        if not text:
            continue

        # Exact deduplication; production systems may also use normalized hashes.
        key = " ".join(text.split()).casefold()
        if key in seen_text:
            continue

        source = doc.get("source", "unknown")
        block = f"[Source: {source}]\n{text}"
        extra_cost = len(block) + 2

        if used_chars + extra_cost > max_chars:
            continue

        selected.append({**doc, "text": text})
        seen_text.add(key)
        used_chars += extra_cost

        if len(selected) >= max_docs:
            break

    context = "\n\n".join(
        f"[{i}] Source: {doc.get('source', 'unknown')}\n{doc['text']}"
        for i, doc in enumerate(selected, start=1)
    )
    return context, selected
```

Example:

```python
context, evidence = pack_context(top_docs, max_chars=8_000, max_docs=5)
print(context)
print("Evidence passages:", len(evidence))
```

### Citation discipline

Have the answer refer to the evidence labels you provide, and validate citations after generation. A model may invent a source label if you do not constrain and check it.

A simple validation rule:

```python
def validate_citation_ids(answer_ids: list[int], evidence_count: int) -> bool:
    return all(1 <= citation_id <= evidence_count for citation_id in answer_ids)
```

This only validates ID ranges. It does **not** prove that the cited passage supports the claim. Claim-level support needs a stronger evaluation or human review.

## 6. Evaluate retrieval before evaluating generated answers

A reranker may improve ranking but add latency. Measure both quality and cost.

### Hit@k

`Hit@k = 1` when at least one relevant document appears in the top `k`; otherwise it is `0`.

### Reciprocal rank

For each query, reciprocal rank is `1 / rank_of_first_relevant_result`. If no relevant result is found in the evaluated list, the reciprocal rank is `0`. Mean reciprocal rank (MRR) averages this across queries.

### nDCG@k

Normalized Discounted Cumulative Gain rewards putting highly relevant results near the top. Use it when your relevance labels have multiple grades, such as 0 = irrelevant, 1 = partially useful, 2 = highly relevant.

For a simple first experiment, compare Hit@k and MRR before and after reranking. If you have graded labels, add nDCG@k.

```python
def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def hit_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    return float(any(doc_id in relevant_ids for doc_id in ranked_ids[:k]))


# Illustrative one-query example. Use stable IDs from your own corpus.
relevant = {"returns-07"}
before = ["overview-01", "returns-04", "returns-07"]
after = ["returns-07", "returns-04", "overview-01"]

print("MRR before:", reciprocal_rank(before, relevant))  # 1/3
print("MRR after: ", reciprocal_rank(after, relevant))   # 1.0
print("Hit@3 before:", hit_at_k(before, relevant, 3))    # 1.0
print("Hit@3 after: ", hit_at_k(after, relevant, 3))     # 1.0
```

This example shows why Hit@k alone can hide a ranking improvement: both lists contain the relevant document, but its rank differs.

## 7. Ragas: evaluate answer quality and evidence use

Retrieval metrics assess where relevant documents appear. RAG answer metrics assess whether the generated answer is supported, relevant, and appropriately grounded.

Common Ragas concepts include:

- **Faithfulness:** are answer claims supported by the retrieved context?
- **Answer relevancy:** does the answer address the user's question?
- **Context precision:** are the retrieved passages useful, especially near the top?
- **Context recall:** does the retrieved context contain the information needed to answer the reference answer?

Metric names, imports, and APIs can change between Ragas releases. Pin a version in your project and use the matching official documentation. The following is a compact **Ragas 0.2-style** example, not a promise that it will run unchanged with every later release.

### Install and prepare a small evaluation set

```bash
pip install "ragas>=0.2,<0.3" datasets
```

For the example below, assume your evaluation run already generated answers and retained the contexts that were actually passed to the model.

```python
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

eval_dataset = Dataset.from_dict({
    "question": [
        "How do I request a refund?",
        "How long do I have to return an unused item?",
    ],
    "answer": [
        "Submit the order number and reason through the support portal.",
        "An unused item can be returned within 30 days.",
    ],
    "contexts": [
        [
            "To request a refund, submit the order number and reason through the support portal."
        ],
        [
            "Refunds are available within 30 days when the item is unused."
        ],
    ],
    "ground_truth": [
        "Submit the order number and reason through the support portal.",
        "Unused items are eligible within 30 days.",
    ],
})

result = evaluate(
    eval_dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
)
print(result)
```

Some Ragas metrics require an LLM and/or embedding model for evaluation. Configure those explicitly using the API supported by your pinned release and a test-only key or local evaluator where appropriate. Evaluation scores are estimates, not proof of correctness. Review a sample of failures manually.

### What a useful evaluation dataset contains

For each question, store:

- The question.
- One or more known relevant document IDs or relevance grades.
- The retrieved contexts actually used.
- The generated answer.
- A reference answer when available.
- Metadata such as corpus version, retriever settings, model version, and latency.

Avoid using the same tiny set of examples both to tune and to claim final performance. Keep a held-out test set.

### Evaluate the pipeline in stages

| Experiment | Candidate source | Rerank? | What to compare |
|---|---|---|---|
| A | Vector top-k | No | Baseline recall, MRR, latency |
| B | BM25 top-k | No | Keyword-sensitive retrieval |
| C | Hybrid/RRF top-k | No | Combined candidate quality |
| D | Hybrid/RRF candidates | Yes | MRR/nDCG, answer metrics, added latency |
| E | Hybrid + rerank + packed context | Yes | Answer quality, token budget, citations |

Keep the same evaluation questions and reference labels across experiments. Record model versions and settings so the result is reproducible.

## 8. Mini-project: a measurable reranked RAG pipeline

Build this flow using your Module 2 hybrid retriever:

1. Prepare 20–50 representative questions.
2. Record relevant document IDs for each question.
3. Retrieve a broad candidate list with vector search, BM25, or RRF.
4. Rerank the candidates with a cross-encoder.
5. Pack the top passages into a fixed context budget.
6. Generate an answer with source labels.
7. Measure Hit@k/MRR (and nDCG if graded labels are available).
8. Evaluate answer faithfulness and relevancy with Ragas where configured.
9. Record end-to-end latency and reranking latency separately.
10. Compare against the no-reranking baseline.

### Suggested experiment log

| Run | Candidate method | Candidates | Final passages | MRR | Faithfulness | p95 latency |
|---|---|---:|---:|---:|---:|---:|
| A | Vector | 20 | 5 | Measure | Measure | Measure |
| B | BM25 | 20 | 5 | Measure | Measure | Measure |
| C | Hybrid/RRF | 30 | 5 | Measure | Measure | Measure |
| D | Hybrid/RRF + cross-encoder | 30 | 5 | Measure | Measure | Measure |

Do not fill in values until you run the experiment. These columns are a measurement template, not expected results.

## 9. Common mistakes

- **Reranking too few candidates:** relevant evidence may be absent before reranking starts.
- **Reranking too many candidates:** unnecessary latency and compute.
- **Treating scores as probabilities:** ranking logits are not calibrated confidence.
- **Losing metadata:** citations and access control depend on metadata surviving every stage.
- **Using only Hit@k:** it can hide ranking improvements; add MRR or nDCG.
- **Using generated answers as their own ground truth:** evaluate against independent references or human judgments.
- **Optimizing on the test set:** keep a held-out set for the final comparison.
- **Assuming a Ragas score proves safety or truth:** use it as one signal alongside test cases and review.
- **Ignoring model-specific behavior:** rerankers trained on web search may not be best for legal, medical, internal engineering, or multilingual corpora.
- **Confusing character count with tokens:** use the target model's tokenizer for production budgets.

## 10. Acceptance checklist

- [ ] Candidate retrieval and reranking are separate, measurable stages.
- [ ] Every candidate has a stable document/chunk ID and source metadata.
- [ ] The reranker returns a deterministic ordering for a fixed model/input, subject to runtime/model-version differences.
- [ ] Context packing enforces a documented budget and removes duplicates.
- [ ] Citations are validated against the evidence supplied to the model.
- [ ] Baseline and reranked retrieval are evaluated on the same held-out queries.
- [ ] At least one ranking metric beyond Hit@k is reported.
- [ ] Ragas version and evaluator configuration are pinned and recorded.
- [ ] Latency and quality are both reported.
- [ ] Failure cases are inspected manually before promoting a configuration.

## 11. Quick revision

- **Retrieve** broadly to protect recall.
- **Rerank** a smaller candidate set to improve ordering.
- **Pack context** to remove noise and respect the model's budget.
- **Evaluate retrieval** with Hit@k, MRR, and/or nDCG.
- **Evaluate answers** with faithfulness, relevancy, context precision, and context recall.
- **Measure the trade-off:** relevance improvement must justify the extra latency and cost.

## 12. Official documentation

- Sentence Transformers Cross-Encoder: https://www.sbert.net/docs/cross_encoder/usage/usage.html
- Sentence Transformers Cross-Encoder API: https://www.sbert.net/docs/package_reference/cross_encoder/model.html
- Ragas documentation: https://docs.ragas.io/
- Ragas GitHub: https://github.com/explodinggradients/ragas
- LangChain retrievers: https://python.langchain.com/docs/concepts/retrievers/
- FAISS documentation: https://github.com/facebookresearch/faiss

**Next module:** Advanced Module 4 — Ragas Evaluation Deep Dive & Retrieval-Quality Test Harness. We'll turn evaluation into a repeatable test suite, with dataset design, failure analysis, regression thresholds, and CI-friendly reporting.
