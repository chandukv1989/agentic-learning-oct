# Advanced Module 2 — Query Transformation, Hybrid Search & Routing
## Fast learning guide with concepts, practical code, and a retrieval mini-project

> **Goal:** improve retrieval when a user's wording differs from the source, combine semantic and keyword search, merge rankings, and route questions to the best retrieval strategy.
>
> **Prerequisite:** Advanced Module 1. This guide reuses its corpus, chunking, and evaluation ideas rather than rebuilding basic RAG.

---

## 1. Why a single retriever is not enough

Vector search is strong at semantic similarity, but it can miss exact identifiers, product codes, error strings, or rare names. Keyword search is strong at exact terms, but may miss paraphrases.

Example:

- Source: `Error SN-4821 occurs when the session token expires.`
- Question: `Why does SN-4821 appear?` — exact keyword matching can work well.
- Question: `Why does my login stop working after some time?` — semantic retrieval may work better.

A robust retrieval pipeline may use both and merge the results.

```text
Question
   |
   +----------------------+
   |                      |
   v                      v
Vector retriever       BM25 keyword retriever
   |                      |
   +----------+-----------+
              v
         Rank fusion
              |
              v
      Optional reranking
              |
              v
      Evidence for answer
```

Hybrid retrieval is not automatically better. Measure it against a fixed evaluation set.

## 2. Query transformation patterns

Query transformation changes how a question is represented for retrieval. It should preserve the user's intent rather than silently change the question.

### Pattern A — Query rewriting

Turn conversational wording into a standalone search query.

User: `What about its expiry?`

Context: previous discussion was about a session token.

Rewritten query: `When does the session token expire?`

This is especially useful for follow-up questions with pronouns or missing context.

### Pattern B — Query expansion

Add synonyms, alternate terminology, or likely domain terms.

Original: `login issue`

Expanded terms: `authentication failure`, `session timeout`, `sign-in error`.

Expansion can improve recall but can also introduce noise. Preserve the original query alongside expansions.

### Pattern C — Multi-query retrieval

Generate a small number of meaningfully different search queries, retrieve results for each, then deduplicate and fuse the rankings.

Useful when one question can be expressed in multiple ways. It costs more retrieval work and potentially more LLM calls.

### Pattern D — Query decomposition

Split a multi-part question into answerable subquestions.

Question: `Who approved the change, and what was the rollback plan?`

Subquestions:
1. Who approved the change?
2. What rollback plan was documented?

Retrieve evidence for each part, then check that both parts have support before answering.

### Pattern E — Routing

Select a retrieval method or data source based on the question:
- exact error code → keyword search;
- conceptual question → vector search;
- mixed query → hybrid search;
- relational question → graph/database tool;
- structured numeric fact → SQL or deterministic calculation.

Routing should be explicit and testable. Do not let an unconstrained model choose arbitrary tools or destinations.

## 3. Build a BM25 + FAISS hybrid retriever

Install dependencies:

```bash
pip install langchain-community rank-bm25 faiss-cpu langchain-openai langchain-core
```

Use the `documents` and `chunks` from Advanced Module 1. For a standalone experiment, the following compact corpus can be used:

```python
from langchain_core.documents import Document

docs = [
    Document(
        page_content="Error SN-4821 occurs when the session token expires.",
        metadata={"source": "auth-runbook", "id": "d1"},
    ),
    Document(
        page_content="To reset a password, open the account recovery page.",
        metadata={"source": "account-help", "id": "d2"},
    ),
    Document(
        page_content="Session expiry signs a user out after a configured period of inactivity.",
        metadata={"source": "auth-policy", "id": "d3"},
    ),
    Document(
        page_content="Expense claims must be filed within 30 days of purchase.",
        metadata={"source": "expense-policy", "id": "d4"},
    ),
]
```

### 3.1 Vector retriever

```python
import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY before running.")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(docs, embeddings)
vector_retriever = vector_store.as_retriever(search_kwargs={"k": 3})
```

### 3.2 BM25 keyword retriever

```python
from langchain_community.retrievers import BM25Retriever

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 3
```

BM25 ranks documents using term statistics. It often helps for rare words and exact identifiers. Tokenization and text normalization still matter; test it with your language, code snippets, and document formats.

### 3.3 Run both

```python
question = "Why does error SN-4821 appear?"

vector_docs = vector_retriever.invoke(question)
keyword_docs = bm25_retriever.invoke(question)

print("VECTOR:")
for doc in vector_docs:
    print(doc.metadata["id"], doc.page_content)

print("\nBM25:")
for doc in keyword_docs:
    print(doc.metadata["id"], doc.page_content)
```

Compare the returned documents. Avoid judging the systems only by whether one example happened to return the desired result.

## 4. Fuse rankings with Reciprocal Rank Fusion (RRF)

The two retrievers may return different score scales. Do not add raw BM25 scores to raw vector distances. Rank fusion avoids that problem by using rank positions.

A common RRF formula is:

\[
\operatorname{RRF}(d)=\sum_{r \in R}\frac{1}{k_0+\operatorname{rank}_r(d)}
\]

Here, \(k_0\) is a smoothing constant (often around 60); \(R\) is the set of ranked result lists. Rank 1 is the highest-ranked result.

Simple implementation:

```python
def reciprocal_rank_fusion(result_lists, rank_constant=60):
    scores = {}
    doc_by_id = {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            doc_id = doc.metadata["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )
            doc_by_id[doc_id] = doc

    ordered_ids = sorted(scores, key=scores.get, reverse=True)
    return [(doc_by_id[doc_id], scores[doc_id]) for doc_id in ordered_ids]
```

Use it:

```python
fused = reciprocal_rank_fusion([vector_docs, keyword_docs])

for doc, score in fused:
    print(f"{doc.metadata['id']} RRF={score:.5f}: {doc.page_content}")
```

For robust systems:
- assign stable unique document/chunk IDs;
- deduplicate repeated chunks before final context construction;
- tune the number of candidates retrieved from each source;
- consider weighted RRF only if evaluation supports it;
- rerank fused candidates when ranking quality needs further improvement.

## 5. Query decomposition and result coverage

For a question with multiple parts, retrieving one strong chunk may not be enough.

Example:

`What caused the authentication error, and how should the user resolve it?`

Possible subqueries:
1. `What causes error SN-4821?`
2. `How can a user restore an expired session or sign in again?`

A simple explicit decomposition can be coded without an LLM:

```python
subqueries = [
    "What causes error SN-4821?",
    "How can a user restore an expired session or sign in again?",
]

candidate_lists = [
    reciprocal_rank_fusion([
        vector_retriever.invoke(query),
        bm25_retriever.invoke(query),
    ])
    for query in subqueries
]
```

For a general-purpose system, an LLM can propose subqueries, but validate their number, length, and relationship to the original question. Keep the original query in the retrieval set to avoid losing the user's intended wording.

A useful answer check is to map each requested part to at least one supporting source. If a part has no evidence, say so instead of inventing an answer.

## 6. Query rewriting with LangChain

A lightweight rewriting chain can turn a follow-up into a standalone query. This example uses chat history as text; in a production system, keep a structured message history and control how much history is included.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

rewrite_prompt = ChatPromptTemplate.from_template("""
Rewrite the latest user question as one standalone search query.
Preserve the original intent, names, dates, identifiers, and constraints.
Do not answer the question. Do not add facts.
If it is already standalone, return it unchanged.

Conversation context:
{history}

Latest question:
{question}

Standalone search query:
""")

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

standalone_query = rewrite_chain.invoke({
    "history": "We were discussing session-token expiration.",
    "question": "What about its expiry?",
})

print(standalone_query)
```

For sensitive or high-stakes questions, inspect rewritten queries and preserve the original question for auditability. A rewriting model can misunderstand context.

## 7. Basic routing pattern

Start with deterministic rules when possible. They are transparent, inexpensive, and easy to test.

```python
def choose_retriever(question: str) -> str:
    q = question.lower()

    if "sn-" in q or "error code" in q or "stack trace" in q:
        return "keyword"
    if "compare" in q or "and also" in q or "both" in q:
        return "hybrid"
    return "vector"


def retrieve(question: str):
    route = choose_retriever(question)

    if route == "keyword":
        return bm25_retriever.invoke(question)

    if route == "hybrid":
        vector_docs = vector_retriever.invoke(question)
        keyword_docs = bm25_retriever.invoke(question)
        return [doc for doc, _ in reciprocal_rank_fusion(
            [vector_docs, keyword_docs]
        )]

    return vector_retriever.invoke(question)
```

This is an illustrative router, not a universal classifier. The rules are deliberately simple. For a real corpus, define route categories from actual query patterns, create labeled test queries, and measure routing accuracy. A learned or LLM-based router should have an explicit allowed-route schema and a safe default.

## 8. Evaluate vector-only vs BM25 vs hybrid

Use a fixed set of questions and manually label the relevant document IDs.

```python
test_cases = [
    {
        "question": "Why does error SN-4821 occur?",
        "relevant": {"d1"},
    },
    {
        "question": "How do I reset my password?",
        "relevant": {"d2"},
    },
    {
        "question": "What happens when a session expires?",
        "relevant": {"d3", "d1"},
    },
]
```

A simple hit-rate-at-k function:

```python
def hit_at_k(retrieved_docs, relevant_ids, k):
    top_ids = {doc.metadata["id"] for doc in retrieved_docs[:k]}
    return float(bool(top_ids & relevant_ids))
```

Evaluate each method:

```python
methods = {
    "vector": lambda q: vector_retriever.invoke(q),
    "bm25": lambda q: bm25_retriever.invoke(q),
    "hybrid": lambda q: [
        doc for doc, _ in reciprocal_rank_fusion([
            vector_retriever.invoke(q),
            bm25_retriever.invoke(q),
        ])
    ],
}

for name, search_fn in methods.items():
    scores = []
    for case in test_cases:
        results = search_fn(case["question"])
        scores.append(hit_at_k(results, case["relevant"], k=3))
    print(f"{name}: hit@3 = {sum(scores) / len(scores):.2f}")
```

This toy metric measures whether at least one relevant source appears in the top three. It does not measure whether all evidence required for a multi-part answer was retrieved. Add recall@k, MRR, or nDCG and assess answer grounding as the project matures.

Do not assume hybrid wins. It may improve exact-identifier queries but add irrelevant results for other query types. The evaluation set should determine whether the extra complexity is justified.

## 9. Mini-project: build a retrieval router

### Requirements

1. Index a corpus containing prose, exact identifiers, and policy rules.
2. Implement a vector retriever and BM25 retriever.
3. Add RRF fusion with stable IDs.
4. Add a simple routing function.
5. Create at least 15 test queries:
   - 5 exact identifiers or error codes;
   - 5 semantic/paraphrase queries;
   - 3 multi-part questions;
   - 2 unanswerable questions.
6. Record hit@k and recall@k for each retrieval method.
7. Inspect failures and explain which method failed and why.

### Acceptance checklist

- [ ] Both retrievers return source metadata.
- [ ] RRF combines results without mixing raw score scales.
- [ ] Duplicate IDs are handled consistently.
- [ ] The router uses only allowed routes.
- [ ] Original and transformed queries can be logged safely.
- [ ] Evaluation uses the same query set for all methods.
- [ ] No claim that hybrid search is better is made without measurements.
- [ ] Questions with missing evidence do not produce fabricated answers.

## 10. Common mistakes

| Mistake | Why it fails | Better approach |
|---|---|---|
| Using only vector search for error codes | Rare exact strings may be poorly represented semantically | Add keyword retrieval and evaluate |
| Using only keyword search for paraphrases | Relevant documents may use different vocabulary | Add vector retrieval |
| Adding raw BM25 scores to vector distances | Scores are on incompatible scales | Use rank fusion or a calibrated method |
| Generating too many alternate queries | Adds cost and noisy results | Limit query count and measure recall/latency |
| Rewriting away an identifier | Can lose the strongest retrieval clue | Preserve identifiers and include original query |
| Routing with an unconstrained agent | Can choose inappropriate tools or sources | Use allowlisted routes and explicit validation |
| Measuring only hit@k | A single relevant chunk may not answer every part | Add recall and multi-evidence evaluation |
| Assuming hybrid search always wins | More candidates can mean more noise | Compare all methods on the same test set |

## 11. Quick revision

- **Query rewriting:** convert a contextual follow-up into a standalone query.
- **Query expansion:** add alternate terms to improve recall.
- **Query decomposition:** split a multi-part question into subqueries.
- **Vector search:** useful for semantic similarity.
- **BM25:** useful for exact terms and keyword overlap.
- **Hybrid search:** combines different retrieval signals.
- **RRF:** merges rankings without adding incomparable raw scores.
- **Routing:** selects a retriever or data source using explicit rules.
- **Evaluation:** determines whether added complexity improves the target workload.

## 12. Official documentation

- LangChain retrievers: https://python.langchain.com/docs/concepts/retrievers/
- LangChain BM25 integration: https://python.langchain.com/docs/integrations/retrievers/bm25/
- LangChain FAISS integration: https://python.langchain.com/docs/integrations/vectorstores/faiss/
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings

---

**Advanced Module 2 complete.** Next: **Advanced Module 3 — Reranking, Context Optimization & Ragas Evaluation**, including how to evaluate the full retrieval pipeline rather than only inspecting a few search results.
