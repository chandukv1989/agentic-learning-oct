# Advanced Module 1 — Advanced Chunking, Embedding Mathematics & FAISS
## Fast learning guide with concepts, runnable code, and a mini-project

> **Goal:** understand how text becomes vectors, how chunking changes retrieval quality, how FAISS indexes vectors, and how to test whether retrieval is finding useful evidence.
>
> **Prerequisites:** the basic RAG, embeddings, and text-splitting concepts from Quick-Learning Module 3.
>
> **Scope:** this guide goes deeper than introductory RAG. It does not repeat how to build a basic chatbot.

---

## 1. The retrieval pipeline we are building

```text
Source documents
      |
      v
Structure-aware chunking
      |
      v
Embedding model converts chunks to vectors
      |
      v
FAISS indexes vectors
      |
      v
Question -> query embedding
      |
      v
Nearest-neighbor search
      |
      v
Top-k chunks + metadata
      |
      v
Evaluation: did we retrieve the right evidence?
```

There are two distinct quality questions:

1. **Representation:** do the embeddings place semantically related text near each other?
2. **Retrieval:** does the index return the chunks that contain the evidence needed for the question?

A vector database cannot recover evidence that was discarded during ingestion, split badly, or represented poorly by the embedding model.

## 2. Embeddings and vector math

An embedding model maps text to a numeric vector, for example:

```text
"Reset my password"
        |
        v
[0.12, -0.08, 0.44, ...]
```

The vector's dimensions encode learned patterns. They are not usually human-readable labels, and you should not assume a particular dimension corresponds to a particular concept.

### 2.1 Cosine similarity

Cosine similarity compares the direction of two vectors:

\[
\operatorname{cosine}(a,b)=\frac{a\cdot b}{\|a\|\|b\|}
\]

- Values closer to `1` indicate similar directions.
- Values near `0` indicate little directional similarity.
- Values closer to `-1` indicate opposite directions.

For many text-embedding models, cosine similarity is a useful measure, but it is not a universal relevance score. The embedding model and retrieval task matter.

### 2.2 Dot product and normalization

The dot product is:

\[
a\cdot b=\sum_i a_i b_i
\]

If both vectors are unit-normalized, dot product equals cosine similarity. If vectors are not normalized, vector magnitude also affects the dot product.

### 2.3 Tiny math example

This example uses made-up vectors to illustrate the math. It does not represent a real embedding model.

```python
import numpy as np

a = np.array([1.0, 0.0])
b = np.array([0.8, 0.6])
c = np.array([0.0, 1.0])

def cosine_similarity(x, y):
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector")
    return float(np.dot(x, y) / denominator)

print("a vs b:", cosine_similarity(a, b))  # 0.8
print("a vs c:", cosine_similarity(a, c))  # 0.0
```

**Key idea:** vector search ranks candidates using a geometric measure. That ranking is a proxy for relevance—not proof that a chunk answers the question.

## 3. Chunking is a retrieval design decision

A chunk is the unit that the retriever returns. Chunking determines which facts can be found together.

Consider a policy document:

```text
Section: Leave
Employees receive 20 days of annual leave.
Unused leave can carry over for up to 5 days.
The carry-over must be used by March 31.
```

If this becomes three tiny chunks, the question “How much leave can be carried over, and by when?” may retrieve only one half of the answer. If it becomes one huge chunk containing many unrelated sections, retrieval can become less precise.

### Common chunking strategies

| Strategy | Good fit | Main risk |
|---|---|---|
| Fixed-size character chunks | Quick baseline | Can split sentences, tables, or concepts |
| Recursive text splitting | General prose with paragraph boundaries | Still does not understand semantic meaning |
| Structure-aware splitting | Markdown, HTML, code, headings, or documents with sections | Requires format-aware parsing |
| Semantic chunking | Content whose topic boundaries matter | More complex and often more expensive |
| Parent-child retrieval | Need small retrieval units with broader surrounding context | More metadata and retrieval logic |

Start with recursive splitting as a baseline. Introduce more advanced methods only when an evaluation set demonstrates a real problem.

## 4. Create a local project

Use Python 3.10+ and a virtual environment.

```bash
mkdir advanced-rag-faiss
cd advanced-rag-faiss
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install langchain-core langchain-community langchain-text-splitters langchain-openai faiss-cpu numpy
```

Configure your embedding API key through an environment variable:

```bash
# macOS / Linux
export OPENAI_API_KEY="your-key"

# Windows PowerShell
# $env:OPENAI_API_KEY="your-key"
```

Do not commit the key to source control. The example uses a hosted embedding model; embedding calls may incur cost. If you prefer local embeddings, you can replace the embedding integration with a supported local embedding model, while keeping the rest of the pipeline similar.

## 5. Build a small, reproducible corpus

Create `advanced_rag_faiss.py`:

```python
from langchain_core.documents import Document

documents = [
    Document(
        page_content=(
            "Employees receive 20 days of annual leave each calendar year. "
            "Unused leave may carry over for up to 5 days. "
            "Carried-over leave must be used by March 31."
        ),
        metadata={"source": "leave-policy", "section": "Annual leave"},
    ),
    Document(
        page_content=(
            "Password resets are available through the account recovery page. "
            "If recovery fails, contact the IT service desk."
        ),
        metadata={"source": "it-handbook", "section": "Password recovery"},
    ),
    Document(
        page_content=(
            "Expense claims must be submitted within 30 days of the purchase. "
            "Receipts are required for claims above 25 currency units."
        ),
        metadata={"source": "expenses-policy", "section": "Submission deadlines"},
    ),
    Document(
        page_content=(
            "A manager approves annual leave requests. "
            "Requests longer than 10 consecutive working days also require "
            "department-head approval."
        ),
        metadata={"source": "leave-policy", "section": "Approvals"},
    ),
]
```

This small corpus is intentionally easy to inspect. For a real evaluation, use enough documents to include relevant results, hard negatives, similar wording, and questions that cannot be answered from the corpus.

## 6. Compare chunking configurations

Add this to the same file:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)

small_chunks = split_documents(documents, chunk_size=180, chunk_overlap=30)
large_chunks = split_documents(documents, chunk_size=500, chunk_overlap=60)

print("Small-chunk count:", len(small_chunks))
print("Large-chunk count:", len(large_chunks))

for chunk in small_chunks:
    print(
        chunk.metadata.get("source"),
        chunk.metadata.get("start_index"),
        repr(chunk.page_content),
    )
```

Inspect the output rather than assuming the settings are good.

### What to observe

- Does a chunk contain a complete rule or split the rule in half?
- Can the chunk be understood without the previous chunk?
- Are headings and source metadata retained?
- Does overlap repeat lots of text?
- Does the chunk combine unrelated topics?

The character settings above are for demonstration, not universal recommendations. Character count is not token count, and the ideal chunk size depends on document type, embedding model, retrieval task, and generation context budget.

## 7. Create a FAISS vector index

FAISS is a library for efficient similarity search over dense vectors. It is commonly used locally and can be useful for experiments, prototypes, and some production architectures. It is not a complete multi-tenant vector database or document-permission system by itself.

Add the following after the corpus and chunking code:

```python
import os

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Set OPENAI_API_KEY before running this example.")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

chunks = split_documents(
    documents,
    chunk_size=350,
    chunk_overlap=50,
)

vector_store = FAISS.from_documents(chunks, embeddings)
```

Search for evidence:

```python
question = "How many days of unused leave can carry over, and when must it be used?"

results = vector_store.similarity_search_with_score(question, k=3)

for rank, (doc, distance) in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print(f"Distance: {distance:.4f}")
    print(f"Metadata: {doc.metadata}")
    print(doc.page_content)
```

### Important: understand the score

For the standard LangChain FAISS setup, `similarity_search_with_score` returns the underlying FAISS distance. With the common default L2 configuration, a **lower distance is better**. It is not a cosine similarity percentage.

Score behavior depends on the index and configuration. Do not compare raw scores from different embedding models, indexes, or distance metrics as if they were interchangeable. Use the documented relevance-score method when you need a normalized relevance score, and validate thresholds against your own dataset.

## 8. Save and reload the index

For a small local experiment:

```python
vector_store.save_local("faiss_leave_index")

# Reload only an index you created or otherwise trust.
loaded_store = FAISS.load_local(
    "faiss_leave_index",
    embeddings,
    allow_dangerous_deserialization=True,
)

print(loaded_store.similarity_search(
    "Who approves long annual leave requests?",
    k=2,
))
```

**Security warning:** enabling dangerous deserialization can execute code if the stored artifact is maliciously crafted. Only load trusted files created by your own application, and protect the index files from tampering. Never load an arbitrary uploaded or downloaded FAISS artifact with this setting enabled.

FAISS persistence stores the index and associated document metadata locally. It does not automatically provide a secure shared service, distributed coordination, tenant authorization, or a managed update pipeline.

## 9. Build a simple retrieval evaluation

A working demo is not evidence that the retriever is good. Create test questions with known relevant source IDs.

Add this helper:

```python
def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")
    top_ids = retrieved_ids[:k]
    return sum(item in relevant_ids for item in top_ids) / len(top_ids)


def recall_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant_ids:
        return 0.0
    top_ids = set(retrieved_ids[:k])
    return len(top_ids & relevant_ids) / len(relevant_ids)
```

Example evaluation loop:

```python
evaluation_cases = [
    {
        "question": "How many days can carry over, and by when?",
        "relevant_sources": {"leave-policy"},
    },
    {
        "question": "Where can I reset my password?",
        "relevant_sources": {"it-handbook"},
    },
    {
        "question": "When must expense claims be submitted?",
        "relevant_sources": {"expenses-policy"},
    },
]

for case in evaluation_cases:
    retrieved_docs = vector_store.similarity_search(case["question"], k=3)
    retrieved_sources = [doc.metadata["source"] for doc in retrieved_docs]

    p_at_3 = precision_at_k(
        retrieved_sources, case["relevant_sources"], k=3
    )
    r_at_3 = recall_at_k(
        retrieved_sources, case["relevant_sources"], k=3
    )

    print("\nQuestion:", case["question"])
    print("Retrieved:", retrieved_sources)
    print(f"Precision@3: {p_at_3:.2f}")
    print(f"Recall@3: {r_at_3:.2f}")
```

This starter evaluation uses source-level relevance labels and may count multiple chunks from the same source more than once. For more rigorous evaluation, assign unique chunk IDs or relevant chunk IDs, deduplicate appropriately, and have a knowledgeable reviewer label the evidence needed to answer each question.

Also include:
- questions that require two pieces of evidence;
- questions whose answers are absent;
- confusing near-match documents;
- exact identifiers and names;
- different phrasing for the same intent.

## 10. Mini-project: chunking experiment

Turn the example into a small experiment.

### Objective

Find which chunking configuration gives the best retrieval results on your evaluation set.

### Experiment matrix

| Run | Chunk size | Overlap | What to inspect |
|---|---:|---:|---|
| A | 180 | 30 | Smaller, targeted chunks |
| B | 350 | 50 | Middle baseline |
| C | 600 | 80 | Larger context chunks |

For each run:

1. Split the same source documents.
2. Build a new FAISS index using the same embedding model.
3. Run the same evaluation questions.
4. Record precision@k, recall@k, retrieved chunk text, and latency.
5. Inspect misses manually.
6. Select settings based on evidence, not intuition alone.

Use a table such as:

| Run | Precision@3 | Recall@3 | Average latency | Observed failure |
|---|---:|---:|---:|---|
| A | Fill in | Fill in | Fill in | Fill in |
| B | Fill in | Fill in | Fill in | Fill in |
| C | Fill in | Fill in | Fill in | Fill in |

Do not fill in these values before running the experiment. Results depend on the actual model, corpus, and environment.

### Acceptance checklist

- [ ] Index builds successfully from the same source corpus.
- [ ] Every chunk preserves its source metadata.
- [ ] Search returns the expected document for each straightforward test query.
- [ ] Missing-evidence questions are included in the evaluation set.
- [ ] Chunk configurations are compared on the same questions.
- [ ] No secret is committed to source control.
- [ ] Saved indexes are loaded only from trusted storage.
- [ ] Results and known limitations are recorded.

## 11. Common mistakes and fixes

| Mistake | Why it fails | Better approach |
|---|---|---|
| Assuming a high vector score means a correct answer | Scores represent a metric, not guaranteed relevance | Inspect results and evaluate against labeled evidence |
| Using one chunk size for every corpus | Documents and tasks have different structure | Compare several settings on a fixed evaluation set |
| Splitting tables or policy rules across chunks | Critical context can be lost | Use structure-aware parsing and preserve headings |
| Increasing top-k without evaluation | More noise can enter the context | Tune top-k against retrieval and answer quality |
| Comparing scores from different embedding models directly | Score scales and geometry can differ | Evaluate each configuration independently |
| Treating FAISS as a complete database | It does not supply all operational and authorization features | Add storage, lifecycle, and security controls as required |
| Loading arbitrary serialized indexes | Dangerous deserialization can execute malicious content | Load only trusted, integrity-protected artifacts |
| Evaluating only easy questions | Results look better than real-world behavior | Include hard negatives, multi-evidence questions, and unanswerable queries |

## 12. What to learn next

**Advanced Module 2 — Query Transformation, Hybrid Search & Routing**

That guide will add:
- query rewriting and decomposition;
- multiple retrievers and routing;
- BM25 keyword search combined with vector search;
- rank fusion;
- a comparison of retrieval strategies using the evaluation set built here.

The aim is to reuse the same corpus and evaluation mindset rather than starting another unrelated demo.

## 13. Quick revision

- **Embedding:** a learned vector representation of text.
- **Cosine similarity:** compares vector direction.
- **Dot product:** affected by vector magnitude unless vectors are normalized.
- **Chunking:** determines what evidence can be retrieved together.
- **FAISS:** indexes vectors for similarity search; it is not a complete authorization layer.
- **Top-k:** number of candidates returned, which must be tuned.
- **Precision@k:** fraction of top-k results judged relevant.
- **Recall@k:** fraction of known relevant results found.
- **Distance vs similarity:** know which metric your index returns and which direction is better.
- **Best practice:** measure retrieval before changing prompts or the generation model.

## 14. Documentation

- FAISS: https://github.com/facebookresearch/faiss
- LangChain FAISS integration: https://python.langchain.com/docs/integrations/vectorstores/faiss/
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings
- NumPy: https://numpy.org/doc/

---

**Advanced Module 1 complete.** Keep this guide alongside Quick-Learning Module 3; use the quick module for the baseline and this guide for retrieval engineering and evaluation.
