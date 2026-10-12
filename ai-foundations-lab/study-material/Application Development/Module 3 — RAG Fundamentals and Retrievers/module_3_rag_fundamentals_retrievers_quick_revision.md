# Module 3 — RAG Fundamentals and Retrievers
## Quick-learning notes with practical Python examples

**Goal:** Understand how Retrieval-Augmented Generation (RAG) works, build a document index, retrieve relevant evidence, and compare retriever strategies.

> **RAG in one line:** Retrieve relevant information from a knowledge source, then give that evidence to an LLM to help it answer the user's question. RAG does not automatically guarantee truth; retrieval and answer quality must be evaluated.

---

## 1. Why RAG?

An LLM's built-in knowledge may be incomplete, out of date, or unrelated to your private documents. RAG lets an application provide relevant external information at question time.

Typical uses:
- Chat with PDFs, policies, manuals, and internal documentation
- Ask questions about product or support knowledge bases
- Search technical documentation
- Summarize relevant evidence with source citations
- Build domain-specific assistants without retraining model weights

### RAG vs fine-tuning vs long context

| Approach | Best for | Main trade-off |
|---|---|---|
| RAG | Facts in documents that change or need citations | Requires good indexing and retrieval |
| Fine-tuning | Teaching behavior, format, style, or task patterns | Needs training data and an evaluation/training workflow; does not automatically provide current facts |
| Long context | Small enough source sets that fit in a model's context | Can be expensive/slow; long input may still be poorly used |
| Tools/API calls | Live or structured data such as current account status | Requires tool/API integration and permission controls |

RAG and fine-tuning are not mutually exclusive. Fine-tuning can teach a model how to behave, while RAG supplies current or private evidence.

## 2. RAG architecture

```text
                 INDEXING (usually offline)
Documents -> Load -> Clean -> Split into chunks
                         -> Embed chunks -> Vector store

                 QUESTION TIME
User question -> Embed/search -> Relevant chunks
                                -> Prompt + context -> LLM
                                -> Answer + source references
```

Two distinct workflows matter:

**Indexing:** prepares and stores the knowledge.

**Retrieval and generation:** finds evidence for a specific question and asks the model to answer from it.

Do not rebuild the entire index on every question. Update it when source documents change.

## 3. Key concepts

| Concept | Meaning |
|---|---|
| Document | Text plus metadata, such as source, page, or ID |
| Chunk | Smaller segment of a document |
| Embedding | Numeric vector representing text meaning |
| Vector store | Stores vectors and associated document content/metadata |
| Similarity search | Finds vectors close to a query vector |
| Retriever | Component that returns relevant documents for a query |
| Top-k | Number of candidate documents returned |
| Metadata filter | Restricts search to matching sources, users, dates, or categories |
| Reranking | Reorders retrieved candidates using a relevance model or scoring step |
| Grounding | Using supplied evidence to support an answer |
| Citation | Reference linking an answer to a source passage |

## 4. Install packages and prepare a project

Example packages for the Chroma + OpenAI path:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

pip install python-dotenv langchain-core langchain-openai langchain-community langchain-text-splitters langchain-chroma pypdf
```

Store the API key in `.env`:

```dotenv
OPENAI_API_KEY=replace_with_your_key
```

Add `.env`, `.venv/`, `__pycache__/`, and `*.pyc` to `.gitignore`. Never commit keys.

Example project layout:

```text
rag-demo/
├── .env
├── data/
│   └── handbook.pdf
├── build_index.py
├── ask.py
└── chroma_db/
```

Create `data/handbook.pdf` using a document you are allowed to process. PDF extraction may fail on scanned/image-only pages; those require OCR.

## 5. Load documents

LangChain document loaders generally return `Document` objects with `page_content` and `metadata`.

### Load a PDF

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/handbook.pdf")
documents = loader.load()

print("Pages loaded:", len(documents))
print(documents[0].metadata)
print(documents[0].page_content[:500])
```

A PDF loader commonly returns one document per page. The exact metadata depends on the loader.

### Load a text file

```python
from langchain_community.document_loaders import TextLoader

documents = TextLoader(
    "data/handbook.txt",
    encoding="utf-8",
).load()
```

### Load a web page

Web loading depends on the page structure and current loader support. Check whether content is accessible and whether you have permission to retrieve it. For dynamic websites, a simple HTML loader may not capture the rendered content.

## 6. Chunking: split documents intelligently

Models have context limits. Chunking also helps retrieve only the most relevant parts of a long source.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120,
    add_start_index=True,
)

chunks = splitter.split_documents(documents)

print("Chunks:", len(chunks))
print(chunks[0].metadata)
print(chunks[0].page_content[:300])
```

### Chunk-size intuition

- **Too small:** loses context; answers may miss definitions or conditions.
- **Too large:** includes irrelevant material and makes precise retrieval harder.
- **Overlap:** preserves context across boundaries, but too much overlap creates duplicates and extra cost.

`chunk_size` and `chunk_overlap` are measured in characters by this splitter, not tokens. Start with a reasonable baseline, then evaluate against real questions. There is no universally correct chunk size.

### Preserve metadata

Useful metadata includes:
- `source` or document ID
- page number
- section/title
- tenant or access-control scope
- last-updated timestamp
- source type

Do not drop access-control metadata. In multi-user applications, filter at retrieval time and enforce authorization in trusted application code.

## 7. Embeddings and vector stores

An embedding model converts text into a vector. Texts with similar meanings may have nearby vectors in the embedding space.

For example, “How can I reset my password?” may be semantically related to a document titled “Account credential recovery” even though the wording differs.

### Create embeddings and index chunks with Chroma

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="handbook",
    persist_directory="./chroma_db",
)

print("Indexed chunks:", len(chunks))
```

This sends document text to the configured embedding provider. Check privacy requirements before using hosted embeddings.

### Query the index

```python
results = vector_store.similarity_search(
    "How do I reset my password?",
    k=4,
)

for i, doc in enumerate(results, start=1):
    print(f"--- Result {i} ---")
    print(doc.metadata)
    print(doc.page_content[:400])
```

`k=4` asks for four candidate chunks. More results are not automatically better; irrelevant chunks can confuse the generation step.

### Reopen an existing index

```python
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="handbook",
    persist_directory="./chroma_db",
    embedding_function=OpenAIEmbeddings(
        model="text-embedding-3-small"
    ),
)
```

Use the same compatible embedding model and dimensions when querying an existing index. If the embedding model changes, rebuild the index unless compatibility is explicitly supported.

## 8. Build a simple grounded RAG chain

Assume the index has already been created or reopened as `vector_store`.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)

def format_docs(docs):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'unknown')}\n"
        f"Page: {doc.metadata.get('page', 'unknown')}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer using only the supplied context. "
        "If the context does not contain the answer, say you do not know. "
        "Do not invent citations.\n\nContext:\n{context}"
    ),
    ("human", "{question}"),
])

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | model
    | StrOutputParser()
)

print(rag_chain.invoke("How do I reset my password?"))
```

This is a compact learning chain. For production, return the retrieved documents separately so the UI can render reliable source links. Prompt instructions alone cannot guarantee that every answer is grounded.

## 9. Return source documents separately

A useful pattern is to retrieve documents explicitly, build context, and retain metadata for the interface.

```python
question = "How do I reset my password?"
retrieved_docs = retriever.invoke(question)

context = format_docs(retrieved_docs)

answer = (
    prompt
    | model
    | StrOutputParser()
).invoke({
    "context": context,
    "question": question,
})

print("Answer:", answer)
print("\nEvidence:")
for doc in retrieved_docs:
    print({
        "source": doc.metadata.get("source"),
        "page": doc.metadata.get("page"),
        "excerpt": doc.page_content[:250],
    })
```

A source label written into prompt text is not the same as a verified citation. Keep the original retrieved document objects and generate source links from their trusted metadata.

## 10. Basic similarity retriever

The standard vector-store retriever is the baseline against which you compare advanced retrievers.

```python
similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4},
)

docs = similarity_retriever.invoke(
    "What does the policy say about refunds?"
)
```

Useful settings include:
- `k`: number of documents to return
- metadata filters supported by the vector store
- search type supported by the integration

A retrieval score is not necessarily a calibrated probability. Do not assume `0.8` means an 80% chance that a result is relevant.

## 11. Wikipedia retriever

A Wikipedia retriever can search public encyclopedia content instead of your private vector index. It is useful for demonstrations and public-topic research, but not as an authoritative source for every domain.

Install the community integration and Wikipedia dependency if required by the current package version:

```bash
pip install langchain-community wikipedia
```

Example:

```python
from langchain_community.retrievers import WikipediaRetriever

wiki = WikipediaRetriever(
    top_k_results=3,
    doc_content_chars_max=4000,
)

docs = wiki.invoke("Retrieval-augmented generation")

for doc in docs:
    print(doc.metadata)
    print(doc.page_content[:500])
```

The exact constructor options can vary across versions. Check the current integration docs if the example does not match your installed package.

**Important:** Wikipedia content can be incomplete or outdated. Verify critical claims with primary sources.

## 12. Maximal Marginal Relevance (MMR)

Similarity search often returns near-duplicate chunks. **MMR** balances relevance to the query with diversity among selected results.

Intuition:
- Similarity search: “Give me the most similar passages.”
- MMR: “Give me relevant passages, but avoid returning nearly the same passage repeatedly.”

```python
mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,          # Final number of documents
        "fetch_k": 20,   # Candidate pool to consider
        "lambda_mult": 0.5,
    },
)

docs = mmr_retriever.invoke(
    "Compare account recovery methods and security requirements."
)

for doc in docs:
    print(doc.page_content[:250])
```

`lambda_mult` typically balances relevance and diversity: higher values favor query similarity; lower values favor diversity. Verify the exact semantics in your integration version.

**Use MMR when:** the index has repeated or overlapping chunks and you want broader coverage of a question.

## 13. Multi-Query retriever

Users often phrase a question differently from the documents. Multi-Query uses an LLM to generate alternate query formulations, retrieves for those queries, and combines the results.

Example pattern:

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

query_model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(
        search_kwargs={"k": 4}
    ),
    llm=query_model,
)

docs = multi_query_retriever.invoke(
    "How can staff regain access to a locked account?"
)

for doc in docs:
    print(doc.page_content[:300])
```

This import path is used in some LangChain versions; retriever packages and APIs have moved between releases. If the import is unavailable, consult the installed version's integration documentation.

**Trade-offs:** can improve recall, but adds model calls, latency, and cost. Inspect generated queries and retrieved results while debugging.

## 14. Contextual compression retriever

A normal retriever may return chunks containing both relevant and irrelevant text. Contextual compression applies a compressor or reranker to reduce the returned context.

The general pattern is:

```text
Question -> Base retriever -> Candidate documents
                           -> Compressor/reranker
                           -> Shorter, more relevant evidence
```

One implementation uses an LLM-based document compressor:

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI

base_retriever = vector_store.as_retriever(
    search_kwargs={"k": 8}
)

compressor_model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0,
)

compressor = LLMChainExtractor.from_llm(compressor_model)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)

docs = compression_retriever.invoke(
    "What is the deadline for submitting a refund request?"
)
```

**Version note:** Compression imports and APIs are particularly version-sensitive. Install compatible LangChain packages and verify current docs.

Compression can reduce prompt size, but it can also remove important qualifications. Evaluate answer quality before using it in production. An LLM compressor is not a substitute for access control or trustworthy source metadata.

## 15. Retriever comparison

| Retriever | Main idea | Best reason to try it | Trade-off |
|---|---|---|---|
| Similarity | Return nearest vectors | Simple baseline | May return duplicates or miss alternate wording |
| MMR | Relevance + diversity | Reduce near-duplicate results | May include a less-similar but diverse result |
| Multi-Query | Search with alternate question formulations | Improve recall for ambiguous wording | More model calls, latency, and cost |
| Contextual Compression | Filter or compress retrieved evidence | Reduce irrelevant context | Extra processing; may remove needed detail |
| Wikipedia | Retrieve public encyclopedia content | Public-topic demos/research | Not private data; source quality varies |

Do not assume the most advanced retriever is best. Evaluate all candidates on a set of representative questions.

## 16. Retrieval evaluation

Create a small evaluation set before tuning retrievers.

Example:

| Question | Expected source | What to check |
|---|---|---|
| How long does a refund take? | Refund policy | Correct section retrieved |
| Who approves access? | Access policy | Correct role and conditions |
| What if a request is overdue? | Escalation policy | Exception/edge case retrieved |

Measure at least:
- **Recall@k:** did the expected evidence appear in the top-k results?
- **Precision@k:** how many returned results were relevant?
- **Answer correctness:** does the answer match the source?
- **Groundedness:** are claims supported by retrieved evidence?
- **Citation accuracy:** do citations point to the passages that support the claims?
- **Latency and cost:** how expensive is the approach?

Keep a baseline. Change one factor at a time: chunk size, overlap, embedding model, `k`, retriever strategy, or prompt.

## 17. Security and production considerations

- **Access control:** enforce document permissions before returning chunks. Never rely on the model to decide whether a user is allowed to see a document.
- **Prompt injection:** retrieved text can contain malicious instructions. Treat it as untrusted data.
- **Source integrity:** preserve document IDs, page numbers, and trusted URLs.
- **Sensitive content:** check policies before sending text to hosted embedding or chat providers.
- **Data updates:** design re-indexing and deletion so changed/removed source content does not remain searchable indefinitely.
- **Observability:** log question IDs, retriever settings, source IDs, latency, and error categories without unnecessarily logging sensitive content.
- **Abstention:** allow “I don't know based on the available sources” when evidence is insufficient.

## 18. Common mistakes

- Skipping chunking experiments and assuming a default is optimal.
- Indexing documents without useful metadata.
- Rebuilding the index for every question.
- Changing embedding models without rebuilding the index.
- Returning too many chunks and overflowing the context window.
- Assuming a similarity score is a probability.
- Treating prompt instructions as a security boundary.
- Displaying citations that were not actually retrieved.
- Evaluating only a few hand-picked successful questions.
- Using an LLM-based retriever/compressor without accounting for extra latency and cost.

## 19. Quick revision cheat sheet

- **RAG:** retrieve evidence, then generate an answer from it.
- **Indexing:** load → clean → chunk → embed → store.
- **Query-time flow:** question → retrieve → format context → generate → show evidence.
- **Chunk:** manageable passage from a larger source.
- **Embedding:** numeric vector representation.
- **Vector store:** stores vectors plus document content/metadata.
- **Retriever:** returns candidate documents for a query.
- **Similarity search:** nearest vectors to the query.
- **MMR:** balances relevance and diversity.
- **Multi-Query:** searches alternate phrasings to improve recall.
- **Contextual compression:** reduces retrieved evidence to relevant portions.
- **Recall@k:** whether expected evidence appears in the top-k results.
- **Grounded answer:** answer supported by supplied evidence.

### Practice exercises

1. Index a small PDF and inspect its chunks and metadata.
2. Ask five questions and inspect the top-four similarity results.
3. Compare similarity and MMR on a question that spans multiple sections.
4. Try Multi-Query on an ambiguous question and inspect its retrieved documents.
5. Try contextual compression and verify it preserves caveats.
6. Create a small expected-source evaluation set.
7. Make the chatbot abstain when no relevant evidence is found.

## Official documentation

- LangChain: https://python.langchain.com/docs/
- RAG concepts: https://python.langchain.com/docs/concepts/rag/
- Document loaders: https://python.langchain.com/docs/integrations/document_loaders/
- Text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- Vector stores: https://python.langchain.com/docs/concepts/vectorstores/
- Retrievers: https://python.langchain.com/docs/concepts/retrievers/
- Chroma: https://python.langchain.com/docs/integrations/vectorstores/chroma/
- OpenAI embeddings: https://python.langchain.com/docs/integrations/text_embedding/openai/

**Version note:** LangChain integrations evolve and some retriever APIs move between packages. Pin the tested dependency versions, run the examples in a clean environment, and consult the current integration documentation before deploying.
