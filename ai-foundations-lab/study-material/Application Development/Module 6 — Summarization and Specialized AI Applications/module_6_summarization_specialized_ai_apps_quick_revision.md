# Module 6 — Summarization & Specialized AI Applications
## Quick revision notes with practical Python examples

> Goal: learn practical patterns for summarizing long documents, solving math problems reliably, asking questions about YouTube transcripts, and using a local coding model.
>
> **Version note:** LangChain APIs and integrations evolve. Install the integration packages you use, pin tested versions in your project, and check the official documentation linked at the end. These examples favor transparent building blocks over older convenience chains that may differ by version.

---

## 1. Summarization: what makes it difficult?

Summarization is more than shortening text. A useful summary should preserve the source's main claims, important names and numbers, uncertainty, exceptions, and relevant context—without inventing details.

Common challenges:
- The document is longer than the model's context window.
- A summary omits a key exception or changes a number.
- Several chunks contain related facts that need to be combined.
- The model adds plausible but unsupported details.
- The summary becomes too generic for the intended reader.

First decide the summary's **audience, length, purpose, and evidence requirements**.

## 2. A simple summary with a prompt template

Install the core packages and provider integration you need:

```bash
pip install -U langchain langchain-core langchain-openai
```

Set your API key in the environment, not in source code:

```bash
export OPENAI_API_KEY="your-key"
```

Example:

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """Summarize the supplied source for a busy engineer.
Preserve key decisions, names, dates, numbers, risks, and unresolved questions.
Do not add facts that are not in the source.
If a detail is unclear, say so.
Return: Overview, Key Points, Risks, Open Questions."""),
    ("human", "Source:\n{source}")
])

summarize = prompt | llm | StrOutputParser()
result = summarize.invoke({"source": "Paste a document, meeting notes, or article here."})
print(result)
```

**Why `temperature=0`?** It can make responses more consistent, but it does not guarantee factual correctness. Verify critical claims against the source.

## 3. Three long-document strategies

| Strategy | How it works | Advantages | Trade-offs |
|---|---|---|---|
| Stuff | Put all text/chunks into one prompt | Simple; sees all supplied text together | Limited by context and cost |
| Map-Reduce | Summarize each chunk, then combine chunk summaries | Parallelizable and scales to large documents | Intermediate summaries may lose details or cross-chunk relationships |
| Refine | Build a summary incrementally, updating it with each chunk | Later chunks can add or correct earlier details | Sequential, slower, and order-sensitive |

### 3.1 Stuff strategy

Use it only when the combined source comfortably fits the model's context window.

```python
def stuff_summary(chunks: list[str], chain) -> str:
    source = "\n\n".join(chunks)
    return chain.invoke({"source": source})
```

Do not assume that a provider's maximum context window is fully available to source text. The prompt, output, and system instructions also consume tokens.

### 3.2 Map-Reduce strategy

Map: create a short, source-grounded summary for each chunk. Reduce: combine those summaries.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

map_prompt = ChatPromptTemplate.from_template("""
Summarize this source chunk in up to 6 bullets.
Preserve names, dates, quantities, decisions, caveats, and source-specific terminology.
Do not infer information from other chunks.

CHUNK:
{chunk}
""")

reduce_prompt = ChatPromptTemplate.from_template("""
Combine the chunk summaries into one coherent summary.
Remove duplication, preserve disagreements and caveats, and do not add unsupported facts.
If the summaries conflict, describe the conflict instead of guessing.

CHUNK SUMMARIES:
{summaries}
""")

map_chain = map_prompt | llm | StrOutputParser()
reduce_chain = reduce_prompt | llm | StrOutputParser()

def map_reduce_summary(chunks: list[str]) -> str:
    partials = [map_chain.invoke({"chunk": chunk}) for chunk in chunks]
    return reduce_chain.invoke({"summaries": "\n\n".join(partials)})
```

This example is deliberately sequential for clarity. Production code can process map steps concurrently, with bounded concurrency, retries, and rate-limit handling.

**Important:** For very large inputs, recursively reduce groups of summaries rather than passing every intermediate summary into one enormous final prompt.

### 3.3 Refine strategy

The model updates an existing summary for each new chunk.

```python
initial_prompt = ChatPromptTemplate.from_template("""
Create a concise, source-grounded summary of this chunk.
Preserve important details and uncertainty.

CHUNK:
{chunk}
""")

refine_prompt = ChatPromptTemplate.from_template("""
Update the existing summary using the new source chunk.
Keep accurate existing information, add important new information, and correct
contradictions only when the new source clearly supports doing so.
Do not invent details.

EXISTING SUMMARY:
{summary}

NEW CHUNK:
{chunk}
""")

initial_chain = initial_prompt | llm | StrOutputParser()
refine_chain = refine_prompt | llm | StrOutputParser()

def refine_summary(chunks: list[str]) -> str:
    if not chunks:
        return ""
    summary = initial_chain.invoke({"chunk": chunks[0]})
    for chunk in chunks[1:]:
        summary = refine_chain.invoke({"summary": summary, "chunk": chunk})
    return summary
```

Refine is useful when later sections add important context, but it can be slow for many chunks. Keep the source order meaningful and test whether early information is being lost.

## 4. Chunking a long document

Chunking is not just splitting every N characters. Try to keep paragraphs, headings, code blocks, and table rows together where possible.

```bash
pip install -U langchain-text-splitters
```

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""],
)

chunks = splitter.split_text(long_document)
print("Chunks:", len(chunks))
```

- Larger chunks preserve context but can dilute retrieval and increase token usage.
- Smaller chunks improve targeting but may separate facts that belong together.
- Overlap can preserve boundary context, but excessive overlap duplicates information.
- These values are starting points, not universal defaults. Evaluate on representative documents.

For RAG, use the retrieval strategy from Module 3. For full-document summarization, Map-Reduce or Refine may be more appropriate than retrieving only a few chunks.

## 5. Summarization quality checklist

Before trusting a summary, check:

1. **Coverage:** Are the major sections and conclusions represented?
2. **Factuality:** Do names, dates, figures, and units match the source?
3. **Caveats:** Are limitations, exceptions, and disagreements preserved?
4. **Grounding:** Can important claims be traced to source text?
5. **Audience fit:** Is the summary useful for its intended reader?
6. **Compression:** Does it remove repetition without removing meaning?
7. **Uncertainty:** Does it distinguish confirmed facts from assumptions?

For high-impact documents, generate a summary with section/page references or source snippets, then verify the claims. A fluent summary is not proof of accuracy.

## 6. Specialized application: text-to-math problem solving

A language model can explain a solution, but arithmetic and symbolic reasoning can fail. For deterministic calculations, use Python or a math engine to perform the calculation and let the model explain the verified result.

Example: safely calculate a simple expression from validated numeric inputs.

```python
def calculate_percentage(part: float, total: float) -> float:
    if total == 0:
        raise ValueError("total must not be zero")
    return (part / total) * 100

part = 18
total = 24
answer = calculate_percentage(part, total)
print(f"{part}/{total} = {answer:.2f}%")
```

For a model-assisted math workflow, ask the model to:
- identify the problem type;
- list the known values and units;
- state the formula;
- show the substitutions;
- call a deterministic calculator for arithmetic where possible;
- check units and reasonableness;
- state assumptions and uncertainty.

Do **not** pass arbitrary model-generated Python to `eval()` or execute model-produced shell commands. If a model must generate code, run it only in an appropriately isolated sandbox with strict limits.

## 7. Specialized application: YouTube transcript Q&A

A transcript-based workflow can answer questions about a video's spoken content. It does not automatically understand visuals, on-screen text, or events omitted from the transcript.

Install the transcript package:

```bash
pip install -U youtube-transcript-api
```

A minimal transcript retrieval example (the package API can change between releases):

```python
from youtube_transcript_api import YouTubeTranscriptApi

video_id = "VIDEO_ID"  # Extract from the YouTube URL.
transcript = YouTubeTranscriptApi().fetch(video_id)
transcript_text = "\n".join(item.text for item in transcript)
print(transcript_text[:2000])
```

If this call does not match your installed version, consult the package's current README. Captions may be disabled, unavailable in your language, or inaccessible for a particular video. Respect platform access rules; do not attempt to bypass access controls.

### Turn transcript text into a RAG knowledge source

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

doc = Document(
    page_content=transcript_text,
    metadata={"source": f"https://www.youtube.com/watch?v={video_id}"}
)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
transcript_chunks = splitter.split_documents([doc])
```

Next, embed the chunks, store them in a vector store, and use the retriever pattern from Module 3. A basic transcript string may not retain timestamps; if timestamp-level citations matter, preserve each transcript segment's start time in document metadata before chunking.

Prompt for transcript Q&A:

```text
Answer using only the supplied transcript excerpts.
If the answer is not present, say that the transcript does not establish it.
Separate direct statements from your interpretation.
Include a timestamp or source reference when available.
```

**Limitations:** A transcript may contain transcription errors, miss visual context, or omit important details. Check the original video for important claims.

## 8. Specialized application: local coding model with Ollama

Ollama can run supported models locally. Model names and availability vary; pull a model that is available in your Ollama installation. CodeLlama is one possible example, but it is not necessarily the best or newest choice.

```bash
ollama pull codellama
pip install -U langchain-ollama
```

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

coder = ChatOllama(model="codellama", temperature=0)

code_review_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a careful code-review assistant.
Identify correctness bugs, security risks, missing tests, and maintainability issues.
Do not claim that code was executed or tested unless it actually was.
If context is missing, state your assumptions."""),
    ("human", "Review this code:\n```{language}\n{code}\n```")
])

review_chain = code_review_prompt | coder | StrOutputParser()
review = review_chain.invoke({
    "language": "python",
    "code": "def divide(a, b):\n    return a / b",
})
print(review)
```

Before using a local model:
- Confirm Ollama is installed and running.
- Confirm the model name matches a model you pulled.
- Check RAM/VRAM requirements and response latency.
- Avoid sending secrets or proprietary source code to external services unless approved.
- Treat generated code as untrusted until reviewed and tested.

## 9. Common mistakes

| Mistake | Better approach |
|---|---|
| Stuffing an entire book into one prompt | Use Map-Reduce or Refine and measure coverage |
| Treating a summary as ground truth | Verify important claims against the source |
| Reducing every chunk to one vague sentence | Preserve decisions, numbers, caveats, and entities |
| Combining summaries without checking conflicts | Ask the reduce step to retain disagreements |
| Asking an LLM to do all arithmetic mentally | Use deterministic calculation for numeric operations |
| Assuming every YouTube video has captions | Handle unavailable transcripts gracefully |
| Assuming a transcript represents the whole video | State that answers are limited to spoken transcript content |
| Executing generated code directly | Review and test in a sandbox |
| Using a model name without checking availability | Pull and verify the model locally first |

## 10. Quick revision cheat sheet

- **Stuff:** simplest; all source text goes into one prompt.
- **Map-Reduce:** summarize chunks independently, then combine.
- **Refine:** update a running summary as each chunk arrives.
- **Chunk overlap:** helps preserve boundary context; too much creates duplication.
- **Grounded summary:** every important claim should be supported by the source.
- **Math workflow:** model explains; deterministic tools calculate.
- **YouTube Q&A:** transcript → chunks → embeddings/vector store → retriever → grounded answer.
- **Local coding model:** Ollama + supported model + review and tests.
- **Never:** assume fluency means correctness, execute untrusted generated code, or expose secrets.

## 11. Practice exercises

1. Summarize a two-page article using Stuff. Compare the output with a Map-Reduce summary.
2. Create a Refine summary of three meeting-note chunks. Check whether the final summary preserves decisions from the first chunk.
3. Add headings and page/source metadata to a long-document summarization pipeline.
4. Create a transcript Q&A app that returns “not found in transcript” when evidence is missing.
5. Ask a local coding model to review a function with an edge-case bug. Verify its findings with tests.
6. Create a small evaluation set of five source documents and expected key facts. Track omissions and unsupported claims.

## 12. Official documentation

- LangChain: https://python.langchain.com/docs/
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- LangChain Ollama integration: https://python.langchain.com/docs/integrations/chat/ollama/
- Ollama: https://ollama.com/
- YouTube Transcript API: https://github.com/jdepoix/youtube-transcript-api
- OpenAI API documentation: https://platform.openai.com/docs/

---

**Module 6 complete.** Next: **Module 7 — FastAPI, Streamlit & Deployment**, where we connect the building blocks to usable applications and learn basic deployment practices.
