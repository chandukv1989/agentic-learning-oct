# Module 4 — Chatbots and Conversation History
## Quick-learning notes with practical Python examples

**Goal:** Build chat applications that use earlier messages, understand follow-up questions, trim long histories, and combine conversation history with RAG.

> **Core idea:** A chat model does not automatically remember earlier API calls. Your application must store the conversation and supply relevant history with each new request.

## 1. Chat UI vs. conversation memory

A chat interface displays messages. Conversation memory is the mechanism that makes previous messages available to later turns.

```text
User question
    ↓
Load history for this session
    ↓
Build prompt: system instructions + history + new question
    ↓
Call model
    ↓
Save user message + assistant response
    ↓
Return answer
```

Without history, a follow-up such as “Can you explain that more simply?” may be impossible to answer correctly because “that” is not in the latest message.

## 2. Message types

LangChain commonly represents chat messages with roles/types:
- `SystemMessage`: instructions for the assistant
- `HumanMessage`: user input
- `AIMessage`: assistant response
- `ToolMessage`: result returned by a tool

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

messages = [
    SystemMessage(content="You are a helpful Python tutor."),
    HumanMessage(content="What is a dictionary?"),
    AIMessage(content="A dictionary stores key-value pairs."),
    HumanMessage(content="Show me an example."),
]

for message in messages:
    print(message.type, message.content)
```

Messages preserve role information. Avoid flattening everything into one string when the model expects role-based messages.

## 3. `ChatPromptTemplate` and `MessagesPlaceholder`

`MessagesPlaceholder` inserts a list of prior messages into a prompt. It does **not** store, retrieve, or trim the history itself.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise technical tutor. Use history when relevant."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

formatted = prompt.format_messages(
    history=[
        HumanMessage(content="I am learning embeddings."),
        AIMessage(content="Embeddings represent content as numeric vectors."),
    ],
    question="Why are they useful for search?",
)

for message in formatted:
    print(message.type, message.content)
```

The application must supply the `history` list, even if it is empty.

## 4. A simple chatbot with manually managed history

For learning, keep a Python list of messages and pass it into the prompt.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful tutor. Answer clearly."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
history = []

def chat(question: str) -> str:
    messages = prompt.format_messages(history=history, question=question)
    response = model.invoke(messages)
    # Save both sides only after a successful response.
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=response.content))
    return response.content

print(chat("What is an embedding?"))
print(chat("How is it used in RAG?"))
```

**Limitations:** This list exists only in memory and disappears when the process restarts. A global list is unsafe for a multi-user web app. Use separate history per session and persistent storage when required.

## 5. Session IDs and user isolation

A session ID identifies a conversation. It is not proof of authentication or authorization.

```python
from langchain_core.messages import HumanMessage, AIMessage

histories: dict[str, list] = {}

def get_history(session_id: str) -> list:
    return histories.setdefault(session_id, [])

def save_turn(session_id: str, question: str, answer: str) -> None:
    get_history(session_id).extend([
        HumanMessage(content=question),
        AIMessage(content=answer),
    ])
```

This is only a learning example. For production:
- Verify the authenticated user may access the requested session.
- Do not trust a client-supplied session ID by itself.
- Use persistent storage if history must survive restarts.
- Apply retention and deletion policies.
- Isolate histories across users and tenants.
- Avoid one global history list for all visitors.

## 6. Trim chat history

As a conversation grows, sending every message increases token use and latency and can exceed the context window.

```python
def trim_history(history: list, max_messages: int = 10) -> list:
    # Simple recent-message suffix; production code should preserve turns.
    return history[-max_messages:]
```

Message count is only a rough proxy for token count. A simple slice can start or end mid-turn. Better strategies preserve complete user/assistant pairs and account for system instructions, the current question, and reserved output tokens.

Possible strategies:
- Keep the last N complete turns.
- Summarize older turns.
- Retrieve relevant past messages from a history store.
- Keep durable preferences separately from the raw transcript, with consent and suitable controls.

Do not summarize away critical constraints or facts the user expects the assistant to retain.

## 7. Summarize older history

A practical pattern retains a short summary plus recent messages.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

summary_prompt = ChatPromptTemplate.from_template(
    "Summarize facts, decisions, and unresolved questions. "
    "Do not invent facts. Keep it concise.\n\nConversation:\n{conversation}"
)

summary_chain = (
    summary_prompt
    | ChatOpenAI(model="gpt-4.1-mini", temperature=0)
    | StrOutputParser()
)

transcript = """
User is building a Python RAG demo.
Assistant recommended Chroma for a local prototype.
User wants citations and an explicit unknown-answer fallback.
"""

summary = summary_chain.invoke({"conversation": transcript})
print(summary)
```

A summary is lossy and may omit important details. Keep original messages when auditability matters, and test whether summaries preserve information needed for future questions.

## 8. Follow-up questions in RAG

A follow-up may rely on earlier context:
- Turn 1: “What is our refund policy?”
- Turn 2: “Does that apply to annual plans?”

A retriever searching only for “Does that apply?” may retrieve poor evidence. Conversational RAG often creates a **standalone question** using history, then retrieves documents for that rewritten question.

```text
History + follow-up question
          ↓
Rewrite into standalone question
          ↓
Retrieve relevant documents
          ↓
Answer using retrieved evidence
```

The rewritten question is for retrieval. Preserve the original question for the final answer and UI.

## 9. History-aware retriever and conversational RAG

Assume `vector_store` has already been built as in Module 3. The following is a commonly used LangChain pattern; package imports may vary by installed version.

```python
from langchain.chains import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

contextualize_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the history and latest question, rewrite the question "
        "as a standalone search query. Do not answer it. "
        "If no rewrite is needed, keep it unchanged."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

base_retriever = vector_store.as_retriever(search_kwargs={"k": 4})

history_aware_retriever = create_history_aware_retriever(
    llm, base_retriever, contextualize_prompt
)

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer only from retrieved context. If it does not contain "
        "the answer, say you do not know.\n\nContext:\n{context}"
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

document_chain = create_stuff_documents_chain(llm, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, document_chain)

result = rag_chain.invoke({
    "input": "Does that apply to annual plans?",
    "chat_history": [],
})

print(result["answer"])
```

The supplied `chat_history` is not automatically persisted. Your app must load and save it per session. Inspect the returned structure for your installed version before relying on a particular key.

## 10. Simple turn-by-turn conversational RAG

This pattern makes storage responsibility explicit:

```python
from langchain_core.messages import HumanMessage, AIMessage

session_histories: dict[str, list] = {}

def answer_turn(session_id: str, question: str) -> str:
    history = session_histories.setdefault(session_id, [])
    result = rag_chain.invoke({
        "input": question,
        "chat_history": history,
    })
    answer = result["answer"]
    # Save only after a successful answer.
    history.extend([
        HumanMessage(content=question),
        AIMessage(content=answer),
    ])
    return answer

print(answer_turn("demo-session-1", "What is the refund policy?"))
print(answer_turn("demo-session-1", "Does that apply to annual plans?"))
```

This in-memory example is suitable only for a local demo. A real app must validate session ownership, use persistent storage if needed, trim history, and return source metadata deliberately.

## 11. PDF chatbot with conversation history

Combine Module 3's RAG pipeline with conversation handling:
1. Load PDF pages.
2. Split pages into chunks, preserving page/source metadata.
3. Create embeddings and index chunks.
4. Retrieve documents for each question.
5. Rewrite follow-up questions using history when needed.
6. Generate an answer grounded in retrieved context.
7. Display sources/pages and save the conversation turn.

PDF considerations:
- Scanned PDFs may require OCR.
- Tables, columns, headers, and footers can extract poorly.
- Preserve page numbers and document identifiers.
- Do not show sources that were not actually retrieved.
- Apply access control before retrieving private documents.

## 12. Streaming a chatbot response

Streaming improves perceived responsiveness. It does not remove the need to store history correctly.

```python
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.2", temperature=0)

for chunk in model.stream("Explain conversation memory briefly."):
    if chunk.content:
        print(chunk.content, end="", flush=True)

print()
```

Streaming a full RAG chain is possible when components support it. Decide when a completed answer should be saved; do not save a partial response as if it were complete.

## 13. FastAPI session design

A typical API request might look like:

```json
{
  "session_id": "opaque-session-id",
  "question": "Does that apply to annual plans?"
}
```

Server-side flow:
1. Authenticate the user.
2. Verify that the user owns or may access the session.
3. Load history from trusted storage.
4. Invoke the chatbot/RAG chain.
5. Persist the completed turn.
6. Return the answer and source metadata.

Do not let a caller read another user's history by changing `session_id`. Use opaque IDs and enforce ownership server-side.

## 14. Common mistakes

- Assuming the model remembers previous requests automatically.
- Using one global history list for every user.
- Passing unbounded history to the model.
- Trimming messages without preserving turn boundaries.
- Assuming `MessagesPlaceholder` stores history.
- Searching with vague follow-ups without rewriting them.
- Saving failed or partial responses as complete turns.
- Losing source metadata in conversational RAG.
- Trusting client-supplied session IDs without authorization.
- Treating a generated summary as a perfect record.

## 15. Quick revision cheat sheet

- **Conversation history:** prior messages supplied to the model.
- **Session ID:** identifies a conversation; not proof of authorization.
- **MessagesPlaceholder:** inserts supplied message objects into a prompt.
- **History storage:** in-memory for demos; persistent storage for durable apps.
- **History trimming:** controls context size and cost.
- **Summary memory:** compresses older turns but can lose details.
- **History-aware retrieval:** rewrites a follow-up into a standalone query.
- **Conversational RAG:** history-aware retrieval plus evidence-grounded answer generation.
- **User isolation:** users must access only authorized sessions and documents.

### Practice exercises

1. Build a two-turn chatbot with a manual message list.
2. Create two session IDs and verify their histories never mix.
3. Add trimming that preserves complete turns.
4. Summarize older history and compare it with the original.
5. Build PDF Q&A that supports “What does that mean?” follow-ups.
6. Return source/page metadata with each answer.
7. Test that one session cannot access another session's history.

## Official documentation

- LangChain: https://python.langchain.com/docs/
- Messages: https://python.langchain.com/docs/concepts/messages/
- Prompt templates: https://python.langchain.com/docs/concepts/prompt_templates/
- RAG: https://python.langchain.com/docs/concepts/rag/
- FastAPI: https://fastapi.tiangolo.com/

**Version note:** Conversation and retrieval APIs change across LangChain versions. Pin tested package versions and consult current documentation before deploying.
