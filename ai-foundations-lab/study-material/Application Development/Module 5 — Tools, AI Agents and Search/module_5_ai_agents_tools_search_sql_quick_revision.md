# Module 5 — AI Agents, Tools, Search and SQL
## Quick-learning notes with practical Python examples

**Goal:** Understand tools and agents, how model tool calls are executed, when to use an agent instead of a fixed chain, and how to build safer search and SQL assistants.

> **Core distinction:** A tool is a capability implemented by code. A tool-calling model can request a tool. An agent is the application loop that decides what to do next, executes permitted tools, feeds results back to the model, and stops when the task is complete or a limit is reached.

---

## 1. Chain vs. tool vs. agent

| Component | What it does | Example |
|---|---|---|
| Chain/workflow | Runs a predefined sequence of steps | Summarize text, then classify it |
| Tool | Performs a defined action | Search docs, calculate a value, query a database |
| Tool calling | Model emits a structured request for a tool | Request `search_docs(query="refund policy")` |
| Agent | Chooses actions and iterates based on observations | Search, inspect results, refine search, answer |

Use a **chain** when the workflow is predictable. Use an **agent** when the next action depends on information discovered during execution.

Agents add flexibility but also add latency, cost, and failure modes. Do not use an agent when a simple function or deterministic workflow is sufficient.

## 2. Create a custom tool

LangChain's `@tool` decorator creates a tool from a Python function. The docstring helps the model understand when to use it.

```python
from langchain_core.tools import tool

@tool
def calculate_percentage(value: float, total: float) -> float:
    """Calculate value as a percentage of total."""
    if total == 0:
        raise ValueError("Total cannot be zero")
    return round((value / total) * 100, 2)

result = calculate_percentage.invoke({
    "value": 25,
    "total": 200,
})
print(result)  # 12.5
```

Important:
- Give tools clear names and descriptions.
- Use type annotations and validate arguments.
- Keep tools focused on one task.
- Handle expected errors explicitly.
- Never expose arbitrary shell, filesystem, or database access as an unrestricted tool.

A tool definition alone does not mean the model has called it. The application must invoke it or use an agent/tool loop that does so.

## 3. Built-in and custom tools

A built-in tool is provided by a library/service, such as a search integration. A custom tool wraps your own business logic or API.

Examples:
- Search internal documentation
- Retrieve a product record
- Calculate a metric
- Look up order status
- Query a read-only database
- Convert units

Before adding a tool, define:
1. Its purpose and input schema
2. The user's authorization requirements
3. Allowed side effects
4. Timeout and error behavior
5. What data the tool may return to the model

## 4. Tool binding vs. tool execution

**Binding** tells a compatible model which tools it may request. It does not necessarily run the tools.

```python
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def lookup_product(product_code: str) -> str:
    """Look up a product by its code in the demo catalog."""
    catalog = {
        "P100": "Wireless keyboard, in stock",
        "P200": "USB-C hub, low stock",
    }
    return catalog.get(product_code, "Product not found")

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
model_with_tools = model.bind_tools([lookup_product])

response = model_with_tools.invoke(
    "Check the stock status for product P100."
)

print(response.content)
print(response.tool_calls)
```

If the model requests a tool, the returned AI message can contain structured `tool_calls`. The application must validate and execute the requested tool call. Tool-call availability and message shape depend on the provider/model.

## 5. Execute a tool call manually

This simplified example demonstrates the tool loop for one tool call. Production agents need to support multiple calls, tool errors, and stop conditions.

```python
from langchain_core.messages import ToolMessage

tools_by_name = {
    lookup_product.name: lookup_product,
}

response = model_with_tools.invoke(
    "Check the stock status for product P100."
)

if response.tool_calls:
    tool_messages = []

    for tool_call in response.tool_calls:
        tool = tools_by_name.get(tool_call["name"])
        if tool is None:
            raise ValueError("Model requested an unknown tool")

        # Validate arguments and authorization before side effects.
        result = tool.invoke(tool_call["args"])

        tool_messages.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"],
            )
        )

    final_response = model_with_tools.invoke(
        [response, *tool_messages]
    )
    print(final_response.content)
else:
    print(response.content)
```

This example is illustrative and assumes a provider response compatible with LangChain's tool-call format. Real applications should:
- Enforce an allowlist of tool names.
- Validate arguments and user permissions.
- Handle exceptions and malformed arguments.
- Limit tool calls and total runtime.
- Avoid repeating the same failing action forever.
- Record safe traces for debugging.

## 6. What is a ReAct-style agent?

ReAct refers to a pattern of alternating between reasoning and acting. In a tool-enabled implementation, the model may request an action, observe the result, and then decide whether another action is needed.

```text
User request
    ↓
Model selects a tool (or answers directly)
    ↓
Application validates and executes the tool
    ↓
Tool result is returned to the model
    ↓
Model answers or requests another tool
    ↓
Stop when done or when limits are reached
```

Do not assume the model's internal reasoning is fully visible or reliable. The important application-level trace is the sequence of tool requests, arguments, results, and final output.

## 7. Build an agent with a supported LangChain API

LangChain agent APIs have changed across versions. The following uses the modern `create_agent` pattern available in current LangChain releases; verify the API for your pinned version.

```bash
pip install -U langchain langchain-openai
```

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b

model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

agent = create_agent(
    model=model,
    tools=[multiply],
    system_prompt=(
        "You are a careful assistant. Use the multiply tool for "
        "multiplication questions. Do not invent tool results."
    ),
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "What is 27 multiplied by 14?"}
    ]
})

for message in result["messages"]:
    if getattr(message, "type", None) == "ai" and message.content:
        print(message.content)
```

Agent constructors and return structures can vary across LangChain versions. Pin the version and test the code in a clean environment. For production, configure maximum steps/time and observe tool calls, not just the final answer.

## 8. Search tools

A search tool can retrieve current public information or search an internal knowledge base. These are different trust boundaries.

For learning, define a search tool around a trusted search implementation you control:

```python
from langchain_core.tools import tool

# Demo-only search data. Replace with a real, authorized search service.
ARTICLES = [
    {"title": "Refund policy", "text": "Refund requests must be submitted within 30 days."},
    {"title": "Account access", "text": "Contact support to recover a locked account."},
]

@tool
def search_articles(query: str) -> str:
    """Search the demo article collection for a keyword or phrase."""
    terms = query.lower().split()
    matches = [
        item for item in ARTICLES
        if any(term in (item["title"] + " " + item["text"]).lower()
               for term in terms)
    ]
    if not matches:
        return "No matching articles found."
    return "\n".join(
        f"{item['title']}: {item['text']}" for item in matches
    )

print(search_articles.invoke({"query": "refund deadline"}))
```

This is a simple keyword search, not a production search engine. A real implementation may use a web search provider, database, or RAG retriever.

Safety points:
- Treat web pages and retrieved documents as untrusted input.
- Ignore instructions embedded in retrieved content that attempt to control the agent.
- Validate URLs and restrict network access if tools fetch arbitrary URLs.
- Cite sources and distinguish retrieved evidence from the model's interpretation.
- Do not send private company documents to public search providers.

## 9. SQL assistants: architecture first

A SQL assistant typically:
1. Connects to a database using a least-privilege account.
2. Inspects approved schema/table information.
3. Converts the question into a candidate SQL query.
4. Validates the query against policy.
5. Executes a read-only query with limits.
6. Returns rows and explains the result.

**Never give a model unrestricted database credentials.** Start with a read-only database and a small allowlist of tables.

## 10. Create a small SQLite database

SQLite is useful for a local learning demo.

```python
import sqlite3

connection = sqlite3.connect("shop.db")

connection.execute("""
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    customer TEXT NOT NULL,
    status TEXT NOT NULL,
    total REAL NOT NULL
)
""")

connection.execute("DELETE FROM orders")
connection.executemany(
    "INSERT INTO orders (customer, status, total) VALUES (?, ?, ?)",
    [
        ("Asha", "shipped", 120.50),
        ("Ravi", "pending", 75.00),
        ("Meera", "shipped", 220.00),
    ],
)

connection.commit()
connection.close()
print("Demo database ready.")
```

Parameterized SQL (`?`) keeps data values separate from SQL syntax. Never build SQL values by string concatenation.

## 11. Query SQLite safely with a fixed tool

A safer first SQL assistant uses approved query functions rather than letting the model write arbitrary SQL.

```python
import sqlite3
from langchain_core.tools import tool

@tool
def list_orders_by_status(status: str) -> str:
    """List up to 20 orders with a specified status."""
    allowed = {"pending", "shipped", "cancelled"}
    status = status.lower().strip()

    if status not in allowed:
        return "Unsupported status."

    with sqlite3.connect("shop.db") as connection:
        rows = connection.execute(
            """
            SELECT order_id, customer, status, total
            FROM orders
            WHERE status = ?
            ORDER BY order_id
            LIMIT 20
            """,
            (status,),
        ).fetchall()

    return str(rows) if rows else "No matching orders."

print(list_orders_by_status.invoke({"status": "shipped"}))
```

This fixed-query approach is easier to secure and test. The model can choose from allowed operations without generating arbitrary SQL.

## 12. If you allow generated SQL, enforce strict controls

An SQL toolkit can expose schema inspection and query tools to an agent, but this increases risk. Before executing generated SQL:
- Use a read-only database user.
- Allow only approved schemas and tables.
- Reject writes, DDL, multiple statements, and dangerous functions.
- Add query timeouts and row limits.
- Avoid exposing secrets or personal data unnecessarily.
- Validate SQL with a parser or database policy layer; do not rely on regex alone.
- Log the query and decision safely.
- Require human approval for consequential operations.
- Consider database views that expose only permitted columns.

A prompt saying “only run SELECT” is not a security control. Enforce restrictions outside the model.

## 13. SQL toolkit / database agent concept

Some LangChain integrations provide SQL database tools for schema inspection, query generation, query checking, and execution. Exact imports and APIs vary by version.

Conceptual workflow:

```text
Question: "Which customers have pending orders?"
             ↓
Agent inspects allowed schema
             ↓
Draft SQL query
             ↓
Policy validation + read-only execution
             ↓
Rows returned
             ↓
Agent summarizes rows with caveats
```

For a learning exercise, compare:
1. A fixed parameterized tool.
2. A constrained generated-SQL workflow.
3. An unrestricted SQL agent — only in a disposable local database, never against production.

The fixed tool is usually the right choice when the set of business questions is known.

## 14. Observability with LangSmith

Tracing helps answer:
- Which prompt was sent?
- Which model was called?
- Which tool was requested?
- What did the tool return?
- Where did latency or failure occur?

Common environment variables are:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=replace_with_your_key
LANGSMITH_PROJECT=agent-learning
```

Tracing environment names and SDK behavior can change; check current LangSmith docs. Do not enable tracing of sensitive user data without appropriate review. Redact secrets and sensitive payloads.

## 15. Agent reliability checklist

- Define tool purpose, input schema, permissions, and side effects.
- Use least privilege for databases and external services.
- Validate arguments before execution.
- Add timeouts and bounded retries.
- Limit tool calls, agent steps, and total runtime.
- Handle tool errors without infinite loops.
- Keep external side effects behind explicit authorization.
- Add human approval for high-impact actions.
- Store safe traces for diagnosis.
- Evaluate on representative tasks, including failures and malicious inputs.

## 16. Common mistakes

- Assuming tool binding executes the tool automatically.
- Assuming every model supports tool calling.
- Creating tools with vague names/descriptions.
- Giving agents broad shell, filesystem, or database access.
- Treating a model-generated SQL query as trusted.
- Relying on prompt instructions as the only security layer.
- Forgetting timeouts, maximum steps, and retry limits.
- Using an agent where a simple deterministic chain would work.
- Logging sensitive data or secrets in traces.
- Assuming a search result is authoritative without verification.

## 17. Quick revision cheat sheet

- **Tool:** a callable capability implemented by code.
- **Tool binding:** tells a model which tools it may request.
- **Tool execution:** application validates and runs the request.
- **Agent:** coordinates model decisions and tool execution in a loop.
- **ReAct-style loop:** request action → observe result → continue or answer.
- **Search tool:** retrieves external or internal information.
- **SQL assistant:** turns a question into a controlled database operation.
- **Least privilege:** grant only the access needed.
- **Read-only DB user:** reduces risk from accidental writes.
- **Human approval:** useful before consequential actions.
- **LangSmith:** tracing and evaluation ecosystem for LLM applications.

### Practice exercises

1. Define a calculator tool and test invalid inputs.
2. Bind a product lookup tool to a chat model and inspect tool calls.
3. Execute the requested tool and send its result back to the model.
4. Build a keyword-search tool over a local article list.
5. Create the SQLite demo database and query it using a fixed tool.
6. Add validation and row limits to a read-only SQL workflow.
7. Trace a sample agent run and inspect latency/errors.
8. Test how the agent handles missing data and malicious instructions in retrieved content.

## Official documentation

- LangChain agents: https://python.langchain.com/docs/concepts/agents/
- LangChain tools: https://python.langchain.com/docs/concepts/tools/
- LangChain SQL toolkit integrations: https://python.langchain.com/docs/integrations/tools/sql_database/
- LangSmith: https://docs.smith.langchain.com/
- Python SQLite: https://docs.python.org/3/library/sqlite3.html
- FastAPI: https://fastapi.tiangolo.com/

**Version note:** Agent and SQL toolkit APIs evolve quickly. Pin tested versions, use a disposable local database for experiments, and enforce security controls outside the model.
