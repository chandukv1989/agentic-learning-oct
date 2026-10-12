# Python --- Handwritten-Style Quick Revision Notes

### Intermediate revision • AI apps, agents, APIs & automation

> **How to use these notes:** Read the bold rule, scan the example,
> remember the pitfall. This is a quick-reference notebook, not a
> from-scratch course.

------------------------------------------------------------------------

## 1. Variables, Types & Operators

**Remember:** Python is dynamically typed. Names refer to objects.

``` python
name = "AXIOM"
count = 10
price = 99.5
enabled = True
value = None

print(f"{name}: {count}")
print(10 / 3)   # 3.333... true division
print(10 // 3)  # 3 floor division
print(10 % 3)   # 1 remainder
print(2 ** 3)   # 8 exponent
```

-   Types: `int`, `float`, `str`, `bool`, `NoneType`.
-   Convert: `int("12")`, `float("2.5")`, `str(12)`.
-   `==` compares values; `is` checks identity. Use `x is None`.
-   `input()` always returns a string.
-   F-strings: `f"Hello, {name}"`.

**Pitfall:** `bool("False")` is `True` because non-empty strings are
truthy.

------------------------------------------------------------------------

## 2. Collections: List, Tuple, Dict, Set

``` python
items = [10, 20, 30, 20]
print(items[0], items[-1], items[1:3], items[::-1])

items.append(40)
items.remove(20)
items[0] = 99

point = (10, 20)                 # tuple: immutable
user = {"name": "Raj", "age": 30}
user["role"] = "engineer"
print(user.get("email", "unknown"))

unique = set(items)
common = {1, 2, 3} & {2, 3, 4}  # {2, 3}
```

  Structure   Best for                  Key idea
  ----------- ------------------------- -----------------------------
  `list`      Ordered items             Mutable; duplicates allowed
  `tuple`     Fixed group of values     Immutable
  `dict`      Lookups / records         Key → value
  `set`       Uniqueness / membership   Unique items

**Comprehensions**

``` python
squares = [x * x for x in range(5)]
active = [u for u in users if u["active"]]
by_id = {u["id"]: u for u in users}
```

**Mutability & copying**

``` python
a = [[1], [2]]
b = a                  # same object!
c = a.copy()           # shallow copy
import copy
d = copy.deepcopy(a)   # nested objects copied too
```

**Pitfalls:** slicing is `[start:stop:step]` and excludes `stop`;
`.get()` avoids a missing-key `KeyError`; sets do not preserve a
meaningful sorted order.

------------------------------------------------------------------------

## 3. Conditions, Loops & Iteration

``` python
score = 85
if score >= 90:
    grade = "A"
elif score >= 60:
    grade = "Pass"
else:
    grade = "Fail"

for index, value in enumerate([10, 20, 30], start=1):
    print(index, value)

for name, score in zip(["Ana", "Raj"], [80, 92]):
    print(name, score)
```

-   `for`: iterate over an iterable. `while`: repeat while condition is
    true.
-   `break`: exit loop. `continue`: skip to next iteration.
-   `range(start, stop, step)` excludes `stop`.
-   `enumerate(items)` gives index + item.
-   `zip(a, b)` pairs items and stops at the shortest iterable.
-   `any(checks)` is true if any item is truthy; `all(checks)` if every
    item is truthy.

**Tip:** Prefer `for item in items` over manual index loops when you
don't need the index.

------------------------------------------------------------------------

## 4. Functions & Functional Tools

``` python
def summarize(*values, threshold=50, **metadata):
    passed = [v for v in values if v >= threshold]
    return {"passed": passed, "count": len(passed), **metadata}

result = summarize(30, 70, 90, owner="QE")
```

-   Parameters go in; `return` sends a result out.
-   `*args` collects extra positional arguments into a tuple.
-   `**kwargs` collects extra keyword arguments into a dict.
-   `threshold=50` is a default parameter.
-   Type hints document expected types but don't enforce runtime
    validation by themselves.

``` python
square = lambda x: x * x
squares = list(map(square, [1, 2, 3]))
passed = list(filter(lambda x: x >= 50, [30, 70, 90]))
# Often clearer:
passed = [x for x in [30, 70, 90] if x >= 50]
```

-   `lambda`: small single-expression function.
-   `map`: transform each item.
-   `filter`: keep items matching a condition.
-   Recursion: a function calls itself; needs a base case and can hit
    recursion limits.

**Critical pitfall --- mutable defaults**

``` python
def add_item(item, items=None):
    if items is None:
        items = []
    items.append(item)
    return items
```

Avoid `def f(items=[])`: the same list is reused across calls.

------------------------------------------------------------------------

## 5. Files, Paths, JSON & Exceptions

``` python
from pathlib import Path
import json

path = Path("config.json")
try:
    config = json.loads(path.read_text(encoding="utf-8"))
except FileNotFoundError:
    config = {}
except json.JSONDecodeError as exc:
    raise ValueError("Invalid configuration JSON") from exc

path.write_text(json.dumps(config, indent=2), encoding="utf-8")
```

-   `Path` handles paths portably; `os` provides environment and OS
    operations.
-   File modes: `r` read, `w` overwrite/create, `a` append, `x` create
    exclusively.
-   Prefer `with open(...) as f:` for automatic closure.
-   `try/except` handles known failures; catch specific exceptions.
-   `raise` signals failure; `raise NewError(...) from exc` preserves
    the cause.
-   `finally` is for cleanup; `else` runs when the `try` block succeeds.

**Pitfall:** Never silently swallow errors with a broad `except: pass`.
Never load untrusted data with `pickle`.

------------------------------------------------------------------------

## 6. Modules, Packages & Libraries

``` python
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
import json
```

-   Module = usually one `.py` file; package = organized modules.
-   `pip` installs dependencies; virtual environments isolate projects.
-   Keep dependencies pinned/managed for repeatable builds.
-   Useful standard libraries:
    -   `pathlib`, `os`, `shutil` --- files and directories
    -   `json`, `csv` --- data formats
    -   `collections` --- `Counter`, `defaultdict`, `deque`
    -   `datetime`, `re` --- dates and regular expressions
    -   `logging` --- application logs
    -   `subprocess` --- external commands
    -   `asyncio`, `concurrent.futures` --- concurrency
    -   `tempfile`, `unittest` --- testing utilities

``` python
words = ["api", "ai", "api", "agent"]
print(Counter(words))  # counts each word
```

**Memory hook:** `Counter` counts; `defaultdict(list)` creates missing
lists; `deque` is efficient at both ends.

------------------------------------------------------------------------

## 7. OOP, Dataclasses, Enums & Interfaces

``` python
from dataclasses import dataclass
from enum import Enum

class Status(Enum):
    READY = "ready"
    FAILED = "failed"

@dataclass
class Job:
    name: str
    status: Status = Status.READY

    def is_ready(self) -> bool:
        return self.status == Status.READY

job = Job("evaluation")
print(job, job.is_ready())
```

-   Class = blueprint; instance = object.
-   `__init__` initializes an object.
-   `__str__` is user-friendly; `__repr__` is developer-oriented.
-   `@property` exposes method behavior like an attribute.
-   `@dataclass` generates common methods for data objects.
-   `Enum` represents a fixed set of named values.
-   Inheritance specializes a base class; composition builds using other
    objects. Prefer composition when it fits better.
-   `typing.Protocol` defines a compatible interface without requiring a
    shared parent class.

**Type hints**

``` python
def normalize(value: str, lowercase: bool = True) -> str:
    value = value.strip()
    return value.lower() if lowercase else value
```

------------------------------------------------------------------------

## 8. Iterators, Generators, Decorators & Context Managers

**Generator = produce values lazily**

``` python
def batches(items, size=2):
    for i in range(0, len(items), size):
        yield items[i:i + size]

for batch in batches([1, 2, 3, 4, 5]):
    print(batch)
```

-   Iterable: can produce an iterator. Iterator: yields values one at a
    time.
-   Generator uses `yield`; often reduces memory for large streams.
-   Decorator wraps a function to add behavior (logging, timing, auth).
-   Context manager (`with`) manages setup and cleanup.
-   `@lru_cache` caches calls; useful when inputs/results are stable and
    arguments hashable.
-   `functools.partial()` pre-fills arguments.

``` python
from functools import wraps
import time

def timed(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"{fn.__name__}: {time.perf_counter() - start:.3f}s")
    return wrapper
```

**Pitfall:** Async functions need an async-aware decorator if the
wrapper must measure the awaited operation.

------------------------------------------------------------------------

## 9. HTTP, JSON, FastAPI & Validation

``` python
import requests

response = requests.get("https://api.example.com/items", timeout=10)
response.raise_for_status()
data = response.json()
```

-   `GET` read; `POST` create/submit; `PUT` replace; `PATCH` partial
    update; `DELETE` remove.
-   Common status: `200` OK, `201` created, `400` bad request, `401`
    unauthenticated, `403` forbidden, `404` not found, `429` rate
    limited, `500` server error.
-   Set timeouts; retry transient failures carefully and respect
    idempotency/rate limits.
-   Never log API keys, authorization headers, or sensitive payloads.

``` python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100

@app.post("/generate")
def generate(req: GenerateRequest):
    return {"prompt": req.prompt, "limit": req.max_tokens}
```

-   FastAPI defines routes and serves the API.
-   Pydantic validates/parses data.
-   Run with an ASGI server such as Uvicorn.
-   Keep business logic in separate functions/services as the app grows.
-   Use environment variables or a settings layer for configuration;
    don't hardcode secrets.

------------------------------------------------------------------------

## 10. Async, Concurrency, Logging & Tests

``` python
import asyncio
import logging

logging.basicConfig(level=logging.INFO)

async def fetch_item(item_id):
    await asyncio.sleep(0.1)  # stands in for async I/O
    return {"id": item_id}

async def main():
    results = await asyncio.gather(fetch_item(1), fetch_item(2))
    logging.info("Fetched %d items", len(results))
    return results

# asyncio.run(main())
```

-   `async def` defines a coroutine; `await` waits for an awaitable.
-   `asyncio.gather()` runs awaitables concurrently.
-   Async helps I/O-heavy workloads; it does not automatically speed up
    CPU-heavy work.
-   Threads are useful for blocking I/O; processes can help CPU-heavy
    Python work.
-   The GIL limits parallel execution of Python bytecode across threads
    in standard CPython, with runtime/version caveats.
-   Don't block the event loop with long synchronous operations.
-   Use timeouts, cancellation handling, and bounded concurrency in
    production.

**Pytest**

``` python
def add(a, b):
    return a + b

def test_add():
    assert add(2, 3) == 5
```

Run `pytest`. Test normal behavior, edge cases, failures, and API
contracts. Use mocks where useful, but keep integration tests for
critical real interactions.

**Logging**

``` python
import logging
logger = logging.getLogger(__name__)

try:
    result = 10 / 0
except ZeroDivisionError:
    logger.exception("Operation failed")  # includes traceback
    raise
```

------------------------------------------------------------------------

## 11. Tiny Patterns Worth Memorizing

  -----------------------------------------------------------------------
  Pattern                             Meaning
  ----------------------------------- -----------------------------------
  `if __name__ == "__main__":`        Run code only when file is executed
                                      directly

  `items.get(key, default)`           Safe dictionary lookup

  `enumerate(items)`                  Index + item

  `zip(a, b)`                         Pair iterables; stops at shortest

  `sorted(items, key=...)`            Custom sorting

  `any(xs)` / `all(xs)`               Any true / all true

  `with ...`                          Guaranteed resource cleanup

  `yield`                             Lazy value production

  `@property`                         Controlled attribute-style access

  `@dataclass`                        Less boilerplate for data models

  `asyncio.gather()`                  Concurrent async operations

  `logging.exception()`               Error message + traceback

  `Path(...)`                         Portable path operations

  `copy.deepcopy(x)`                  Copy nested mutable objects

  `@lru_cache`                        Cache suitable repeated calls
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 12. What Matters Most for AI / Agentic Engineering

1.  **Data handling:** dictionaries, lists, comprehensions, JSON.
2.  **Reliable functions:** type hints, validation, exceptions, clean
    interfaces.
3.  **API integration:** HTTP, timeouts, retries, authentication, rate
    limits.
4.  **Backend:** FastAPI, Pydantic, configuration, modular design.
5.  **Agent tool execution:** structured inputs/outputs, error handling,
    async I/O.
6.  **Production readiness:** logging, tests, dependency management,
    security.
7.  **Advanced Python:** generators, decorators, context managers,
    dataclasses, protocols.

> **Final memory hook:** Data structures move data. Functions organize
> logic. Exceptions make failures explicit. APIs connect systems. Async
> coordinates I/O. Tests and logs make systems maintainable.

### Course topic coverage

This notebook combines your beginner-course topics (setup intentionally
omitted) into quick revision groups: variables/types/operators;
collections and mutability; conditions and loops; functions, recursion,
variable arguments, lambda/map/filter; file handling, OS,
modules/packages/libraries; exception handling---plus OOP, advanced
language features, APIs, async, testing and logging.


---

## 13. JSON, Serialization & Deserialization — Must Know

**Serialization** = convert an in-memory object into a format you can store or send.
**Deserialization** = parse stored/transmitted data back into an in-memory object.

### The four JSON functions

```python
import json

data = {"name": "AXIOM", "enabled": True}

text = json.dumps(data)          # Python object -> JSON string
restored = json.loads(text)       # JSON string -> Python object

with open("data.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2) # Python object -> JSON file

with open("data.json", "r", encoding="utf-8") as f:
    restored = json.load(f)      # JSON file -> Python object
```

**Memory hook:**
- `dumps` = dump to a **string**.
- `loads` = load from a **string**.
- `dump` = dump to a **file-like object**.
- `load` = load from a **file-like object**.

JSON supports objects/dicts, arrays/lists, strings, numbers, booleans and `null`. Python `True`/`False`/`None` become JSON `true`/`false`/`null`.

**Pitfall:** JSON does not natively preserve arbitrary Python objects such as custom class instances, sets, or datetime objects. Convert them to supported values or supply a deliberate encoder/decoder.

---

## 14. Pydantic `BaseModel` — Validate API Data

Pydantic models parse incoming data, validate fields, and provide controlled serialization.

```python
from pydantic import BaseModel, Field

class User(BaseModel):
    name: str
    age: int = Field(ge=0)
    active: bool = True

user = User(name="Raj", age="30")
print(user.age)                  # 30: parsed as an int
print(user.model_dump())         # Python dict
print(user.model_dump_json())    # JSON string

copy_user = User.model_validate({"name": "Ana", "age": 25})
parsed = User.model_validate_json('{"name":"Sam","age":22}')
```

**Key methods (Pydantic v2):**
- `User(...)` — construct and validate a model.
- `model_validate(dict)` — validate Python data.
- `model_validate_json(text)` — parse JSON text and validate.
- `model_dump()` — serialize to a Python dictionary.
- `model_dump_json()` — serialize to a JSON string.

**FastAPI connection:** A Pydantic model used as a request body lets FastAPI validate incoming JSON and return helpful validation errors. Response models can define the shape of API output.

**Important distinction:** `json.loads(text)` parses JSON into ordinary Python values; `User.model_validate_json(text)` parses and validates against a particular model.

---

## 15. `dataclasses.asdict()` vs Pydantic Serialization

Use `asdict()` for dataclass instances; use Pydantic model methods for Pydantic instances.

```python
from dataclasses import dataclass, asdict
import json

@dataclass
class Job:
    name: str
    retries: int = 3

job = Job("research")
payload = asdict(job)            # {"name": "research", "retries": 3}
json_text = json.dumps(payload)  # dict -> JSON string
```

- `dataclasses.asdict(instance)` recursively converts dataclass fields to dictionaries (and recursively handles nested dataclasses and common containers).
- `json.dumps(asdict(instance))` then converts that dictionary to JSON text, provided all values are JSON-serializable.
- Pydantic v2: use `model_dump()` / `model_dump_json()` instead of `asdict()`.

**Rule of thumb:** `asdict()` is not a general-purpose serializer for every Python object.

---

## 16. Dictionary Unpacking: `*`, `**`, `*args`, `**kwargs`

These look similar but are used in different ways.

```python
def create_user(name, role="viewer", active=True):
    return {"name": name, "role": role, "active": active}

settings = {"role": "admin", "active": False}
user = create_user("Raj", **settings)  # unpack dict into keyword arguments

defaults = {"timeout": 10, "retries": 2}
custom = {"retries": 5}
config = {**defaults, **custom}         # merge dictionaries; custom wins

def inspect_args(*args, **kwargs):
    print(args)                         # positional args: tuple
    print(kwargs)                       # keyword args: dict

inspect_args(1, 2, debug=True)
```

- `f(*items)` unpacks an iterable into positional arguments.
- `f(**mapping)` unpacks a mapping into keyword arguments; keys must match acceptable parameter names.
- `*args` collects extra positional arguments.
- `**kwargs` collects extra keyword arguments.
- `{**a, **b}` merges dictionaries; duplicate keys from the right-hand dictionary win.
- `{"fixed": 1, **other}` is a convenient way to build a dictionary with overrides.

**Pitfall:** If you pass the same keyword twice, such as `f(timeout=5, **{"timeout": 10})`, Python raises `TypeError`.

---

## 17. Dunder Methods (Magic Methods)

Dunder means “double underscore.” Python calls these methods for common language operations.

```python
class Task:
    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name

    def __repr__(self):
        return f"Task(name={self.name!r})"

    def __len__(self):
        return len(self.name)

task = Task("research")
print(str(task))     # friendly text
print(repr(task))    # developer representation
print(len(task))     # invokes __len__
```

Useful dunder methods:
- `__init__` — initialize instance state.
- `__str__` — human-readable text.
- `__repr__` — developer/debug representation.
- `__len__` — behavior for `len(obj)`.
- `__iter__` / `__next__` — iteration protocol.
- `__enter__` / `__exit__` — context manager protocol.
- `__eq__` — equality comparison.
- `__getitem__` — indexing behavior.

**Rule:** Use dunder methods to integrate your objects with Python's built-in behavior; don't invent arbitrary dunder names.

---

## 18. List Comprehensions vs Generator Expressions vs `yield`

### List comprehension: builds the full list now

```python
squares = [x * x for x in range(5)]
```

### Generator expression: produces values lazily

```python
squares_gen = (x * x for x in range(5))
first = next(squares_gen)      # 0
remaining = list(squares_gen)  # [1, 4, 9, 16]
```

### Generator function: `yield` produces a sequence over time

```python
def read_ids(limit):
    for item_id in range(limit):
        yield item_id

for item_id in read_ids(3):
    print(item_id)
```

**Differences to remember:**
- `[expression for item in iterable]` → list, eagerly evaluated.
- `(expression for item in iterable)` → generator expression, lazily evaluated.
- `yield` inside a function makes it a generator function; each iteration resumes where it paused.
- Generators are useful for large files, streams, paginated results, and pipelines.
- A generator is generally consumed once; after exhaustion, it does not automatically restart.
- `return` exits a function; `yield` emits a value and suspends the generator.

**Pitfall:** `len(generator)` generally does not work. Convert to a list only if you actually need all values in memory.

---

## 19. File Reading Patterns — Text, JSON & Streaming

```python
from pathlib import Path
import json

path = Path("users.json")

# Entire text file
text = path.read_text(encoding="utf-8")

# Parse JSON text
users = json.loads(text)

# Or use a file object directly
with path.open("r", encoding="utf-8") as f:
    users = json.load(f)

# Write JSON safely with a context manager
with path.open("w", encoding="utf-8") as f:
    json.dump(users, f, indent=2)
```

For large text files, stream line by line rather than reading the entire file:

```python
with open("large.log", encoding="utf-8") as f:
    for line in f:
        if "ERROR" in line:
            print(line.rstrip())
```

- `Path.read_text()` / `write_text()` are convenient for whole text files.
- `json.load(f)` reads JSON from a file object.
- `json.loads(s)` reads JSON from a string.
- Use `with` to ensure the file is closed even if an error occurs.
- For JSON Lines (`.jsonl`), parse each line separately with `json.loads(line)`; a whole JSON Lines file is not one standard JSON document.


---

# OOP in Python — Fast Revision

## 20. OOP Introduction & Core Concepts

**OOP (Object-Oriented Programming)** organizes code around objects that combine **data (attributes)** and **behavior (methods)**.

```python
class Agent:
    def __init__(self, name):
        self.name = name

    def run(self):
        return f"{self.name} is running"

agent = Agent("ResearchAgent")
print(agent.run())
```

- `class` defines a type; `agent` is an instance/object.
- `self` refers to the current instance.
- `__init__` initializes instance state (it is not the object-creation method itself).
- **Attributes** store state; **methods** define behavior.
- Instance attributes belong to an object; class attributes are shared through the class unless shadowed.
- OOP's four commonly taught pillars: **inheritance, polymorphism, encapsulation, abstraction**.

## 21. Inheritance

**Inheritance = a class specializes another class.**

```python
class Tool:
    def execute(self):
        return "Executing tool"

class SearchTool(Tool):
    def execute(self):              # override parent behavior
        return "Searching the web"

tool = SearchTool()
print(tool.execute())
print(isinstance(tool, Tool))       # True
```

- A child class inherits accessible behavior and can override methods.
- `super()` calls parent-class behavior, often inside an overridden method.
- Use inheritance for a genuine **is-a** relationship.
- Prefer composition when an object simply **has or uses** another object.

```python
class AuditedTool(Tool):
    def execute(self):
        result = super().execute()
        return f"[AUDIT] {result}"
```

## 22. Polymorphism

**Polymorphism = the same operation works with different object types.**

```python
class EmailTool:
    def execute(self):
        return "Sending email"

class SearchTool:
    def execute(self):
        return "Searching"

def run_tool(tool):
    return tool.execute()

for tool in [EmailTool(), SearchTool()]:
    print(run_tool(tool))
```

- Python commonly uses **duck typing**: if an object supports the needed operation, it can be used.
- Method overriding lets a subclass provide its own implementation.
- Polymorphism helps agent systems call different tools through a shared interface without hardcoding every type.
- `typing.Protocol` can document/check an expected interface for static type checking.

## 23. Encapsulation

**Encapsulation = keep state and the operations that manage it together; control how state is accessed.**

```python
class Account:
    def __init__(self, balance=0):
        self._balance = balance  # convention: internal use

    @property
    def balance(self):
        return self._balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("Amount must be positive")
        self._balance += amount
```

- `_name` means “internal by convention”; it is not truly private.
- `__name` triggers name mangling, mainly to avoid accidental subclass name clashes; it is not strong security.
- Properties allow validated or computed attribute access.
- Encapsulation prevents arbitrary state changes from bypassing important rules.

## 24. Abstraction

**Abstraction = expose what an object can do while hiding implementation details.**

```python
from abc import ABC, abstractmethod

class ModelProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        ...

class DemoProvider(ModelProvider):
    def generate(self, prompt: str) -> str:
        return f"Generated: {prompt}"

provider = DemoProvider()
print(provider.generate("Summarize this"))
```

- `ABC` defines an abstract base class.
- `@abstractmethod` requires concrete subclasses to implement a method before they can be instantiated.
- Consumers depend on the interface (`generate`), not the provider's internal details.
- Use abstractions when multiple implementations must be interchangeable; avoid unnecessary abstraction for tiny scripts.

## 25. Magic (Dunder) Methods

**Magic methods let user-defined objects work naturally with Python syntax and built-ins.**

```python
class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __repr__(self):
        return f"Vector({self.x}, {self.y})"

    def __len__(self):
        return 2

v = Vector(3, 4)
print(v)       # Vector(3, 4), via __repr__ when no __str__
print(len(v))  # 2, calls __len__
```

Common methods:
- `__init__` — initialize instance state.
- `__str__` — user-friendly text.
- `__repr__` — developer/debug representation.
- `__len__` — `len(obj)`.
- `__eq__` — `obj1 == obj2`.
- `__iter__` / `__next__` — iteration.
- `__getitem__` — indexing.
- `__enter__` / `__exit__` — `with` protocol.
- `__add__`, `__sub__`, `__mul__` — operator behavior.

**Note:** Prefer implementing only the methods that make sense for your type.

## 26. Operator Overloading

**Operator overloading = define what operators such as `+` mean for your own class.**

```python
class Money:
    def __init__(self, amount):
        self.amount = amount

    def __add__(self, other):
        if not isinstance(other, Money):
            return NotImplemented
        return Money(self.amount + other.amount)

    def __repr__(self):
        return f"Money({self.amount})"

total = Money(10) + Money(15)
print(total)  # Money(25)
```

- `__add__` → `+`; `__sub__` → `-`; `__mul__` → `*`.
- `__truediv__` → `/`; `__eq__` → `==`; `__lt__` → `<`.
- Return `NotImplemented` when the other operand type is unsupported, allowing Python to try the reflected operation or report the normal failure.
- Related reflected methods include `__radd__`; in-place operations may use `__iadd__`.
- Overload operators only when the meaning is intuitive and consistent.

### OOP memory hook

- **Class/object:** blueprint / instance.
- **Inheritance:** is-a.
- **Polymorphism:** same call, different behavior.
- **Encapsulation:** protect valid state changes.
- **Abstraction:** depend on a simple interface.
- **Magic methods:** connect objects to Python's built-in protocols.
- **Operator overloading:** customize operators such as `+` for your own objects.
