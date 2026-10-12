# Streamlit --- Handwritten-Style Quick Revision Notes

### Intermediate • Python dashboards, data apps & AI interfaces

> **Revision style:** Remember the rule, scan the example, note the
> pitfall. Setup basics intentionally omitted.

------------------------------------------------------------------------

## 1. Streamlit Mental Model

**Streamlit turns a Python script into an interactive web app.** The
script generally reruns from top to bottom when a user interacts with a
widget.

``` python
import streamlit as st

st.set_page_config(page_title="AI Console", layout="wide")
st.title("AI Console")
st.write("A quick interactive app")
name = st.text_input("Your name")
if st.button("Greet"):
    st.success(f"Hello, {name}!")
```

-   `st.*` functions render UI elements.
-   Widgets return values that your Python code can use.
-   Interactions usually trigger a rerun.
-   Put `st.set_page_config()` near the top of the script.
-   Keep app logic separate from UI logic as the project grows.

**Pitfall:** A normal variable resets when the script reruns. Use
Session State when a value must persist between reruns.

------------------------------------------------------------------------

## 2. Display Elements & Layout

``` python
st.title("Dashboard")
st.header("Overview")
st.subheader("Metrics")
st.markdown("**Bold** and `inline code`")
st.code("print('hello')", language="python")
st.metric("Accuracy", "94%", delta="2%")
st.caption("Last refreshed recently")

left, right = st.columns(2)
with left:
    st.info("Status: healthy")
with right:
    st.warning("Review pending")

with st.expander("Details"):
    st.write({"records": 120, "errors": 2})
```

-   Text: `st.write`, `st.markdown`, `st.caption`, `st.code`.
-   Status: `st.success`, `st.info`, `st.warning`, `st.error`,
    `st.exception`.
-   Layout: `st.columns`, `st.container`, `st.expander`, `st.tabs`,
    `st.sidebar`.
-   Use columns for side-by-side content, not as a rigid CSS grid
    replacement.
-   Use `st.dataframe(df)` for interactive data viewing and
    `st.table(data)` for a static table.

------------------------------------------------------------------------

## 3. Input Widgets

``` python
prompt = st.text_area("Prompt")
temperature = st.slider("Temperature", 0.0, 1.0, 0.3)
model = st.selectbox("Model", ["Model A", "Model B"])
enabled = st.checkbox("Enable analysis")
uploaded = st.file_uploader("Upload a file")
run = st.button("Run")

if run:
    st.write({"model": model, "temperature": temperature})
```

Common widgets: - Text: `st.text_input`, `st.text_area`. - Choice:
`st.selectbox`, `st.multiselect`, `st.radio`, `st.checkbox`. - Numeric:
`st.number_input`, `st.slider`. - Actions: `st.button`,
`st.download_button`, `st.form_submit_button`. - Files:
`st.file_uploader`. - Date/time: `st.date_input`, `st.time_input`. -
Widget values are Python values (or `None` where applicable), not HTML
form objects.

**Pitfall:** A button is true for the run triggered by its click; it is
not a persistent Boolean. Store longer-lived state in
`st.session_state`.

------------------------------------------------------------------------

## 4. Session State, Keys & Callbacks

**Session State preserves per-user-session values across reruns.**

``` python
if "count" not in st.session_state:
    st.session_state.count = 0

def increment():
    st.session_state.count += 1

st.button("Increment", on_click=increment)
st.write("Count:", st.session_state.count)
```

-   Use `st.session_state["key"]` or attribute syntax.
-   Give widgets explicit, unique `key=` values when identity or
    persistence matters.
-   `on_change` / `on_click` callbacks run as part of the widget
    interaction flow.
-   Session State is session-scoped, not a durable database.
-   Avoid setting a widget's state after that widget has already been
    instantiated in the same run.

**Pattern:** Initialize state once, update it through callbacks, render
UI from the state.

------------------------------------------------------------------------

## 5. Forms --- Submit Related Inputs Together

Forms avoid rerunning the app for each change inside the form; values
are sent when the form is submitted.

``` python
with st.form("research_form"):
    ticker = st.text_input("Ticker", value="MSFT")
    horizon = st.selectbox("Horizon", ["Short", "Long"])
    submitted = st.form_submit_button("Analyze")

if submitted:
    st.write({"ticker": ticker.upper(), "horizon": horizon})
```

-   Every form needs a submit button.
-   Use forms when several inputs should be applied as one action.
-   Widgets inside a form generally cannot use callbacks like ordinary
    widgets.
-   Values outside the form may cause normal reruns independently.

------------------------------------------------------------------------

## 6. Execution Flow, Reruns & Fragments

-   The normal execution model reruns the script after widget
    interactions.
-   `st.rerun()` explicitly requests a rerun; use sparingly to avoid
    loops.
-   Use callbacks to update state rather than forcing reruns
    unnecessarily.
-   For expensive work, use caching rather than assuming the script runs
    only once.
-   Streamlit fragments (where supported by the installed version) allow
    a portion of the app to rerun independently.

**Pitfall:** Code written directly at top level executes again on
reruns. Avoid accidental duplicate API calls, writes, or expensive
computations.

------------------------------------------------------------------------

## 7. Caching: `st.cache_data` vs `st.cache_resource`

``` python
import streamlit as st
import pandas as pd

@st.cache_data(ttl=300)
def load_prices(symbol):
    # Replace with a real data-source call
    return pd.DataFrame({"close": [100, 102, 101]})

@st.cache_resource
def get_shared_client():
    # Construct a reusable client/connection here
    return SomeClient()
```

-   `st.cache_data`: cache data results; returned values are copied for
    callers.
-   `st.cache_resource`: cache shared resources such as a model,
    connection pool, or client.
-   `ttl` controls expiry time; `max_entries` limits stored entries.
-   Cached functions should have clear, stable inputs.
-   Use a resource cache carefully: the resource may be shared across
    sessions, so ensure it is safe for concurrent use.
-   Don't cache user-specific or secret-bearing data under overly broad
    keys.
-   Cache invalidation and freshness matter for live market or rapidly
    changing API data.

**Memory hook:** Data result → `cache_data`; shared heavyweight object →
`cache_resource`.

------------------------------------------------------------------------

## 8. DataFrames, Charts & Metrics

``` python
import pandas as pd
import streamlit as st

df = pd.DataFrame({
    "symbol": ["MSFT", "NVDA", "AAPL"],
    "price": [420, 130, 230],
})
st.dataframe(df, use_container_width=True)
st.bar_chart(df.set_index("symbol")["price"])
st.metric("Tracked symbols", len(df))
```

-   `st.dataframe()` supports interactive inspection.
-   `st.bar_chart()`, `st.line_chart()`, and `st.area_chart()` cover
    quick charts.
-   Use chart libraries such as Plotly or Altair for more customized
    visualization.
-   Validate columns, units, missing values, and sorting before
    displaying data.
-   For financial data, clearly label currency, time range, and whether
    values are live, delayed, or simulated.

------------------------------------------------------------------------

## 9. File Uploads & Downloads

``` python
uploaded = st.file_uploader("Upload JSON", type=["json"])

if uploaded is not None:
    import json
    try:
        data = json.load(uploaded)
        st.json(data)
        st.download_button(
            "Download JSON",
            data=json.dumps(data, indent=2),
            file_name="result.json",
            mime="application/json",
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        st.error(f"Invalid JSON: {exc}")
```

-   `st.file_uploader()` returns an uploaded file-like object or `None`.
-   Restrict expected file types, but don't treat the extension as proof
    that content is safe.
-   Validate file size and content; handle decoding and parse errors.
-   `st.download_button()` sends content to the user's browser.
-   Uploaded files may be held in memory; avoid assuming they are
    permanent storage.

------------------------------------------------------------------------

## 10. Calling APIs & Handling Errors

``` python
import requests
import streamlit as st

def fetch_status(url):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.json()

if st.button("Check service"):
    try:
        with st.spinner("Checking..."):
            result = fetch_status("https://api.example.com/status")
        st.json(result)
    except requests.RequestException as exc:
        st.error(f"Service request failed: {exc}")
```

-   Set timeouts on HTTP calls.
-   Use `raise_for_status()` before trusting the response body.
-   Handle network, timeout, validation, and API errors deliberately.
-   `st.spinner()` communicates that work is happening.
-   `st.status()` can show progress/status details for longer tasks.
-   Never expose stack traces, credentials, or internal URLs to
    untrusted users.

------------------------------------------------------------------------

## 11. AI Chat UI Pattern

``` python
import streamlit as st

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    answer = "Connect your model/API here."
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
```

-   `st.chat_message()` renders a chat bubble.
-   `st.chat_input()` collects a user message.
-   Store conversation history in Session State for a basic prototype.
-   For persistent history, use a database or dedicated storage.
-   For production, handle token limits, API errors, timeouts,
    cancellation, and privacy.
-   Don't trust model output as HTML or executable code.

------------------------------------------------------------------------

## 12. Streaming Responses

Streamlit can render chunks as they arrive, using `st.write_stream()` in
versions that support it.

``` python
import streamlit as st
import time

def token_stream():
    for word in ["Hello", " from", " the", " model", "."]:
        time.sleep(0.1)  # Demonstration only
        yield word

if st.button("Stream demo"):
    result = st.write_stream(token_stream())
    st.caption(f"Completed: {result}")
```

-   A streaming generator yields text or supported chunks over time.
-   Many model SDKs expose a stream/iterator; adapt it to the format
    Streamlit expects.
-   Handle stream exceptions and partial results.
-   Avoid artificial sleeps in real apps; they are only for demos.

------------------------------------------------------------------------

## 13. Multipage Apps & Project Structure

A simple structure:

``` text
app/
  streamlit_app.py
  pages/
    1_Research.py
    2_Settings.py
  services/
    market_data.py
    research.py
  models/
    schemas.py
  .streamlit/
    secrets.toml
```

-   `pages/` is a conventional multipage pattern supported by Streamlit;
    newer navigation APIs may also be available depending on version.
-   Put reusable business logic in ordinary Python modules.
-   Keep UI files focused on layout and interaction.
-   Use stable names and keys for widgets.
-   Separate development configuration from production secrets.

------------------------------------------------------------------------

## 14. Secrets, Security & Deployment

**Never hardcode API keys in source code or commit secrets to Git.**

``` python
import streamlit as st

api_key = st.secrets["MY_API_KEY"]
```

-   Configure secrets using Streamlit's supported secrets mechanism for
    your deployment.
-   For local development, `.streamlit/secrets.toml` should not be
    committed.
-   Validate user inputs and uploaded files.
-   Apply authorization on the backend; hiding a UI element is not
    access control.
-   Avoid rendering untrusted HTML.
-   Protect logs and cached data from exposing private information.
-   Deploy with dependencies specified and compatible Python/package
    versions.
-   Verify secrets, networking, storage, resource limits, and health
    after deployment.

------------------------------------------------------------------------

## 15. Common Pitfalls Checklist

-   [ ] A normal variable resets on rerun → use Session State when
    appropriate.
-   [ ] Repeated API calls → use caching, explicit actions, or suitable
    callbacks.
-   [ ] Duplicate widget identity → assign unique stable keys.
-   [ ] State assigned after widget creation → initialize/update state
    in the right execution order.
-   [ ] Slow long-running action → spinner/status, timeouts, and
    caching.
-   [ ] Shared cached client not thread-safe → review concurrency
    safety.
-   [ ] Secrets in code or Git → use secrets/configuration.
-   [ ] Uploaded file assumed trustworthy → validate content, size, and
    parsing.
-   [ ] Session State assumed permanent → persist important data
    externally.
-   [ ] Simulated values presented as live → label provenance clearly.

------------------------------------------------------------------------

## 16. Quick API Cheat Sheet

  Need                        Streamlit API
  --------------------------- ----------------------------------------------
  Title / text                `st.title`, `st.write`, `st.markdown`
  Side-by-side layout         `st.columns`
  Sidebar                     `st.sidebar`
  User input                  `st.text_input`, `st.selectbox`, `st.slider`
  Action                      `st.button`
  Grouped submission          `st.form`, `st.form_submit_button`
  Persistent session values   `st.session_state`
  Data table                  `st.dataframe`
  Chart                       `st.line_chart`, `st.bar_chart`
  Upload / download           `st.file_uploader`, `st.download_button`
  Progress feedback           `st.spinner`, `st.progress`, `st.status`
  AI chat                     `st.chat_input`, `st.chat_message`
  Streaming                   `st.write_stream`
  Cache data                  `st.cache_data`
  Cache shared resources      `st.cache_resource`
  Show structured JSON        `st.json`
  Trigger rerun               `st.rerun`

> **Final memory hook:** Widgets collect input. Reruns update the
> script. Session State remembers per-session values. Caching avoids
> repeated work. Forms batch input. Secrets protect credentials. Keep
> business logic separate from UI.
