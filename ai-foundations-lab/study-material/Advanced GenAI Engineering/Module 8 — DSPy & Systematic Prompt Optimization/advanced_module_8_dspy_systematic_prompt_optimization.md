# Advanced Module 8 — DSPy & Systematic Prompt Optimization

> **Goal:** Move from manually tweaking prompts to a repeatable workflow that defines task inputs/outputs, measures quality on examples, optimizes prompts or demonstrations, and validates improvements on held-out data.
>
> **Prerequisites:** Python, structured LLM outputs, and the evaluation concepts from Advanced Modules 3–4.
>
> **Key principle:** Prompt optimization is an experiment, not a guarantee. An optimizer can overfit the examples and metrics you give it.

---

## 1. What DSPy changes

In a conventional LLM app, you write a prompt string and call a model. If results are poor, you manually edit the prompt.

DSPy encourages you to describe:
- the **task signature** (inputs and expected outputs),
- a **module/program** that performs the task,
- a **metric** that scores results,
- a **training/development set** with examples,
- an **optimizer** that proposes better instructions or demonstrations.

The optimizer uses examples and a metric to search for a better program configuration. It does not automatically guarantee correctness, safety, or generalization.

### When it is useful

- Classification or routing with a clear expected label.
- Structured extraction with a verifiable schema.
- Query rewriting with retrieval-quality metrics.
- RAG answer generation with reviewed references and grounding checks.
- Multi-step programs where components can be evaluated separately.

### When manual prompts may be enough

- A simple, stable task with little variation.
- Very few labeled examples.
- No reliable evaluation metric.
- Tasks where each output needs expert review and no automated proxy is trustworthy.

## 2. Install and configure a model

DSPy APIs and optimizer names evolve. Pin a version in your project and consult the docs for that release. This guide uses the current-style concepts and a small classification example; model setup may vary by provider.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U dspy
```

Set the API key in your shell or secret manager rather than hard-coding it:

```bash
export OPENAI_API_KEY="..."
```

Illustrative configuration:

```python
import dspy

lm = dspy.LM("openai/gpt-4o-mini")
dspy.configure(lm=lm)
```

Use a model identifier supported by your installed DSPy/provider adapter. For a local model, configure the corresponding DSPy-compatible endpoint or adapter and verify its capabilities. Never commit `.env` files or keys.

## 3. Define a task signature

A DSPy `Signature` specifies the input and output fields. Descriptions should be precise enough that you can score the output.

```python
import dspy

class TicketRoute(dspy.Signature):
    """Route a support ticket to exactly one allowed team."""
    ticket_text: str = dspy.InputField(
        desc="The user's support ticket text."
    )
    team: str = dspy.OutputField(
        desc="One of: billing, account, technical, other."
    )
```

A simple module:

```python
class TicketRouter(dspy.Module):
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(TicketRoute)

    def forward(self, ticket_text: str):
        return self.predict(ticket_text=ticket_text)


router = TicketRouter()
result = router(ticket_text="I was charged twice for my subscription.")
print(result.team)
```

The model may still return an unexpected label. Validate outputs in application code:

```python
ALLOWED_TEAMS = {"billing", "account", "technical", "other"}

def validate_team(team: str) -> str:
    normalized = team.strip().lower()
    if normalized not in ALLOWED_TEAMS:
        raise ValueError(f"Unexpected team label: {team!r}")
    return normalized
```

Do not confuse a typed interface with guaranteed valid behavior. The output still needs validation.

## 4. Build reviewed examples

Optimizers need examples that represent the task, including edge cases. Avoid using only easy or repetitive cases.

```python
import dspy

trainset = [
    dspy.Example(
        ticket_text="I was charged twice this month.",
        team="billing",
    ).with_inputs("ticket_text"),
    dspy.Example(
        ticket_text="I cannot reset my password.",
        team="account",
    ).with_inputs("ticket_text"),
    dspy.Example(
        ticket_text="The mobile app crashes when I upload a file.",
        team="technical",
    ).with_inputs("ticket_text"),
    dspy.Example(
        ticket_text="Can you tell me your office opening hours?",
        team="other",
    ).with_inputs("ticket_text"),
]

devset = [
    dspy.Example(
        ticket_text="My invoice includes a fee I don't recognize.",
        team="billing",
    ).with_inputs("ticket_text"),
    dspy.Example(
        ticket_text="I lost access to my account after changing phones.",
        team="account",
    ).with_inputs("ticket_text"),
]
```

For a real task, use more than a handful of examples. Keep a separate held-out test set that is not used to select prompts or optimizer settings.

## 5. Define an explicit metric

Start with a deterministic metric when possible. For classification, exact match is simple and reproducible.

```python
def exact_match(example, prediction, trace=None) -> float:
    expected = example.team.strip().lower()
    actual = str(prediction.team).strip().lower()
    return float(actual == expected)
```

For RAG or extraction, metrics can be more complex:
- Did the query rewrite improve Recall@k or MRR?
- Are extracted relations supported by the source quote?
- Are all required JSON fields present and valid?
- Are answer claims supported by retrieved evidence?
- Did the answer abstain when the source corpus lacked the answer?

Avoid defining success as “the answer sounds good.” Write explicit rules, and use human review when correctness is difficult to automate.

## 6. Optimize a small program

DSPy has multiple optimizers. Their names, arguments, and supported requirements may change across versions. A common pattern is to use a bootstrap-based few-shot optimizer to select demonstrations and compile the program against a metric.

Illustrative example:

```python
# Check the API and optimizer availability in your pinned DSPy release.
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(
    metric=exact_match,
    max_bootstrapped_demos=3,
    max_labeled_demos=4,
)

optimized_router = optimizer.compile(
    TicketRouter(),
    trainset=trainset,
)

prediction = optimized_router(
    ticket_text="My card was charged twice."
)
print(prediction.team)

optimized_router.save("ticket_router.json")
```

If the import path or optimizer signature differs in your installed version, follow that release's official optimizer documentation. Pin DSPy and keep the exact training data and configuration with the experiment.

### What the optimizer is doing conceptually

1. Runs the program on examples.
2. Uses the metric to identify useful demonstrations or configurations.
3. Constructs candidate programs.
4. Evaluates candidates against the supplied examples/metric.
5. Produces a compiled program configuration.

Optimization can consume additional model calls and may be nondeterministic. Budget for cost and time.

## 7. Evaluate baseline vs optimized program

Do not assume the compiled program is better. Run the same held-out examples through both programs.

```python
from dspy.evaluate import Evaluate

evaluator = Evaluate(
    devset=devset,
    metric=exact_match,
    num_threads=1,
    display_progress=True,
    display_table=True,
)

baseline_score = evaluator(TicketRouter())
optimized_score = evaluator(optimized_router)

print("Baseline score:", baseline_score)
print("Optimized score:", optimized_score)
```

The precise return format and evaluator parameters may vary by DSPy release. Confirm against the version you pinned.

For a real experiment, record:
- DSPy version and optimizer name/configuration,
- model/provider and model version,
- train/dev/test dataset versions,
- metric definition,
- baseline and optimized scores,
- model-call count, latency, and cost,
- representative failures.

Do not select the final system only because it improved the development score. Use a held-out test set once the optimization choices are fixed.

## 8. Prompt optimization for RAG and query rewriting

A classification task is a clean introduction. In a RAG pipeline, optimize a component against the actual goal instead of using a generic LLM judge score alone.

### Example: query rewriting

Input: the user's conversational question and the chat context.

Output: one standalone search query, preserving key identifiers and constraints.

A useful metric could combine:
- exact preservation of identifiers,
- retrieval Recall@k,
- retrieval MRR,
- query length or latency penalty.

Example conceptual score:

```python
def query_rewrite_score(
    preserves_required_terms: bool,
    recall_at_5: float,
    latency_seconds: float,
) -> float:
    latency_penalty = min(latency_seconds / 5.0, 1.0)
    return (
        0.25 * float(preserves_required_terms)
        + 0.65 * recall_at_5
        + 0.10 * (1.0 - latency_penalty)
    )
```

The weights are illustrative. Choose weights based on product requirements and validate that the composite score matches human judgments. If retrieval recall is the main objective, do not let a superficial fluency score dominate the metric.

### Example: structured extraction

Use a metric that checks:
- schema validity,
- required-field coverage,
- exact evidence quote match,
- entity/relation correctness against labels.

A candidate that produces well-formed JSON but invents relations should not receive a high score.

## 9. Avoid overfitting and evaluation leakage

Common risks:
- Tuning on the test set repeatedly.
- Having near-duplicate examples in train and test.
- Using labels generated by the same model being optimized without review.
- Defining a metric that rewards style rather than correctness.
- Optimizing one aggregate score while a critical category regresses.
- Changing data, model, and prompt simultaneously so results become uninterpretable.

Recommended split:
- **Train:** examples available to the optimizer.
- **Development:** used for configuration and model selection.
- **Test:** held out until decisions are complete.

For small datasets, split by source/customer/topic where possible rather than random rows alone. This reduces leakage from near-duplicate content.

Always inspect per-category performance and failures. If a safety-critical class drops, do not ship just because the overall score rises.

## 10. Save, version, and deploy optimized programs

Treat a compiled program as a versioned artifact, not a magic black box.

Store:
- compiled program configuration,
- source code version,
- optimizer settings,
- dataset version or immutable reference,
- metric version,
- model/provider version,
- evaluation report,
- date and responsible reviewer.

Deployment pattern:
1. Compile and evaluate offline.
2. Run held-out acceptance tests.
3. Compare latency and cost.
4. Shadow the new program if possible.
5. Roll out gradually.
6. Monitor real failures and revert if thresholds are breached.

Never let an optimizer automatically deploy its own output into a production environment without a separate evaluation and approval gate.

## 11. Mini-project: optimize a support-ticket router

### Tasks

1. Define a small set of allowed ticket categories.
2. Create reviewed train, dev, and held-out test datasets.
3. Build a DSPy signature and module.
4. Define exact-match and invalid-label metrics.
5. Evaluate the baseline program.
6. Compile an optimized version using a supported optimizer.
7. Compare baseline and optimized performance on dev data.
8. Evaluate the final candidate once on the held-out test set.
9. Record model calls, latency, and cost.
10. Inspect misclassifications and category-level metrics.

### Acceptance checklist

- [ ] Inputs and outputs are explicitly defined.
- [ ] Output values are validated in application code.
- [ ] Training examples are reviewed and representative.
- [ ] Train/dev/test splits are separated.
- [ ] Baseline performance is recorded before optimization.
- [ ] Optimizer version and configuration are pinned.
- [ ] The metric reflects actual product quality.
- [ ] Held-out results are measured only after tuning decisions.
- [ ] Latency, cost, and per-category failures are reviewed.
- [ ] Optimized artifacts are versioned and can be rolled back.

## 12. Common mistakes

- **Treating DSPy as a magic prompt improver:** results depend on data, metric, model, and optimizer.
- **Optimizing without a metric:** the system has no explicit definition of “better.”
- **Using too few examples:** improvements may be unstable or misleading.
- **Leaking test data:** scores become overoptimistic.
- **Ignoring safety categories:** aggregate accuracy can hide serious regressions.
- **Assuming API stability:** pin DSPy and use docs for that version.
- **Deploying immediately:** require a separate test and approval gate.
- **Forgetting operational cost:** optimization can increase model calls and latency.

## 13. Quick revision

- DSPy defines tasks as signatures/programs and improves them against a metric.
- Start with deterministic metrics whenever possible.
- Use reviewed examples and separate train, dev, and test sets.
- Compare baseline and optimized programs.
- Inspect category-level regressions and operational costs.
- Pin versions, save compiled artifacts, and gate production rollout.

## 14. Official documentation

- DSPy documentation: https://dspy.ai/
- DSPy GitHub: https://github.com/stanfordnlp/dspy
- DSPy tutorials: https://dspy.ai/tutorials/
- Pydantic: https://docs.pydantic.dev/
- pytest: https://docs.pytest.org/

**Next module:** Advanced Module 9 — LangGraph State Machines & Execution Graphs: model workflows as explicit state, nodes, edges, conditional routes, and bounded loops.
