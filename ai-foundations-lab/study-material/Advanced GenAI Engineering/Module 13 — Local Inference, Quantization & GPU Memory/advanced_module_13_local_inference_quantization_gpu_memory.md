# Advanced Module 13 — Local Inference, Quantization & GPU Memory

> **Goal:** Understand how local language models run, estimate memory requirements, choose quantization levels, deploy models with Ollama, and benchmark local inference fairly.
>
> **Prerequisites:** Module 1 (model providers) and basic Python/API familiarity.
>
> **Core principle:** A model fitting in memory does not guarantee useful speed, good answers, or production reliability. Measure all three.

---

## 1. What local inference means

With local inference, model weights and inference execute on hardware you control or manage. Tools such as Ollama simplify downloading and serving models through a local API.

Potential benefits:
- data can remain inside your controlled environment,
- predictable local API behavior after model setup,
- offline use for supported workflows,
- control over model versions and serving settings.

Tradeoffs:
- hardware and operational cost,
- limited context and throughput on smaller hardware,
- model quality may be lower than larger hosted models,
- patching, access control, logging, and availability become your responsibility,
- local models can still produce unsafe or incorrect output.

Local does not automatically mean private or secure. Review telemetry, network exposure, logs, downloaded model provenance, and access controls.

## 2. Model parameters and memory

A model with \(P\) parameters requires approximately:

\[
\text{Weight memory} \approx P \times \text{bytes per parameter}
\]

For a model with 8 billion parameters, the rough weight-only estimates are:

| Weight representation | Approx. bytes/parameter | Weight memory |
|---|---:|---:|
| FP32 | 4 | 32 GB |
| FP16/BF16 | 2 | 16 GB |
| 8-bit | 1 | 8 GB |
| 4-bit | 0.5 | 4 GB |

These are **idealized weight-only estimates**, not guaranteed runtime requirements. Actual quantized files include scales, metadata, and sometimes mixed-precision tensors. Runtime buffers, compute workspace, context cache, and the operating system need additional memory.

Use these estimates for initial planning, not as a hardware compatibility guarantee.

## 3. KV cache: context consumes memory too

During generation, transformer models commonly keep a key/value (KV) cache for tokens already processed. Its memory grows with sequence length and depends on model architecture, number of layers, attention heads, cache precision, and batching.

A simplified intuition is:

\[
\text{KV memory} \propto
\text{layers} \times \text{tokens} \times
\text{KV width} \times \text{bytes per value}
\]

Consequences:
- longer contexts increase memory use,
- simultaneous requests increase aggregate memory pressure,
- larger batches can improve throughput but require more memory,
- models with grouped-query attention may use less KV memory than otherwise similar models.

Do not size a server from model weights alone. Benchmark your intended context length and concurrency.

## 4. Quantization tradeoffs

Quantization represents weights using fewer bits, reducing storage and often improving memory efficiency.

| Approach | Typical advantage | Typical tradeoff |
|---|---|---|
| FP16/BF16 | Higher numerical precision | High memory requirement |
| 8-bit | Smaller weights, often modest quality change | Still relatively memory-intensive |
| 4-bit | Much lower memory requirement | Quality and speed depend on model and quantization method |
| More aggressive quantization | May fit on smaller hardware | Greater risk of degraded reasoning or formatting |

The bit count alone does not determine speed. Kernel support, memory bandwidth, CPU/GPU placement, and serving implementation matter.

Evaluate the exact model, quantization, prompt lengths, and tasks you intend to use. Do not assume one quantization format is universally best.

## 5. CPU, GPU, and unified memory

- **CPU inference:** broad compatibility, but token generation can be slow for larger models.
- **Discrete GPU:** can provide much faster inference when weights and cache fit in VRAM.
- **Apple unified memory:** CPU and GPU share a memory pool, but not all memory is available to the model; applications and OS also consume it.
- **Partial GPU offload:** some layers run on the GPU while others run on the CPU. This can make a model fit but may reduce throughput.
- **Multiple GPUs:** behavior depends on the serving engine, model layout, interconnect, and configuration.

Check actual device placement and memory use rather than assuming the model uses the accelerator just because one is installed.

## 6. Estimate before downloading

Use a quick calculation:

```python
def weight_memory_gb(parameters_billions: float, bits_per_parameter: float) -> float:
    # Decimal GB approximation. Real runtime needs additional memory.
    return parameters_billions * 1e9 * bits_per_parameter / 8 / 1e9


for bits in (16, 8, 4):
    print(f"8B model at {bits}-bit: ~{weight_memory_gb(8, bits):.1f} GB weights")
```

Expected output:

```text
8B model at 16-bit: ~16.0 GB weights
8B model at 8-bit: ~8.0 GB weights
8B model at 4-bit: ~4.0 GB weights
```

This deliberately excludes runtime overhead and KV cache. Keep a memory margin and verify the actual artifact size and serving requirements.

## 7. Install and run Ollama

Install Ollama using the official instructions for your operating system: https://ollama.com/download

Check that the CLI is available:

```bash
ollama --version
```

Find a model suitable for your machine from the official library: https://ollama.com/library

Then pull a model by its exact library name:

```bash
ollama pull <model-name>
ollama run <model-name>
```

Replace `<model-name>` with a real model tag from the library. Model names, tags, license terms, quantization, and hardware requirements vary. Review the model's details before using it.

To see locally available models:

```bash
ollama list
```

To inspect a local model's metadata:

```bash
ollama show <model-name>
```

## 8. Call the local Ollama API

Ollama normally exposes a local HTTP API at `http://localhost:11434` when its service is running. Confirm the address and security configuration for your installation.

Example with Python:

```bash
pip install requests
```

```python
import requests

MODEL = "replace-with-your-model-tag"

response = requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Explain retrieval-augmented generation in three bullets."
            }
        ],
        "stream": False,
    },
    timeout=120,
)
response.raise_for_status()
payload = response.json()
print(payload["message"]["content"])
```

This example uses the native Ollama API. The exact response schema and supported request options may evolve; use the current API documentation when pinning an integration.

### Operational warning

Do not expose a local model API directly to an untrusted network. Put authentication, authorization, network restrictions, rate limits, and request-size limits in front of it if remote access is needed. Treat generated output as untrusted.

## 9. Streaming output

Streaming can improve perceived latency because the client receives text before the full answer is complete.

```python
import json
import requests

with requests.post(
    "http://localhost:11434/api/chat",
    json={
        "model": "replace-with-your-model-tag",
        "messages": [{"role": "user", "content": "Give a short explanation of embeddings."}],
        "stream": True,
    },
    stream=True,
    timeout=120,
) as response:
    response.raise_for_status()
    for line in response.iter_lines():
        if not line:
            continue
        event = json.loads(line)
        message = event.get("message", {})
        print(message.get("content", ""), end="", flush=True)
        if event.get("done"):
            break
print()
```

Production clients should handle partial output, disconnects, timeouts, cancellation, and error events. Do not assume that receiving a few chunks means the overall request succeeded.

## 10. Use Ollama through LangChain

LangChain integration packages and class names can change. Install the relevant integration and verify its current documentation.

```bash
pip install -U langchain-ollama
```

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="replace-with-your-model-tag",
    temperature=0,
)

response = llm.invoke("List three benefits of a local LLM.")
print(response.content)
```

Keep model configuration outside source code for real applications. Record the model tag and quantization in your deployment configuration so test results can be reproduced.

## 11. Benchmark the right things

Do not evaluate a local model by running one prompt and deciding whether it “feels fast.”

Measure:
- **time to first token (TTFT):** how long until output starts,
- **tokens per second:** generation throughput,
- **end-to-end latency:** total response time,
- **peak memory:** CPU RAM and accelerator memory,
- **failure rate:** timeouts, out-of-memory errors, malformed output,
- **quality:** task accuracy, citation correctness, tool-call correctness,
- **concurrency:** how performance changes with simultaneous requests.

Use representative prompts and repeat each test. Separate cold-start latency from warm requests. Compare the same prompts and settings across models.

### Simple end-to-end benchmark

```python
import time
import requests

url = "http://localhost:11434/api/chat"
payload = {
    "model": "replace-with-your-model-tag",
    "messages": [{
        "role": "user",
        "content": "Explain the difference between vector search and BM25 in 150 words."
    }],
    "stream": False,
}

start = time.perf_counter()
response = requests.post(url, json=payload, timeout=180)
elapsed = time.perf_counter() - start
response.raise_for_status()
data = response.json()

text = data["message"]["content"]
print(f"Wall-clock seconds: {elapsed:.2f}")
print(f"Output characters: {len(text)}")
print(f"Reported prompt tokens: {data.get('prompt_eval_count')}")
print(f"Reported output tokens: {data.get('eval_count')}")
print(f"Reported generation duration (ns): {data.get('eval_duration')}")
```

Ollama response metadata can provide timing and token counts. Check current API semantics before deriving throughput; do not divide by an absent or zero duration. For fair comparisons, run multiple repetitions and report median and tail latency, not just the fastest run.

## 12. Model selection for a task

Choose a model based on measured requirements:

| Workload | What to evaluate |
|---|---|
| Classification/routing | Accuracy, structured output, latency |
| Coding | Test pass rate, repository context, tool-use behavior |
| RAG answer generation | Grounding, citation correctness, abstention |
| Summarization | Coverage of key facts and preservation of caveats |
| Tool calling | Schema adherence, correct arguments, safe refusal |
| Long-context analysis | Retrieval from distant context, memory use, latency |

A smaller quantized model can be a good fit for simple tasks. A larger model may be needed for difficult reasoning. Use a routing policy only after evaluation, and keep deterministic checks around sensitive operations.

## 13. Local models in RAG systems

A local model can replace the generator in a RAG pipeline, but retrieval and generation are separate choices.

You may use:
- local generation with hosted embeddings,
- local generation and local embeddings,
- hosted generation with local retrieval,
- separate models for embeddings, reranking, and generation.

Consider privacy boundaries carefully: even if generation is local, sending document text to a hosted embedding or reranking service still transfers that data outside your environment.

Evaluate retrieval quality independently from generation quality. A strong generator cannot reliably answer from evidence the retriever failed to find.

## 14. Troubleshooting

### Model is too slow
- check whether GPU acceleration is actually used,
- reduce context length and output limit for the benchmark,
- inspect CPU/GPU memory bandwidth and offload behavior,
- test a smaller model or a different quantization,
- separate cold-start time from generation time.

### Out-of-memory errors
- reduce context length or concurrency,
- close other GPU-intensive applications,
- try a smaller model or lower-bit quantization,
- check KV-cache and runtime memory, not only model file size,
- restart the serving process if memory was not released correctly.

### Output quality is poor
- confirm the exact model tag and quantization,
- compare against a task-specific test set,
- try a model trained for instruction following,
- lower temperature for reproducibility when appropriate,
- use retrieval or deterministic tools for facts and calculations,
- do not expect quantization changes alone to fix weak task capability.

### API connection fails
- confirm the service is running,
- check the local API address and port,
- verify the model tag exists locally,
- inspect server logs and request timeouts,
- check proxy/firewall configuration.

## 15. Mini-project: local model benchmark harness

Create a small harness that compares two model tags on a fixed test set.

For each model:
1. record model tag and configuration,
2. run at least 10 representative prompts,
3. capture latency, output token count, and errors,
4. score outputs using a task-specific rubric,
5. repeat after warm-up,
6. report median and p95 latency,
7. record hardware, OS, context size, and quantization,
8. compare quality against cost and speed.

### Acceptance checklist

- [ ] Model and quantization are recorded exactly.
- [ ] Weight memory and runtime overhead are distinguished.
- [ ] The model runs through the local CLI and API.
- [ ] Timeouts and HTTP errors are handled.
- [ ] Cold-start and warm latency are measured separately.
- [ ] Multiple runs are used for latency statistics.
- [ ] Quality is evaluated with a fixed task set.
- [ ] Peak memory and concurrency are recorded.
- [ ] Local API access is not exposed without security controls.
- [ ] Data sent to any hosted embedding/reranking service is explicitly reviewed.

## 16. Common mistakes

- **Sizing from weights alone:** context cache and runtime buffers also need memory.
- **Assuming 4-bit always means faster:** hardware and kernels determine performance.
- **Comparing different prompts:** benchmark inputs and settings must be controlled.
- **Ignoring cold starts:** first load can dominate a short test.
- **Using a single successful response as proof:** measure quality and failure rates.
- **Assuming local means private:** review network exposure, logs, telemetry, and all providers in the pipeline.
- **Ignoring licenses:** check the exact model's license and use restrictions.
- **Leaving the local API open:** restrict network access and add controls before remote exposure.

## 17. Quick revision

- Weight memory is roughly parameter count times bytes per parameter.
- Quantization saves memory but can affect quality and speed.
- KV cache and concurrency increase memory demand.
- Ollama provides a convenient local model runtime and HTTP API.
- Benchmark TTFT, tokens/second, total latency, memory, concurrency, and quality.
- Keep prompts, hardware, model tags, and test data consistent when comparing.
- Local generation does not guarantee every stage of a RAG pipeline is local.

## 18. Official documentation

- Ollama installation: https://ollama.com/download
- Ollama model library: https://ollama.com/library
- Ollama API: https://docs.ollama.com/api
- Ollama FAQ: https://docs.ollama.com/faq
- LangChain Ollama integration: https://docs.langchain.com/oss/python/integrations/chat/ollama
- Hugging Face quantization concepts: https://huggingface.co/docs/transformers/main/en/quantization/overview

**Next module:** Advanced Module 14 — Async FastAPI, Streaming, Queues & Backpressure: build responsive APIs that handle concurrent LLM requests without exhausting workers, connections, or provider quotas.
