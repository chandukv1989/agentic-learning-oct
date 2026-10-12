# Sequence Models, Transformers & LLMs — Practical Quick Revision

### Medium depth • Intuition + Python code • From RNNs to modern language models

> Goal: understand why sequence models evolved from RNNs to LSTMs/GRUs and then transformers, implement a small sequence model, and use pretrained transformer models in practical applications. Training a large GPT model from scratch is outside this guide; the focus is understanding and practical inference/fine-tuning concepts.

## 1. Why sequence models?

Some data has order: sentences, audio, event logs, sensor readings, time series, and user activity. The order changes the meaning.

Example:
- “The service is **not** working.”
- “The service is working.”

A basic feed-forward ANN expects a fixed-size feature vector and does not naturally preserve token order or a changing sequence. Sequence models introduce a mechanism to use information from earlier or surrounding tokens.

Common tasks:
- Next-token prediction and text generation.
- Sentiment or intent classification.
- Sequence labeling (e.g. tagging each token).
- Translation and summarization.
- Time-series prediction.
- Speech and event sequence modeling.

---

## 2. Tokenization and integer sequences

Neural networks operate on numbers, not raw text. A tokenizer splits text into tokens and maps them to IDs. Tokens may be words, subwords, characters, or bytes.

```python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences

texts = [
    "the service is reliable",
    "service is not working",
    "support fixed the service",
]

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, padding="post")

print(tokenizer.word_index)
print(sequences)
print(padded)
```

- `oov_token` handles words not seen during fitting.
- Padding makes sequence lengths consistent for many batch models.
- Truncation can remove important context; choose `maxlen` intentionally.
- Fit vocabulary on training text only when building a supervised evaluation pipeline.
- For pretrained transformers, use the model's own tokenizer; don't substitute a Keras word tokenizer.

---

## 3. Why a plain ANN is limited for sequences

A standard ANN often receives a fixed-length feature vector. If we flatten a sentence into word IDs or counts, the model may lose order or fail to share parameters across positions.

For sequence data, useful properties include:
- **Order awareness:** “dog bites person” differs from “person bites dog.”
- **Parameter sharing:** similar processing at different positions.
- **Variable-length input:** sequences can differ in length.
- **Context:** a token can be interpreted using surrounding tokens.

RNNs introduced recurrent state. LSTMs and GRUs improved how information is retained. Transformers use attention to connect positions directly, enabling much more parallel processing during training.

---

## 4. RNN intuition

A Recurrent Neural Network processes tokens step by step. At each step it combines the current input with a hidden state that carries information from earlier steps.

\[
h_t = f(W_x x_t + W_h h_{t-1} + b)
\]

- `x_t`: input at time step `t`.
- `h_(t-1)`: previous hidden state.
- `h_t`: updated state.
- The same weights are reused across time steps.

Conceptually:

`token 1 → state 1 → token 2 + state 1 → state 2 → token 3 + state 2 → ...`

### Common RNN input/output patterns

- **Many-to-one:** sequence → one label, e.g. sentiment classification.
- **One-to-many:** one input → sequence, e.g. a simplified conditioned generator.
- **Many-to-many:** sequence → sequence, e.g. tagging or translation.
- **Encoder-decoder:** one network represents input; another generates output.

### Keras RNN classification example

```python
import tensorflow as tf

vocab_size = 5000
max_len = 100

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_len,)),
    tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=64, mask_zero=True),
    tf.keras.layers.SimpleRNN(64),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.summary()
```

This defines a model; training requires padded integer sequences and binary labels. `Embedding` maps each token ID to a learned dense vector. `mask_zero=True` tells compatible layers to treat padding ID zero as padding.

---

## 5. Backpropagation through time (BPTT)

RNN training unrolls the recurrent computation across sequence positions and propagates gradients through those steps. This is called **backpropagation through time**.

Problem: gradients are multiplied repeatedly across time steps. They may shrink toward zero (vanishing gradients) or grow too large (exploding gradients), making long-range learning difficult.

Possible mitigations:
- LSTM/GRU gates help preserve information over longer spans.
- Gradient clipping can help with exploding gradients.
- Appropriate initialization, normalization, and learning rates.
- Truncated BPTT for some long streams.
- Transformers provide direct attention paths between positions, although they have their own compute and context limitations.

---

## 6. LSTM: memory and gates

Long Short-Term Memory networks add a cell state and gates that regulate what to forget, store, and expose.

Intuition:
- **Forget gate:** what old information should be retained?
- **Input gate:** what new information should be written?
- **Cell state:** the longer-lived memory pathway.
- **Output gate:** what part of the state becomes the hidden output?

You do not need to memorize every gate equation initially. Understand that gates allow the model to control information flow instead of overwriting its state at every step.

```python
lstm_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_len,)),
    tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
lstm_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

Use an LSTM when sequence order and relatively long dependencies matter, especially when you want a recurrent-model learning exercise or a compact sequence model. It is not automatically better than a transformer.

---

## 7. GRU: a simpler gated recurrent model

A Gated Recurrent Unit combines gating functions into a simpler architecture, typically without a separate cell state in the same form as an LSTM.

- **Update gate:** balances keeping previous state vs using new information.
- **Reset gate:** controls how much past state contributes to candidate state.

GRUs can be faster or use fewer parameters than comparable LSTMs, but actual performance depends on data and implementation.

```python
gru_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_len,)),
    tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True),
    tf.keras.layers.GRU(64),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
gru_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
```

### Bidirectional RNNs

A bidirectional RNN processes a sequence forward and backward, then combines the representations. It can help tasks where the entire input is available, such as sentence classification or token labeling.

```python
bi_lstm = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_len,)),
    tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True),
    tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(32)),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
```

Do not use future context for a task that must predict online before future tokens arrive. Bidirectional processing is not suitable for ordinary left-to-right autoregressive generation.

---

## 8. Embedding layers vs one-hot and Word2Vec

A learned neural embedding maps token IDs to dense vectors.

- **One-hot:** a large sparse vector with one active index; no built-in semantic similarity.
- **Word2Vec:** learns static word vectors from context in a corpus.
- **Embedding layer:** learns task-specific token vectors jointly with the downstream model.
- **Transformer embeddings:** combine token, position, and contextual processing; token representations change based on context.
- **Sentence embeddings:** represent a whole sentence/document for semantic search.

Keras `Embedding(vocab_size, embedding_dim)` is a lookup table. The network learns its entries during training. It is not automatically a pretrained semantic model.

---

## 9. A small next-word prediction project

This project demonstrates the next-token objective. Use a larger and more varied text corpus for meaningful generation; a tiny sample only verifies the code flow.

### Step 1: Prepare text and create training sequences

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import pad_sequences

corpus = [
    "natural language processing helps computers work with text",
    "deep learning models learn useful patterns from data",
    "transformers use attention to process token relationships",
    "language models predict the next token from previous context",
    "attention helps models connect information across a sequence",
]

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(corpus)
vocab_size = len(tokenizer.word_index) + 1

training_sequences = []
for line in corpus:
    ids = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(ids)):
        training_sequences.append(ids[:i + 1])

max_len = max(len(seq) for seq in training_sequences)
training_sequences = pad_sequences(training_sequences, maxlen=max_len, padding="pre")

X = training_sequences[:, :-1]
y = training_sequences[:, -1]

print("Vocabulary:", vocab_size)
print("X shape:", X.shape, "y shape:", y.shape)
```

Each training example contains a prefix, and its label is the next token. For production-quality evaluation, split by source document or time before creating overlapping sequences, otherwise nearly identical prefixes can leak across train and test.

### Step 2: Train a small LSTM

```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_len - 1,)),
    tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(vocab_size, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(X, y, epochs=100, verbose=0)
```

The output has one score per vocabulary token. Softmax turns these scores into a probability distribution. This tiny corpus will overfit and produce toy outputs; it is not a useful general-purpose language model.

### Step 3: Generate a few tokens

```python
def generate_text(seed_text, next_tokens=5, temperature=1.0):
    result = seed_text

    for _ in range(next_tokens):
        ids = tokenizer.texts_to_sequences([result])[0]
        padded = pad_sequences([ids], maxlen=max_len - 1, padding="pre")
        probs = model.predict(padded, verbose=0)[0]

        # Temperature changes the sharpness of the distribution.
        temperature = max(float(temperature), 1e-3)
        logits = np.log(np.maximum(probs, 1e-9)) / temperature
        logits -= logits.max()
        adjusted = np.exp(logits)
        adjusted /= adjusted.sum()

        next_id = int(np.random.choice(len(adjusted), p=adjusted))
        next_word = next(
            (word for word, idx in tokenizer.word_index.items() if idx == next_id),
            ""
        )
        if not next_word or next_word == "<OOV>":
            break
        result += " " + next_word

    return result

print(generate_text("language models", next_tokens=5, temperature=0.8))
```

This demonstrates the mechanics, not reliable language generation. For a larger vocabulary, create an inverse token map once instead of searching `word_index` at each step.

---

## 10. Why transformers replaced many RNN use cases

RNNs process tokens sequentially: the hidden state for position `t` depends on the previous position. This limits parallelization and can make long-range dependencies difficult.

Transformers use **attention** so a token can directly weight information from other tokens in the available context. During training, many token positions can be processed in parallel (subject to the attention mask). This helped transformers scale to very large corpora and models.

| Architecture | Main idea | Strength | Limitation |
|---|---|---|---|
| RNN | Recurrent hidden state | Sequential intuition, compact models | Sequential processing, long-range gradient issues |
| LSTM / GRU | Gated recurrent memory | Better sequence retention than basic RNNs in many cases | Still recurrent and sequential |
| Transformer encoder | Bidirectional/self-attention representation | Strong contextual representations | Not itself the usual left-to-right text generator |
| Transformer decoder | Causal/self-attention over previous tokens | Autoregressive generation | Generation still proceeds token by token |
| Encoder-decoder transformer | Encode input, decode output | Translation and many seq-to-seq tasks | More architecture/serving complexity |

---

## 11. Tokenizers and subword tokenization

Modern LLMs usually split text into subword-like units rather than one token per word. This lets a model represent rare words and word pieces without a unique vocabulary entry for every possible word.

Useful terms:
- **Token ID:** integer representing a token.
- **Vocabulary:** token-to-ID mapping.
- **Context window:** number of tokens the model can consider in a request, including relevant prompt/context tokens according to the model's limits.
- **Special tokens:** markers for message boundaries, roles, task structure, or end of sequence.
- **Token budget:** affects context capacity, latency, and cost.

A word is not necessarily one token. Punctuation, spaces, multilingual text, code, and rare names may split in surprising ways. Use the provider/model's tokenizer when estimating tokens.

---

## 12. Transformer building blocks

### Token embeddings

Convert each token ID into a dense vector.

### Positional information

Attention alone does not inherently tell the model the order of tokens. Transformers therefore use positional information, which may be sinusoidal encodings, learned positions, or methods such as rotary position embeddings (RoPE).

### Self-attention

Each token produces query (`Q`), key (`K`), and value (`V`) representations. Queries and keys determine how strongly positions attend to each other; values carry information to combine.

Scaled dot-product attention:

\[
\operatorname{Attention}(Q,K,V) =
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
\]

- `QKᵀ`: relevance scores between positions.
- `√d_k`: scaling factor.
- `M`: optional mask, such as a causal mask.
- Softmax converts scores into weights.

### Multi-head attention

Multiple attention heads learn different relationships in parallel; their outputs are combined and projected.

### Feed-forward block

A small neural network applied to each position's representation.

### Residual connections and normalization

Residual paths help information and gradients flow through deep stacks; LayerNorm or RMSNorm stabilizes hidden representations in many transformer architectures.

A decoder-only transformer typically combines causal self-attention, feed-forward layers, residual connections, and normalization. Exact modern model designs vary.

---

## 13. Encoder vs decoder vs encoder-decoder

- **Encoder models** (e.g. BERT-style): build contextual representations using surrounding input tokens; useful for classification, extraction, and representation tasks.
- **Decoder-only models** (e.g. GPT-style): predict the next token using previous context; commonly used for chat and text generation.
- **Encoder-decoder models** (e.g. T5-style): encode an input and generate a target sequence; useful for translation, summarization, and text-to-text tasks.

Don't confuse a transformer encoder with a GPT decoder. They use related building blocks but different attention masks and training objectives.

---

## 14. How GPT-style language models work

At a simplified level:

1. Collect and govern a large text corpus.
2. Tokenize text into token IDs.
3. Feed token sequences into a decoder-only transformer.
4. Predict the next token at each position.
5. Calculate next-token prediction loss (often cross-entropy).
6. Backpropagate and update parameters over many training steps.
7. Evaluate quality, safety, and capabilities.
8. Further train/adapt for instruction following and preference alignment.
9. Serve the model for inference.

During **autoregressive inference**, the model predicts a next-token distribution, selects a token using a decoding strategy, appends it to the context, and repeats.

### Pretraining vs fine-tuning vs preference alignment

- **Pretraining:** learn broad statistical patterns from large corpora, often via next-token prediction for decoder-only models.
- **Supervised fine-tuning (SFT):** train on curated input/output or instruction examples.
- **Preference alignment:** methods such as RLHF or direct preference optimization use preference data to shape responses. Not every model uses the exact same pipeline.
- **Retrieval-augmented generation (RAG):** supplies relevant external evidence at inference time; it is not the same as fine-tuning.
- **Tool use:** model outputs can request a controlled tool call; backend code must validate permissions and arguments.

LLM training requires substantial compute and data. In ordinary application development, use a suitable pretrained model and consider prompting, RAG, or fine-tuning only when justified.

---

## 15. Use a pretrained transformer with Hugging Face

Install:

```bash
pip install transformers torch
```

For a small text-classification demonstration, choose a model whose intended task matches the job. Model IDs, licenses, downloads, and hardware requirements can change; verify the model card before production use.

```python
from transformers import pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)

print(sentiment("The new release is much easier to use."))
print(sentiment("The update broke my workflow."))
```

This is a pretrained sentiment classifier, not a chat LLM. It is English-focused and its label set/task have limitations. Do not assume it is calibrated or appropriate for every domain.

### Text generation with a pretrained causal LM

```python
from transformers import pipeline

generator = pipeline(
    "text-generation",
    model="distilgpt2",
)

outputs = generator(
    "Natural language processing helps",
    max_new_tokens=40,
    do_sample=True,
    temperature=0.8,
    top_p=0.9,
    pad_token_id=generator.tokenizer.eos_token_id,
)

print(outputs[0]["generated_text"])
```

This is a small illustrative model. It is not instruction-tuned like a modern chat assistant and may generate inaccurate or incoherent content. Use suitable hardware, review model licenses, and avoid sending sensitive data to services without approval.

---

## 16. Decoding: temperature, top-k and top-p

A language model outputs scores for possible next tokens. A decoding strategy determines how a token is selected.

- **Greedy decoding:** always choose the highest-scoring next token; deterministic but can be repetitive.
- **Temperature:** lower values sharpen probabilities and make output more conservative; higher values make output more varied.
- **Top-k:** sample from the `k` most likely tokens.
- **Top-p (nucleus sampling):** sample from the smallest high-probability token set whose cumulative probability reaches `p`.
- **Max new tokens:** caps generation length.
- **Repetition controls:** can reduce repeated text but may distort wording if used aggressively.

Temperature does not make a model more knowledgeable; it changes sampling behavior. For deterministic structured tasks, lower randomness is often appropriate. Exact parameter support varies by provider and model.

---

## 17. Transfer learning and fine-tuning

Transfer learning reuses a model trained on a broader task or dataset for a more specific task.

Options, from least to most involved:
1. **Prompting:** no weight updates.
2. **Use embeddings/retrieval:** external knowledge is retrieved at inference time.
3. **Feature extraction:** freeze a pretrained encoder and train a small classifier on its representations.
4. **Fine-tuning:** update some or all model weights on domain data.
5. **Parameter-efficient fine-tuning (PEFT/LoRA):** train a small set of adapter parameters rather than all model weights.

Before fine-tuning, confirm that prompting/RAG does not already solve the problem. You need representative, lawful training examples, clean evaluation data, compute, and a rollback plan. Keep test data out of fine-tuning and prompt selection.

---

## 18. Evaluate transformer applications properly

For classification:
- Precision, recall, F1, confusion matrix, class-level results.
- Test on real examples and relevant subgroups.

For generation:
- Factual correctness, relevance, completeness, instruction adherence, safety, latency, and cost.
- Human-reviewed test cases and regression tests.
- For RAG, evaluate retrieval quality separately from answer quality.

For model selection:
- Use representative holdout data.
- Avoid judging only a few attractive examples.
- Check for memorization, data leakage, bias, privacy exposure, and prompt injection.
- Re-test after changing model, tokenizer, prompt, chunking, or decoding settings.

---

## 19. Practical pitfalls

- Using a tokenizer different from the one expected by a pretrained model.
- Forgetting padding/masking and treating padding as meaningful input.
- Splitting overlapping next-token sequences randomly so near-duplicates leak across sets.
- Training an LSTM on a tiny corpus and assuming it learned useful language.
- Expecting a basic sentiment classifier to act like a chat model.
- Confusing embedding similarity with truth or causality.
- Assuming transformers eliminate every long-context or optimization issue.
- Treating a model's generated answer as verified evidence.
- Ignoring model license, compute, privacy, latency, and serving costs.
- Fine-tuning when retrieval or a well-designed prompt would be simpler.
- Exposing tools/actions directly to model output without backend validation.

---

## 20. Quick decision guide

| Need | Good starting point |
|---|---|
| Small sequential dataset / learning recurrence | GRU or LSTM |
| Basic sequence-classification lesson | Embedding + RNN/LSTM |
| Modern text classification | Pretrained encoder or TF-IDF baseline |
| Text generation | Pretrained decoder-only model |
| Translation or text-to-text task | Suitable encoder-decoder model |
| Semantic search | Sentence embedding model + vector index |
| Private-document Q&A | RAG with access control and evidence checks |
| Adapt model to a specific style/task | Evaluate prompting/RAG first; then consider fine-tuning/LoRA |
| Train a large GPT from scratch | Usually not practical for an individual learning project |

## 21. The evolution to remember

`Fixed-feature ANN → RNN state → LSTM/GRU gated memory → attention → transformer → pretrained LLM → instruction-tuned model → RAG/tools/application`

Each step addressed limitations or enabled new scale and capabilities; older approaches still have useful niches.

## What comes next?

**Guide 3 — LangChain, RAG and AI Application Engineering** will use these model concepts to build a practical application: load documents, chunk them, embed and index them, retrieve relevant passages, generate a grounded response, evaluate the system, and expose it through an API/UI.
