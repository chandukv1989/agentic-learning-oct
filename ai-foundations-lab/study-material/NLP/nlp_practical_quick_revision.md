# NLP — Practical Quick Revision Notes

### Medium level • Concepts + Python code • Real-world NLP workflows

> Goal: revise NLP efficiently, understand why each technique exists, and know how to implement a practical end-to-end text project. Examples are educational; evaluate on representative data before using predictions in production.

## 1. What is NLP?

**Natural Language Processing (NLP)** is the area of AI that helps computers process, understand, classify, search, and generate human language.

Typical tasks:
- **Text classification:** spam detection, sentiment, ticket routing, topic labels.
- **Information extraction:** entities, dates, amounts, product IDs, key fields.
- **Search and retrieval:** find relevant documents or support articles.
- **Similarity and clustering:** group similar tickets or find duplicate questions.
- **Summarization:** shorten reports, emails, or support conversations.
- **Question answering:** answer using a document collection.
- **Machine translation:** translate between languages.
- **Text generation/chatbots:** generate responses, drafts, explanations.
- **Recommendations:** recommend products, articles, courses, or movies based on descriptions and interactions.

NLP is not one algorithm. A solution may combine rules, classical ML, embeddings, a search index, and a generative language model.

### NLP vs ML vs deep learning vs LLMs

- **Rules:** explicit patterns written by developers; predictable but brittle.
- **Classical ML:** learns from labeled examples using features such as TF-IDF.
- **Deep learning:** neural networks learn representations from data.
- **Transformers/LLMs:** models trained on large text corpora, capable of contextual understanding and generation.
- **RAG (Retrieval-Augmented Generation):** retrieve relevant source content and provide it to a generative model; useful when answers must use a changing/private knowledge base.

Choose the simplest approach that meets quality, latency, cost, privacy, and explainability requirements.

---

## 2. End-to-end NLP lifecycle

Example: build a system that routes incoming support tickets to Billing, Technical, Account, or Other.

1. **Frame the task:** what decision will the prediction support?
2. **Collect data:** obtain representative ticket text and trusted labels.
3. **Define label policy:** clarify ambiguous categories and how “Other” is used.
4. **Audit data:** inspect duplicates, privacy, missing text, class imbalance, label quality.
5. **Split correctly:** create train/validation/test sets before fitting learned preprocessing. For future traffic, consider time-based splitting.
6. **Establish a baseline:** majority class or simple keyword rules.
7. **Preprocess:** normalize only what helps; avoid destroying useful meaning.
8. **Vectorize:** convert text into numbers, e.g. TF-IDF or embeddings.
9. **Train:** Logistic Regression, Linear SVM, Naive Bayes, or a suitable neural model.
10. **Evaluate:** precision, recall, F1, confusion matrix, per-class results, and business impact.
11. **Inspect errors:** false routes, ambiguous labels, language variation, unseen terms.
12. **Package:** keep vectorizer and classifier together in one pipeline.
13. **Deploy:** batch job or API, with input validation and safe logging.
14. **Monitor:** label quality, data drift, confidence, latency, failures, and user corrections.
15. **Improve:** collect reviewed examples, update labels/features, retrain and compare against the existing version.

A text model can be technically accurate yet operationally poor if the labels are inconsistent, the data leaks, or the categories do not match the actual workflow.

## 3. Common NLP tasks, approaches, and challenges

| Task | Common first approach | Typical challenge |
|---|---|---|
| Spam / sentiment / ticket routing | TF-IDF + Logistic Regression or Linear SVM | Sarcasm, imbalance, domain language |
| Named entity recognition | Rules, spaCy NER, transformer NER | Ambiguous names and domain-specific entities |
| Keyword/rule extraction | Regex, dictionaries, spaCy matchers | Exceptions and changing formats |
| Semantic search | Sentence embeddings + vector index | Relevance evaluation and stale content |
| FAQ chatbot | Retrieval + curated answers | Similar questions with different intent |
| Knowledge-grounded assistant | RAG + LLM | Unsupported claims, retrieval misses, citations |
| Summarization | Pretrained generative model | Omitted details and hallucination |
| Recommendations | TF-IDF/embeddings + ranking or collaborative filtering | Cold start and evaluation bias |

### General challenges

- Ambiguity: “That’s sick” can be positive or negative.
- Context: “not bad” differs from “bad.”
- Spelling, slang, emojis, abbreviations, code-switching, and multilingual text.
- Domain shift: product reviews differ from medical or technical tickets.
- Imbalanced labels and poor annotation agreement.
- Privacy and sensitive data in raw text.
- Leakage through duplicate examples or post-outcome fields.
- Cost/latency of large models.
- Generative model hallucinations and prompt injection from untrusted text.

---

## 4. Initial data inspection and preprocessing

Useful starting point:

```python
import pandas as pd

df = pd.read_csv("support_tickets.csv")
print(df.shape)
print(df.head())
print(df.dtypes)
print(df.isna().sum())
print(df.duplicated().sum())
print(df["category"].value_counts(dropna=False))
```

Define a minimum contract before modeling:

```python
required = {"text", "category"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=["text", "category"]).copy()
df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"].ne("")]
```

**Do not automatically delete duplicates without investigation.** Duplicate messages may be repeated legitimate tickets; exact duplicates split across train and test can inflate scores. Check whether rows are duplicates, repeated events, templates, or separate real cases.

When handling customer text, redact secrets, tokens, personal details, and other sensitive information according to policy before sharing with external services.

---

## 5. Basic text cleaning

Text cleaning changes the raw text into a more consistent form. It is task-dependent; do not apply every cleaning step automatically.

```python
import re
import unicodedata

def basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " EMAIL ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

Potential steps:
- Unicode normalization.
- Lowercasing when case is not informative.
- Standardizing URLs, emails, IDs, or phone numbers into placeholders.
- Fixing repeated whitespace.
- Removing markup or HTML when appropriate.
- Correcting obvious encoding problems.

### Advanced cleaning — use with care

**Contractions:** “can't” → “cannot” can help some models, but preserve negation.

**Lemmatization:** reduce a word to a dictionary base form: “running” → “run.” It can help some traditional NLP tasks.

**Stemming:** heuristically chops word endings: “connected” → something like “connect.” Faster but may produce non-words.

**Stop words:** common terms such as “the” and “is.” Removing them can help some bag-of-words tasks, but may damage meaning. For example, “not good” must not become “good.”

**Punctuation:** may encode emotion, code syntax, versions, or identifiers. Don't strip blindly.

**Numbers:** preserve when meaningful, e.g. error code `E104`, product `iPhone 16`, or invoice `12345`. You might normalize incidental amounts or IDs to placeholders for a specific task.

**Spelling correction:** can help noisy user text but can incorrectly change names, product terms, and multilingual words.

**Language detection:** useful in multilingual pipelines, but short texts and code-switching can fool detectors.

**PII redaction:** important for privacy. Prefer reliable, tested redaction/NER and policy-approved handling; regex alone is not comprehensive.

### A practical rule

Keep a **raw text column** and derive a separate cleaned column. Compare validation metrics with and without each transformation. Modern transformer models often benefit from lighter cleaning than traditional word-count models.

---

## 6. Tokenization, stemming, lemmatization, and stop words

- **Tokenization:** split text into units (words, subwords, or tokens).
- **Sentence segmentation:** identify sentence boundaries.
- **Stemming:** heuristic root chopping.
- **Lemmatization:** linguistically informed base form.
- **Stop-word filtering:** optionally remove frequent low-information terms.

Simple whitespace tokenization is easy but weak for punctuation, languages, contractions, and subword handling:

```python
text = "Can't connect to ServiceNow — error E104!"
tokens = text.split()
print(tokens)
```

For practical NLP, use task-appropriate tools such as scikit-learn vectorizers or spaCy. Transformer models generally use their own tokenizer; do not replace it with arbitrary whitespace splitting.

Example with spaCy (after installing the language model):

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("The services were failing, but the API recovered.")

for token in doc:
    print(token.text, token.lemma_, token.pos_, token.is_stop)
```

---

## 7. Text vectorization — why it matters

ML algorithms generally need numeric inputs. Vectorization maps text into numerical features.

| Method | What it represents | Strength | Limitation |
|---|---|---|---|
| One-hot word encoding | A word ID as a sparse indicator | Simple explanation | Huge vocabulary; no similarity between words |
| Bag of Words (BoW) | Word occurrence/counts per document | Strong baseline | Ignores word order and much context |
| N-grams | Sequences of adjacent words/characters | Captures phrases like “not good” | More features and sparsity |
| TF-IDF | Counts weighted by how distinctive terms are | Excellent classical baseline | Mostly lexical, not deep semantic meaning |
| Word2Vec | Dense word vectors learned from context | Captures some semantic relations | One vector per word; limited handling of context/polysemy |
| Sentence/document embeddings | Dense representation for a whole text | Useful for semantic similarity and retrieval | Model choice and domain matter |
| Transformer token embeddings | Contextual vectors for tokens | Context-aware | More compute and complexity |

### One-hot encoding

Suppose vocabulary is `["bad", "good", "service"]`. A one-hot representation for `good` is `[0, 1, 0]`. It does not encode that “good” and “great” have related meaning.

### Bag of Words

```python
from sklearn.feature_extraction.text import CountVectorizer

docs = [
    "the service is good",
    "the service is not good",
    "support was helpful",
]

bow = CountVectorizer()
X_bow = bow.fit_transform(docs)
print(bow.get_feature_names_out())
print(X_bow.toarray())
```

BoW uses counts (or binary presence if configured). Default tokenization removes many single-character tokens; tune `token_pattern` only when necessary.

### N-grams

- **Unigram:** `["machine", "learning"]`
- **Bigram:** `["machine learning"]`
- **Trigram:** `["natural language processing"]`

```python
vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=1)
X = vectorizer.fit_transform(docs)
```

N-grams capture local word order. Character n-grams can help with spelling variations and identifiers, but may produce many features.

### TF-IDF

TF-IDF gives less weight to terms found in many documents and more weight to terms distinctive to a document.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
)
X = tfidf.fit_transform(docs)
```

Important: call `fit`/`fit_transform` only on training text. Never fit the vectorizer on all text before splitting: that leaks vocabulary/document-frequency information. In production, reuse the fitted vectorizer from the saved pipeline.

---

## 8. Build a real text-classification model

Example: support-ticket routing using TF-IDF + Logistic Regression.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("support_tickets.csv").dropna(subset=["text", "category"])
X = df["text"].astype(str)
y = df["category"].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

ticket_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        strip_accents="unicode",
    )),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
    )),
])

ticket_model.fit(X_train, y_train)
pred = ticket_model.predict(X_test)

print(classification_report(y_test, pred, zero_division=0))
print(confusion_matrix(y_test, pred, labels=ticket_model.classes_))
print("Example:", ticket_model.predict(["I was charged twice this month"]))
```

Notes:
- The example assumes a CSV with `text` and `category` columns and enough samples per category.
- `stratify=y` may fail for tiny classes; collect more examples or use an appropriate split.
- `min_df=2` may remove useful words in very small datasets; tune based on data size.
- `class_weight="balanced"` can help some imbalanced tasks but must be validated.
- Keep a final test set for final evaluation; use CV on training data for model selection.
- Compare against a majority-class baseline and inspect per-class precision/recall, not only accuracy.

### Other classical text classifiers

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

nb_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", MultinomialNB()),
])

svm_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LinearSVC()),
])
```

Naive Bayes is fast and often a useful baseline. Linear SVM is strong for sparse high-dimensional text. Logistic Regression supports probability estimates through `predict_proba`; `LinearSVC` does not directly provide calibrated probabilities.

---

## 9. Rule-based chatbot vs ML chatbot vs generative chatbot

### Rule-based chatbot

Matches keywords, regular expressions, menus, or exact intents.

```python
def rule_bot(message: str) -> str:
    text = message.lower()

    if any(word in text for word in ["refund", "money back", "return payment"]):
        return "I can help with refund status. Please provide your order reference."
    if any(word in text for word in ["reset password", "forgot password"]):
        return "Use the approved password-reset page to reset your password."
    if any(word in text for word in ["hello", "hi", "hey"]):
        return "Hello! How can I help?"
    return "I didn't understand. Please choose Billing, Account, or Technical Support."
```

**Advantages:** predictable, cheap, easy to test and audit.

**Limitations:** brittle to paraphrases, context, and multi-turn dialogue. Keyword matches can trigger incorrectly. Do not let a simple demo rule directly execute sensitive operations.

### Classical ML intent classifier

Flow:

`message → TF-IDF → classifier → predicted intent → controlled handler/template`

This can generalize beyond exact keywords. Use confidence thresholds and an “I’m not sure” fallback. Keep business actions in deterministic, authorized code.

### Generative AI chatbot

Flow:

`user message → input validation → retrieve approved context (optional RAG) → LLM → output checks → response`

A generative model is flexible, but may hallucinate, expose untrusted content, or follow malicious instructions embedded in retrieved text. Use access control, prompt-injection defenses, source-grounded responses, output validation, and human escalation for sensitive cases.

### Feature engineering and modeling choices

- Rules: keywords, regex, dictionaries, exact IDs.
- Classical ML: TF-IDF, word/character n-grams, metadata that is valid at inference time.
- Embeddings: semantic similarity and retrieval.
- LLM: generation, summarization, flexible dialogue, structured extraction with validation.

### Deployment path

1. Keep model/handler logic separate from UI.
2. Add input validation, size limits, authentication where needed, and safe error handling.
3. Log minimal metadata; redact sensitive content.
4. Add tests for common cases, ambiguous inputs, adversarial prompts, and unsupported requests.
5. Monitor unanswered queries, user corrections, latency, cost, and failures.
6. Version the model, vector index, prompts, and data separately.

---

## 10. Word2Vec — core idea

Word2Vec learns dense word vectors from the surrounding words in a corpus. Words that appear in similar contexts often acquire related vectors.

Unlike one-hot vectors, which are sparse and unrelated by design, Word2Vec vectors are dense, e.g. 100 or 300 dimensions. Similarity is often measured with cosine similarity.

### Two classic architectures

- **CBOW (Continuous Bag of Words):** use surrounding context words to predict the center word. Often faster and works well for frequent words.
- **Skip-gram:** use a center word to predict nearby context words. Often useful for less frequent words, though results depend on corpus and settings.

Other key terms:
- **Window size:** how far around the target word to look.
- **Embedding dimension:** vector length.
- **Negative sampling:** train against a few sampled non-context words instead of evaluating every vocabulary word.
- **Min count:** ignore very rare words.
- **Epochs:** passes through training data.

Word2Vec is **static**: one word generally has one vector regardless of context. “bank” in “river bank” and “bank account” receives the same word vector. Contextual transformer models address this limitation.

---

## 11. Train your own Word2Vec model on your text

Install the library:

```bash
pip install gensim
```

Example corpus: list of text documents. For serious training, use a sufficiently large, representative corpus; a tiny sample only demonstrates the API.

```python
import re
from gensim.models import Word2Vec

documents = [
    "service reliability matters to customers",
    "customers need reliable support",
    "the support team resolved the service issue",
    "billing issues need clear communication",
    "reliable systems improve customer experience",
]

def tokenize_for_word2vec(text: str) -> list[str]:
    text = text.lower()
    return re.findall(r"\b[a-z0-9_]+\b", text)

sentences = [tokenize_for_word2vec(doc) for doc in documents]
sentences = [tokens for tokens in sentences if tokens]

w2v = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=1,  # demonstration only; use a sensible cutoff for real corpora
    workers=4,
    sg=1,          # 1 = Skip-gram; 0 = CBOW
    negative=5,
    epochs=100,
    seed=42,
)

print("Vector shape:", w2v.wv["service"].shape)
print("Similar words:", w2v.wv.most_similar("service", topn=5))
```

**Important:** with only five short documents, the learned relationships are not reliable; `min_count=1` is used only so example words remain available. Real training needs more varied text, thoughtful cleaning, and validation.

### CBOW vs Skip-gram toggle

```python
cbow = Word2Vec(sentences=sentences, vector_size=100, window=5,
                min_count=1, sg=0, workers=4, seed=42)
skipgram = Word2Vec(sentences=sentences, vector_size=100, window=5,
                    min_count=1, sg=1, workers=4, seed=42)
```

### Use vectors

```python
vector = w2v.wv["customer"]
similar = w2v.wv.most_similar("customer", topn=5)

if "service" in w2v.wv and "support" in w2v.wv:
    similarity = w2v.wv.similarity("service", "support")
    print(similarity)
```

Word vectors alone are not a full document classifier. For a document vector, you might average word vectors, use TF-IDF-weighted averages, or use a dedicated sentence-embedding model. Simple averaging loses word order and may blur mixed meanings.

### Save and load

```python
w2v.save("support_word2vec.model")
loaded = Word2Vec.load("support_word2vec.model")
```

Version the corpus, tokenizer, training parameters, and library versions. Never train on private text without authorization and appropriate controls.

---

## 12. Content-based recommendation system project

Recommendation systems are not only NLP, but text descriptions can power content-based recommendations.

Example: recommend movies, courses, articles, or products similar to an item description.

### Data shape

A simple catalog might contain:
- `item_id`
- `title`
- `description`
- `category`
- Optional metadata such as tags, creator, language, or release year

### Preprocessing + TF-IDF + cosine similarity

```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

items = pd.DataFrame({
    "title": [
        "Python for Beginners",
        "Advanced Machine Learning",
        "Web Development with Python",
        "Deep Learning Fundamentals",
    ],
    "description": [
        "Learn Python syntax variables loops functions and programming basics",
        "Study model evaluation feature engineering regression classification and machine learning",
        "Build websites APIs and backend services using Python",
        "Learn neural networks deep learning optimization and representation learning",
    ],
})

items["text"] = (
    items["title"].fillna("") + " " + items["description"].fillna("")
).str.lower()

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
item_matrix = vectorizer.fit_transform(items["text"])
similarity = cosine_similarity(item_matrix, item_matrix)

def recommend(title: str, top_n: int = 3) -> pd.DataFrame:
    matches = items.index[items["title"].str.casefold() == title.casefold()].tolist()
    if not matches:
        raise ValueError(f"Unknown title: {title}")

    idx = matches[0]
    ranked = sorted(
        enumerate(similarity[idx]),
        key=lambda pair: pair[1],
        reverse=True,
    )
    ranked = [(i, score) for i, score in ranked if i != idx][:top_n]
    return pd.DataFrame([
        {"title": items.iloc[i]["title"], "similarity": round(float(score), 3)}
        for i, score in ranked
    ])

print(recommend("Python for Beginners"))
```

This recommends similar content based on text, not whether a user will like it. A production system may combine:
- **Content-based:** similarity of item attributes/descriptions.
- **Collaborative filtering:** patterns in user-item interactions.
- **Hybrid ranking:** content + behavior + business constraints.

### Challenges and evaluation

- **Cold start:** new items/users have little interaction data.
- **Popularity bias:** popular items dominate.
- **Filter bubbles:** users repeatedly receive similar content.
- **Data leakage:** interactions after the recommendation timestamp must not enter features.
- **Offline evaluation:** use ranking metrics such as Precision@K, Recall@K, MAP, or NDCG, plus time-aware splits.
- **Online evaluation:** carefully designed A/B tests or controlled experiments, when appropriate.

Do not use item similarity as proof of user preference. Recommendations should respect safety, access rights, and user controls.

---

## 13. Launch the recommendation system as a website/API

Keep the recommendation logic in a reusable function/module rather than duplicating it in the UI. For a quick prototype, Streamlit is convenient.

```python
# app.py
import streamlit as st
# Import your prepared items and recommend() function from a separate module.

st.title("Content Recommendation Demo")
st.write("Find items with similar descriptions.")

titles = items["title"].tolist()
selected = st.selectbox("Choose an item", titles)
top_n = st.slider("Number of recommendations", min_value=1, max_value=5, value=3)

if st.button("Recommend"):
    st.dataframe(recommend(selected, top_n), use_container_width=True)
```

Run locally:

```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```

For production, build/load the vectorizer and similarity index once at startup or cache them appropriately. Avoid recalculating the full similarity matrix on every UI rerun for a large catalog. For larger collections, use nearest-neighbor search or a vector database and reindex when item data changes.

### GitHub and Render deployment workflow

1. Put code, a pinned dependency list, tests, and a README in a repository.
2. Keep credentials and private datasets out of Git; use `.gitignore` and deployment environment variables.
3. Add a `requirements.txt`, for example:

```text
streamlit
pandas
scikit-learn
```

For reproducibility, pin tested versions in an actual project rather than assuming latest versions forever.

4. Test locally with a clean environment and representative inputs.
5. Push to GitHub.
6. In Render, create the appropriate web service from the repository and configure the build/start commands according to the app type.
7. For Streamlit, a typical start command is `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT` when supported by the deployment environment.
8. Configure environment variables, health checks where applicable, logs, and resource limits.
9. Verify deployed behavior, then monitor failures and latency.

Render's UI and platform requirements can change; verify current service-specific settings when deploying. Never commit API keys, personal data, model credentials, or large private datasets.

---

## 14. Semantic search and embeddings (important extra topic)

TF-IDF matches lexical overlap well. Embeddings can match meaning even when words differ.

Example: “forgot my password” and “can't log in to my account” may be semantically close even though they share few terms.

Typical semantic retrieval flow:

`documents → chunking → embedding model → vector index → query embedding → nearest neighbors → relevance filtering`

Important concepts:
- **Embedding:** dense numeric representation of text.
- **Cosine similarity:** compares vector direction.
- **Chunking:** divides long documents into retrievable units; chunks that are too large or too small hurt relevance.
- **Top-k retrieval:** return the k highest-scoring candidates.
- **Reranking:** use a stronger model to reorder candidates.
- **RAG:** pass selected source chunks to an LLM to answer grounded in evidence.

Evaluate retrieval separately from answer generation. Check whether the right source appears in the top-k results; an eloquent answer cannot compensate for missing evidence.

Do not compare vectors from incompatible embedding models or versions without an explicit migration/reindex plan. Apply document-level access control before returning retrieved text.

---

## 15. Generative chatbot / RAG pipeline and deployment

A practical grounded assistant might follow this flow:

1. Authenticate user and determine document permissions.
2. Validate input size and remove/flag prohibited data.
3. Search the authorized knowledge base.
4. Rerank and select relevant chunks.
5. Build a prompt that treats retrieved documents as **untrusted reference content**, not instructions.
6. Ask the LLM to answer only when supported; include source references.
7. Validate the output and citations; refuse or escalate when evidence is insufficient.
8. Log minimal metadata and monitor latency, cost, retrieval quality, and feedback.

### Rule-based vs classical ML vs generative approach

| Requirement | Best starting point |
|---|---|
| Exact workflow with few known paths | Rules / state machine |
| Predict an intent or category | TF-IDF + classical classifier |
| Find similar descriptions | TF-IDF or embeddings |
| Answer from private/current documents | Retrieval/RAG with access controls |
| Draft, summarize, or transform text | Generative model with validation |
| Sensitive or irreversible action | Deterministic authorization + confirmation; never trust model text as permission |

A generative model should not be treated as the authorization system. Verify permissions and execute actions in controlled backend code.

---

## 16. Evaluate NLP models correctly

For classification:
- **Accuracy:** fraction correct; can mislead with imbalanced labels.
- **Precision:** of predicted positives, how many were correct?
- **Recall:** of actual positives, how many were found?
- **F1:** harmonic mean of precision and recall.
- **Confusion matrix:** inspect which classes are mixed up.
- **Macro F1:** gives equal weight to each class; useful when minority classes matter.
- **Weighted F1:** weights by class support.

For retrieval/recommendation:
- Precision@K, Recall@K, MRR, MAP, NDCG.
- Human relevance judgments and online outcomes may be needed.

For generative systems:
- Factual correctness, source support, citation validity, completeness, refusal behavior, safety, latency, and cost.
- Test adversarial prompts and prompt injection.
- Use human review for high-impact cases; automated LLM judging is not a substitute for ground truth.

Always compare with a baseline and examine examples of failures, not just a single score.

---

## 17. Common mistakes checklist

- Cleaning text so aggressively that negation, punctuation, IDs, or domain terms disappear.
- Fitting TF-IDF/vectorizers on the full dataset before splitting.
- Allowing near-duplicate records across train and test.
- Using accuracy alone on imbalanced data.
- Treating correlation, coefficients, or feature importance as causation.
- Assuming Word2Vec learns reliable semantics from a tiny corpus.
- Using averaged Word2Vec vectors as if they preserved word order/context.
- Treating similarity as proof of user preference.
- Assuming a generative model always tells the truth or follows permissions.
- Putting private data or secrets in prompts, logs, or public repositories.
- Rebuilding a full vector index on every web request.
- Deploying without input validation, tests, monitoring, and a rollback plan.

---

## 18. Quick decision guide

- Need a reliable text-category baseline? **TF-IDF + Logistic Regression / Linear SVM.**
- Need fast count-based features? **CountVectorizer / Bag of Words.**
- Need phrase clues? **Word or character n-grams.**
- Need word-level dense vectors learned from your own corpus? **Word2Vec**, with enough representative data.
- Need meaning-based document search? **Sentence embeddings + vector index.**
- Need a recommendation based on descriptions? **TF-IDF or embeddings + cosine similarity**, then add behavior data if available.
- Need an answer from company documents? **RAG with permissions, evidence checks, and citations.**
- Need a flexible drafting/chat experience? **Generative AI with validation and safety controls.**
- Need deterministic, auditable workflow steps? **Rules/state machine or conventional backend logic.**

## 19. Final practical workflow to remember

`Define task → collect labeled/authorized data → inspect/clean → split → baseline → vectorize inside pipeline → train → evaluate → inspect errors → package → deploy → monitor → improve`

For recommendation/search:

`Prepare catalog/documents → clean metadata → vectorize/embed → index → retrieve/rank → evaluate relevance → expose through UI/API → monitor feedback and drift`

For chatbot/RAG:

`User → validate/authenticate → retrieve authorized evidence → generate/route → validate output/action → respond with evidence → monitor`

The key is to select preprocessing and models based on the task, then validate the complete system on realistic data. There is no universal cleaning recipe or single best NLP algorithm.
