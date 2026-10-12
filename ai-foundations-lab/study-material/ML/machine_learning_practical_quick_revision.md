# Machine Learning --- Practical Quick-Revision Notes

### Medium-depth • pandas + scikit-learn • Practical ML workflows for AI apps and agents

> Includes simple, multiple and polynomial regression, regularization, gradient descent, supervised + unsupervised learning, and practical model evaluation.

> **Goal:** Revise the concepts quickly, but understand how the full
> workflow works in code. This is not a from-scratch course. Focus on
> the sequence: **business problem → data → features → split → pipeline
> → train → evaluate → deploy/monitor**.

------------------------------------------------------------------------

# 1. AI, ML, DL, NLP & GenAI --- The Big Picture

-   **Artificial Intelligence (AI):** broad field of building systems
    that perform tasks associated with intelligence.
-   **Machine Learning (ML):** systems learn patterns from examples/data
    rather than relying only on manually written rules.
-   **Deep Learning (DL):** ML using multi-layer neural networks; useful
    for complex data such as images, speech and language.
-   **Natural Language Processing (NLP):** techniques for processing
    human language; can use rules, traditional ML, or deep learning.
-   **Generative AI (GenAI):** models that generate content such as
    text, code, images, or audio.
-   **Agentic AI:** applications that use a model to plan or choose
    actions, call tools/APIs, observe results, and continue a workflow.
    An agent may use ML predictions, an LLM, or both.

**Memory hook:** AI is the umbrella; ML learns from data; DL is a
neural-network-based subset of ML; NLP is a language-focused area; GenAI
generates content. These categories overlap rather than forming one
simple linear ladder.

## Types of machine learning

  ---------------------------------------------------------------------------
  Type              What it learns    Example           Common algorithms
  ----------------- ----------------- ----------------- ---------------------
  Supervised        Inputs paired     Predict churn /   Regression, logistic
                    with known        house price       regression, trees
                    targets                             

  Unsupervised      Structure without Customer segments K-means, hierarchical
                    target labels                       clustering, DBSCAN

  Semi-supervised   Small labeled +   Image             Algorithm-dependent
                    larger unlabeled  classification    
                    set               with few labels   

  Reinforcement     Actions guided by Sequential        Q-learning, policy
  learning          rewards           control / game    optimization
                                      strategy          
  ---------------------------------------------------------------------------

**Regression vs classification** - Regression predicts a numeric
quantity: price, demand, time. - Classification predicts a category:
fraud/not fraud, churn/no churn. - Clustering groups observations
without a known target label. - Anomaly detection identifies unusual
observations; an anomaly is not automatically fraud or an error.

------------------------------------------------------------------------

# 2. The ML Lifecycle & Problem Framing

## End-to-end lifecycle

1.  Define the business decision and success metric.
2.  Gather data from CSV, JSON, SQL, APIs, event logs or approved
    sources.
3.  Define the prediction target (`y`) and available input features
    (`X`).
4.  Clean and validate data; perform EDA.
5.  Engineer features; encode categoricals and scale where needed.
6.  Split data into train, validation/CV and final test sets.
7.  Build preprocessing + model as a pipeline.
8.  Train candidates and tune them using training/CV data only.
9.  Evaluate against a suitable baseline and business cost.
10. Save the fitted pipeline, schema, metrics and version.
11. Deploy predictions and monitor drift, errors and outcomes.
12. Retrain only through a controlled, evaluated process.

## Translate a business question into an ML problem

  -----------------------------------------------------------------------
  Business request  Target / label    Problem type      Example metric
  ----------------- ----------------- ----------------- -----------------
  Estimate delivery Minutes           Regression        MAE
  time                                                  

  Predict customer  Churn: yes/no     Classification    Recall,
  churn                                                 precision, PR-AUC

  Group customers   No label          Clustering        Silhouette +
                                                        business
                                                        usefulness

  Find suspicious   Usually no        Anomaly detection Precision at
  activity          complete label                      review capacity
  -----------------------------------------------------------------------

Before modeling, clarify: - **Unit of prediction:** one customer,
transaction, day, device, etc. - **Prediction time:** what is known at
the moment the prediction is made? - **Target definition:** exact
outcome and time horizon. - **Cost of mistakes:** false positives vs
false negatives. - **Baseline:** a simple rule or naive predictor to
beat. - **Constraints:** latency, interpretability, fairness, privacy,
data access and maintenance.

**Critical rule:** Never use information that would not be available at
prediction time. That is a common form of data leakage.

------------------------------------------------------------------------

# 3. Getting Data: CSV, JSON, SQL & APIs

## CSV with pandas

``` python
import pandas as pd

df = pd.read_csv("customers.csv")
print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isna().sum())

# Export
df.to_csv("cleaned_customers.csv", index=False)
```

Useful options: `usecols=`, `dtype=`, `parse_dates=`, `na_values=`,
`chunksize=` for large files.

## JSON

``` python
import json
import pandas as pd

with open("events.json", encoding="utf-8") as f:
    payload = json.load(f)

df = pd.json_normalize(payload)  # useful for nested record structures
json_text = df.to_json(orient="records")
```

-   `json.load(file)` parses JSON from a file object.
-   `json.loads(text)` parses JSON text.
-   `json.dump(obj, file)` writes JSON to a file; `json.dumps(obj)`
    returns JSON text.
-   Inspect nested structure before flattening; one JSON format does not
    always map directly to one rectangular table.

## SQL

``` python
import pandas as pd
from sqlalchemy import create_engine, text

engine = create_engine("YOUR_DATABASE_CONNECTION_STRING")

query = text("""
    SELECT customer_id, tenure, monthly_charges, churn
    FROM customer_features
    WHERE snapshot_date < :cutoff
""")

df = pd.read_sql(query, engine, params={"cutoff": "2026-01-01"})
```

-   Use parameterized queries rather than concatenating untrusted
    strings into SQL.
-   Never commit credentials or connection strings.
-   Think about row grain, joins, duplicate keys, timestamps and whether
    the query introduces future information.

## API data gathering

``` python
import requests
import pandas as pd

response = requests.get(
    "https://api.example.com/observations",
    params={"limit": 100},
    timeout=15,
)
response.raise_for_status()
payload = response.json()

df = pd.json_normalize(payload["results"])
```

Production reminders: - Authenticate safely; keep keys in environment
variables/secrets. - Use timeouts, bounded retries and rate-limit
handling. - Respect API terms, pagination, licensing and personal-data
rules. - Store retrieval timestamp, source, schema version and data
freshness. - Validate response structure; APIs can return errors or
change schemas. - A successful HTTP response does not guarantee data
quality.

## Kaggle / mini-project workflow

1.  Identify the dataset owner, license and intended use.
2.  Download the dataset through the approved Kaggle method.
3.  Preserve raw data; create a separate cleaned/processed version.
4.  Record source URL, retrieval date, schema and data dictionary.
5.  Profile missing values, duplicates, target distribution and leakage
    risks.
6.  Build a reproducible notebook/script and a trainable pipeline.
7.  Document limitations; do not publish secrets or sensitive personal
    data.

------------------------------------------------------------------------

# 4. Data Cleaning & EDA

## First-pass inspection

``` python
df.head()
df.shape
df.info()
df.describe(include="all").T
df.isna().sum().sort_values(ascending=False)
df.duplicated().sum()
df.nunique()
```

**EDA checklist** - Shape, data types, units and row grain. - Missing
values by column and by target/class. - Duplicate records and duplicate
identifiers. - Numeric distributions, skew and extreme values. -
Categorical value counts, rare categories and inconsistent spelling. -
Relationships between features and target. - Target imbalance and
baseline performance. - Time order, entity overlap and potential
leakage. - Data quality differences across groups or time periods.

## Cleaning patterns

``` python
df = df.drop_duplicates()
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["signup_date"] = pd.to_datetime(df["signup_date"], errors="coerce")

df["city"] = df["city"].str.strip().str.lower()
df["income"] = df["income"].fillna(df["income"].median())
```

These are examples, not universal rules. Decide whether to drop, impute,
flag, or correct values based on meaning and business context.

### Important leakage warning

Do not calculate imputation values, scaling parameters,
feature-selection choices, or target-informed transformations using the
entire dataset before splitting. Learn them from training folds through
a pipeline.

-   EDA may inspect the full dataset for understanding, but model
    decisions and fitted preprocessing must respect the split.
-   If the data is time-based, random splitting can leak future patterns
    into the past.
-   For repeated observations per person/company/device, use group-aware
    splitting where appropriate.
-   Outliers are not automatically errors. Investigate before removing
    them.

## Automated cleaning --- use with care

Tools such as pandas profiling/EDA libraries, schema validators, and
data-quality checks can accelerate inspection. Automated tools can
suggest issues, but should not blindly delete rows, infer the target, or
transform away meaningful rare events.

For AI/RAG/LangChain pipelines, "cleaning" often means validating
documents, removing duplicates, normalizing metadata, checking
empty/oversized chunks, preserving source identifiers, and tracking
provenance. This is related to ML data quality, but not the same as
fitting a predictive ML model.

------------------------------------------------------------------------

# 5. Feature Engineering & Feature Encoding

A **feature** is an input used by a model. Feature engineering turns raw
fields into useful signals.

``` python
df["total_spend"] = df["quantity"] * df["unit_price"]
df["account_age_days"] = (
    pd.Timestamp("2026-01-01") - pd.to_datetime(df["signup_date"])
).dt.days
df["email_domain"] = df["email"].str.split("@").str[-1]
```

Examples: - Dates → day of week, month, account age, time since last
event. - Transactions → frequency, average order value, rolling
totals. - Text → token counts, TF-IDF features, embeddings (depending on
the model). - Domain features → ratios, differences, counts, lagged
values. - Categorical values → one-hot or other encoding.

**Feature engineering must respect prediction time.** For example,
"number of support tickets next month" cannot be used to predict today's
churn.

## Encoding categoricals

### One-hot encoding

Creates indicator columns for categories, e.g. `city_London`,
`city_Dublin`.

``` python
pd.get_dummies(df, columns=["city"], dtype=int)
```

Good for nominal categories with manageable cardinality. For production
pipelines, prefer `OneHotEncoder` so train/test transformations stay
consistent.

### Ordinal encoding

Maps categories to ordered numbers only when an order is meaningful,
such as `low < medium < high`. Arbitrary category codes can mislead
models.

### High-cardinality categories

For columns with thousands of unique IDs, naive one-hot encoding can
create huge sparse matrices. Consider domain-informed aggregation,
hashing, or target encoding with leakage-safe cross-fitting when
appropriate.

### Scaling: standardization vs normalization

-   **Standardization:** (z = (x-`\mu`{=tex})/`\sigma`{=tex}). Centers
    around zero and scales by standard deviation.
-   **Min-max scaling:** (x' =
    (x-x\_{`\min`{=tex}})/(x\_{`\max`{=tex}}-x\_{`\min`{=tex}})). Often
    maps values to `[0, 1]`.
-   **Robust scaling:** uses median and interquartile range; can be less
    sensitive to outliers.

Scaling often matters for KNN, SVM, logistic/linear models with
regularization, and distance-based clustering. Tree-based models usually
do not require scaling.

------------------------------------------------------------------------

# 6. Train / Validation / Test & Cross-Validation

-   **Training set:** fits model parameters.
-   **Validation set:** helps choose models/hyperparameters.
-   **Test set:** final, held-out estimate; use it after choices are
    settled.
-   **Cross-validation (CV):** repeats train/validation splits to
    estimate performance more robustly.

Typical random split for independent labeled data:

``` python
from sklearn.model_selection import train_test_split

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

-   Use `stratify=y` for classification when appropriate to preserve
    class proportions.
-   For regression, usually omit `stratify`; specialized binning
    approaches need careful justification.
-   For time series, use chronological splits / `TimeSeriesSplit`, not
    random shuffling.
-   For repeated entities, consider `GroupKFold` or a group-aware
    holdout.
-   A common pattern is 80/20 train/test plus CV on the training
    portion. A separate validation set may be useful with enough data.
-   Do not repeatedly tune against the test set; it stops being a
    trustworthy final estimate.

------------------------------------------------------------------------

# 7. ColumnTransformer & Pipeline --- The Production Pattern

**Pipeline = preprocessing + estimator in one fitted object.** It helps
prevent leakage and makes inference repeatable.

``` python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

numeric_features = ["age", "monthly_charges"]
categorical_features = ["contract_type", "region"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

-   `ColumnTransformer` applies different transformations to selected
    columns.
-   `Pipeline` executes steps in order and fits each transformation
    using training data.
-   `handle_unknown="ignore"` avoids failing when inference contains an
    unseen category.
-   Pipelines reduce training/serving mismatch: inference gets the same
    fitted preprocessing.
-   Keep feature columns and expected schema explicit; avoid passing
    IDs, raw targets or future-derived fields accidentally.

------------------------------------------------------------------------

# 8. Regression Family — Simple, Multiple, Polynomial & Regularized

These are important variations of **regression**, all used when the target `y` is numeric.

## Simple linear regression (one input feature)

Model: `y = b0 + b1*x`

Example: predict salary using years of experience. `b0` is the intercept; `b1` is the slope.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train[["experience_years"]], y_train)
pred = model.predict(X_test[["experience_years"]])
```

## Multiple linear regression (multiple input features)

Model: `y = b0 + b1*x1 + b2*x2 + ... + bn*xn`

Example: predict house price from area, bedrooms, age, and location-derived features. “Multiple” refers to multiple predictors, not multiple target columns.

```python
features = ["area_sqft", "bedrooms", "age_years"]
model = LinearRegression()
model.fit(X_train[features], y_train)
pred = model.predict(X_test[features])
```

**Watch out:** correlated predictors can make coefficients unstable (multicollinearity). Check domain meaning and validation performance; consider regularization.

## Polynomial regression (curved relationships)

Polynomial regression adds powers/interactions of existing numeric features, then fits a linear model to the expanded features. It is still linear in the learned coefficients.

Example: `y = b0 + b1*x + b2*x²`. Higher degrees can fit curves but may overfit badly.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge

poly_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=1.0),
)
poly_model.fit(X_train[["engine_size"]], y_train)
pred = poly_model.predict(X_test[["engine_size"]])
```

- Start with degree 2; compare against a simple linear baseline using CV.
- Use the same pipeline for train and prediction data.
- Polynomial expansion can create many features, especially with multiple inputs.
- Do not fit transformations on all data before splitting.

## Regularization: Ridge, Lasso, Elastic Net

Regularization penalizes overly large coefficients to reduce overfitting.

- **Ridge (`L2`)** shrinks coefficients toward zero; usually keeps all features.
- **Lasso (`L1`)** can drive some coefficients exactly to zero, acting as a form of feature selection.
- **Elastic Net** combines L1 and L2 penalties.

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.01, max_iter=10000)
elastic = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)
```

`alpha` controls regularization strength; tune it with cross-validation. Scale features for fair regularization.

## Gradient descent — the fitting intuition

Gradient descent repeatedly updates parameters in the direction that reduces a loss:

`parameter = parameter - learning_rate * gradient`

- Too small a learning rate: learning is slow.
- Too large: loss may oscillate or diverge.
- Batch GD uses all training examples per update; SGD uses one; mini-batch GD uses a small batch.
- `LinearRegression` typically solves an optimization problem directly; `SGDRegressor` uses stochastic optimization.
- You usually do not implement gradient descent by hand in ordinary scikit-learn workflows, but understanding it helps explain neural-network training.

## Regression metrics — quick selection

- **MAE:** average absolute error; easy to interpret and less dominated by extreme errors.
- **MSE:** squares errors; strongly penalizes large misses.
- **RMSE:** square root of MSE; same unit as target.
- **R²:** improvement relative to predicting the mean; can be negative on test data.
- Always compare to a baseline such as `DummyRegressor`; choose metrics based on the business cost.

------------------------------------------------------------------------

# 8. Regression --- Linear Regression & Metrics

## Linear regression intuition

Predict a continuous target using a weighted combination of features:

\[ `\hat{y}`{=tex} = b_0 + b_1x_1 + b_2x_2 + `\cdots `{=tex}+ b_nx_n \]

-   (b_0): intercept; (b_i): learned coefficients.
-   It models a linear relationship in the features; transformations can
    model some nonlinear patterns.
-   Inspect residuals and assumptions; good fit alone does not imply
    causation.

``` python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

reg = LinearRegression()
reg.fit(X_train, y_train)
pred = reg.predict(X_test)

mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)
```

### Regression metrics

-   **MAE:** average absolute error; same units as target and relatively
    interpretable.
-   **MSE:** average squared error; penalizes large errors more strongly
    and uses squared units.
-   **RMSE:** square root of MSE; same units as target, still penalizes
    large errors.
-   **R²:** relative fit against predicting the test target mean; can be
    negative.
-   Compare to a baseline such as `DummyRegressor(strategy="mean")`.
-   Metric choice depends on business costs, target scale, outliers and
    tolerance.

------------------------------------------------------------------------

# 9. Classification --- Logistic Regression & Metrics

Logistic regression is a classification model despite its name. It
estimates class probabilities (in binary classification, through a
logistic/sigmoid transformation), then predicts labels using a
threshold.

``` python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, average_precision_score
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)[:, 1]
```

### Classification metrics

-   **Accuracy:** fraction of all predictions that are correct.
-   **Precision:** among predicted positives, fraction truly positive.
-   **Recall:** among actual positives, fraction found by the model.
-   **F1:** harmonic mean of precision and recall.
-   **Confusion matrix:** true negatives, false positives, false
    negatives, true positives (binary case).
-   **ROC-AUC:** ranking ability across thresholds; can look optimistic
    under extreme imbalance.
-   **Average precision / PR-AUC-style measure:** useful to inspect for
    rare positive classes.
-   **Log loss:** evaluates quality of predicted probabilities.

**Metric selection:** fraud/safety screening may prioritize recall,
precision, review capacity or cost-sensitive tradeoffs. Never choose a
metric solely because it is common.

**Threshold matters:** `predict()` often uses a default decision
threshold. Choose a threshold on validation data based on business
costs, then evaluate once on test data.

------------------------------------------------------------------------

# 10. Bias, Variance, Overfitting & Underfitting

-   **Underfitting / high bias:** model too simple to capture signal;
    poor training and test performance.
-   **Overfitting / high variance:** model memorizes training-specific
    noise; strong training score but worse validation/test performance.
-   More complex models are not automatically better.
-   Use cross-validation, regularization, feature selection, sensible
    model complexity and more representative data.
-   A large train/test gap often signals overfitting; poor performance
    on both often suggests underfitting, weak features, noisy labels or
    data issues.
-   Data leakage can create suspiciously excellent scores and must be
    investigated before celebrating.

------------------------------------------------------------------------

# 11. Common Supervised Algorithms --- Quick Selection Guide

## Naive Bayes

-   Uses Bayes' rule with a strong conditional-independence assumption.
-   Fast baseline for text classification and some high-dimensional
    sparse features.
-   Variants include Gaussian, Multinomial and Bernoulli Naive Bayes.
-   Multinomial Naive Bayes commonly uses nonnegative counts/TF-IDF-like
    nonnegative features; choose the variant to match the data.

## K-Nearest Neighbors (KNN)

-   Predicts from nearby training examples using a distance metric.
-   Requires sensible scaling for numeric features.
-   Can be slow at prediction time on large datasets and struggles in
    high dimensions.
-   Tune `n_neighbors`, distance metric and weighting with CV.

## Support Vector Machine (SVM)

-   Learns a decision boundary with a margin; kernels can model
    nonlinear boundaries.
-   Scaling is usually important.
-   `C` controls regularization; kernel and `gamma` affect boundary
    complexity.
-   Kernel SVMs can become expensive on large datasets; probability
    estimates may require extra calibration.

## Decision Tree

-   Learns rule-like splits; can capture nonlinearities and
    interactions.
-   Often interpretable relative to complex ensembles, but deep trees
    overfit.
-   Tune `max_depth`, `min_samples_leaf`, and related complexity
    parameters.

## Random Forest (bagging)

-   Trains many randomized trees and combines their predictions.
-   Usually robust, captures nonlinear patterns, and needs little
    feature scaling.
-   Tune `n_estimators`, `max_depth`, `min_samples_leaf`,
    `max_features`.
-   Feature importance can be biased or misleading with
    correlated/high-cardinality features; permutation importance can
    help.

## Boosting

-   Builds learners sequentially so later learners focus on errors or
    residuals.
-   Examples: Gradient Boosting, HistGradientBoosting,
    XGBoost/LightGBM/CatBoost (external libraries).
-   Often powerful on tabular data; tune learning rate, number/depth of
    trees and regularization.
-   Compare using cross-validation rather than assuming one family
    always wins.

## Bagging vs boosting

-   **Bagging:** fit learners in parallel on randomized samples/features
    and aggregate; primarily reduces variance. Random Forest is a key
    example.
-   **Boosting:** add learners sequentially to improve the current
    ensemble; can reduce bias but needs careful regularization.

------------------------------------------------------------------------

# 12. Model Training, Cross-Validation & Tuning in Practice

``` python
from sklearn.model_selection import cross_validate, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_validate(
    model, X_train, y_train,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    return_train_score=True,
)

search = GridSearchCV(
    estimator=model,
    param_grid={
        "classifier__C": [0.1, 1, 10],
        "classifier__class_weight": [None, "balanced"],
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_
```

-   Parameter names use `step_name__parameter_name` in pipelines.
-   `GridSearchCV` tries every specified combination;
    `RandomizedSearchCV` samples combinations and is often cheaper for
    broad searches.
-   Choose scoring based on the task and business objective.
-   Keep preprocessing inside the pipeline so each CV fold learns
    transformations only from its training fold.
-   Do not use the test set to pick hyperparameters, features, or
    thresholds.
-   Check train scores vs validation scores to diagnose overfitting.

------------------------------------------------------------------------

# 13. Imbalanced Classification

When positives are rare, a model that predicts every row as negative can
have high accuracy and still be useless.

Useful tools: - Inspect class counts and per-class metrics. - Use
precision, recall, F1, confusion matrix, PR curves and average
precision. - Consider `class_weight="balanced"` for models that support
it. - Oversampling/undersampling must happen **inside each training
fold**, not before splitting. Use an imbalanced-learn pipeline if
applying methods such as SMOTE. - Tune thresholds using validation
predictions. - Evaluate on a test set that reflects the intended
real-world distribution. - Avoid synthetic resampling on validation/test
data.

------------------------------------------------------------------------

# 14. Unsupervised Learning --- Clustering

## K-means

-   Divides observations into `k` clusters around centroids.
-   Requires choosing `k`; sensitive to scale, initialization and
    outliers.
-   Works best when clusters are reasonably compact and distance is
    meaningful.

``` python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

cluster_model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=3, random_state=42, n_init="auto"),
)
labels = cluster_model.fit_predict(X_numeric)
```

## Hierarchical clustering

-   Builds a hierarchy of merges/splits; a dendrogram can help inspect
    structure.
-   Agglomerative clustering merges smaller groups into larger ones.
-   Useful when exploring nested group structure; can be costly on large
    datasets.

``` python
from sklearn.cluster import AgglomerativeClustering

labels = AgglomerativeClustering(n_clusters=3).fit_predict(X_scaled)
```

## DBSCAN

-   Groups dense regions and labels isolated points as noise (`-1`).
-   Does not require a preset number of clusters; depends on `eps` and
    `min_samples`.
-   Scaling and distance choice matter; varying-density clusters can be
    challenging.

``` python
from sklearn.cluster import DBSCAN

labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X_scaled)
```

### Clustering evaluation

-   No single metric proves clusters are useful.
-   Silhouette score measures separation/cohesion when its assumptions
    apply.
-   Inspect cluster sizes, profiles, stability, domain usefulness and
    whether scaling changes the result.
-   Clusters are descriptive groupings, not automatically real-world
    categories.

------------------------------------------------------------------------

# 15. Anomaly Detection

Anomaly detection finds unusual observations, often when reliable
anomaly labels are scarce.

Methods: - **Isolation Forest:** isolates unusual points with randomized
splits; a strong general-purpose baseline. - **Local Outlier Factor
(LOF):** detects local density deviations; prediction behavior depends
on novelty settings. - **One-Class SVM:** learns a boundary around
typical observations; scaling and parameters matter. - Simple
statistical rules can be useful baselines when assumptions are
reasonable.

``` python
from sklearn.ensemble import IsolationForest

detector = IsolationForest(
    contamination="auto",
    random_state=42,
)
detector.fit(X_train_numeric)

# 1 = inlier, -1 = outlier
labels = detector.predict(X_test_numeric)
anomalies = X_test_numeric[labels == -1]
```

-   `contamination` affects the expected proportion used to set the
    decision threshold; it is not proof of the true anomaly rate.
-   Anomaly scores are not automatically probabilities.
-   Investigate flagged cases; unusual does not necessarily mean
    fraudulent or bad.
-   Evaluate with labels if available, review capacity, alert precision
    and the cost of missed anomalies.

------------------------------------------------------------------------

# 16. Three Practical ML Mini-Projects

## Project A --- Numeric prediction (regression)

**Example:** predict a numeric price, duration or demand.

1.  Load CSV with pandas.
2.  Inspect target distribution, missing values and outliers.
3.  Separate target from features; exclude IDs and future-derived
    columns.
4.  Split train/test, respecting time/group structure when needed.
5.  Build numeric imputation + scaling + `LinearRegression` or a
    tree-based regressor in a pipeline.
6.  Evaluate MAE/RMSE/R² against a baseline.
7.  Inspect residuals and errors by subgroup.
8.  Save the fitted pipeline and expected feature schema.

## Project B --- Yes/no prediction (classification)

**Example:** predict churn, approval or defect risk.

1.  Confirm label definition and prediction horizon.
2.  Check class balance and label quality.
3.  Use stratified splitting if appropriate.
4.  Impute numeric/categorical columns; scale numeric and one-hot encode
    categorical features inside a `ColumnTransformer`.
5.  Compare logistic regression with a tree/forest/boosting baseline
    using CV.
6.  Report precision, recall, F1, confusion matrix and PR-oriented
    metrics for imbalanced labels.
7.  Select the decision threshold on validation data.
8.  Evaluate once on test data; document limitations.

## Project C --- Segmentation / anomalies (no target)

**Example:** group customers or flag unusual transactions.

1.  Choose meaningful numeric features and define the observation unit.
2.  Handle missing values and scale distance-sensitive features.
3.  Fit K-means, hierarchical clustering or DBSCAN; compare assumptions
    and outputs.
4.  Inspect cluster size and feature profiles, or investigate anomaly
    examples.
5.  Validate usefulness with domain knowledge and human review.
6.  Do not claim a cluster/anomaly is a ground-truth label without
    evidence.

------------------------------------------------------------------------

# 17. End-to-End Runnable Example --- pandas + scikit-learn

This example creates a small synthetic churn-style dataset, builds a
leakage-aware preprocessing pipeline, trains a classifier, evaluates it,
and predicts for a new record. The data is simulated for learning, **not
real customer evidence**.

``` python
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.dummy import DummyClassifier

rng = np.random.default_rng(42)
n = 800

df = pd.DataFrame({
    "tenure_months": rng.integers(1, 72, n),
    "monthly_charges": rng.normal(70, 20, n).clip(15, 150),
    "support_tickets": rng.poisson(2, n),
    "contract": rng.choice(["monthly", "annual", "two_year"], n, p=[0.55, 0.3, 0.15]),
})

# Synthetic label with a relationship to features; purely illustrative.
logit = (
    1.0
    - 0.035 * df["tenure_months"]
    + 0.018 * df["monthly_charges"]
    + 0.30 * df["support_tickets"]
    + 0.8 * (df["contract"] == "monthly")
)
prob = 1 / (1 + np.exp(-logit))
df["churn"] = (rng.random(n) < prob).astype(int)

# Add a few missing values to demonstrate imputation.
df.loc[rng.choice(n, 25, replace=False), "monthly_charges"] = np.nan

X = df.drop(columns="churn")
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = ["tenure_months", "monthly_charges", "support_tickets"]
cat_cols = ["contract"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_cols),
])

model = Pipeline([
    ("prep", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Baseline first: use the most frequent class.
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
print("Baseline accuracy:", baseline.score(X_test, y_test))

# Train candidate.
model.fit(X_train, y_train)
pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 3))

# Cross-validation on training data only.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print("CV ROC-AUC mean:", round(cv_scores.mean(), 3))

new_customer = pd.DataFrame([{
    "tenure_months": 8,
    "monthly_charges": 95.0,
    "support_tickets": 4,
    "contract": "monthly",
}])
print("Predicted churn probability:", model.predict_proba(new_customer)[0, 1])
```

### What to notice

-   pandas builds and inspects the feature table.
-   `X` contains features; `y` contains the target.
-   The split occurs before fitting imputers/scalers/encoders.
-   `ColumnTransformer` applies different preprocessing to numeric and
    categorical columns.
-   The pipeline applies the same learned preprocessing during CV,
    testing and future prediction.
-   A baseline gives context for model performance.
-   The example's label is synthetic, so its metrics do not establish
    real-world performance.

------------------------------------------------------------------------

# 18. Save & Load a Trained Model

``` python
import joblib

joblib.dump(model, "churn_pipeline.joblib")
loaded_model = joblib.load("churn_pipeline.joblib")
prediction = loaded_model.predict_proba(new_customer)[:, 1]
```

Production checklist: - Save the **entire fitted pipeline**, not just
the estimator. - Store feature schema, label definition, training date,
dataset version, metrics and dependency versions. - Treat serialized
model files as trusted artifacts only; loading untrusted pickle/joblib
files can execute code. - Test the loaded artifact in the target
runtime. - Use a model registry or controlled artifact store when the
workflow grows.

------------------------------------------------------------------------

# 19. From a Model to an AI App or Agent

A conventional ML prediction can be one tool inside a larger
application:

``` text
User / event
   ↓
Validate request and input schema
   ↓
Fetch authorized data (API / SQL / CSV)
   ↓
Feature pipeline + trained model
   ↓
Prediction + confidence/score + provenance
   ↓
Business rule / explanation / human review
   ↓
API response, dashboard or agent observation
```

-   Use deterministic Python and validated data transformations for
    repeatable preprocessing.
-   Keep the model's training pipeline consistent with inference.
-   An LLM agent may choose when to call a prediction tool, explain
    results, or coordinate tasks; it should not silently bypass
    validation or treat uncertain predictions as facts.
-   Return structured outputs such as prediction, model version,
    timestamp and relevant limitations.
-   Do not let a prediction automatically trigger high-impact actions
    without suitable authorization, monitoring and human oversight.
-   Monitor feature drift, prediction distribution, latency, errors and
    delayed ground-truth outcomes.

This aligns with a reliable **Learning Engine** pattern: business data →
feature extraction → problem type → candidate algorithms →
train/CV/evaluate → evidence/model registry → prediction/feedback. Start
with deterministic, testable pipelines; add agents only where they
provide clear value.

------------------------------------------------------------------------

# 20. Practical Cheat Sheet --- Choose the Right Tool

  -----------------------------------------------------------------------
  Situation                           Good starting point
  ----------------------------------- -----------------------------------
  Numeric target                      `LinearRegression`,
                                      `RandomForestRegressor`, gradient
                                      boosting

  Binary/multiclass target            `LogisticRegression`, tree/forest,
                                      boosting

  Text classification                 TF-IDF + Logistic Regression /
                                      Naive Bayes as a baseline

  Numeric data with distance-based    Scale, then KNN / SVM
  behavior                            

  Mixed numeric + categorical columns `ColumnTransformer` + `Pipeline`

  Rare positive class                 Precision/recall, PR curve,
                                      threshold analysis

  No labels; compact groups expected  Scaled K-means

  Irregular dense groups + noise      DBSCAN

  Hierarchical group exploration      Agglomerative clustering

  Unlabeled unusual records           Isolation Forest or LOF baseline

  Time-ordered observations           Chronological split /
                                      `TimeSeriesSplit`

  Repeated customers/devices          Group-aware split

  Production inference                Save fitted preprocessing + model
                                      as one artifact
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# End-to-End Machine Learning Lifecycle — Real-World Example

This is the part that connects the individual algorithms into a working ML project. Use one realistic business problem throughout: **predict which subscription customers may cancel soon**, so a retention team can decide whom to contact.

> The code below uses synthetic example data so it runs without private company data. It demonstrates the workflow and is not a production churn model or a claim about real customer behavior.

## The lifecycle at a glance

1. **Frame the business problem** — what decision will the prediction improve?
2. **Define the target and prediction moment** — what exactly counts as churn, and when are features available?
3. **Collect and validate data** — files, database, API, event stream; check schema, duplicates, missing values, and time boundaries.
4. **Explore the data (EDA)** — understand distributions, missingness, class balance, trends, and possible leakage.
5. **Split correctly** — separate training, validation/CV, and final test data before learning transformations.
6. **Build a baseline** — compare against a simple rule or `DummyClassifier`.
7. **Preprocess and engineer features** — impute, encode, scale, derive useful columns inside a pipeline.
8. **Train candidate models** — for example Logistic Regression and Random Forest.
9. **Evaluate for the business goal** — use recall/precision/PR-AUC and confusion matrix, not accuracy alone when churn is rare.
10. **Choose a threshold** — decide how much false-positive contact is acceptable versus missed churn.
11. **Explain and review** — inspect errors, feature importance, fairness/privacy constraints, and whether action is justified.
12. **Package the full pipeline** — preprocessing and model must travel together.
13. **Deploy predictions** — batch scoring or an online API, depending on how quickly decisions are needed.
14. **Monitor** — data quality, feature drift, prediction rates, latency, errors, and eventually real outcomes.
15. **Retrain under control** — use fresh labeled data, compare with the current model, validate, and roll out safely.

## Step 1 — Define the business problem precisely

A vague goal like “use AI to understand customers” is not an ML specification. Make it testable:

- **Business decision:** which customers should receive a retention offer?
- **Prediction unit:** one customer at a defined prediction time.
- **Target:** `churned_next_30_days = 1` if the customer cancels in the next 30 days, otherwise `0`.
- **Features:** information known at prediction time, such as tenure, monthly spend, support tickets in the previous 30 days, and usage trend.
- **Success metric:** perhaps recall at a constrained contact budget, precision among contacted customers, or PR-AUC.
- **Action:** a score triggers a review or offer; the model does not automatically cancel accounts or make irreversible decisions.

**Critical leakage rule:** never use fields that only become known after the prediction moment, such as `cancellation_date`, `exit_survey`, `refund_after_cancel`, or a support ticket created after the customer cancelled. These can make offline scores look excellent while real predictions fail.

## Step 2 — Collect and validate data with pandas

In a real project, the source may be a warehouse query, a database connector, a CSV export, or an API. Keep data acquisition separate from model logic.

```python
import pandas as pd

# Example CSV; a real project might use read_sql(...) or an API client.
df = pd.read_csv("customer_snapshot.csv")

required = {
    "customer_id", "tenure_months", "monthly_spend",
    "support_tickets_30d", "usage_change_pct", "plan_type",
    "payment_method", "churned_next_30_days"
}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

# Basic checks before modeling
assert df["customer_id"].notna().all(), "customer_id contains missing values"
print("Rows/columns:", df.shape)
print("Duplicate customer IDs:", df["customer_id"].duplicated().sum())
print(df.isna().mean().sort_values(ascending=False).head(10))
print(df["churned_next_30_days"].value_counts(dropna=False))
```

A production data contract should also validate allowed categories, numeric ranges, timestamps/time zones, target values, freshness, and whether the data represents the correct population. Do not silently drop a large fraction of records just to make a notebook run.

## Step 3 — EDA and target understanding

```python
import matplotlib.pyplot as plt

target = "churned_next_30_days"

print(df.describe(include="all").T)
print(df[target].value_counts(normalize=True).rename("proportion"))

df.groupby("plan_type")[target].agg(["mean", "count"]).sort_values("mean")

df.select_dtypes("number").hist(figsize=(12, 8))
plt.tight_layout()
plt.show()
```

Ask:
- How common is churn? If only 5% churn, predicting “no churn” for everyone gives 95% accuracy but catches no churners.
- Are there missing values or impossible values (negative tenure, invalid spend)?
- Do patterns differ by plan, tenure, usage, or support contact?
- Could a column encode the answer after the fact?
- Is the data sampled from the same time period and customer population where the model will be used?

EDA helps form hypotheses; correlations do not prove that a feature causes churn.

## Step 4 — Split data before fitting transformations

For a first static dataset, use a stratified split so both sets preserve class proportions. In a real churn project, prefer a **time-based split** when predicting future customers from past observations.

```python
from sklearn.model_selection import train_test_split

target = "churned_next_30_days"
drop_cols = ["customer_id", target]
X = df.drop(columns=drop_cols)
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
```

For a time-based evaluation, train on older snapshots and test on a later period. Keep every feature limited to information available at that snapshot. If multiple rows belong to the same customer, avoid putting that customer's related records into both train and test when that would overstate generalization; consider group-aware or time-aware splitting.

## Step 5 — Build preprocessing + model as one pipeline

A pipeline ensures the imputer, encoder, scaler, and estimator are fit only on training folds and applied consistently to new data.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

numeric_features = [
    "tenure_months", "monthly_spend",
    "support_tickets_30d", "usage_change_pct"
]
categorical_features = ["plan_type", "payment_method"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])

model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(
        max_iter=2000, class_weight="balanced"
    )),
])
```

`class_weight="balanced"` is one option for imbalanced labels, not a guaranteed improvement. It changes the effective training objective, so probabilities may need calibration and the threshold must be selected on validation data.

## Step 6 — Baseline first, then train a candidate

```python
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    average_precision_score, roc_auc_score
)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)
print("Baseline report:")
print(classification_report(y_test, baseline_pred, zero_division=0))

model.fit(X_train, y_train)
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.50).astype(int)

print("Confusion matrix:\n", confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, zero_division=0))
print("PR-AUC / average precision:", average_precision_score(y_test, prob))
print("ROC-AUC:", roc_auc_score(y_test, prob))
```

For rare churn, **precision-recall metrics are often more informative than accuracy**. ROC-AUC can still be useful, but always inspect actual precision and recall at the threshold the business will use. If the test set has only one target class, ROC-AUC is undefined; investigate the split/data rather than hiding the issue.

## Step 7 — Tune the model using cross-validation

Use cross-validation on training data for model selection. Keep the final test set untouched until final evaluation.

```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    model, X_train, y_train, cv=cv,
    scoring=["average_precision", "roc_auc", "f1", "recall", "precision"],
    n_jobs=-1
)
for metric in ["test_average_precision", "test_roc_auc", "test_f1",
               "test_recall", "test_precision"]:
    print(metric, scores[metric].mean().round(3))
```

Then compare candidates, such as Logistic Regression, Random Forest, and HistGradientBoosting, using the same folds and scoring approach. Use `GridSearchCV` or `RandomizedSearchCV` for tuning; do not select a model because it scores best on the test set.

## Step 8 — Choose a threshold based on real operating costs

A probability score is not the same thing as a final decision. At threshold `0.50`, customers with probability at least 50% are flagged. That may be wrong for the business.

```python
from sklearn.metrics import precision_score, recall_score

for threshold in [0.20, 0.30, 0.40, 0.50, 0.60]:
    threshold_pred = (prob >= threshold).astype(int)
    print(
        threshold,
        "precision=", round(precision_score(y_test, threshold_pred, zero_division=0), 3),
        "recall=", round(recall_score(y_test, threshold_pred, zero_division=0), 3),
    )
```

Choose the threshold using validation data and explicit constraints, for example “contact no more than 1,000 customers per week” or “recall must be at least 80% while precision is maximized.” Avoid repeatedly adjusting the threshold against the final test set; that turns the test set into tuning data.

## Step 9 — Inspect errors and explain the model

A confusion matrix shows true/false positives and negatives. Review representative errors with domain experts. For example:
- False positive: the model flags a customer who would not churn. Is the offer inexpensive or intrusive?
- False negative: a customer churns without being flagged. What signals were missing?
- Segment check: do precision/recall or error rates vary materially by plan, region, or customer group?

For a linear model, coefficients can be inspected after preprocessing, but one-hot encoding changes the feature space. Tree feature importance and permutation importance can be useful diagnostics. **Feature importance is not proof of causation**, and explainability does not replace privacy, fairness, or legal review.

## Step 10 — Save the entire fitted pipeline

```python
import joblib

joblib.dump(model, "churn_pipeline.joblib")

# In another process/service:
loaded_model = joblib.load("churn_pipeline.joblib")
new_customers = pd.DataFrame([{
    "tenure_months": 4,
    "monthly_spend": 79.0,
    "support_tickets_30d": 3,
    "usage_change_pct": -35.0,
    "plan_type": "monthly",
    "payment_method": "card",
}])
churn_probability = loaded_model.predict_proba(new_customers)[:, 1]
print(churn_probability)
```

Load only trusted model artifacts; pickle/joblib-style files can execute code during deserialization. Record model version, training data window, feature schema, dependencies, metrics, threshold, and decision rationale. The sample feature values above are illustrative, not a real prediction.

## Step 11 — Serve an online prediction with FastAPI

Use an online API if a product needs a score during a user request. If a nightly retention list is enough, batch scoring may be simpler and cheaper.

```python
# app.py
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Churn Scoring API")
pipeline = joblib.load("churn_pipeline.joblib")

class CustomerFeatures(BaseModel):
    tenure_months: float = Field(ge=0)
    monthly_spend: float = Field(ge=0)
    support_tickets_30d: int = Field(ge=0)
    usage_change_pct: float
    plan_type: str
    payment_method: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: CustomerFeatures):
    row = pd.DataFrame([customer.model_dump()])
    probability = float(pipeline.predict_proba(row)[0, 1])
    return {
        "churn_probability": probability,
        "model_version": "churn-v1",
        "decision_threshold": 0.35,
        "needs_retention_review": probability >= 0.35,
    }
```

Install and run in an environment where dependencies and the model artifact are available:

```bash
pip install fastapi uvicorn pandas scikit-learn joblib
uvicorn app:app --reload
```

Open `/docs` on the local server to try the endpoint. In production, add authentication/authorization, request-size limits, structured logging, rate limits, timeouts, dependency pinning, and safe error handling. The threshold shown is an example only and should come from validation and business requirements.

## Step 12 — Monitor quality after deployment

Production ML can fail even when the training notebook looks excellent.

Monitor separate layers:

- **Data quality:** missing required columns, unexpected categories, invalid ranges, stale records, duplicate IDs.
- **Data/feature drift:** distributions change compared with training data. Drift is a signal to investigate, not proof that accuracy fell.
- **Prediction behavior:** churn-score distribution, positive prediction rate, volume by segment, latency, errors.
- **Outcome quality:** once the 30-day label becomes available, calculate delayed precision/recall/PR-AUC and compare with the offline baseline.
- **Business impact:** retention offer acceptance, saved revenue, cost per saved customer, customer complaints, and unintended harms.

Log model version, timestamp, input schema/version, prediction, threshold, and eventual outcome where permitted. Do not log unnecessary sensitive personal data.

## Step 13 — Retrain and release safely

A sensible retraining loop is:

1. Wait for enough new, correctly labeled outcomes.
2. Validate schema, label definition, and time coverage.
3. Train a candidate using the same leakage-safe process.
4. Compare candidate vs current model on a later holdout and relevant segments.
5. Review metrics, costs, calibration, fairness, and operational behavior.
6. Register the artifact and metadata; run automated tests.
7. Roll out to a small percentage or run in shadow mode first.
8. Monitor, and roll back if agreed guardrails fail.

Do **not** automatically retrain merely because a drift metric changes. Investigate whether the shift is real, whether labels are available, and whether a new model improves decisions.

## Batch scoring vs real-time inference

| Pattern | Good fit | Typical implementation |
|---|---|---|
| Batch | A daily list of customers to review | Scheduled job → warehouse → pipeline predictions → governed output table |
| Online / real-time | Score needed during a live app interaction | API request → validate features → loaded pipeline → response |
| Streaming | Score events continuously at high volume/low latency | Event broker + stream processor + model service, with operational complexity |

“Real-time” is a product requirement, not a default ML upgrade. Choose it only if freshness changes the decision enough to justify its cost and operational complexity.

## ML lifecycle acceptance checklist

- [ ] Business decision, target, prediction time, and success metric are explicit.
- [ ] Training data matches the intended population and has a defensible label.
- [ ] Leakage, duplicates, missingness, and time boundaries are checked.
- [ ] Baseline exists; train/test separation is respected.
- [ ] Learned preprocessing is inside a pipeline and inside CV.
- [ ] Evaluation reflects class imbalance and business costs.
- [ ] Threshold and probability calibration are considered where needed.
- [ ] Errors and important customer segments are reviewed.
- [ ] Full pipeline, schema, dependencies, and model version are recorded.
- [ ] API/batch path has tests, validation, security, and error handling.
- [ ] Production data quality, drift, latency, outcomes, and business impact are monitored.
- [ ] Retraining and rollback criteria are documented.

------------------------------------------------------------------------

# Extra Topics Often Missed in an ML Checklist

## Feature selection and dimensionality reduction

- **Feature selection** chooses a subset of the original columns. Methods include domain knowledge, variance/correlation checks, L1 regularization, and `SelectKBest`.
- **Dimensionality reduction** creates a smaller representation. PCA is a common unsupervised method; scale numeric features first when scales differ.
- Feature selection must happen inside CV/pipeline when it learns from `y`; doing it before splitting can leak information.

```python
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

selector = SelectKBest(score_func=f_classif, k=10)  # classification example
pca = make_pipeline(StandardScaler(), PCA(n_components=0.95))
```

## Time-series forecasting

- Preserve time order; never randomly shuffle future/past observations.
- Build lag, rolling-window, calendar, and holiday features using only information available at prediction time.
- Use walk-forward validation or `TimeSeriesSplit`.
- Compare against naive baselines (last value, seasonal last value). Forecasting needs time-aware metrics and leakage checks.

## Recommendation systems

- **Content-based:** recommend items similar to a user's known preferences/features.
- **Collaborative filtering:** uses user-item interaction patterns.
- **Hybrid:** combines both.
- Watch for cold-start users/items, popularity bias, feedback loops, and offline metrics that may not match real user value.

## Neural networks and deep learning (high-level bridge)

- A neural network combines layers of weighted transformations and nonlinear activation functions.
- Training uses a loss function, backpropagation, and an optimizer such as SGD/Adam.
- Important concepts: epochs, batches, learning rate, activations (ReLU/sigmoid/softmax), initialization, dropout, early stopping, and regularization.
- Traditional scikit-learn models are excellent baselines for tabular data. Deep learning is especially useful for images, audio, language, and large/complex datasets; it is not automatically better.

## NLP and text classification

A practical traditional ML baseline:
1. Clean text carefully (do not blindly remove negation or meaningful punctuation).
2. Split data before learning vocabulary/features.
3. Convert text to numeric features with `TfidfVectorizer`.
4. Train a classifier such as Logistic Regression or Linear SVM.
5. Evaluate with precision/recall/F1 and inspect false positives/negatives.

```python
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

text_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=50_000)),
    ("clf", LogisticRegression(max_iter=1000)),
])
text_model.fit(X_train_text, y_train)
```

## Probability quality, thresholds, and explainability

- A classification threshold of `0.5` is only a default, not a law. Choose it using validation data and the cost of false positives/false negatives.
- **Calibration** asks whether predictions made at 0.8 confidence are correct about 80% of the time.
- Inspect coefficients, permutation importance, tree-based importances, and partial dependence carefully; importance is not causality.
- Explainability, fairness, privacy, and human review can be requirements, not afterthoughts.

## Deployment, monitoring, and reproducibility

- Save the full preprocessing + model pipeline, not only the final estimator.
- Track data/schema version, code version, model version, training window, metrics, and random seeds.
- Monitor missingness, feature drift, prediction distribution, latency, failures, and eventual outcome quality.
- Retraining should be evaluated and controlled; never assume drift automatically means retraining will help.
- Protect serialized model files: only load trusted artifacts. Keep secrets outside source control.

## Reinforcement learning (orientation only)

An agent observes a state, chooses an action, receives a reward, and learns a policy to maximize long-term reward. Key terms: state, action, reward, policy, value function, exploration vs exploitation. This differs from ordinary supervised learning because labels are not simply supplied for every example.

------------------------------------------------------------------------

# 21. Common ML Mistakes --- Final Review

-   Splitting after scaling/imputation/encoding → leakage. Put
    transformations in the pipeline.
-   Using accuracy alone on imbalanced data → misleading score.
-   Tuning on test data repeatedly → test set becomes part of model
    selection.
-   Random split on future prediction problems → temporal leakage.
-   Using IDs, post-outcome fields or future data as features → target
    leakage.
-   Comparing models with different splits or metrics → unfair
    comparison.
-   Assuming correlation proves causation → invalid conclusion.
-   Scaling trees by default without a reason → often unnecessary.
-   Ignoring a simple baseline → hard to know if ML adds value.
-   Treating anomaly scores as calibrated probabilities → unjustified
    confidence.
-   Reporting synthetic-demo metrics as business evidence → invalid.
-   Deploying only the estimator but not preprocessing →
    training/serving mismatch.
-   Ignoring schema drift, missing features and unseen categories →
    fragile inference.
-   Assuming the best cross-validation score guarantees production
    success → monitor real outcomes.

> **Final memory hook:** Frame the decision. Gather valid data. Define
> `X` and `y`. Split correctly. Fit preprocessing inside a pipeline.
> Compare with a baseline. Validate with CV. Evaluate once on the
> held-out test set. Save the whole pipeline. Monitor predictions and
> real outcomes.
