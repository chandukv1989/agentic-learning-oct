# Deep Learning Fundamentals — Practical Quick Revision

### Medium depth • Concept + intuition + runnable code • ANN classification and regression projects

> Learning goal: understand how neural networks learn, implement practical models using TensorFlow/Keras, evaluate them correctly, and package them for inference. The goal is useful understanding—not deriving every equation or building a huge network from scratch.

## 0. The big picture

Deep learning is a branch of machine learning that learns representations using neural networks with multiple layers.

Typical workflow:

`Problem → data → train/validation/test split → preprocessing → baseline → neural network → evaluation → tuning → save model + preprocessing → inference/API/UI → monitoring`

Use deep learning when it offers value. For small tabular datasets, classical models such as Logistic Regression, Random Forest, and Gradient Boosting can be faster and more accurate. Always compare against a sensible baseline.

### ML vs deep learning

- Traditional ML often relies more on manually designed features and works very well on many tabular datasets.
- Deep learning learns intermediate representations through layers and is particularly powerful for images, audio, text, and large or complex datasets.
- Both need representative data, proper evaluation, leakage prevention, and deployment discipline.

---

## 1. A neuron and the perceptron

A neuron combines inputs with weights and a bias, then applies an activation function.

\[
z = w_1x_1 + w_2x_2 + \dots + w_nx_n + b
\]

\[
a = f(z)
\]

- `x`: input features.
- `w`: learned weights controlling feature influence.
- `b`: bias/intercept.
- `f`: activation function.
- `a`: neuron output.

A classic perceptron uses a threshold activation and can learn simple linearly separable boundaries. It cannot solve every problem—for example, a single linear perceptron cannot learn XOR. Hidden layers with nonlinear activations allow networks to represent more complex functions.

### Tiny NumPy example

```python
import numpy as np

x = np.array([2.0, 3.0])
w = np.array([0.4, -0.2])
b = 0.1

z = np.dot(x, w) + b
sigmoid = 1 / (1 + np.exp(-z))

print("weighted sum:", z)
print("sigmoid output:", sigmoid)
```

This is a forward calculation only. It does not train the weights.

---

## 2. Multilayer perceptron (MLP / ANN)

An MLP has an input layer, one or more hidden layers, and an output layer.

`inputs → Dense + activation → Dense + activation → output`

- **Input layer:** receives numeric features.
- **Hidden layers:** learn combinations of features.
- **Output layer:** returns a prediction suitable for the task.
- **Weights and biases:** adjusted during training.
- **Nonlinear activations:** allow the network to learn nonlinear relationships.

A network with only linear layers and no nonlinear activation is still equivalent to one linear transformation, regardless of how many such layers are stacked.

### Typical output layer

| Problem | Output layer | Loss |
|---|---|---|
| Binary classification | `Dense(1, activation="sigmoid")` | Binary cross-entropy |
| Multiclass, one label per example | `Dense(num_classes, activation="softmax")` | Sparse or categorical cross-entropy |
| Regression, numeric target | `Dense(1)` with linear output | MSE or MAE |

With integer class labels use `sparse_categorical_crossentropy`; with one-hot encoded labels use `categorical_crossentropy`. Do not one-hot encode labels and then accidentally use the sparse-label loss.

---

## 3. What happens during training?

Training repeatedly performs these steps:

1. **Forward pass:** compute predictions from current weights.
2. **Loss:** compare predictions with true labels.
3. **Backpropagation:** compute how each parameter contributed to the loss gradient.
4. **Optimizer update:** adjust weights to reduce the loss.
5. Repeat over batches and epochs.
6. Evaluate on validation data to see whether the model generalizes.

An **epoch** is one pass over the training dataset. A **batch** is the group of examples used for one update. If there are 1,000 training examples and batch size is 100, an epoch typically contains 10 batches.

### Loss is the training signal

Loss measures how wrong predictions are according to a chosen objective. It is not necessarily the business metric.

- **MSE:** averages squared numeric errors; large misses count heavily.
- **MAE:** averages absolute numeric errors; easier to interpret in target units.
- **Binary cross-entropy:** penalizes incorrect probabilities for binary outcomes.
- **Categorical cross-entropy:** commonly used for mutually exclusive classes.

Example: if predicting a house price, MSE is a training objective; MAE may be easier to communicate as the typical absolute price error.

---

## 4. Gradient descent and backpropagation intuition

Gradient descent updates parameters using the loss gradient:

\[
\theta_{\text{new}} = \theta_{\text{old}} - \eta \nabla_\theta L
\]

- `θ`: model parameters (weights and biases).
- `L`: loss.
- `∇L`: direction and magnitude of how loss changes with parameters.
- `η`: learning rate.

**Backpropagation** calculates gradients efficiently by applying the chain rule backward through the network. **Gradient descent / an optimizer** uses those gradients to update parameters. They are related but not the same operation.

### Learning rate intuition

- Too small: learning may be very slow.
- Too large: loss can oscillate or diverge.
- Reasonable: loss often decreases steadily, though neural-network training is not guaranteed to be monotonic.

### Batch gradient descent types

- **Batch GD:** uses the whole dataset per update; costly for large datasets.
- **Stochastic GD:** uses one example per update; noisy updates.
- **Mini-batch GD:** uses a small group per update; common in deep learning.

In Keras, `batch_size=32` and `optimizer="adam"` are reasonable starting points, not universal best settings.

---

## 5. Activation functions

Activations introduce nonlinearity or shape output values for a task.

| Activation | Intuition | Common use / caution |
|---|---|---|
| ReLU: `max(0, x)` | Keeps positive values, clips negative values | Common hidden-layer default |
| Sigmoid | Maps output to 0–1 | Binary probability output; can saturate in deep hidden layers |
| Softmax | Converts logits into class probabilities summing to 1 | Multiclass output |
| Tanh | Maps to −1 to 1 | Appears in some recurrent architectures |
| Linear | No nonlinear transformation | Regression output |
| GELU / SiLU | Smooth nonlinear activations | Common in modern transformer/LLM architectures |

Do not use sigmoid independently for mutually exclusive multiclass classification unless the task is genuinely multi-label. Softmax is typical when exactly one class is correct.

---

## 6. Optimizers: SGD, Adam, RMSProp, Adagrad

An optimizer determines how gradients update the parameters.

- **SGD:** simple gradient-based updates; momentum can smooth directions.
- **Adagrad:** adapts learning rates per parameter; can make learning rates shrink significantly.
- **RMSProp:** uses a moving average of squared gradients to adapt update scales.
- **Adam:** combines moving averages of gradients and squared gradients; a strong starting default.
- **AdamW:** decouples weight decay from Adam's update and is commonly used for modern deep learning and transformer fine-tuning.

```python
import tensorflow as tf

adam = tf.keras.optimizers.Adam(learning_rate=1e-3)
adamw = tf.keras.optimizers.AdamW(
    learning_rate=1e-3,
    weight_decay=1e-4,
)
sgd = tf.keras.optimizers.SGD(
    learning_rate=1e-2,
    momentum=0.9,
)
```

The learning rate often matters as much as the optimizer choice. Tune it deliberately; do not assume a different optimizer automatically improves the model.

---

## 7. Common training problems and how to recognize them

### Underfitting

Training and validation performance are both poor.

Try:
- Better features or input representation.
- A suitable larger model.
- Training for longer if loss is still improving.
- Reducing excessive regularization.
- Reviewing whether labels and features contain enough signal.

### Overfitting

Training performance is good, but validation performance is substantially worse.

Try:
- More representative data.
- Simpler architecture.
- Dropout or weight decay.
- Early stopping.
- Data augmentation where appropriate.
- Better validation design and leakage checks.

### Vanishing gradients

Gradients become very small as they travel backward through many layers, so early layers learn slowly. Saturating activations such as sigmoid/tanh and long chains of multiplications can contribute.

Ways to help:
- ReLU-family activations in many feed-forward networks.
- Sensible initialization.
- Normalization where appropriate.
- Residual connections in deeper architectures.
- LSTM/GRU gating for some sequence tasks.
- Transformer architectures and modern optimization practices for language tasks.

### Exploding gradients

Gradients become extremely large, causing unstable updates or NaNs. Gradient clipping, sensible learning rates, initialization, and normalization may help.

### Identify problems from training curves

```python
import matplotlib.pyplot as plt

def plot_history(history):
    for metric in ("loss", "accuracy"):
        if metric in history.history:
            plt.figure()
            plt.plot(history.history[metric], label=f"train_{metric}")
            val_key = f"val_{metric}"
            if val_key in history.history:
                plt.plot(history.history[val_key], label=val_key)
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.legend()
            plt.tight_layout()
            plt.show()
```

For regression, plot `loss` and a regression metric such as MAE instead of accuracy. A widening train/validation gap often indicates overfitting, but first rule out distribution mismatch and data leakage.

---

## 8. Improving performance: regularization and training controls

### Early stopping

Stop when validation performance no longer improves and optionally restore the best weights.

```python
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)
```

### Dropout

Randomly disables some activations during training, discouraging fragile co-adaptation. It is inactive during normal inference.

```python
tf.keras.layers.Dropout(0.2)
```

A dropout rate of `0.2` means roughly 20% of relevant activations are dropped during training; tune based on validation results.

### L1/L2 regularization and weight decay

Penalties discourage overly large weights. L1 can encourage sparsity; L2 generally shrinks weights.

```python
tf.keras.layers.Dense(
    64,
    activation="relu",
    kernel_regularizer=tf.keras.regularizers.l2(1e-4),
)
```

### Batch normalization

Normalizes intermediate activations using batch statistics during training and stored moving statistics during inference. It can make optimization easier in many networks but is not universally helpful, especially with tiny or highly variable batches.

```python
tf.keras.layers.Dense(64, use_bias=False),
tf.keras.layers.BatchNormalization(),
tf.keras.layers.Activation("relu"),
```

### Data scaling

Numeric features with very different scales can make optimization harder. Standardization is a common choice:

\[
z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}
\]

Fit the scaler on training data only, then transform validation/test/new data with the same scaler. Do not leak information by fitting on the full dataset.

---

## 9. The practical deep-learning lifecycle

For a real tabular prediction problem:

1. Define the business question and target.
2. Validate labels, feature availability, privacy, and data quality.
3. Split data into training, validation, and test sets.
4. Fit preprocessing using training data only.
5. Establish a baseline using a simple model.
6. Build a small neural network.
7. Train while monitoring validation loss and metrics.
8. Tune one or two factors at a time: learning rate, hidden units, dropout, batch size.
9. Evaluate once on the final test set.
10. Inspect errors and relevant groups; document limitations.
11. Save the model and preprocessing artifacts together.
12. Build an inference path, test it, deploy it, and monitor data quality and performance.

For temporal data, use a time-based split. For related rows from the same customer/person, consider group-aware splitting. A random split is not always appropriate.

---

## 10. Project 1 — ANN classification end to end

We'll use a synthetic dataset to demonstrate the coding workflow without requiring a private dataset. It is only a teaching example; its scores do not represent real-world performance.

### Step 1: Install dependencies

```bash
pip install tensorflow scikit-learn pandas matplotlib joblib
```

### Step 2: Create a dataset and split it

```python
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.dummy import DummyClassifier

SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

X, y = make_classification(
    n_samples=3000,
    n_features=12,
    n_informative=7,
    n_redundant=2,
    weights=[0.75, 0.25],
    class_sep=0.9,
    random_state=SEED,
)

X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
y = pd.Series(y, name="target")

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20,
    random_state=SEED, stratify=y_train_full
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(X_train.shape, X_val.shape, X_test.shape)
print("Positive rate:", round(float(y_train.mean()), 3))
```

Why three sets?
- **Training:** learns model parameters.
- **Validation:** guides early stopping and model choices.
- **Test:** estimates performance after decisions are finished.

The scaler is fit only on training rows. The test set is not used to tune the model.

### Step 3: Establish a baseline

```python
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_scaled, y_train)
baseline_pred = baseline.predict(X_test_scaled)
print(classification_report(y_test, baseline_pred, zero_division=0))
```

The baseline may have high accuracy when one class dominates while having zero recall for the minority class. That is why per-class metrics matter.

### Step 4: Build and train an ANN

```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=[
        tf.keras.metrics.BinaryAccuracy(name="accuracy"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    ),
]

history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1,
)
```

What matters:
- `Input`: specifies feature count.
- `Dense`: fully connected layer.
- `relu`: hidden-layer nonlinearity.
- `Dropout`: regularization during training.
- `sigmoid`: outputs a value between 0 and 1.
- `binary_crossentropy`: loss for binary probability predictions.
- `EarlyStopping`: stops when validation loss stops improving.

### Step 5: Evaluate once on the held-out test set

```python
probabilities = model.predict(X_test_scaled, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)

print(classification_report(y_test, predictions, zero_division=0))
print(confusion_matrix(y_test, predictions))
print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 3))
```

The default `0.5` threshold is only a starting point. Choose a threshold using validation data and the real costs of false positives and false negatives. Do not repeatedly tune against the test set.

### Step 6: Plot training history

```python
import matplotlib.pyplot as plt

plt.figure()
plt.plot(history.history["loss"], label="train loss")
plt.plot(history.history["val_loss"], label="validation loss")
plt.xlabel("Epoch")
plt.ylabel("Binary cross-entropy")
plt.legend()
plt.tight_layout()
plt.show()
```

If training loss keeps improving but validation loss worsens, the model may be overfitting. Use early stopping, regularization, better data, or a simpler architecture.

---

## 11. Save model + preprocessing for correct predictions

The model expects scaled inputs. Saving only the neural network is not enough if the deployed app forgets the scaler or applies a different transformation.

```python
import joblib
from pathlib import Path

Path("artifacts").mkdir(exist_ok=True)
model.save("artifacts/ann_classifier.keras")
joblib.dump(scaler, "artifacts/scaler.joblib")
joblib.dump(list(X.columns), "artifacts/feature_columns.joblib")
```

Load and predict:

```python
loaded_model = tf.keras.models.load_model("artifacts/ann_classifier.keras")
loaded_scaler = joblib.load("artifacts/scaler.joblib")
feature_columns = joblib.load("artifacts/feature_columns.joblib")

new_row = pd.DataFrame([{
    name: 0.0 for name in feature_columns
}])
new_row = new_row[feature_columns]

new_scaled = loaded_scaler.transform(new_row)
score = float(loaded_model.predict(new_scaled, verbose=0)[0, 0])
print("Predicted probability:", score)
```

The all-zero feature row is just a software smoke test—not a meaningful real-world example. A production API should validate units, ranges, missing values, schema, feature order, and authorization.

---

## 12. Project 2 — ANN regression

For a numeric target such as energy consumption or house price:
- Use a linear output layer (`Dense(1)` with no sigmoid).
- Choose MAE or MSE as the loss.
- Evaluate with MAE, RMSE, and R².
- Fit target scaling only if appropriate, and invert it correctly before reporting predictions.
- Compare with a linear or tree-based baseline.

```python
regression_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1),  # linear output
])

regression_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
)
```

This is the model definition; to train it, supply a continuous numeric target with matching train/validation splits. Do not reuse classification labels or binary cross-entropy for a normal regression target.

---

## 13. Hyperparameter tuning — what to tune first

Hyperparameters are choices set by you, not learned directly as weights.

Suggested order:
1. Learning rate.
2. Network size (number of hidden layers/units).
3. Batch size.
4. Regularization/dropout.
5. Optimizer choice.
6. Epoch limit and early-stopping patience.

Keep a validation set or use cross-validation. Do not try every combination blindly.

### KerasTuner starting pattern

```bash
pip install keras-tuner
```

```python
import keras_tuner as kt
import tensorflow as tf

def build_model(hp):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(X_train_scaled.shape[1],)))

    units = hp.Choice("units", [32, 64, 128])
    model.add(tf.keras.layers.Dense(units, activation="relu"))

    if hp.Boolean("dropout"):
        rate = hp.Float("dropout_rate", 0.1, 0.4, step=0.1)
        model.add(tf.keras.layers.Dropout(rate))

    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=hp.Choice("learning_rate", [1e-2, 1e-3, 1e-4])
        ),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model

tuner = kt.RandomSearch(
    build_model,
    objective=kt.Objective("val_auc", direction="max"),
    max_trials=10,
    overwrite=True,
    directory="tuning",
    project_name="ann_baseline",
)

tuner.search(
    X_train_scaled, y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=30,
    callbacks=[tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )],
    verbose=1,
)

best_model = tuner.get_best_models(num_models=1)[0]
best_params = tuner.get_best_hyperparameters(num_trials=1)[0].values
print(best_params)
```

This is a starting example, not a guarantee that tuning will improve generalization. Limit search cost, preserve the test set, and compare the chosen model with the untuned baseline.

---

## 14. Deploying the model

### Streamlit prototype

A small UI can collect input values, apply the saved scaler, and display the predicted probability. In the app:
1. Load the model, scaler, and feature schema once.
2. Validate all inputs.
3. Arrange features in the exact training order.
4. Transform with the saved scaler.
5. Predict and display an appropriately explained result.

For a production system, a FastAPI endpoint may be better when multiple clients need model predictions. Add authentication, input validation, logging, dependency pinning, health checks, monitoring, and safe error handling.

### Deployment checklist

- Save the model, preprocessing artifacts, feature schema, dependency versions, and model metadata.
- Never commit secrets or private training data.
- Add tests for missing, invalid, reordered, and out-of-range inputs.
- Compare deployed predictions against a known test fixture.
- Track latency, errors, input drift, prediction distribution, and eventual outcomes.
- Roll back if agreed quality or reliability thresholds are breached.

---

## 15. Common mistakes to avoid

- Training a neural network before establishing a simple baseline.
- Scaling data before splitting, causing leakage.
- Using accuracy alone on imbalanced data.
- Applying sigmoid to ordinary numeric regression outputs.
- Using softmax for a binary task without a reason.
- Confusing backpropagation (gradient calculation) with the optimizer (parameter updates).
- Increasing layers and neurons to fix every performance issue.
- Assuming dropout, batch normalization, or Adam always improve results.
- Selecting hyperparameters based on test performance.
- Saving the model but not the scaler, encoder, or feature order.
- Treating a demo score on synthetic data as evidence of real-world quality.
- Deploying without input validation, monitoring, and a rollback plan.

---

## 16. Quick cheat sheet

| Concept | Remember |
|---|---|
| Perceptron | Weighted inputs + bias + activation |
| MLP / ANN | Multiple dense layers with nonlinear activations |
| Forward pass | Computes prediction |
| Loss | Quantifies training error |
| Backpropagation | Computes gradients |
| Optimizer | Uses gradients to update parameters |
| Epoch | One pass over training examples |
| Batch size | Examples per training update |
| Learning rate | Size of parameter updates |
| ReLU | Common hidden-layer activation |
| Sigmoid | Binary probability output |
| Softmax | Mutually exclusive multiclass probabilities |
| Dropout | Randomly drops activations during training |
| Batch normalization | Normalizes activations using batch/moving statistics |
| Early stopping | Stops based on validation performance |
| Vanishing gradient | Gradients become too small |
| Exploding gradient | Gradients become too large |
| Overfitting | Training performance good, validation worse |
| Transfer learning | Reuse knowledge from a pretrained model; explored in Guide 2 |

## What comes next?

The next guide is **Sequence Models, Transformers and LLMs**. It will build on these foundations and explain why sequence data needs special treatment, how RNNs/LSTMs/GRUs work, and how attention and transformers led to modern LLMs.
