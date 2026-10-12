# NumPy + pandas + Matplotlib + Seaborn

### Handwritten-style quick revision • Intermediate • Data analysis & AI projects

> **Goal:** Fast recall, not deep learning. Read the rule, scan the
> example, remember the shortcut. Examples use small illustrative data.

## The whole workflow in one glance

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data.csv")             # pandas: load and shape data
df["return"] = df["close"].pct_change()  # pandas: derive a column
average = np.nanmean(df["return"])      # NumPy: numerical calculation

sns.lineplot(data=df, x="date", y="close")  # seaborn: quick statistical plot
plt.title("Closing price")                  # Matplotlib: customize chart
plt.tight_layout()
plt.show()
```

**Memory hook:** NumPy calculates arrays; pandas organizes labeled data;
seaborn makes statistical plotting convenient; Matplotlib gives
fine-grained chart control.

------------------------------------------------------------------------

# 1. NumPy --- Arrays, Formulas & Computation

## 1.1 Overview, creation & attributes

``` python
import numpy as np

a = np.array([1, 2, 3])
m = np.array([[1, 2], [3, 4]])
zeros = np.zeros((2, 3))
ones = np.ones(3)
seq = np.arange(0, 10, 2)       # 0, 2, 4, 6, 8
points = np.linspace(0, 1, 5)    # 5 evenly spaced points

m.shape       # (2, 2)
m.ndim        # 2 dimensions
m.size        # 4 elements
m.dtype       # element data type
m.reshape(4)  # change shape when element count fits
```

-   `np.array()` creates an ndarray; arrays usually hold a common dtype.
-   `arange(start, stop, step)` excludes `stop`; floating-point steps
    can have precision surprises.
-   `linspace(start, stop, num)` gives a chosen number of evenly spaced
    points.
-   `reshape()` changes shape without changing element count.
-   `axis=0` usually means operate down rows (one result per column);
    `axis=1` across columns (one result per row).

## 1.2 Indexing, slicing, masks & vectorization

``` python
a = np.array([10, 20, 30, 40])
a[0]             # 10
a[-1]            # 40
a[1:3]           # [20, 30]
a[a > 20]        # boolean filtering -> [30, 40]
a * 2            # vectorized -> [20, 40, 60, 80]

x = np.array([1, 2, 3])
y = np.array([10, 20, 30])
x + y            # elementwise -> [11, 22, 33]
```

-   Prefer vectorized operations over Python loops for numeric arrays.
-   Boolean masks select matching values: `a[a > threshold]`.
-   `*` is elementwise multiplication; `@` is matrix multiplication.
-   Basic slices often create **views** into the original array;
    changing a view can affect the original. Advanced indexing often
    returns a copy.
-   Use `.copy()` when you need an independent array.

## 1.3 Broadcasting & matrix operations

``` python
a = np.array([[1, 2, 3], [4, 5, 6]])
a + 10                       # scalar broadcasts to every element
a * np.array([10, 100, 1000])  # row-wise broadcasting

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
A @ B                         # matrix multiplication
A.T                           # transpose
np.linalg.det(A)              # determinant
np.linalg.inv(A)              # inverse if nonsingular
```

-   Broadcasting aligns dimensions from the right; each paired dimension
    must match or one must be `1`.
-   `A * B` is elementwise; `A @ B` is matrix multiplication.
-   Prefer solving `A x = b` with `np.linalg.solve(A, b)` rather than
    explicitly computing an inverse when solving a linear system.
-   `np.concatenate([...], axis=0)` joins arrays;
    `np.vstack`/`np.hstack` stack rows/columns.

## 1.4 Important mathematical functions & formulas

``` python
x = np.array([1., 4., 9.])
np.sqrt(x)
np.exp(x)
np.log(x)        # natural log
np.abs([-2, 3])
np.round([1.234, 2.678], 2)
np.clip(x, 2, 8) # constrain values to [2, 8]

np.sin(x)        # trigonometric functions use radians
np.where(x > 4, x, 0)
```

**Common formula shortcuts** - Percentage change:
`(new - old) / old * 100` - Mean: `np.mean(x)`; ignore NaNs with
`np.nanmean(x)`. - Standard deviation: `np.std(x)`; sample standard
deviation: `np.std(x, ddof=1)`. - Variance: `np.var(x)`; sample variance
uses `ddof=1`. - Dot product: `np.dot(a, b)` or `a @ b` for suitable
vectors/matrices. - Normalize to z-scores: `(x - x.mean()) / x.std()`;
choose `ddof` intentionally. - `np.diff(x)` calculates adjacent
differences; `np.cumsum(x)` cumulative sum; `np.cumprod(x)` cumulative
product.

## 1.5 Statistical functions & missing values

``` python
x = np.array([1, 2, np.nan, 4])
np.mean(x)          # nan propagates
np.nanmean(x)       # 2.333...
np.median([1, 2, 3, 100])
np.percentile([1, 2, 3, 100], 75)
np.min(x), np.max(x)
np.argmin([8, 2, 5])  # index of minimum
np.unique([1, 1, 2, 3], return_counts=True)
np.corrcoef([1, 2, 3], [2, 4, 6])
```

-   `mean`, `median`, `std`, `var`, `min`, `max`, `sum`, `argmin`,
    `argmax`.
-   `np.isnan(x)` finds NaNs; `np.isfinite(x)` finds finite values.
-   `np.nan*` variants ignore NaNs where available.
-   `np.random.default_rng(seed)` is the recommended modern
    random-number generator API.
-   Correlation indicates linear association, not causation.
-   Check shapes and missing values before combining numeric arrays.

------------------------------------------------------------------------

# 2. pandas --- Series, DataFrames & Analysis

## 2.1 Introduction, Series & indexing

``` python
import pandas as pd

s = pd.Series([10, 20, 30], index=["a", "b", "c"])
s["b"]       # label-based -> 20
s.iloc[1]    # position-based -> 20
s.loc["a":"c"]  # label slice; endpoint is included for labels
s.mean()
s + 5
```

-   `Series` = one-dimensional labeled data.
-   Index labels are not necessarily integers or consecutive.
-   `.loc[]` is label-based; `.iloc[]` is position-based.
-   Series arithmetic aligns by index labels, not simply by position.
-   A Series can be created from lists, arrays, dictionaries, or other
    data.

## 2.2 Load real datasets & create DataFrames

``` python
df = pd.read_csv("data.csv")
json_df = pd.read_json("data.json")
excel_df = pd.read_excel("data.xlsx")  # requires a compatible Excel engine

df = pd.DataFrame({
    "symbol": ["AAA", "BBB", "CCC"],
    "price": [100, 200, 150],
    "volume": [1000, 2500, 1800],
})
```

Useful creation/import functions: - `pd.DataFrame(data)`,
`pd.Series(data)` - `pd.read_csv`, `pd.read_json`, `pd.read_excel`,
`pd.read_parquet` - `df.to_csv("out.csv", index=False)`,
`df.to_json(...)`, `df.to_parquet(...)`

## 2.3 Inspecting data & attributes

``` python
df.head()          # first rows
df.tail(3)
df.shape           # (rows, columns)
df.columns
df.index
df.dtypes
df.info()
df.describe()
df.sample(5)       # random sample; needs >= 5 rows unless replace=True
df.nunique()
df["symbol"].unique()
df["symbol"].value_counts()
```

-   `shape` is an attribute, so use `df.shape`, not `df.shape()`.
-   `info()` summarizes dtypes and non-null counts.
-   `describe()` summarizes numeric columns by default.
-   Use `df.memory_usage(deep=True)` for memory investigation.

## 2.4 Selecting columns, rows & filtering

``` python
df["price"]                  # Series
df[["symbol", "price"]]      # DataFrame
df.loc[0:2, ["symbol", "price"]]  # labels
df.iloc[0:2, 0:2]            # positions; stop excluded
df[df["price"] > 120]        # boolean filter
df[(df["price"] > 100) & (df["volume"] > 1500)]
df.query("price > 120 and volume > 1500")
```

-   Use `&`, `|`, `~` for pandas boolean conditions; wrap each condition
    in parentheses.
-   Do not use Python `and`/`or` between Series conditions.
-   `.loc` slices include the ending label; `.iloc` slices exclude the
    ending position.
-   `.at[label, column]` and `.iat[row_position, column_position]`
    access a single value.
-   Prefer `.loc[mask, "column"] = value` for explicit assignment.

## 2.5 Add, modify, sort & remove columns/rows

``` python
df["value"] = df["price"] * df["volume"]
df["expensive"] = df["price"] > 150
df = df.assign(double_price=df["price"] * 2)
df = df.sort_values("price", ascending=False)
df = df.drop(columns=["expensive"])
df = df.rename(columns={"price": "close"})
df = df.reset_index(drop=True)
```

-   Column assignment is often vectorized and clearer than looping row
    by row.
-   `sort_values()` sorts by column values; `sort_index()` sorts by
    index.
-   `drop()` returns a new object by default unless configured
    otherwise.
-   Avoid chained assignment such as `df[mask]["col"] = value`; use
    `df.loc[mask, "col"] = value`.

## 2.6 Missing values, duplicates & types

``` python
df.isna().sum()
df.dropna(subset=["price"])
df["price"] = df["price"].fillna(df["price"].median())
df.drop_duplicates()
df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["symbol"] = df["symbol"].astype("string")
```

-   `isna()`/`isnull()` detect missing values; `notna()` detects present
    values.
-   Choose between dropping and imputing missing data based on context.
-   `errors="coerce"` converts invalid values to missing values; inspect
    how many were created.
-   `astype()` changes dtype; dates should generally be parsed with
    `to_datetime`.
-   Be careful: missing-value sentinels and behavior can differ by
    dtype.

## 2.7 Grouping, aggregation, apply & functional operations

``` python
df.groupby("symbol")["price"].agg(["mean", "min", "max", "count"])
df.groupby("symbol", as_index=False).agg(
    avg_price=("price", "mean"),
    total_volume=("volume", "sum"),
)
df["price_rank"] = df["price"].rank(ascending=False)
df["price_change"] = df["price"].pct_change()
df["price"].map(lambda x: x * 1.05)
df.apply(lambda col: col.max() if col.dtype.kind in "if" else None)
```

-   Prefer built-in vectorized operations and `agg()` over `apply()`
    when practical.
-   `map()` is useful for Series element mapping; `apply()` is more
    general but can be slower.
-   `groupby()` = split → apply aggregation → combine.
-   `transform()` returns results aligned to original rows (e.g. group
    means per row).
-   `rank()`, `diff()`, `pct_change()`, `rolling()`, `expanding()` are
    useful for time series/features.

## 2.8 Merge, concatenate, pivot & cross-tab

``` python
merged = pd.merge(prices, companies, on="symbol", how="left")
combined = pd.concat([jan_df, feb_df], ignore_index=True)
pivot = df.pivot_table(index="symbol", values="price", aggfunc="mean")
table = pd.crosstab(df["symbol"], df["expensive"])
```

-   `merge()` joins on keys: `inner`, `left`, `right`, `outer`.
-   Validate join cardinality when important,
    e.g. `validate="many_to_one"`.
-   `concat()` stacks/combines objects along an axis.
-   `pivot_table()` summarizes values by categories.
-   `crosstab()` counts combinations of categories.
-   Check duplicate keys before joins; a many-to-many join can
    unexpectedly multiply rows.

## 2.9 Dates, rolling calculations & plotting

``` python
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")
df = df.set_index("date")
df["daily_return"] = df["close"].pct_change()
df["ma_7"] = df["close"].rolling(7).mean()
df["volatility_7"] = df["daily_return"].rolling(7).std()

df["close"].plot()
```

-   Sort time-series data before rolling calculations.
-   `rolling(window).mean()` computes moving averages; initial windows
    may be missing.
-   `.resample("D")`, `.resample("W")`, etc. require a datetime-like
    index.
-   pandas `.plot()` is a convenient Matplotlib-backed shortcut; use
    Matplotlib or seaborn for more control.

------------------------------------------------------------------------

# 3. Matplotlib --- Chart Control

## 3.1 Core mental model & first plot

``` python
import matplotlib.pyplot as plt

x = [1, 2, 3, 4]
y = [10, 15, 12, 20]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, y, marker="o", label="Price")
ax.set(title="Price over time", xlabel="Day", ylabel="Price")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()
```

-   **Figure** = whole canvas; **Axes** = individual plotting area.
-   Prefer the object-oriented style (`fig, ax = plt.subplots()`) for
    maintainable code.
-   `plt.show()` displays the figure in scripts; notebooks often display
    automatically.
-   Use `fig.savefig("chart.png", dpi=150, bbox_inches="tight")` to
    save.

## 3.2 Line plots

``` python
fig, ax = plt.subplots()
ax.plot(x, y, color="navy", linestyle="--", marker="o", linewidth=2, label="A")
ax.plot(x, [8, 11, 14, 18], label="B")
ax.set_xlabel("Time")
ax.set_ylabel("Value")
ax.set_title("Trend")
ax.legend()
ax.grid(alpha=0.25)
```

-   `plot(x, y)` shows a trend or ordered sequence.
-   Customize `color`, `linestyle`, `linewidth`, `marker`, `alpha`,
    `label`.
-   Use `ax.set_xlim()` / `ax.set_ylim()` for axis limits.
-   Use `ax.axhline()` / `ax.axvline()` for reference lines;
    `ax.annotate()` for callouts.

## 3.3 Scatter plots

``` python
fig, ax = plt.subplots()
ax.scatter(df["volume"], df["price"], s=40, alpha=0.7)
ax.set(xlabel="Volume", ylabel="Price", title="Price vs volume")
```

-   Scatter plot = relationship between two numeric variables.
-   `s` controls marker size; `c` can encode categories or numeric
    values; `alpha` handles overlap.
-   Association in a scatter plot does not establish causation.

## 3.4 Bar, horizontal, grouped & stacked bars

``` python
labels = ["A", "B", "C"]
a = [5, 7, 4]
b = [2, 3, 6]
xpos = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots()
ax.bar(xpos - width/2, a, width, label="Group A")
ax.bar(xpos + width/2, b, width, label="Group B")
ax.set_xticks(xpos, labels)
ax.legend()
```

``` python
fig, ax = plt.subplots()
ax.barh(labels, a, label="A")
ax.barh(labels, b, left=a, label="B")  # stacked
ax.legend()
```

-   `bar()` vertical; `barh()` horizontal.
-   Grouped bars use shifted positions; stacked bars use `bottom=`
    (vertical) or `left=` (horizontal).
-   Start bar charts at a meaningful baseline; truncating the baseline
    can mislead.

## 3.5 Histograms & distributions

``` python
fig, ax = plt.subplots()
ax.hist(df["return"].dropna(), bins=30, edgecolor="black", alpha=0.8)
ax.set(title="Return distribution", xlabel="Return", ylabel="Count")
```

-   Histogram shows numeric distribution; `bins` controls grouping.
-   `density=True` scales the histogram as a density rather than raw
    counts.
-   Use histogram for distribution shape; bar charts compare categories.

## 3.6 Pie charts, styles & subplots

``` python
fig, ax = plt.subplots()
ax.pie([45, 35, 20], labels=["A", "B", "C"], autopct="%1.1f%%",
       startangle=90)
ax.set_title("Share by category")
```

``` python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(x, y)
axes[0].set_title("Trend")
axes[1].bar(labels, a)
axes[1].set_title("Categories")
fig.tight_layout()
```

-   Pie charts are best for a small number of parts that sum to a
    meaningful whole; bars are often easier to compare.
-   Use `plt.style.use("...")` only with a known installed style;
    styling defaults can vary by version.
-   `tight_layout()` helps avoid overlapping labels.
-   Use `fig, axes = plt.subplots(rows, cols)` for multiple charts.
-   Save charts before closing the figure if using `plt.close(fig)` in
    batch jobs.

------------------------------------------------------------------------

# 4. Seaborn --- Statistical Visualization

## 4.1 Overview & relational plots

``` python
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
sns.scatterplot(data=df, x="volume", y="price", hue="symbol", size="market_cap")
plt.show()
```

-   Seaborn is built on Matplotlib and integrates naturally with pandas
    DataFrames.
-   `data=`, `x=`, `y=`, `hue=`, `style=`, `size=` are common
    parameters.
-   `hue` encodes groups by color; `style` by marker style; `size` by
    marker size.
-   Relational plots: `scatterplot()` for relationships; `lineplot()`
    for trends.
-   `relplot()` is a figure-level interface that can create facets.

## 4.2 Line plots, facets & multi-plots

``` python
sns.lineplot(data=df, x="date", y="close", hue="symbol")
sns.relplot(data=df, x="volume", y="price", hue="symbol",
            col="sector", kind="scatter")
```

-   `lineplot()` may aggregate repeated x-values and show uncertainty
    intervals by default; use `estimator=None` when you need raw
    observations connected.
-   `relplot()` supports `col=`, `row=`, and `kind="scatter"`/`"line"`
    to split charts into facets.
-   Faceting is useful for comparing groups without cluttering one
    chart.

## 4.3 Distribution plots: histplot, kdeplot, rugplot

``` python
sns.histplot(data=df, x="return", bins=30, kde=True)
sns.kdeplot(data=df, x="return", fill=True)
sns.rugplot(data=df, x="return")
```

-   `histplot()` shows binned counts/density; `kde=True` overlays a
    smooth density estimate.
-   `kdeplot()` estimates a smooth distribution; bandwidth affects
    smoothness.
-   `rugplot()` draws a tick for each observation.
-   KDE can mislead with tiny samples, discrete data, or unsuitable
    bandwidths.
-   Use `hue=` to compare groups; normalize carefully if comparing
    distributions.

## 4.4 Bivariate histograms, KDE & matrix plots

``` python
sns.histplot(data=df, x="volume", y="price", bins=25, cbar=True)
sns.kdeplot(data=df, x="volume", y="price", fill=True)
```

``` python
numeric = df.select_dtypes(include="number")
corr = numeric.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0)
sns.pairplot(df, vars=["price", "volume", "return"], hue="symbol")
```

-   Bivariate histograms/KDE show density across two numeric variables.
-   `heatmap()` visualizes a matrix; correlation matrices are a common
    use.
-   `annot=True` writes values in cells; `center=0` is useful for signed
    correlations.
-   `pairplot()` compares pairwise relationships; can become
    slow/cluttered on large datasets.
-   Correlation is not causation; strong correlations can be spurious or
    driven by common trends.

## 4.5 Categorical plots

``` python
sns.barplot(data=df, x="sector", y="return")       # estimate + uncertainty
sns.countplot(data=df, x="sector")                 # counts
sns.boxplot(data=df, x="sector", y="return")       # median/spread/outliers
sns.violinplot(data=df, x="sector", y="return")    # distribution shape
sns.stripplot(data=df, x="sector", y="return", alpha=0.5)
sns.boxenplot(data=df, x="sector", y="return")
```

-   `barplot()` usually estimates a statistic (mean by default) and can
    show uncertainty; it is not the same as raw count bars.
-   `countplot()` counts observations in each category.
-   `boxplot()` summarizes median, quartiles and potential outliers.
-   `violinplot()` shows a smoothed distribution.
-   `stripplot()` displays individual observations; combine with
    box/violin plots for context.
-   `catplot()` is the figure-level interface for categorical plots with
    facets.

## 4.6 Regression plots & multi-plots

``` python
sns.regplot(data=df, x="volume", y="price")
sns.lmplot(data=df, x="volume", y="price", hue="symbol", col="sector")
```

-   `regplot()` adds a fitted regression trend to a relationship plot.
-   `lmplot()` is a figure-level regression interface with
    grouping/faceting.
-   Regression lines show fitted association; they do not prove
    causation.
-   Avoid over-interpreting a straight line when relationships are
    nonlinear or dominated by outliers.

------------------------------------------------------------------------

# 5. Matplotlib vs Seaborn --- Which One?

  Task                                              Prefer
  ------------------------------------------------- ----------------------
  Fast statistical chart from a DataFrame           Seaborn
  Distribution, box plot, pair plot, heatmap        Seaborn
  Detailed annotations, custom axes, exact layout   Matplotlib
  Multiple axes and publication-style control       Matplotlib
  Start quickly, customize deeply later             Seaborn + Matplotlib
  Quick DataFrame plot                              pandas `.plot()`

**Shortcut:** Seaborn creates the statistical plot; Matplotlib often
finishes the formatting.

``` python
ax = sns.lineplot(data=df, x="date", y="close")
ax.set(title="Closing price", xlabel="Date", ylabel="Price ($)")
ax.figure.tight_layout()
plt.show()
```

------------------------------------------------------------------------

# 6. One Integrated Example --- Analyze & Plot a Dataset

``` python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.DataFrame({
    "date": pd.date_range("2026-01-01", periods=6),
    "symbol": ["AAA"] * 3 + ["BBB"] * 3,
    "close": [100, 103, 101, 50, 52, 55],
    "volume": [1000, 1200, 900, 1500, 1700, 1600],
})

df["return"] = df.groupby("symbol")["close"].pct_change()
summary = df.groupby("symbol").agg(
    avg_close=("close", "mean"),
    avg_volume=("volume", "mean"),
    return_volatility=("return", "std"),
)
print(summary)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.lineplot(data=df, x="date", y="close", hue="symbol", ax=axes[0])
sns.scatterplot(data=df, x="volume", y="close", hue="symbol", ax=axes[1])
axes[0].set_title("Close over time")
axes[1].set_title("Volume vs close")
fig.tight_layout()
plt.show()
```

**What each library did:** 1. pandas created the dataset, grouped rows,
and calculated returns. 2. NumPy is available for array math and numeric
operations (e.g. `np.nanmean(df["return"])`). 3. seaborn created
readable statistical charts. 4. Matplotlib arranged the charts and
controlled the final layout.

------------------------------------------------------------------------

# 7. Common Pitfalls --- Quick Scan

-   **NumPy:** shape mismatch, broadcasting mismatch, view vs copy, NaNs
    propagating through aggregates.
-   **pandas:** `.loc` vs `.iloc`, index alignment, chained assignment,
    duplicate keys during merge, unparsed dates, missing values.
-   **Matplotlib:** mixing `plt.*` and axes methods without clarity,
    forgotten labels/legend, overlapping layout, not saving the intended
    figure.
-   **Seaborn:** confusing `barplot` estimates with `countplot` counts,
    lineplot aggregation, KDE on tiny samples, slow pair plots on large
    data.
-   **All charts:** choose a chart based on the question, label
    units/time range, check missing/outlier data, avoid implying
    causation from correlation.
-   **Investment data:** identify currency, timezone, adjusted vs
    unadjusted prices, missing trading days, and whether data is real,
    delayed, or simulated.

------------------------------------------------------------------------

# 8. High-Value Function Cheat Sheet

  -----------------------------------------------------------------------
  Need                                Function
  ----------------------------------- -----------------------------------
  Create numerical array              `np.array`, `np.arange`,
                                      `np.linspace`

  Shape / transpose                   `.shape`, `.reshape()`, `.T`

  Vector math                         `np.where`, `np.clip`, `np.diff`,
                                      `np.cumsum`

  Stats                               `np.mean`, `np.nanmean`, `np.std`,
                                      `np.percentile`

  Load tabular data                   `pd.read_csv`, `pd.read_json`,
                                      `pd.read_excel`

  Inspect DataFrame                   `.head()`, `.info()`,
                                      `.describe()`, `.shape`

  Select rows/columns                 `.loc[]`, `.iloc[]`, `.query()`

  Clean data                          `.isna()`, `.fillna()`,
                                      `.dropna()`, `.drop_duplicates()`

  Summarize groups                    `.groupby().agg()`

  Join datasets                       `pd.merge`, `pd.concat`

  Time-series features                `.pct_change()`, `.diff()`,
                                      `.rolling()`, `.resample()`

  Basic plot                          `ax.plot`, `ax.scatter`, `ax.bar`,
                                      `ax.hist`

  Statistical plot                    `sns.scatterplot`, `sns.lineplot`,
                                      `sns.histplot`

  Relationship matrix                 `sns.heatmap`, `sns.pairplot`

  Categorical comparison              `sns.boxplot`, `sns.violinplot`,
                                      `sns.countplot`
  -----------------------------------------------------------------------

> **Final memory hook:** NumPy = numeric arrays. pandas = labeled data.
> Matplotlib = chart control. Seaborn = statistical visualization. Load
> → clean → transform → summarize → visualize → validate conclusions.
