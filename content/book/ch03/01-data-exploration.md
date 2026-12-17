# Data Exploration

*Exploration · Profiling · Distributions · Relationships*

## Idea
Before you build any model, look hard at the data. Summary numbers can hide big problems; plots, checks and questions find them early.

## Picture
```mermaid
flowchart LR
  A["Raw dataset"] --> B["30-second scan<br/>shape, dtypes, sample"]
  B --> C["Data types and<br/>file formats"]
  C --> D["Summary statistics<br/>describe()"]
  D --> E["Distributions<br/>skew, peaks, spikes"]
  E --> F["Missing data<br/>MCAR, MAR, MNAR"]
  F --> G["Relationships<br/>Pearson, Spearman, Simpson"]
  G --> H["Target check<br/>imbalance, leakage"]
  H --> I["Integrity checks<br/>duplicates, assertions"]
  I --> J["Automated profiling<br/>and drift diffing"]
```

Rush past `.head()`, get punished later: sentinel values posing as real data, feature secretly encoding target. **Exploratory Data Analysis** (EDA) means systematic dataset check before anything else. Most underrated skill in applied machine learning.

## Why Exploration Matters — The Anscombe Warning

Story changed how I think about data. In 1973, statistician Francis Anscombe built four tiny datasets — eleven points each. All four had same mean for x and y. Same variance. Same correlation coefficient (0.816). Same regression line. By summary statistics, identical twins.

Then: plot.

One showed clean linear relationship. One showed perfect curve. One showed perfect line with single outlier yanking regression away. One had x-values stacked at same point except one lonely outlier making fake trend. Four datasets. Same numbers. Completely different stories. This is **Anscombe's Quartet**. Reason EDA exists.

In 2017, Autodesk researchers pushed idea further with **Datasaurus Dozen** — thirteen datasets with nearly identical summary statistics that, when plotted, form dinosaur, star, X, other shapes. Same mean, same standard deviation, same correlation. Dinosaur.

First time I saw Datasaurus, belief weak. Downloaded data. Computed stats myself. They matched. That discomfort made me take exploration seriously. If summary statistics can hide dinosaur, what hide in production dataset?

Think of EDA like medical checkup before surgery. Surgeon no skip blood work because patient "looks fine." Blood work finds invisible problems — elevated markers, deficiencies, conditions that make procedure dangerous. Model is surgery. Data is patient. Checkup not optional.

## The Thirty-Second Scan

Every exploration starts same way. Open data. Run vitals check — size, types, how much data actually present. Takes thirty seconds. Saves hours.

Imagine small e-commerce dataset. Eight customers, six columns: `user_id`, `age`, `city`, `purchase_amount`, `signup_date`, and `churned`. Real dataset may have hundreds of thousands of rows and dozens of columns. Workflow stays same — scale it, no skip.

```python
import pandas as pd
import numpy as np

df = pd.read_csv("customers.csv")

print(df.shape)            # (8, 6) — rows, columns
print(df.dtypes)           # the single most revealing line
df.info()                  # non-null counts + dtypes + memory usage
print(df.sample(3))        # random rows, not head() — head hides patterns
```

`dtypes` output hides most surprises. `purchase_amount` as `object` instead of `float64` means non-numeric junk slipped in — dollar sign, comma separator, string "N/A" instead of null. `churned` as `float64` instead of `bool` or `int` usually means NaN values, because pandas upcasts integer columns to float when nulls exist.

Use `sample()`, not `head()`. Ordered data at top fools you. Random sampling shows actual data.

Thirty-second scan gives problem size and whether types deserve trust. Limitation obvious: tells nothing about what lives *inside* columns.

## Data Types That Change Modeling Decisions

Structured-versus-unstructured matters, but practice bites elsewhere. Subtle type differences inside structured data matter more — they decide encoding and model choice.

**Continuous** features take any value in range. Age, temperature, revenue. Linear regression expects continuous targets. Feed discrete counts, get predictions like 3.7 purchases — maybe fine, maybe nonsense, depends on problem.

**Discrete** features move in countable steps. Number of items purchased, number of clicks. Poisson regression and negative binomial models fit these. Treat counts as continuous, works until counts pile near zero. Then breaks.

**Nominal categorical** features have no natural order. City names, product categories, color codes. One-hot encode these. If you label-encode "red=1, blue=2, green=3," model learns fake number line: green three times red, blue in middle. Number line invented. Model still learns garbage.

**Ordinal categorical** features have ranking but unknown spacing. Education level (high school, bachelor's, master's, PhD) has clear order. But gap between high school and bachelor's ≠ gap between master's and PhD. Encoding as 1, 2, 3, 4 assumes equal spacing. Sometimes okay. Often not. Target encoding or treating as nominal safer until spacing proves meaningful.

**Temporal** features are ordered. Order sacred. Shuffle time-series rows, kill signal. Never random-split time data — split by time. Model no peek into future in production, so no peek during training.

Type-level thinking tells you encoding. It does not tell you if feature helps. Next step: distributions.

## File Formats — Parquet or Regret

Before deeper exploration, practical detour. Data format changes exploration speed and whether types survive trip from storage to memory.

CSV is familiar and painful. No type information — everything starts as string until reader guesses. No compression. Reads every column even if you need two. A 10 GB CSV takes minutes to load, eats 10+ GB memory, silently turns zip code "02134" into integer 2134.

**Parquet** is columnar format that fixes this. Stores type metadata, so "02134" stays string. Compresses data (10 GB CSV becomes 1-2 GB). Supports **column pruning** — read only asked-for columns — and **predicate pushdown** — filter rows in storage before Python memory sees them. Switching CSV → Parquet is highest-impact, lowest-effort upgrade most teams can make.

```python
# The swap that changes your life
df.to_parquet("data.parquet", engine="pyarrow")
df = pd.read_parquet("data.parquet", columns=["age", "churned"])  # reads ONLY those two columns
```

Quick reference for other formats:

| **Format** | **Reach For It When** | **Walk Away When** |
|---|---|---|
| **CSV** | Sharing with non-technical humans, quick one-off exploration | Anything in a pipeline — slow, typeless, uncompressed |
| **Parquet** | Default for ML data — columnar, compressed, type-safe | You need a file a human can open in Notepad |
| **Feather / Arrow IPC** | Intermediate pipeline files where read speed matters more than compression | Long-term storage or cross-system interchange |
| **HDF5** | Large numerical arrays, scientific computing, model weight checkpoints | Tabular data — Parquet is better in every way |
| **JSON / JSONL** | API responses, nested semi-structured data, config files | Large tabular datasets — verbose and slow |

For truly large datasets — tens of gigabytes or more — consider Polars or Dask instead of Pandas. Pandas is single-threaded and in-memory. Good default until data outgrows it. Same medical checkup rule: no use same equipment for 50 kg patient and 500 kg patient.

```python
# Force types on load — prevents silent type coercion
df = pd.read_csv("data.csv", dtype={"zip_code": str, "quantity": "Int32"})

# Category dtype for low-cardinality strings — up to 90% memory savings
df["city"] = df["city"].astype("category")

# SQL — always push the WHERE clause to the database
from sqlalchemy import create_engine
engine = create_engine("sqlite:///shop.db")
df = pd.read_sql("SELECT user_id, revenue FROM orders WHERE revenue > 0", engine)
```

## Summary Statistics — And Why They Lie

Now inspect inside columns. Instinct says run `describe()` and move on. After Anscombe warning, you know danger. But `describe()` still helps — if you know what to inspect and where it lies.

```python
print(df.describe())                  # count, mean, std, min, 25%, 50%, 75%, max
print(df.describe(include="all"))     # adds categorical columns: unique, top, freq
```

Back to e-commerce customers. `describe()` for `purchase_amount` shows mean $142 and median (50th percentile) $87. Gap — $142 vs $87 — is first clue. Mean far above median means right-skewed distribution. Few high spenders pull average up while most spend modestly. Use mean as "typical" customer, you overestimate most customers and underestimate whales.

Hunt for these in every `describe()` output:

**Min and max** give sanity check. Negative ages? Zero prices where free items do not exist? `signup_date` in 2097? These mean data entry errors, sentinel values, or upstream pipeline bugs. Every impossible value starts conversation with whoever generated data.

**Standard deviation relative to mean** shows spread. Feature with near-zero std is nearly constant — almost no predictive information. Feature where std exceeds mean usually has extreme outliers or heavy-tailed distribution.

**Count** should equal row count. If not, column has missing data. How much missing, and why? Next topic.

Summary statistics gave signal. They hid shape, clusters, outliers. To see those, inspect distributions directly.

## Distributions — Reading the Shape of Your Data

Distribution answers question: if I pick random value from column, what likely appears? Histograms do this work. Each bar is range ("bin"). Height shows how many values land there.

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Histograms for every numeric column — the fastest first pass
df.select_dtypes(include=[np.number]).hist(bins=50, figsize=(14, 10))
plt.tight_layout()
plt.show()
```

When you stare at histogram, hunt four things.

**Skewness** — long tail in one direction. Income data is usually right-skewed: most people earn in range, few earn far more. **Skewness** quantifies asymmetry. Positive means right tail. Negative means left tail. Near zero means roughly symmetric. When skewness is large (say, above 1), log transforms often pull tail back toward center, making feature friendlier for models that assume normality.

**Multimodality** — multiple peaks. Histogram of `purchase_amount` with two humps may mean two customer segments mixed together: casual browsers making small purchases and power users making large ones. Multimodality signals possible segmentation — explicit (separate models per segment) or implicit (add segment feature).

**Hard boundaries** — values capped at suspicious round number. If every house costs at most $500,000 exactly, data got clipped. Real distribution continues past boundary, and model never learns beyond it. This is **censoring**. Needs specialized handling.

**Spikes** — unexpected pileup at one value. If 40% of customers have `purchase_amount` exactly zero, spike is not random quirk — likely sentinel value ("no purchase" encoded as 0 instead of null) or real subgroup (signed up, never bought). Either way, modeling it as "regular number that happens to be zero" is mistake. Separate it.

Companion number to skewness: **kurtosis**. Measures tail heaviness, not asymmetry. High kurtosis means more extreme outliers than normal distribution predicts. My intuition still growing on when kurtosis is action vs curiosity, but practical rule stands: if kurtosis > 7, outliers likely dominate squared-error metrics. Consider robust scaling or Winsorization.

```python
# Skewness and kurtosis for all numeric columns
print(df.select_dtypes(include=[np.number]).skew())
print(df.select_dtypes(include=[np.number]).kurtosis())
```

For categorical features, histogram equivalent is value count:

```python
print(df["city"].value_counts())
print(df["city"].value_counts(normalize=True))  # proportions
```

Category holding 95% of data gives almost no signal — nearly constant. Column with as many unique values as rows is ID column wearing feature mask. Categories appearing in less than 1-2% of rows should usually go into "Other" to avoid overfitting on rare groups model barely sees.

Distributions showed individual columns. Limitation: no column relationships. Before that, one topic still waiting.

## Missing Data — The Three Mechanisms

Every production dataset has missing values. Question is not whether data is missing — question is *why*. "Why" controls handling.

Three missingness mechanisms, formalized by Rubin and Little. Walk through each with e-commerce dataset.

**Missing Completely At Random (MCAR)** means missingness probability depends on nothing — observed or unobserved. Example: server crash randomly drops 3% of `purchase_amount` values. Pure accident. Check MCAR roughly by comparing other-column distributions for rows where `purchase_amount` is present vs missing. If they match, MCAR is plausible. Under MCAR, even simple imputation (mean, median) is unbiased — you lose statistical power, but avoid systematic error.

**Missing At Random (MAR)** is trickier. Missingness depends on *observed* variables, not missing value itself. Example: younger customers are less likely to fill `age` — but within each age group, missingness is random. Detect MAR with quick logistic regression: build binary indicator (1 = missing, 0 = observed) for suspect column, then model it from other features. If other features predict missingness, you are likely in MAR territory. Fix: model-based imputation (KNN, iterative imputation) using observed relationships.

**Missing Not At Random (MNAR)** is hardest. Missingness probability depends on missing value itself. High-income customers hide income. Severely ill patients leave clinical trials. Data is missing *because* of what value would have been. You usually cannot detect MNAR from data alone — need domain knowledge. No standard imputation fully fixes it, because needed information is… missing values. I still trip over MAR vs MNAR in practice. Honest move in ambiguous cases: document assumption, use best available imputation, test whether conclusions change under different assumptions. That is **sensitivity analysis**. Experienced practitioners do this when certainty is unavailable.

```python
# Step 1: How much is missing?
print(df.isnull().sum().sort_values(ascending=False))
print(f"\n% missing:\n{(df.isnull().mean() * 100).sort_values(ascending=False)}")

# Step 2: Visualize missingness patterns
import missingno as msno
msno.matrix(df, figsize=(10, 4), fontsize=8)
# Columns that go missing TOGETHER suggest correlated missingness — investigate

# Step 3: Test whether missingness is related to other columns
from sklearn.linear_model import LogisticRegression
subset = df[["age", "purchase_amount", "churned"]].dropna(subset=["purchase_amount", "churned"])
missing_indicator = subset["age"].isnull().astype(int)
other_features = subset[["purchase_amount", "churned"]]
lr = LogisticRegression().fit(other_features, missing_indicator)
print(f"Missingness prediction accuracy: {lr.score(other_features, missing_indicator):.2f}")
# High accuracy → missingness is NOT random (likely MAR or MNAR)
```

Medical checkup analogy fits here too. Missing lab result differs from patient refusing test. First is clerical error (MCAR). Second may be because patient already knows result is bad (MNAR). Treatment plan — imputation strategy — depends on that difference.

## Relationships and the Correlation Trap

We looked at columns alone. Real EDA power comes from column interactions. Standard tool is correlation matrix — also one of most deceptive tools in practice.

**Pearson correlation** measures strength of *linear* relationship between two variables. Range: -1 (perfect negative linear) to +1 (perfect positive linear), with 0 meaning no linear relationship. Critical word: "linear." Two variables can be perfectly related — say, y = x² — and still show Pearson correlation near zero. Relationship is obvious in scatter plot. Pearson misses it because it only looks for straight lines.

**Spearman correlation** fixes monotonic relationships. It ignores linearity. It only asks whether one variable tends to rise or fall as other rises. If relationship is curved but still one-directional, Spearman catches what Pearson misses. Use Spearman as default unless you specifically need Pearson.

```python
# Both correlation methods side by side
pearson_corr = df.select_dtypes(include=[np.number]).corr(method="pearson")
spearman_corr = df.select_dtypes(include=[np.number]).corr(method="spearman")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(pearson_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[0])
axes[0].set_title("Pearson (linear only)")
sns.heatmap(spearman_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1])
axes[1].set_title("Spearman (monotonic)")
plt.tight_layout()
plt.show()
```

Now trap. Correlation does not imply causation — everyone knows phrase. Fewer know how correlation actively misleads.

**Simpson's Paradox** is most unsettling. Trend seen in several subgroups can *reverse* when groups combine. Classic example: UC Berkeley faced gender-bias lawsuit because overall admission rate was higher for men. Researchers broke data down by department and found women were admitted at higher rate in most departments. Overall trend reversed because women applied more often to more competitive departments. Aggregated correlation said opposite of truth.

First time I saw Simpson's Paradox in my own data, I spent hour assuming aggregation code had bug. No bug. Data was doing what data does when confounding variable hides in background.

**Spurious correlation** is other hazard. Ice cream sales and drowning deaths correlate — not because ice cream causes drowning, but because summer heat drives both. In high-dimensional datasets (many features), spurious correlations are *guaranteed*. With 100 random features, some pairs will hit correlations of 0.3+ by pure chance. More features, more ghosts in correlation matrix.

For categorical features, Pearson and Spearman do not apply. Use **Cramér's V** — association measure for categorical-categorical pairs based on chi-squared statistic, normalized between 0 and 1.

Defense: never trust correlation number alone. Always make scatter plot. Always check subgroups. Always ask if third variable could explain relationship.

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter plot — the correlation matrix can't show you clusters or outliers
axes[0].scatter(df["age"], df["purchase_amount"], alpha=0.4, s=15)
axes[0].set(xlabel="Age", ylabel="Purchase Amount", title="Age vs Spending")

# Boxplot — how does a numeric variable differ across groups?
sns.boxplot(x="city", y="purchase_amount", data=df, ax=axes[1])
axes[1].tick_params(axis="x", rotation=45)
plt.tight_layout()
plt.show()

# Grouped statistics — sometimes more informative than any plot
print(df.groupby("city")["purchase_amount"].agg(["mean", "median", "std", "count"]))
```

If box plots look identical across groups, categorical feature probably adds little for predicting numeric variable. If they differ sharply, you found feature worth deeper investigation.

## The Target Variable — Leakage, Imbalance, and the "Too Good" Model

Target variable needs separate inspection. Two problems live here. Both can quietly wreck whole project.

**Class imbalance** hits classification tasks. If 98% of dataset is one class, model predicting majority class every time gets 98% accuracy. Learned nothing. Useless. Check class distribution before building anything.

```python
# Classification — check the balance
print(df["churned"].value_counts(normalize=True))
# 0.95 / 0.05 split means you need stratified splitting, weighted losses,
# and metrics that care about the minority class (precision, recall, F1, PR-AUC)

# Regression — check the shape
print(f"Target skewness: {df['purchase_amount'].skew():.2f}")
# Skew > 1: seriously consider log1p transform to normalize the target
```

**Target leakage** is more dangerous because it hides behind great metrics. I once spent week debugging churn model with AUC 0.99. Every metric looked amazing. Problem: one feature — "days since last login" — was computed from data *after* churn event. Model was not predicting churn. Model was reading answer key.

Leakage red flags: one feature with extreme importance, AUC suspiciously high for domain (real-world prediction problems rarely exceed 0.95), or feature definition that only makes sense if outcome is already known. Remedy sounds simple and is hard in practice: trace lineage of every feature and ask, "would this value exist at prediction time in production?"

Brute-force detection works surprisingly well: shuffle target column randomly and retrain. If model still performs well on shuffled target, leakage exists — features know target position in dataset, not target value.

## Data Quality and Integrity

By now you profiled types, distributions, missing values, correlations, target. Final layer is integrity — domain checks no automated tool can do for you because they require knowledge of what data should represent.

```python
# Exact duplicates — surprisingly common in production
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate user_ids: {df['user_id'].duplicated().sum()}")

# Domain assertions
assert (df["age"] >= 0).all(), "Negative ages found"
assert (df["age"] <= 120).all(), "Unrealistic ages found"
assert df["purchase_amount"].between(0, 1e6).all(), "Purchases outside sane range"

# String inconsistencies — the silent killer
print(df["city"].nunique(), "unique cities")
print(df["city"].str.strip().str.lower().nunique(), "after normalization")
# "New York" vs "new york" vs " New York " — three entries, one city
```

In production systems, put these checks in code, not notebooks. Tools like **Great Expectations** and **Pandera** let you define expectations as schemas — "column never null, always positive, at most 50 unique values" — then validate every incoming batch automatically. When check fails, pipeline stops before bad data reaches model. This is difference between doctor performing medical checkup (manual EDA) and monitoring system that beeps when vitals go bad (automated validation). Need both.

## Automated Profiling in Production

Everything so far — shape, types, distributions, correlations, missing patterns — can come from one function call. Useful fact. Caveat matters.

```python
# ydata-profiling — the most comprehensive automated report
from ydata_profiling import ProfileReport
report = ProfileReport(df, title="Customer EDA", explorative=True)
report.to_file("customer_report.html")

# sweetviz — best for comparing train vs test distributions
import sweetviz as sv
sv.compare([train, "Train"], [test, "Test"]).show_html("comparison.html")

# whylogs — lightweight profiling designed for production pipelines
import whylogs as why
result = why.log(df)
result.writer("local").write()  # generates a statistical profile you can diff over time
```

Honest tradeoff: automated tools show everything, but cannot tell what matters for *your* problem. They generate hundreds of plots and statistics with no priority. They also struggle past about one million rows. Use them to get oriented on new dataset. Then dig manually into specifics that drive modeling decisions.

In production pipeline, real power of profiling tools is not one-time report. Real power is running them on every data refresh and **diffing** profiles over time. If feature mean shifts 20% between last week and this week, that is **data drift** — common reason deployed model performance degrades. Tools like **EvidentlyAI** and **whylogs** exist for this: continuous monitoring that catches drift before users notice.

## Recall
1. What do Anscombe's Quartet and the Datasaurus Dozen teach about summary statistics?
2. Why use `sample()` and not `head()` in the first scan?
3. In `describe()`, purchase_amount has mean $142 and median $87. What does that tell you?
4. How do MCAR, MAR and MNAR differ?
5. Why can Pearson correlation be near zero for y = x², and what is the safer default?
6. Give a quick brute-force test for target leakage.

<details><summary>Answers</summary>

1. Datasets with the same mean, variance, correlation and regression line can look completely different when plotted. Summary statistics can hide the real story, so always plot.
2. Ordered data at the top fools you; random sampling shows the actual data.
3. Mean far above median means a right-skewed distribution: a few high spenders pull the average up, so the mean is not the typical customer.
4. MCAR: missingness depends on nothing. MAR: it depends on other observed variables. MNAR: it depends on the missing value itself, and usually needs domain knowledge to detect.
5. Pearson only measures linear relationships. Spearman catches monotonic relationships and is the suggested default.
6. Shuffle the target column randomly and retrain. If the model still performs well on the shuffled target, leakage exists.

</details>

## Related on BackpropBytes
- [The DataFrame model](../learn/30-the-dataframe-model.html)
- [Missing data](../learn/32-missing-data.html)
- [Plotting: matplotlib → seaborn → plotly](../learn/35-plotting-matplotlib-seaborn-plotly.html)
- [153 — Missing Data — The Kind That Looks Like Data](../topics/153-missing-data-the-kind-that-looks-like-data.html)
- [171 — Seaborn — Statistical Visualization Without the Suffering](../topics/171-seaborn-statistical-visualization-without-the-suffering.html)
- [155 — Categorical, string columns, memory profiling](../topics/155-categorical-string-columns-memory-profiling.html)
