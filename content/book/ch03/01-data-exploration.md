# Data Exploration

*Exploration · Profiling · Distributions · Relationships*

## Idea
Before you build any model, look hard at the data. Summary numbers can hide big problems; plots, checks and questions find them early.

## Picture
```mermaid
flowchart LR
    accTitle: Data Exploration
    accDescr: Flowchart: Raw dataset; 30-second scan shape, dtypes, sample; Data types and file formats; Summary statistics describe(); Distributions skew, peaks, spikes; Missing data MCAR, ...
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

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="Four small scatter plots of Anscombe's Quartet: a noisy line, a smooth curve, a line with one outlier, and stacked points with one far point. All share the same summary numbers and fit line."><title>Four small scatter plots of Anscombe's Quartet: a noisy line, a smooth curve, a line with one outlier, and stacked points with one far point. All share the same summary numbers and fit line.</title><desc>Four datasets, one set of summary numbers: only the plot shows the real shape.</desc>
<text class="h" x="240" y="22" text-anchor="middle">Same mean, variance, r = 0.816</text>
<text class="s m" x="240" y="42" text-anchor="middle">and same fit line y = 3 + 0.5x</text>
<rect class="bx" x="30" y="60" width="190" height="120" rx="4"/>
<line class="ln dash" x1="40" y1="157.6" x2="213.25" y2="78.4"/>
<circle class="fa" cx="113.5" cy="123.6" r="3.2"/>
<circle class="fa" cx="92.5" cy="134.1" r="3.2"/>
<circle class="fa" cx="145" cy="128" r="3.2"/>
<circle class="fa" cx="103" cy="116.2" r="3.2"/>
<circle class="fa" cx="124" cy="120.8" r="3.2"/>
<circle class="fa" cx="155.5" cy="105.2" r="3.2"/>
<circle class="fa" cx="71.5" cy="131.3" r="3.2"/>
<circle class="fa" cx="50.5" cy="159.9" r="3.2"/>
<circle class="fa" cx="134.5" cy="96.7" r="3.2"/>
<circle class="fa" cx="82" cy="154.5" r="3.2"/>
<circle class="fa" cx="61" cy="146.3" r="3.2"/>
<text class="h" x="38" y="78">I</text>
<text class="s m" x="125" y="198" text-anchor="middle">noisy line</text>
<rect class="bx" x="260" y="60" width="190" height="120" rx="4"/>
<line class="ln dash" x1="270" y1="157.6" x2="443.25" y2="78.4"/>
<circle class="fa" cx="343.5" cy="113.1" r="3.2"/>
<circle class="fa" cx="322.5" cy="122.7" r="3.2"/>
<circle class="fa" cx="375" cy="116.9" r="3.2"/>
<circle class="fa" cx="333" cy="116.6" r="3.2"/>
<circle class="fa" cx="354" cy="111.9" r="3.2"/>
<circle class="fa" cx="385.5" cy="123" r="3.2"/>
<circle class="fa" cx="301.5" cy="142" r="3.2"/>
<circle class="fa" cx="280.5" cy="171" r="3.2"/>
<circle class="fa" cx="364.5" cy="113.2" r="3.2"/>
<circle class="fa" cx="312" cy="131.1" r="3.2"/>
<circle class="fa" cx="291" cy="155.3" r="3.2"/>
<text class="h" x="268" y="78">II</text>
<text class="s m" x="355" y="198" text-anchor="middle">smooth curve</text>
<rect class="bx" x="30" y="220" width="190" height="120" rx="4"/>
<line class="ln dash" x1="40" y1="317.6" x2="213.25" y2="238.4"/>
<circle class="fa" cx="113.5" cy="289.2" r="3.2"/>
<circle class="fa" cx="92.5" cy="295.8" r="3.2"/>
<circle class="fa" cx="145" cy="238.5" r="3.2"/>
<circle class="fa" cx="103" cy="292.5" r="3.2"/>
<circle class="fa" cx="124" cy="285.8" r="3.2"/>
<circle class="fa" cx="155.5" cy="275.9" r="3.2"/>
<circle class="fa" cx="71.5" cy="302.4" r="3.2"/>
<circle class="fa" cx="50.5" cy="309.1" r="3.2"/>
<circle class="fa" cx="134.5" cy="282.6" r="3.2"/>
<circle class="fa" cx="82" cy="299.2" r="3.2"/>
<circle class="fa" cx="61" cy="305.8" r="3.2"/>
<text class="h" x="38" y="238">III</text>
<text class="s m" x="125" y="358" text-anchor="middle">line + 1 outlier</text>
<rect class="bx" x="260" y="220" width="190" height="120" rx="4"/>
<line class="ln dash" x1="270" y1="317.6" x2="443.25" y2="238.4"/>
<circle class="fa" cx="322.5" cy="297.6" r="3.2"/>
<circle class="fa" cx="322.5" cy="305.5" r="3.2"/>
<circle class="fa" cx="322.5" cy="286.8" r="3.2"/>
<circle class="fa" cx="322.5" cy="275.9" r="3.2"/>
<circle class="fa" cx="322.5" cy="279.5" r="3.2"/>
<circle class="fa" cx="322.5" cy="293.2" r="3.2"/>
<circle class="fa" cx="322.5" cy="310.4" r="3.2"/>
<circle class="fa" cx="438" cy="240.8" r="3.2"/>
<circle class="fa" cx="322.5" cy="307.4" r="3.2"/>
<circle class="fa" cx="322.5" cy="284.9" r="3.2"/>
<circle class="fa" cx="322.5" cy="294.7" r="3.2"/>
<text class="h" x="268" y="238">IV</text>
<text class="s m" x="355" y="358" text-anchor="middle">1 far point</text>
</svg>
<figcaption>Four datasets, one set of summary numbers: only the plot shows the real shape.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="CSV stores each row as text with all columns mixed, so every read scans everything. Parquet stores each column together with its type, so a read can take only the age and churned columns."><title>CSV stores each row as text with all columns mixed, so every read scans everything. Parquet stores each column together with its type, so a read can take only the age and churned columns.</title><desc>Parquet keeps each column together, so you read only the columns you ask for, with types intact.</desc>
<text class="h" x="16" y="24">CSV: row by row</text>
<text class="h" x="256" y="24">Parquet: by column</text>
<rect class="bxw" x="16" y="44" width="208" height="26" rx="3"/>
<text class="mono s" x="24" y="62">1,34,Pune,87.50,…</text>
<rect class="bxw" x="16" y="76" width="208" height="26" rx="3"/>
<text class="mono s" x="24" y="94">2,27,Delhi,12.00,…</text>
<rect class="bxw" x="16" y="108" width="208" height="26" rx="3"/>
<text class="mono s" x="24" y="126">3,51,Agra,410.0,…</text>
<rect class="bxw" x="16" y="140" width="208" height="26" rx="3"/>
<text class="mono s" x="24" y="158">4,,Pune,N/A,…</text>
<text class="s wa" x="16" y="186">reads every column</text>
<text class="s wa" x="16" y="204">no types: guessed on load</text>
<text class="s wa" x="16" y="222">"02134" becomes 2134</text>
<rect class="bx" x="256" y="44" width="208" height="26" rx="3"/>
<text class="s m" x="264" y="62">user_id</text>
<text class="mono s" x="332" y="62">1 2 3 4 …</text>
<rect class="bxa" x="256" y="76" width="208" height="26" rx="3"/>
<text class="s ac" x="264" y="94">age</text>
<text class="mono s" x="332" y="94">34 27 51 NaN …</text>
<rect class="bx" x="256" y="108" width="208" height="26" rx="3"/>
<text class="s m" x="264" y="126">city</text>
<text class="mono s" x="332" y="126">Pune Delhi Agra …</text>
<rect class="bx" x="256" y="140" width="208" height="26" rx="3"/>
<text class="s m" x="264" y="158">amount</text>
<text class="mono s" x="332" y="158">87.5 12.0 410 …</text>
<rect class="bxa" x="256" y="172" width="208" height="26" rx="3"/>
<text class="s ac" x="264" y="190">churned</text>
<text class="mono s" x="332" y="190">0 1 0 1 …</text>
<text class="mono s ac" x="256" y="218">columns=["age","churned"]</text>
<text class="s ac" x="256" y="236">reads only these two</text>
<text class="s ok" x="256" y="254">types kept, compressed</text>
<line class="gr" x1="240" y1="10" x2="240" y2="260"/>
<text class="l wa" x="16" y="286">10 GB CSV</text>
<text class="l ok" x="256" y="286">≈ 1-2 GB Parquet</text>
</svg>
<figcaption>Parquet keeps each column together, so you read only the columns you ask for, with types intact.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A right-skewed curve of purchase amounts. The peak sits on the left, the median is at 87 dollars, and the long right tail drags the mean to 142 dollars."><title>A right-skewed curve of purchase amounts. The peak sits on the left, the median is at 87 dollars, and the long right tail drags the mean to 142 dollars.</title><desc>In a right-skewed column the long tail pulls the mean past the median, away from the typical customer.</desc>
<line class="ln" x1="40" y1="170" x2="460" y2="170"/>
<line class="ln" x1="40" y1="170" x2="40" y2="30"/>
<path class="la" d="M40.5,170.0 L42.5,165.5 L44.5,152.5 L46.5,135.6 L48.5,118.4 L50.5,102.6 L52.5,88.8 L54.5,77.1 L56.5,67.5 L58.5,59.7 L60.5,53.6 L62.5,48.9 L64.5,45.3 L66.5,42.8 L68.5,41.2 L70.5,40.3 L72.5,40.0 L74.5,40.2 L76.5,40.8 L78.5,41.8 L80.5,43.0 L82.5,44.5 L84.5,46.2 L86.5,48.0 L88.5,50.0 L90.5,52.0 L92.5,54.1 L94.5,56.3 L96.5,58.5 L98.5,60.7 L100.5,62.9 L102.5,65.2 L104.5,67.4 L106.5,69.6 L108.5,71.8 L110.5,73.9 L112.5,76.0 L114.5,78.1 L116.5,80.2 L118.5,82.2 L120.5,84.2 L122.5,86.1 L124.5,88.0 L126.5,89.9 L128.5,91.7 L130.5,93.5 L132.5,95.2 L134.5,96.9 L136.5,98.6 L138.5,100.2 L140.5,101.8 L142.5,103.3 L144.5,104.8 L146.5,106.3 L148.5,107.7 L150.5,109.1 L152.5,110.5 L154.5,111.8 L156.5,113.1 L158.5,114.3 L160.5,115.5 L162.5,116.7 L164.5,117.9 L166.5,119.0 L168.5,120.1 L170.5,121.2 L172.5,122.2 L174.5,123.2 L176.5,124.2 L178.5,125.2 L180.5,126.1 L182.5,127.1 L184.5,128.0 L186.5,128.8 L188.5,129.7 L190.5,130.5 L192.5,131.3 L194.5,132.1 L196.5,132.9 L198.5,133.6 L200.5,134.3 L202.5,135.1 L204.5,135.8 L206.5,136.4 L208.5,137.1 L210.5,137.7 L212.5,138.4 L214.5,139.0 L216.5,139.6 L218.5,140.2 L220.5,140.7 L222.5,141.3 L224.5,141.9 L226.5,142.4 L228.5,142.9 L230.5,143.4 L232.5,143.9 L234.5,144.4 L236.5,144.9 L238.5,145.3 L240.5,145.8 L242.5,146.2 L244.5,146.7 L246.5,147.1 L248.5,147.5 L250.5,147.9 L252.5,148.3 L254.5,148.7 L256.5,149.1 L258.5,149.4 L260.5,149.8 L262.5,150.1 L264.5,150.5 L266.5,150.8 L268.5,151.2 L270.5,151.5 L272.5,151.8 L274.5,152.1 L276.5,152.4 L278.5,152.7 L280.5,153.0 L282.5,153.3 L284.5,153.6 L286.5,153.8 L288.5,154.1 L290.5,154.4 L292.5,154.6 L294.5,154.9 L296.5,155.1 L298.5,155.4 L300.5,155.6 L302.5,155.8 L304.5,156.1 L306.5,156.3 L308.5,156.5 L310.5,156.7 L312.5,156.9 L314.5,157.1 L316.5,157.3 L318.5,157.5 L320.5,157.7 L322.5,157.9 L324.5,158.1 L326.5,158.3 L328.5,158.5 L330.5,158.6 L332.5,158.8 L334.5,159.0 L336.5,159.1 L338.5,159.3 L340.5,159.5 L342.5,159.6 L344.5,159.8 L346.5,159.9 L348.5,160.1 L350.5,160.2 L352.5,160.4 L354.5,160.5 L356.5,160.7 L358.5,160.8 L360.5,160.9 L362.5,161.1 L364.5,161.2 L366.5,161.3 L368.5,161.4 L370.5,161.6 L372.5,161.7 L374.5,161.8 L376.5,161.9 L378.5,162.0 L380.5,162.1 L382.5,162.2 L384.5,162.3 L386.5,162.5 L388.5,162.6 L390.5,162.7 L392.5,162.8 L394.5,162.9 L396.5,163.0 L398.5,163.1 L400.5,163.1 L402.5,163.2 L404.5,163.3 L406.5,163.4 L408.5,163.5 L410.5,163.6 L412.5,163.7 L414.5,163.8 L416.5,163.8 L418.5,163.9 L420.5,164.0 L422.5,164.1 L424.5,164.2 L426.5,164.2 L428.5,164.3 L430.5,164.4 L432.5,164.5 L434.5,164.5 L436.5,164.6 L438.5,164.7 L440.5,164.7 L442.5,164.8 L444.5,164.9 L446.5,164.9 L448.5,165.0 L450.5,165.1 L452.5,165.1 L454.5,165.2 L456.5,165.2 L458.5,165.3"/>
<line class="lo" x1="127" y1="170" x2="127" y2="48"/>
<text class="s ok" x="123" y="42" text-anchor="middle">median $87</text>
<line class="lw dash" x1="182" y1="170" x2="182" y2="70"/>
<text class="s wa" x="188" y="78">mean $142</text>
<line class="ln" x1="40" y1="170" x2="40" y2="175"/>
<text class="s m" x="40" y="190" text-anchor="middle">$0</text>
<line class="ln" x1="140" y1="170" x2="140" y2="175"/>
<text class="s m" x="140" y="190" text-anchor="middle">$100</text>
<line class="ln" x1="240" y1="170" x2="240" y2="175"/>
<text class="s m" x="240" y="190" text-anchor="middle">$200</text>
<line class="ln" x1="340" y1="170" x2="340" y2="175"/>
<text class="s m" x="340" y="190" text-anchor="middle">$300</text>
<line class="ln" x1="440" y1="170" x2="440" y2="175"/>
<text class="s m" x="440" y="190" text-anchor="middle">$400</text>
<text class="s m" x="250" y="212" text-anchor="middle">purchase_amount</text>
<text class="s m" x="290" y="120">few big spenders</text>
<text class="s m" x="290" y="138">pull the mean right</text>
<text class="s m" x="48" y="24">customers</text>
</svg>
<figcaption>In a right-skewed column the long tail pulls the mean past the median, away from the typical customer.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four sketch histograms: a right-skewed shape with a long tail, two peaks from two groups, a shape cut off with a pile at a cap of 500,000 dollars, and a tall spike at zero."><title>Four sketch histograms: a right-skewed shape with a long tail, two peaks from two groups, a shape cut off with a pile at a cap of 500,000 dollars, and a tall spike at zero.</title><desc>Four shapes to hunt for: skew, two peaks, a hard cap, and a spike at one value.</desc>
<text class="h" x="20" y="22">Skew</text>
<line class="ln" x1="20" y1="130" x2="220" y2="130"/>
<rect class="bxa" x="24" y="100" width="14" height="30" rx="1"/>
<rect class="bxa" x="40" y="60" width="14" height="70" rx="1"/>
<rect class="bxa" x="56" y="40" width="14" height="90" rx="1"/>
<rect class="bxa" x="72" y="66" width="14" height="64" rx="1"/>
<rect class="bxa" x="88" y="90" width="14" height="40" rx="1"/>
<rect class="bxa" x="104" y="106" width="14" height="24" rx="1"/>
<rect class="bxa" x="120" y="116" width="14" height="14" rx="1"/>
<rect class="bxa" x="136" y="121" width="14" height="9" rx="1"/>
<rect class="bxa" x="152" y="124" width="14" height="6" rx="1"/>
<rect class="bxa" x="168" y="126" width="14" height="4" rx="1"/>
<rect class="bxa" x="184" y="127" width="14" height="3" rx="1"/>
<rect class="bxa" x="200" y="128" width="14" height="2" rx="1"/>
<text class="s m" x="20" y="148">long right tail</text>
<text class="h" x="260" y="22">Two peaks</text>
<line class="ln" x1="260" y1="130" x2="460" y2="130"/>
<rect class="bxa" x="264" y="120" width="14" height="10" rx="1"/>
<rect class="bxa" x="280" y="90" width="14" height="40" rx="1"/>
<rect class="bxa" x="296" y="60" width="14" height="70" rx="1"/>
<rect class="bxa" x="312" y="86" width="14" height="44" rx="1"/>
<rect class="bxa" x="328" y="114" width="14" height="16" rx="1"/>
<rect class="bxa" x="344" y="120" width="14" height="10" rx="1"/>
<rect class="bxa" x="360" y="108" width="14" height="22" rx="1"/>
<rect class="bxa" x="376" y="80" width="14" height="50" rx="1"/>
<rect class="bxa" x="392" y="66" width="14" height="64" rx="1"/>
<rect class="bxa" x="408" y="94" width="14" height="36" rx="1"/>
<rect class="bxa" x="424" y="118" width="14" height="12" rx="1"/>
<rect class="bxa" x="440" y="126" width="14" height="4" rx="1"/>
<text class="s m" x="260" y="148">two groups mixed</text>
<text class="h" x="20" y="182">Hard cap</text>
<line class="ln" x1="20" y1="290" x2="220" y2="290"/>
<rect class="bxa" x="24" y="278" width="14" height="12" rx="1"/>
<rect class="bxa" x="40" y="264" width="14" height="26" rx="1"/>
<rect class="bxa" x="56" y="250" width="14" height="40" rx="1"/>
<rect class="bxa" x="72" y="240" width="14" height="50" rx="1"/>
<rect class="bxa" x="88" y="236" width="14" height="54" rx="1"/>
<rect class="bxa" x="104" y="238" width="14" height="52" rx="1"/>
<rect class="bxa" x="120" y="242" width="14" height="48" rx="1"/>
<rect class="bxa" x="136" y="246" width="14" height="44" rx="1"/>
<rect class="bxa" x="152" y="250" width="14" height="40" rx="1"/>
<rect class="bxa" x="168" y="254" width="14" height="36" rx="1"/>
<rect class="bxa" x="184" y="256" width="14" height="34" rx="1"/>
<rect class="bxw" x="200" y="200" width="14" height="90" rx="1"/>
<text class="s m" x="20" y="308">clipped at $500,000</text>
<text class="h" x="260" y="182">Spike</text>
<line class="ln" x1="260" y1="290" x2="460" y2="290"/>
<rect class="bxw" x="264" y="194" width="14" height="96" rx="1"/>
<rect class="bxa" x="280" y="282" width="14" height="8" rx="1"/>
<rect class="bxa" x="296" y="274" width="14" height="16" rx="1"/>
<rect class="bxa" x="312" y="266" width="14" height="24" rx="1"/>
<rect class="bxa" x="328" y="260" width="14" height="30" rx="1"/>
<rect class="bxa" x="344" y="260" width="14" height="30" rx="1"/>
<rect class="bxa" x="360" y="264" width="14" height="26" rx="1"/>
<rect class="bxa" x="376" y="270" width="14" height="20" rx="1"/>
<rect class="bxa" x="392" y="276" width="14" height="14" rx="1"/>
<rect class="bxa" x="408" y="281" width="14" height="9" rx="1"/>
<rect class="bxa" x="424" y="285" width="14" height="5" rx="1"/>
<rect class="bxa" x="440" y="287" width="14" height="3" rx="1"/>
<text class="s m" x="260" y="308">40% exactly zero</text>
<line class="lw dash" x1="219" y1="182" x2="219" y2="292"/>
<text class="s wa" x="214" y="194" text-anchor="end">cap</text>
</svg>
<figcaption>Four shapes to hunt for: skew, two peaks, a hard cap, and a spike at one value.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="A tree asks what missingness depends on. Nothing gives MCAR, fixed by mean or median. Observed columns give MAR, fixed by KNN or iterative imputation. The value itself gives MNAR, handled with a sensitivity test."><title>A tree asks what missingness depends on. Nothing gives MCAR, fixed by mean or median. Observed columns give MAR, fixed by KNN or iterative imputation. The value itself gives MNAR, handled with a sensitivity test.</title><desc>Ask why a value is missing: the answer picks the mechanism and the fix.</desc>
<defs><marker id="b0301a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="12" width="240" height="34" rx="5"/><text class="s" x="240" y="33.2" text-anchor="middle">Missing depends on what?</text>
<path class="ln" d="M240,46 V60 H86 V84" marker-end="url(#b0301a)"/>
<text class="s m" x="86" y="102" text-anchor="middle">nothing</text>
<rect class="bxo" x="12" y="112" width="148" height="36" rx="5"/><text class="h" x="86" y="134.9" text-anchor="middle">MCAR</text>
<text class="s" x="86" y="170" text-anchor="middle">server crash</text>
<text class="s" x="86" y="188" text-anchor="middle">drops 3% of rows</text>
<text class="s m" x="86" y="216" text-anchor="middle">fix:</text>
<text class="s ok" x="86" y="234" text-anchor="middle">mean/median ok</text>
<path class="ln" d="M240,46 V60 H242 V84" marker-end="url(#b0301a)"/>
<text class="s m" x="242" y="102" text-anchor="middle">observed columns</text>
<rect class="bxa" x="168" y="112" width="148" height="36" rx="5"/><text class="h" x="242" y="134.9" text-anchor="middle">MAR</text>
<text class="s" x="242" y="170" text-anchor="middle">young users</text>
<text class="s" x="242" y="188" text-anchor="middle">skip age</text>
<text class="s m" x="242" y="216" text-anchor="middle">fix:</text>
<text class="s ac" x="242" y="234" text-anchor="middle">KNN, iterative</text>
<path class="ln" d="M240,46 V60 H398 V84" marker-end="url(#b0301a)"/>
<text class="s m" x="398" y="102" text-anchor="middle">the value itself</text>
<rect class="bxw" x="324" y="112" width="148" height="36" rx="5"/><text class="h" x="398" y="134.9" text-anchor="middle">MNAR</text>
<text class="s" x="398" y="170" text-anchor="middle">rich users</text>
<text class="s" x="398" y="188" text-anchor="middle">hide income</text>
<text class="s m" x="398" y="216" text-anchor="middle">fix:</text>
<text class="s wa" x="398" y="234" text-anchor="middle">sensitivity test</text>
<text class="s m" x="240" y="262" text-anchor="middle">easy → hard to detect and fix</text>
</svg>
<figcaption>Ask why a value is missing: the answer picks the mechanism and the fix.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left: points on y equals x squared, a clear shape, yet Pearson and Spearman are both zero. Right: a curved rising line where Pearson is below one but Spearman is exactly one."><title>Left: points on y equals x squared, a clear shape, yet Pearson and Spearman are both zero. Right: a curved rising line where Pearson is below one but Spearman is exactly one.</title><desc>Pearson sees only straight lines; Spearman sees any one-way rise; a U shape fools both, so plot it.</desc>
<text class="h" x="20" y="22">y = x²</text>
<rect class="bx" x="20" y="32" width="200" height="150" rx="4"/>
<circle class="fa" cx="32" cy="44" r="3.2"/>
<circle class="fa" cx="46.7" cy="83.1" r="3.2"/>
<circle class="fa" cx="61.3" cy="115.1" r="3.2"/>
<circle class="fa" cx="76" cy="140" r="3.2"/>
<circle class="fa" cx="90.7" cy="157.8" r="3.2"/>
<circle class="fa" cx="105.3" cy="168.4" r="3.2"/>
<circle class="fa" cx="120" cy="172" r="3.2"/>
<circle class="fa" cx="134.7" cy="168.4" r="3.2"/>
<circle class="fa" cx="149.3" cy="157.8" r="3.2"/>
<circle class="fa" cx="164" cy="140" r="3.2"/>
<circle class="fa" cx="178.7" cy="115.1" r="3.2"/>
<circle class="fa" cx="193.3" cy="83.1" r="3.2"/>
<circle class="fa" cx="208" cy="44" r="3.2"/>
<text class="s wa" x="20" y="204">Pearson 0.00</text>
<text class="s wa" x="20" y="222">Spearman 0.00</text>
<text class="s m" x="20" y="240">plot it!</text>
<text class="h" x="260" y="22">y rises, curved</text>
<rect class="bx" x="260" y="32" width="200" height="150" rx="4"/>
<circle class="fa" cx="272" cy="172" r="3.2"/>
<circle class="fa" cx="286.7" cy="171.8" r="3.2"/>
<circle class="fa" cx="301.3" cy="171.5" r="3.2"/>
<circle class="fa" cx="316" cy="170.9" r="3.2"/>
<circle class="fa" cx="330.7" cy="170" r="3.2"/>
<circle class="fa" cx="345.3" cy="168.4" r="3.2"/>
<circle class="fa" cx="360" cy="165.9" r="3.2"/>
<circle class="fa" cx="374.7" cy="161.8" r="3.2"/>
<circle class="fa" cx="389.3" cy="155" r="3.2"/>
<circle class="fa" cx="404" cy="143.7" r="3.2"/>
<circle class="fa" cx="418.7" cy="125.1" r="3.2"/>
<circle class="fa" cx="433.3" cy="94.5" r="3.2"/>
<circle class="fa" cx="448" cy="44" r="3.2"/>
<text class="s wa" x="260" y="204">Pearson 0.81</text>
<text class="s ok" x="260" y="222">Spearman 1.00</text>
<text class="s m" x="260" y="240">rank order perfect</text>
</svg>
<figcaption>Pearson sees only straight lines; Spearman sees any one-way rise; a U shape fools both, so plot it.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Two clusters of points. Inside each cluster the trend goes down. Pooled together, the trend goes up."><title>Two clusters of points. Inside each cluster the trend goes down. Pooled together, the trend goes up.</title><desc>Simpson's Paradox: each group trends down, but pooled data trends up.</desc>
<rect class="bx" x="30" y="30" width="420" height="190" rx="4"/>
<circle class="fm" cx="60" cy="150" r="3.6"/>
<circle class="fm" cx="80" cy="160" r="3.6"/>
<circle class="fm" cx="100" cy="170" r="3.6"/>
<circle class="fm" cx="70" cy="140" r="3.6"/>
<circle class="fm" cx="95" cy="182" r="3.6"/>
<circle class="fm" cx="115" cy="178" r="3.6"/>
<circle class="fm" cx="55" cy="162" r="3.6"/>
<circle class="fa" cx="260" cy="60" r="3.6"/>
<circle class="fa" cx="280" cy="72" r="3.6"/>
<circle class="fa" cx="300" cy="84" r="3.6"/>
<circle class="fa" cx="320" cy="92" r="3.6"/>
<circle class="fa" cx="270" cy="82" r="3.6"/>
<circle class="fa" cx="310" cy="104" r="3.6"/>
<circle class="fa" cx="335" cy="100" r="3.6"/>
<circle class="fa" cx="290" cy="66" r="3.6"/>
<line class="ln dash" x1="45" y1="145" x2="130" y2="185"/>
<line class="ln dash" x1="250" y1="58" x2="345" y2="106"/>
<line class="lw" x1="50" y1="190" x2="370" y2="60"/>
<text class="s m" x="40" y="128">group A: down</text>
<text class="s m" x="330" y="140">group B: down</text>
<text class="s wa" x="176" y="212">all together: up</text>
<text class="s m" x="240" y="244" text-anchor="middle">a hidden third variable splits the groups</text>
</svg>
<figcaption>Simpson's Paradox: each group trends down, but pooled data trends up.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A time line with a prediction point and a later churn event. The feature days since last login was built from data after the churn event, so it leaks the answer."><title>A time line with a prediction point and a later churn event. The feature days since last login was built from data after the churn event, so it leaks the answer.</title><desc>A leaky feature is built from data after the moment you predict.</desc>
<defs><marker id="b0301c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0301d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="30" y="70" width="190" height="30" rx="3"/>
<text class="s ok" x="125" y="90" text-anchor="middle">known before</text>
<rect class="bxw" x="224" y="70" width="226" height="30" rx="3"/>
<text class="s wa" x="337" y="90" text-anchor="middle">future: unknown in prod</text>
<line class="la" x1="222" y1="40" x2="222" y2="128"/>
<text class="s ac" x="222" y="34" text-anchor="middle">predict here</text>
<line class="lw dash" x1="350" y1="52" x2="350" y2="128"/>
<text class="s wa" x="350" y="46" text-anchor="middle">churn event</text>
<path class="ln" d="M30,140 H452"/>
<line class="la" x1="222" y1="128" x2="222" y2="140"/>
<text class="s m" x="440" y="158" text-anchor="middle">time</text>
<path class="lw" d="M350,142 V183 H224" marker-end="url(#b0301c)"/>
<rect class="bxw" x="30" y="168" width="190" height="30" rx="3"/>
<text class="s" x="125" y="188" text-anchor="middle">days since login</text>
<text class="s wa" x="358" y="178">built from data</text>
<text class="s wa" x="358" y="196">after churn</text>
<text class="s wa" x="240" y="236" text-anchor="middle">→ AUC 0.99: model reads the answer key</text>
</svg>
<figcaption>A leaky feature is built from data after the moment you predict.</figcaption>
</figure>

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
