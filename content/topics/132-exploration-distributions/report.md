# 132 — Exploration & distributions

**Part:** 04 Classical Machine Learning > Data Preparation & Feature Engineering > Exploration & distributions
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Exploratory data analysis (EDA)** is the systematic look at a dataset before any model, split or feature is built. It is not plotting for its own sake: it is checking the assumptions a model would silently inherit. The tools are cheap and boring on purpose — `shape`, `dtypes`, `info()`, `describe()`, value counts, histograms, a data dictionary — and they catch the expensive mistakes early: a column that is secretly text, a sentinel value posing as a zero, an ID column wearing a feature mask, a target leaked into a feature.

The topic's one-line purpose: **summary statistics compress; distributions do not lie.** Exploration is the habit of checking the compressed summary against the actual shape before trusting either.

## The single core idea

A dataset is a joint distribution you never get to see. Every summary you compute is a lossy projection of it: the mean keeps one number, `describe()` keeps eight, a correlation keeps one. Many different distributions project to the same summary — so a summary alone can never identify the data behind it. Exploration is the loop of *projection → suspicion → a look at the raw shape → revised belief*. The model only ever sees what survived that loop.

Two consequences drive the rest of the topic:

1. **Always look at the least-compressed view you can afford** (rows, histogram, scatter) before trusting the most-compressed one.
2. **Know what each projection is blind to** so you know which question it cannot answer.

## Why exploration matters — the Anscombe warning

In 1973 Francis Anscombe published *Graphs in Statistical Analysis* (The American Statistician, 27(1), 17–21) with four tiny datasets of eleven points each. All four have:

- mean of x = 9, variance of x = 11
- mean of y = 7.5, variance of y = 4.125
- correlation r = 0.816
- least-squares fit y = 3 + 0.5x, R² = 0.67

By every summary number they are the same dataset. Plotted, they are four different stories: I is a noisy line, II is a clean curve, III is a perfect line dragged by one outlier, IV is ten points stacked at x = 8 plus one distant point that manufactures the trend. Any model, any test, any automated report that only sees the summary would treat them as interchangeable.

<figure class="dg">
<svg viewBox="0 0 480 384" role="img" aria-label="Four scatter plots of Anscombe's quartet. All four share mean x 9, mean y 7.5, correlation 0.816 and the fit line y = 3 + 0.5x, yet one is a noisy line, one a curve, one a line with an outlier, and one stacks ten points at x = 8 with one far point.">
<text class="h" x="240" y="24" text-anchor="middle">Four datasets, one summary</text>
<text class="s m" x="240" y="44" text-anchor="middle">mean x = 9, mean y = 7.5, r = 0.816, fit y = 3 + 0.5x</text>
<rect class="bx" x="30" y="60" width="190" height="120" rx="4"/>
<line class="ln dash" x1="46.0" y1="143.4" x2="214.0" y2="72.0"/>
<circle class="fa" cx="115.2" cy="113.7" r="3.2"/>
<circle class="fa" cx="95.4" cy="122.8" r="3.2"/>
<circle class="fa" cx="144.8" cy="117.5" r="3.2"/>
<circle class="fa" cx="105.3" cy="107.2" r="3.2"/>
<circle class="fa" cx="125.1" cy="111.2" r="3.2"/>
<circle class="fa" cx="154.7" cy="97.5" r="3.2"/>
<circle class="fa" cx="75.6" cy="120.4" r="3.2"/>
<circle class="fa" cx="55.9" cy="145.4" r="3.2"/>
<circle class="fa" cx="134.9" cy="90.1" r="3.2"/>
<circle class="fa" cx="85.5" cy="140.7" r="3.2"/>
<circle class="fa" cx="65.8" cy="133.5" r="3.2"/>
<text class="h" x="40" y="80">I</text>
<text class="s m" x="125" y="196" text-anchor="middle">noisy line</text>
<rect class="bx" x="260" y="60" width="190" height="120" rx="4"/>
<line class="ln dash" x1="276.0" y1="143.4" x2="444.0" y2="72.0"/>
<circle class="fa" cx="345.2" cy="104.4" r="3.2"/>
<circle class="fa" cx="325.4" cy="112.8" r="3.2"/>
<circle class="fa" cx="374.8" cy="107.8" r="3.2"/>
<circle class="fa" cx="335.3" cy="107.5" r="3.2"/>
<circle class="fa" cx="355.1" cy="103.4" r="3.2"/>
<circle class="fa" cx="384.7" cy="113.2" r="3.2"/>
<circle class="fa" cx="305.6" cy="129.7" r="3.2"/>
<circle class="fa" cx="285.9" cy="155.2" r="3.2"/>
<circle class="fa" cx="364.9" cy="104.5" r="3.2"/>
<circle class="fa" cx="315.5" cy="120.2" r="3.2"/>
<circle class="fa" cx="295.8" cy="141.4" r="3.2"/>
<text class="h" x="270" y="80">II</text>
<text class="s m" x="355" y="196" text-anchor="middle">smooth curve</text>
<rect class="bx" x="30" y="220" width="190" height="120" rx="4"/>
<line class="ln dash" x1="46.0" y1="303.4" x2="214.0" y2="232.0"/>
<circle class="fa" cx="115.2" cy="278.5" r="3.2"/>
<circle class="fa" cx="95.4" cy="284.3" r="3.2"/>
<circle class="fa" cx="144.8" cy="234.2" r="3.2"/>
<circle class="fa" cx="105.3" cy="281.5" r="3.2"/>
<circle class="fa" cx="125.1" cy="275.6" r="3.2"/>
<circle class="fa" cx="154.7" cy="266.9" r="3.2"/>
<circle class="fa" cx="75.6" cy="290.1" r="3.2"/>
<circle class="fa" cx="55.9" cy="295.9" r="3.2"/>
<circle class="fa" cx="134.9" cy="272.7" r="3.2"/>
<circle class="fa" cx="85.5" cy="287.3" r="3.2"/>
<circle class="fa" cx="65.8" cy="293.1" r="3.2"/>
<text class="h" x="40" y="240">III</text>
<text class="s m" x="125" y="356" text-anchor="middle">line + 1 outlier</text>
<rect class="bx" x="260" y="220" width="190" height="120" rx="4"/>
<line class="ln dash" x1="276.0" y1="303.4" x2="444.0" y2="232.0"/>
<circle class="fa" cx="325.4" cy="285.9" r="3.2"/>
<circle class="fa" cx="325.4" cy="292.8" r="3.2"/>
<circle class="fa" cx="325.4" cy="276.4" r="3.2"/>
<circle class="fa" cx="325.4" cy="266.9" r="3.2"/>
<circle class="fa" cx="325.4" cy="270.1" r="3.2"/>
<circle class="fa" cx="325.4" cy="282.1" r="3.2"/>
<circle class="fa" cx="325.4" cy="297.1" r="3.2"/>
<circle class="fa" cx="434.1" cy="236.2" r="3.2"/>
<circle class="fa" cx="325.4" cy="294.5" r="3.2"/>
<circle class="fa" cx="325.4" cy="274.8" r="3.2"/>
<circle class="fa" cx="325.4" cy="283.3" r="3.2"/>
<text class="h" x="270" y="240">IV</text>
<text class="s m" x="355" y="356" text-anchor="middle">1 far point</text>
</svg>
<figcaption>Four datasets with identical mean, variance, correlation and fit line: only the plot shows the four different shapes.</figcaption>
</figure>

The 2017 follow-up **Datasaurus Dozen** (Matejka & Fitzmaurice, *Same Stats, Different Graphs*, CHI 2017) pushed the idea to thirteen datasets of 142 points each, generated by simulated annealing (about 200,000 iterations) to hold the statistics fixed: mean x ≈ 54.26, mean y ≈ 47.83, sd x ≈ 16.76, sd y ≈ 26.93, correlation ≈ −0.06. Plotted, the thirteen sets form a dinosaur, a star, an X, circles and more. The dinosaur itself was drawn by Alberto Cairo in 2016. The lesson generalizes: with enough freedom, a summary constraint is compatible with almost any shape.

## The thirty-second scan

The first pass on any new table is the vitals check. It takes half a minute and answers: *how big is this, what are the types, and does anything already look broken?*

```python
import pandas as pd

df = pd.read_csv("customers.csv")

print(df.shape)              # (rows, columns)
print(df.dtypes)             # the single most revealing line
df.info()                    # dtypes + non-null counts + memory
print(df.sample(3))          # random rows, not head()
```

Why these four and not more:

- **`shape`** sizes the problem and checks it against the source: does the row count match the database count, the line count of the file, the number in the data dictionary? A mismatch means the load dropped or duplicated rows.
- **`dtypes`** catches the classic surprises: `purchase_amount` as `object` because of `"$1,200"` or `"N/A"`; `churned` as `float64` because pandas upcasts an integer column when a NaN appears; a date sitting in a string column.
- **`info()`** adds non-null counts and memory to the types (see below).
- **`sample()`** shows real rows. `head()` shows the first rows, which on sorted data are the most extreme slice of the file; random sampling shows what a row actually looks like.

What the scan cannot do: it says nothing about the values *inside* a column. That is what the rest of the topic is for.

## Shape and the reality check

`df.shape` is a tuple `(n_rows, n_columns)`, and the useful part is not printing it but comparing it to what you expected before you loaded anything:

- **Rows** against the source of truth: `SELECT COUNT(*)` in the database, the line count of the file minus the header, the number the data dictionary promises. Off by a little → a footer row, a bad delimiter, blank lines. Off by a lot → a truncated download or a deduplicated load.
- **Columns** against the data dictionary or the schema: a missing column is a broken upstream job; an extra column is a surprise you need to explain.
- **Zero rows or one row** is not a small dataset, it is a broken one. Check before every other step.
- **The grain**: one row should equal one entity (one customer, one order, one order *line*?). If you cannot say what a row means in one sentence, you are not ready to model it.
- **The index**: `df.index` should be unique, and usually sorted. A duplicated index breaks joins and `.loc`; a meaningless index is fine but should be ignored rather than used as a feature.
- **Duplicates**: `df.duplicated().sum()` on the full row, and on the supposed primary key.

A quick reality check block:

```python
print(df.shape)
print(df.index.is_unique, df.index.is_monotonic_increasing)
print(df.duplicated().sum())
print(df.memory_usage(deep=True).sum() / 1e6, "MB")
```

The memory number matters because the first scan is also where you decide whether this table even fits your workflow: object columns store pointers plus separate string objects, so they cost far more than their printed dtype suggests, and low-cardinality strings should become `category`.

## Head and tail inspection

`head()` and `tail()` are trivial functions with a real diagnostic value when used together.

```python
print(df.head())    # default 5 rows
print(df.tail())
```

- **`head()`** shows whether the file parsed at all: columns aligned, delimiter right, header not swallowed as a data row, no leading junk rows. A shifted first row is the signature of a wrong separator.
- **`tail()`** shows how the file *ends*: footer lines ("8 rows × 6 columns"), summary rows, a truncated last line, sentinel values only appearing at the end. CSV exporters love appending garbage at the bottom, and a reader that tolerates it silently turns your last row into a text value in a numeric column.
- **Neither** shows the interior. Use `df.sample(5, random_state=0)` for that, and `df[df["col"].isna()]` style slices for targeted looks.

Rule of thumb: `head()` for parse errors, `tail()` for truncation, `sample()` for the actual distribution of rows.

## `df.info()` overview

`df.info()` prints one compact block:

```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 8 entries, 0 to 7
Data columns (total 6 columns):
 #   Column           Non-Null Count  Dtype
---  ------           --------------  -----
 0   user_id          8 non-null      int64
 1   age              7 non-null      float64
 2   city             8 non-null      object
 3   purchase_amount  8 non-null      float64
 4   signup_date      8 non-null      object
 5   churned          7 non-null      float64
dtypes: float64(3), int64(1), object(2)
memory usage: 448.0+ bytes
```

How to read it:

- **Non-Null Count < number of entries** → missing data in that column. Here `age` and `churned` each lose one row. This is the first missing-data signal, before any `isnull()`.
- **`object` where you expect a number or a date** → strings slipped in (currency symbols, commas, `"N/A"`, inconsistent date formats).
- **`float64` where you expect `int64`/`bool`** → usually NaN caused the upcast; `churned` being float is a missing-value hint, not a modelling choice.
- **`memory usage`** → whether the table is comfortable or needs `category` dtypes / a column subset. `df.info(memory_usage="deep")` gives the honest number for object columns.
- **`verbose=True`** shows the full column list for wide tables; `show_counts=True` forces the non-null column even in large frames.

`info()` is the ten-second answer to "what am I actually holding": types, missingness, size.

## `df.describe()` summary

`describe()` is the numeric summary of each column:

```python
print(df.describe())
print(df.describe(include="all"))            # adds object columns: unique, top, freq
print(df.describe(percentiles=[.01, .5, .99]))
```

For numeric columns the default output is `count, mean, std, min, 25%, 50%, 75%, max`; NaNs are excluded from each statistic. For datetime columns it gives count, mean, min, quartiles, max. For object columns it gives `count, unique, top, freq` (only when `include="all"` or `include="object"`).

Read it as a list of questions, not a report:

| Stat | Ask |
|---|---|
| `count` | Is it below the row count? Then the column has missing values. |
| `mean` vs `50%` | Mean far above median → right skew (a few large values); far below → left skew. |
| `std` | Near zero → nearly constant, no signal. Larger than the mean → heavy tail or extreme outliers. |
| `min` / `max` | Impossible values: negative ages, dates in 2097, prices of exactly −1 or 999999. |
| `25%` / `75%` | The IQR = Q3 − Q1: where the middle half lives. Values beyond Q1 − 1.5·IQR or Q3 + 1.5·IQR are the classic outlier flags. |

The mean/median gap is the most useful single clue. Take `purchase_amount` with mean $142 and median $87: the median says a typical customer spends $87, the mean says $142, and the gap exists because a few big spenders pull the average up. Reporting "average customer spends $142" overestimates almost everyone and underestimates the whales. The distribution is right-skewed, which also tells you that a log transform is worth trying and that mean-based imputation would be pulled by the tail.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="A right-skewed curve of purchase amounts. Most customers sit left of 100 dollars, the median is 87 dollars, and the long right tail pulls the mean to 142 dollars.">
<line class="ln" x1="50" y1="190" x2="460" y2="190"/>
<line class="ln" x1="50" y1="190" x2="50" y2="24"/>
<path class="la" d="M60.4,190.0 L62.6,185.5 L64.8,179.3 L66.9,174.8 L69.1,172.2 L71.3,170.9 L73.4,170.4 L75.6,170.4 L77.7,170.8 L79.9,171.5 L82.1,172.2 L84.2,173.0 L86.4,173.9 L88.6,174.7 L90.7,175.5 L92.9,176.3 L95.1,177.1 L97.2,177.8 L99.4,178.5 L101.6,179.1 L103.7,179.7 L105.9,180.3 L108.0,180.8 L110.2,181.3 L112.4,181.8 L114.5,182.2 L116.7,182.6 L118.9,183.0 L121.0,183.4 L123.2,183.7 L125.4,184.0 L127.5,184.3 L129.7,184.6 L131.9,184.9 L134.0,185.1 L136.2,185.4 L138.3,185.6 L140.5,185.8 L142.7,186.0 L144.8,186.2 L147.0,186.3 L149.2,186.5 L151.3,186.7 L153.5,186.8 L155.7,187.0 L157.8,187.1 L160.0,187.2 L162.2,187.3 L164.3,187.4 L166.5,187.5 L168.6,187.6 L170.8,187.7 L173.0,187.8 L175.1,187.9 L177.3,188.0 L179.5,188.1 L181.6,188.1 L183.8,188.2 L186.0,188.3 L188.1,188.3 L190.3,188.4 L192.5,188.5 L194.6,188.5 L196.8,188.6 L198.9,188.6 L201.1,188.7 L203.3,188.7 L205.4,188.8 L207.6,188.8 L209.8,188.9 L211.9,188.9 L214.1,188.9 L216.3,189.0 L218.4,189.0 L220.6,189.0 L222.8,189.1 L224.9,189.1 L227.1,189.1 L229.2,189.2 L231.4,189.2 L233.6,189.2 L235.7,189.2 L237.9,189.3 L240.1,189.3 L242.2,189.3 L244.4,189.3 L246.6,189.3 L248.7,189.4 L250.9,189.4 L253.1,189.4 L255.2,189.4 L257.4,189.4 L259.5,189.4 L261.7,189.5 L263.9,189.5 L266.0,189.5 L268.2,189.5 L270.4,189.5 L272.5,189.5 L274.7,189.5 L276.9,189.6 L279.0,189.6 L281.2,189.6 L283.4,189.6 L285.5,189.6 L287.7,189.6 L289.8,189.6 L292.0,189.6 L294.2,189.6 L296.3,189.7 L298.5,189.7 L300.7,189.7 L302.8,189.7 L305.0,189.7 L307.2,189.7 L309.3,189.7 L311.5,189.7 L313.7,189.7 L315.8,189.7 L318.0,189.7 L320.1,189.7 L322.3,189.7 L324.5,189.8 L326.6,189.8 L328.8,189.8 L331.0,189.8 L333.1,189.8 L335.3,189.8 L337.5,189.8 L339.6,189.8 L341.8,189.8 L344.0,189.8 L346.1,189.8 L348.3,189.8 L350.4,189.8 L352.6,189.8 L354.8,189.8 L356.9,189.8 L359.1,189.8 L361.3,189.8 L363.4,189.8 L365.6,189.8 L367.8,189.8 L369.9,189.8 L372.1,189.9 L374.3,189.9 L376.4,189.9 L378.6,189.9 L380.7,189.9 L382.9,189.9 L385.1,189.9 L387.2,189.9 L389.4,189.9 L391.6,189.9 L393.7,189.9 L395.9,189.9 L398.1,189.9 L400.2,189.9 L402.4,189.9 L404.6,189.9 L406.7,189.9 L408.9,189.9 L411.0,189.9 L413.2,189.9 L415.4,189.9 L417.5,189.9 L419.7,189.9 L421.9,189.9 L424.0,189.9 L426.2,189.9 L428.4,189.9 L430.5,189.9 L432.7,189.9 L434.9,189.9 L437.0,189.9 L439.2,189.9 L441.3,189.9 L443.5,189.9 L445.7,189.9 L447.8,189.9 L450.0,189.9"/>
<line class="lo" x1="97.7" y1="190" x2="97.7" y2="86"/>
<text class="s ok" x="97.7" y="78" text-anchor="middle">median $87</text>
<line class="lw dash" x1="121.5" y1="190" x2="121.5" y2="112"/>
<text class="s wa" x="127.5" y="106">mean $142</text>
<line class="ln" x1="60.0" y1="190" x2="60.0" y2="195"/>
<text class="s m" x="60.0" y="210" text-anchor="middle">$0</text>
<line class="ln" x1="146.7" y1="190" x2="146.7" y2="195"/>
<text class="s m" x="146.7" y="210" text-anchor="middle">$200</text>
<line class="ln" x1="233.3" y1="190" x2="233.3" y2="195"/>
<text class="s m" x="233.3" y="210" text-anchor="middle">$400</text>
<line class="ln" x1="320.0" y1="190" x2="320.0" y2="195"/>
<text class="s m" x="320.0" y="210" text-anchor="middle">$600</text>
<line class="ln" x1="406.7" y1="190" x2="406.7" y2="195"/>
<text class="s m" x="406.7" y="210" text-anchor="middle">$800</text>
<text class="s m" x="255" y="232" text-anchor="middle">purchase_amount</text>
<text class="s m" x="300" y="140">few big spenders</text>
<text class="s m" x="300" y="158">pull the mean right</text>
<text class="s m" x="58" y="20">customers</text>
</svg>
<figcaption>Right skew: the long tail pulls the mean ($142) past the median ($87), away from the typical customer.</figcaption>
</figure>

Companions to `describe()` for numeric columns:

```python
print(df.skew(numeric_only=True))      # > 1: right tail worth a log transform
print(df.kurtosis(numeric_only=True))  # excess kurtosis: normal = 0, heavy tails > ~3
```

**Skewness** is the third standardized moment: positive means a longer right tail, negative a longer left tail, near zero means roughly symmetric (though zero does not *guarantee* symmetry). **Kurtosis** (pandas returns *excess* kurtosis, normal = 0) measures tail weight, not asymmetry: large values mean extreme observations are more common than a normal distribution would predict, which is exactly when squared-error losses and z-score scaling get dominated by a handful of points.

## Value counts and cardinality

For categorical or count-like columns the histogram equivalent is `value_counts()`:

```python
print(df["city"].value_counts())                   # frequency, descending
print(df["city"].value_counts(normalize=True))     # shares, sum to 1
print(df["city"].value_counts(dropna=False))       # include the missing bucket
print(df["city"].nunique())                        # distinct non-null values
```

By default the counts sort descending and exclude NaN; `normalize=True` turns them into proportions; `dropna=False` makes the missing share visible, which matters because a "missing" category is often the biggest one.

**Cardinality** is the number of distinct values, and it decides how a column can be used:

- **1 (constant)** → no information; drop it.
- **2–20 (low)** → categorical; one-hot or ordinal depending on meaning; watch imbalance.
- **20–500 (medium)** → target encoding, hashing, or grouping rare levels into "Other".
- **Hundreds to thousands (high)** → free text or a fine-grained key; needs hashing/embeddings, or is an ID in disguise.
- **≈ row count (unique)** → an identifier, not a feature. `df["user_id"].nunique() == len(df)` is the ID test.

Two more checks hide in the counts: **typos and casing** ("New York", "new york", " New York ") inflate the cardinality of a category, and **rare levels** (under ~1% of rows) overfit unless grouped.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="A cardinality ladder with five rungs: one value, 2 to 20, 20 to 500, hundreds to thousands, and as many values as rows, each with an example and an action.">
<text class="h" x="20" y="22">Cardinality decides the treatment</text>
<text class="s m" x="40" y="48">distinct values</text>
<text class="s m" x="190" y="48">example</text>
<text class="s m" x="330" y="48">action</text>
<rect class="bx" x="20" y="60" width="150" height="30" rx="4"/>
<text class="mono s" x="95" y="80" text-anchor="middle">1</text>
<text class="s" x="190" y="80">country = India</text>
<text class="s wa" x="330" y="80">drop: no signal</text>
<rect class="bxo" x="20" y="100" width="150" height="30" rx="4"/>
<text class="mono s" x="95" y="120" text-anchor="middle">2 – 20</text>
<text class="s" x="190" y="120">plan: free / pro</text>
<text class="s ok" x="330" y="120">keep, one-hot</text>
<rect class="bxa" x="20" y="140" width="150" height="30" rx="4"/>
<text class="mono s" x="95" y="160" text-anchor="middle">20 – 500</text>
<text class="s" x="190" y="160">city</text>
<text class="s ac" x="330" y="160">target-encode, bucket</text>
<rect class="bxa" x="20" y="180" width="150" height="30" rx="4"/>
<text class="mono s" x="95" y="200" text-anchor="middle">hundreds +</text>
<text class="s" x="190" y="200">review text</text>
<text class="s ac" x="330" y="200">hash or embed</text>
<rect class="bxw" x="20" y="220" width="150" height="30" rx="4"/>
<text class="mono s" x="95" y="240" text-anchor="middle">= row count</text>
<text class="s" x="190" y="240">user_id</text>
<text class="s wa" x="330" y="240">ID: drop from features</text>
</svg>
<figcaption>The same column type needs a different treatment at each rung: constant, category, mid-cardinality, text, identifier.</figcaption>
</figure>

## Data dictionary

A **data dictionary** is the written contract for a table: one entry per column describing what the column *means*, not just what it contains. IBM's Dictionary of Computing defines it as a "centralized repository of information about data such as meaning, relationships to other data, origin, usage, and format". Every exploration check above silently assumes one: `describe()`'s min/max is only "impossible" relative to a stated range, a spike at 0 is only a sentinel if the dictionary says 0 means "no purchase", and a dtype is only wrong relative to the documented type.

A useful per-column entry has:

- **name** and the **type/unit** (`purchase_amount`, float, USD)
- **meaning**: one sentence a new teammate understands
- **allowed range / domain**, and **missing codes** (is it blank, `-1`, `0`, `"N/A"`?)
- **origin**: source system, transformation, who owns it
- **grain and update cadence** at the table level (one row per customer, refreshed daily)

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A data dictionary card for customers.csv with five column entries, each pairing a column name with its type, meaning, allowed range and missing code, plus the table grain and owner.">
<text class="h" x="20" y="20">customers.csv → data dictionary</text>
<rect class="bx" x="20" y="34" width="440" height="196" rx="6"/>
<rect class="bxa" x="32" y="46" width="416" height="30" rx="4"/>
<text class="mono s ac" x="42" y="65">user_id</text>
<text class="s" x="150" y="65">int64 · unique key · 1..8</text>
<rect class="bx" x="32" y="82" width="416" height="30" rx="4"/>
<text class="mono s" x="42" y="101">age</text>
<text class="s" x="150" y="101">int · years · 0..120 · blank = unknown</text>
<rect class="bx" x="32" y="118" width="416" height="30" rx="4"/>
<text class="mono s" x="42" y="137">purchase_amount</text>
<text class="s" x="150" y="137">float · USD · ≥ 0 · 0 = no purchase</text>
<rect class="bx" x="32" y="154" width="416" height="30" rx="4"/>
<text class="mono s" x="42" y="173">signup_date</text>
<text class="s" x="150" y="173">date · ISO 8601 · not after today</text>
<rect class="bx" x="32" y="190" width="416" height="30" rx="4"/>
<text class="mono s" x="42" y="209">churned</text>
<text class="s" x="150" y="209">bool · 1 = left · no blanks</text>
<text class="s m" x="20" y="254">grain: one row per customer · 8 rows expected</text>
<text class="s m" x="20" y="274">owner: CRM team · refreshed daily · source: customers table</text>
</svg>
<figcaption>A dictionary entry turns a column into a contract: type, unit, range, missing codes, owner.</figcaption>
</figure>

Without it, exploration is guesswork with a plot. With it, every check becomes a test: does the data match the contract? The natural next step is to encode the dictionary as assertions (Great Expectations, Pandera) so the same checks run on every new batch, not just once in a notebook. The PLOS Comput Biol paper *Ten simple rules for initial data analysis* (Huebner et al., 2022, doi:10.1371/journal.pcbi.1009819) makes metadata one of its rules for exactly this reason.

## Putting it together

A practical order for a new table:

1. **Reality check**: shape vs source, grain, index, duplicates, memory.
2. **Parse check**: `dtypes`, `info()`, `head()`, `tail()`, `sample()`.
3. **Summary check**: `describe(include="all")`, mean vs median, std vs mean, min/max against the dictionary.
4. **Shape check**: histograms for numeric, value counts for categorical, skew/kurtosis.
5. **Cardinality check**: `nunique`, ID test, rare levels, constant columns.
6. **Contract check**: write down the dictionary; turn it into assertions.

Each step answers a question the next one assumes. Skipping step 1 makes step 3's "impossible value" ambiguous; skipping the dictionary makes all of it anecdotal.

## Recall

1. What do Anscombe's Quartet and the Datasaurus Dozen teach about summary statistics?
2. Why use `sample()` and not `head()` in the first scan?
3. In `describe()`, `purchase_amount` has mean $142 and median $87. What does that tell you?
4. What does a column with `nunique() == len(df)` usually mean?
5. What should `info()` show that makes you stop and investigate?
6. What belongs in a data dictionary entry for one column?

<details><summary>Answers</summary>

1. Datasets with the same mean, variance, correlation and regression line can look completely different when plotted. Summaries are lossy, so always look at the shape.
2. Ordered data at the top fools you; random sampling shows what a typical row actually looks like.
3. Mean far above median means a right-skewed distribution: a few high spenders pull the average up, so the mean is not the typical customer.
4. It is an identifier, not a feature: it is unique per row, carries no generalizable signal, and should be dropped from the model inputs.
5. Non-null count below the row count (missing data), `object` dtype where a number or date belongs (junk strings), `float64` where an int or bool belongs (NaN upcast), or a memory figure that is too large.
6. Name, type and unit, meaning, allowed range, missing/sentinel codes, origin and owner (plus the table's grain and refresh cadence).

</details>

## Related on BackpropBytes

- [Data Exploration](../notes/data-exploration.html)
- [Data Cleaning and Feature Engineering](../notes/data-cleaning-feature-engineering.html)
- [The DataFrame model](../learn/30-the-dataframe-model.html)
- [153 — Missing Data — The Kind That Looks Like Data](../topics/153-missing-data-the-kind-that-looks-like-data.html)
- [155 — Categorical, string columns, memory profiling](../topics/155-categorical-string-columns-memory-profiling.html)
