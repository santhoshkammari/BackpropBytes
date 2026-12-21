# Data Cleaning & Feature Engineering

## Idea
Cleaning decides what the model sees. Feature engineering decides how it sees it. Both give more gain in tabular ML than the choice of model.

## Picture
```mermaid
flowchart LR
    accTitle: Data Cleaning & Feature Engineering
    accDescr: Flowchart: Messy apartment data; Missing values median, MICE; Outliers IQR rule, Winsorize; Scaling Standard, MinMax, Robust; Skew fix log1p, Yeo-Johnson; Encoding one-hot, ...
  A["Messy apartment data"] --> B["Missing values<br/>median, MICE"]
  B --> C["Outliers<br/>IQR rule, Winsorize"]
  C --> D["Scaling<br/>Standard, MinMax, Robust"]
  D --> E["Skew fix<br/>log1p, Yeo-Johnson"]
  E --> F["Encoding<br/>one-hot, ordinal, target"]
  F --> G["New features<br/>ratios, dates, aggregates, bins"]
  G --> H["Model-ready data"]
  I["Split first, fit on train only"] -.->|"guards against leakage"| H
```

**TL;DR:** Real model performance lives in data cleaning and feature engineering. Not architecture choices, not hyperparameter tuning — work you do before any of that. Cleaning decides what model sees. Feature engineering decides how it sees it. Logistic regression with well-crafted features crushes neural network fed raw garbage. Every imputation, encoding, transformation = modeling decision, whether you realize it or not.

Every tutorial says "we assume data is already clean" — every real dataset punishes you for believing it. Data with holes, wrong types, nonsense values is what actually arrives.

Data cleaning = fixing or removing incorrect, corrupted, duplicate, incomplete records. **Feature engineering** = using domain knowledge to create new variables — or transform existing ones — so patterns become visible to algorithms. Together, they account for majority of performance gains in tabular ML. Not new insight. Kaggle grandmasters saying it for over a decade: model is secondary to features you feed it.

## The Mess We Start With

Building model to predict monthly rent for apartments. Scraped listings from six neighborhoods. Here's what arrives:

```python
import pandas as pd
import numpy as np

data = {
    "sqft":          [850, 1200, np.nan, 640, 3400, 900],
    "neighborhood":  ["Midtown", "midtown", "Eastside", "Westpark", "Eastside", "MIDTOWN"],
    "has_parking":   ["yes", "Yes", "no", 1, "no", "YES"],
    "listed_date":   ["2024-01-15", "2024-03-22", "2024-06-01", "2024-02-10", "2024-07-14", "2024-01-30"],
    "rent":          [1800, 2400, 1600, 1100, 15, 1950]
}
df = pd.DataFrame(data)
```

Six rows. Already disaster. One apartment has no square footage. "Midtown" appears three different ways. Parking column mixes strings and integers. One apartment listed at $15/month — typo or deal of century.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The apartment table with problem cells highlighted: one missing sqft, Midtown written three ways, parking mixing yes, Yes, 1 and YES, and a rent of 15 dollars."><title>The apartment table with problem cells highlighted: one missing sqft, Midtown written three ways, parking mixing yes, Yes, 1 and YES, and a rent of 15 dollars.</title><desc>The highlighted cells are the mess: a gap, mixed spellings, mixed types and an impossible rent.</desc>
<text class="h" x="20" y="22">What arrives: 6 rows, 4 problems</text>
<rect class="bx" x="20" y="40" width="70" height="28" rx="0"/>
<text class="s m" x="55" y="59" text-anchor="middle">sqft</text>
<rect class="bx" x="20" y="68" width="70" height="28" rx="0"/>
<text class="mono s" x="55" y="87" text-anchor="middle">850</text>
<rect class="bx" x="20" y="96" width="70" height="28" rx="0"/>
<text class="mono s" x="55" y="115" text-anchor="middle">1200</text>
<rect class="bxw" x="20" y="124" width="70" height="28" rx="0"/>
<text class="mono s wa" x="55" y="143" text-anchor="middle">NaN</text>
<rect class="bx" x="20" y="152" width="70" height="28" rx="0"/>
<text class="mono s" x="55" y="171" text-anchor="middle">640</text>
<rect class="bx" x="20" y="180" width="70" height="28" rx="0"/>
<text class="mono s" x="55" y="199" text-anchor="middle">3400</text>
<rect class="bx" x="20" y="208" width="70" height="28" rx="0"/>
<text class="mono s" x="55" y="227" text-anchor="middle">900</text>
<rect class="bx" x="90" y="40" width="120" height="28" rx="0"/>
<text class="s m" x="150" y="59" text-anchor="middle">neighborhood</text>
<rect class="bx" x="90" y="68" width="120" height="28" rx="0"/>
<text class="mono s" x="150" y="87" text-anchor="middle">Midtown</text>
<rect class="bxw" x="90" y="96" width="120" height="28" rx="0"/>
<text class="mono s wa" x="150" y="115" text-anchor="middle">midtown</text>
<rect class="bx" x="90" y="124" width="120" height="28" rx="0"/>
<text class="mono s" x="150" y="143" text-anchor="middle">Eastside</text>
<rect class="bx" x="90" y="152" width="120" height="28" rx="0"/>
<text class="mono s" x="150" y="171" text-anchor="middle">Westpark</text>
<rect class="bx" x="90" y="180" width="120" height="28" rx="0"/>
<text class="mono s" x="150" y="199" text-anchor="middle">Eastside</text>
<rect class="bxw" x="90" y="208" width="120" height="28" rx="0"/>
<text class="mono s wa" x="150" y="227" text-anchor="middle">MIDTOWN</text>
<rect class="bx" x="210" y="40" width="110" height="28" rx="0"/>
<text class="s m" x="265" y="59" text-anchor="middle">has_parking</text>
<rect class="bx" x="210" y="68" width="110" height="28" rx="0"/>
<text class="mono s" x="265" y="87" text-anchor="middle">yes</text>
<rect class="bxw" x="210" y="96" width="110" height="28" rx="0"/>
<text class="mono s wa" x="265" y="115" text-anchor="middle">Yes</text>
<rect class="bx" x="210" y="124" width="110" height="28" rx="0"/>
<text class="mono s" x="265" y="143" text-anchor="middle">no</text>
<rect class="bxw" x="210" y="152" width="110" height="28" rx="0"/>
<text class="mono s wa" x="265" y="171" text-anchor="middle">1</text>
<rect class="bx" x="210" y="180" width="110" height="28" rx="0"/>
<text class="mono s" x="265" y="199" text-anchor="middle">no</text>
<rect class="bxw" x="210" y="208" width="110" height="28" rx="0"/>
<text class="mono s wa" x="265" y="227" text-anchor="middle">YES</text>
<rect class="bx" x="320" y="40" width="70" height="28" rx="0"/>
<text class="s m" x="355" y="59" text-anchor="middle">rent</text>
<rect class="bx" x="320" y="68" width="70" height="28" rx="0"/>
<text class="mono s" x="355" y="87" text-anchor="middle">1800</text>
<rect class="bx" x="320" y="96" width="70" height="28" rx="0"/>
<text class="mono s" x="355" y="115" text-anchor="middle">2400</text>
<rect class="bx" x="320" y="124" width="70" height="28" rx="0"/>
<text class="mono s" x="355" y="143" text-anchor="middle">1600</text>
<rect class="bx" x="320" y="152" width="70" height="28" rx="0"/>
<text class="mono s" x="355" y="171" text-anchor="middle">1100</text>
<rect class="bxw" x="320" y="180" width="70" height="28" rx="0"/>
<text class="mono s wa" x="355" y="199" text-anchor="middle">15</text>
<rect class="bx" x="320" y="208" width="70" height="28" rx="0"/>
<text class="mono s" x="355" y="227" text-anchor="middle">1950</text>
<text class="s wa" x="400" y="143">no size</text>
<text class="s wa" x="400" y="199">$15 rent?</text>
<text class="s wa" x="20" y="260">one place, 3 spellings · yes/Yes/1/YES</text>
</svg>
<figcaption>The highlighted cells are the mess: a gap, mixed spellings, mixed types and an impossible rent.</figcaption>
</figure>

Natural state of real-world data. Messy data isn't sign someone messed up — it's default. Clean data is exception. Question is never "is this data messy?" — it's "how messy, and in what ways?"

Like cooking. You wouldn't toss unwashed, uncut vegetables into pan hoping for best. Prep work — washing, peeling, dicing — isn't exciting, but skip it and dish falls apart. Data cleaning = prep work. Feature engineering = choosing spices and combinations. We'll use this apartment dataset throughout.

## Missing Data — Why Values Vanish and What To Do About It

Apartment at row 2 has no square footage. Before reaching for imputer, ask question most tutorials skip: *why* is value missing? Answer determines which fix is safe and which silently poisons model.

Framework for this from statistician Donald Rubin (1970s). Three categories of missing data:

**MCAR — Missing Completely at Random.** Missingness unrelated to apartment or rent. Web scraper timed out. Sensor glitched. Pure bad luck. If MCAR, dropping rows is safe — lose statistical power but introduce no bias. Like randomly tearing pages from phone book. Less information, but remainder still representative.

**MAR — Missing at Random.** Missingness depends on *other observed* variables, not missing value itself. Maybe older listings lack square footage because platform didn't require it before 2023. Not missing by accident — there's a pattern — but pattern we can see and account for. Condition imputation on those related variables and you're in reasonable shape.

**MNAR — Missing Not at Random.** Dangerous one. Missing value related to *value itself*. Tiny apartments might hide square footage because landlord knows it looks bad. High earners skip income question on surveys. No statistical trick fully compensates. Can impute and add **missing indicator** flag — binary column saying "this value was missing" — so model learns from pattern of missingness. But be honest about residual bias.

In practice, distinguishing MAR from MNAR requires domain knowledge more than statistical tests. Can run Little's MCAR test to check if data is plausibly MCAR, visualize missingness patterns with heatmaps. But final call on "why is this missing?" comes from understanding data collection process, not from algorithm.

Back to our apartment. Missing sqft could be MCAR (scraper glitch), MAR (older listing format), or MNAR (tiny apartment hiding size). Say we investigate — it's scraper issue, MCAR. One missing value out of six, could drop row. But let's try imputation, since in real datasets proportion is rarely this clean.

```python
from sklearn.impute import SimpleImputer

# Median is robust to outliers — the mean would be pulled by that 3400 sqft outlier
imputer = SimpleImputer(strategy="median")
df["sqft"] = imputer.fit_transform(df[["sqft"]])
```

Median imputation replaces missing value with middle value of non-missing entries. Blunt but robust — unlike mean, won't get dragged by that 3,400 sqft penthouse.

When columns are correlated — neighborhood and parking tell you something about square footage — more sophisticated approach: **MICE** (Multiple Imputation by Chained Equations). MICE treats each column with missing values as prediction target, uses all other columns as predictors. Cycles through every incomplete column, re-imputing each using latest filled values from others, repeats for several iterations until imputations stabilize. Like group of friends collectively filling in each other's blanks, each pass getting more accurate.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="MICE starts with a simple fill, then predicts each incomplete column from the others in turn, and repeats the cycle up to 10 times until values settle."><title>MICE starts with a simple fill, then predicts each incomplete column from the others in turn, and repeats the cycle up to 10 times until values settle.</title><desc>MICE fills one column at a time from the others, then loops until the fills settle.</desc>
<defs><marker id="b0302a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0302b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="120" y="14" width="240" height="34" rx="5"/><text class="s" x="240" y="35.2" text-anchor="middle">start: simple fill of gaps</text>
<line class="ln" x1="240" y1="48" x2="240" y2="64" marker-end="url(#b0302a)"/>
<rect class="bxa" x="120" y="66" width="240" height="40" rx="5"/><text class="s" x="240" y="82.2" text-anchor="middle">col 1: predict gaps</text><text class="s" x="240" y="98.2" text-anchor="middle">from all other cols</text>
<line class="la" x1="240" y1="106" x2="240" y2="122" marker-end="url(#b0302b)"/>
<rect class="bxa" x="120" y="124" width="240" height="40" rx="5"/><text class="s" x="240" y="140.2" text-anchor="middle">col 2: predict gaps</text><text class="s" x="240" y="156.2" text-anchor="middle">using new col 1</text>
<line class="la" x1="240" y1="164" x2="240" y2="180" marker-end="url(#b0302b)"/>
<rect class="bxa" x="120" y="182" width="240" height="34" rx="5"/><text class="s" x="240" y="203.2" text-anchor="middle">… every incomplete col</text>
<path class="la dash" d="M360,199 H410 V86 H364" marker-end="url(#b0302b)"/>
<text class="s ac" x="416" y="138">repeat</text>
<text class="s ac" x="416" y="156">max_iter</text>
<text class="s ac" x="416" y="174">=10</text>
<line class="ln" x1="240" y1="216" x2="240" y2="232" marker-end="url(#b0302a)"/>
<rect class="bxo" x="120" y="234" width="240" height="34" rx="5"/><text class="s" x="240" y="255.2" text-anchor="middle">values stop changing: done</text>
</svg>
<figcaption>MICE fills one column at a time from the others, then loops until the fills settle.</figcaption>
</figure>

```python
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

mice = IterativeImputer(max_iter=10, random_state=42)
df[["sqft"]] = mice.fit_transform(df[["sqft", "rent"]])
```

MICE is powerful but overkill when fewer than 5% values missing and no structure to missingness. Also computationally heavier, can fail to converge with too little data for meaningful internal regressions.

Never impute target variable. Filling missing rent values with estimates = training on fabricated labels. Model learns patterns from imagination, not real world. Drop those rows.

## Outliers — Errors vs. Rare Truths

That $15/month apartment staring at us. Outlier is either data error or real but rare observation. Response differs dramatically depending on which.

Classic detection: **IQR rule**. Compute interquartile range — distance between 25th and 75th percentiles — flag anything more than 1.5× that distance beyond either end. Distribution-free, doesn't assume normality.

```python
Q1, Q3 = df["rent"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower_fence = Q1 - 1.5 * IQR
upper_fence = Q3 + 1.5 * IQR

outliers = df[(df["rent"] < lower_fence) | (df["rent"] > upper_fence)]
```

$15 apartment flagged immediately. But IQR has limitations. Struggles with multimodal data — if apartments cluster into "studios" and "penthouses," IQR treats entire range as one group, can flag legitimate values in smaller cluster. Also over-flags in heavily skewed distributions, exactly where outliers are most interesting.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A number line of the six rents. The box spans Q1 1225 to Q3 1912.5. Fences sit at 194 and 2944. The 15 dollar rent falls below the low fence and is flagged."><title>A number line of the six rents. The box spans Q1 1225 to Q3 1912.5. Fences sit at 194 and 2944. The 15 dollar rent falls below the low fence and is flagged.</title><desc>With IQR 687.5 the low fence is about $194, so the $15 rent lands outside and gets flagged.</desc>
<text class="h" x="20" y="22">IQR rule on the 6 rents</text>
<line class="ln" x1="30" y1="150" x2="450" y2="150"/>
<line class="ln" x1="54.7059" y1="150" x2="54.7059" y2="156"/>
<text class="s m" x="54.7059" y="172" text-anchor="middle">$0</text>
<line class="ln" x1="178.235" y1="150" x2="178.235" y2="156"/>
<text class="s m" x="178.235" y="172" text-anchor="middle">$1,000</text>
<line class="ln" x1="301.765" y1="150" x2="301.765" y2="156"/>
<text class="s m" x="301.765" y="172" text-anchor="middle">$2,000</text>
<line class="ln" x1="425.294" y1="150" x2="425.294" y2="156"/>
<text class="s m" x="425.294" y="172" text-anchor="middle">$3,000</text>
<rect class="bxa" x="206.029" y="70" width="84.9265" height="40" rx="2"/>
<line class="ln" x1="78.6397" y1="90" x2="206.029" y2="90"/>
<line class="ln" x1="290.956" y1="90" x2="418.346" y2="90"/>
<line class="lw dash" x1="78.6397" y1="50" x2="78.6397" y2="150"/>
<line class="lw dash" x1="418.346" y1="50" x2="418.346" y2="150"/>
<text class="s ac" x="206.029" y="62" text-anchor="middle">Q1 1225</text>
<text class="s ac" x="304.956" y="62" text-anchor="middle">Q3 1912.5</text>
<text class="s wa" x="86.6397" y="44" text-anchor="middle">fence 194</text>
<text class="s wa" x="398.346" y="44" text-anchor="middle">fence 2944</text>
<circle class="fw" cx="56.6" cy="132" r="4.5"/>
<circle class="fa" cx="190.6" cy="132" r="3.5"/>
<circle class="fa" cx="252.4" cy="132" r="3.5"/>
<circle class="fa" cx="277.1" cy="132" r="3.5"/>
<circle class="fa" cx="295.6" cy="132" r="3.5"/>
<circle class="fa" cx="351.2" cy="132" r="3.5"/>
<text class="s wa" x="30" y="206">$15 &lt; 194: flagged</text>
<text class="s m" x="300" y="206">IQR = 687.5</text>
<text class="s m" x="30" y="226">fences: Q1 − 1.5·IQR and Q3 + 1.5·IQR</text>
</svg>
<figcaption>With IQR 687.5 the low fence is about $194, so the $15 rent lands outside and gets flagged.</figcaption>
</figure>

Harder question: what to do once found. If $15 is data entry error — someone typed 15 instead of 1,500 — remove or correct. If 3,400 sqft apartment is genuinely penthouse, removal destroys real signal. Instead, **Winsorize**: cap values at percentile boundary (say 1st and 99th), extreme values pulled inward without deletion.

```python
lower, upper = df["rent"].quantile([0.01, 0.99])
df["rent_clipped"] = df["rent"].clip(lower, upper)
```

Nuance that matters: model type should influence outlier strategy. Tree-based models (random forests, gradient boosting) handle outliers naturally — split on thresholds, extreme value lands in own bucket without distorting anything. Linear models and distance-based models (k-NN, SVM) different story. Single extreme value dominates gradient or warps distance metric. For those, transform or clip.

Kitchen analogy: removing outlier = throwing away ingredient you're unsure about. Clipping = trimming bruised part. Both valid depending on situation. But throw away saffron because it looks weird, you've ruined dish.

## Feature Scaling — When Scale Lies to Your Model

Add "distance to downtown" feature. Square footage ranges 640–3,400. Distance ranges 0.5–12 miles. Feed raw to k-NN, distance calculation dominated by whichever feature has larger numbers — model ignores miles because sqft numbers are hundreds of times bigger.

Not algorithm flaw. Algorithm doing exactly what told: compute distances. Flaw is letting scale of measurement — arbitrary human choice — influence result.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Raw sqft spans 2,760 units while miles spans 11.5, so sqft is about 240 times wider and dominates distance. After StandardScaler both have mean 0 and standard deviation 1."><title>Raw sqft spans 2,760 units while miles spans 11.5, so sqft is about 240 times wider and dominates distance. After StandardScaler both have mean 0 and standard deviation 1.</title><desc>Raw units let sqft drown out miles; after scaling both features count equally in a distance.</desc>
<text class="h" x="20" y="22">Feature spans, as k-NN sees them</text>
<text class="s m" x="20" y="52">raw</text>
<text class="s" x="20" y="76">sqft 640–3,400</text>
<rect class="bxw" x="160" y="62" width="300" height="20" rx="2"/>
<text class="s" x="20" y="104">miles 0.5–12</text>
<rect class="bxw" x="160" y="92" width="2" height="20" rx="0"/>
<text class="s wa" x="170" y="107">← tiny: about 240× smaller</text>
<line class="gr" x1="20" y1="128" x2="460" y2="128"/>
<text class="s m" x="20" y="152">after StandardScaler</text>
<text class="s" x="20" y="176">sqft</text>
<rect class="bxo" x="160" y="162" width="150" height="20" rx="2"/>
<text class="s" x="20" y="204">miles</text>
<rect class="bxo" x="160" y="192" width="150" height="20" rx="2"/>
<text class="s ok" x="320" y="190">mean 0, std 1</text>
<text class="s ok" x="320" y="208">equal say</text>
</svg>
<figcaption>Raw units let sqft drown out miles; after scaling both features count equally in a distance.</figcaption>
</figure>

**StandardScaler** subtracts mean, divides by standard deviation — centers every feature at zero with unit variance. Default for most situations, works well when features roughly Gaussian. **MinMaxScaler** squishes values to [0, 1] range — neural networks often prefer this. **RobustScaler** uses median and IQR instead of mean and std — resistant to outliers.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df[["sqft"]]
y = df["rent"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # uses train's mean and std
```

Critical: fit scaler on training data only, then use those learned parameters to transform both train and test. Fit on full dataset = test set statistics leak into training. This is **data leakage** — confronted head-on later.

Tree-based models don't care about feature scale. They make binary splits ("is sqft > 1,000?") — invariant to units. Don't waste time scaling for random forests or XGBoost.

## Taming Skewed Distributions

Real-world numeric data loves long right tails. Rent prices, income, website traffic, word frequencies — pile up on left, stretch far right. Few luxury apartments with $8,000 rents pull mean away from where most data lives. Linear models, assuming roughly symmetric relationships, struggle with this.

**Log transform** compresses right tail, stretches left. Heavily skewed distribution often looks close to Gaussian after. Intuition: difference between $1,000 and $2,000 rent matters more than difference between $7,000 and $8,000. Log captures this — cares about *ratios* rather than absolute differences.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="On a raw axis the steps from 1,000 to 2,000 and from 7,000 to 8,000 dollars have equal width. On a log1p axis the first gap is 0.69 and the second only 0.13."><title>On a raw axis the steps from 1,000 to 2,000 and from 7,000 to 8,000 dollars have equal width. On a log1p axis the first gap is 0.69 and the second only 0.13.</title><desc>Log squeezes the right tail: a doubling counts far more than the same dollar step at the top.</desc>
<text class="h" x="20" y="22">Same $1,000 step, raw vs log</text>
<text class="s m" x="20" y="50">raw rent</text>
<line class="ln" x1="30" y1="70" x2="450" y2="70"/>
<line class="ln" x1="30" y1="70" x2="30" y2="76"/>
<text class="s m" x="30" y="92" text-anchor="middle">0k</text>
<line class="ln" x1="135" y1="70" x2="135" y2="76"/>
<text class="s m" x="135" y="92" text-anchor="middle">2k</text>
<line class="ln" x1="240" y1="70" x2="240" y2="76"/>
<text class="s m" x="240" y="92" text-anchor="middle">4k</text>
<line class="ln" x1="345" y1="70" x2="345" y2="76"/>
<text class="s m" x="345" y="92" text-anchor="middle">6k</text>
<line class="ln" x1="450" y1="70" x2="450" y2="76"/>
<text class="s m" x="450" y="92" text-anchor="middle">8k</text>
<rect class="bxa" x="82.5" y="60" width="52.5" height="10" rx="0"/>
<rect class="bxw" x="397.5" y="60" width="52.5" height="10" rx="0"/>
<text class="s ac" x="82.5" y="54">1k→2k</text>
<text class="s wa" x="387.5" y="54">7k→8k</text>
<text class="s m" x="240" y="116" text-anchor="middle">equal width: 1,000 each</text>
<text class="s m" x="20" y="146">log1p(rent)</text>
<line class="ln" x1="30" y1="170" x2="450" y2="170"/>
<line class="ln" x1="99.0208" y1="170" x2="99.0208" y2="176"/>
<text class="s m" x="99.0208" y="192" text-anchor="middle">1k</text>
<line class="ln" x1="215.979" y1="170" x2="215.979" y2="176"/>
<text class="s m" x="215.979" y="192" text-anchor="middle">2k</text>
<line class="ln" x1="332.979" y1="170" x2="332.979" y2="176"/>
<text class="s m" x="332.979" y="192" text-anchor="middle">4k</text>
<line class="ln" x1="450" y1="170" x2="450" y2="176"/>
<text class="s m" x="450" y="192" text-anchor="middle">8k</text>
<rect class="bxa" x="99.0208" y="160" width="116.958" height="10" rx="0"/>
<rect class="bxw" x="427.455" y="160" width="22.5446" height="10" rx="0"/>
<text class="s ac" x="157.5" y="154" text-anchor="middle">gap 0.69</text>
<text class="s wa" x="417.455" y="154" text-anchor="middle">gap 0.13</text>
<text class="s m" x="240" y="218" text-anchor="middle">log cares about ratios: 2× vs 1.14×</text>
</svg>
<figcaption>Log squeezes the right tail: a doubling counts far more than the same dollar step at the top.</figcaption>
</figure>

```python
# log1p handles zeros safely: log1p(x) = log(1 + x)
df["rent_log"] = np.log1p(df["rent"])
```

Use `log1p` instead of `log` when data might contain zeros — `log(0)` is negative infinity, upsets everything downstream. For data with negative values, log is off table entirely.

Not sure which power transform? **Yeo-Johnson** finds one automatically. Searches for transformation parameter making result closest to normal distribution. Handles zeros and negatives.

```python
from sklearn.preprocessing import PowerTransformer

pt = PowerTransformer(method="yeo-johnson")
df[["rent_transformed"]] = pt.fit_transform(df[["rent"]])
```

Key question: does transform go before or after train/test split? After. Always after. Like scaling, transform should be fit on training data and applied to both sets.

## Categorical Encoding — Translating Words Into Numbers Without Lying

Neighborhood column problem: "Midtown," "midtown," "MIDTOWN" = three versions of same thing. Before encoding, normalize strings.

```python
df["neighborhood"] = df["neighborhood"].str.strip().str.lower()
df["has_parking"] = df["has_parking"].astype(str).str.strip().str.lower()
df["has_parking"] = df["has_parking"].map({"yes": 1, "1": 1, "no": 0})
```

Boring-but-essential cleanup done. Now encoding. Models eat numbers. Encoding translates categories into numbers. Encoding choice is modeling decision — a translation that can preserve meaning or destroy it.

**One-Hot Encoding** creates new binary column per category. "Midtown" → [1, 0, 0], "Eastside" → [0, 1, 0], "Westpark" → [0, 0, 1]. No category implied "closer" to another. Safest encoding for **nominal** data — categories with no inherent order.

```python
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
encoded = ohe.fit_transform(df[["neighborhood"]])
```

`drop='first'` drops one column to avoid **multicollinearity** — when all one-hot columns sum to 1, any one perfectly predictable from others, confuses linear models. Rule: use `drop='first'` for linear/logistic regression, skip for tree-based models (they don't care).

Problem with one-hot: explodes with high-cardinality features. 50,000 unique zip codes → 50,000 new columns. That's not encoding — that's denial-of-service attack on model.

**Ordinal Encoding** assigns integers: Midtown = 0, Eastside = 1, Westpark = 2. Works when categories have genuine order — education levels (high school, bachelor's, master's, PhD), shirt sizes (S, M, L, XL). For neighborhoods, implies Westpark is "more" than Midtown — nonsense. Translation would be a lie.

**Target Encoding** replaces each category with mean target value for that category. Midtown apartments average $2,050/month → "Midtown" becomes 2050. Handles high cardinality elegantly, packs signal into single column. Trap: computing means using same training data = leaking target into features. Model memorizes category-to-target mappings instead of learning generalizable patterns.

<figure class="dg">
<svg viewBox="0 0 480 234" role="img" aria-label="The neighborhood column encoded three ways: one-hot gives one 0 or 1 column per place, ordinal gives 0, 1, 2 with a fake order, and target encoding gives the mean rent per place, 2050 for Midtown."><title>The neighborhood column encoded three ways: one-hot gives one 0 or 1 column per place, ordinal gives 0, 1, 2 with a fake order, and target encoding gives the mean rent per place, 2050 for Midtown.</title><desc>One-hot keeps places equal, ordinal invents an order, target encoding packs mean rent into one column.</desc>
<text class="h" x="20" y="22">One column, three encodings</text>
<text class="s m" x="70" y="42" text-anchor="middle">value</text>
<rect class="bx" x="20" y="50" width="100" height="28" rx="5"/><text class="s" x="70" y="68.2" text-anchor="middle">midtown</text>
<rect class="bx" x="20" y="84" width="100" height="28" rx="5"/><text class="s" x="70" y="102.2" text-anchor="middle">eastside</text>
<rect class="bx" x="20" y="118" width="100" height="28" rx="5"/><text class="s" x="70" y="136.2" text-anchor="middle">westpark</text>
<text class="s ac" x="200" y="42" text-anchor="middle">one-hot</text>
<rect class="bxa" x="150" y="50" width="34" height="28" rx="0"/>
<text class="mono s" x="167" y="69" text-anchor="middle">1</text>
<rect class="bx" x="184" y="50" width="34" height="28" rx="0"/>
<text class="mono s" x="201" y="69" text-anchor="middle">0</text>
<rect class="bx" x="218" y="50" width="34" height="28" rx="0"/>
<text class="mono s" x="235" y="69" text-anchor="middle">0</text>
<rect class="bx" x="150" y="84" width="34" height="28" rx="0"/>
<text class="mono s" x="167" y="103" text-anchor="middle">0</text>
<rect class="bxa" x="184" y="84" width="34" height="28" rx="0"/>
<text class="mono s" x="201" y="103" text-anchor="middle">1</text>
<rect class="bx" x="218" y="84" width="34" height="28" rx="0"/>
<text class="mono s" x="235" y="103" text-anchor="middle">0</text>
<rect class="bx" x="150" y="118" width="34" height="28" rx="0"/>
<text class="mono s" x="167" y="137" text-anchor="middle">0</text>
<rect class="bx" x="184" y="118" width="34" height="28" rx="0"/>
<text class="mono s" x="201" y="137" text-anchor="middle">0</text>
<rect class="bxa" x="218" y="118" width="34" height="28" rx="0"/>
<text class="mono s" x="235" y="137" text-anchor="middle">1</text>
<text class="s wa" x="310" y="42" text-anchor="middle">ordinal</text>
<rect class="bxw" x="290" y="50" width="40" height="28" rx="5"/><text class="mono s" x="310" y="68.2" text-anchor="middle">0</text>
<rect class="bxw" x="290" y="84" width="40" height="28" rx="5"/><text class="mono s" x="310" y="102.2" text-anchor="middle">1</text>
<rect class="bxw" x="290" y="118" width="40" height="28" rx="5"/><text class="mono s" x="310" y="136.2" text-anchor="middle">2</text>
<text class="s ok" x="410" y="42" text-anchor="middle">target</text>
<rect class="bxo" x="370" y="50" width="80" height="28" rx="5"/><text class="mono s" x="410" y="68.2" text-anchor="middle">2050</text>
<rect class="bxo" x="370" y="84" width="80" height="28" rx="5"/><text class="mono s" x="410" y="102.2" text-anchor="middle">807.5</text>
<rect class="bxo" x="370" y="118" width="80" height="28" rx="5"/><text class="mono s" x="410" y="136.2" text-anchor="middle">1100</text>
<text class="s ac" x="150" y="172">no fake order</text>
<text class="s m" x="150" y="190">1 col per place</text>
<text class="s wa" x="310" y="172" text-anchor="middle">fake</text>
<text class="s wa" x="310" y="190" text-anchor="middle">order</text>
<text class="s ok" x="410" y="172" text-anchor="middle">mean rent</text>
<text class="s wa" x="410" y="190" text-anchor="middle">leak risk</text>
<text class="s m" x="20" y="222">Eastside 807.5 = mean of 1600 and the bad $15</text>
</svg>
<figcaption>One-hot keeps places equal, ordinal invents an order, target encoding packs mean rent into one column.</figcaption>
</figure>

```python
import category_encoders as ce

# Cross-validation target encoding to prevent leakage
te = ce.TargetEncoder(cols=["neighborhood"], smoothing=1.0)
X_train["neighborhood_enc"] = te.fit_transform(X_train["neighborhood"], y_train)
X_test["neighborhood_enc"] = te.transform(X_test["neighborhood"])
```

`smoothing` parameter blends category mean with global mean. For rare categories — neighborhood with only two listings — category mean unreliable, so smoothing pulls toward overall average. Without smoothing, rare categories get wildly overfit encodings.

Two more options for extreme cardinality: **frequency encoding** (replace category with its count — works when frequency is informative, but two categories with same count become indistinguishable) and **hashing trick** (hash categories into fixed number of buckets — irreversible, collision-prone, but handles streaming data without knowing all categories upfront).

Translation analogy holds: one-hot = word-by-word literal translation — faithful but verbose. Target encoding = contextual translation — compact but risks putting words in author's mouth. Ordinal encoding = translation imposing grammatical rules from different language. Choose based on what data is saying.

## Creating Features — Where the Real Gains Live

Uncomfortable truth: feature engineering often matters more than model choice. Logistic regression with well-crafted features beats neural network eating raw columns. Domain knowledge, translated into features, is single highest-leverage thing in tabular ML.

Build some features for apartment dataset.

### Ratios and Interactions

Dataset has square footage and rent. Model could learn relationship, but why make it work? Create **price per square foot** — pattern immediately obvious.

```python
df["price_per_sqft"] = df["rent"] / df["sqft"]
```

Essence of feature engineering: take two columns model must discover relationship between, hand it that relationship on plate. Ratios, differences, products — building blocks. In credit scoring, `balance / credit_limit` (utilization ratio) = most predictive feature. In e-commerce, `revenue / visits` (conversion value) often matters more than either component alone.

For automated interaction generation, scikit-learn offers `PolynomialFeatures` — use with caution. Fifty features at degree 2 → 1,326 columns. Degree 3 → tens of thousands. Blunt instrument — pair with strong regularization or feature selection, or it drowns model in noise.

### Datetime Features

`listed_date` column is string. In current form, model has no idea what to do with "2024-03-22." Need to extract signals buried inside.

```python
df["listed_date"] = pd.to_datetime(df["listed_date"])
df["list_month"] = df["listed_date"].dt.month
df["list_dayofweek"] = df["listed_date"].dt.dayofweek
df["is_weekend_listing"] = df["list_dayofweek"].isin([5, 6]).astype(int)
df["days_on_market"] = (pd.Timestamp.now() - df["listed_date"]).dt.days
```

Month captures seasonality (rent spikes in summer). Day of week captures listing strategy (serious landlords list on weekdays?). Days on market captures freshness — stale listings might be overpriced.

Subtlety with month/hour features: December (month 12) and January (month 1) are one month apart, but numerically 11 apart. Model using raw month numbers thinks they're distant. **Cyclical encoding** fixes this — maps value onto circle using sine and cosine.

```python
df["month_sin"] = np.sin(2 * np.pi * df["list_month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["list_month"] / 12)
```

Need both sine and cosine — with only one, different months map to same value (sin is 0 for both month 6 and month 12). Together, create unique position on circle for every month. Same trick works for hour-of-day, day-of-week, anything that wraps around.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="On a raw number line month 1 and month 12 are 11 apart. Placed on a circle with sine and cosine, December and January sit side by side."><title>On a raw number line month 1 and month 12 are 11 apart. Placed on a circle with sine and cosine, December and January sit side by side.</title><desc>Sine plus cosine put the months on a circle, so December and January become neighbours.</desc>
<text class="h" x="20" y="18">Raw month vs circle</text>
<line class="ln" x1="30" y1="70" x2="426" y2="70"/>
<circle class="fa" cx="30" cy="70" r="4"/>
<text class="s m" x="30" y="92" text-anchor="middle">1</text>
<circle class="fm" cx="66" cy="70" r="3"/>
<text class="s m" x="66" y="92" text-anchor="middle">2</text>
<circle class="fm" cx="102" cy="70" r="3"/>
<text class="s m" x="102" y="92" text-anchor="middle">3</text>
<circle class="fm" cx="138" cy="70" r="3"/>
<text class="s m" x="138" y="92" text-anchor="middle">4</text>
<circle class="fm" cx="174" cy="70" r="3"/>
<text class="s m" x="174" y="92" text-anchor="middle">5</text>
<circle class="fm" cx="210" cy="70" r="3"/>
<text class="s m" x="210" y="92" text-anchor="middle">6</text>
<circle class="fm" cx="246" cy="70" r="3"/>
<text class="s m" x="246" y="92" text-anchor="middle">7</text>
<circle class="fm" cx="282" cy="70" r="3"/>
<text class="s m" x="282" y="92" text-anchor="middle">8</text>
<circle class="fm" cx="318" cy="70" r="3"/>
<text class="s m" x="318" y="92" text-anchor="middle">9</text>
<circle class="fm" cx="354" cy="70" r="3"/>
<text class="s m" x="354" y="92" text-anchor="middle">10</text>
<circle class="fm" cx="390" cy="70" r="3"/>
<text class="s m" x="390" y="92" text-anchor="middle">11</text>
<circle class="fa" cx="426" cy="70" r="4"/>
<text class="s m" x="426" y="92" text-anchor="middle">12</text>
<path class="lw dash" d="M30,58 Q228.0,42 426,58"/>
<text class="s wa" x="228" y="42" text-anchor="middle">Jan to Dec: 11 apart</text>
<circle class="ln" cx="150" cy="210" r="72"/>
<circle class="fa" cx="186" cy="147.6" r="4"/>
<text class="s ac" x="194" y="137.8" text-anchor="middle">1</text>
<circle class="fm" cx="212.4" cy="174" r="3"/>
<text class="s m" x="226.2" y="170" text-anchor="middle">2</text>
<circle class="fm" cx="222" cy="210" r="3"/>
<text class="s m" x="238" y="214" text-anchor="middle">3</text>
<circle class="fm" cx="212.4" cy="246" r="3"/>
<text class="s m" x="226.2" y="258" text-anchor="middle">4</text>
<circle class="fm" cx="186" cy="272.4" r="3"/>
<text class="s m" x="194" y="290.2" text-anchor="middle">5</text>
<circle class="fm" cx="150" cy="282" r="3"/>
<text class="s m" x="150" y="302" text-anchor="middle">6</text>
<circle class="fm" cx="114" cy="272.4" r="3"/>
<text class="s m" x="106" y="290.2" text-anchor="middle">7</text>
<circle class="fm" cx="87.6" cy="246" r="3"/>
<text class="s m" x="73.8" y="258" text-anchor="middle">8</text>
<circle class="fm" cx="78" cy="210" r="3"/>
<text class="s m" x="62" y="214" text-anchor="middle">9</text>
<circle class="fm" cx="87.6" cy="174" r="3"/>
<text class="s m" x="73.8" y="170" text-anchor="middle">10</text>
<circle class="fm" cx="114" cy="147.6" r="3"/>
<text class="s m" x="106" y="137.8" text-anchor="middle">11</text>
<circle class="fa" cx="150" cy="138" r="4"/>
<text class="s ac" x="150" y="126" text-anchor="middle">12</text>
<line class="lo" x1="186" y1="147.646" x2="150" y2="138"/>
<text class="mono s" x="260" y="176">x = sin(2π·m/12)</text>
<text class="mono s" x="260" y="196">y = cos(2π·m/12)</text>
<text class="s ok" x="260" y="226">Dec and Jan:</text>
<text class="s ok" x="260" y="244">neighbours again</text>
<text class="s m" x="260" y="274">sin alone: 6 and 12</text>
<text class="s m" x="260" y="292">both give 0</text>
</svg>
<figcaption>Sine plus cosine put the months on a circle, so December and January become neighbours.</figcaption>
</figure>

### Aggregation Features

Most powerful features in tabular ML come from group-level statistics. Average rent in this neighborhood? How many listings? These inject context individual rows can't provide alone.

```python
neighborhood_stats = df.groupby("neighborhood").agg(
    avg_rent=("rent", "mean"),
    listing_count=("rent", "count"),
    median_sqft=("sqft", "median")
)
df = df.merge(neighborhood_stats, on="neighborhood", how="left")
```

Now every apartment row carries information about its neighborhood's overall market. 900 sqft apartment where neighborhood median is 600 sqft looks very different from 900 sqft where median is 2,000 sqft. Model no longer needs to discover this from scratch.

Kaggle winners use aggregation features relentlessly. Any problem with grouping variable — user IDs, store IDs, product categories — computing per-group means, counts, standard deviations, recency features is almost always worth trying.

### Binning — Deliberate Information Loss

Sometimes exact number matters less than range it falls in. Domain experts don't think "847 square feet" — they think "one-bedroom." Binning captures that mental model.

```python
from sklearn.preprocessing import KBinsDiscretizer

binner = KBinsDiscretizer(n_bins=4, encode='ordinal', strategy='quantile')
df["sqft_bin"] = binner.fit_transform(df[["sqft"]])
```

Binning throws away information. That's point, and also danger. Use when relationship between feature and target is step-wise — real thresholds ("apartments under 500 sqft are studios, 500–1000 are one-bedrooms"). Don't use as default. Applied mindlessly, destroys perfectly good continuous signal.

## Data Leakage — The Silent Model Killer

Once spent three days debugging model with 99% test accuracy that failed catastrophically in production. Culprit: data leakage — information from future or test set seeped into training. Model wasn't learning patterns; it was cheating.

Leakage comes in three flavors, all insidious because metrics look *great* right up until deployment.

**Train-test contamination** — most common. Happens when you preprocess (scale, encode, impute) using full dataset before splitting. Compute mean for imputation using all data = test set info leaks into training. Fix is mechanical: split first, then preprocess. Fit every transformer on training data only.

<figure class="dg">
<svg viewBox="0 0 476 240" role="img" aria-label="Wrong order: fit the scaler or imputer on all rows, then split, so test statistics leak in. Right order: split first, fit on train only, then transform train and test with the same parameters."><title>Wrong order: fit the scaler or imputer on all rows, then split, so test statistics leak in. Right order: split first, fit on train only, then transform train and test with the same parameters.</title><desc>Split before you fit anything; the test set must never shape a transformer.</desc>
<defs><marker id="b0302c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0302d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Wrong</text>
<text class="h" x="256" y="22">Right</text>
<rect class="bxw" x="20" y="36" width="200" height="32" rx="5"/><text class="s" x="120" y="56.2" text-anchor="middle">full data</text>
<line class="lw" x1="120" y1="68" x2="120" y2="82" marker-end="url(#b0302c)"/>
<rect class="bxw" x="20" y="84" width="200" height="40" rx="5"/><text class="s" x="120" y="100.2" text-anchor="middle">fit scaler / imputer</text><text class="s" x="120" y="116.2" text-anchor="middle">on ALL rows</text>
<line class="lw" x1="120" y1="124" x2="120" y2="138" marker-end="url(#b0302c)"/>
<rect class="bx" x="20" y="140" width="200" height="32" rx="5"/><text class="s" x="120" y="160.2" text-anchor="middle">then split</text>
<line class="lw" x1="120" y1="172" x2="120" y2="186" marker-end="url(#b0302c)"/>
<rect class="bxw" x="20" y="188" width="200" height="40" rx="5"/><text class="s wa" x="120" y="204.2" text-anchor="middle">test stats already</text><text class="s wa" x="120" y="220.2" text-anchor="middle">inside the model</text>
<rect class="bxo" x="256" y="36" width="200" height="32" rx="5"/><text class="s" x="356" y="56.2" text-anchor="middle">full data</text>
<line class="lo" x1="356" y1="68" x2="356" y2="82" marker-end="url(#b0302d)"/>
<rect class="bx" x="256" y="84" width="200" height="40" rx="5"/><text class="s" x="356" y="100.2" text-anchor="middle">split first:</text><text class="s" x="356" y="116.2" text-anchor="middle">train | test</text>
<line class="lo" x1="356" y1="124" x2="356" y2="138" marker-end="url(#b0302d)"/>
<rect class="bxo" x="256" y="140" width="200" height="32" rx="5"/><text class="s" x="356" y="160.2" text-anchor="middle">fit on train only</text>
<line class="lo" x1="356" y1="172" x2="356" y2="186" marker-end="url(#b0302d)"/>
<rect class="bxo" x="256" y="188" width="200" height="40" rx="5"/><text class="s ok" x="356" y="204.2" text-anchor="middle">transform train</text><text class="s ok" x="356" y="220.2" text-anchor="middle">and test the same</text>
<line class="gr" x1="238" y1="30" x2="238" y2="232"/>
</svg>
<figcaption>Split before you fit anything; the test set must never shape a transformer.</figcaption>
</figure>

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# The pipeline ensures transformers see only training data during fit
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

X_train_clean = pipe.fit_transform(X_train)
X_test_clean = pipe.transform(X_test)
```

**Target leakage** — subtler. Feature derived from or strongly correlated with target — something unavailable at prediction time — sneaks into feature set. In rental example, "tenant\_satisfaction\_score" only recorded after someone rents apartment. Using it to predict rent = brilliant model useless in production, because you'd never have that score before rent is set.

Test: for every feature, ask "would I have this value at moment I need to make prediction?" If no → leakage.

**Temporal leakage** plagues time-series data. Randomly shuffle apartment listings across time and split train/test → model sees future listings during training. For any problem with time dimension, split chronologically: train on past, test on future. Rolling statistics must look backward only — 7-day rolling average including tomorrow's value is cheating.

Leakage is scariest bug in ML because it rewards you with amazing numbers. Validation accuracy soars. You celebrate. You deploy. Model falls apart on live data. What changed? Nothing — model was never good. It was memorizing information it should never have seen.

Kitchen analogy one last time: leakage is like tasting dish and rating 10/10, but you already knew recipe. Taste test wasn't a test — it was memory exercise. Only honest evaluation is one where taster has never seen recipe before.

## Recall
1. Why should you never impute the target variable?
2. When should you Winsorize an outlier instead of removing it?
3. Why must a scaler be fit on training data only?
4. Why is ordinal encoding wrong for neighborhoods, and what is safer?
5. Why does cyclical encoding need both sine and cosine?
6. Name the three flavors of data leakage in this section.

<details><summary>Answers</summary>

1. Filling missing targets with estimates means training on fabricated labels. The model learns from imagination, not the real world. Drop those rows.
2. When the extreme value is real but rare (like a genuine 3,400 sqft penthouse). Remove or correct only clear data errors, such as $15 typed for $1,500.
3. Fitting on the full dataset lets test set statistics leak into training. Fit on train, then use the learned parameters to transform both train and test.
4. It implies an order that does not exist (Westpark is 'more' than Midtown). One-hot encoding is safest for nominal data.
5. With only one, different months map to the same value (sin is 0 for month 6 and month 12). Together they give a unique point on the circle.
6. Train-test contamination, target leakage and temporal leakage.

</details>

## Related on BackpropBytes
- [151 — Data cleanup patterns](../topics/151-data-cleanup-patterns.html)
- [152 — The Silent NaN Factory](../topics/152-the-silent-nan-factory.html)
- [153 — Missing Data — The Kind That Looks Like Data](../topics/153-missing-data-the-kind-that-looks-like-data.html)
- [148 — GroupBy — Split, Apply, Combine from Scratch](../topics/148-groupby-split-apply-combine-from-scratch.html)
- [186 — Feature engineering in SQL](../topics/186-feature-engineering-in-sql.html)
- [187 — Date and time features](../topics/187-date-and-time-features.html)
