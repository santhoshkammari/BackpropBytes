# Data Cleaning & Feature Engineering

## Idea
Cleaning decides what the model sees. Feature engineering decides how it sees it. Both give more gain in tabular ML than the choice of model.

## Picture
```mermaid
flowchart LR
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

For automated interaction generation, scikit-learn offers `PolynomialFeatures` — use with caution. Fifty features at degree 2 → 1,275 columns. Degree 3 → tens of thousands. Blunt instrument — pair with strong regularization or feature selection, or it drowns model in noise.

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
