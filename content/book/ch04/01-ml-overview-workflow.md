# ML Overview & Workflow

*Taxonomy · Inductive Bias · Workflow · Data Leakage*

## Idea
ML finds rules from data, not from hand-written code. This section shows the kinds of ML, why each algorithm has built-in assumptions, and the full path from business question to a monitored model, plus the leakage traps on the way.

## Picture
```mermaid
flowchart LR
  A["Business pain"] --> B["Problem formulation"]
  B --> C["Data collection and preparation"]
  C --> D["Feature engineering"]
  D --> E["Split: train / validation / test"]
  E --> F["Model training"]
  F --> G["Evaluation and error analysis"]
  G -->|"new features or data"| D
  G --> H["Deployment"]
  H --> I["Monitoring for drift"]
  I -->|"retrain"| C
  L["Data leakage"] -.->|"can break"| E
```

Use scikit-learn, tune hyperparameters, hit solid Kaggle numbers. Still miss core question: "What happens when model learns?" This section answers that.

Machine learning = study of algorithms that improve at task through experience — data exposure, not explicit programming. Field started with Arthur Samuel's checkers program in late 1950s, got formal footing with statistical learning theory in 1990s, now powers most modern software products.

## What ML Actually Is

Imagine building spam filter for small email startup. Three emails in front of you:

| **Email** | **Words** | **Label** |
|---|---|---|
| #1 | "Free money now click here" | Spam |
| #2 | "Meeting at 3pm tomorrow" | Not spam |
| #3 | "You won a free prize" | Spam |

Traditional programmer writes rules. If email contains "free" AND "click," flag it. If it contains "meeting," pass it. Works for three emails. Works for thirty. Breaks at three hundred, when spammers write "fr3e" and "cl1ck" and rules turn into mess.

ML does different thing. Feed algorithm emails plus labels, algorithm *finds* rules. It learns word patterns tied to spam. It finds boundaries separating spam from not-spam. When spammers change tactics, retrain on fresh data instead of rewriting hundred if-else statements.

Core idea: ML = pattern recognition from data. Algorithm acts like detective studying evidence, building theory of world, then using theory on unseen evidence. Detective analogy stays with us. Useful one.

Limitation shows fast. Detective saw only three cases. Not enough for reliable theory. Detective might decide any email containing letter "F" is spam — perfect on training evidence, disastrous in real world. Gap between seen-data performance and unseen-data performance drives all ML. Name: **generalization**.

## The Three Families

Spam detective had labeled evidence — each email came with verdict. Remove labels and problem changes. Detective must decide which emails belong together without anyone saying which are spam. Investigation changes completely.

Every ML problem lands in one of three families. Divider = kind of evidence you have.

### Supervised Learning

**Supervised learning** powers spam filter. You have inputs (email text) and correct answers (spam or not spam). Algorithm learns mapping between them.

It splits by answer type. Category answer — spam or not-spam, dog or cat, malignant or benign — means **classification**. Numeric answer — house price, temperature tomorrow, expected revenue — means **regression**.

Back to spam startup. If product team says "flag spam emails," task = classification. If it says "score each email from 0 to 1 for spamminess," task = regression. Same data. Different framing. Different algorithm.

Supervised learning = production ML workhorse. Probably 80% of deployed models use it. Have labeled data? Start here.

Limitation sits in name: *supervised*. Someone must provide labels. Someone must mark thousands of emails as spam or not-spam. In medical imaging, legal review, satellite imagery, labeling costs real money. Next family solves that.

### Unsupervised Learning

**Unsupervised learning** runs without labels. Algorithm sees only inputs and must find structure itself.

Imagine spam detective gets pile of 10,000 unlabeled emails. No one says which are spam. Detective notices clusters. Some share "free," "winner," "click." Others share "meeting," "agenda," "quarterly." Detective found natural groups without knowing what groups mean.

That is **clustering** — most common unsupervised task. Customer segmentation, topic discovery, grouping genes by expression patterns all fit here.

Two more variants matter. **Dimensionality reduction** compresses high-dimensional data into fewer dimensions while keeping important structure. Spreadsheet with 500 columns can shrink to 10 useful directions. **Anomaly detection** learns "normal" and flags deviations — fraud transactions, manufacturing defects, network intrusions.

Unsupervised learning trades control for freedom. Algorithm finds whatever structure exists, maybe not structure you care about. Clustering might group emails by length instead of content. No label anchors model to useful patterns.

### Reinforcement Learning

Third family differs in kind. **Reinforcement learning** (RL) uses an **agent** — same detective, now dropped into unfamiliar city and forced to learn by exploration.

Agent takes actions in **environment**. Environment returns **reward** — number saying how good or bad action was. Goal: learn **policy**, strategy that maximizes cumulative reward over time.

Smallest RL example. Spam startup gives support bot customer complaints. Bot can apologize, offer discount, or escalate to human. Customer rates satisfaction 1 to 5 after each action. That rating = reward. Over thousands of interactions, bot learns which action fits which situation — learned strategy is policy.

Core RL tension = **exploration versus exploitation**. Keep doing what seems to work (exploitation), or try something new that might work better (exploration)? Too much exploitation traps bot in mediocre strategy. Too much exploration prevents convergence.

RL is powerful but niche. It shines in games (AlphaGo, Atari), robotics, and resource allocation — places with simulator or clear reward signal. If you are not building one of those, you probably do not need RL yet. Still worth knowing because it appears in surprising places, including LLM fine-tuning via RLHF (reinforcement learning from human feedback).

## The Modern Paradigms: Beyond the Three Families

Three-family taxonomy worked for decades. Then 2010s hit. Two new paradigms appeared and fit poorly in old boxes. Boundaries still get debated. Experienced researchers disagree.

### Semi-Supervised Learning

Back to spam startup. Say you have 200 labeled emails from summer intern and 50,000 unlabeled emails on servers. Throwing away 50,000 unlabeled emails wastes signal. **Semi-supervised learning** uses both: small labeled set for anchors, large unlabeled set for structure.

Intuition: unlabeled data still shows world shape. If unlabeled emails form tight clusters and few labeled emails tell you cluster meaning, algorithm can spread labels through rest. Techniques like pseudo-labeling, consistency regularization, FixMatch, and MixMatch make this practical.

Use semi-supervised learning when labels are expensive — medical imaging, satellite analysis, any domain where expert annotation costs money.

### Self-Supervised Learning

**Self-supervised learning** drives modern foundation models. GPT, BERT, CLIP, DINO — all self-supervised. Core trick: algorithm creates supervision from raw data itself.

Take GPT. It reads sentence like "The cat sat on the \_\_\_" and predicts next word. No human label needed. Next word in text *is* label. Algorithm manufactures billions of training examples from raw text for free. BERT masks random middle words and predicts them. Vision models like MAE mask image patches and predict missing pixels.

That is why GPT can exist without humans labeling trillions of tokens. Data labels itself. Self-supervised learning changed field from "need expensive labeled datasets" to "need huge piles of raw data." Big shift. Big consequences.

Difference from semi-supervised: semi-supervised needs *some* human labels. Self-supervised needs none. Supervision comes from data structure itself.

## Inductive Bias — Why Algorithms Disagree

**Inductive bias** confuses many people. It confused me for years. Then it clicked. It may be most important idea in machine learning.

Problem: spam detective saw three emails. Infinite theories can explain those three data points perfectly. Maybe spam = emails with word "free." Maybe spam = emails longer than 5 words. Maybe spam = emails sent on Tuesday. All score 100% on training data.

Detective must choose one theory. Choice rule — assumptions detective brings before seeing evidence — is **inductive bias**.

Every ML algorithm has inductive bias. Built into its DNA.

**Linear regression** assumes input-output relationship is straight line (or flat plane in higher dimensions). That is its bias. If true relationship curves, linear regression fails no matter how much data you throw at it. If relationship is roughly linear, bias helps — model will not hallucinate curves in noisy data.

**Decision trees** assume world can be split by axis-aligned cuts. "If income > 50K and age &lt; 30, approve." Each split runs parallel to one axis. If true boundary is diagonal across features, tree needs many splits to approximate it — like staircase drawing of diagonal line.

**Neural networks** assume output is hierarchical composition of simple functions. Layer one detects edges. Layer two combines edges into shapes. Layer three combines shapes into objects. Bias toward compositionality makes neural networks strong on images and language, where hierarchical structure exists.

Inductive bias is not weakness. It makes learning possible. Without bias, algorithm would need to see every possible input before predicting anything — defeating whole purpose. Detective with no prior instincts never solves case from limited evidence.

Wrong bias is worse than useless. Detective who assumes all crimes come from left-handed people sees fake confirmation everywhere and solves nothing. Choosing algorithm means choosing inductive bias that matches data structure. That is real model selection.

## The No Free Lunch Theorem

Inductive bias leads to key result in ML theory. In 1997, David Wolpert and William Macready proved **No Free Lunch Theorem**: averaged over *all* possible problems, every learning algorithm performs exactly same.

Let that sink in. No universally best algorithm. Algorithm that crushes spam problem may be mediocre on medical diagnosis and terrible on stock prediction. Not bad algorithm. Wrong inductive bias for those patterns.

Detective analogy scales. Imagine hundred detectives with different instincts. Detective A follows money. Detective B studies personal relationships. Detective C inspects physical evidence. Averaged across every possible crime in every possible universe, they solve same number of cases. For *your specific crime*, one wins hard — detective whose instincts match case structure.

Practical implication: no shortcut for model selection. You cannot read blog post saying "use XGBoost for everything" and stop there. You must test multiple algorithms on your data. You must bring domain knowledge, because domain knowledge helps guess which inductive bias matches problem *before* running experiments. Practitioner who understands problem structure beats practitioner who treats model selection like random search.

Deeper implication is tricky. Theorem says "no algorithm is special." Real-world problems are not sampled uniformly from all possible problems — they have structure, and exploiting structure is whole game. No Free Lunch is technically true, practically misleading, and therefore fascinating.

## The Vocabulary That Ties It All Together

Taxonomy done. Theory done. Next: terms that appear in every ML conversation. Spam filter grounds each one.

**Features** = inputs model sees. In spam filter, features might be word counts, link presence, sender domain, time of day. Usually written as `X` — matrix where each row is one email and each column is one feature. "Features," "inputs," and "predictors" all mean same thing.

**Target** = thing you predict. Spam or not-spam. Written as `y`. Target exists only in supervised settings. In unsupervised learning, no `y`. That is whole point.

**Loss function** measures model wrongness. Think detective score after each case: "I was this far off." In classification, common loss = **cross-entropy**, measuring how surprised model is by correct answer. In regression, common loss = **mean squared error** (MSE), average squared difference between predictions and reality. Training means finding settings that minimize loss. Wrong loss function makes model optimize wrong thing.

**Parameters** = values model learns during training. Neural network weights. Linear regression coefficients. Decision tree split thresholds. You do not set these by hand — algorithm finds them by minimizing loss.

**Hyperparameters** = values *you* set before training starts. Learning rate, number of trees, regularization strength. These are knobs you turn. Model cannot learn them itself — you choose them through experiments or cross-validation.

```python
from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier(
    n_estimators=200,   # hyperparameter — you chose this
    max_depth=10,       # hyperparameter — you chose this
)
clf.fit(X_train, y_train)
# clf.estimators_[0].tree_.threshold — parameter, the model learned this
# clf.estimators_[0].tree_.value     — parameter, the model learned this
```

Difference matters because failures differ. Bad parameters mean model did not train long enough or data was poor. Bad hyperparameters mean search space itself was wrong.

**Generalization** = model ability to perform well on data it never trained on. This is whole game. If spam filter memorizes training emails and fails on new ones, you built expensive lookup table, not learning system. Gap between training performance and test performance is top diagnostic in ML.

## When NOT to Use ML

Best ML engineers share one trait: they say "we don't need ML for this" fast.

Back at spam startup. CEO asks, "Can we use ML to block emails from blacklist domains?" That is hash-table lookup. Runs in microseconds. Hits 100% accuracy. Does not degrade silently. Wrapping it in ML would be slower, less reliable, harder to debug. ML should handle subtle patterns — spammers using legitimate domains, phishing emails that look real. Blacklist check? Plain if-statement.

ML earns place when patterns are too complex to hand-code, rules change over time, or data volume exceeds human intuition about drivers. Outside those conditions, simpler tools win. SQL query, regular expression, whiteboard flowchart — not lesser tools. Often right tools.

Ask three questions before using ML. Do you have enough labeled data — hundreds minimum, thousands for complex tasks? Is input-output relationship learnable, or just noise? Can anyone act on predictions? If output goes to dashboard nobody reads, you built expensive screensaver.

Production systems are often hybrids. Rules handle clear cases — blacklisted domains, transactions over hard limit, users who explicitly flagged something. ML handles ambiguous middle — emails that might be spam, transactions that feel unusual, users who might churn. Not ML failure. Proper ML use.

## The End-to-End ML Workflow

Spam startup grows. CEO wants real system — not three hand-labeled emails, but production model scoring every incoming email. We will build it and hit every workflow step in order you meet it.

Running example now switches to churn prediction for subscription service. Spam filter works for taxonomy, but churn shows full workflow — multiple data sources, feature engineering, class imbalance, time issues, deployment choices. Real-project stuff.

Treat workflow like recipe. Problem definition chooses what to cook. Data = ingredients. Feature engineering = prep work. Model = cooking technique. Evaluation = taste test. Deployment = serving guests. Analogy matters because most kitchen disasters happen during prep, not cooking. Same in ML.

### Problem Formulation — Choosing What to Cook

Leadership says: "We're losing subscribers. Can AI help?" That is business pain, not ML problem. Your job is translating it into question model can answer. Do this well or waste months. Many teams rush past it to start modeling.

Same concern can become very different ML problems:

| **Business question** | **ML framing** | **Output** |
|---|---|---|
| "Which customers will leave?" | Binary classification | Probability per customer |
| "How many days until they leave?" | Regression / survival analysis | A number |
| "Who should we call first?" | Learning to rank | Ordered list |
| "What kinds of customers do we have?" | Clustering | Group assignments |

Perfect classification model is useless if retention team really needs ranked call list sorted by expected lifetime value. Ask wrong question, build wrong system. Problem framing improves with experience, but never becomes automatic.

We choose: "For each active subscriber, predict probability of cancellation within next 30 days." Binary classification with calibrated probabilities. Specific. Actionable. Measurable.

Before code, run three feasibility checks. Any "no" means stop and fix. First: do you have labeled data? Need history showing who churned. Second: are features plausibly predictive? Login frequency, streaming hours, billing history, support tickets should correlate with churn. If all you have is names and email addresses, model will not help. Third: can anyone act on predictions? Retention team? Offer to make? Output with no action path = meal nobody eats.

Set baseline before any ML. Dumbest credible churn strategy: predict "no churn" for everyone. At 5% churn rate, that gives 95% accuracy and catches zero churners. Slightly smarter rule: flag anyone whose usage dropped more than 50% last month. Maybe 40% recall, 30% precision. ML model must beat these to deserve existence.

### Data Collection & Preparation — The Ingredients

Real ML data rarely lives in one clean table. You pull from billing, product analytics, CRM, and support databases, then join on shared key.

```python
import pandas as pd

billing = pd.read_csv("billing.csv")
usage   = pd.read_csv("usage.csv")
support = pd.read_csv("support_tickets.csv")

df = billing.merge(usage, on="customer_id").merge(support, on="customer_id")
print(f"{df.shape[0]} customers, {df.shape[1]} features")
```

Check missing values, duplicates, and impossible values — negative streaming hours, future dates. Do not overthink imputation. Median fill for numeric columns. Flag for categorical columns. Move on. Model is sturdier than clever imputation plan.

Check class balance immediately. If 7% of customers churn, dataset is imbalanced. That affects everything downstream — split strategy, metric choice, more. Then compare features by target. Hunt for features that separate classes.

```python
print(df["churned"].value_counts(normalize=True))
# 0    0.93
# 1    0.07  ← imbalanced

df.groupby("churned")["hours_streamed"].median()
# churned=0: 22.5 hours    churned=1: 4.1 hours  ← strong signal
```

Median gap — 22.5 versus 4.1 — says something before first model. Customers about to leave already stopped using product. Ingredients look good.

### Feature Engineering — The Prep Work

Cooking analogy matters most here. Raw onions, caramelized onions, and onion powder come from same ingredient but behave very differently. Feature engineering does same thing to data.

In classical ML — everything outside deep learning — feature engineering often matters more than model choice. Model sees numbers. Your job is making those numbers carry useful patterns.

```python
df["charge_per_hour"] = df["monthly_charge"] / (df["hours_streamed"] + 1)
df["usage_drop"] = (df["logins_last_30d"] < df["logins_prev_30d"]).astype(int)
df["high_support"] = (df["num_tickets"] >= 3).astype(int)
```

`charge_per_hour` captures human churn thought: "Am I paying a lot for something I barely use?" It turns domain knowledge into number model can learn from. Domain expert can hand you five features like this that beat hundred raw columns. That is why strong ML teams talk to business stakeholders before algorithms.

### Data Splitting — Setting Aside the Taste Test

Three sets. Three jobs. No exceptions.

| **Set** | **Typical size** | **Purpose** | **When you touch it** |
|---|---|---|---|
| **Training** | 60% | Model learns from this | Every training run |
| **Validation** | 20% | Tune hyperparameters, compare models | During development |
| **Test** | 20% | Final unbiased performance estimate | **Once. At the end.** |

Test set = sealed envelope. Open it once. Report number. That is estimate of real-world performance. Peek during development and optimize against it, and it stops being honest estimate. It becomes another validation set. Unbiased check gone.

```python
from sklearn.model_selection import train_test_split

features = ["monthly_charge", "payment_failures", "logins_last_30d",
            "hours_streamed", "num_tickets", "charge_per_hour",
            "usage_drop", "high_support"]
X, y = df[features], df["churned"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
```

`stratify=y` keeps roughly same 7% churn rate in each split. Without it, random chance can dump most churners into one split and starve another. Evaluation becomes meaningless.

### Model Training — The Cooking

Start with simplest reasonable model. Add complexity only when simplicity clearly fails.

For tabular classification, three models cover most cases. **Logistic regression** is fast, interpretable, and hard to overfit — first strong baseline after simple rule. **Random forest** handles non-linear relationships and noise — default tabular workhorse. **Gradient boosting** (XGBoost, LightGBM) often gives best accuracy on tabular data — use it when chasing last percentage points.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42), }
for name, model in models.items():
    X_fit = X_train_scaled if "Logistic" in name else X_train
    model.fit(X_fit, y_train)
```

Logistic regression needs scaled features because magnitude differences matter to it. Tree models do not care — they split on thresholds, so scale is irrelevant. This is inductive bias in practice: algorithm assumptions decide preprocessing needs.

For iterative models like gradient boosting, watch loss curves. Plot training loss and validation loss over iterations. If training loss keeps falling while validation loss rises, model is memorizing training set instead of learning general patterns. That is overfitting — central enemy. Stop earlier or cut complexity.

### Model Evaluation — The Taste Test

Accuracy is almost never right metric for real problems. If 5% of customers churn, model that always predicts "no churn" gets 95% accuracy while catching zero churners. That is not model. That is constant.

For churn, we care about **recall** (fraction of real churners caught) balanced against **precision** (fraction of flagged customers who truly churn). **F1 score** — harmonic mean of precision and recall — gives one number balancing both.

```python
from sklearn.metrics import classification_report, f1_score

results = {}
for name, model in models.items():
    X_ev = X_val_scaled if "Logistic" in name else X_val
    y_pred = model.predict(X_ev)
    results[name] = f1_score(y_val, y_pred)
    print(f"\n--- {name} (F1={results[name]:.3f}) ---")
    print(classification_report(y_val, y_pred, target_names=["No Churn", "Churn"]))
```

After choosing best model, do thing many teams skip: inspect errors. Pull false negatives — churners you missed. Shared pattern? Maybe all are on annual plans and training data has few annual-plan churners. Maybe holiday usage dip fooled model. Those findings feed straight back into feature engineering.

Error analysis is loop: inspect errors, guess why, engineer feature or collect more data, retrain, repeat. Experienced practitioners spend most time here — not hunting perfect algorithm, not tuning hyperparameters to third decimal, but staring at mistakes and asking "what does model still not know?"

When features, hyperparameters, and model choice are locked, evaluate on test set exactly once. If test performance is much worse than validation, something broke. Report test number honestly. That is why sealed envelope exists.

### Deployment & Monitoring — Serving the Dish

For most use cases, start with **batch scoring**: score active customers nightly, write results to database, generate call list each morning. Simpler to build. Simpler to debug. Usually enough. Move to real-time scoring — model behind API, scoring when customer hits cancellation page — only when latency demands it.

```python
import joblib

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", GradientBoostingClassifier(n_estimators=200, random_state=42))
])
pipe.fit(X_train, y_train)
joblib.dump(pipe, "churn_pipeline.joblib")
```

Save full pipeline — scaler plus model — as one artifact. In production, load one file and call `pipe.predict()`. No forgotten scaling. No wrong scaler. Pipeline *is* deployment artifact.

Deployment is not finish line. World changes. Competitor launches. Company changes pricing. Feature distributions shift and predictions quietly get worse. That is **model drift**. It will happen.

Monitor **input drift** (are feature distributions shifting?) and **output drift** (are predicted probabilities shifting?). When ground truth arrives — you learn who churned — compute real metrics and compare with training-time numbers. If metrics degrade, retrain on fresh data. Consider A/B testing: route 90% traffic to current model, 10% to challenger, and let outcomes decide.

## Data Leakage — The Silent Killer

I once shipped model with preprocessing leakage and missed it for weeks. Validation metrics looked great — too great, in hindsight. When bug surfaced, real performance was 8 points lower. That experience changed how I read every result.

**Data leakage** means model sees information unavailable in production. Leaky models look amazing in evaluation — 98% accuracy on hard problem! — then crash after deployment. It is top reason ML projects succeed in notebooks and fail in real world.

### Train-Test Contamination

Most direct form: same data point appears in both training and test. If customer has multiple rows — monthly snapshots, for example — random split can put January in training and February in test for same person. Model effectively saw answer already.

```python
# ❌ Customer #42 could end up in both splits
X_train, X_test = train_test_split(df, test_size=0.2, random_state=42)
```

```python
# ✅ Split by entity, not by row
customers = df["customer_id"].unique()
train_ids, test_ids = train_test_split(customers, test_size=0.2, random_state=42)
train_df = df[df["customer_id"].isin(train_ids)]
test_df  = df[df["customer_id"].isin(test_ids)]
assert len(set(train_df["customer_id"]) & set(test_df["customer_id"])) == 0
```

### Target Leakage

This one is subtle and brutal. Feature encodes target information unavailable at prediction time. Example: churn dataset includes `cancellation_reason`. That field fills only *after* user cancels. Using it as feature is circular — outcome predicts outcome.

Diagnostic: if accuracy looks too good to be true, it probably is. For every feature, ask: "Would I know this value when I need prediction?" If answer is no, drop it.

Real-world examples that burned experienced teams: hospital readmission model using discharge summary notes — written only for patients being discharged. Fraud model with `is_flagged` from older fraud system — near-direct label proxy. Loan default model using "number of collections calls" — collections happen after default, not before.

### Temporal Leakage

If data has time dimension, random splitting is wrong. Period. If predicting March churn, you cannot train on April data. April data does not exist at prediction time.

```python
# ❌ Random split on temporal data — model sees the future
X_train, X_test = train_test_split(df, test_size=0.2, random_state=42)
```

```python
# ✅ Time-based split — training is strictly in the past
df = df.sort_values("snapshot_date")
cutoff = "2024-07-01"
train_df = df[df["snapshot_date"] < cutoff]
test_df  = df[df["snapshot_date"] >= cutoff]
```

Same rule applies to feature engineering. If you compute "rolling 90-day average," make sure window stops at prediction date. Future observations sneaking into aggregation is easy.

### Preprocessing Leakage

This is sneakiest leakage. It happens when you fit preprocessing on full dataset before splitting.

```python
# ❌ Scaler sees test data during fitting
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)     # fit on EVERYTHING
X_train, X_test = train_test_split(X_scaled, test_size=0.2)
```

```python
# ✅ Fit on training data only
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
```

Same rule covers any preprocessing that learns statistics from data: mean imputation, target encoding for categoricals, PCA, variance-based feature selection, all of it. If fitting touches test data, you have leakage.

> **🚨 The Sneaky Part**
>
> Preprocessing leakage can inflate metrics by only 1-2%. Enough to pick wrong model or deploy with false confidence. Not enough to trigger obvious alarm. Silent bias. Structural fix: use Pipelines. Scikit-learn's `Pipeline` packages preprocessing and model into one object. Call `.fit()`, and it chains `fit_transform` on training data. Call `.predict()`, and it chains `transform` only. Use Pipeline correctly and leakage cannot sneak in.

### The Leakage Audit

Run this audit before trusting any result. Split before everything — no preprocessing, no EDA on test data, nothing touching test set before final evaluation. Ask time question for every feature: "Would I have this value when prediction happens?" Check entity overlap — if one entity can have many rows, split by entity, not row. Use time-based splits for temporal data. Use Pipelines to block preprocessing leakage structurally. Be suspicious of great results — if hard problem suddenly looks easy, audit for leakage before celebrating.

## Recall
1. What decides which of the three ML families a problem belongs to?
2. What is inductive bias, and what is the inductive bias of a decision tree?
3. What is the difference between parameters and hyperparameters?
4. Name the four kinds of data leakage in this section and one fix for preprocessing leakage.

<details><summary>Answers</summary>

1. The kind of evidence you have: labeled data (supervised), no labels (unsupervised), or an agent that gets rewards from an environment (reinforcement learning).
2. Inductive bias is the set of assumptions an algorithm brings before it sees data, which lets it choose one theory among many that fit. A decision tree assumes the world can be split by axis-aligned cuts.
3. Parameters are values the model learns during training (weights, coefficients, split thresholds). Hyperparameters are values you set before training (learning rate, number of trees, regularization strength).
4. Train-test contamination, target leakage, temporal leakage, and preprocessing leakage. Fit preprocessing on training data only, best done with a scikit-learn `Pipeline`.

</details>

## Related on BackpropBytes
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [04 Classical Machine Learning · Full syllabus](../syllabus/04-classical-machine-learning.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [186 — Feature engineering in SQL](../topics/186-feature-engineering-in-sql.html)
- [Missing data](../learn/32-missing-data.html)
