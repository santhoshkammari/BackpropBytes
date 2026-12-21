# MLOps

## Idea
MLOps keeps ML systems healthy after launch. Code, data and model all change, and models rot silently. This section grows a fraud model from a laptop notebook to an automated, governed platform.

## Picture
```mermaid
flowchart LR
    accTitle: MLOps
    accDescr: Flowchart: Notebook on laptop Level 0; Pipeline scripts prep, features, train, evaluate; CI/CD code CI, data CI, model CI; Continuous training calendar, volume, drift, ...
  A["Notebook on laptop<br/>Level 0"] --> B["Pipeline scripts<br/>prep, features, train, evaluate"]
  B --> C["CI/CD<br/>code CI, data CI, model CI"]
  C --> D["Continuous training<br/>calendar, volume, drift, performance"]
  D --> E["Feature store<br/>no training-serving skew"]
  E --> F["Orchestration and IaC<br/>Kubeflow, Terraform"]
  F --> G["Governance<br/>model card, audit trail"]
  G --> H["Platform<br/>Level 2, one-command deploy"]
```

MLOps sounded like DevOps in a lab coat — buzzwords and YAML. Then one morning, fraud detection model deployed three months prior was quietly approving fraudulent transactions at 2× expected rate. Nobody noticed. No alert fired. API returned valid JSON. Model rotted from inside, infrastructure had no way to tell. That morning, MLOps stopped being buzzword. Here is that dive.

**MLOps** — Machine Learning Operations — set of practices, tools, organizational patterns keeping ML systems healthy in production. Gained traction ~2018–2019 when orgs realized training good model = ~10% of work. Other 90%: versioning data, automating retraining, tracking experiments, governing model releases, keeping costs in check. Google formalized maturity framework (Levels 0–2) — now industry standard.

## The Notebook on a Laptop

Concrete example. You're first ML engineer at FraudShield, tiny fintech startup. Job: build fraud detection model. Assets: CSV of 50,000 transactions, laptop, Jupyter notebook.

Load data. Engineer features — amount, time since last purchase, merchant category. Train XGBoost model. 0.91 F1 on hold-out. Export pickle, wrap in Flask API, push container to production. Ship it.

```python
# FraudShield v1 — the entire "pipeline"
import pandas as pd
import xgboost as xgb
import pickle

df = pd.read_csv("transactions.csv")
X = df[["amount", "hours_since_last", "merchant_category"]]
y = df["is_fraud"]

model = xgb.XGBClassifier(max_depth=6, n_estimators=200)
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# Done. Copy to server. Go home.
```

Starting point for nearly every ML team. Works. For a while.

Three months pass. Transaction patterns shift — holiday shopping, new payment partner, evolving fraud strategies. Model knows nothing of this. Still deciding based on 3-month-old data. Insidious part: nothing breaks. API responds. Latency fine. Health check passes. Fraud approval rate creeps 3% → 7%, silently, like pipe leaking behind wall.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Over three months the fraud approval rate climbs from 3 percent to 7 percent while every health check still returns 200 OK."><title>Over three months the fraud approval rate climbs from 3 percent to 7 percent while every health check still returns 200 OK.</title><desc>The fraud approval rate more than doubles in three months, but every health check still passes.</desc>
<text class="h" x="16" y="22">The model rots, the checks stay green</text>
<text class="s ok" x="60" y="46" text-anchor="middle">200 OK</text>
<text class="s ok" x="187" y="46" text-anchor="middle">200 OK</text>
<text class="s ok" x="313" y="46" text-anchor="middle">200 OK</text>
<text class="s ok" x="440" y="46" text-anchor="middle">200 OK</text>
<line class="gr" x1="60" y1="60" x2="460" y2="60"/>
<line class="gr" x1="60" y1="135" x2="460" y2="135"/>
<path class="ln" d="M60,56 V210 H462"/>
<text class="s m" x="52" y="64" text-anchor="end">10%</text>
<text class="s m" x="52" y="139" text-anchor="end">5%</text>
<text class="s m" x="52" y="214" text-anchor="end">0%</text>
<path class="lw" d="M60,165 C200,163 320,140 440,105"/>
<circle class="fw" cx="60" cy="165" r="4"/><circle class="fw" cx="440" cy="105" r="4"/>
<text class="s wa" x="70" y="186">3% fraud approved</text>
<text class="s wa" x="436" y="94" text-anchor="end">7% fraud approved</text>
<text class="s m" x="60" y="230" text-anchor="middle">month 0</text>
<text class="s m" x="187" y="230" text-anchor="middle">1</text>
<text class="s m" x="313" y="230" text-anchor="middle">2</text>
<text class="s m" x="440" y="230" text-anchor="middle">3</text>
<text class="s m" x="16" y="256">No crash, no alert. Only the business number moves.</text>
</svg>
<figcaption>The fraud approval rate more than doubles in three months, but every health check still passes.</figcaption>
</figure>

Story starts here. Not with tools and platforms — with pain of model that quietly stops doing its job.

## Why Models Rot — The Three Moving Parts

Traditional software: version one artifact — code. Specific Git commit → specific binary. Binary misbehaves → look at code diff. One axis.

ML: version three entangled artifacts — **code**, **data**, **models**. Each changes independently. Each affects output. Interactions create combinatorial nightmare for debugging.

At FraudShield: colleague pushes code change normalizing amounts differently. Data pipeline ingests new payment partner with different merchant category encoding. Production model trained before either change. Three axes, all shifting at once.

```yaml
# What you need to reconstruct ANY model in production
experiment:
  code_version: "git:a3f8c21"          # training script commit
  data_version: "dvc:v2.3.1"          # exact dataset snapshot
  model_version: "registry:fraud-v7"   # trained artifact
  config:
    learning_rate: 0.01
    max_depth: 6
    n_estimators: 200
    feature_set: "v3_with_velocity"
  environment:
    python: "3.11.4"
    xgboost: "2.0.3"
    random_seed: 42

# Miss ANY of these → irreproducible results
# Change ANY of these → potentially different model behavior
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Code version, data version and config with environment all feed into one trained model version. Data is the axis teams often do not version."><title>Code version, data version and config with environment all feed into one trained model version. Data is the axis teams often do not version.</title><desc>A model in production is the product of code, data and config together, and data is the part most teams forget to version.</desc>
<defs><marker id="b1505a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Three things make one model</text>
<rect class="bx" x="16" y="40" width="210" height="52" rx="6"/>
<text x="28" y="61">code</text><text class="s mono m" x="28" y="80">git:a3f8c21</text>
<rect class="bxw" x="16" y="106" width="210" height="52" rx="6"/>
<text x="28" y="127">data</text><text class="s mono m" x="28" y="146">dvc:v2.3.1</text>
<text class="s wa" x="214" y="127" text-anchor="end">often skipped</text>
<rect class="bx" x="16" y="172" width="210" height="52" rx="6"/>
<text x="28" y="193">config + env</text><text class="s mono m" x="28" y="212">seed 42, xgboost 2.0.3</text>
<path class="ln" d="M226,66 L294,114" marker-end="url(#b1505a)"/>
<path class="ln" d="M226,132 H294" marker-end="url(#b1505a)"/>
<path class="ln" d="M226,198 L294,150" marker-end="url(#b1505a)"/>
<rect class="bxa" x="296" y="100" width="168" height="64" rx="6"/>
<text class="h" x="380" y="126" text-anchor="middle">model</text>
<text class="s mono" x="380" y="148" text-anchor="middle">registry:fraud-v7</text>
<text class="s wa" x="380" y="190" text-anchor="middle">miss any one:</text>
<text class="s wa" x="380" y="208" text-anchor="middle">cannot rebuild it</text>
<text class="s m" x="16" y="244">Change any one and the model may act differently.</text>
</svg>
<figcaption>A model in production is the product of code, data and config together, and data is the part most teams forget to version.</figcaption>
</figure>

Code tracked by Git. Models saved as files. Simple. But *data* is the problem. Nobody commits 50GB dataset to Git. Nobody thinks it should be versioned. Data shift changes model behavior more than any code change. Unlike code diff, can't eyeball data diff to spot what went wrong.

Why three-axis problem differs from traditional software:

| **Dimension** | **Traditional Software** | **ML System** |
|---|---|---|
| **What changes** | Code | Code + Data + Model |
| **Testing** | Deterministic — pass or fail | Statistical — thresholds and distributions |
| **Build output** | A binary, a container | A model artifact + serving config + feature schema |
| **How it degrades** | Crashes or returns wrong output | Silently gets worse over time |
| **Rollback** | Deploy previous version | Which version? Code? Data? Model? All three? |
| **Root cause** | Usually in the code diff | Often in data nobody committed anywhere |

'Silently gets worse' row keeps ML engineers up at night. Web app works or doesn't. Model can drop 92% → 74% precision while returning valid HTTP 200s. Nothing crashes. Nothing alerts. Requests once classified correctly now wrong — system looks healthy from every angle traditional monitoring checks.

Traditional software = light switch — on or off, tell by looking. ML in production = dimmer switch with no markings. Always producing *some* light. Question: is it producing *enough*? Requires different instruments to answer.

## From Notebook to Pipeline

FraudShield, after the rot: model degraded. Boss wants to know what happened. Can't reproduce training run — no data version, no random seed, no record of which features used (notebook has six cells of commented-out experiments). Next version must be reproducible, automated, self-aware.

Notebook → production pipeline happens in stages. Think restaurants. Home cook makes excellent meal — maybe better than any restaurant. Can't make it consistently for 200 people per night. Can't train someone else. Can't trace off flavor to specific ingredient from specific supplier. Restaurant kitchen solves this via standardization: written recipes, consistent suppliers, mise en place, quality checks before plating.

MLOps = restaurant kitchen for ML. Notebook = home cooking. Both produce meals. One scales.

Break notebook into reproducible stages:

```text
# Instead of one giant notebook, four scripts that form a pipeline
#
# 1. data_prep.py    — fetch data, validate schema, version snapshot
# 2. feature_eng.py  — compute features, log feature statistics
# 3. train.py        — train model, log params + metrics + artifacts
# 4. evaluate.py     — compare to production model, run quality gates
#
# Each script reads from the previous stage's output.
# Each script logs what it did.
# Together, they form a pipeline that can be triggered
# by a human, a cron job, or a monitoring alert.
```

Decomposition isn't glamorous. Hardest engineering — take thing that works in one context (laptop, notebook, your head) and make it work in another (server, schedule, someone else's head). Foundation everything else builds on. Without it, CI/CD, continuous training, orchestration are theater.

## CI/CD for ML — Three Pipelines, Not One

Traditional CI/CD: test code, build binary, deploy container. One pipeline, one artifact, one axis. ML needs three pipelines — three axes.

**Code CI** — familiar. Every commit triggers linting, unit tests, integration tests. Runs in minutes. Deterministic — pass or fail. At FraudShield: validates feature engineering handles edge cases (nulls, negative amounts, midnight timezone boundaries), training script doesn't crash on valid input.

**Data CI** — most teams skip it, causes most pain. New data arrives (new payment partner, schema migration, backfill) → validate against expected schemas, statistical distributions, freshness constraints before touching training pipeline. Witnessed: upstream Postgres schema change silently broke production fraud model for 11 days. Column wasn't missing — renamed. Pipeline filled NULLs. Model trained on NULLs, learned feature didn't matter. Data CI catches this on day one.

**Model CI** — unique to ML. Trains candidate model, evaluates against quality gates, compares to production champion. Takes hours (GPU training). Tests are *statistical*, not deterministic. Model doesn't pass or fail — better or worse by some margin of some metric on some population slice.

Three pipelines in single GitHub Actions workflow:

```yaml
# .github/workflows/ml_cicd.yml
name: FraudShield ML CI/CD

on:
  push:
    branches: [main]
  schedule:
    - cron: '0 6 * * 1'  # weekly retrain trigger

jobs:
  code-ci:                    # Pipeline 1: minutes
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: iterative/setup-cml@v2
      - run: |
          pip install -r requirements.txt
          ruff check src/
          pytest tests/unit/ -x
          pytest tests/integration/ -x

  data-ci:                    # Pipeline 2: minutes
    runs-on: ubuntu-latest
    needs: code-ci
    steps:
      - run: |
          python -m data_checks.validate \
            --source s3://fraudshield/features/latest/ \
            --schema schemas/features_v3.json \
            --check-nulls --check-distributions \
            --reference s3://fraudshield/features/baseline/

  model-ci:                   # Pipeline 3: hours
    runs-on: [self-hosted, gpu]
    needs: data-ci
    steps:
      - run: python train.py --config configs/prod.yaml
      - run: |
          python evaluate.py \
            --candidate outputs/model_latest/ \
            --champion models:/fraud-detector/Production \
            --min-f1 0.82 \
            --max-latency-p99-ms 100 \
            --check-slices region,device_type
      - run: |
          # CML: post metrics as a PR comment
          cml comment create report.md
```

<figure class="dg">
<svg viewBox="0 0 460 420" role="img" aria-label="A push to main or the weekly cron starts code CI, then data CI, then model CI on a GPU runner; CML posts the metrics as a pull request comment."><title>A push to main or the weekly cron starts code CI, then data CI, then model CI on a GPU runner; CML posts the metrics as a pull request comment.</title><desc>Three pipelines run in order: fast code checks, fast data checks, then slow statistical model checks on a GPU.</desc>
<defs><marker id="b1505b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1505c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="110" y="14" width="240" height="38" rx="6"/>
<text class="s" x="230" y="38" text-anchor="middle">push to main / Monday 06:00 cron</text>
<path class="la" d="M230,52 V76" marker-end="url(#b1505c)"/>
<rect class="bxa" x="60" y="78" width="340" height="60" rx="6"/>
<text class="h" x="74" y="101">1. code CI</text><text class="s m" x="388" y="101" text-anchor="end">minutes</text>
<text class="s" x="74" y="124">ruff, unit tests, integration tests</text>
<path class="la" d="M230,138 V164" marker-end="url(#b1505c)"/>
<text class="s m" x="240" y="156">needs: code-ci</text>
<rect class="bxa" x="60" y="166" width="340" height="60" rx="6"/>
<text class="h" x="74" y="189">2. data CI</text><text class="s m" x="388" y="189" text-anchor="end">minutes</text>
<text class="s" x="74" y="212">schema, nulls, drift vs baseline</text>
<path class="la" d="M230,226 V252" marker-end="url(#b1505c)"/>
<text class="s m" x="240" y="244">needs: data-ci</text>
<rect class="bxw" x="60" y="254" width="340" height="78" rx="6"/>
<text class="h" x="74" y="277">3. model CI</text><text class="s wa" x="388" y="277" text-anchor="end">hours, GPU</text>
<text class="s" x="74" y="300">train candidate, compare to champion</text>
<text class="s mono" x="74" y="320">F1 ≥ 0.82 · p99 ≤ 100 ms · slices</text>
<path class="la" d="M230,332 V358" marker-end="url(#b1505c)"/>
<rect class="bxo" x="90" y="360" width="280" height="40" rx="6"/>
<text class="s" x="230" y="385" text-anchor="middle">CML posts metrics as a PR comment</text>
<text class="s m" x="230" y="416" text-anchor="middle">a failed stage stops the ones below it</text>
</svg>
<figcaption>Three pipelines run in order: fast code checks, fast data checks, then slow statistical model checks on a GPU.</figcaption>
</figure>

**CML** (Continuous Machine Learning), built by DVC team, bridges ML experiments and PR workflows — posts training metrics, plots, model comparisons directly as PR comments. Instead of checking dashboards, answer appears in code review. Small change. Team behavior shifts dramatically — model quality becomes part of review ritual, not afterthought.

Data CI catches more real issues than code CI. Code bugs are loud — crash, throw exceptions, fail tests. Data bugs are quiet. Feature always between 0–1 starts showing values up to 100 because upstream system changed units. Model doesn't crash. Trains on garbage, produces garbage, politely.

## Continuous Training

No analog in traditional software: **Continuous Training** (CT). Regular DevOps: code deployed, stays deployed until new push. ML: model's *environment* changes even when code doesn't. Customer behavior shifts. Fraud patterns evolve. Seasonality hits. World moves, model stands still.

CT = automatically retrain models when world shifts enough to matter. Key word: automatically — triggered by evidence model is becoming stale, not by cron job someone forgot about.

FraudShield triggers, roughly by sophistication:

**Calendar trigger** — retrain every Monday 6am. Crude but effective start. Model never more than week old. Downside: wastes GPU hours when data unchanged, no protection from Wednesday drift.

**Data volume trigger** — retrain when 100,000 new labeled transactions accumulate. Ties retraining to actual new information. Assumes all new data equally informative — often isn't.

**Drift trigger** — retrain when monitoring detects feature or prediction distributions shifted beyond threshold. Gold standard. Retrains when model *needs* it. Challenge: defining 'shifted enough' — too sensitive → daily retrains on noise, too loose → miss real drift.

**Performance trigger** — retrain when live metrics (precision, recall, fraud dollar loss) degrade below threshold. Most direct signal, slowest — needs enough traffic to measure drop with statistical confidence.

Most teams start with calendar trigger, graduate to drift only when calendar visibly fails. Fine. Important thing: have *any* automated retraining. Alternative — someone remembering to retrain — is most common single point of failure in ML systems.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Timeline from Monday to the next Monday. Drift starts Wednesday. The drift trigger fires soon after, the performance trigger later, and the calendar trigger only next Monday, five days late. The volume trigger fires when 100k labels arrive, drift or not."><title>Timeline from Monday to the next Monday. Drift starts Wednesday. The drift trigger fires soon after, the performance trigger later, and the calendar trigger only next Monday, five days late. The volume trigger fires when 100k labels arrive, drift or not.</title><desc>The drift trigger reacts first, the performance trigger needs time to measure, and the calendar trigger can be days late.</desc>
<text class="h" x="16" y="22">When each trigger fires after Wednesday drift</text>
<path class="lw dash" d="M200,40 V246"/>
<text class="s wa" x="194" y="52" text-anchor="end">drift starts</text>
<line class="gr" x1="120" y1="84" x2="460" y2="84"/>
<line class="gr" x1="120" y1="134" x2="460" y2="134"/>
<line class="gr" x1="120" y1="184" x2="460" y2="184"/>
<line class="gr" x1="120" y1="234" x2="460" y2="234"/>
<text x="16" y="89">calendar</text>
<text x="16" y="139">volume</text>
<text x="16" y="189">drift</text>
<text x="16" y="239">performance</text>
<circle class="fm" cx="120" cy="84" r="6"/><circle class="fw" cx="400" cy="84" r="6"/>
<path class="lw" d="M200,74 H400"/>
<text class="s wa" x="300" y="68" text-anchor="middle">waits 5 days</text>
<circle class="fm" cx="300" cy="134" r="6"/>
<text class="s m" x="300" y="122" text-anchor="middle">100k new labels</text>
<circle class="fo" cx="225" cy="184" r="6"/>
<text class="s ok" x="234" y="172">shift above threshold</text>
<circle class="fa" cx="340" cy="234" r="6"/>
<text class="s ac" x="340" y="222" text-anchor="middle">enough traffic to see the drop</text>
<path class="ln" d="M120,252 H460"/>
<text class="s m" x="120" y="270" text-anchor="middle">Mon</text>
<text class="s m" x="200" y="270" text-anchor="middle">Wed</text>
<text class="s m" x="400" y="270" text-anchor="middle">Mon</text>
<text class="s m" x="460" y="286" text-anchor="end">time →</text>
</svg>
<figcaption>The drift trigger reacts first, the performance trigger needs time to measure, and the calendar trigger can be days late.</figcaption>
</figure>

## Feature Stores in Production

FraudShield grown. Five features now: amount, hours since last purchase, merchant category, account age, velocity (tx count in last hour). First four: straightforward lookups. Velocity: treacherous.

Training: compute velocity by counting rows in Pandas DataFrame grouped by user. Fast, correct, retrospective. Serving: transaction arrives real-time, need velocity *right now* from live stream. Write second implementation — Redis counter that increments per transaction, expires after hour.

Two implementations of same feature. Two chances to get it subtly wrong.

They *will* diverge. Pandas counts transaction in window, Redis doesn't. One uses UTC, other uses server local timezone. One rounds to nearest hour, other uses rolling 60- min window. Each impl 'correct' in its own context. Model trained on one definition, serving with another. That gap: **training-serving skew**.

Shipped model where training velocity averaged 4.2 and serving velocity averaged 3.8 — training used closed interval (≤), serving used open interval (<). Performance dropped 6%. Took two weeks to find cause. Feature stores eliminate that two weeks.

A **feature store**: single definition per feature, computed once, served to both training and inference. Write logic once. Materializes into two stores: **offline store** (data warehouse or filesystem) for training — needs historical values with point-in-time correctness; **online store** (Redis, DynamoDB) for serving — needs low-latency lookups.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Before: velocity is coded twice, in Pandas with a closed window for training (average 4.2) and in Redis with an open window for serving (average 3.8), causing a 6 percent drop. After: one feature definition feeds an offline store for training and an online store for serving."><title>Before: velocity is coded twice, in Pandas with a closed window for training (average 4.2) and in Redis with an open window for serving (average 3.8), causing a 6 percent drop. After: one feature definition feeds an offline store for training and an online store for serving.</title><desc>Two hand-written versions of one feature drift apart; a feature store computes it once and serves it to both training and inference.</desc>
<defs><marker id="b1505d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1505e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Before: the same feature, coded twice</text>
<rect class="bxw" x="16" y="36" width="214" height="52" rx="6"/>
<text x="28" y="57">velocity in Pandas</text>
<text class="s mono" x="28" y="77">window ≤ 60 min</text>
<rect class="bxw" x="250" y="36" width="214" height="52" rx="6"/>
<text x="262" y="57">velocity in Redis</text>
<text class="s mono" x="262" y="77">window &lt; 60 min</text>
<path class="lw" d="M123,88 V110" marker-end="url(#b1505d)"/>
<path class="lw" d="M357,88 V110" marker-end="url(#b1505d)"/>
<rect class="bx" x="46" y="112" width="154" height="34" rx="6"/>
<text class="s" x="123" y="134" text-anchor="middle">training: avg 4.2</text>
<rect class="bx" x="280" y="112" width="154" height="34" rx="6"/>
<text class="s" x="357" y="134" text-anchor="middle">serving: avg 3.8</text>
<text class="s wa" x="240" y="170" text-anchor="middle">training-serving skew: performance −6%</text>
<line class="gr" x1="16" y1="186" x2="464" y2="186"/>
<text class="h" x="16" y="212">After: a feature store</text>
<rect class="bxa" x="130" y="226" width="220" height="40" rx="6"/>
<text x="240" y="251" text-anchor="middle">one feature definition</text>
<path class="la" d="M190,266 L130,292" marker-end="url(#b1505e)"/>
<path class="la" d="M290,266 L350,292" marker-end="url(#b1505e)"/>
<rect class="bxo" x="16" y="294" width="214" height="54" rx="6"/>
<text x="28" y="315">offline store</text>
<text class="s" x="28" y="336">point-in-time, training</text>
<rect class="bxo" x="250" y="294" width="214" height="54" rx="6"/>
<text x="262" y="315">online store</text>
<text class="s" x="262" y="336">Redis, fast, serving</text>
</svg>
<figcaption>Two hand-written versions of one feature drift apart; a feature store computes it once and serves it to both training and inference.</figcaption>
</figure>

```python
# Feast feature definition — written once, used everywhere
# feast_repo/features.py

from feast import Entity, Feature, FeatureView, FileSource
from feast.types import Float64, Int64
from datetime import timedelta

user = Entity(name="user_id", join_keys=["user_id"])

transaction_features = FeatureView(
    name="user_transaction_features",
    entities=[user],
    ttl=timedelta(hours=2),
    schema=[
        Feature(name="tx_amount_avg_1h", dtype=Float64),
        Feature(name="tx_count_1h", dtype=Int64),
        Feature(name="hours_since_last_tx", dtype=Float64),
    ],
    source=FileSource(
        path="s3://fraudshield/features/user_tx_features.parquet",
        timestamp_field="event_timestamp",
    ),
)

# Training: feast.get_historical_features(entity_df, features)
#   → returns point-in-time correct feature values
#
# Serving:  feast.get_online_features(entity_rows, features)
#   → returns latest feature values, low latency
#
# Same definition. Same logic. No skew.
```

**Feast** — most widely adopted open-source feature store. Python-native, any cloud storage backend. Critical guarantee: point-in-time joins — 'what were user's features at 2pm Tuesday?' returns values as they existed then, no future leakage into training data. That leakage is how models look great offline and fail in production — model cheated by peeking at future.

**Tecton** — commercial alternative. Adds real-time feature computation (streaming transforms), built-in drift monitoring, tighter production serving integration. Trade-off: cost and lock-in. For teams running dozens of models, self-managing Feast overhead outweighs Tecton price.

Need feature store? Not day one. Three features, one model = over-engineering. Moment you maintain two copies of same feature logic — one for training, one for serving — you have the problem feature stores solve. FraudShield hit that point at model three.

## ML Pipeline Orchestration

FraudShield's four scripts work. Running them in order means someone types four commands, waits, checks output, decides to proceed. That person becomes bottleneck. Person goes on vacation — nobody retrains model.

**Orchestrator**: runs pipeline stages in order, handles retries, manages dependencies, provides visibility into running/succeeded/failed. Stage manager for theater — doesn't act, but without it nobody knows when to enter or exit.

Orchestrator landscape crowded. Dozen+ viable options. Three categories that matter:

**General-purpose orchestrators** — **Apache Airflow**, **Prefect**, **Dagster**. Built for data engineering, adapted for ML. Airflow = most widely deployed, full stop. DAG of Python tasks. Prefect and Dagster = modern alternatives — better DX, better error handling, more Pythonic — but smaller ecosystems. Already using Airflow for data pipelines? Use it for ML too. One orchestrator hard enough. Two is torture.

**ML-native orchestrators** — **Kubeflow Pipelines**, **ZenML**. Understand ML concepts natively: experiment tracking, model registries, data versioning, GPU scheduling. Kubeflow runs on Kubernetes — maximum control, requires Kubernetes expertise. Learning curve steep. Teams spend 3 months setting up before first ML pipeline. For on-prem or hybrid-cloud, or existing Kubernetes users: most flexible option.

**Managed cloud orchestrators** — **Vertex AI Pipelines** (GCP), **SageMaker Pipelines** (AWS), **Azure ML Pipelines**. Trade flexibility for convenience — cloud provider manages infra. Vertex AI built on Kubeflow, hides Kubernetes. SageMaker tightly integrated with AWS. Downside: cloud lock-in. ML pipelines on SageMaker → migrating to GCP is rewrite, not migration.

```python
# Kubeflow Pipeline for FraudShield — the ML-native approach
# Each step is a container. Kubeflow handles orchestration.

from kfp import dsl

@dsl.pipeline(name="fraudshield-training")
def training_pipeline(data_version: str, config_path: str):

    data_prep = data_prep_op(data_version=data_version)

    feature_eng = feature_eng_op(
        input_data=data_prep.outputs["prepared_data"]
    )

    train = train_op(
        features=feature_eng.outputs["features"],
        config=config_path,
    ).set_gpu_limit(1)    # request one GPU for training

    evaluate = evaluate_op(
        candidate=train.outputs["model"],
        champion="models:/fraud-detector/Production",
        min_f1=0.82,
    )

    # Only register if evaluation passes
    with dsl.Condition(evaluate.outputs["passed"] == "true"):
        register_op(model=train.outputs["model"], stage="staging")
```

FraudShield pragmatic path: start with GitHub Actions. Past 5 models → Prefect or Dagster. 20+ models + GPU scheduling + multi-team isolation + on-prem → Kubeflow or managed platform. Don't buy fanciest orchestrator before outgrowing simplest.

## Infrastructure as Code for ML

FraudShield growing. Need GPU instances, Redis cluster for online feature store, S3 for data versioning, Kubernetes for serving. Engineer sets this up by clicking AWS console → infra exists only in their memory. Breaks at 3am: nobody can reconstruct. Need staging environment: nobody knows what to replicate.

**Infrastructure as Code** (IaC) treats infra same as app code: defined in files, version controlled, reviewed in PRs, applied by machines. **Terraform** (HashiCorp) — dominant tool. Declarative HCL: describe what you want, Terraform creates it. **Pulumi** — alternative, write infra in actual languages (Python, TypeScript) instead of custom DSL.

```hcl
# Terraform for FraudShield's ML training infrastructure
# terraform/ml_training.tf

resource "aws_instance" "training_gpu" {
  ami           = "ami-0123456789"   # Deep Learning AMI
  instance_type = "p3.2xlarge"       # V100 GPU
  key_name      = "fraudshield-ml"

  root_block_device {
    volume_size = 200   # GB — training data + checkpoints
  }

  tags = {
    Name        = "fraudshield-training"
    Environment = "production"
    Team        = "ml"
    CostCenter  = "ml-training"      # for cost tracking
  }
}

resource "aws_s3_bucket" "model_artifacts" {
  bucket = "fraudshield-model-artifacts"
  versioning { enabled = true }      # every model version preserved
}

resource "aws_elasticache_cluster" "feature_store" {
  cluster_id      = "fraudshield-features"
  engine          = "redis"
  node_type       = "cache.r6g.large"
  num_cache_nodes = 2
}

# terraform apply — infrastructure appears
# terraform destroy — infrastructure disappears
# git log terraform/ — complete history of every infra change
```

Terraform state file tracks what Terraform thinks exists in cloud. When it drifts from reality (someone clicked console), results are entertaining in bad ways. Required discipline: *never* touch infra manually once Terraform manages it. Every change: code → review → `terraform apply`.

ML infra more heterogeneous than typical app infra. Need GPU machines for training (intermittent, expensive), CPU machines for serving (constant, cheap), data warehouse for offline features, key-value store for online features, object store for model artifacts. IaC defines all in one place — spin up for training, tear down expensive parts when done. Tear-down alone cuts GPU bills 60–80%.

## Model Governance and Compliance

FraudShield processing transactions for bank. Compliance team wants answers: which model approved disputed transaction? What data was it trained on? Who approved it for production? When last retrained? Can we reproduce decision?

Not abstract. In regulated industries — finance, healthcare, insurance, hiring — legal requirements. EU AI Act (2024): high-risk AI systems need documented risk assessments, audit trails, human oversight, conformity assessments *before* deployment. Article 12 mandates automatic event logging — legal mandate for logging good MLOps already demands.

**Model governance**: practices making these questions answerable. Built on everything so far — experiment tracking answers 'what data and config produced this model', model registry answers 'who approved it and when', CI/CD answers 'what tests did it pass'.

Artifact tying it together: **model card** — structured document (Google, 2019) accompanying every model, answering questions regulator, auditor, or downstream consumer would ask:

```yaml
# model_card.yaml — travels with every model artifact
model_details:
  name: "FraudShield Transaction Classifier"
  version: "v7"
  owner: "ml-team@fraudshield.com"
  created: "2024-11-15T06:30:00Z"

training_details:
  data_version: "dvc:v2.3.1"
  data_size: 1_200_000 transactions
  date_range: "2024-01-01 to 2024-10-31"
  code_commit: "git:a3f8c21"
  training_duration: "2h 14m"
  hardware: "1x NVIDIA V100"

performance:
  overall:
    f1: 0.847
    precision: 0.812
    recall: 0.884
  slices:
    domestic:       { f1: 0.871, n: 1_000_000 }
    international:  { f1: 0.764, n: 200_000 }
    high_value:     { f1: 0.832, n: 50_000 }

limitations:
  - "Lower performance on international transactions"
  - "Not evaluated on transactions below $1"
  - "Training data does not include crypto transactions"
ethical_considerations:
  - "Model was evaluated for demographic parity across age groups"
  - "No significant disparate impact detected (ratio > 0.8)"

approval:
  approved_by: "jane.doe@fraudshield.com"
  approval_date: "2024-11-15"
  review_ticket: "MLOPS-1234"
```

Model card isn't formality. Document that lets you sleep when regulator calls. Lets new team member understand what model does, where it came from, known weaknesses — without reverse-engineering training code.

Done well, model governance isn't extra work — natural byproduct of good MLOps. Already tracking experiments, versioning data, running quality gates → model card is script pulling from existing metadata. Not doing those things → model card is painful manual exercise, which signals MLOps foundations need work.

## Cost Management — FinOps for ML

Story: left four p3.8xlarge instances running over long weekend. Four machines, four V100 GPUs each. ~$24/hr per machine. Three-day weekend: ~$6,900. Manager understanding. Finance team: less so.

ML workloads expensive: combine worst cloud billing properties. Need expensive specialized hardware (GPUs, high-memory machines), run for long durations, spike hard then idle between experiments. Traditional FinOps needs ML-specific extensions.

Biggest lever: **spot instances** (AWS: spot; GCP: preemptible VMs; Azure: low-priority VMs). Excess capacity sold at 60–90% discount. Catch: provider can reclaim with 2- min notice. Workable for ML training — training checkpoints. Instance reclaimed → restart from last checkpoint on new spot instance.

```python
# SageMaker managed spot training — saves 60-70%
import sagemaker
from sagemaker.estimator import Estimator

estimator = Estimator(
    image_uri="fraudshield-training:latest",
    instance_type="ml.p3.2xlarge",
    instance_count=1,
    role="SageMakerExecutionRole",
    use_spot_instances=True,          # the money-saving flag
    max_run=3600,                     # max training time: 1 hour
    max_wait=7200,                    # max wait for spot capacity: 2 hours
    checkpoint_s3_uri="s3://fraudshield/checkpoints/",
)
# If spot gets reclaimed, SageMaker restarts from last checkpoint.
# Your training code needs to support loading from checkpoints —
# that's the only requirement.
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Training on spot instance A saves checkpoints. The provider reclaims the instance with two minutes notice, so only the work since the last checkpoint is lost. Instance B resumes from that checkpoint. Spot costs 10 to 40 percent of the on-demand price."><title>Training on spot instance A saves checkpoints. The provider reclaims the instance with two minutes notice, so only the work since the last checkpoint is lost. Instance B resumes from that checkpoint. Spot costs 10 to 40 percent of the on-demand price.</title><desc>Reclaiming a spot machine only costs the work since the last checkpoint, and the hour price is 60 to 90 percent lower.</desc>
<defs><marker id="b1505f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Spot training with checkpoints</text>
<text x="16" y="66">spot A</text>
<rect class="bxa" x="90" y="50" width="200" height="24" rx="3"/>
<rect class="bxw" x="290" y="50" width="40" height="24" rx="3"/>
<text class="s wa" x="310" y="42" text-anchor="middle">lost</text>
<path class="ln" d="M150,50 V82 M210,50 V82 M290,50 V82"/>
<text class="s m" x="150" y="98" text-anchor="middle">ckpt</text>
<text class="s m" x="210" y="98" text-anchor="middle">ckpt</text>
<text class="s m" x="290" y="98" text-anchor="middle">ckpt</text>
<path class="lw" d="M330,42 V84"/>
<text class="s wa" x="340" y="58">reclaimed,</text>
<text class="s wa" x="340" y="74">2 min notice</text>
<path class="ln dash" d="M290,104 V132 H338" marker-end="url(#b1505f)"/>
<text class="s m" x="282" y="126" text-anchor="end">load last ckpt</text>
<text x="16" y="150">spot B</text>
<rect class="bxa" x="340" y="134" width="124" height="24" rx="3"/>
<text class="s ac" x="402" y="178" text-anchor="middle">resumes</text>
<line class="gr" x1="16" y1="196" x2="464" y2="196"/>
<text class="h" x="16" y="222">Price per hour</text>
<text class="s" x="16" y="250">on-demand</text>
<rect class="bx" x="100" y="238" width="300" height="18"/>
<text class="s m" x="408" y="252">100%</text>
<text class="s" x="16" y="280">spot</text>
<rect class="bxo" x="100" y="268" width="30" height="18"/>
<rect class="bxo dash" x="130" y="268" width="90" height="18"/>
<text class="s ok" x="228" y="282">10–40%</text>
</svg>
<figcaption>Reclaiming a spot machine only costs the work since the last checkpoint, and the hour price is 60 to 90 percent lower.</figcaption>
</figure>

Other levers that matter:

**Auto-shutdown** — tear down GPU instances moment training finishes. Sounds trivial. Number of teams running idle GPU clusters 'just in case' is staggering. IaC helps: CI/CD pipeline provisions instance, runs training, destroys instance in same workflow.

**Right-sizing** — not every job needs A100. FraudShield XGBoost: CPU instance with enough memory faster and cheaper than GPU — XGBoost GPU not always faster for tabular data. Profile first, provision second.

**Cost tagging** — tag every resource with team, project, purpose. Without tags: monthly bill is single number nobody can decompose. With tags: Team A $4K training, Team B $2K serving, $3K orphaned cluster. Boring. Prerequisite for every other cost optimization.

**Kubecost** or **Run:ai** — on Kubernetes: GPU-level cost attribution and scheduling optimization. Run:ai pools GPUs across teams, fractionates them (half GPU to small job). Most Kubernetes clusters: 15–30% GPU utilization. Run:ai claims to push above 80%.

## MLOps Maturity Levels

Google published MLOps maturity framework — industry standard. Three levels: 0 through 2. Real teams sit between levels, not neatly on one. Useful because: shared vocabulary for where team is and where it's going.

**Level 0 — Manual process.** Where FraudShield started. Data scientist trains in notebook, exports pickle, hands to engineer. No automation, no versioning, no monitoring. Retrained 'when someone remembers.' Experiments in cells named `model_v2_final_FINAL_v3.pkl`. Reproducibility depends on right notebook still being open.

Telling sign of Level 0: model deployed by one person. That person leaves → nobody knows how to retrain it.

**Level 1 — ML pipeline automation.** Training automated through pipeline (FraudShield four-stage). Retraining on schedule or trigger. Experiments tracked in MLflow or Weights & Biases. Model registry provides staging → production promotion workflow. But *pipeline itself* still manually managed — changing pipeline code = edit scripts, test locally, deploy by hand.

Telling sign of Level 1: models deploy automatically, pipeline changes require human to SSH and update cron job.

**Level 2 — CI/CD pipeline automation.** Pipeline treated as software artifact. Pipeline code, model code, configs go through CI/CD — automated testing, review, deployment. CI for pipelines, not only models. Monitoring feeds back automatically: drift → retraining, performance degradation → alerts and rollbacks. Full loop — data ingestion, training, evaluation, deployment, monitoring, retraining — minimal human intervention.

Telling sign of Level 2: data distribution shift Tuesday night → retraining midnight → new model passes quality gates 3am → deployed 4am → team learns in morning Slack standup.

| **Capability** | **Level 0** | **Level 1** | **Level 2** |
|---|---|---|---|
| Training | Manual (notebook) | Automated pipeline | Automated pipeline with CI/CD |
| Deployment | Manual handoff | Automated (model) | Automated (model + pipeline) |
| Monitoring | None | Basic metrics | Full observability, auto-alerts |
| Retraining | "When someone remembers" | Schedule or data event | Drift-triggered, automatic |
| Experiment tracking | Notebook cells | MLflow or W&B | MLflow/W&B + registry + governance |
| Reproducibility | Hope | Mostly (pinned envs) | Full (code + data + config versioned) |
| Models in production | 1–2 | 3–10 | 10+ |

Honest assessment: ~70% of teams at Level 0, ~25% at Level 1, ~5% genuinely at Level 2. Not failure — Level 0 appropriate for one or two models and small team. Over-investing in MLOps with two models: waste. Under-investing with twenty: chaos. Maturity level should match operational complexity, not conference talk aspiration.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bar chart: about 70 percent of teams are at Level 0, 25 percent at Level 1, 5 percent at Level 2. Level 0 is manual with 1 to 2 models, Level 1 automates training with 3 to 10 models, Level 2 automates the pipeline too with 10 or more models."><title>Bar chart: about 70 percent of teams are at Level 0, 25 percent at Level 1, 5 percent at Level 2. Level 0 is manual with 1 to 2 models, Level 1 automates training with 3 to 10 models, Level 2 automates the pipeline too with 10 or more models.</title><desc>Most teams are at Level 0, and that is fine while they run only one or two models.</desc>
<text class="h" x="16" y="22">Where teams sit (share of teams)</text>
<text x="16" y="62">Level 0</text>
<rect class="bxw" x="110" y="46" width="224" height="22"/>
<text class="s" x="342" y="62">~70%</text>
<text class="s m" x="110" y="86">manual notebook · 1–2 models</text>
<text x="16" y="128">Level 1</text>
<rect class="bxa" x="110" y="112" width="80" height="22"/>
<text class="s" x="198" y="128">~25%</text>
<text class="s m" x="110" y="152">automated training · 3–10 models</text>
<text x="16" y="194">Level 2</text>
<rect class="bxo" x="110" y="178" width="16" height="22"/>
<text class="s" x="134" y="194">~5%</text>
<text class="s m" x="110" y="218">CI/CD for the pipeline · 10+ models</text>
<text class="s m" x="16" y="244">Pick the level that fits how many models you run.</text>
</svg>
<figcaption>Most teams are at Level 0, and that is fine while they run only one or two models.</figcaption>
</figure>

## Team Structures — Who Builds What

FraudShield grown from 1 to 12 ML engineers. Question shifts from 'can we build a model?' to 'how do 12 people not trip over each other?' Distinction between **ML platform teams** and **product ML teams** becomes critical.

**Product ML team** (applied ML team): builds models solving specific business problems. At FraudShield: fraud detection, chargeback prediction, merchant risk scoring. Cares about feature engineering, model architecture, business metrics. Wants fast iteration on model quality.

**ML platform team** (MLOps team, ML infra team): builds tools and infra that product ML teams use. Builds feature store, model registry, CI/CD pipelines, training infra, monitoring dashboards. Cares about developer experience, reliability, scalability. Goal: product ML teams ship models without touching infra.

Like chef vs. kitchen designer. Chef creates dishes. Kitchen designer builds workspace letting chefs create efficiently. Both essential. Neither does the other's job well.

Typical evolution:

**Phase 1 (1–5 ML engineers)** — everyone does everything. Train models, build pipelines, manage infra. No platform team — not enough infra to justify one. Fine. Premature specialization = overhead without benefit.

**Phase 2 (5–15 ML engineers)** — pain accumulates. Every engineer reinventing same deployment script, debugging same Kubernetes issues, building own experiment tracking. One or two engineers gravitate toward infra work. Organic emergence of platform team.

**Phase 3 (15+ ML engineers)** — platform team formalized. Owns shared infra: feature store, model registry, CI/CD templates, training clusters, monitoring. Product ML teams = customers. Success measured not by models shipped but by how fast product teams ship models.

Most common anti-pattern: 20 ML engineers, no platform team. Every product team builds own deployment pipeline, own monitoring, own feature engineering. Result: 12 different deployment methods, none documented, 40–60% of engineering time taxed by infra that could be shared.

Second most common: platform team builds beautiful internal ML platform nobody uses — never talked to product teams about actual needs. Best platform teams spend first month pairing with product ML engineers, feeling pain firsthand, building thing that eliminates most time-consuming step. Usually deployment. Sometimes feature serving. Rarely what platform team expected.

## Platform Engineering for ML

ML platform: internal product built by platform team for product ML teams. Self-service tools, templates, abstractions. ML engineer goes from 'trained model' → 'serving production traffic with monitoring and rollback' without filing ticket or waiting for platform engineer.

At maturity, FraudShield ML platform might look like:

```yaml
# What an ML engineer interacts with — the platform abstraction
# fraudshield_ml_platform.yaml

model:
  name: "chargeback-predictor"
  version: "auto"                    # platform assigns version

training:
  script: "src/train.py"
  config: "configs/chargeback.yaml"
  resources:
    gpu: 1
    memory: "32Gi"
  data_source: "feast://user_transaction_features"

evaluation:
  min_f1: 0.78
  check_slices: ["region", "merchant_type"]
  compare_to: "production"           # must beat current prod model

deployment:
  strategy: "canary"                 # 5% → 25% → 100%
  canary_duration: "2h"
  rollback_on: "f1 < 0.75"
  serving:
    max_latency_p99_ms: 80
    min_replicas: 2
    max_replicas: 10

monitoring:
  drift_check: "daily"
  retrain_trigger: "drift_score > 0.15"

# `ml deploy chargeback-predictor` — one command.
# The platform handles: containerization, registry,
# Kubernetes deployment, canary rollout, monitoring setup,
# model card generation, and governance audit trail.
```

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The engineer writes a short YAML file saying what they want. The command ml deploy hands it to the platform, which builds the container, registers the model, deploys on Kubernetes, sets up monitoring and writes the model card. Rollout is a canary at 5, then 25, then 100 percent, rolled back if F1 drops below 0.75."><title>The engineer writes a short YAML file saying what they want. The command ml deploy hands it to the platform, which builds the container, registers the model, deploys on Kubernetes, sets up monitoring and writes the model card. Rollout is a canary at 5, then 25, then 100 percent, rolled back if F1 drops below 0.75.</title><desc>One config file and one command; the platform does the build, rollout, monitoring and paperwork.</desc>
<defs><marker id="b1505g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">You say what, the platform does how</text>
<rect class="bxa" x="16" y="38" width="150" height="132" rx="6"/>
<text class="s mono" x="28" y="60">platform.yaml</text>
<text class="s" x="28" y="84">gpu: 1</text>
<text class="s" x="28" y="104">min_f1: 0.78</text>
<text class="s" x="28" y="124">strategy: canary</text>
<text class="s" x="28" y="144">drift_check: daily</text>
<path class="la" d="M166,104 H260" marker-end="url(#b1505g)"/>
<text class="s mono ac" x="214" y="96" text-anchor="middle">ml deploy</text>
<rect class="bx" x="262" y="38" width="202" height="132" rx="6"/>
<text class="s" x="274" y="60">build container</text>
<text class="s" x="274" y="84">register model</text>
<text class="s" x="274" y="108">deploy on Kubernetes</text>
<text class="s" x="274" y="132">set up monitoring</text>
<text class="s" x="274" y="156">write model card</text>
<line class="gr" x1="16" y1="190" x2="464" y2="190"/>
<text class="h" x="16" y="214">Canary rollout (share of traffic)</text>
<path class="ln" d="M40,310 H440"/>
<rect class="bxo" x="60" y="300" width="80" height="10"/>
<rect class="bxo" x="180" y="270" width="80" height="40"/>
<rect class="bxo" x="300" y="230" width="80" height="80"/>
<text class="s" x="100" y="292" text-anchor="middle">5%</text>
<text class="s" x="220" y="262" text-anchor="middle">25%</text>
<text class="s" x="340" y="254" text-anchor="middle">100%</text>
<path class="la" d="M144,298 L176,284" marker-end="url(#b1505g)"/><path class="la" d="M264,264 L296,250" marker-end="url(#b1505g)"/>
<text class="s wa" x="40" y="332">F1 &lt; 0.75 at any step: roll back</text>
</svg>
<figcaption>One config file and one command; the platform does the build, rollout, monitoring and paperwork.</figcaption>
</figure>

Power of abstraction: ML engineer specifies *what*, not *how*. No Kubernetes, Terraform, or Prometheus knowledge needed. Platform translates intent into infra. Same pattern that made Heroku revolutionary (2010) and Vercel popular today. Best ML platforms feel like that — describe model, requirements, quality bar, platform does rest.

Building this platform is multi-year investment. Nobody starts here. Earn your way: manual (Level 0) → automate individual steps (Level 1) → automate the automation (Level 2) → abstract behind developer-friendly interface. Each step motivated by real pain, not aspirational architecture diagrams.

## Recall
1. Which three artifacts must ML version, versus one in traditional software?
2. What are the three CI pipelines for ML?
3. List the four continuous training triggers.
4. What is the telling sign of each Google MLOps maturity level?

<details><summary>Answers</summary>

1. Code, data and models. Traditional software versions only code.
2. Code CI (lint, unit and integration tests, minutes), Data CI (schema, distribution and freshness checks, minutes), and Model CI (train candidate, quality gates, compare to champion, hours).
3. Calendar trigger, data volume trigger, drift trigger, and performance trigger.
4. Level 0: one person deploys the model. Level 1: models deploy automatically but pipeline changes need a human. Level 2: drift triggers retraining and deployment overnight with no human action.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [12 MLOps · Full syllabus](../syllabus/12-mlops.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
