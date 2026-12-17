# MLOps

## Idea
MLOps keeps ML systems healthy after launch. Code, data and model all change, and models rot silently. This section grows a fraud model from a laptop notebook to an automated, governed platform.

## Picture
```mermaid
flowchart LR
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

## Feature Stores in Production

FraudShield grown. Five features now: amount, hours since last purchase, merchant category, account age, velocity (tx count in last hour). First four: straightforward lookups. Velocity: treacherous.

Training: compute velocity by counting rows in Pandas DataFrame grouped by user. Fast, correct, retrospective. Serving: transaction arrives real-time, need velocity *right now* from live stream. Write second implementation — Redis counter that increments per transaction, expires after hour.

Two implementations of same feature. Two chances to get it subtly wrong.

They *will* diverge. Pandas counts transaction in window, Redis doesn't. One uses UTC, other uses server local timezone. One rounds to nearest hour, other uses rolling 60- min window. Each impl 'correct' in its own context. Model trained on one definition, serving with another. That gap: **training-serving skew**.

Shipped model where training velocity averaged 4.2 and serving velocity averaged 3.8 — training used closed interval (≤), serving used open interval (<). Performance dropped 6%. Took two weeks to find cause. Feature stores eliminate that two weeks.

A **feature store**: single definition per feature, computed once, served to both training and inference. Write logic once. Materializes into two stores: **offline store** (data warehouse or filesystem) for training — needs historical values with point-in-time correctness; **online store** (Redis, DynamoDB) for serving — needs low-latency lookups.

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
