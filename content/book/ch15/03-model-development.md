# Model Development

## Idea
Model development is one loop you run many times: baseline, track, reproduce, tune, register, evaluate, test online, document. This section follows a churn model through that loop.

## Picture
```mermaid
flowchart LR
  A["Baseline<br/>rule, then logistic regression"] --> B["Experiment tracking<br/>MLflow, Weights and Biases"]
  B --> C["Reproducibility<br/>seeds, pinned env, Docker"]
  C --> D["Hyperparameter search<br/>Optuna TPE, Ray Tune ASHA"]
  D --> E["Model registry<br/>None, Staging, Production"]
  E --> F["Offline evaluation<br/>temporal split, backtest, bootstrap"]
  F --> G["Online test<br/>shadow, canary, A/B"]
  G --> H["Model card and docs"]
  H -->|"retrain"| B
```

Every few weeks, same mess: folder full of checkpoints named `model_final.pt`, `model_final_v2.pt`, `model_ACTUALLY_final.pt`. Could not tell which one was best, which hyperparameters made it, or whether training data matched current data. Building on quicksand does not ship models. Here dive.

Model development takes "I have data and problem" to "I have model safe to ship." Messy middle of machine learning. Lives between textbook diagrams and polished blog-post metrics. Involves experiment tracking, reproducibility, hyperparameter optimization, model registries, versioning, A/B testing, offline evaluation, baseline models, and documentation. Sounds like separate topics. In practice, one loop. Run it dozens or hundreds of times before shipping.

## The Baseline Nobody Wants to Build

Scenario: subscription music streaming service called TuneKeep. Need predict which users cancel subscription next month. Have 50,000 users, 18 months of behavioral data, and business mandate: "Build something that catches churners so we can send them offers."

Temptation: go straight to interesting model. Gradient-boosted trees. Neural network. Something with "attention" in name. Without baseline, no idea whether sophisticated model is good or whether coin flip does same job.

**Baseline model** = dumbest thing that could work. For TuneKeep: "if user hasn't listened to any music in last 14 days, predict churn." No machine learning. One feature. On historical data, rule catches 41% of churners with 67% precision. That is floor. Everything else gets measured against it.

Next baseline is simplest statistical model that learns from data. Logistic regression with three features: days since last listen, total listening hours last month, and number of playlist additions.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

baseline = LogisticRegression()
baseline.fit(X_train[["days_since_listen", "hours_last_month", "playlist_adds"]], y_train)
y_pred = baseline.predict(X_val[["days_since_listen", "hours_last_month", "playlist_adds"]])

print(f"Baseline F1: {f1_score(y_val, y_pred):.3f}")
# Output: Baseline F1: 0.583
```

0.583 F1. Not spectacular. But now we have number. Every future model must beat 0.583 to earn existence. Anything below that bar is noise pretending to be signal.

Early in career, I skipped baselines because they felt like wasted time. Wrong. Baselines anchor work and stop self-deception. Teams can spend months tuning complex model, then learn three-line rule matched performance. Baseline catches that in one afternoon.

Baseline limit is obvious. We picked three features by gut feel, and logistic regression assumes linear decision boundary. Need way to explore more features and more complex models without losing track of trials. That means experiment tracking.

## Experiment Tracking: The Lab Notebook You Wish You'd Started Earlier

Monday: train baseline. Friday: 47 experiments done — different feature sets, models, hyperparameters. One hit 0.72 F1. Which one? What learning rate? What features? What data version?

If we cannot answer those questions, we cannot reproduce best result. If we cannot reproduce it, we cannot ship it. Cannot even prove it happened.

**Experiment tracker** records everything about each training run — inputs, configuration, outputs — so you can reconstruct any result later. Think lab notebook for chemist. Ours must also track data version, code version, environment, and run conditions. ML needs all of it.

Most people log hyperparameters, final metrics, model checkpoints. Production tracking logs more: data version (hash or DVC pointer to exact data slice), code version (git commit SHA, not "I think I used feature\_v3 branch"), environment (library versions, GPU model, CUDA version), and training wall time. Need full context. Results differ across GPU architectures, and 2% accuracy gain may not justify 10x compute.

### MLflow

Most widely adopted open-source experiment tracker. You self-host it. You own data. It connects to broader ecosystem with model registry and serving. Good choice for teams that care about data sovereignty or work in air-gapped environments.

Here is TuneKeep experiment tracking with MLflow. Each `with mlflow.start_run()` block is one experiment — one row in lab notebook.

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

mlflow.set_experiment("tunekeeper-churn")

with mlflow.start_run(run_name="rf_v1_engagement_features"):
    mlflow.log_params({
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "feature_set": "v2_with_engagement",
        "data_version": "d4a8e3f",       # hash of training CSV
        "code_version": "abc1234",        # git SHA
    })

    model = RandomForestClassifier(n_estimators=200, max_depth=10,
                                   min_samples_leaf=5,
                                   class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)

    mlflow.log_metrics({
        "f1": f1_score(y_val, y_pred),
        "precision": precision_score(y_val, y_pred),
        "recall": recall_score(y_val, y_pred),
        "train_time_seconds": elapsed,
    })
    mlflow.sklearn.log_model(model, "model")
```

`mlflow.set_experiment` groups all TuneKeep churn runs together. Inside run, `log_params` captures full configuration — model hyperparameters, data version, code version. `log_metrics` records results. `log_model` saves trained artifact so we can load and serve it later without hunting for forgotten pickle file.

Power is not any single logged value. Power is combination. Three weeks later, if someone asks why we chose Random Forest with engagement features over gradient-boosted model with behavioral features, we pull up both runs, compare side by side, and point at numbers. No guessing. No "I think."

### Weights & Biases

MLflow is reliable workhorse. **Weights & Biases** (W&B) is dashboard-heavy option. Hosted service — SaaS by default, self-hosted for enterprise — with real-time visualization, automatic sweep plots, and rich media logging (images, audio, custom plots) beside loss curves. Strong choice for deep learning when you want to watch sample predictions evolve during training.

```python
import wandb

wandb.init(project="tunekeeper-churn", name="lstm_v1",
           config={"model": "lstm", "lr": 1e-3, "batch_size": 64,
                   "hidden_dim": 128, "data_version": "d4a8e3f"})

for epoch in range(50):
    train_loss = train_one_epoch(model, train_loader)
    val_loss, val_f1 = evaluate(model, val_loader)

    wandb.log({"train_loss": train_loss, "val_loss": val_loss,
               "val_f1": val_f1, "epoch": epoch})

wandb.finish()
```

Interface difference is real. With MLflow, you query experiment store and build comparisons yourself. With W&B, you open browser and comparison dashboards already exist — interactive, filterable, shareable, commentable.

Many production teams use both. W&B handles interactive exploration during development. MLflow model registry handles formal handoff to deployment. Different tools for different lifecycle stages. Running both often costs less than choosing wrong.

But experiment tracking means nothing if we cannot reproduce logged result. Harder than it sounds.

## Reproducibility: Same Code, Same Data, Different Results

First time I ran same training script twice and got different F1 scores, I assumed mistake. Wrong. Script was correct. Data was identical. Hyperparameters were frozen. But model initialized weights randomly, data loader shuffled batches differently, dropout masked different neurons, and GPU used non-deterministic algorithm for one matrix operation. Four invisible coin flips. Each changed final result by fraction of a percent.

For TuneKeep, this matters. If best model scored 0.72 on Monday but 0.70 on Wednesday with same code and data, we cannot tell whether last week's "improvement" was real or random-seed luck.

**Reproducibility** means controlling every randomness source so same inputs produce same outputs. Three layers. Each harder than last.

**Layer 1: Seeds.** Every library that uses randomness has seed — starting value for pseudorandom number generator. Pin all of them.

```python
import torch, numpy as np, random

def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

`cudnn.deterministic = True` forces GPU to use deterministic algorithms for operations like convolutions. Cost: speed. Without it, cuDNN picks fastest algorithm, which sometimes uses non-deterministic reductions. `benchmark = False` disables cuDNN auto-tuner, which otherwise may pick different algorithms for different input sizes across runs.

Even then, some CUDA operations — like `atomicAdd`, used inside many scatter and gather operations — stay inherently non-deterministic because floating-point addition order depends on thread scheduling. `torch.use_deterministic_algorithms(True)` makes PyTorch error instead of silently returning non-deterministic results. Some operations have no deterministic implementation at all. You learn that at runtime.

**Layer 2: Environment pinning.** Even with seeds locked, same code on NumPy 1.24 versus 1.26 can produce different results because internal implementations change. Fix: freeze entire software environment.

```text
# Pin exact versions — not >=, not ~=, exact ==
# requirements.txt
torch==2.1.0
numpy==1.24.3
scikit-learn==1.3.2
pandas==2.1.4
```

This works for libraries, but not operating system, GPU driver, or CUDA toolkit version. Need third layer.

**Layer 3: Docker.** Docker container bundles everything — OS, drivers, Python version, every library — into one reproducible image. Think photograph of whole computing environment, frozen in time.

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y python3.10 python3-pip
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . /app
WORKDIR /app
ENTRYPOINT ["python3", "train.py"]
```

`FROM nvidia/cuda:12.1.0` pins exact CUDA version. Base image is tagged, not `:latest`. Requirements file uses exact versions. Build image, push it to registry, tag it with experiment ID, and we can recreate exact training environment months or years later.

Cost-benefit line between "pin everything in Docker" and "pin seeds and requirements, accept small variations" depends on context. For model comparison during development, seeds plus pinned libraries is usually enough. Variations stay smaller than real model differences. For regulatory environments where you must prove exact reproducibility, Docker is floor, not ceiling.

With reproducibility handled, new problem appears. TuneKeep Random Forest has hyperparameters — `n_estimators`, `max_depth`, `min_samples_leaf` — and we picked them by gut feel. Better combination may exist. But five hyperparameters with ten possible values each means 100,000 combinations. Need smarter search.

## Hyperparameter Optimization: Searching Smarter

**Hyperparameter** = setting chosen before training begins — learning rate, tree depth, regularization strength. **Parameter** = value model learns from data, like neural-network weights. **Hyperparameter optimization** (HPO) finds hyperparameter combination that gives best performance.

Naive approach is **grid search**: define value grid for each hyperparameter and try every combination. For TuneKeep, `max_depth` in [5, 10, 15] and `n_estimators` in [100, 200, 500] gives 9 combinations. Manageable. Add `min_samples_leaf` in [1, 5, 10], `learning_rate` in [0.01, 0.1, 0.3], and `subsample` in [0.7, 0.8, 1.0], and now we have 243 combinations. Curse of dimensionality hits hyperparameter search too.

**Random search** improves this by sampling randomly from ranges. Bergstra and Bengio showed in 2012 that random search often beats grid search with same compute budget. Reason: in most problems, one or two hyperparameters matter far more than rest. Grid search wastes budget on unimportant ones. Random search is more likely to explore important ones.

But both approaches are blind. They do not learn from previous trials. If last 20 experiments showed learning rates below 0.001 always perform poorly, grid and random search still keep trying them.

### Optuna and the TPE Algorithm

**Optuna** is Python library for hyperparameter optimization that learns from its own history. Default algorithm, **TPE** (Tree-structured Parzen Estimator), works like this.

Imagine 30 trials already ran. TPE splits results into two groups: "good" trials (top 20% by validation score) and "bad" trials (rest). Then it asks: what do hyperparameters of good trials look like? What do hyperparameters of bad trials look like? For each hyperparameter, it fits one probability distribution for good results and another for bad results. Next trial samples from good distribution, then checks whether sample is much more likely under good distribution than bad one. That ratio — good likelihood divided by bad likelihood — guides search.

Beauty of this approach: it models what works without modeling whole objective surface. It does not try to predict exact score for each configuration. It only separates likely-good configurations from likely-bad ones. That distinction is easier to learn. That is why TPE works well even with few trials.

Here is TuneKeep version:

```python
import optuna
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
    }
    model = GradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    return f1_score(y_val, model.predict(X_val))

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)

print(f"Best F1: {study.best_value:.3f}")
print(f"Best params: {study.best_params}")
```

`log=True` on learning rate tells Optuna to sample on logarithmic scale. That means 0.001 to 0.01 gets as much attention as 0.01 to 0.1. Without it, search spends most budget in 0.1–0.3 range, which dominates linear scale but covers only small part of useful space.

After 100 trials, Optuna finds 0.74 F1. That beats hand-tuned 0.72 without us making next-trial decisions manually.

### Ray Tune and Early Stopping

When each trial takes hours — deep learning model, for example — running 100 sequentially hurts. **Ray Tune** helps with two ideas: parallelism and early stopping.

Parallelism is simple: Ray distributes trials across multiple GPUs or machines. Scheduler is important part. Ray Tune's **ASHA** (Asynchronous Successive Halving Algorithm) starts many trials with small resource budget — say, 5 epochs each. After 5 epochs, it checks results and kills bottom half. Survivors get 10 more epochs. Kill bottom half again. Continue until few trials remain with full training budget.

Insight: model that performs terribly after 5 epochs rarely becomes best model after 50 epochs. Cut losers early, and ASHA explores more configurations with same total compute. In practice, it can evaluate 10x more configurations than naive approach on same GPU budget.

"Asynchronous" means trials do not wait for each other. If trial 17 finishes first 5 epochs while trial 3 is still on epoch 2, ASHA can decide trial 17 immediately. This keeps GPU utilization high and avoids idle time common in synchronous approaches.

Subtlety: ASHA assumes relative ranking between trials stays stable during training. If model A is worse than model B after 5 epochs, ASHA assumes A stays worse after 50 epochs. Usually true for same architecture with different hyperparameters. Can fail when architectures have very different learning dynamics. Large model may start slow and overtake small model later. Trust early stopping only when learning curves do not cross much in your domain.

## The Model Registry: Where Models Go to Grow Up

Optuna sweep found good configuration. Final model is trained. Next problem: where to put it. Not laptop file. Need central place where model is versioned, carries metadata, and moves through promotion stages toward production.

**Model registry** is for trained models what Git is for source code. Every registered model gets name, version number, and lifecycle stage. Standard flow looks like this:

`None → Staging → Production → Archived`

When we first register TuneKeep churn model, it enters as version 1, stage "None." It exists, but nobody trusts it yet. After offline evaluation passes, we promote it to "Staging." That means candidate for production, still under test. After it survives A/B test, we promote it to "Production." When newer version replaces it, we move it to "Archived."

```python
import mlflow

# Register the model from our best experiment run
model_uri = f"runs:/{best_run_id}/model"
registered = mlflow.register_model(model_uri, "tunekeeper-churn-predictor")

# Promote to staging after offline eval passes
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="tunekeeper-churn-predictor",
    version=registered.version,
    stage="Staging"
)
```

Each version carries metadata: which experiment run produced it, what data it trained on, what evaluation metrics it got, who promoted it, and when. This is audit trail. Six months later, when model behaves oddly and someone asks "what changed?", registry answers: version 3 reached production on March 15 after passing A/B test with 2.1% lift in retention, trained on January-through-February data.

**Model versioning** is more nuanced than code versioning. With code, version 2 strictly replaces version 1. You do not run both at once. With models, you often run multiple versions in parallel during A/B tests, or serve different versions to different user segments. Registry must support that: query which versions are in production, roll back if new one underperforms, and keep old versions around instead of deleting them.

Hard rule: **never overwrite model artifact.** Every version is immutable once registered. If you need retraining, register new version. Sounds wasteful until rollback day, when model you need has been overwritten by failing one. Immutable artifacts are insurance.

Registry gives reliable place to store and promote models. But "Staging" needs evidence. That evidence comes from offline evaluation, and offline evaluation strategies are not equal.

## Offline Evaluation: Measuring What Matters Before Anyone Sees It

**Offline evaluation** means measuring model quality on held-out data before exposing it to real users. Cheap. Fast. Primary feedback loop during development. Also deceptive, because gap between "good offline" and "good in production" can be huge.

Classic approach is random train/test split. Shuffle data, hold out 20%, train on rest, measure on held-out part. Fine for many problems. Dangerously misleading for TuneKeep.

Reason: data is temporal. Users who churned in January behave differently from users who churned in June because product changed, competitor launched, and macroeconomic conditions shifted. Random split mixes January churners into training set and June churners into test set. Model trains on future before predicting past. This is **temporal leakage** — time-ordered data leakage — and it inflates offline metrics beyond what production will ever reach.

Fix: **temporal split**. Train on everything before cutoff date. Test on everything after it.

```python
# Temporal split: train on Jan-Oct, test on Nov-Dec
cutoff = "2024-10-31"
train_df = df[df["snapshot_date"] <= cutoff]
test_df  = df[df["snapshot_date"] > cutoff]
```

Single temporal split gives one estimate. Need stronger picture? Use **backtesting** — also called rolling-window or expanding-window validation. Simulate deployment in March, then April, then May, retraining each time on all data available up to that point.

```python
# Expanding window backtest
months = ["2024-03", "2024-04", "2024-05", "2024-06", "2024-07"]
for test_month in months:
    train = df[df["month"] < test_month]
    test  = df[df["month"] == test_month]
    model.fit(train[features], train["churned"])
    score = f1_score(test["churned"], model.predict(test[features]))
    print(f"Test month {test_month}: F1 = {score:.3f}")
```

If performance stays stable across all five windows, confidence in generalization goes up. If it swings wildly — 0.74 in March, 0.61 in May, 0.73 in July — model may be sensitive to seasonal patterns or distribution shifts. Understand why before shipping.

Another early trap: Model A scores 0.72 F1. Model B scores 0.74 F1. Is B better? Maybe. With test set of 2,000 examples, that 0.02 gap might be noise. **Paired bootstrap test** helps: resample test set thousands of times, compute metric difference each time, and check whether difference consistently favors B.

```python
import numpy as np

def paired_bootstrap(y_true, preds_a, preds_b, metric_fn, n_boot=10000):
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = np.random.choice(n, size=n, replace=True)
        diff = metric_fn(y_true[idx], preds_b[idx]) - metric_fn(y_true[idx], preds_a[idx])
        diffs.append(diff)
    p_value = np.mean(np.array(diffs) <= 0)
    return {"mean_diff": np.mean(diffs), "p_value": p_value}
```

If p-value is above 0.05, difference is not statistically significant. Do not claim victory on 0.02 improvement without this check. "New model is better" sounds strong on slide deck. "New model is 0.02 better and confidence interval includes zero" sounds weaker. Same result. Only one is honest.

Offline metrics tell us whether model learned something useful. They do not tell us whether users notice or whether business metric moves. For that, put model in front of real people.

## A/B Testing: Letting Users Vote

**A/B test** splits live traffic between two models — current production model (control, "A") and new candidate (treatment, "B") — and measures which one wins on business metric. For TuneKeep, metric might be 30-day retention among users who received "stay" offer, because churn model exists to target those offers at right people.

Mechanics look simple: randomly assign 90% of users to old model and 10% to new one. Serve predictions. Wait. Measure.

Pitfalls still wreck teams. Three mistakes appear again and again.

**Peeking.** You check dashboard daily. Day 3 shows 4% lift with p < 0.05. You celebrate and ship. Problem: repeated checking and stopping at first significance massively inflates false positive rates. Check every day for 14 days, and effective false positive rate is closer to 25% than 5%. Fix: decide sample size upfront based on minimum effect size you care about, then do not look until enough data arrives.

**Wrong randomization unit.** If you randomize by request instead of by user, same user might see model A on Monday and model B on Tuesday. Experience gets contaminated by both models, and outcomes cannot be attributed cleanly. Always randomize by entity whose behavior you measure — users here.

**Running too short.** Some effects need time to appear. Recommendation model may show no short-term click-through-rate difference, but over three weeks better model can increase session length because users develop trust in recommendations. Stop after four days, and you miss it.

Before full A/B test, many teams run **shadow deployment**: new model receives live traffic and produces predictions, but users never see them. Production model still serves all real responses. This lets you compare new and old predictions on real data, catch crashes and latency issues, and validate that nothing breaks without risking user experience. Dress rehearsal before opening night.

After shadow deployment looks clean, **canary release** exposes new model to tiny traffic fraction — say, 1%. Monitor closely. If metrics hold, ramp to 5%, then 10%, then 50%, then 100%. Graduated rollout limits blast radius if something goes wrong. Bridge between "offline metrics look good" and "serve everyone."

Progression — shadow → canary → full A/B test → rollout — is standard path from "model exists" to "model serves all users." Each stage adds confidence and limits risk.

## Model Cards and Documentation: The README for Your Model

This catches many teams off guard. Model works. It passed offline evaluation. It survived A/B test. It is in production. Six months later, new team member asks: "What does this model do? What data was it trained on? Where does it fail?" Nobody answers confidently, because person who trained it left company and experiment logs show metrics without context.

**Model card**, proposed by Margaret Mitchell and collaborators at Google in 2019, is structured document that accompanies trained model — README for model instead of codebase. Reason: as ML models move into sensitive contexts like hiring, lending, and content moderation, people making deployment decisions must understand what model does and where it fails, even if they did not build it.

Model card for TuneKeep churn predictor would include:

**Model details:** GradientBoostingClassifier, trained January 2024, version 3, by retention team. Input: 23 user behavioral features from last 30 days. Output: probability of churn in next 30 days.

**Intended use:** Prioritize retention offers for users likely to churn. Not for automated account termination or pricing decisions.

**Training data:** 50,000 TuneKeep users, Jan 2023 – Oct 2023. Class balance: 12% churners, 88% retained. Minority class handled during training with class\_weight="balanced".

**Evaluation results:** F1 = 0.74, precision = 0.71, recall = 0.77 on Nov–Dec 2023 temporal holdout. Segment breakdown: power users (F1 = 0.81), casual listeners (F1 = 0.68), free-tier users (F1 = 0.59).

**Limitations and failure modes:** Performs poorly on users with fewer than 7 days of activity history (cold-start problem). Does not account for external factors like competitor launches or credit card expiration. Without retraining, performance degrades by ~3% F1 per month.

**Ethical considerations:** Model uses listening behavior and engagement metrics, not demographic data. But engagement patterns correlate with age and income; disparate impact across demographic groups has not been formally tested.

Last section is one most teams skip. Also most important. Writing "we haven't tested for disparate impact" feels uncomfortable. Good. Model card is not for looking good. Model card tells truth about what model does and does not do, so next person can make informed decisions.

Beyond model cards, everyday documentation matters too: decision log ("We tried LSTM but Random Forest was 0.03 better F1 and 20x faster to train, so we went with RF"), data dictionary ("days\_since\_listen: integer, capped at 90, 0 means listened today"), and runbook ("To retrain, run scripts/train.py with latest monthly snapshot. Expected training time: 12 minutes on single GPU. If F1 drops below 0.70, escalate to retention ML team").

None of this is exciting. All of it saves dozens of hours when something breaks at 2 AM and person on call did not build model.

## The Full Lifecycle

Zoom out. Trace complete path TuneKeep model traveled. This is model development lifecycle — not textbook diagram, but sequence of what actually happened.

We started with business problem: predict churn to target retention offers. We built baseline — heuristic rule, then logistic regression — and established F1 floor of 0.583. We set up experiment tracking with MLflow, so every attempt logged configuration, data version, and results. We pinned seeds and environment for reproducibility, so improvements were real and not random noise.

We ran Optuna hyperparameter search, explored 100 GradientBoostingClassifier configurations, and found one that scored 0.74 F1. We registered trained model in MLflow model registry as version 1, stage "None."

We ran offline evaluation with temporal splits and backtesting, confirming 0.74 held across multiple months. We used paired bootstrap test to verify improvement over baseline was statistically significant. We promoted model to "Staging." We deployed shadow version beside existing rule-based system, confirmed no crashes or latency issues, then ran canary deployment to 5% of users. After one week of stable metrics, we launched full A/B test: 50/50 split between old rule-based system and new model. After three weeks, new model showed 2.1% lift in 30-day retention among targeted users, with p < 0.01. We promoted model to "Production."

We wrote model card documenting model details, training data, performance across user segments, known limitations, and ethical considerations. We set up monthly retraining on fresh data, with automatic offline evaluation that flags significant performance degradation before new version gets promoted.

That loop — baseline → track → reproduce → optimize → register → evaluate offline → test online → document → retrain — is lifecycle. Not linear. We went back to experiment-tracking phase three times when results made no sense. We rebuilt feature set once after discovering temporal leakage. Textbook diagram shows clean circle. Practice looks more like spiral with detours.

## Recall
1. Why build a baseline before a complex model?
2. What are the three layers of reproducibility?
3. How does TPE choose the next trial?
4. Why use a temporal split instead of a random split for churn data?

<details><summary>Answers</summary>

1. It gives a floor (here F1 0.583) that every later model must beat, and it stops self-deception when a complex model is no better than a simple rule.
2. Seeds for every random source, environment pinning (exact library versions), and Docker to freeze OS, drivers, CUDA and libraries.
3. It splits past trials into good (top 20%) and bad, fits a distribution for each, and picks samples that are much more likely under the good distribution than the bad one.
4. The data is time-ordered. A random split leaks future behavior into training (temporal leakage) and inflates offline metrics.

</details>

## Related on BackpropBytes
- [12 MLOps](../parts/12-mlops.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [12 MLOps · Full syllabus](../syllabus/12-mlops.html)
