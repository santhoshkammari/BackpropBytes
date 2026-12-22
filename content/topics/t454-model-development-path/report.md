# 454 — Model development path

**Part:** 12 MLOps > Experimentation — Tracking, Registry, Evaluation, A/B Tests > Model development path
**Status:** done
**Started:** 2026-12-22
**Method:** Read the section long read (`content/book/ch15/03-model-development.md`) → search primary sources → source notes → report

## The path in one picture

Model development is not "train a model". It is a loop that turns a business problem into a model you can defend: **baseline → track → reproduce → tune → register → evaluate → test online → document → retrain**. This note covers the first five steps and stops where online experiments begin (topic 455). The order matters because each step makes the next one possible:

- Without a baseline, you cannot tell whether tuning helped.
- Without tracking, you cannot find the best run again.
- Without reproducibility, tuning is chasing noise.
- Without a registry, the winner is a file on someone's laptop.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="The development path in two rows. Top: baseline, track, tune, register. From register it goes down to evaluate, left to retrain, and back up to track. A dashed arrow from tune to retrain asks whether the gain is just noise.">
<defs><marker id="t454r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t454r1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The path is a loop, not a line</text>
<rect class="bxa" x="20" y="40" width="90" height="36" rx="5"/><text class="s" x="65" y="63" text-anchor="middle">Baseline</text>
<path class="la" d="M110,58 H138" marker-end="url(#t454r1b)"/>
<rect class="bx" x="140" y="40" width="90" height="36" rx="5"/><text class="s" x="185" y="63" text-anchor="middle">Track</text>
<path class="la" d="M230,58 H258" marker-end="url(#t454r1b)"/>
<rect class="bx" x="260" y="40" width="90" height="36" rx="5"/><text class="s" x="305" y="63" text-anchor="middle">Tune</text>
<path class="la" d="M350,58 H378" marker-end="url(#t454r1b)"/>
<rect class="bxo" x="380" y="40" width="90" height="36" rx="5"/><text class="s" x="425" y="63" text-anchor="middle">Register</text>
<path class="la" d="M425,76 V130" marker-end="url(#t454r1b)"/>
<rect class="bx" x="380" y="132" width="90" height="36" rx="5"/><text class="s" x="425" y="155" text-anchor="middle">Evaluate</text>
<path class="la" d="M380,150 H352" marker-end="url(#t454r1b)"/>
<rect class="bx" x="260" y="132" width="90" height="36" rx="5"/><text class="s" x="305" y="155" text-anchor="middle">Retrain</text>
<path class="la" d="M260,150 H185 V78" marker-end="url(#t454r1b)"/>
<text class="s m" x="194" y="170">new version</text>
<path class="lw dash" d="M305,78 V130" marker-end="url(#t454r1a)"/>
<text class="s wa" x="314" y="108">gain or noise?</text>
<text class="s m" x="20" y="206">Real projects go back more than forward: a leakage bug</text>
<text class="s m" x="20" y="224">forces a rebuilt feature set, a lost run forces a rerun.</text>
</svg>
<figcaption>The clean loop hides the back-edges. Most of the work is deciding whether a jump in the score is real enough to move forward.</figcaption>
</figure>

## The Baseline Nobody Wants to Build

A **baseline** is the dumbest thing that could work. It comes in two levels:

1. **A heuristic rule** with no machine learning. For churn: "if the user has not listened in 14 days, predict churn."
2. **The simplest learned model.** Logistic regression on a handful of features.

The baseline is not there to win. It is the floor every later model must beat, and it is the antidote to self-deception. Teams have spent months tuning a complex model only to find that a three-line rule matched it.

The Google Deep Learning Tuning Playbook makes the same point from the research side: start with a simple configuration, then add complexity incrementally and only when strong evidence justifies it; a "reasonable" initial configuration is one that at minimum beats chance by a lot on the validation set (https://github.com/google-research/tuning_playbook). The playbook also separates **scientific hyperparameters** (the ones you are trying to measure), **nuisance hyperparameters** (ones you must optimize to make a fair comparison), and **fixed hyperparameters** (held constant, with the caveat that conclusions are conditional on them). A baseline is the first experiment in that framework.

Two baselines are worth logging, not one:

- the **rule baseline**, because it is cheap and explainable;
- the **simple-model baseline**, because it learns from data.

Record the metric, the split, the data version, the training time and the inference latency with each. A model that is 20× cheaper to serve is a real competing option even when its F1 is slightly lower.

## Experiment Tracking: The Lab Notebook You Wish You'd Started Earlier

By Friday you have 47 runs: different feature sets, models, learning rates. One scored 0.72. Which one? With which data? Can you rebuild it? If you cannot answer, you cannot ship it, and you cannot even prove it happened.

An **experiment tracker** records everything about each run, inputs and outputs, so any result can be reconstructed later. Think of a lab notebook, but one that also stores the data version, the code version, the environment and the model artifact. What to log:

- **Identity:** run name, user, timestamp, experiment.
- **Code:** git commit and branch (or an image digest).
- **Config:** hyperparameters, feature set, random seeds.
- **Data:** dataset name and digest, split definition, preprocessing version.
- **Outputs:** metrics per step, model artifact, predictions, plots.
- **Environment:** Python, library versions, GPU and CUDA.
- **Cost:** wall time, GPU hours, inference latency.

The hierarchy is usually **experiment → runs → artifacts**. MLflow 3 adds a model entity between run and artifact (below). Tools overlap but emphasize different things: MLflow is open source and self-hosted; Weights & Biases is a hosted dashboard for real-time curves and rich media (https://docs.wandb.ai/guides/track/); TensorBoard is a scalar/curve viewer; DVC versions data and models with Git metadata (https://dvc.org/doc/start).

The point of tracking is not any single logged value. It is the **combination**: three weeks later, "why this model?" is answered by opening two runs side by side and pointing at numbers.

### MLflow tracking

MLflow Tracking is the most widely used open-source tracker. Its architecture is a small set of parts (https://mlflow.org/docs/latest/ml/tracking/; https://mlflow.org/docs/latest/self-hosting/architecture/overview/):

| Part | Holds | Typical choice |
|---|---|---|
| Tracking API / server | REST API + UI (FastAPI) | local client, or a shared server |
| Backend store | run metadata: params, metrics, tags, times, trace info | SQLite by default; PostgreSQL/MySQL for teams |
| Artifact store | large files: weights, images, Parquet, trace attachments | local `mlruns`, S3, GCS, Azure Blob, SFTP, NFS |

The split is the design insight. Metadata is small, structured and queried constantly; artifacts are big, opaque and read rarely. Putting them in the same store is what makes naive trackers slow and expensive.

By default MLflow writes both to a local `mlruns` directory. For a team you run a tracking server with a database backend and an object-store artifact root. The file backend is in maintenance mode and MLflow recommends the database backend (https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/). One gotcha: the Model Registry needs a database-backed store, so `mlruns` on disk is not enough once you register models (https://mlflow.org/docs/latest/ml/tracking/).

```python
import mlflow, mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier

mlflow.set_experiment("tunekeeper-churn")
with mlflow.start_run(run_name="rf_v2"):
    mlflow.log_params({"n_estimators": 200, "max_depth": 10})
    mlflow.log_input(train_ds, context="training")   # name + digest
    model = RandomForestClassifier(n_estimators=200, max_depth=10).fit(X, y)
    mlflow.log_metric("f1", f1_score(y_val, model.predict(X_val)))
    info = mlflow.sklearn.log_model(model, name="churn")

mv = mlflow.register_model(info.model_uri, "churn")
mlflow.MlflowClient().set_registered_model_alias("churn", "champion", mv.version)
```

`mlflow.log_input` stores a `Dataset` object: name, source, schema, profile and an automatically computed digest (a content fingerprint), not the rows themselves (https://mlflow.org/docs/latest/ml/dataset/). That digest is what lets you say "these two runs used the same data" later. Autologging (`mlflow.autolog()`) captures params, metrics and models for scikit-learn, XGBoost, PyTorch, Keras and others without explicit calls.

## MLflow 3 (2025): LoggedModel, tracing and evaluation

MLflow 3 shipped on June 11, 2025 (https://mlflow.org/releases/3/). Its headline change is architectural: the tracker moved from run-centric to **model-centric**.

### The LoggedModel entity

In MLflow 2.x a model was an artifact inside a run. In MLflow 3 a **LoggedModel** is a first-class entity with its own `model_id`, params, metrics, tags and artifacts (https://mlflow.org/docs/latest/ml/mlflow-3/). Consequences:

- `log_model(name=...)` no longer needs an active run; models can be logged on their own.
- Model artifacts moved from `experiments/<experiment_id>/<run_id>/artifacts/` to `experiments/<experiment_id>/models/<model_id>/artifacts/`.
- A model is addressed as `models:/<model_id>` instead of `runs:/<run_id>/<artifact_path>`.
- Metrics can be attached to a specific model checkpoint and a specific dataset, so two checkpoints in one run are comparable.
- `mlflow.search_logged_models()` filters and ranks models across experiments with SQL-like predicates (`metrics.f1 > 0.7 AND params.model_type = 'RandomForest'`).
- Lineage now runs between models, runs, traces, prompts and evaluation metrics.

Why it matters: deep-learning training produces many checkpoints and LLM apps produce many versions, and "the best model in this run" was previously impossible to express. The LoggedModel is also the unit that gets registered: `models:/<model_id>` is a valid registry source.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="MLflow 3 entities. An experiment contains runs, logged models and traces. A run produces a logged model, traces are grouped under it, and the logged model is registered as a model version. Run metadata goes to the backend store, model artifacts and trace attachments to the artifact store.">
<defs><marker id="t454r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t454r5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="440" height="34" rx="5"/><text class="s" x="240" y="38" text-anchor="middle">Experiment: tunekeeper-churn</text>
<path class="ln" d="M85,50 V78" marker-end="url(#t454r5a)"/>
<path class="ln" d="M255,50 V78" marker-end="url(#t454r5a)"/>
<path class="ln" d="M405,50 V78" marker-end="url(#t454r5a)"/>
<rect class="bx" x="20" y="80" width="130" height="70" rx="5"/><text class="s" x="85" y="102" text-anchor="middle">Run</text><text class="s m" x="85" y="122" text-anchor="middle">params, metrics</text><text class="s m" x="85" y="138" text-anchor="middle">tags, dataset inputs</text>
<rect class="bxa" x="180" y="80" width="150" height="70" rx="5"/><text class="s" x="255" y="102" text-anchor="middle">LoggedModel</text><text class="s m" x="255" y="122" text-anchor="middle">model_id, params</text><text class="s m" x="255" y="138" text-anchor="middle">metrics, artifacts</text>
<rect class="bx" x="350" y="80" width="110" height="70" rx="5"/><text class="s" x="405" y="102" text-anchor="middle">Trace</text><text class="s m" x="405" y="122" text-anchor="middle">spans</text><text class="s m" x="405" y="138" text-anchor="middle">in, out, latency</text>
<path class="la" d="M150,112 H178" marker-end="url(#t454r5b)"/>
<path class="la" d="M350,112 H332" marker-end="url(#t454r5b)"/>
<text class="s m" x="164" y="104" text-anchor="middle">makes</text>
<text class="s m" x="341" y="104" text-anchor="middle">groups</text>
<path class="la" d="M255,150 V188" marker-end="url(#t454r5b)"/>
<text class="s m" x="262" y="174">register</text>
<rect class="bxo" x="180" y="190" width="150" height="60" rx="5"/><text class="s" x="255" y="212" text-anchor="middle">Registered Model</text><text class="s m" x="255" y="232" text-anchor="middle">versions + aliases</text>
<path class="ln" d="M85,150 V188" marker-end="url(#t454r5a)"/>
<text class="s m" x="92" y="174">metadata</text>
<rect class="bx" x="20" y="190" width="130" height="60" rx="5"/><text class="s" x="85" y="212" text-anchor="middle">Backend store</text><text class="s m" x="85" y="232" text-anchor="middle">runs, models, trace_info</text>
<path class="ln dash" d="M200,150 V170 H120 V188" marker-end="url(#t454r5a)"/>
<path class="ln dash" d="M300,150 V170 H405 V188" marker-end="url(#t454r5a)"/>
<text class="s m" x="412" y="174">blobs</text>
<rect class="bx" x="350" y="190" width="110" height="60" rx="5"/><text class="s" x="405" y="212" text-anchor="middle">Artifact store</text><text class="s m" x="405" y="232" text-anchor="middle">weights, attachments</text>
<text class="s m" x="20" y="272">MLflow 3 keeps model artifacts under experiments/&lt;id&gt;/models/&lt;model_id&gt;/artifacts.</text>
</svg>
<figcaption>The run is still the job; the LoggedModel is now the thing you compare, group traces under, evaluate, and register.</figcaption>
</figure>

### GenAI tracing

MLflow Tracing records the execution of an LLM or agent request (https://mlflow.org/docs/latest/genai/tracing/). The data model (https://mlflow.org/docs/latest/genai/concepts/trace/):

- **TraceInfo** is metadata: trace id, location, state, request time, duration, request/response previews, tags and metadata.
- **TraceData** holds the **spans**: a tree of steps (agent → LLM call → tool call → retriever) with inputs, outputs, latency and token usage.
- It is **OpenTelemetry-compatible**: traces can be exported to, or ingested from, an OTel stack.

Storage matters for a self-hosted tracker: `TraceInfo` lives in the `trace_info` table and spans in the `spans` table of the same relational backend; since MLflow 3.3 spans are stored in the database rather than artifact storage, while binary attachments (images, audio, PDFs) remain in the artifact store. Instrumentation is one line for many frameworks (`mlflow.openai.autolog()`), a decorator (`@mlflow.trace`), or a manual span. A separate lightweight `mlflow-tracing` package (about 95% smaller than full MLflow) exists for production.

### Evaluation

The evaluation side is built around **Evaluation-Driven Development** (https://mlflow.org/docs/latest/genai/eval-monitor/): define a dataset of inputs and expectations, a predict function, and scorers, then run `mlflow.genai.evaluate` and compare the results like any other experiment. Scorers can be code or LLM judges (`Correctness`, `Guidelines`, custom rubrics). The first MLflow 3 evaluation suite shipped in managed MLflow on Databricks, with open-source support following.

The LoggedModel ties the three together: you set an active model version (`mlflow.set_active_model`), its traces are grouped under it, its evaluation metrics land on it, and you compare versions on one page (https://mlflow.org/docs/latest/genai/version-tracking/). This is the same loop as classical ML, with "model" meaning "app + prompt + config" and "metric" meaning a judged quality score.

## Reproducibility: Same Code, Same Data, Different Results

The first time you run the same script twice and get 0.72 then 0.70, you assume a mistake. Usually it is not. Several independent sources of randomness are at work:

- weight initialization;
- data order and shuffling;
- dropout and other stochastic layers;
- GPU kernels whose floating-point accumulation order changes between runs (atomics, cuDNN algorithm choice, SDPA backend);
- library versions;
- the data itself changing under you.

PyTorch is blunt about the limit: results are not guaranteed across releases, commits or platforms, and may differ between CPU and GPU even with identical seeds (https://docs.pytorch.org/docs/2.16/notes/randomness.html). It also lists the knobs: `torch.manual_seed`, `cudnn.benchmark = False`, `cudnn.deterministic = True`, `torch.use_deterministic_algorithms(True)` (which raises when an op has no deterministic implementation), and `worker_init_fn` plus a `generator` for DataLoader workers.

<figure class="dg">
<svg viewBox="0 0 460 300" role="img" aria-label="Top: four causes of variation, weight init, data shuffle, dropout and GPU atomics, feed one score of 0.72 plus or minus 0.02. Bottom: three fixes, seeds, pinned libraries and a container. Text says report mean and standard deviation over several seeds.">
<defs><marker id="t454r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Four coin flips hide in every run</text>
<rect class="bx" x="14" y="32" width="100" height="38" rx="4"/><text class="s" x="64" y="55" text-anchor="middle">weight init</text>
<rect class="bx" x="124" y="32" width="100" height="38" rx="4"/><text class="s" x="174" y="55" text-anchor="middle">data shuffle</text>
<rect class="bx" x="234" y="32" width="100" height="38" rx="4"/><text class="s" x="284" y="55" text-anchor="middle">dropout</text>
<rect class="bx" x="344" y="32" width="100" height="38" rx="4"/><text class="s" x="394" y="55" text-anchor="middle">GPU atomics</text>
<path class="ln" d="M64,70 V96 H230" marker-end="url(#t454r3a)"/>
<path class="ln" d="M174,70 V96" marker-end="url(#t454r3a)"/>
<path class="ln" d="M284,70 V96" marker-end="url(#t454r3a)"/>
<path class="ln" d="M394,70 V96 H230" marker-end="url(#t454r3a)"/>
<rect class="bxw" x="130" y="98" width="200" height="46" rx="5"/><text class="s" x="230" y="118" text-anchor="middle">same code, same data</text><text class="s mono wa" x="230" y="136" text-anchor="middle">0.72 ± 0.02</text>
<text class="s m" x="14" y="172">Three fixes, each wrapping the last:</text>
<rect class="bxa" x="14" y="184" width="130" height="44" rx="4"/><text class="s" x="79" y="203" text-anchor="middle">1. seeds</text><text class="s m" x="79" y="219" text-anchor="middle">+ deterministic flags</text>
<rect class="bx" x="164" y="184" width="130" height="44" rx="4"/><text class="s" x="229" y="203" text-anchor="middle">2. pinned env</text><text class="s m" x="229" y="219" text-anchor="middle">torch==2.1.0</text>
<rect class="bxo" x="314" y="184" width="130" height="44" rx="4"/><text class="s" x="379" y="203" text-anchor="middle">3. container</text><text class="s m" x="379" y="219" text-anchor="middle">OS, CUDA, driver</text>
<path class="la" d="M144,206 H162" marker-end="url(#t454r3a)"/>
<path class="la" d="M294,206 H312" marker-end="url(#t454r3a)"/>
<text class="s ok" x="14" y="258">Even all three can differ across hardware.</text>
<text class="s m" x="14" y="276">So report mean ± std over N seeds;</text>
<text class="s m" x="14" y="294">one run is an anecdote, not a result.</text>
</svg>
<figcaption>Seeds fix the random draws, pins fix the libraries, a container fixes the system. What is left is hardware, so report a distribution.</figcaption>
</figure>

The three layers, each wrapping the last:

1. **Seeds and deterministic flags.** Seed `random`, NumPy, PyTorch and CUDA; turn off cuDNN benchmarking; ask for deterministic algorithms. Cost: speed.
2. **Pinned environment.** `torch==2.1.0`, not `>=2.1`. A lockfile or `uv` resolves the full transitive set.
3. **Container.** Pin the OS, CUDA, driver and Python too. A tagged image digest is the only way to rebuild a run a year later.

Then version the two things that are not in the image: **code** (git commit) and **data** (a digest, DVC pointer, or snapshot). DVC stores the file hash in a small `.dvc` file tracked by Git while the data lives in a cache and a remote (https://dvc.org/doc/start). That is "Git for data" without putting a 100 GB file in Git.

Even with all that, the result may not reproduce bit for bit. That is why the reporting layer matters as much as the engineering layer:

- **Picard** scanned up to 10⁴ seeds on CIFAR-10 and found it easy to hit an outlier much better or worse than average (https://arxiv.org/abs/2109.08203).
- **Henderson et al.** showed deep-RL results are dominated by variance and that improvements are hard to interpret without significance metrics and tighter reporting (https://arxiv.org/abs/1709.06560).
- **Bouthillier et al.** modeled the whole benchmarking process and found data sampling, initialization and hyperparameter choice all matter; adding more sources of variation can approach the ideal estimator at 51× less compute (https://arxiv.org/abs/2103.03098).
- **Pineau et al.** describe the NeurIPS reproducibility program: code submission policy, reproducibility challenge and the ML reproducibility checklist (https://arxiv.org/abs/2003.12206).

Practical rule: if the improvement is smaller than the seed spread, it is not an improvement yet. Run N seeds (3 is a minimum, 5 to 10 for a claim), report mean ± std, and use a paired test on the same data splits when comparing two models.

## Hyperparameter Optimization: Searching Smarter

A **parameter** is learned from data (weights). A **hyperparameter** is chosen before training (learning rate, tree depth, regularization). **HPO** finds the combination that maximizes validation performance. Every trial is an experiment and should be tracked like one.

### From grid to random

Grid search tries every combination. Five hyperparameters with ten values each is 100,000 runs. Worse, most of those runs are wasted: Bergstra and Bengio showed that random search is more efficient than grid search, both empirically and theoretically, because usually only a few hyperparameters matter (https://www.jmlr.org/papers/v13/bergstra12a.html). Grid search spends its budget varying unimportant dimensions in lockstep, while random search explores many more values of the important ones with the same number of trials.

### Model-guided search

- **Bayesian optimization** fits a surrogate (often a Gaussian process) to past trials and picks the next point by an acquisition function such as expected improvement (Snoek et al., https://arxiv.org/abs/1206.2944). It handles variable-cost experiments and parallel suggestions.
- **TPE** (Tree-structured Parzen Estimator) is the default in Optuna. For each parameter it fits one Gaussian mixture `l(x)` to values from the best trials and another `g(x)` to the rest, then samples the value that maximizes `l(x)/g(x)` (https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html). It models where good configurations live instead of modeling the score surface.
- **Optuna** made this practical with a define-by-run search space, pruning and storage (Akiba et al., https://arxiv.org/abs/1907.10902).

```python
import optuna

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
    }
    model = GradientBoostingClassifier(**params).fit(X_train, y_train)
    return f1_score(y_val, model.predict(X_val))

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=100)
print(study.best_params, study.best_value)
```

`log=True` matters: on a linear scale, learning rates from 0.1 to 0.3 would eat most of the budget while covering a tiny part of the useful range.

### Stopping losers early

When one trial takes hours, sequential search is too slow. **Hyperband** frames HPO as a pure-exploration bandit: sample many random configurations, give each a small budget, keep the best fraction, and repeat with more budget (Li et al., JMLR 2018, https://arxiv.org/abs/1603.06560). It reported over an order of magnitude speedup on several deep-learning problems.

**ASHA** is the asynchronous version: trials do not wait for each other, so a worker that finishes its first rung can be promoted immediately (Li et al., MLSys 2020, https://arxiv.org/abs/1810.05934). It scales linearly with the number of workers and was demonstrated with 500. **BOHB** combines Bayesian optimization with Hyperband's brackets (Falkner et al., ICML 2018, https://arxiv.org/abs/1807.01774). **Ray Tune** provides ASHA, Hyperband and PBT and plugs in Optuna, Ax, BOHB and others (https://docs.ray.io/en/latest/tune/index.html).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three panels of nine trials each. Grid places them on a 3 by 3 lattice, so the important axis gets only 3 values. Random scatters them, so it gets 9 values. TPE concentrates trials in the good region and puts the next trial where the good density over bad density is highest.">
<defs><marker id="t454r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="14" y="20">Nine trials each, one important axis</text>
<text class="s" x="74" y="40" text-anchor="middle">Grid</text>
<text class="s" x="224" y="40" text-anchor="middle">Random</text>
<text class="s" x="374" y="40" text-anchor="middle">TPE</text>
<rect class="bx" x="14" y="48" width="120" height="120"/><rect class="bx" x="164" y="48" width="120" height="120"/><rect class="bx" x="314" y="48" width="120" height="120"/>
<circle class="fw" cx="34" cy="68" r="4"/><circle class="fw" cx="74" cy="68" r="4"/><circle class="fw" cx="114" cy="68" r="4"/>
<circle class="fw" cx="34" cy="108" r="4"/><circle class="fw" cx="74" cy="108" r="4"/><circle class="fw" cx="114" cy="108" r="4"/>
<circle class="fw" cx="34" cy="148" r="4"/><circle class="fw" cx="74" cy="148" r="4"/><circle class="fw" cx="114" cy="148" r="4"/>
<circle class="fo" cx="182" cy="140" r="4"/><circle class="fo" cx="204" cy="78" r="4"/><circle class="fo" cx="228" cy="120" r="4"/>
<circle class="fo" cx="240" cy="62" r="4"/><circle class="fo" cx="266" cy="152" r="4"/><circle class="fo" cx="276" cy="96" r="4"/>
<circle class="fo" cx="196" cy="156" r="4"/><circle class="fo" cx="252" cy="132" r="4"/><circle class="fo" cx="214" cy="102" r="4"/>
<ellipse class="bxa" cx="364" cy="118" rx="44" ry="34"/>
<circle class="fo" cx="348" cy="110" r="4"/><circle class="fo" cx="362" cy="126" r="4"/><circle class="fo" cx="376" cy="106" r="4"/>
<circle class="fo" cx="356" cy="98" r="4"/><circle class="fo" cx="382" cy="124" r="4"/><circle class="fo" cx="368" cy="116" r="4"/>
<circle class="fo" cx="352" cy="130" r="4"/><circle class="fo" cx="378" cy="100" r="4"/><circle class="fw" cx="420" cy="154" r="4"/>
<path class="la" d="M410,146 L392,130" marker-end="url(#t454r4b)"/>
<text class="s ac" x="414" y="172" text-anchor="middle">next</text>
<path class="ln" d="M14,180 H134"/><text class="s m" x="74" y="196" text-anchor="middle">important param →</text>
<path class="ln" d="M164,180 H284"/><text class="s m" x="224" y="196" text-anchor="middle">important param →</text>
<path class="ln" d="M314,180 H434"/><text class="s m" x="374" y="196" text-anchor="middle">important param →</text>
<text class="s wa" x="74" y="218" text-anchor="middle">only 3 values tried</text>
<text class="s ok" x="224" y="218" text-anchor="middle">9 values tried</text>
<text class="s ok" x="374" y="218" text-anchor="middle">spends where good</text>
<text class="s m" x="14" y="242">Grid repeats every value of the minor axis; random and TPE do not.</text>
</svg>
<figcaption>Same nine trials. Grid search repeats values on the axis that matters; random covers it; TPE concentrates where past trials scored well.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Eight trials over 50 epochs. All eight start. At epoch 5 the four weakest stop. At epoch 15 two more stop. Two run to the full budget. The same compute therefore tests more configurations.">
<text class="h" x="14" y="20">ASHA: stop the losers, promote the leaders</text>
<text class="s m" x="60" y="42">trials</text>
<path class="ln dash" d="M106,52 V206"/>
<path class="ln dash" d="M178,52 V206"/>
<text class="s wa" x="106" y="224" text-anchor="middle">5 epochs</text>
<text class="s wa" x="178" y="224" text-anchor="middle">15 epochs</text>
<text class="s ok" x="430" y="224" text-anchor="middle">50</text>
<path class="ln" d="M70,206 H430"/>
<text class="s m" x="60" y="72" text-anchor="end">t1</text><rect class="bxo" x="70" y="60" width="360" height="12"/>
<text class="s m" x="60" y="92" text-anchor="end">t2</text><rect class="bxo" x="70" y="80" width="360" height="12"/>
<text class="s m" x="60" y="112" text-anchor="end">t3</text><rect class="bxw" x="70" y="100" width="108" height="12"/>
<text class="s m" x="60" y="132" text-anchor="end">t4</text><rect class="bxw" x="70" y="120" width="108" height="12"/>
<text class="s m" x="60" y="152" text-anchor="end">t5</text><rect class="bxw" x="70" y="140" width="36" height="12"/>
<text class="s m" x="60" y="172" text-anchor="end">t6</text><rect class="bxw" x="70" y="160" width="36" height="12"/>
<text class="s m" x="60" y="192" text-anchor="end">t7</text><rect class="bxw" x="70" y="180" width="36" height="12"/>
<text class="s m" x="60" y="212" text-anchor="end">t8</text><rect class="bxw" x="70" y="200" width="36" height="12"/>
<text class="s" x="96" y="182">4 of 8</text>
<text class="s" x="168" y="162">2 of 4</text>
<text class="s ok" x="300" y="50">2 finish</text>
<text class="s m" x="14" y="244">Same GPU budget: more configurations seen, because weak trials die early.</text>
</svg>
<figcaption>Each dashed line is a rung: only the top half continues with a bigger budget, so a bad configuration costs 5 epochs, not 50.</figcaption>
</figure>

### Practical search discipline

- Start wide with **random search**, log scale for rates, and the same seed set for every configuration.
- Move to **TPE or Bayesian optimization** once the space is narrowed around good values.
- Use **ASHA or Hyperband** when trials are long; report the rung, not just the final score.
- Watch the **boundary** of the search space: if the best point sits at the edge, the space is too small (tuning playbook).
- Re-tune the learning rate when you change architecture or batch size; most hyperparameters are coupled.
- Keep a **held-out test set** that the search never sees, otherwise the best validation score is just the luckiest configuration.
- Count the **seed noise** before declaring the tuned model better.

## The Model Registry: Where Models Go to Grow Up

A **model registry** is the central, versioned store for trained models and their metadata. It answers: which model is in production, which version, trained from what, approved by whom, and how do I roll back?

The core objects (MLflow's vocabulary, https://mlflow.org/docs/latest/ml/model-registry/):

- **Registered model:** a unique name, e.g. `churn`, holding many versions.
- **Model version:** an integer that increments on each registration. Versions are immutable.
- **Alias:** a mutable named pointer, e.g. `champion` or `candidate`, used in deployment URIs (`models:/churn@champion`).
- **Tags:** key-value labels, e.g. `validation_status: passed`.
- **Annotations:** Markdown descriptions of the model and each version.

```python
client = mlflow.MlflowClient()
client.set_registered_model_alias("churn", "champion", 3)
client.set_model_version_tag("churn", "3", "validation_status", "passed")
model = mlflow.pyfunc.load_model("models:/churn@champion")
```

### Stages are gone; aliases and tags are the way

The old lifecycle was a ladder: `None → Staging → Production → Archived`. MLflow deprecated stages in 2.9 (https://github.com/mlflow/mlflow/issues/10336). The replacement is two primitives: **tags** carry the status (`validation_status: pending|passed`), and **aliases** carry the deployment pointer (`champion`). Aliases are more flexible: many aliases per version, several versions live at once for A/B tests, and access control can live on separate registered models per environment (`dev.churn`, `prod.churn`).

The registry is not just storage. It is the handoff contract between training and serving:

- **Lineage:** every version points to the logged model or run that produced it.
- **Immutability:** never overwrite an artifact; register a new version. Rollback depends on the old one still existing.
- **Promotion:** a version moves only after offline evaluation and then an online test; the alias moves, the version does not.
- **Parallel serving:** two versions can be live for different user segments or an A/B split.
- **Audit:** who promoted what, when, with which metrics.

### Model registries in other stacks

The idea is universal; the names differ.

- **Amazon SageMaker Model Registry:** Model Groups contain model versions; each version has an approval status, metadata, model-card links and lineage, and can be deployed through CI/CD (https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html).
- **Vertex AI Model Registry:** a central catalog of models and versions with aliases and labels, deployable to an endpoint directly from the registry (https://cloud.google.com/vertex-ai/docs/model-registry/introduction).
- **DVC/hosting platforms** offer the same pattern with Git-based metadata.

Whatever the tool, the registry should hold the **model card** (Mitchell et al., FAT* 2019, https://arxiv.org/abs/1810.03993): intended use, training data, per-segment evaluation, limitations, ethical considerations. The registry is the one place a future teammate will look, so the documentation belongs beside the artifact, not in a wiki somewhere.

## A checklist for the path

1. **Baseline before complexity.** Rule baseline and simple learned baseline, both logged.
2. **Log inputs with outputs.** Commit, data digest, params, environment, cost.
3. **One seed is an anecdote.** Reproduce before you tune, and report mean ± std.
4. **Tune after reproducing.** Random first, then TPE/BO, prune with ASHA for long trials.
5. **Register immutably.** Alias for deployment, tags for status, never overwrite a version.
6. **Write the card.** Intended use and failure modes, not marketing.

## Recall

1. Why build a baseline before a complex model?
2. What are the three layers of reproducibility, and what does each fix?
3. What does a LoggedModel add that a run did not have?
4. Why can random search beat grid search with the same budget?
5. Why were registry stages replaced by aliases and tags?

<details><summary>Answers</summary>

1. It sets a floor every later model must beat and stops self-deception when a complex model is no better than a simple rule or a three-feature logistic regression.
2. Seeds plus deterministic flags fix the random draws; pinned library versions fix the code dependencies; a container fixes OS, CUDA, driver and Python. Code and data versions are pinned alongside.
3. A first-class model identity with its own `model_id`, params, metrics, artifacts and lineage, independent of one run, addressable as `models:/<model_id>` and comparable across runs and experiments.
4. Usually only a few hyperparameters matter. Grid search repeats the unimportant ones and tests few values of the important ones; random search tests more distinct values of each with the same number of trials.
5. Stages were a single inflexible ladder (one stage per version, no access control). Tags express status, aliases express deployment pointers, and multiple versions can be live at once for A/B tests.

</details>

## Sources

- Section long read: `content/book/ch15/03-model-development.md`
- MLflow Tracking: https://mlflow.org/docs/latest/ml/tracking/
- MLflow architecture: https://mlflow.org/docs/latest/self-hosting/architecture/overview/
- MLflow backend store: https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/
- MLflow artifact store: https://mlflow.org/docs/latest/self-hosting/architecture/artifact-store/
- MLflow datasets: https://mlflow.org/docs/latest/ml/dataset/
- MLflow 3 release: https://mlflow.org/releases/3/
- MLflow 3 migration guide: https://mlflow.org/docs/latest/ml/mlflow-3/
- Databricks MLflow 3.0 announcement: https://www.databricks.com/blog/mlflow-30-unified-ai-experimentation-observability-and-governance
- MLflow tracing: https://mlflow.org/docs/latest/genai/tracing/
- MLflow trace concepts: https://mlflow.org/docs/latest/genai/concepts/trace/
- MLflow evaluation: https://mlflow.org/docs/latest/genai/eval-monitor/
- MLflow version tracking: https://mlflow.org/docs/latest/genai/version-tracking/
- MLflow Model Registry: https://mlflow.org/docs/latest/ml/model-registry/
- MLflow stage deprecation RFC: https://github.com/mlflow/mlflow/issues/10336
- PyTorch reproducibility notes: https://docs.pytorch.org/docs/2.16/notes/randomness.html
- Bergstra and Bengio, Random Search for Hyper-Parameter Optimization: https://www.jmlr.org/papers/v13/bergstra12a.html
- Snoek et al., Practical Bayesian Optimization: https://arxiv.org/abs/1206.2944
- Optuna TPE docs: https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html
- Akiba et al., Optuna: https://arxiv.org/abs/1907.10902
- Li et al., Hyperband: https://arxiv.org/abs/1603.06560
- Li et al., ASHA: https://arxiv.org/abs/1810.05934
- Falkner et al., BOHB: https://arxiv.org/abs/1807.01774
- Ray Tune: https://docs.ray.io/en/latest/tune/index.html
- Henderson et al., Deep RL that Matters: https://arxiv.org/abs/1709.06560
- Bouthillier et al., Accounting for Variance: https://arxiv.org/abs/2103.03098
- Picard, torch.manual_seed(3407): https://arxiv.org/abs/2109.08203
- Pineau et al., NeurIPS reproducibility program: https://arxiv.org/abs/2003.12206
- Mitchell et al., Model Cards: https://arxiv.org/abs/1810.03993
- Google Deep Learning Tuning Playbook: https://github.com/google-research/tuning_playbook
- Sculley et al., Hidden Technical Debt: https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
- DVC getting started: https://dvc.org/doc/start
- Weights & Biases tracking docs: https://docs.wandb.ai/guides/track/
- SageMaker Model Registry: https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html
- Vertex AI Model Registry: https://cloud.google.com/vertex-ai/docs/model-registry/introduction
