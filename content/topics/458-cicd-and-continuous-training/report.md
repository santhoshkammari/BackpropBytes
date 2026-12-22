# 458 — CI/CD and continuous training

**Part:** 12 MLOps > Testing, CI/CD & the ML Platform > CI/CD and continuous training
**Status:** done
**Started:** 2026-12-22
**Method:** Primary-source reading → notes → report

## The artifact is not the model

In ordinary software, CI builds one artifact from one input: the code. In ML the behavior of the system depends on three inputs that change independently — **code, data and model**. CD4ML calls these the three axes of change and defines continuous delivery for ML as producing applications "based on code, data, and models in small and safe increments that can be reproduced and reliably released at any time" (CD4ML, Martin Fowler: https://martinfowler.com/articles/cd4ml.html).

Google's MLOps guidance states the same difference operationally (Google Cloud MLOps whitepaper: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning):

- **CI** is no longer only testing code and components; it also tests and validates **data, data schemas and models**.
- **CD** is no longer one software package; it is a **training pipeline** that automatically deploys another service, the prediction service.
- **CT** (continuous training) is a property unique to ML: automatically retraining and serving models.

A working definition: **CI/CD for ML is the set of automated checks and gates that decide whether a change to code, data or model may move to the next stage. Continuous training is the loop that decides when a new model should be produced at all.**

## Three pipelines, not one

The "three pipelines" framing is a teaching synthesis of those three axes. Each pipeline has a different input, runtime, output and kind of test.

| Pipeline | Input | Typical checks | Output | Time |
|---|---|---|---|---|
| Code CI | source commit | lint, types, unit, integration, export equivalence | image or package | minutes |
| Data CI | new data snapshot | schema, nulls, ranges, drift/skew vs baseline, PII | validated snapshot | minutes |
| Model CI | validated data + code | train, evaluate, slices, fairness, latency, compare to champion | model + metrics | hours (GPU) |

### Code CI

The familiar part. Lint and type-check, then unit-test the feature code on the cases that actually bite: nulls, negative amounts, empty windows, midnight and time-zone boundaries, unseen categories. Google's CI list for ML also includes testing that training converges (loss falls, the model can overfit a few records), that training produces no NaNs, that every component writes the artifacts it promises, and that the components integrate (Google Cloud MLOps whitepaper: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).

Two ML-specific integration tests are worth calling out:

- **Contract test between model and serving application.** The consumer expects a particular input shape and output schema; a feature change can break it silently (CD4ML: https://martinfowler.com/articles/cd4ml.html).
- **Export equivalence.** Score the same holdout with the training-time model and the productionized model (different framework, different runtime). If the scores differ, the export is the bug, not the data.

### Data CI

Data CI is the pipeline most teams skip, and it causes the most pain. Its job is to decide, before training, whether the new data is fit to train on at all.

Google separates two failure classes (MLOps whitepaper):

- **Schema skews** (anomalies): unexpected features, missing expected features, features with unexpected values. Stop the pipeline and investigate.
- **Data values skews**: significant changes in the statistical properties of the data. These suggest patterns have changed, so they should trigger retraining.

TFDV implements this concretely: compute statistics, infer a schema, validate the data against it, and then compare datasets. A `skew_comparator` compares training with serving; a `drift_comparator` compares today's training data with an earlier day. The L-infinity norm works for categorical features, while Jensen–Shannon divergence works for both numeric and categorical ones (TFDV documentation: https://www.tensorflow.org/tfx/data_validation/get_started).

Great Expectations expresses the same idea as named assertions: individual **Expectations** ("passenger count is between 1 and 6") are grouped into an **Expectation Suite**, tied to a batch in a **Validation Definition**, and run by a **Checkpoint** that reports pass/fail per expectation (Great Expectations docs: https://docs.greatexpectations.io/docs/core/introduction/try_gx).

Why this layer matters more than it sounds: **code bugs are loud, data bugs are quiet.** A renamed upstream column can become all NULLs; the pipeline fills them, the model trains happily, and the feature simply "stops mattering". Nothing crashes. The MLOps long read gives this exact example, and the Hidden Technical Debt paper names unstable and underutilized data dependencies as core ML debt (https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf). Rules of ML #10 says it in one line: watch for silent failures (https://developers.google.com/machine-learning/guides/rules-of-ml).

### Model CI

Model CI is the part with no software analogue: train the candidate and evaluate it. It is slow, it needs a GPU, and its result is **statistical**, not deterministic. A model does not "pass"; it is better or worse by some margin, on some metric, on some population.

Google's offline model validation checks (MLOps whitepaper):

1. Produce evaluation metrics on a test set.
2. Compare with the current production model, a baseline, or business-required models.
3. Check consistency across data segments, not only overall.
4. Check deployment compatibility: infrastructure, packages, memory, API contract.

Then comes **online validation** in a canary or A/B test before the model serves all traffic (MLOps whitepaper). CD4ML frames the offline gate as threshold tests or ratcheting against a known baseline, and adds fairness checks on slices plus optional manual governance stages before promotion (CD4ML: https://martinfowler.com/articles/cd4ml.html).

## What each layer catches

The layers are not interchangeable. Each one catches a different bug, and a bug that slips past its layer becomes much more expensive downstream.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Five stacked checks: unit test, integration test, data validation, model validation, online monitoring. Each row gives one example bug it catches: wrong item count from a feature, a parquet versus CSV mismatch between steps, a renamed column that becomes all NULLs, a model better overall but worse in one region, and pandas versus SQL differences between training and serving.">
<text class="h" x="20" y="22">Each layer catches a different bug</text>
<rect class="bx" x="20" y="40" width="120" height="44"/>
<text class="s" x="80" y="67" text-anchor="middle">unit test</text>
<rect class="bx" x="170" y="40" width="290" height="44"/>
<text class="s" x="182" y="67">empty window returns 3, not 0</text>
<path class="ln" d="M80,84 V96" marker-end="url(#r458a)"/>
<rect class="bx" x="20" y="96" width="120" height="44"/>
<text class="s" x="80" y="123" text-anchor="middle">integration</text>
<rect class="bx" x="170" y="96" width="290" height="44"/>
<text class="s" x="182" y="123">step A writes parquet, B reads CSV</text>
<path class="ln" d="M80,140 V152" marker-end="url(#r458a)"/>
<rect class="bxa" x="20" y="152" width="120" height="44"/>
<text class="s" x="80" y="179" text-anchor="middle">data validation</text>
<rect class="bxa" x="170" y="152" width="290" height="44"/>
<text class="s" x="182" y="179">renamed column → NULLs, no error</text>
<path class="ln" d="M80,196 V208" marker-end="url(#r458a)"/>
<rect class="bxo" x="20" y="208" width="120" height="44"/>
<text class="s" x="80" y="235" text-anchor="middle">model validation</text>
<rect class="bxo" x="170" y="208" width="290" height="44"/>
<text class="s" x="182" y="235">overall F1 up, one region down</text>
<path class="ln" d="M80,252 V264" marker-end="url(#r458a)"/>
<rect class="bxw" x="20" y="264" width="120" height="44"/>
<text class="s" x="80" y="291" text-anchor="middle">online monitoring</text>
<rect class="bxw" x="170" y="264" width="290" height="44"/>
<text class="s" x="182" y="291">pandas in training, SQL in serving</text>
<defs><marker id="r458a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Move a bug one layer down and it gets harder to see: the NULL column trains fine, and the pandas/SQL mismatch only shows in production.</figcaption>
</figure>

The ML Test Score turns this into a measurable rubric: **28 tests in four sections of seven** (Features & Data, Model Development, ML Infrastructure, Monitoring). Each test scores half a point if done manually and a full point if automated. The final score is the **minimum** of the four section scores, so a team cannot compensate a weak data section with a strong model section. Readiness is read from a table: 0 is "more of a research project", (2,3] is "reasonably tested", (3,5] is "strong automated testing, mission-critical" (Breck et al., *The ML Test Score*, IEEE Big Data 2017).

## Fairness is a gate, not a report

Aggregate metrics hide groups. A candidate can improve accuracy overall while making one group worse, because that group is a small share of the traffic. Fairness checks are slice checks with a policy attached.

Fairlearn's assessment tools are built around that idea (https://fairlearn.org/main/user_guide/assessment/index.html):

- **`MetricFrame`** computes any performance metric (accuracy, FPR, recall) per sensitive group, so the gap is visible next to the average.
- **Predefined fairness metrics** package common definitions: **demographic parity** (positive prediction rate equal across groups), **equalized odds** (true positive and false positive rates equal), **equal opportunity** (true positive rate equal).
- **Confidence intervals** matter: a small group has a wide interval, so a "gap" on 40 rows may be noise. Gate on the interval, or on a minimum sample size, not on the raw difference.
- **Mitigation** algorithms (for example the exponentiated-gradient and grid-search reductions) trade some accuracy for a smaller disparity, and the trade-off should be an explicit product decision.

Which metric to use is a value judgment, not a statistical one. Demographic parity asks for equal outcomes; equalized odds asks for equal error rates given the true label; equal opportunity asks for equal recall. They conflict in general, and choosing one is a decision to record, not a default to inherit.

The same slice logic applies beyond protected groups: region, device, customer size, language, new versus returning users. Google's model validation explicitly asks for per-segment consistency (MLOps whitepaper), and Fairness Indicators-style tooling exists to make those per-slice comparisons routine.

## Tools in a real stack

### GitHub Actions

A **workflow** is a YAML file in `.github/workflows`. It is triggered by events (`on`), contains **jobs**, each job runs on a **runner** (`runs-on`) as a series of **steps**, and `needs` turns jobs into a DAG (GitHub Actions workflow syntax: https://docs.github.com/en/actions/using-workflows/workflow-syntax-for-github-actions).

Facts that matter for ML:

- `on.schedule` takes POSIX cron. **Scheduled workflows run on the latest commit of the default branch**, and the shortest interval is five minutes (GitHub docs). A "retrain nightly" job on a feature branch does not see that branch.
- Hosted runners are fine for code and data checks. Model training wants a **self-hosted GPU runner** (or a launched cloud runner, see CML), which is why the model job is usually a separate job with `needs:` on the fast ones.
- `paths` / `paths-ignore` filters avoid running the GPU job when only docs changed.
- `concurrency` with `cancel-in-progress` kills superseded runs instead of paying for stale training.
- Environments with required reviewers, plus secrets, are the usual way to make the production deploy a deliberate step.

### DVC

DVC puts large data and model files outside Git while keeping their versions inside it: Git stores a small metadata file with a content hash, and the bytes live in remote storage (DVC docs: https://dvc.org/doc/use-cases/ci-cd-for-machine-learning). That gives a commit a complete identity: code plus data plus model.

Its pipeline file (`dvc.yaml`) declares stages with `cmd`, `deps`, `outs`, `metrics` and `params`. `dvc repro` reruns only stages whose dependencies changed, using the run cache, so a data change does not retrain a model whose inputs did not change. `dvc metrics diff` and `dvc plots diff` compare the current branch with `main` in a pull request, and `dvc push` / `dvc pull` move artifacts to and from the remote. Alternatives (lakeFS, Delta Lake, Iceberg) differ in mechanics, not in the core idea: data needs a version you can name.

### CML

CML ("Continuous Machine Learning") is the reporting layer that connects a training run to code review (https://cml.dev/). A workflow trains the model, writes metrics and plots to `report.md`, and `cml comment create report.md` posts it as a pull request comment. `cml runner launch` can provision a cloud GPU runner for the duration of the job.

The value is behavioral as much as technical: model quality lands where review happens, instead of in a dashboard nobody opens during review.

### Registry and metadata

A **model registry** is a versioned store of trained models with metadata, so a deployment can refer to an alias like `production` instead of a file path. MLflow Model Registry is one implementation (https://mlflow.org/docs/latest/model-registry.html).

The **metadata store** around it records what the Google whitepaper lists: pipeline and component versions, parameters, pointers to artifacts and metrics, and a pointer to the previous model so a rollback is possible (MLOps whitepaper). Add lineage across the three axes and "which model is in production, trained on what data, from which commit?" becomes answerable.

## Continuous training

### Triggers

Google lists five trigger kinds: on demand, on a schedule, on availability of new training data, on model performance degradation, and on significant changes in data distributions (MLOps whitepaper). In practice they form a ladder:

- **Calendar.** Simple, never stale by more than the period, but wastes GPU when nothing changed and can be days late when drift starts mid-period.
- **Volume.** Retrain after N new labels. Ties training to new information, but assumes all new data is equally informative.
- **Drift.** Retrain when feature or prediction distributions move past a threshold. Reacts before labels arrive, but "how much is enough" is a hard threshold and false alarms are expensive.
- **Performance.** Retrain when a live metric (precision, loss, dollars) drops. Most direct, slowest to measure: it needs traffic and labels with enough statistical power.

Rules of ML #8 asks the question before all of them: **know the freshness requirement** (https://developers.google.com/machine-learning/guides/rules-of-ml). If a week-old model is fine, a daily retrain is waste.

### The loop

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A loop of six boxes. Top row, left to right: monitor, trigger, validate data. Bottom row, right to left: train, gate, deploy. An arrow runs from validate data down to train, and a dashed arrow returns from deploy to monitor.">
<text class="h" x="20" y="22">The continuous-training loop</text>
<rect class="bxa" x="20" y="44" width="130" height="48"/>
<text class="s" x="30" y="64">monitor</text>
<text class="s m" x="30" y="80">quality + drift</text>
<rect class="bxa" x="175" y="44" width="130" height="48"/>
<text class="s" x="185" y="64">trigger</text>
<text class="s m" x="185" y="80">when to retrain</text>
<rect class="bxa" x="330" y="44" width="130" height="48"/>
<text class="s" x="340" y="64">validate data</text>
<text class="s m" x="340" y="80">schema, skew</text>
<path class="la" d="M150,68 H175" marker-end="url(#r458c)"/>
<path class="la" d="M305,68 H330" marker-end="url(#r458c)"/>
<path class="la" d="M395,92 V150" marker-end="url(#r458c)"/>
<rect class="bxa" x="330" y="150" width="130" height="48"/>
<text class="s" x="340" y="170">train</text>
<text class="s m" x="340" y="186">same pipeline</text>
<rect class="bxo" x="175" y="150" width="130" height="48"/>
<text class="s" x="185" y="170">gate</text>
<text class="s m" x="185" y="186">beats champion</text>
<rect class="bxo" x="20" y="150" width="130" height="48"/>
<text class="s" x="30" y="170">deploy</text>
<text class="s m" x="30" y="186">canary → 100%</text>
<path class="lo" d="M330,174 H305" marker-end="url(#r458c)"/>
<path class="lo" d="M175,174 H150" marker-end="url(#r458c)"/>
<path class="lw dash" d="M85,150 V92" marker-end="url(#r458c)"/>
<text class="s wa" x="20" y="232">retraining without a gate just ships bugs faster</text>
<text class="s m" x="20" y="254">rollback keeps the previous model registered</text>
<defs><marker id="r458c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Monitoring closes the loop: it produces the evidence that triggers the next train, and the gate decides whether the result may replace the champion.</figcaption>
</figure>

The loop is: **monitor → trigger → validate data → train → evaluate/gate → register → deploy (canary, shadow or A/B) → monitor**. Rollback is part of it, not an afterthought: the previous model stays registered and deployable.

Three rollout patterns, from the CD4ML article:

- **Shadow model:** same traffic, predictions logged, nothing served. Cheapest way to compare on real data.
- **Canary:** a small traffic share gets the new model. Watch error rate and business metrics.
- **A/B / competing models:** split traffic and compare with statistical power. More complex, needs enough traffic and time.

Online learning is a different beast: the model keeps changing in production, so versioning the artifact is not enough; you must also version the data it saw (CD4ML).

### What goes wrong

- **Retraining on stale labels teaches the past.** If labels arrive 30 days late, a weekly retrain is mostly learning from last month.
- **Feedback loops.** The model's decisions shape the data it trains on next (alerted fraud gets investigated, so only alerted fraud gets labels). Log what the model saw, keep a holdout, and prefer serving-time features (Rules of ML #29 and #36).
- **Auto-retrain launders a data bug.** Without data CI, automation just moves a broken model to production faster.
- **Drift is not always concept drift.** Input drift may be harmless re-sampling; a performance drop is the ground truth. Use drift to get earlier warning, performance to confirm.
- **Model churn breaks attribution.** If a model changes every day, A/B results and business attribution get noisy. Batch retraining (for example weekly) is often easier to measure than continuous online updates.
- **No review of the gate.** A gate with a badly chosen metric, or one that excludes slices, is worse than a human because it looks objective.

## MLOps maturity, without the theatre

Google's three levels are a ladder, not a badge (MLOps whitepaper):

- **Level 0, manual:** notebook → model file → handoff to engineering; no CI, no CD, no active monitoring.
- **Level 1, ML pipeline automation:** the training pipeline is automated and runs in production for CT; data and model validation are part of it; deployment of the model is automated.
- **Level 2, CI/CD automation:** the pipeline itself is built, tested and deployed by an automated CI/CD system. Data scientists can change a component and have it tested and deployed without manual steps.

Most teams get more value from **data validation plus a model registry plus a rollback path** than from fully automating retraining. Build in that order. The long read's "From Notebook to Pipeline" point applies: decomposition comes first; CI/CD, CT and orchestration without it are theatre.

## A minimal stack that works

- Git for code, DVC (or lakeFS/Delta) for data and model versions.
- GitHub Actions as the orchestrator, with a self-hosted GPU runner for model CI.
- pytest for unit/integration, TFDV or Great Expectations for data.
- One evaluation script that writes `metrics.json` plus a per-slice table; a gate script that compares against the champion.
- A registry (MLflow or the platform's) as the handoff to deployment.
- CML to put the metrics on the pull request.
- Canary plus rollback in the deployment system.
- A drift monitor (Evidently, WhyLabs, Arize, or a simple PSI job) feeding the trigger.

## Checklist

- [ ] Code tests run on every commit in minutes.
- [ ] Data is validated before training, and training data is compared with serving data.
- [ ] The model gate compares with the champion on the average, on important slices, on fairness and on latency.
- [ ] Metrics and plots are posted on the pull request.
- [ ] Code, data, config and model versions are linked (lineage).
- [ ] Deployment refers to a registry alias, not a file path.
- [ ] Canary and rollback exist and have been exercised.
- [ ] The retrain trigger is chosen from evidence (freshness requirement), not habit.
- [ ] Served quality is monitored, not only uptime.
- [ ] A training-serving skew test exists.

## Sources

- CD4ML, Continuous Delivery for Machine Learning, Martin Fowler: https://martinfowler.com/articles/cd4ml.html
- Google Cloud, MLOps: Continuous delivery and automation pipelines in ML: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- Sculley et al., Hidden Technical Debt in Machine Learning Systems: https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf
- Breck et al., The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction, IEEE Big Data 2017
- Zinkevich, Rules of Machine Learning: https://developers.google.com/machine-learning/guides/rules-of-ml
- TensorFlow Data Validation: https://www.tensorflow.org/tfx/data_validation/get_started
- Great Expectations: https://docs.greatexpectations.io/docs/core/introduction/try_gx
- Fairlearn assessment guide: https://fairlearn.org/main/user_guide/assessment/index.html
- GitHub Actions workflow syntax: https://docs.github.com/en/actions/using-workflows/workflow-syntax-for-github-actions
- DVC, CI/CD for machine learning: https://dvc.org/doc/use-cases/ci-cd-for-machine-learning
- CML: https://cml.dev/
- MLflow Model Registry: https://mlflow.org/docs/latest/model-registry.html
