# Band A — Lifecycle and data foundations

Q1–Q12. Why ML systems need their own operations, what actually rots, and the data layer every later band stands on.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="The ML lifecycle as a loop: data feeds training, training feeds evaluation, evaluation feeds deployment, deployment feeds monitoring, and monitoring sends a retrain trigger back to data. Below, a note says models rot from data drift, concept drift and upstream changes.">
<defs><marker id="ib12Aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">The loop MLOps keeps running</text>
<rect class="bx" x="20" y="42" width="76" height="38" rx="5"/>
<text x="58" y="66" text-anchor="middle">Data</text>
<rect class="bx" x="111" y="42" width="76" height="38" rx="5"/>
<text x="149" y="66" text-anchor="middle">Train</text>
<rect class="bx" x="202" y="42" width="76" height="38" rx="5"/>
<text x="240" y="66" text-anchor="middle">Evaluate</text>
<rect class="bx" x="293" y="42" width="76" height="38" rx="5"/>
<text x="331" y="66" text-anchor="middle">Deploy</text>
<rect class="bx" x="384" y="42" width="76" height="38" rx="5"/>
<text x="422" y="66" text-anchor="middle">Monitor</text>
<path class="ln" d="M96,61 H107" marker-end="url(#ib12Aa)"/>
<path class="ln" d="M187,61 H198" marker-end="url(#ib12Aa)"/>
<path class="ln" d="M278,61 H289" marker-end="url(#ib12Aa)"/>
<path class="ln" d="M369,61 H380" marker-end="url(#ib12Aa)"/>
<path class="la" d="M422,80 V112 H58 V84" marker-end="url(#ib12Aa)"/>
<text class="s ac" x="240" y="106" text-anchor="middle">retrain trigger</text>
<text class="s m" x="240" y="136" text-anchor="middle">Models rot with no code change: P(x) drift, P(y|x) concept drift,</text>
<text class="s m" x="240" y="154" text-anchor="middle">upstream schema changes, dependency bit-rot.</text>
<text class="s m" x="240" y="180" text-anchor="middle">Code, data and model all move: version all three.</text>
</svg>
<figcaption>A model is never "done"; it is kept alive by the loop around it.</figcaption>
</figure>

### 1. What is MLOps, and why is it not just DevOps with a model file? (concept)

MLOps is the set of practices and tooling that keeps an ML system healthy from experiment to production: versioning code, data and models, automating training and deployment, testing, monitoring and governance. DevOps already covers code, builds and infrastructure, but ML adds two more moving inputs, data and the learned model, plus a statistical output that can degrade with no code change at all. A model can pass every unit test and still be wrong because the world moved. That is why MLOps needs data validation, model evaluation gates, drift monitoring and retraining, not just CI/CD.

**Learn:** [Why MLOps exists](../parts/12-mlops.html#why-mlops-exists-the-lifecycle-and-its-debts) · [MLOps long read](../notes/mlops.html)

### 2. Name the three moving parts of an ML system and explain why a model "rots". (concept)

Code, data and model (including hyperparameters and the environment). Rot comes from three directions. The world changes, so `P(y|x)` changes: fraudsters adapt and a model trained on last year's behaviour gets worse (concept drift). The input distribution changes, so `P(x)` changes: a new device, a new user segment, or an upstream pipeline that now sends nulls (data drift). And the environment bit-rots: dependency versions, API schemas, feature code. Nothing throws an exception, which is the point: performance decays silently. Monitor inputs, outputs and labels, and retrain on triggers.

**Learn:** [Why models rot](../parts/12-mlops.html#why-mlops-exists-the-lifecycle-and-its-debts) · [MLOps long read](../notes/mlops.html)

### 3. Describe MLOps maturity levels 0, 1 and 2. (concept)

Level 0 is manual: notebooks and scripts, training run by hand, deployment a handoff, no continuous training, every release a fire drill. Level 1 automates the ML pipeline (data validation, feature engineering, training, evaluation) so continuous training becomes possible, with CI for the pipeline and CD for the prediction service. Level 2 automates CI/CD for the pipeline itself: a change to pipeline code or data is tested and deployed automatically, and source code is the single source of truth. The levels measure automation maturity, not model quality: a level 2 shop can still ship a bad model if the evaluation gate is weak.

**Learn:** [MLOps maturity levels](../parts/12-mlops.html#why-mlops-exists-the-lifecycle-and-its-debts) · [MLOps long read](../notes/mlops.html)

### 4. What is "hidden technical debt" in ML systems? (concept)

Sculley et al. (2015) observed that model code is a tiny fraction of a real ML system; the rest is data collection, feature extraction, configuration, serving, monitoring, glue and process. Debt accumulates through entanglement (the CACE principle: Changing Anything Changes Everything), undeclared consumers of model outputs, hidden feedback loops, configuration debt, data dependencies, pipeline jungles and dead experimental code paths. It is "hidden" because it does not look like code debt: it lives in data pipelines and experiment configs. Mitigations: isolate and version everything, treat models as products, keep the pipeline as code, and delete dead paths.

**Learn:** [ML technical debt](../parts/12-mlops.html#why-mlops-exists-the-lifecycle-and-its-debts) · [MLOps long read](../notes/mlops.html)

### 5. Why is a notebook on a laptop not a production system? (concept)

Because it is not reproducible or operable. Cell execution order and hidden state mean the output cannot be re-run from scratch; the environment is unpinned; data is unversioned; there are no tests, no scheduling or retries, no serving, monitoring or rollback. Production needs a parameterized pipeline (functions, not cells), versioned data and artifacts, an immutable environment, automated tests and a deployable artifact. The notebook is fine for exploration; the path out is to extract the code into modules and orchestrate it.

**Learn:** [From notebook to pipeline](../parts/12-mlops.html#why-mlops-exists-the-lifecycle-and-its-debts) · [MLOps long read](../notes/mlops.html)

### 6. Batch, streaming or real-time: how do you choose? (concept)

By the freshness the product needs and the cost of latency. Batch recomputes scores for many rows on a schedule (a nightly churn list): cheapest and simplest. Real-time scores one request in milliseconds (fraud at checkout, search ranking). Streaming continuously consumes events and updates aggregates or features (velocity counts, live dashboards). Many systems are hybrid: streaming features plus a real-time model plus batch training. Price the design honestly: real-time needs a low-latency feature store and capacity planning; streaming needs windowing, late-data handling and exactly-once thinking.

**Learn:** [How data moves](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 7. Data lake, warehouse or lakehouse? (concept)

A lake is cheap object storage for raw files of any shape, schema-on-read: flexible, but it can become a swamp with no governance. A warehouse is structured, schema-on-write, with SQL, governance and fast analytics: excellent for curated tables, expensive for raw or unstructured data. A lakehouse puts open table formats (Delta Lake, Iceberg, Hudi) over object storage to add ACID transactions, schema enforcement and a catalog, so one governed copy serves BI and ML. For ML the lakehouse is attractive because the same tables feed training and dashboards; a pure lake is fine when you mainly need raw data.

**Learn:** [Where data lives](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 8. Why version data like code, and how does DVC do it? (concept)

Because a model is a function of code, data and hyperparameters: if data changes and nobody recorded it, results are not reproducible and bugs cannot be bisected. Git is bad at large binaries. DVC stores the data in a cache or remote and commits a small `.dvc` file holding its hash (and size). Pipeline stages declare dependencies and outputs, so `dvc repro` reruns a stage only when its inputs change, and you can check out the exact data behind any commit. Alternatives: lakeFS, Delta or Iceberg time travel, or dataset hashes recorded in the experiment tracker.

**Learn:** [Versioning data like code](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 9. What is training-serving skew, and how does a feature store prevent it? (concept)

Skew means the features a model sees in training differ from those computed at serving: two implementations of the same transformation (pandas offline vs SQL online), different time windows, or different missing-value fills. The offline metric looks great and online collapses. A feature store keeps one definition per feature, materializes it into an offline store (history for training) and an online store (latest values for serving), and serves both from the same logic. It also gives discovery, reuse and point-in-time joins. It is worth the complexity once two copies of feature logic exist.

**Learn:** [Feature stores and training-serving skew](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 10. What is point-in-time correctness in a feature join? (concept)

When building a training row for an event at time `t`, join only feature values that were actually known at `t` or earlier. Otherwise the future leaks in: the customer's current balance predicting a past fraud, or a label-derived "account closed" flag. The result is optimistic offline metrics that collapse online. Implement it by keeping event time and ingestion time per feature row, joining with an as-of (backward) join, and asserting that no feature timestamp is after the label timestamp.

**Learn:** [Feature stores and training-serving skew](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 11. Cron, Airflow, or an asset-centric orchestrator? (concept)

Cron runs a command on a schedule with no dependency awareness, retries or visibility: fine for one job. Airflow models a DAG of tasks with dependencies, retries, backfills, logs and scheduling; it is the industry default, but task-centric: it knows a task ran, not what data it produced. Asset-centric orchestrators (Dagster, and partly Prefect) make data assets first-class: lineage, freshness checks, and "materialize this asset" instead of "run this task", which fits ML where the outputs are datasets and models. Pick by team scale; the non-negotiables are retries, backfills, lineage and alerting.

**Learn:** [Orchestration and lineage](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)

### 12. What does "data-centric AI" mean, and which data problems actually cost projects most? (concept)

It means improving the data (labels, coverage, consistency, quality) rather than only the model: on many problems, better labels and cleaner inputs beat a fancier architecture. The usual suspects are label noise and inconsistency, missing or duplicate rows, schema drift, sampling bias, leakage, stale data, and vague definitions ("what exactly is a churn label?"). Data failures compound: a small error at the source becomes a wrong label, a biased training set and a silently bad model. Practices that help are data validation tests, label audits, a data contract with the upstream owner, and versioned datasets.

**Learn:** [Data-centric AI](../parts/12-mlops.html#data-foundations) · [Data infrastructure long read](../notes/data-infrastructure.html)
