# Band B — Experiments, testing and the platform

Q13–Q26. How a change travels from a tracked experiment to a promoted model, and what "tested" means when the artifact is statistical.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Three pipelines feed a model registry: code CI runs unit tests and build, data CI checks schema, drift and leakage, model CI checks metrics, slices and latency. The registry stores versions with lineage and stage aliases, and continuous delivery promotes a model through shadow, canary and A/B.">
<defs><marker id="ib12Ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="20" text-anchor="middle">Three pipelines, one registry, one way out</text>
<rect class="bx" x="16" y="34" width="150" height="44" rx="5"/>
<text x="91" y="53" text-anchor="middle">Code CI</text>
<text class="s m" x="91" y="69" text-anchor="middle">unit tests · lint · build</text>
<rect class="bx" x="16" y="94" width="150" height="44" rx="5"/>
<text x="91" y="113" text-anchor="middle">Data CI</text>
<text class="s m" x="91" y="129" text-anchor="middle">schema · drift · leakage</text>
<rect class="bx" x="16" y="154" width="150" height="44" rx="5"/>
<text x="91" y="173" text-anchor="middle">Model CI</text>
<text class="s m" x="91" y="189" text-anchor="middle">metrics · slices · latency</text>
<path class="ln" d="M166,56 H190 V116"/>
<path class="ln" d="M166,116 H190"/>
<path class="ln" d="M166,176 H190 V116"/>
<path class="ln" d="M190,116 H211" marker-end="url(#ib12Ba)"/>
<rect class="bxa" x="215" y="76" width="110" height="80" rx="5"/>
<text x="270" y="100" text-anchor="middle">Model registry</text>
<text class="s m" x="270" y="118" text-anchor="middle">version + lineage</text>
<text class="s m" x="270" y="134" text-anchor="middle">stage / alias</text>
<path class="ln" d="M325,116 H366" marker-end="url(#ib12Ba)"/>
<rect class="bxo" x="370" y="76" width="96" height="80" rx="5"/>
<text class="s" x="418" y="98" text-anchor="middle">CD</text>
<text class="s" x="418" y="116" text-anchor="middle">shadow</text>
<text class="s" x="418" y="134" text-anchor="middle">canary → A/B</text>
<text class="s m" x="240" y="220" text-anchor="middle">A model is promoted by evidence, and every promotion can be rolled back to a version.</text>
</svg>
<figcaption>Code, data and model each get their own gate before anything reaches a user.</figcaption>
</figure>

### 13. What must an experiment tracker record for a run to be reproducible? (concept)

The full tuple: code (git commit and diff), data version or hash, config and hyperparameters, environment (lockfile, container digest, CUDA), random seeds, metrics over time, and artifacts (weights, plots, evaluation outputs), plus the hardware. A run is an immutable record with an ID and lineage to its parents. Tools: MLflow, Weights & Biases, Neptune. The test: from the run ID alone, can you identify the exact commit and dataset? If not, the tracker is just a pretty chart.

**Learn:** [Model development path](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 14. What is a model registry, and what belongs in it? (concept)

A versioned catalog of model artifacts plus metadata: the serialized model, its input/output signature, lineage to the training run (code, data, config), evaluation metrics and slices, approval status, owner, and a stage or alias (Staging, Production, Archived) with an audit trail of who promoted what and when. It decouples "training produces an artifact" from "serving loads an artifact", so deployment references an immutable version, not a mutable file path. That gives you rollback (point production back at the previous version) and governance (model cards, approvals).

**Learn:** [Model development path](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 15. Grid, random or Bayesian hyperparameter search? (concept)

Grid search costs exponentially in the number of hyperparameters and wastes trials: most runs in a 2-D grid vary only one dimension at a time. Random search (Bergstra and Bengio) covers more distinct values per dimension for the same budget and finds a good region faster, because only a few hyperparameters really matter. Bayesian optimization (TPE, Gaussian processes) uses past results to propose the next config, which pays off when each trial is expensive. Multi-fidelity variants (successive halving, Hyperband) kill bad trials early. Default: random or Hyperband first, Bayesian when trials are costly and few.

**Learn:** [Model development path](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 16. Why can one holdout number lie about a model? (concept)

Because a single aggregate hides slices (good on average, bad on a minority group), carries sampling noise (on 1,000 test rows a 1 pp difference is inside the confidence interval), can leak (preprocessing fit on all the data), and may not match the deployment distribution (time shift, selection bias). Report per-slice metrics with confidence intervals, use a time-based split for temporal data, and keep a locked test set nobody tunes against.

**Learn:** [Model development path](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 17. Name the classic traps of an ML A/B test. (concept)

Peeking and early stopping without correction (inflates false positives), novelty and primacy effects, interference between users (marketplaces, social networks), metric dilution (only a small share of users see the change), sample-ratio mismatch as a health check, multiple comparisons (pre-register one primary metric or correct), carryover from earlier experiments, and optimizing a proxy that moves while the business metric does not. Guardrails (latency, crash rate, revenue) matter as much as the win metric. Fix the metric, the minimum detectable effect and the duration before the test starts.

**Learn:** [Online experiments](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 18. The offline metric improved but the online metric did not. What happened? (concept)

Likely causes: the offline set does not match the online distribution (new users, new items, seasonality); the proxy metric is wrong (log loss improved, ranking did not); leakage or a bug in the offline set; feedback loops (the model changes the data it is trained on); or the effect is real but too small for the test's power. Interaction with other systems (caching, business filters) can also eat it. Diagnose by comparing distributions, running a shadow deployment that logs live predictions, slicing the results, and auditing the offline set for representativeness.

**Learn:** [Online experiments](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Model development long read](../notes/model-development.html)

### 19. Shadow, canary, blue-green, A/B: which one when? (concept)

Shadow: the new model runs on live traffic but its output is not served, so you compare predictions and errors with zero user impact (but you learn nothing about latency and cost savings). Canary: serve a small percentage, watch error, latency and business guardrails, ramp if healthy, roll back fast. Blue-green: two complete environments, switch all traffic at once, instant rollback, but no gradual comparison. A/B: split users for a statistically valid product comparison over days or weeks. A typical path is shadow, then canary for technical health, then A/B for product effect, then full rollout.

**Learn:** [Online experiments](../parts/12-mlops.html#experimentation-tracking-registry-evaluation-a-b-tests) · [Deployment and serving long read](../notes/deployment-serving.html)

### 20. Why is ML CI/CD three pipelines and not one? (concept)

Because three things change independently: code (unit tests, lint, build), data (schema, ranges, distribution, leakage checks on the training set), and the model (evaluation gates: metric thresholds, slices, fairness, robustness, latency and cost budget). A code-only pipeline can ship a worse model trained on bad data; a data-only check can miss a model regression. All three end in a deployable artifact in the registry, and CD promotes it through shadow and canary. Google's guidance calls this CI, CD and CT (continuous training).

**Learn:** [Testing, CI/CD and the ML platform](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 21. What is continuous training, and what triggers a retrain? (concept)

Continuous training is the automation that retrains and re-evaluates a model on new data as part of the pipeline. Four common triggers: on demand (a human asks), on a schedule (nightly or weekly), on new training data arriving, and on performance degradation or drift alerts. Every retrain must pass the same evaluation gates and go through shadow and canary, and the previous model must stay available for rollback. Beware retraining on feedback-loop-contaminated labels: only the loans you accepted have outcomes.

**Learn:** [Continuous training](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 22. What are invariance and directional tests? (concept)

Behavioral tests written against model behavior, not code internals. Invariance: changing an input that should not matter (a name, a typo in a comment, padding) must not change the prediction. Directional: changing an input in a known direction must move the output the expected way (raising income should not lower a credit limit; adding a spam word should not lower spam probability). They catch learned shortcuts and preprocessing bugs that unit tests miss. Generate many examples per rule (CheckList-style) and keep them as a regression suite across retraining.

**Learn:** [ML testing](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 23. What do data tests check before training? (concept)

Schema (columns, dtypes, units), completeness (null rate per column), ranges and validity (age 0–120, probabilities in [0,1]), uniqueness of keys, referential integrity across tables, distribution compared to a reference (PSI or KS on key features), label sanity (rate, balance, impossible values), leakage checks (feature timestamp after label time), and row-count anomalies. They run on every pipeline execution and fail before the expensive training step. Tools: Great Expectations, Pandera, dbt tests, Evidently.

**Learn:** [ML testing](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 24. Why do you need unit tests for feature logic? (concept)

Because the same feature gets computed in more than one place (backfill, training, serving, dashboard), and silent divergence is the classic training-serving skew bug: nothing crashes, the model just gets different inputs. Tests pin the definition with small hand-computable examples and check window boundaries (does "last 30 days" include today?), time zones, null handling, and parity between batch and streaming implementations (feed the same events to both and compare). Treat a feature definition as an API with a contract.

**Learn:** [ML testing](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 25. What does a model validation gate check before promotion? (concept)

Metric thresholds on the holdout and per-slice minimums, comparison against the current champion, fairness and robustness checks where relevant, calibration, latency and cost budgets, explainability artifacts (importance, error examples), a model card, and a reproducible lineage link to the training run and data. It should fail closed: no gate, no promotion. Human approval can sit on top for high-stakes models. The gate is the difference between "we trained a model" and "we may serve it".

**Learn:** [Testing, CI/CD and the ML platform](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [MLOps long read](../notes/mlops.html)

### 26. What is infrastructure as code, and why does it matter for ML? (concept)

IaC (Terraform, Pulumi, CloudFormation) declares infrastructure, clusters, GPU node pools, buckets, IAM, endpoints, in versioned files that are reviewed, planned and applied instead of clicked in a console. Benefits: reproducible environments, peer review, rollback, no "snowflake" servers nobody dares touch, and parity between staging and production. For ML it also captures expensive resources (GPU autoscaling config, quotas) and prevents config drift between the training and serving environments. Watch the state file and keep secrets out of it.

**Learn:** [Infrastructure as code and DevOps](../parts/12-mlops.html#testing-ci-cd-the-ml-platform) · [Version control with Git long read](../notes/version-control-with-git.html)
