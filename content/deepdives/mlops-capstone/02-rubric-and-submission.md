# Rubric and submission

## How you are scored

100 points across eight areas, plus up to 10 bonus points. Each area is scored at three levels: **needs work** (0-40% of the points), **good** (40-80%), **excellent** (80-100%). The descriptions below say what separates the levels.

<figure class="dg">
<svg viewBox="0 0 500 310" role="img" aria-label="Horizontal bar chart of rubric points: framing 10, data 15, modeling 15, evaluation 15, serving 15, monitoring 15, LLM path 10, communication 5, for 100 total.">
<text class="h" x="16" y="20">Points by area (100 total)</text>
<text class="s" x="16" y="52">Framing</text>
<rect class="bxa" x="190" y="38" width="180" height="18" rx="3"/>
<text class="s mono m" x="378" y="52">10</text>
<text class="s" x="16" y="84">Data</text>
<rect class="bxa" x="190" y="70" width="270" height="18" rx="3"/>
<text class="s mono m" x="468" y="84">15</text>
<text class="s" x="16" y="116">Modeling</text>
<rect class="bxa" x="190" y="102" width="270" height="18" rx="3"/>
<text class="s mono m" x="468" y="116">15</text>
<text class="s" x="16" y="148">Evaluation</text>
<rect class="bxa" x="190" y="134" width="270" height="18" rx="3"/>
<text class="s mono m" x="468" y="148">15</text>
<text class="s" x="16" y="180">Serving</text>
<rect class="bxa" x="190" y="166" width="270" height="18" rx="3"/>
<text class="s mono m" x="468" y="180">15</text>
<text class="s" x="16" y="212">Monitoring</text>
<rect class="bxa" x="190" y="198" width="270" height="18" rx="3"/>
<text class="s mono m" x="468" y="212">15</text>
<text class="s" x="16" y="244">LLM path</text>
<rect class="bxa" x="190" y="230" width="180" height="18" rx="3"/>
<text class="s mono m" x="378" y="244">10</text>
<text class="s" x="16" y="276">Communication</text>
<rect class="bxa" x="190" y="262" width="90" height="18" rx="3"/>
<text class="s mono m" x="288" y="276">5</text>
<text class="s m" x="16" y="300">Bonus: up to 10 more for a stretch item done properly.</text>
</svg>
<figcaption>Half the grade is in the three areas that prove the system is real: evaluation, serving and monitoring.</figcaption>
</figure>

## The eight areas

### 1. Problem framing and design (10)

**Needs work:** "Predict the intent" with no user, no decision and no metric.
**Good:** a brief with a primary metric, a guardrail and a baseline plan.
**Excellent:** a metric tree tied to a business number, a cost matrix that actually sets thresholds, five failure modes with detection, and capacity arithmetic a reviewer can check.

### 2. Data foundation and reproducibility (15)

**Needs work:** one CSV, one notebook cell, a random split.
**Good:** Parquet, a stratified split, a validator and DVC.
**Excellent:** a one-command rebuild from raw, a data card with real counts, a locked hard test with hashes, a near-duplicate audit across splits, and a corrupted-row test that fails the gate.

### 3. Modeling and experiment tracking (15)

**Needs work:** one model, no baseline, no tracking.
**Good:** two baselines, MLflow runs, a comparison table.
**Excellent:** at least 8 tracked runs with data hashes and git SHAs, a model selected on the hard test set (not the clean one), a registered model with a signature and a card, and a one-command reproduction.

### 4. Evaluation and testing (15)

**Needs work:** accuracy on a hold-out, nothing else.
**Good:** macro-F1, a confusion matrix, a few unit tests.
**Excellent:** clean, shifted and unseen-intent numbers, slices including the worst one, calibration and an abstain threshold justified by cost, invariance/directional/minimum-functionality tests, an API test, and a CI gate that has actually failed once.

### 5. Serving and deployment (15)

**Needs work:** `python app.py` on a laptop.
**Good:** FastAPI with health checks, a Dockerfile, a compose file.
**Excellent:** a clear API contract with schemas and structured errors, a multi-stage image with a non-root user and the model outside the image, a measured load-test table (p50/p95/p99, errors, CPU), a canary or blue-green plan with the watched metric, and a one-command rollback.

### 6. Monitoring and operations (15)

**Needs work:** logs to stdout, no dashboard.
**Good:** Prometheus metrics, a dashboard, one alert.
**Excellent:** the right metrics (latency, prediction mix, confidence, abstain, drift, LLM cost), three alert rules with `for:` durations, a runbook that was followed during a real chaos test, a retraining policy with a champion-challenger step, and a dashboard panel for each alert.

### 7. The LLM path and its evaluation (10)

**Needs work:** a prompt string inside a Python file, no eval.
**Good:** a versioned prompt, structured output, an eval set, a fallback.
**Excellent:** retrieval with citations, injection defence, a judge plus a human agreement number, a measured cache hit rate, a gateway with timeout/retry/circuit breaker, and a cost table with stated assumptions.

### 8. Communication and demo (5)

**Needs work:** a README that says "run main.py".
**Good:** a README with setup, results and limitations.
**Excellent:** a design doc, a 5-minute demo that shows one happy path and one failure, and an honest limitations section that names what you would do next.

## Bands

| Score | Band | What it means |
|---:|---|---|
| 90-110 | distinction | You could hand this to a support team and defend every number |
| 75-89 | strong | Complete system, a few shallow spots |
| 60-74 | pass | The pieces exist, the evidence is thin |
| below 60 | revise | Missing a whole layer (usually data or evaluation) |

## Stretch, up to 10 bonus points

Pick one and do it properly:

- Kubernetes deploy (`kind` is fine) with readiness probes, resource limits and an HPA, plus a screenshot of a rolling update.
- A real A/B test plan: randomisation unit, sample size, one primary metric, one guardrail, and the analysis code (you can simulate the traffic).
- A feature store for ticket metadata (Feast or an honest home-made one) and a training-serving skew test.
- Distil the draft path into a smaller local model and compare cost, latency and quality on your eval set.
- A FinOps report: cost per 1,000 tickets at three traffic levels, with a what-if table.

## Self-check before you submit

Run this list. Every unchecked box is a point you are giving away.

- [ ] A clean clone runs `make data train eval test` without me editing anything.
- [ ] The README has the measured eval table, the load-test table, the image size and the rollback command.
- [ ] The locked test set was touched once, and its hash is unchanged.
- [ ] The worst slice is in the report, not hidden.
- [ ] CI has failed at least once for a real reason.
- [ ] The chaos test fired an alert, and the runbook fixed it.
- [ ] The prompt versions and their eval numbers are in git.
- [ ] No secrets, no PII, no dataset in the image.
- [ ] The demo shows a failure, not only a happy path.
- [ ] Limitations are written by me, not discovered by the reviewer.

## The demo (5 minutes)

1. **30 s** - the user, the pain, one number.
2. **1 min** - the architecture: one diagram, three boxes (data, model, service), the loop around them.
3. **1 min** - the evidence: the honest eval table, the load test, the dashboard.
4. **1 min** - a live request, then a failure: kill the LLM, show the fallback; or feed a shifted ticket, show the abstain.
5. **1 min** - what broke, what you fixed, what you would do next.

Finish on the limitation. A reviewer trusts a person who names the holes.

## Submission

Push to a repository (public, or a zip with the git history) and open an issue in your own repo titled `Capstone submission - <name>` containing:

- the repo link,
- the five commands,
- the eval table, the load-test table and the alert rules in the body,
- the demo link (video or a live URL),
- the model card, data card and design doc as links.

If you want feedback from the BackpropBytes maintainers, open a discussion on the site repo with the same issue body.
