# 442 — The Full Lifecycle

**Part:** 12 MLOps
**Status:** done
**Started:** 2026-12-22
**Method:** Read the same-part long read first, then the primary sources; every stage name was cross-checked in at least two frameworks before it was written down.

## What we are looking at

"The full lifecycle" sounds like a process diagram with arrows. It is, but the arrows are the
interesting part. A model is not shipped once and left alone: the system keeps producing
predictions, the world keeps changing, the predictions keep changing the world, and the data
that the next model learns from is partly produced by the previous model. The lifecycle is a
loop with a memory, and every stage of that loop leaves behind something that must be
maintained.

Three literatures describe the same loop with different words:

- **Process frameworks** (CRISP-DM, TDSP, the Google MLOps guide, the AWS ML Lens) say what
  a project does, in order.
- **Risk frameworks** (NIST AI RMF, the EU AI Act, bank model risk guidance) say what must be
  documented, measured and audited while it runs.
- **The engineering literature** (Sculley et al. 2015, the ML Test Score, data cascades)
  says what actually breaks and why.

The first two describe intent. The third describes cost. Taken together, the lifecycle has a
stable shape: about eight stages, each turning one artifact into another, each adding a
specific kind of debt.

## One loop, five names

<figure class="dg">
<svg viewBox="0 0 480 382" role="img" aria-label="Five frameworks cutting the same lifecycle differently: CRISP-DM has six phases, TDSP five stages, the Google MLOps guide eight steps, the AWS ML Lens six phases, and NIST AI RMF four functions that span every stage.">
<text class="h" x="16" y="22">Same loop, different scissors</text>
<rect class="bx" x="16" y="34" width="448" height="64" rx="6"/>
<text class="h" x="26" y="54">CRISP-DM</text>
<text class="s m" x="26" y="72">6 phases</text>
<text class="s" x="140" y="52">Business Understanding · Data Understanding</text>
<text class="s" x="140" y="68">Data Preparation · Modeling</text>
<text class="s" x="140" y="84">Evaluation · Deployment</text>
<rect class="bx" x="16" y="102" width="448" height="64" rx="6"/>
<text class="h" x="26" y="122">TDSP</text>
<text class="s m" x="26" y="140">Microsoft · 5 stages</text>
<text class="s" x="140" y="120">Business Understanding · Data Acquisition</text>
<text class="s" x="140" y="136">and Understanding · Modeling</text>
<text class="s" x="140" y="152">Deployment · Customer Acceptance</text>
<rect class="bx" x="16" y="170" width="448" height="64" rx="6"/>
<text class="h" x="26" y="190">Google</text>
<text class="s m" x="26" y="208">MLOps guide · 8 steps</text>
<text class="s" x="140" y="188">extraction · analysis · preparation</text>
<text class="s" x="140" y="204">training · evaluation · validation</text>
<text class="s" x="140" y="220">serving · monitoring</text>
<rect class="bx" x="16" y="238" width="448" height="64" rx="6"/>
<text class="h" x="26" y="258">AWS</text>
<text class="s m" x="26" y="276">ML Lens · 6 phases</text>
<text class="s" x="140" y="256">business goal · problem framing</text>
<text class="s" x="140" y="272">data processing · model development</text>
<text class="s" x="140" y="288">model deployment · model monitoring</text>
<rect class="bx" x="16" y="306" width="448" height="64" rx="6"/>
<text class="h" x="26" y="326">NIST AI RMF</text>
<text class="s m" x="26" y="344">4 functions · every stage</text>
<text class="s" x="140" y="324">Govern · Map · Measure · Manage</text>
<text class="s" x="140" y="340">plus TEVV (test, evaluation, verification,</text>
<text class="s" x="140" y="356">validation) running through all of it</text>
</svg>
<figcaption>The frameworks disagree about the number of stages and agree about the shape: frame, get data, model, ship, watch, learn.</figcaption>
</figure>

The differences are about where the line is drawn, not what is inside:

| Stage | CRISP-DM | TDSP | Google (8 steps) | AWS ML Lens |
|---|---|---|---|---|
| Frame | Business Understanding | Business Understanding | define use case, success criteria | business goal, problem framing |
| Data | Data Understanding, Data Preparation | Data Acquisition and Understanding | data extraction, analysis, preparation | data processing |
| Experiment | Modeling | Modeling | training, evaluation, validation | model development |
| Package | (inside Deployment) | (inside Deployment) | (inside serving) | (inside deployment) |
| Deploy | Deployment | Deployment, Customer Acceptance | model serving | model deployment |
| Monitor | (loops back) | (loops back) | model monitoring | model monitoring |
| Retrain | (loops back) | (loops back) | (monitoring triggers a new iteration) | (feedback loops) |
| Govern | (implicit) | (implicit) | metadata management | well-architected review |
| Retire | (missing) | (missing) | (missing) | (missing) |

Two things stand out in that table. First, the older process frameworks treat "deployment" as
the end and draw an arrow back to business understanding; the newer ones break deployment into
serving and monitoring because that is where most of the life of the system is spent. Second,
retirement is missing almost everywhere, even though every model eventually dies.

NIST AI RMF is not a competing stage list: its four functions (Govern, Map, Measure, Manage)
are a risk overlay that runs across whatever stages you use. Its lifecycle phases in Figure 2
are Application Context, Data and Input, AI Model, and Task and Output, with test, evaluation,
verification and validation (TEVV) performed throughout.

The cleanest way to see the lifecycle is as a chain of artifacts. Each stage consumes the
previous one and produces something the next stage can check:

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The artifact chain: data produces a dataset snapshot, features produce definitions, experiment produces a model and card, package produces an image digest, deploy produces an endpoint at 5 percent traffic, monitor produces logs and outcomes, and those logs return as the next dataset.">
<defs><marker id="r442a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">Every stage hands the next one an artifact</text>
<rect class="bx" x="16" y="44" width="136" height="46" rx="5"/>
<text class="s m" x="26" y="60">data</text>
<text x="26" y="78">dataset v42</text>
<rect class="bx" x="172" y="44" width="136" height="46" rx="5"/>
<text class="s m" x="182" y="60">features</text>
<text x="182" y="78">definitions v3</text>
<rect class="bx" x="328" y="44" width="136" height="46" rx="5"/>
<text class="s m" x="338" y="60">experiment</text>
<text x="338" y="78">model v7 + card</text>
<path class="ln" d="M152,67 H170" marker-end="url(#r442a)"/>
<path class="ln" d="M308,67 H326" marker-end="url(#r442a)"/>
<path class="ln" d="M396,90 V142" marker-end="url(#r442a)"/>
<rect class="bx" x="328" y="144" width="136" height="46" rx="5"/>
<text class="s m" x="338" y="160">package</text>
<text x="338" y="178">image digest</text>
<rect class="bx" x="172" y="144" width="136" height="46" rx="5"/>
<text class="s m" x="182" y="160">deploy</text>
<text x="182" y="178">endpoint, 5%</text>
<rect class="bx" x="16" y="144" width="136" height="46" rx="5"/>
<text class="s m" x="26" y="160">monitor</text>
<text x="26" y="178">logs + outcomes</text>
<path class="ln" d="M326,167 H310" marker-end="url(#r442a)"/>
<path class="ln" d="M170,167 H154" marker-end="url(#r442a)"/>
<path class="ln dash" d="M16,167 H6 V67 H14" marker-end="url(#r442a)"/>
<text class="s m" x="16" y="222">dashed: logs and outcomes become the next dataset,</text>
<text class="s m" x="16" y="240">so the loop has memory</text>
</svg>
<figcaption>The lifecycle as a chain of artifacts: each box is something you can version, test and hand to the next stage.</figcaption>
</figure>


## Stage by stage

The eight stages below are a synthesis: each one exists in at least three of the frameworks
above, and each one has a characteristic artifact and a characteristic debt.

### 1. Frame: from a business problem to a metric

**What happens.** Someone says "reduce chargebacks". That becomes a prediction task ("rank
transactions by fraud probability"), a decision ("block or approve"), and a number
("chargeback rate at a fixed approval rate").

**What it leaves behind.** A metric definition, a baseline, and a written purpose. In banking
this document is itself a regulated artifact: SR 26-2 (April 2026, which replaced SR 11-7)
expects model purpose and use to be documented and validated.

**The debt.** A proxy metric that stops tracking the goal. Fraud models are punished for
false positives and rewarded for catching fraud, and both are proxies for "does the business
lose less money". Sculley et al. call the wider problem *entanglement*: the model is wired
into a business process, so the metric and the process change each other. Their sentence for
it is the CACE principle, "Changing Anything Changes Everything", and it applies to the
choice of metric as much as to a feature.

### 2. Data: the stage that is never finished

**What happens.** Collect, join, clean, label, split, validate, and freeze a snapshot. Write
down what it is.

**What it leaves behind.** A versioned snapshot with a hash, a schema, train/validation/test
splits, and ideally a datasheet (Gebru et al. 2018) that records motivation, composition,
collection process, and intended uses.

**The debt.** Sculley's section title is a claim: *Data Dependencies Cost More than Code
Dependencies*. Data dependencies are **unstable** (a dependency you do not control changes
its meaning), **underutilized** (a feature you pay for and barely use), or **correlated**
(two features that move together, so the model credits the wrong one and breaks when the
correlation does). Feeding one model's output into another creates a **correction cascade**:
improving the inner model can make the outer system worse.

Sambasivan et al. (2021) put a name on the compounded version: **data cascades**, "compounding
events causing negative, downstream effects from data issues". Across 53 AI practitioners in
high-stakes domains they found cascades pervasive (92% prevalence), invisible, delayed, and
often avoidable. Their title is the summary: *"Everyone wants to do the model work, not the
data work."* A cascade is not one bad file. It is a bad label that a model learns, whose
output is used to select more data, which confirms the label.

### 3. Experiment: train, tune, compare, decide

**What happens.** Try models and features, tune hyperparameters, evaluate on held-out data,
compare against the baseline and the model in production.

**What it leaves behind.** A run record (code commit, data hash, config, environment, seed),
metrics overall and per slice, and a candidate model.

**The debt.** *Configuration debt*: Sculley et al. note that "the number of lines of
configuration can far exceed the number of lines of the traditional code", and that
configuration is often treated as an afterthought that needs no tests. Then *dead
experimental codepaths*: flags and branches that nobody removed and nobody dares delete.
Then reproducibility debt: a result you cannot rebuild from its record is not a result.

The countermeasure is a test suite that is specific about ML systems. The **ML Test Score**
(Breck et al. 2017) is 28 tests in four sections of seven: **data**, **model development**,
**ML infrastructure**, and **monitoring**. Each test scores 0 (absent), 0.5 (done manually),
or 1 (automated and repeated), and the overall score is the *minimum* of the four section
totals. That minimum is the design decision worth remembering: excellent model tests cannot
compensate for no monitoring.

### 4. Package: freeze what you tested

**What happens.** Take the model and its environment, build an immutable artifact, run the
tests, and attach the documentation.

**What it leaves behind.** A container image with a digest, a lockfile, and a model card
(Mitchell et al. 2018) that records intended use, factors, metrics, evaluation data, and
ethical considerations.

**The debt.** *Glue code* and *abstraction debt*. Sculley et al. describe systems that are
"at most 5% machine learning code and at least 95% glue code", built out of general-purpose
packages that were never designed to compose. The **multiple-language smell** makes it
worse: a bit of R for the statistics, Python for training, Java for serving, SQL for the
features, and nobody who can read all of it.

In ML, continuous integration has to test more than code. The Google MLOps guide's wording:
CI "is no longer only about testing and validating code and components, but also testing and
validating data, data schemas, and models."

### 5. Deploy: the model meets its real inputs

**What happens.** Serve the artifact (batch, online API, or edge), roll it out gradually
(canary, shadow, A/B), and keep a rollback target.

**What it leaves behind.** An endpoint, a traffic split, a deployment record, and a rollback
plan.

**The debt.** *Training-serving skew*: the feature computed in a notebook is not the feature
computed at request time (different join, different window, different null handling). Google's
answer is a feature store, "a centralized repository where you standardize the definition,
storage, and access of features for training and serving", so both paths read the same
definition.

Then *boundary erosion*: ML systems "mix signals together, entangling them and making
isolation of improvements impossible", and the clean module boundary you drew is not
enforced by a compiler. Then *undeclared consumers*: someone found your prediction table
and wired it into their dashboard, so your model now has users you cannot see and cannot
migrate.

### 6. Monitor: the stage that catches everything else

**What happens.** Watch service health, input distributions, prediction distributions, and
eventually quality against labels. Alert, triage, roll back.

**What it leaves behind.** Dashboards, alerts, incident records, and the logs that become
tomorrow's training data.

**The debt.** *Hidden feedback loops* and silent failure. The canonical failure is not a
crash: the API returns 200 OK, latency is fine, and the fraud approval rate has doubled. A
health check tests the plumbing, not the prediction.

The monitoring section of the ML Test Score is explicit about what to watch: upstream
dependency changes, data invariants in training and serving, training/serving feature
parity, model staleness, numerical stability, compute regressions, and prediction quality on
served data. The signals also arrive at very different speeds: a dead service is visible in
seconds, a schema change in hours, prediction drift in hours to days, actual quality only
when labels arrive (days to weeks), and the business KPI last of all. The further from the
model, the later the alarm.

### 7. Retrain: closing the loop, carefully

**What happens.** A trigger fires (calendar, new data, drift, quality drop) and the pipeline runs again: data, train, evaluate, gate, deploy.

**What it leaves behind.** A new candidate, a gate result, and a record of why the retrain happened.

**The debt.** *Degenerate feedback loops*. Jiang et al. (2019) describe recommenders whose
decisions "can influence user beliefs and preferences which in turn affect the feedback the
learning algorithm receives". Train on what the model chose to show, and the model learns
that its own choices are the truth. Diversity collapses, the model gets more confident, and
the metric improves while the product gets worse. The same shape appears in fraud (blocked
transactions never generate a fraud label) and in hiring (the model's shortlist decides who
gets interviewed).

There is a second, subtler loop: two systems influencing each other indirectly through the
world, which Sculley calls a *hidden* loop. Two banks' fraud models, each adapting to the
other's blocks, is a hidden loop.

### 8. Govern: the stage that is not a stage

**What happens.** Documentation, risk assessment, access control, audit trail, change approval, incident review.

**What it leaves behind.** Model cards, datasheets, risk registers, logs with retention, approvals, and audit reports.

**The debt.** Documentation debt, and the fact that governance written at the end is fiction.
The frameworks say this in different languages:

- **NIST AI RMF 1.0** makes Govern a cross-cutting function: it "is designed to be a cross-cutting function to inform and be infused throughout the other three functions" (Map, Measure, Manage).
- **EU AI Act** (Regulation 2024/1689) requires high-risk systems to have a risk management system that "shall be understood as a continuous iterative process planned and run throughout the entire lifecycle" (Article 9), automatic logging for traceability (Article 12), and a documented post-market monitoring system (Article 72).
- **SR 26-2** (the Fed/OCC/FDIC model risk guidance issued 17 April 2026, replacing SR 11-7) organizes the same concern as model development, validation, and use with ongoing monitoring.

The common structure is: a written purpose, a measured behavior, an independent check, and a
record that survives the people who made the model.

### 9. Retire: the stage nobody draws

**What happens.** Traffic goes to zero, consumers migrate, the artifact is archived, the data retention clock starts.

**What it leaves behind.** A decommission record and a list of everything still calling it.

**The debt.** *Zombie models* and *undeclared consumers* again. A model that nobody owns but
everybody calls is a dependency with no maintainer. NIST AI RMF puts decommissioning inside
the lifecycle for exactly this reason; most stage diagrams do not.

## The debts, by type

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A trunk of ML system debt with six branches: data dependencies, entanglement, feedback loops, anti-patterns, configuration debt and changes in the external world, each with its named sub-debts.">
<text class="h" x="16" y="22">The debts an ML system carries</text>
<line class="ln" x1="30" y1="48" x2="30" y2="292"/>
<circle class="fa" cx="30" cy="60" r="4"/>
<text class="h" x="44" y="64">data dependencies</text>
<text class="s m" x="44" y="82">unstable · underutilized · correlated</text>
<circle class="fa" cx="30" cy="104" r="4"/>
<text class="h" x="44" y="108">entanglement</text>
<text class="s m" x="44" y="126">CACE · correction cascades · undeclared consumers</text>
<circle class="fa" cx="30" cy="148" r="4"/>
<text class="h" x="44" y="152">feedback loops</text>
<text class="s m" x="44" y="170">direct · hidden · the model changes its own training data</text>
<circle class="fa" cx="30" cy="192" r="4"/>
<text class="h" x="44" y="196">anti-patterns</text>
<text class="s m" x="44" y="214">glue code · pipeline jungles · dead codepaths</text>
<text class="s m" x="44" y="230">abstraction debt · multiple-language smell</text>
<circle class="fa" cx="30" cy="248" r="4"/>
<text class="h" x="44" y="252">configuration debt</text>
<text class="s m" x="44" y="270">more config lines than code lines</text>
<circle class="fa" cx="30" cy="292" r="4"/>
<text class="h" x="44" y="296">changes in the external world</text>
<text class="s m" x="44" y="314">users, competitors and fraudsters adapt</text>
</svg>
<figcaption>Sculley et al. named these debts in 2015; each one still shows up at a different stage of the lifecycle.</figcaption>
</figure>

Sculley et al. group the debt into a few families, and each family has a stage where it is
born:

| Debt | Born at | What it looks like |
|---|---|---|
| Proxy metric | Frame | The dashboard improves, the business does not |
| Data dependencies | Data | A feature's meaning changes upstream |
| Data cascades | Data | A data error compounds through the pipeline |
| Configuration debt | Experiment, Package | The YAML is the real program |
| Dead codepaths | Experiment | Nobody knows which flag is live |
| Glue code, abstraction debt | Package | 95% of the system is plumbing |
| Training-serving skew | Deploy | Two implementations of one feature |
| Undeclared consumers | Deploy, Retire | Someone depends on you quietly |
| Hidden feedback loops | Monitor, Retrain | The model trains on its own output |
| Documentation debt | Govern | The only person who knew left |

The important pattern: **none of these debts is a bug**. Each is a locally reasonable decision
with a delayed cost. That is why the lifecycle needs stage gates and not just good intentions.

## Corrective and degenerate loops

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two feedback loops. In the corrective loop, the model makes an error, a human fixes it, the corrected label retrains the model, and the error shrinks. In the degenerate loop, the model ranks items, they get exposure, users click, and those clicks retrain the model, so diversity collapses.">
<defs><marker id="r442c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="24">Corrective loop</text>
<text class="s ok" x="464" y="24" text-anchor="end">error shrinks</text>
<rect class="bxo" x="16" y="40" width="100" height="34" rx="5"/>
<text class="s" x="66" y="61" text-anchor="middle">model</text>
<rect class="bx" x="130" y="40" width="100" height="34" rx="5"/>
<text class="s" x="180" y="61" text-anchor="middle">error found</text>
<rect class="bx" x="244" y="40" width="100" height="34" rx="5"/>
<text class="s" x="294" y="61" text-anchor="middle">human fix</text>
<rect class="bx" x="358" y="40" width="100" height="34" rx="5"/>
<text class="s" x="408" y="61" text-anchor="middle">clean label</text>
<path class="ln" d="M116,57 H128" marker-end="url(#r442c)"/>
<path class="ln" d="M230,57 H242" marker-end="url(#r442c)"/>
<path class="ln" d="M344,57 H356" marker-end="url(#r442c)"/>
<path class="lo dash" d="M408,74 V92 H66 V76" marker-end="url(#r442c)"/>
<text class="s m" x="237" y="108" text-anchor="middle">retrain on corrected labels</text>
<text class="h" x="16" y="150">Degenerate loop</text>
<text class="s wa" x="464" y="150" text-anchor="end">diversity collapses</text>
<rect class="bxw" x="16" y="166" width="100" height="34" rx="5"/>
<text class="s" x="66" y="187" text-anchor="middle">model</text>
<rect class="bx" x="130" y="166" width="100" height="34" rx="5"/>
<text class="s" x="180" y="187" text-anchor="middle">ranking</text>
<rect class="bx" x="244" y="166" width="100" height="34" rx="5"/>
<text class="s" x="294" y="187" text-anchor="middle">exposure</text>
<rect class="bx" x="358" y="166" width="100" height="34" rx="5"/>
<text class="s" x="408" y="187" text-anchor="middle">clicks</text>
<path class="ln" d="M116,183 H128" marker-end="url(#r442c)"/>
<path class="ln" d="M230,183 H242" marker-end="url(#r442c)"/>
<path class="ln" d="M344,183 H356" marker-end="url(#r442c)"/>
<path class="lw dash" d="M408,200 V218 H66 V202" marker-end="url(#r442c)"/>
<text class="s m" x="237" y="234" text-anchor="middle">retrain on the clicks it caused</text>
</svg>
<figcaption>The same shape of loop, two outcomes: one learns from corrected truth, the other learns from its own shadow.</figcaption>
</figure>

The difference between the two panels is not the algorithm. It is where the labels come from.
In the corrective loop a human or an independent process supplies the truth. In the
degenerate loop the system's own actions generate the labels, so the loop is a mirror, not a
measurement. The mitigations in Jiang et al. are about breaking the mirror: randomization,
exploration, and holding out data the model did not influence.

## What the numbers say

- **5% / 95%**: Sculley et al. describe a system that is "at most 5% machine learning code and at least 95% glue code".
- **28 tests, 4 sections**: the ML Test Score, seven tests each for data, model, infrastructure and monitoring; the final score is the weakest section.
- **92%**: prevalence of data cascades among the 53 practitioners interviewed by Sambasivan et al.
- **8 steps, 3 levels**: Google's data-science steps and its MLOps maturity levels 0 (manual), 1 (automated training pipeline), 2 (CI/CD for the pipeline itself).
- **6 / 5 / 6 / 8 / 4**: the number of phases in CRISP-DM, TDSP, AWS, Google's steps, and NIST's functions. Same loop, different scissors.

## Code: one lifecycle iteration

A lifecycle is a DAG of artifacts. Each line consumes the previous artifact and produces a
new one; the gate is the only place a human decision is encoded.

```python
raw      = extract(source)                   # -> snapshot + schema
data     = validate(raw) and snapshot(raw)   # -> dataset v42 (hash)
features = build_features(data, defs_v3)     # -> feature table
model    = train(features, config, seed)     # -> model v7
report   = evaluate(model, holdout, slices)  # -> metrics per slice
assert report.beats(prod_model, min_delta=0.01)
image    = package(model, env_lock)          # -> image digest
endpoint = canary(image, traffic=0.05)       # -> 5% of traffic
watch(endpoint, signals=[schema, drift, quality, latency])
```

The run record is the other half of the lifecycle: every artifact above must be
reconstructible from it.

```python
run = {"code": git_sha(), "data": dataset_hash("txn:v42"),
       "config": load("train.yaml"), "env": lock_hash("uv.lock")}
model = train(run)
log_run(run, metrics=eval(model), artifact=model)
```

## Common mistakes

- **Treating deployment as the finish line.** In the frameworks that stop at deployment, monitoring is a footnote; in production it is most of the cost.
- **Monitoring infrastructure instead of predictions.** 200 OK is not a quality signal.
- **Retraining on data the model influenced** without a holdout or randomization.
- **Versioning code but not data.** The model is code + data + config + environment.
- **Writing governance at the end.** NIST, the EU AI Act and SR 26-2 all describe it as continuous.
- **Never retiring anything.** The lifecycle has an exit; most diagrams pretend it does not.

## Sources

- Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 2015. https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
- Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*, IEEE Big Data 2017. https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
- Sambasivan et al., *"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI*, CHI 2021. https://dl.acm.org/doi/10.1145/3411764.3445518
- Google Cloud, *MLOps: Continuous delivery and automation pipelines in machine learning*. https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- *CRISP-DM Help Overview*, IBM Documentation. https://www.ibm.com/docs/en/spss-modeler/19.0.0?topic=dm-crisp-help-overview
- Microsoft, *Team Data Science Process project planning*. https://docs.microsoft.com/en-us/azure/machine-learning/team-data-science-process/team-data-science-process-project-templates
- AWS, *Well-Architected machine learning lifecycle*, Machine Learning Lens. https://docs.aws.amazon.com/wellarchitected/latest/machine-learning-lens/machine-learning-lifecycle.html
- NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, 2023. https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf
- European Union, *AI Act*, Regulation (EU) 2024/1689, Articles 9, 12 and 72. https://eur-lex.europa.eu/eli/reg/2024/1689/oj
- Federal Reserve, OCC, FDIC, *SR 26-2: Revised Guidance on Model Risk Management*, 17 April 2026. https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm
- Mitchell et al., *Model Cards for Model Reporting*, 2018. https://arxiv.org/abs/1810.03993
- Gebru et al., *Datasheets for Datasets*, 2018. https://arxiv.org/abs/1803.09010
- Jiang et al., *Degenerate Feedback Loops in Recommender Systems*, 2019. https://arxiv.org/abs/1902.10730
- Paleyes, Urma, Lawrence, *Challenges in Deploying Machine Learning: a Survey of Case Studies*, 2022. https://arxiv.org/abs/2011.09926
- Kreuzberger, Kühl, Hirschl, *Machine Learning Operations (MLOps): Overview, Definition, and Architecture*, 2022. https://arxiv.org/abs/2205.02302
- ml-ops.org, *MLOps Principles*. https://ml-ops.org/content/mlops-principles
- Sato, Wider, Windheuser, *Continuous Delivery for Machine Learning (CD4ML)*, martinfowler.com. https://martinfowler.com/articles/cd4ml.html
- MLflow documentation. https://mlflow.org/docs/latest/
- Kubeflow Pipelines documentation. https://www.kubeflow.org/docs/components/pipelines/
- Chip Huyen, *Building A Generative AI Platform*, 2024. https://huyenchip.com/2024/07/25/genai-platform.html
