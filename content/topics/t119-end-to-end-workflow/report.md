# 119 — The End-to-End Workflow

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section's long reads first, then the primary source for each stage; keep only facts that two independent sources agree on; write the stage notes and draw the pictures.

## What we are looking at

A machine learning project is not a model. It is a loop that turns a decision someone has to make into a prediction someone can act on, and then keeps that prediction honest while the world changes. The model is one box in the middle. The boxes around it — framing, data, evaluation, deployment, monitoring — decide whether the project helps anyone.

This note walks the loop stage by stage. For each stage it records the question the stage answers, the artifact it produces, the traps that eat projects there, and the sources that back the claims. The two long reads in this section ([ML Overview & Workflow](../../book/ch04/01-ml-overview-workflow.md) and [Scikit-learn](../../book/ch04/07-scikit-learn.md)) are the starting point; the primary sources below go deeper.

## Sources I read

| Source | What it gives |
|---|---|
| Chapman et al., *CRISP-DM 1.0: Step-by-step data mining guide* (2000) — summary: [Wikipedia](https://en.wikipedia.org/wiki/Cross-industry_standard_process_for_data_mining) | The six-phase lifecycle and its cyclic shape |
| Zinkevich, *Rules of Machine Learning* (Google) — [developers.google.com](https://developers.google.com/machine-learning/guides/rules-of-ml) | 43 engineering rules, from "launch without ML" to training-serving skew |
| scikit-learn docs: [Pipelines](https://scikit-learn.org/stable/modules/compose.html), [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) | The estimator contract and the leakage-safe way to evaluate |
| Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, NeurIPS 2015 — [proceedings](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems) | Why ML systems accumulate maintenance cost that model code does not explain |
| Paleyes, Urma, Lawrence, *Challenges in Deploying Machine Learning: a Survey of Case Studies*, ACM CSUR 2022 — [arXiv:2011.09926](https://arxiv.org/abs/2011.09926) | Challenges found at every stage of real deployments |
| Shankar et al., *Operationalizing Machine Learning: An Interview Study* (2022) — [arXiv:2209.09125](https://arxiv.org/abs/2209.09125) | Velocity, Validation, Versioning: what MLOps work actually is |
| Kreuzberger et al., *MLOps: Overview, Definition, and Architecture* (2023) — [arXiv:2205.02302](https://arxiv.org/abs/2205.02302) | Principles, components and roles of MLOps |
| Google Cloud, *MLOps: Continuous delivery and automation pipelines in machine learning* — [cloud.google.com](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | Maturity levels 0, 1 and 2 |
| Sato, Wider, Windheuser, *Continuous Delivery for Machine Learning* (2019) — [martinfowler.com](https://martinfowler.com/articles/cd4ml.html) | Code, model and data all change; CD4ML for all three |
| Gebru et al., *Datasheets for Datasets*, CACM 2021 — [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) | Documentation a dataset owes its consumers |
| Gama et al., *A Survey on Concept Drift Adaptation*, ACM CSUR 2014; Lu et al., *Learning under Concept Drift: A Review* (2018) — [arXiv:2004.05785](https://arxiv.org/abs/2004.05785) | Drift taxonomy and how models are kept current |
| Cawley & Talbot, *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR 2010 — [jmlr.org](https://jmlr.org/papers/v11/cawley10a.html) | Why the best CV score is an optimistic score |
| Fernández-Delgado et al., *Do we need hundreds of classifiers to solve real world classification problems?*, JMLR 2014 — [jmlr.org](https://jmlr.org/papers/v15/delgado14a.html) | 179 classifiers on 121 datasets: forests and SVMs lead |
| Saito & Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot…*, PLOS ONE 2015 — [journals.plos.org](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) | Why PR curves beat ROC under imbalance |
| Niculescu-Mizil & Caruana, *Predicting Good Probabilities with Supervised Learning*, ICML 2005 | Which learners produce calibrated probabilities |
| Kaufman et al., *Leakage in Data Mining: Formulation, Detection, and Avoidance*, KDD 2011 / TKDD 2012 | A definition and taxonomy of leakage |
| Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*, Neural Computation 1998 | McNemar and 5×2 CV when comparing two models |
| Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction*, IEEE BigData 2017 — [research.google](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) | 28 tests across data, model, infrastructure, monitoring |
| Ng, *Machine Learning Yearning* (2018, deeplearning.ai) | Avoidable bias, human-level performance, optimizing vs satisficing metrics, dev/test distribution mismatch |
| Tukey, *Exploratory Data Analysis* (1977); Anscombe, *Graphs in Statistical Analysis* (1973) — summary: [Wikipedia](https://en.wikipedia.org/wiki/Anscombe%27s_quartet) | EDA as a discipline; why plots beat summary statistics |
| Google, *Practical Advice for Analysis of Large, Complex Data Sets* (2016) — [unofficialgoogledatascience.com](https://www.unofficialgoogledatascience.com/2016/10/practical-advice-for-analysis-of-large.html) | EDA habits that prevent wrong conclusions |

## The End-to-End ML Workflow

Every mature workflow diagram says the same thing in different words: the work is a cycle, not a line. CRISP-DM names six phases — business understanding, data understanding, data preparation, modeling, evaluation, deployment — and draws arrows back from evaluation to modeling and from deployment to the next business question. Google's MLOps architecture adds the engineering view: level 0 is a manual notebook-to-API handoff, level 1 automates the ML pipeline so it can retrain continuously, and level 2 automates the CI/CD around that pipeline as well. Paleyes et al. found deployment challenges at *every* stage, not just at serving time.

The practical consequence: a project is never "done" when a model scores well. It is done when a decision gets better, and it stays done only while someone watches it.

<figure class="dg">
<svg viewBox="0 0 480 440" role="img" aria-label="The six stages of a machine learning project in a loop: frame the decision, collect and understand data, prepare, model, evaluate honestly, deploy and monitor, with a return arrow from monitoring back to the first stage.">
<defs><marker id="t119d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The workflow is a loop</text>
<rect class="bxa" x="70" y="30" width="220" height="40" rx="5"/>
<text x="180" y="55" text-anchor="middle">1 · Frame the decision</text>
<text class="s m" x="304" y="54">what action changes?</text>
<rect class="bx" x="70" y="98" width="220" height="40" rx="5"/>
<text x="180" y="123" text-anchor="middle">2 · Collect &amp; understand data</text>
<text class="s m" x="304" y="122">join, profile, check</text>
<rect class="bx" x="70" y="166" width="220" height="40" rx="5"/>
<text x="180" y="191" text-anchor="middle">3 · Prepare</text>
<text class="s m" x="304" y="190">clean, features, split</text>
<rect class="bx" x="70" y="234" width="220" height="40" rx="5"/>
<text x="180" y="259" text-anchor="middle">4 · Model</text>
<text class="s m" x="304" y="258">baseline → simple → complex</text>
<rect class="bx" x="70" y="302" width="220" height="40" rx="5"/>
<text x="180" y="327" text-anchor="middle">5 · Evaluate honestly</text>
<text class="s m" x="304" y="326">held-out, slices, costs</text>
<rect class="bx" x="70" y="370" width="220" height="40" rx="5"/>
<text x="180" y="395" text-anchor="middle">6 · Deploy &amp; monitor</text>
<text class="s m" x="304" y="394">serve, watch, retrain</text>
<path class="ln" d="M180,70 V94" marker-end="url(#t119d1)"/>
<path class="ln" d="M180,138 V162" marker-end="url(#t119d1)"/>
<path class="ln" d="M180,206 V230" marker-end="url(#t119d1)"/>
<path class="ln" d="M180,274 V298" marker-end="url(#t119d1)"/>
<path class="ln" d="M180,342 V366" marker-end="url(#t119d1)"/>
<path class="lo dash" d="M70,390 H34 V50 H66" marker-end="url(#t119d1)"/>
<text class="s ok" x="180" y="432" text-anchor="middle">monitoring sends you back: retrain, or reframe</text>
</svg>
<figcaption>Six stages, and the last one feeds the first: a deployed model is the start of the next question, not the end of the project.</figcaption>
</figure>

## Problem formulation

This is the stage that decides whether months of work will matter, and it is the one teams skip fastest. The input is a business pain ("we are losing subscribers"), not an ML problem. The output is a precise, measurable prediction task.

The translation has choices. "Which customers will leave?" is binary classification and returns a probability per customer. "How many days until they leave?" is regression or survival analysis and returns a number. "Who should we call first?" is learning to rank and returns an ordered list. "What kinds of customers do we have?" is clustering and returns group assignments. Same pain, four different systems, four different outputs.

A good formulation pins down five things:

- **Unit of prediction** — one row per customer per snapshot date, not one row per event.
- **Label and its timing** — what counts as churn, measured from when, observed when.
- **Prediction time** — the moment features are frozen; every feature must be knowable then.
- **Horizon** — "within the next 30 days", not "eventually".
- **Output and consumer** — a calibrated probability for the retention team, or a ranking for the call queue.

Then three feasibility checks, any of which can stop the project: is there labeled history, are the candidate features plausibly predictive, and can anyone act on the prediction? A model whose output nobody can use is an expensive dashboard.

Finally, set the baseline before any ML. "Nobody churns" at a 5% churn rate is 95% accurate and catches zero churners. A one-line rule ("flag anyone whose usage dropped by half") may reach useful recall. The ML model has to beat those, not zero.

Sources: CRISP-DM business understanding; Google Rules #1 ("don't be afraid to launch a product without machine learning"), #3 and #4; the long read's churn walk-through.

## Objective and metric selection

Three different things are often all called "the metric":

1. **The business objective** — what the organization wants: retained revenue, fewer defaults, faster triage.
2. **The ML metric** — a measurable proxy you optimize: precision at the top 100, PR-AUC, MAE, expected value.
3. **The loss** — what the training algorithm minimizes so it can be differentiable: log loss, squared error, hinge.

They must line up, or the model will be excellent at something nobody wants. Google's Rule #12 says don't overthink the first objective, but Rule #13 says pick something simple, observable and attributable; and if you keep improving the metric while declining to launch, the objective needs revision. Rule #25 is the sharp version: utilitarian performance trumps predictive power. A model with better log loss that produces worse rankings is worse.

Two habits make the choice honest:

- **A single number for comparison.** Ng's rule: pick one *optimizing* metric to maximize, and make the rest *satisficing* metrics that only need to clear a threshold (latency, memory, cost, fairness). "Maximize F1 subject to p99 latency under 100 ms" is a decision; "F1 is 0.7 and latency is 80 ms" is a discussion.
- **A metric that survives imbalance.** Accuracy is the classic trap: with 5% positives, a constant "no" scores 95%. Precision/recall, F1, PR-AUC or cost-weighted utility reflect the thing you care about. Saito & Rehmsmeier showed ROC can look optimistic under strong imbalance while PR curves stay informative.

If the output is a probability that someone will act on, calibration matters as much as ranking: a model that says 0.9 should be right about 90% of the time in that bin. Niculescu-Mizil & Caruana found boosted trees and random forests tend to be miscalibrated, SVMs push scores away from 0 and 1, while logistic regression and Naive Bayes are often closer to calibrated out of the box. And whatever you pick becomes a target, so it will be gamed: Goodhart's law in one line.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A ladder from the business goal to the optimizing metric to the satisficing gates to the training loss. The optimizing metric is the one dial to maximize; the gates only have to pass; the loss is a proxy, not the goal.">
<defs><marker id="t119d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">From goal to loss</text>
<rect class="bxa" x="20" y="30" width="440" height="48" rx="5"/>
<text x="240" y="51" text-anchor="middle">Business goal: keep subscribers</text>
<text class="s m" x="240" y="68" text-anchor="middle">revenue, not accuracy</text>
<path class="ln" d="M240,78 V94" marker-end="url(#t119d3)"/>
<rect class="bxa" x="20" y="96" width="440" height="48" rx="5"/>
<text x="240" y="117" text-anchor="middle">Optimizing metric: precision@100 calls</text>
<text class="s m" x="240" y="134" text-anchor="middle">the one number you maximize</text>
<path class="ln" d="M240,144 V160" marker-end="url(#t119d3)"/>
<rect class="bx" x="20" y="162" width="440" height="48" rx="5"/>
<text x="240" y="183" text-anchor="middle">Satisficing gates: must pass, not maximize</text>
<text class="s m" x="240" y="200" text-anchor="middle">latency &lt; 100 ms · cost &lt; $0.01 · no slice worse</text>
<path class="ln" d="M240,210 V226" marker-end="url(#t119d3)"/>
<rect class="bxw" x="20" y="228" width="440" height="48" rx="5"/>
<text x="240" y="249" text-anchor="middle">Training loss: log loss</text>
<text class="s m" x="240" y="266" text-anchor="middle">a proxy you can differentiate, not the goal</text>
<text class="s ok" x="240" y="298" text-anchor="middle">One dial to maximize; the gates only have to pass.</text>
</svg>
<figcaption>The business goal becomes one optimizing metric plus a few gates; the loss is only the training-time stand-in for the metric.</figcaption>
</figure>

## Project planning

Planning an ML project is planning under uncertainty. You do not know yet whether the signal exists, so a good plan is short, staged and decision-shaped:

- **A definition of done in business terms** — "the retention team's call list beats the usage-drop rule on precision at fixed cost", not "model trained".
- **A baseline and a date** for the first honest number.
- **Milestones that can kill the project** — data audit, signal check, baseline, first model, shadow deployment.
- **Owners** for data, model and serving, because a metric with no owner decays.
- **A risk list** with the usual suspects: labels missing, data stale, join key unreliable, nobody to act on output.

Google's Rule #16 ("plan to launch and iterate") is the planning rule that survives contact with reality: assume this model is the first of many, and spend effort on making the next launch cheap rather than on perfecting this one. Sculley et al.'s Hidden Technical Debt paper explains why: the surrounding system, not the model code, is where maintenance cost accumulates. Paleyes et al. show that the challenges are spread across the whole lifecycle, and Shankar et al.'s interviews reduce operational success to three variables worth planning for explicitly: **Velocity** (how fast you can experiment), **Validation** (how you know a change is good), and **Versioning** (what exactly produced a result).

## Data collection and quality

Data work is the longest stage in most projects, and the one where quiet errors do the most damage.

Sources are heterogeneous: transactional databases, product event logs, CRM exports, support tickets, third-party enrichment, and labels (human annotation, outcomes observed later, or proxies). Pulling them together means joining on an entity key and a time key. Both are traps. The entity key decides whether one customer is one row; the time key decides whether you are using information from the future.

A practical quality checklist, aligned with the usual data-quality dimensions (accuracy, completeness, consistency, timeliness, validity, uniqueness):

- **Schema and units** — is `revenue` dollars or cents? Is the date UTC or local?
- **Grain** — one row per what? Duplicate rows inflate both features and labels.
- **Missingness** — how much, in which columns, and is it related to the target (MNAR)?
- **Ranges and impossible values** — negative durations, ages over 150, future timestamps.
- **Coverage and sampling** — which users or periods are absent, and why. A model trained on logged data only learns about what was shown.
- **Point-in-time correctness** — every feature must be computed as of prediction time. A "last 90-day average" that includes days after the prediction is leakage.
- **Label quality** — who labeled, with what agreement, and how long after the event? Labels from the outcome itself are often the only honest ones.
- **Privacy and governance** — PII, retention, consent.

Documentation is part of quality. *Datasheets for Datasets* asks for motivation, composition, collection process, preprocessing, uses, distribution and maintenance, so that consumers know what they are training on. In code, encode the checks as tests (schema, non-null, ranges, uniqueness, freshness) so a broken table fails loudly instead of silently degrading the model. Google Rules #5, #6, #10 and #31 are all versions of this: test the data going in, beware data dropped when a pipeline is copied, watch for silent failures, and remember that a joined table can change under you between training and serving.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Five raw sources (billing, logs, CRM, support, labels) join on the entity key as of the prediction time, pass a list of column checks, and either become a clean model table or go to quarantine because they are stale, leaked or sampled wrong.">
<defs><marker id="t119d4" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">From raw sources to a trustworthy table</text>
<rect class="bx" x="20" y="34" width="84" height="28" rx="3"/>
<text class="s" x="62" y="52" text-anchor="middle">billing</text>
<rect class="bx" x="112" y="34" width="84" height="28" rx="3"/>
<text class="s" x="154" y="52" text-anchor="middle">logs</text>
<rect class="bx" x="204" y="34" width="84" height="28" rx="3"/>
<text class="s" x="246" y="52" text-anchor="middle">CRM</text>
<rect class="bx" x="296" y="34" width="84" height="28" rx="3"/>
<text class="s" x="338" y="52" text-anchor="middle">support</text>
<rect class="bx" x="388" y="34" width="72" height="28" rx="3"/>
<text class="s" x="424" y="52" text-anchor="middle">labels</text>
<path class="ln" d="M240,62 V82" marker-end="url(#t119d4)"/>
<rect class="bxa" x="20" y="84" width="440" height="34" rx="4"/>
<text x="240" y="106" text-anchor="middle">join on the entity key, as of the prediction time</text>
<path class="ln" d="M240,118 V138" marker-end="url(#t119d4)"/>
<rect class="bx" x="20" y="140" width="440" height="44" rx="4"/>
<text x="240" y="159" text-anchor="middle">check every column</text>
<text class="s m" x="240" y="176" text-anchor="middle">schema · units · grain · dupes · missing · range · coverage</text>
<path class="ln" d="M240,184 V202 H130 V216" marker-end="url(#t119d4)"/>
<path class="lw" d="M240,202 H350 V216" marker-end="url(#t119d4)"/>
<rect class="bxo" x="20" y="218" width="220" height="40" rx="4"/>
<text x="130" y="243" text-anchor="middle">clean table → model</text>
<rect class="bxw" x="250" y="218" width="210" height="40" rx="4"/>
<text class="s" x="355" y="235" text-anchor="middle">quarantine</text>
<text class="s" x="355" y="251" text-anchor="middle">stale · leaked · sampled wrong</text>
<text class="s ok" x="240" y="286" text-anchor="middle">Fix at the source; never patch the model table by hand.</text>
</svg>
<figcaption>Joins are checked, not trusted: a table that fails a check is quarantined and fixed upstream, not hand-edited.</figcaption>
</figure>

## Exploratory data analysis

EDA is the stage where you find out that your assumptions about the data are wrong, before the model finds out for you in a more expensive way.

A workable scan, in order: shape and memory; dtypes and what each column means; head and tail; `describe()` for numerics and value counts for categoricals; missingness by column; duplicates; distributions (histograms, box plots); the target (balance, weird values, timing); relationships with the target (grouped medians, correlations); and time (per-period volumes, drift, gaps).

Two rules keep EDA honest. First, plot before you summarize. Anscombe's quartet is four datasets with almost identical means, variances, correlations and regression lines, and four completely different shapes; the summary would pass every check while the picture shows a curve, an outlier and a cluster. Tukey's argument for exploratory analysis is the same: look at the data before committing to a model.

Second, ask a question and account for what you filtered. The *Practical Advice* post says analysis without a question is aimless, and that every filtering step should be counted: what fraction of rows did I drop, and what do the dropped rows look like? Ratios need explicit numerators and denominators (clicks per *result* and clicks per *search page* are different metrics with the same name).

For a supervised project, EDA has a target-aware half too: compare feature distributions by class, look for a single feature that separates too well (a leakage smell), check missingness against the target, and plot the target over time to see whether a random split would even be meaningful.

## Preprocessing and cleaning

Preprocessing turns raw columns into the matrix a model can consume. The usual menu:

- **Missing values** — drop rows only if missingness is small and random; otherwise impute (median/mode), add a missingness indicator, or use a model-based imputer (kNN, iterative).
- **Outliers** — decide whether each is an error (fix or drop) or a rare truth (keep, maybe clip). Winsorizing is a policy, not a cleanup.
- **Scaling** — standardize or robust-scale for distance- and gradient-based models; trees do not care.
- **Categoricals** — one-hot for low cardinality, ordinal only when order is real, target encoding with out-of-fold fitting for high cardinality (and beware its leakage), hashing for very high.
- **Text** — bag-of-words / TF-IDF as the baseline before embeddings.
- **Skew** — log or power transforms when the tail dominates.
- **Feature creation and selection** — ratios, lags, aggregates, interactions; then drop constants, duplicates and leaky columns.
- **Splitting** — before any of the learned steps, and by time or entity when rows are dependent.

The one non-negotiable rule: anything that *learns statistics* from data (a mean, a vocabulary, a percentile, a PCA basis) must be fit on the training fold only, then applied to validation and test. The scikit-learn docs state it directly: "Data leakage occurs when information that would not be available at prediction time is used when building the model", with the practical rule "never call fit on the test data". A `Pipeline` exists partly for *Safety*: it ensures the same samples train the transformers and the predictor, so cross-validation cannot leak test statistics. The same rule covers imputation, target encoding, feature selection and dimensionality reduction.

Cleaning is also where you write down decisions: what was dropped, what was imputed, what was clipped, and why. Those decisions are part of the model, and they need to be versioned with it.

## Modeling progression

The order that works is a ladder, and each rung has a job:

1. **Baseline** — majority class or mean, plus the simplest heuristic. It sets the floor and catches broken data (a "great" model on a broken label is a red flag).
2. **Linear model** — logistic or linear regression, scaled. Fast, interpretable, hard to overfit, and its coefficients are a sanity check on feature signs.
3. **Tree** — one decision tree to see the splits the data suggests.
4. **Forest** — random forest as the robust tabular default; in Fernández-Delgado et al.'s 179-classifier, 121-dataset comparison, random forest variants were the most likely winners, with the Gaussian-kernel SVM a statistically indistinguishable second.
5. **Boosting** — gradient boosting (XGBoost, LightGBM, CatBoost) usually squeezes the last points out of tabular data at the cost of tuning.
6. **Tuning and ensembling** — hyperparameter search inside nested CV, then maybe a stack. Diminishing returns live here.

Two diagnostics decide when to stop climbing. The **learning curve** (score vs training size) says whether more data would help or whether you are data-saturated. The **train/validation gap** says whether the next problem is bias (both scores low) or variance (train high, validation low). Cawley & Talbot add a third warning: selecting the model with the best cross-validation score overfits that score, and the winner's reported performance is optimistically biased; the effect can be as large as the difference between algorithms. Use a nested loop or a fresh holdout for the final comparison.

Occam still applies: if two models score within noise, ship the simpler one. It is cheaper to serve, easier to explain and less likely to break.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A sketch of validation score against model complexity: the baseline is low, then logistic regression, a tree, a forest and boosting climb, with gains getting smaller; past the tuned point a dashed tail turns down as the model overfits.">
<defs><marker id="t119d7" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Climb until gains stop paying</text>
<line class="ln" x1="60" y1="60" x2="60" y2="230"/>
<line class="ln" x1="60" y1="230" x2="456" y2="230"/>
<text class="s m" x="20" y="56">score</text>
<text class="s m" x="456" y="252" text-anchor="end">complexity</text>
<path class="la" d="M100,190 C130,165 150,148 170,142 C200,132 220,125 240,122 C270,117 290,110 310,104 C340,98 360,94 380,92 C400,90 415,89 430,88"/>
<path class="lw dash" d="M430,88 C445,96 450,108 454,122" marker-end="url(#t119d7)"/>
<circle class="fa" cx="100" cy="190" r="4"/>
<circle class="fa" cx="170" cy="142" r="4"/>
<circle class="fa" cx="240" cy="122" r="4"/>
<circle class="fa" cx="310" cy="104" r="4"/>
<circle class="fa" cx="380" cy="92" r="4"/>
<circle class="fa" cx="430" cy="88" r="4"/>
<text class="s" x="100" y="210" text-anchor="middle">baseline</text>
<text class="s" x="170" y="162" text-anchor="middle">logistic</text>
<text class="s" x="240" y="142" text-anchor="middle">tree</text>
<text class="s" x="310" y="124" text-anchor="middle">forest</text>
<text class="s" x="380" y="112" text-anchor="middle">boosting</text>
<text class="s ok" x="430" y="108" text-anchor="end">tuned</text>
<text class="s wa" x="454" y="140" text-anchor="end">overfit</text>
<path class="gr" d="M310,178 H430"/>
<text class="s m" x="370" y="194" text-anchor="middle">small gains, more cost</text>
<text class="s m" x="60" y="270">Check the learning curve before adding complexity.</text>
</svg>
<figcaption>The ladder from baseline to boosting: most of the gain comes early, and the last rungs cost more than they return.</figcaption>
</figure>

## Evaluation and business alignment

Evaluation has two jobs: estimate future performance honestly, and decide whether the model is useful.

The honest estimate needs a sealed test set that is opened once, at the end, after all choices are made. Everything before that is cross-validation on the training pool. Peeking at test to pick a model turns it into a validation set and the estimate becomes optimistic.

Then measure uncertainty. A single test-set number is a point estimate; report a confidence interval or fold spread. When comparing two models on the same test set, use a paired test: McNemar's test on the discordant predictions, or Dietterich's 5×2 cross-validation paired t-test. A 0.5-point difference on 1,000 rows is often noise.

Then look past the aggregate:

- **Slices** — error by customer segment, region, device, time period. A model that is average overall and terrible for one group is not ready.
- **Costs** — a confusion matrix in units of money or time, not counts. The optimal threshold follows from the cost ratio, not from 0.5.
- **Calibration** — reliability curve, expected calibration error; fix with Platt scaling or isotonic regression if probabilities are consumed downstream.
- **Business alignment** — does the metric move the decision? Rule #25 again: utilitarian performance over predictive power. Rule #39: launch decisions are a proxy for long-term product goals, so the offline metric is a proxy for the proxy. A/B test where you can.

Error analysis is the loop that connects evaluation back to feature engineering: pull the false negatives, read them, form a hypothesis ("all annual-plan churners are missed"), add a feature or a slice, retrain.

## Deployment systems

Deployment is where a notebook becomes a service, and where ML differs from ordinary software: code, model *and* data all change.

The spectrum:

- **Batch scoring** — score everyone nightly, write to a table, generate the call list in the morning. Simplest, easiest to debug, and enough for most business problems (Google Rule #4 makes the same point about precomputing offline).
- **Online scoring** — a model behind an API, scored at request time. Needed when latency or freshness matters (fraud, ranking).
- **Streaming** — score as events arrive.

Whichever you choose, a few things must be true:

- **One artifact.** Save the whole pipeline (preprocessing + model), not two files that can drift apart. `joblib.dump(pipe, ...)` is the small version; a model registry with versioned artifacts is the grown-up version.
- **Train/serve parity.** The features computed at serving time must be the same ones computed at training time. Google Rules #29 and #32: log features at serving time, and reuse code between training and serving. Most "the model is bad in production" stories are this bug.
- **Rollout control.** Shadow (score but don't act), canary (small traffic share), A/B (compare outcomes), and a rollback plan.
- **Automation levels.** Google's MLOps levels: 0 manual, 1 automated ML pipeline with continuous training, 2 full CI/CD for the pipeline. Most teams should aim for level 1 before level 2.
- **Everything versioned.** Data snapshot, code commit, config, model, environment. CD4ML's framing: "subject to change in three axes: the code itself, the model, and the data."

## Monitoring and iteration

A deployed model is a hypothesis that the world will keep looking like the training data. Monitoring tests that hypothesis.

What to watch, in layers:

- **Service health** — latency, error rate, throughput, cost.
- **Input drift** — feature distributions vs training (PSI, KS test, or simple quantile comparisons). Covariate shift: `P(X)` changed.
- **Output drift** — distribution of predictions or scores.
- **Label/prior drift** — `P(Y)` changed even if `P(X|Y)` did not.
- **Concept drift** — `P(Y|X)` changed: the same input now means something else. Sudden (a policy change), gradual (users adapt), incremental, recurring/seasonal.
- **Performance** when labels arrive late or through a proxy (who actually churned 30 days later).

Drift detection is not just "alert on any change". Alert on actionable changes, with an owner and a runbook. The ML Test Score rubric treats monitoring tests as one of four pillars (data, model, infrastructure, monitoring), which is a good reminder that monitoring is a test suite, not a dashboard.

Iteration has a few standard responses: retrain on fresh data on a schedule, retrain on a trigger (drift or performance drop), re-weight or recalibrate, add features, or retire the model. Also watch the feedback loop: a churn model that drives retention calls changes the churn it is predicting, and a recommender that only shows what it likes trains on its own output. Hidden Technical Debt names hidden feedback loops as a first-class risk.

## Failure mode analysis

Most ML failures are not "the algorithm was wrong". They cluster into a few families:

| Family | Typical failure | Detection | Fix |
|---|---|---|---|
| Framing | Optimizing a proxy nobody acts on; wrong horizon; label defined after the fact | Ask who uses the output and when; check label timing | Reframe with the decision owner |
| Data | Leakage, stale table, sampling bias, wrong join grain, bad labels | Point-in-time audit; leakage smell tests; data tests; label review | Fix at the source, re-extract |
| Evaluation | Test-set peeking, selection bias, wrong metric, no uncertainty | Nested CV, confidence intervals, slice analysis | Fresh holdout, paired tests |
| Modeling | No baseline, premature complexity, uncalibrated probabilities | Learning curves, baseline comparison, reliability plot | Simpler model first, calibrate |
| Engineering | Train/serve skew, pipeline divergence, unowned features | Serving-time feature logging; parity tests | Shared code, feature owners |
| Operations | Drift, feedback loops, silent data failures, no rollback | Monitoring, canary, alerts | Retrain triggers, runbooks |

Two habits catch most of these early: keep a dumb baseline that must be beaten, and be suspicious of results that look too good. Leakage and evaluation bugs both announce themselves as unnaturally high scores.

## ML strategy: avoidable bias and human-level performance

When a model underperforms, the useful question is *which* gap to attack. Ng's framework uses human-level performance as a practical stand-in for the Bayes error (the best possible error for this problem, given the data):

- **Avoidable bias** = training error − human-level error. If it is large, the model is not even fitting the training data well: use a bigger model, better features, longer training, a better architecture.
- **Variance** = dev error − training error. If it is large, the model fits training but not the dev set: get more data, regularize, early-stop, augment.

The comparison decides where the next hour goes. Example: human level 3%, training 8%, dev 12%. Avoidable bias is 5 points and variance is 4, so improving training fit (bias) is slightly the better bet; if dev were 20%, variance would dominate and more data would be the answer. The numbers are illustrative; the decomposition is the point.

"Human-level" is a proxy, not the truth. For problems where humans are worse than machines (some games, some high-dimensional pattern tasks), use the best-known error instead. The framework only needs *a* reference error to split the gap.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A stacked bar of dev error 12 percent: the first 3 points are human-level error, the next 5 are avoidable bias (training error 8), the last 4 are variance. If bias dominates, increase model capacity; if variance dominates, add data or regularization.">
<text class="h" x="20" y="20">Splitting the error gap</text>
<rect class="bxo" x="40" y="80" width="72" height="36"/>
<rect class="bxw" x="112" y="80" width="120" height="36"/>
<rect class="bxa" x="232" y="80" width="96" height="36"/>
<text class="s ok" x="76" y="72" text-anchor="middle">human 3%</text>
<text class="s wa" x="172" y="72" text-anchor="middle">avoidable bias 5</text>
<text class="s ac" x="280" y="72" text-anchor="middle">variance 4</text>
<text class="s m" x="40" y="102" text-anchor="middle">Bayes proxy</text>
<text class="s m" x="172" y="102" text-anchor="middle">train 8%</text>
<text class="s m" x="280" y="102" text-anchor="middle">dev 12%</text>
<line class="ln" x1="40" y1="136" x2="400" y2="136"/>
<text class="s m" x="40" y="152" text-anchor="middle">0</text>
<text class="s m" x="160" y="152" text-anchor="middle">5</text>
<text class="s m" x="280" y="152" text-anchor="middle">10</text>
<text class="s m" x="400" y="152" text-anchor="middle">15%</text>
<rect class="bxa" x="20" y="176" width="440" height="38" rx="4"/>
<text class="s" x="240" y="199" text-anchor="middle">bias is bigger → bigger model · better features · longer training</text>
<rect class="bx" x="20" y="224" width="440" height="38" rx="4"/>
<text class="s" x="240" y="247" text-anchor="middle">variance is bigger → more data · regularization · early stopping</text>
</svg>
<figcaption>Dev error splits into the part the model could not learn (bias) and the part it learned too specifically (variance); the bigger segment picks the remedy.</figcaption>
</figure>

## Train/dev/test distribution mismatch

The standard split assumes train, dev and test are drawn from one distribution. In real projects they often are not: you may have lots of cheap data from one source (web images) and only a little from the source you actually care about (phone images).

Ng's rules:

- **Dev and test must come from the distribution you care about**, and must be from the *same* distribution. Dev is for choosing; test is for the final unbiased estimate. If they differ, you are tuning for one thing and reporting another.
- **Training data may include extra sources.** More data helps, even if it is not exactly the target distribution.
- **Diagnose with a train-dev set.** Hold out a piece of the *target* data from training (the train-dev set), train on everything else, and measure three errors:
  - training error → avoidable bias,
  - train-dev error − training error → **data mismatch**,
  - dev error − train-dev error → **variance/overfitting**.
- If mismatch dominates, get more target-like data or make the features domain-invariant; if variance dominates, regularize or add data; if bias dominates, increase capacity.

If dev error is much lower than test error, the dev set is probably too small or you have overfit it; if dev is much higher, you may have tuned on the wrong distribution. Google Rule #33 is the temporal version of the same idea: train on data up to January 5, test on January 6 onward.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Training pool mixes extra web data with target mobile data. A train-dev set, dev set and test set all come from the mobile distribution. Error decomposition: training error 4, train-dev 9 gives data mismatch 5, dev 11 gives variance 2, test 12 is reported once.">
<defs><marker id="t119d6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Same distribution for dev and test</text>
<text class="s m" x="20" y="40">training pool</text>
<rect class="bx" x="20" y="48" width="180" height="36" rx="4"/>
<text class="s" x="110" y="71" text-anchor="middle">extra data (web)</text>
<rect class="bxa" x="200" y="48" width="260" height="36" rx="4"/>
<text class="s" x="330" y="71" text-anchor="middle">target data (mobile)</text>
<path class="la" d="M240,84 V108 H90 V118" marker-end="url(#t119d6)"/>
<path class="ln dash" d="M300,84 V118" marker-end="url(#t119d6)"/>
<path class="ln dash" d="M400,84 V108 H410 V118" marker-end="url(#t119d6)"/>
<rect class="bxo" x="20" y="120" width="140" height="34" rx="4"/>
<text class="s" x="90" y="141" text-anchor="middle">train-dev</text>
<rect class="bx" x="170" y="120" width="140" height="34" rx="4"/>
<text class="s" x="240" y="141" text-anchor="middle">dev</text>
<rect class="bxw" x="320" y="120" width="140" height="34" rx="4"/>
<text class="s" x="390" y="141" text-anchor="middle">test · open once</text>
<text class="s" x="20" y="190">training error</text>
<text class="s mono ok" x="460" y="190" text-anchor="end">4%</text>
<text class="s" x="20" y="218">train-dev error − training error</text>
<text class="s mono wa" x="460" y="218" text-anchor="end">9 − 4 = mismatch 5</text>
<text class="s" x="20" y="246">dev error − train-dev error</text>
<text class="s mono ac" x="460" y="246" text-anchor="end">11 − 9 = variance 2</text>
<text class="s" x="20" y="274">test error: report once, honestly</text>
<text class="s mono" x="460" y="274" text-anchor="end">12%</text>
<text class="s m" x="20" y="304">Dev and test must match the world you deploy into.</text>
</svg>
<figcaption>A train-dev set carved from the target distribution separates data mismatch from variance; dev and test stay on the target distribution.</figcaption>
</figure>

## Optimizing vs satisficing metrics

With several metrics, the naive move is to invent a weighted score. Ng's alternative is cleaner: choose **one optimizing metric** to maximize, and treat the rest as **satisficing metrics** that must merely clear a threshold.

Formally: maximize `accuracy` subject to `latency ≤ 100 ms`, `cost ≤ $0.01 per prediction`, `recall on the protected slice ≥ baseline`. This mirrors how products actually decide, keeps the comparison single-numbered, and makes the trade-off explicit: if no model satisfies the gates, the gates are the discussion, not the accuracy.

The choice of which metric optimizes and which satisfice is a product decision, not a statistical one. Change it when the business changes, and write it down so all experiments use the same rule.

## Recall

1. Name the six CRISP-DM phases, and say why the process is drawn as a cycle.
2. What three feasibility checks should pass before a problem is worth modeling?
3. Give an example of an optimizing metric and a satisficing metric for a churn model.
4. Why does a random split leak on time-ordered data, and what replaces it?
5. Why can a model with better log loss be worse in production?
6. Define avoidable bias and variance in terms of human-level, training and dev error.
7. What does a train-dev set measure that a dev set cannot?
8. Why is the best cross-validation score an optimistic estimate of the winner's performance?

<details><summary>Answers</summary>

1. Business understanding, data understanding, data preparation, modeling, evaluation, deployment. Evaluation sends you back to modeling, and deployment's monitoring raises the next business question, so the process repeats.
2. Labeled history exists, candidate features are plausibly predictive, and someone can act on the prediction.
3. Optimizing: precision at the top 100 calls. Satisficing: p99 latency under 100 ms, cost per score under a cent, no customer segment below the rule-based baseline.
4. Rows from the same entity or the same period land in both sides, so the model sees the future or the same customer. Use a time-based split (train on the past, test on the future) or a group split by entity.
5. Log loss rewards calibrated probabilities on the training distribution; the product rewards the downstream decision. Ranking, thresholds or costs can be worse even when the loss is better (Google Rule #25).
6. Avoidable bias = training error − human-level error (proxy for Bayes error). Variance = dev error − training error.
7. Data mismatch: train-dev error − training error, with the train-dev set drawn from the target distribution but held out of training. It separates "the model does not generalize to the target distribution" from "the model is overfitting the dev set / high variance".
8. Because you selected the maximum over many noisy estimates; the winner's score is biased upward by selection. Use nested CV or a fresh holdout for the final number (Cawley & Talbot).

</details>

## Related on BackpropBytes

- [04 Classical Machine Learning](../../parts/04-classical-machine-learning.html)
- [04 Classical Machine Learning · Full syllabus](../../syllabus/04-classical-machine-learning.html)
- [ML Overview & Workflow](../../notes/ml-overview-workflow.html)
- [Scikit-learn](../../notes/scikit-learn.html)
- [Data leakage](../../pages/128.md) and [cross-validation](../../pages/127.md) go deeper once they are written.
