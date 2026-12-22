# 444 — ML Technical Debt

**Part:** MLOps > Why MLOps Exists — The Lifecycle and Its Debts > ML Technical Debt
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**ML technical debt** is the future maintenance cost created by decisions that make a machine-learning system work today: a model coupled to an upstream table, a feature kept for a 0.1% gain, a configuration nobody reviews, a feedback loop that quietly rewrites tomorrow's training set.

The metaphor comes from Ward Cunningham's 1992 OOPSLA talk. Shipping code that is "not quite right" is borrowing against the future; you pay interest until you refactor. ML systems borrow harder than ordinary software, because the thing that "works" is not just code. It is code, data and a model, and all three change on different clocks. MLOps exists to manage that three-way change; ML technical debt is what accumulates when one of the three moves and the others do not.

## The paper that named it

Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015), is the anchor. Its opening claim is the whole topic in one sentence:

> "developing and deploying ML systems is relatively fast and cheap, but maintaining them over time is difficult and expensive."
> (https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)

The paper's famous observation is about where the code goes. In a mature system, "a mature system might end up being (at most) 5% machine learning code and (at least) 95% glue code." Figure 1 of the paper draws the ML code as a tiny black box in the middle of a large surrounding infrastructure. The debt is not in the model; it is in the 95%.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A mature ML system: a small ML code box in the middle, surrounded by data collection, feature extraction, configuration, serving, monitoring, pipelines, process management and data dependencies.">
<text class="h" x="20" y="22">Where the code goes in a mature ML system</text>
<rect class="bx" x="20" y="36" width="440" height="238" rx="8"/>
<rect class="bxa" x="180" y="128" width="120" height="44" rx="6"/>
<text x="240" y="146" text-anchor="middle">ML code</text>
<text class="s ac" x="240" y="163" text-anchor="middle">about 5%</text>
<rect class="bx" x="40" y="52" width="120" height="32" rx="5"/><text class="s" x="100" y="73" text-anchor="middle">Data collection</text>
<rect class="bx" x="170" y="52" width="140" height="32" rx="5"/><text class="s" x="240" y="73" text-anchor="middle">Feature extraction</text>
<rect class="bx" x="320" y="52" width="120" height="32" rx="5"/><text class="s" x="380" y="73" text-anchor="middle">Configuration</text>
<rect class="bx" x="40" y="134" width="120" height="32" rx="5"/><text class="s" x="100" y="155" text-anchor="middle">Serving</text>
<rect class="bx" x="320" y="134" width="120" height="32" rx="5"/><text class="s" x="380" y="155" text-anchor="middle">Monitoring</text>
<rect class="bx" x="40" y="204" width="120" height="32" rx="5"/><text class="s" x="100" y="225" text-anchor="middle">Pipelines</text>
<rect class="bx" x="180" y="204" width="120" height="32" rx="5"/><text class="s" x="240" y="225" text-anchor="middle">Process mgmt</text>
<rect class="bx" x="320" y="204" width="120" height="32" rx="5"/><text class="s" x="380" y="225" text-anchor="middle">Data deps</text>
<text class="s m" x="240" y="262" text-anchor="middle">the model is the small part; the debt lives in the rest</text>
</svg>
<figcaption>Sculley et al. put the ML code at roughly 5% of a mature system; glue code, pipelines, configuration, data dependencies and process management make up the rest.</figcaption>
</figure>

Why is ML debt different from ordinary code debt? The paper's answer is boundary erosion. Classical software uses encapsulation to make components isolated and changeable. ML makes that hard, because "ML is required in exactly those cases when the desired behavior cannot be effectively expressed in software logic without dependency on external data." Data crosses every boundary you draw.

### CACE: Changing Anything Changes Everything

The core mechanism is entanglement:

> "If we change the input distribution of values in x1, the importance, weights, or use of the remaining n − 1 features may all change. ... No inputs are ever really independent. We refer to this here as the CACE principle: Changing Anything Changes Everything."

CACE applies to features, hyper-parameters, sampling, thresholds, data selection, "essentially every other possible tweak." This is why ML reviews are so hard: a one-line change can invalidate every result that came before it, and the diff shows none of that.

## The debt map

Sculley et al. is the source for most of the left column; the right column is the modern practice that addresses it.

| Debt | Where it hides | How it bites | Pay-down |
|---|---|---|---|
| Entanglement (CACE) | feature interactions | a fix in one place regresses another | slice metrics, ablation, ensembles with uncorrelated errors |
| Correction cascade | models stacked on models | improving a component hurts the whole | fold corrections into one model |
| Undeclared consumer | downstream teams, logs | a change breaks an unknown system | access control, SLAs, lineage |
| Unstable data dependency | upstream signals | an upstream "fix" silently breaks you | versioned copies of signals |
| Underutilized dependency | legacy features | a dead feature removal takes you down | leave-one-feature-out |
| Configuration debt | YAML, flags, thresholds | a wrong run looks like a right one | review configs, assert invariants |
| Glue code / pipeline jungle | scripts between packages | you cannot swap components | common APIs, clean-slate rewrite |
| Dead experimental codepath | flags in production | Knight Capital lost $465M in 45 minutes | delete branches |
| Feedback loop | logs used as labels | the model amplifies itself | holdout, randomization, counterfactuals |
| External-world change | thresholds, seasonality | the model is right for last year | monitoring, learned thresholds |
| Data cascade | upstream data quality | years lost, trust burned | validation, contracts, documentation |

Data dependencies deserve their own line. The paper says code dependencies can be found by compilers and linkers, but "data dependencies in ML systems carry a similar capacity for building debt, but may be more difficult to detect." There is no linker for a feature join.

Configuration is the quiet one. In a mature system "the number of lines of configuration can far exceed the number of lines of the traditional code." The paper's examples are painfully concrete: feature A was mis-logged from 9/14 to 9/17; feature B does not exist before 10/7; feature C changed computation on 11/1; feature D is unavailable in production so substitutes D′ and D′′ are used; feature Q precludes feature R for latency reasons. None of this is visible in the model code.

## Data cascades

Sambasivan et al., *"Everyone wants to do the model work, not the data work": Data Cascades in High-Stakes AI* (CHI 2021), is the data-side companion to Sculley. It is an interview study of **53 AI practitioners** in India, East and West African countries, and the USA, working in health, conservation, agriculture and similar high-stakes domains.

Their definition:

> "Data Cascades [are] compounding events causing negative, downstream effects from data issues, that result in technical debt over time."
> (https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518)

The numbers are the reason to remember the paper:

- **92%** of practitioners reported at least one cascade; **45.3%** reported two or more in a given project.
- The cascade types were **interacting with the physical world** (54.7%), **inadequate application-domain expertise** (43.4%), **conflicting reward systems** (32.1%), and **poor cross-organizational documentation** (20.8%).
- Cascades are "opaque," "invisible, delayed, but often avoidable"; many took **2 to 3 years** to manifest, "almost always in the production stage."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A data cascade: a data issue enters upstream, survives offline evaluation, shows up in production months or years later, and leaves technical debt behind.">
<text class="h" x="20" y="22">How a data cascade accumulates</text>
<line class="gr" x1="52" y1="52" x2="52" y2="276"/>
<circle class="fw" cx="52" cy="66" r="4"/>
<circle class="fw" cx="52" cy="126" r="4"/>
<circle class="fw" cx="52" cy="186" r="4"/>
<circle class="fw" cx="52" cy="246" r="4"/>
<text class="s m" x="44" y="70" text-anchor="end">now</text>
<text class="s m" x="44" y="130" text-anchor="end">weeks</text>
<text class="s m" x="44" y="190" text-anchor="end">months</text>
<text class="s m" x="44" y="250" text-anchor="end">2-3 yr</text>
<rect class="bxw" x="76" y="46" width="376" height="40" rx="6"/>
<text class="s" x="90" y="62">Upstream data issue</text>
<text class="s m" x="90" y="78">sensor drift, schema change, bad join</text>
<rect class="bx" x="76" y="106" width="376" height="40" rx="6"/>
<text class="s" x="90" y="122">Offline metrics look fine</text>
<text class="s m" x="90" y="138">the model never sees the missing context</text>
<rect class="bx" x="76" y="166" width="376" height="40" rx="6"/>
<text class="s" x="90" y="182">Failure appears downstream</text>
<text class="s m" x="90" y="198">in production, on real users</text>
<rect class="bxw" x="76" y="226" width="376" height="40" rx="6"/>
<text class="s" x="90" y="242">Technical debt is left behind</text>
<text class="s m" x="90" y="258">rebuild, distrust, wasted months</text>
</svg>
<figcaption>A data problem enters upstream, survives offline evaluation, and surfaces only after deployment; by then the cost is a rebuild or a loss of partner trust.</figcaption>
</figure>

Why do cascades happen? The paper's answer is incentives. Data work is "invisible," "time-consuming" and "not rewarded" the way model work is. Practitioners described being measured on model accuracy while the data underneath was assembled from scrapes, one-off joins and unmaintained sensors. The failure modes in the interviews are vivid: a medication-tracking system whose user died and stopped sending data, which the model could not interpret; four months of medical-robotics data lost when a schema changed without context; disparate emissions standards across countries breaking a clean-energy join.

The paper's remedy is not a better model. It is treating data as a first-class artifact: documentation, validation, ownership, provenance, and reward structures that count data work.

## Feedback loops gone wrong

Sculley et al. separate two cases:

- **Direct feedback loops.** The model influences the selection of its own future training data. The theoretically clean answer is a bandit algorithm, but bandits do not scale to real action spaces, so teams use randomization or hold out some data from the model's influence.
- **Hidden feedback loops.** Two systems influence each other indirectly through the world. The paper's example: one system picks products to show, another picks related reviews; improving one changes user behavior toward the other. "These hidden loops may exist between completely disjoint systems" - two competing stock-prediction models can influence each other's market.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A feedback loop: the model acts, the action changes the world, the world is logged as data, and the data retrains the model. The log records the action, not the world.">
<defs><marker id="t444c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The loop that retrains itself</text>
<rect class="bxa" x="180" y="40" width="120" height="40" rx="6"/>
<text x="240" y="65" text-anchor="middle">Model</text>
<rect class="bx" x="340" y="145" width="110" height="40" rx="6"/>
<text x="395" y="170" text-anchor="middle">Action</text>
<rect class="bx" x="180" y="250" width="120" height="40" rx="6"/>
<text x="240" y="275" text-anchor="middle">World</text>
<rect class="bx" x="30" y="145" width="110" height="40" rx="6"/>
<text x="85" y="170" text-anchor="middle">Logged data</text>
<path class="la" d="M300,60 L378,143" marker-end="url(#t444c)"/>
<path class="la" d="M395,185 L302,248" marker-end="url(#t444c)"/>
<path class="la" d="M180,270 L87,187" marker-end="url(#t444c)"/>
<path class="la" d="M85,145 L178,62" marker-end="url(#t444c)"/>
<text class="s m" x="240" y="160" text-anchor="middle">retrain on</text>
<text class="s m" x="240" y="178" text-anchor="middle">your own outputs</text>
<text class="s wa" x="240" y="308" text-anchor="middle">the log records the action, not the world</text>
</svg>
<figcaption>The model acts, the world responds, the response is logged, and the log becomes training data. If the log only contains what the model chose to show, the next model learns its own choices as if they were facts.</figcaption>
</figure>

The research literature after 2015 turned this into a family of failure modes.

**Self-confirming measurement.** Ensign et al., *Runaway Feedback Loops in Predictive Policing* (FAT* 2018), model a police department that sends patrols where arrests were high. Arrests are a product of crime and patrol, so the data cannot separate the two: "police are repeatedly sent back to the same neighborhoods regardless of the true crime rate." Their fix is to change the inputs - in a black-box way - so the true crime rate can be learned. (https://proceedings.mlr.press/v81/ensign18a.html)

**Preference shaping.** Chaney et al., *How algorithmic confounding in recommendation systems increases homogeneity and decreases utility* (RecSys 2018), simulate users who are trained on recommendations and then used to retrain the recommender. The result: "using data confounded in this way homogenizes user behavior without increasing utility." (https://dl.acm.org/doi/10.1145/3240323.3240370) Jiang et al., *Degenerate Feedback Loops in Recommender Systems* (AIES 2019), separate the "echo chamber" (user dynamics) from the "filter bubble" (system behavior): "the decisions made by these systems can influence user beliefs and preferences which in turn affect the feedback the learning system receives - thus creating a feedback loop." (https://arxiv.org/abs/1902.10730)

**Performative prediction.** Perdomo et al. (ICML 2020) give the general framing: "When predictions support decisions they may influence the outcome they aim to predict. We call such predictions performative; the prediction influences the target." Retraining naively chases a moving distribution; the right fixed point is "performative stability," where predictions are calibrated against the outcomes that manifest from acting on them. (https://proceedings.mlr.press/v119/perdomo20a.html)

**Position bias in implicit feedback.** Joachims et al., *Unbiased Learning-to-Rank with Biased Feedback* (WSDM 2017): "position bias in search rankings strongly influences how many clicks a result receives, so that directly using click data as a training signal in Learning-to-Rank (LTR) methods yields sub-optimal results." Their fix is counterfactual inference with inverse propensity scoring, using a click model as the propensity estimator. (https://dl.acm.org/doi/10.1145/3018661.3018699)

**Model collapse.** Shumailov et al. (Nature 2024) show the generative version: "indiscriminate use of model-generated content in training causes irreversible defects in the resulting models, in which tails of the original content distribution disappear." Recursive training narrows the distribution and forgets the tails. (https://www.nature.com/articles/s41586-024-07566-y)

**Agent-against-agent loops.** A non-ML example makes the mechanism obvious. In 2011, two Amazon marketplace sellers used repricing bots: one set its price at 0.9983 times the other, the other at 1.270589 times the first. The price of a used book about flies climbed to **$23,698,655.93** before anyone noticed. Michael Eisen's post is the primary account: https://www.michaeleisen.org/blog/p/358.

**Proxy labels.** Obermeyer et al. (Science 2019) found a widely used health-risk algorithm that predicted **cost** rather than **illness**. Because less is spent on Black patients at the same level of need, the algorithm scored them healthier. Fixing the label (predicting chronic conditions instead of cost) raised the share of Black patients auto-identified for extra care from **17.7% to 46.5%** and cut the measured disparity by **84%**. The abstract: "The bias arises because the algorithm predicts health care costs rather than illness, but unequal access to care means that we spend less money caring for Black patients than for White patients." (https://www.science.org/doi/10.1126/science.aax2342) The loop here is measurement: the label encodes a social process, the model learns it, and the model's decisions feed the process.

**Unstable inputs in the wild.** Google Flu Trends is the canonical data-dependency failure. Google's own 2013 update reports the peak: in the week starting 13 January 2013, CDC-weighted ILI was **4.52%** while GFT estimated **10.56%**, "an estimate more than twice the CDC-reported incidence" (http://static.googleusercontent.com/media/research.google.com/en/us/pubs/archive/41763.pdf). Lazer et al. (Science 2014) call it a parable about big-data hubris: the model was built to predict CDC reports, then search behavior changed (partly because of media coverage of flu), and the algorithm kept fitting the wrong signal. (https://www.science.org/doi/10.1126/science.1248506)

**Model debt meeting the market.** Zillow's iBuying arm, Zillow Offers, wound down in November 2021 after a **$304.4 million** Q3 inventory write-down, with **$240-265 million** more expected in Q4 and a **25%** workforce reduction. The shareholder letter is blunt: the company had "unintentionally purchased homes at higher prices than our current estimates of future selling prices" (https://www.sec.gov/Archives/edgar/data/1617640/000161764021000085/exhibit993.htm). That is not a bug in a notebook; it is a model coupled to a capital-intensive physical process with a lag.

The common shape across all of these: the model's output changes the process that generates its next training data, and the log cannot tell you which part of the change came from the world and which from the model.

## Paying it down

The MLOps lifecycle is the repayment plan. Four practices carry most of the weight.

**1. Test the data, the model, the infrastructure and the monitoring.** Breck et al., *The ML Test Score* (2017), turns production readiness into **28 tests in four sections** - features and data, model development, ML infrastructure, monitoring - each worth half a point if done manually and documented, one point if automated. The final score is the **minimum** of the four section scores, on purpose: a team cannot hide a weak area behind a strong one. (https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf)

**2. Treat data as an interface.** Data contracts, schema validation, versioned datasets and lineage turn an implicit dependency into an explicit one. Without them, the upstream team's "fix" is your outage. With them, a schema change fails loudly at the boundary instead of silently in the model. This is the practical answer to both Sculley's unstable data dependencies and the data cascades study's documentation gap.

**3. Version all three moving parts.** Code versioning is solved; data and configuration usually are not. CD4ML (continuous delivery for machine learning) extends the deployment pipeline to model artifacts, data snapshots and experiment metadata, so a model can be reproduced, rolled back and audited. See Sato, Wider and Windheuser, *Continuous delivery for machine learning* (2019): https://www.thoughtworks.com/insights/articles/intelligent-enterprise-series-cd4ml.

**4. Monitor behavior, not just uptime.** An API can return 200 OK while the model rots. Sculley et al. suggest prediction bias (does the predicted label distribution match observed labels, sliced by segment?), action limits (alert if the system bids or blocks too much), and upstream-producer SLOs. The 2015 paper's warning is still right: unit tests cannot tell you the world changed.

Two more habits are cheap and underrated. **Randomize or hold out part of the traffic** so the loop cannot contaminate all of your data; use **inverse propensity weighting or a bandit** when you must learn from logged actions. And **delete**: unused features, dead experimental branches, stale configs. Sculley's list of underutilized dependencies is a reminder that every extra feature is a future outage with no benefit.

For the LLM era the same taxonomy reappears as prompt debt, model-version debt and evaluation debt. PromptDebt (EASE 2025) is an empirical study of LLM-specific self-admitted technical debt in open-source projects: https://dl.acm.org/doi/10.1145/3756681.3756976. The names are new; the structure - hidden coupling, unstable dependencies, unreviewed configuration - is not.

## The single fact

**A working model is the cheap part.** A mature ML system is mostly glue, data plumbing and configuration, and its debt compounds where data crosses boundaries: changing anything changes everything, data problems surface years later, and a deployed model can rewrite the data it will be retrained on. Pay it down by testing data and behavior, versioning code with data and config, monitoring slices, keeping part of the traffic out of the loop, and deleting what you no longer need.

## Sources

- Sculley et al., Hidden Technical Debt in Machine Learning Systems, NeurIPS 2015: https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf
- Breck et al., The ML Test Score, 2017: https://storage.googleapis.com/gweb-research2023-media/pubtools/4156.pdf
- Sambasivan et al., Data Cascades in High-Stakes AI, CHI 2021: https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518
- Polyzotis et al., Data Lifecycle Challenges in Production Machine Learning, SIGMOD Record 2018: https://dl.acm.org/doi/10.1145/3299887.3299891
- Ensign et al., Runaway Feedback Loops in Predictive Policing, FAT* 2018: https://proceedings.mlr.press/v81/ensign18a.html
- Chaney et al., Algorithmic confounding in recommendation systems, RecSys 2018: https://dl.acm.org/doi/10.1145/3240323.3240370
- Jiang et al., Degenerate Feedback Loops in Recommender Systems, AIES 2019: https://arxiv.org/abs/1902.10730
- Perdomo et al., Performative Prediction, ICML 2020: https://proceedings.mlr.press/v119/perdomo20a.html
- Joachims et al., Unbiased Learning-to-Rank with Biased Feedback, WSDM 2017: https://dl.acm.org/doi/10.1145/3018661.3018699
- Shumailov et al., AI models collapse when trained on recursively generated data, Nature 2024: https://www.nature.com/articles/s41586-024-07566-y
- Obermeyer et al., Dissecting racial bias in an algorithm used to manage the health of populations, Science 2019: https://www.science.org/doi/10.1126/science.aax2342
- Lazer et al., The Parable of Google Flu, Science 2014: https://www.science.org/doi/10.1126/science.1248506
- Google, Google Flu Trends update, 2013: http://static.googleusercontent.com/media/research.google.com/en/us/pubs/archive/41763.pdf
- Eisen, Amazon's $23,698,655.93 book about flies, 2011: https://www.michaeleisen.org/blog/p/358
- Zillow Group, Q3 2021 shareholder letter: https://www.sec.gov/Archives/edgar/data/1617640/000161764021000085/exhibit993.htm
- Kreuzberger et al., MLOps: Overview, Definition, Architecture and Challenges, IEEE Access 2023: https://ieeexplore.ieee.org/document/10081336
- Sato, Wider, Windheuser, Continuous delivery for machine learning, 2019: https://www.thoughtworks.com/insights/articles/intelligent-enterprise-series-cd4ml
- Zinkevich, Rules of Machine Learning (Rule #22: clean up unused features): https://developers.google.com/machine-learning/rules-of-ml
- PromptDebt, EASE 2025: https://dl.acm.org/doi/10.1145/3756681.3756976
