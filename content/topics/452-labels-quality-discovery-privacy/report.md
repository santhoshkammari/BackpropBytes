# 452 — Labels, quality, discovery, privacy

**Part:** 12 MLOps
**Section:** Data Foundations
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Topics 447–451 built the plumbing: where data lives, how it moves, who orchestrates it, how it is versioned, how features are served. This topic is about the data itself, the five jobs that decide whether a table is usable for machine learning:

- **Getting labels** turns a row into a supervised example. Labels are the most expensive input and the least audited.
- **Trusting your data** asks whether this batch is what it claims to be, today, with this schema and this row count.
- **Data quality** asks whether the data serves its purpose at all: complete, consistent, timely, unique.
- **Finding your data** asks whether a person can locate the right table among thousands and know who owns it.
- **Protecting your data** asks what must be removed or bounded before data leaves the people it describes.

The running example (446, BiteBridge) carries all five: an order gets the label `delivered_late`, the fare column has nulls, three copies of `orders` exist, and the table holds customer addresses.

## 1. Getting labels

The label is the target. Everything a supervised model learns is a function of it, so a label set is a dataset in its own right: it needs a source, a definition, a version and an audit.

**Where labels come from.** Roughly in order of when teams use them:

1. **A spreadsheet.** One row per item, columns for the label, the annotator and a note. It is the right tool for the first 200 labels and the wrong one at 20k: no overlap, no blind review, no audit trail, silent edits.
2. **An annotation tool + guidelines.** Once more than one person labels, you need the same task rendered the same way, with overlap and adjudication.
3. **Crowdsourcing.** Cheap and parallel, but you must embed *gold questions* with known answers to catch inattentive workers; Kittur et al. (CHI 2008) showed that a few gold items turn a noisy pool into a usable one ([paper](https://dl.acm.org/doi/10.1145/1357054.1357127)).
4. **Weak supervision / programmatic labels.** Labeling functions (regex, heuristics, external KBs, other models) with *unknown* accuracy and correlations; a label model learns their accuracies from their agreements, with no ground truth ([Snorkel, Ratner et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7075849/)). Cheap coverage; noisy; good for bootstrapping, not for a gold test set.
5. **Model-assisted.** A model pre-labels, a human corrects (active learning), or a model's disagreement is used to *find* bad labels (confident learning).

**The guideline is part of the data.** A good guideline defines each label in plain words with one positive and one negative example, then a step-by-step decision procedure ([Text Annotation Handbook, 2023](https://arxiv.org/abs/2310.11780)). Guideline drift is silent label drift: two annotators reading the same term differently. Changing a guideline is a data version change, so version the guideline next to the labels.

**Inter-annotator agreement (IAA) is a ceiling, not a score.**

- Cohen's kappa for two coders: κ = (p_observed − p_expected) / (1 − p_expected).
- Krippendorff's alpha for any number of coders, any metric, missing data: α = 1 − D_observed / D_expected ([Krippendorff](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf)).

The interpretive bands everyone cites are Landis & Koch (1977): 0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial, 0.81–1.00 almost perfect ([table](https://imaging.mrc-cbu.cam.ac.uk/statswiki/FAQ/kappa/magnitude)). The practical reading: if two humans agree only 70% of the time, a model that matches them 70% of the time is at the ceiling, and the next hour is better spent on the guideline than on a bigger model. Kappa is also sensitive to class prevalence, so report the raw agreement and the class breakdown next to it.

**Adjudication.** A third expert resolves disagreements. The disagreements are the most valuable data in the project: each recurring one is a missing rule in the guideline.

**Label errors are everywhere.** Northcutt et al. (NeurIPS 2021) audited 10 of the most-used test sets and found label errors in all of them; for ImageNet validation 6% were flagged in their table and the paper estimates closer to 20% once non-flagged examples are included, and correcting them changed model rankings ([paper](https://arxiv.org/abs/2103.14749)). Confident learning estimates the joint distribution of noisy and true labels from out-of-fold predicted probabilities, then prunes, counts and ranks suspect examples ([Northcutt et al., JAIR 2021](https://jair.org/index.php/jair/article/view/12125); open-source as `cleanlab`). Run it on every new label set before trusting an accuracy number.

**Active learning: label only what the model needs.** A pool-based loop: the model scores the unlabeled pool, a query strategy picks rows, a human labels them, the labeled set grows, the model retrains ([Settles' survey](https://burrsettles.com/pub/settles.activelearning.pdf)).

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="The active-learning loop: the unlabeled pool feeds the model, the model feeds a query strategy, the query strategy asks a human to label the least certain rows, the labeled set grows and retrains the model, and queried rows leave the pool.">
<defs><marker id="r452aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r452am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Active learning: label what the model needs</text>
<path class="ln dash" d="M400,60 V38 H80 V60" marker-end="url(#r452am)"/>
<rect class="bxa" x="20" y="60" width="120" height="48" rx="5"/>
<text class="h" x="80" y="82" text-anchor="middle">unlabeled pool</text>
<text class="s m" x="80" y="99" text-anchor="middle">10k rows</text>
<rect class="bxa" x="180" y="60" width="120" height="48" rx="5"/>
<text class="h" x="240" y="82" text-anchor="middle">model</text>
<text class="s m" x="240" y="99" text-anchor="middle">P(y | x)</text>
<rect class="bxa" x="340" y="60" width="120" height="48" rx="5"/>
<text class="h" x="400" y="82" text-anchor="middle">query</text>
<text class="s m" x="400" y="99" text-anchor="middle">margin, BALD</text>
<path class="la" d="M140,84 H180" marker-end="url(#r452aa)"/>
<path class="la" d="M300,84 H340" marker-end="url(#r452aa)"/>
<path class="la" d="M400,108 V160" marker-end="url(#r452aa)"/>
<rect class="bx" x="340" y="160" width="120" height="48" rx="5"/>
<text class="h" x="400" y="182" text-anchor="middle">human</text>
<text class="s m" x="400" y="199" text-anchor="middle">labels 50</text>
<path class="la" d="M340,184 H300" marker-end="url(#r452aa)"/>
<rect class="bxo" x="180" y="160" width="120" height="48" rx="5"/>
<text class="h" x="240" y="182" text-anchor="middle">labeled set</text>
<text class="s m" x="240" y="199" text-anchor="middle">1k rows</text>
<path class="la" d="M240,160 V108" marker-end="url(#r452aa)"/>
<text class="s m" x="20" y="238">cold start: with few labels, pick diverse rows</text>
<text class="s m" x="20" y="256">after warm-up: query the least certain ones</text>
</svg>
<figcaption>The loop buys labels where they change the model most, and the queried rows leave the pool.</figcaption>
</figure>

Strategies, in the order a project meets them:

- **Uncertainty sampling**: least confident (1 − p(ŷ|x)), margin (p1 − p2), entropy (−Σ p log p).
- **Query by committee**: several models vote; ask where they disagree.
- **BALD** (Houlsby et al. 2011): mutual information between predictions and parameters, which is uncertainty *minus* irreducible noise ([paper](https://mlg.eng.cam.ac.uk/pub/pdf/HouHusGha11a.pdf)).
- **Batch + diversity**: a batch of near-duplicates is wasted labels, so batch methods add a coverage term (core-set: k-center over embeddings; TypiClust: pick typical examples).

**The cold-start trap.** With very few labels the model is barely trained, so its uncertainty is noise, and uncertainty sampling can do worse than picking at random. Hacohen et al. (ICML 2022) show a phase transition: at low budget, *typical* examples win; at high budget, *unrepresentative* ones do ([paper](https://proceedings.mlr.press/v162/hacohen22a/hacohen22a.pdf)). Practical fix: start with a random or stratified warm-up, then switch to uncertainty.

## 2. Trusting your data

Three different promises, often confused:

- **Validation**: is this batch what we expect? (schema, ranges, nulls, freshness)
- **Monitoring/observability**: is it still what we expect, over time? (drift, volume, lineage)
- **Contract**: who promised it, and what happens when they break the promise?

**Expectations as code.** Great Expectations gives each check a name and a report. Its current model is a chain: Data Source → Data Asset → Batch Definition → Expectation Suite → Validation Definition → Checkpoint → Actions/Data Docs ([docs](https://docs.greatexpectations.io/docs/core/introduction/try_gx/)). An *Expectation* is one assertion, for example "fare is never null", "order_id is unique", "row count is between 1M and 3M". A *Suite* is a set of them, a *Checkpoint* runs a suite against a batch and triggers *Actions* (fail the job, write Data Docs, notify). Data Docs are the HTML report that shows which rows failed, which is the difference between "the job failed" and "here are the 412 bad rows".

**TFDV: statistics, schema, skew.** TensorFlow Data Validation computes statistics, infers a schema, validates new data against it, and compares distributions. Breck et al. (MLSys 2019) describe it deployed inside TFX, used by *hundreds* of product teams on *several petabytes* of production data per day ([paper](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf)). Two checks matter most:

- **Skew** between training and serving: compare the two value distributions feature by feature (they use L-infinity distance) and flag the features that moved.
- **Drift** between today's batch and yesterday's.

The paper also generates synthetic data from the schema to unit-test the training code itself, a neat trick: the schema becomes a test fixture.

**Deequ** (Schelter et al., VLDB 2018) takes the same idea to Spark: declarative constraints compiled into aggregation queries, incremental validation on growing data, and machine learning for constraint suggestions and anomaly detection ([paper](http://vldb.org/pvldb/vol11/p1781-schelter.pdf)).

**Data contracts.** A contract is a machine-readable agreement between the team that produces a dataset and the teams that consume it: schema, field meanings, quality rules, freshness, ownership, versioning; usually YAML, in git, checked in CI on the producer side and at read time on the consumer side ([Datadog explainer](https://www.datadoghq.com/knowledge-center/data-contracts/)). A contract without enforcement is just documentation, and documentation rots.

**Data observability.** The five pillars usually listed are freshness, quality, volume, schema and lineage; the metric is *data downtime*, the time when data is partial, erroneous, missing or stale ([Monte Carlo](https://montecarlo.ai/blog-what-is-data-observability)). Track time-to-detect and time-to-resolve the way you track p99 latency.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A gate between the new batch and training: the batch is checked against expectations and a data contract; pass goes to training, warn alerts but keeps going, fail quarantines the batch and stops. Below, serving skew compares serving statistics with training statistics.">
<defs><marker id="r452ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r452go" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r452gw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The gate: check before you train</text>
<rect class="bx" x="20" y="46" width="150" height="48" rx="5"/>
<text class="h" x="95" y="68" text-anchor="middle">new batch</text>
<text class="s m" x="95" y="85" text-anchor="middle">orders, 2.1M rows</text>
<path class="la" d="M170,70 H205" marker-end="url(#r452ga)"/>
<rect class="bxa" x="205" y="46" width="255" height="48" rx="5"/>
<text class="h" x="332" y="68" text-anchor="middle">expectations + contract</text>
<text class="s m" x="332" y="85" text-anchor="middle">schema, nulls, range, freshness</text>
<path class="ln" d="M332,94 V114"/>
<path class="ln" d="M85,114 H395"/>
<path class="lo" d="M85,114 V140" marker-end="url(#r452go)"/>
<path class="lw" d="M240,114 V140" marker-end="url(#r452gw)"/>
<path class="lw" d="M395,114 V140" marker-end="url(#r452gw)"/>
<rect class="bxo" x="20" y="140" width="130" height="44" rx="5"/>
<text class="h" x="85" y="166" text-anchor="middle">pass</text>
<rect class="bxw" x="175" y="140" width="130" height="44" rx="5"/>
<text class="h" x="240" y="166" text-anchor="middle">warn</text>
<rect class="bxw" x="330" y="140" width="130" height="44" rx="5"/>
<text class="h" x="395" y="166" text-anchor="middle">fail</text>
<text class="s" x="85" y="204" text-anchor="middle">train, keep the report</text>
<text class="s" x="240" y="204" text-anchor="middle">alert, keep going</text>
<text class="s" x="395" y="204" text-anchor="middle">quarantine, stop</text>
<line class="gr" x1="20" y1="226" x2="460" y2="226"/>
<text class="h" x="20" y="250">Serving skew</text>
<text class="s m" x="20" y="270">compare serving stats to training stats,</text>
<text class="s m" x="20" y="288">feature by feature: the biggest gap wins</text>
</svg>
<figcaption>Every batch passes a gate: pass trains, warn alerts, fail stops the pipeline and keeps the batch for inspection.</figcaption>
</figure>

**Designing the gate.** Severity matters: a warning that trains anyway, a critical that blocks, and no silent imputation. Fail closed for training data, warn for analytics. Quarantine the bad batch instead of dropping it: you will want the failing rows when you debug. And delete checks that never fail, they train people to ignore red.

## 3. Data quality

Quality is **fitness for use**, not perfection. Wang & Strong (1996) asked data consumers what quality means and got 15 dimensions in four groups ([paper](https://web.mit.edu/tdqm/www/tdqmpub/beyondaccuracy_files/beyondaccuracy.html)):

- **Intrinsic**: accuracy, objectivity, believability, reputation.
- **Contextual**: value-added, relevancy, timeliness, completeness, amount of data.
- **Representational**: interpretability, ease of understanding, concise representation, consistent representation.
- **Accessibility**: accessibility, access security.

The lesson is that quality depends on the consumer: a dashboard needs timeliness, a model needs consistency and completeness, a regulator needs accuracy and traceability. "Clean" is not a property of a table.

The operational shortlist most teams check:

| Dimension | One check |
| --- | --- |
| completeness | null rate per column, rows with missing keys |
| uniqueness | duplicate primary keys, duplicate entities |
| validity | ranges, regex, allowed sets, referential integrity |
| consistency | the same fact in two tables agrees |
| timeliness | freshness: max(event time) vs now |
| accuracy | compared to a trusted source or a sample audit |

Checks by level: **column** (nulls, range, regex, cardinality), **row** (uniqueness, foreign keys), **table** (row count, schema, freshness), **cross-table** (join keys, distribution agreement), **time** (drift, seasonality, sudden zeros).

Two habits that make quality work real:

- **Report rates and thresholds, not booleans.** "3.2% of fares are null, threshold 1%" tells you what to do; "quality failed" does not.
- **Mind the asymmetry.** A bad row that reaches training costs a silently wrong model; a good row you drop costs a little data. Set thresholds with that asymmetry in mind, and prefer quarantine to deletion.

Duplicates are their own project (entity resolution): the same customer under two ids will leak between train and test and inflate every metric. Deduplicate before splitting, not after.

## 4. Finding your data

The problem is not a lack of data, it is *dark data*: tables nobody documented, three copies of `orders`, and the knowledge of which is the real one living in one person's head.

A **data catalog** is a searchable index of metadata over all of it: name, description, owner, schema, tags and classification, sample rows, freshness, popularity, glossary terms, and lineage.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Sources on the left (warehouse, lake files, dashboards, feature tables) feed a catalog in the middle holding search, owners, descriptions, PII tags, column lineage, glossary, freshness and sample rows; the catalog serves analysts, ML engineers and governance.">
<defs><marker id="r452ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One index over every table</text>
<rect class="bx" x="20" y="46" width="110" height="34" rx="4"/>
<text class="s" x="75" y="67" text-anchor="middle">warehouse</text>
<rect class="bx" x="20" y="94" width="110" height="34" rx="4"/>
<text class="s" x="75" y="115" text-anchor="middle">lake files</text>
<rect class="bx" x="20" y="142" width="110" height="34" rx="4"/>
<text class="s" x="75" y="163" text-anchor="middle">dashboards</text>
<rect class="bx" x="20" y="190" width="110" height="34" rx="4"/>
<text class="s" x="75" y="211" text-anchor="middle">feature tables</text>
<path class="ln" d="M130,63 H160" marker-end="url(#r452ca)"/>
<path class="ln" d="M130,111 H160" marker-end="url(#r452ca)"/>
<path class="ln" d="M130,159 H160" marker-end="url(#r452ca)"/>
<path class="ln" d="M130,207 H160" marker-end="url(#r452ca)"/>
<rect class="bxa" x="160" y="40" width="180" height="210" rx="5"/>
<text class="h" x="250" y="64" text-anchor="middle">catalog</text>
<text class="s" x="250" y="90" text-anchor="middle">search name, column</text>
<text class="s" x="250" y="112" text-anchor="middle">owner + description</text>
<text class="s" x="250" y="134" text-anchor="middle">tags: PII, tier</text>
<text class="s" x="250" y="156" text-anchor="middle">column lineage</text>
<text class="s" x="250" y="178" text-anchor="middle">glossary terms</text>
<text class="s" x="250" y="200" text-anchor="middle">freshness, row count</text>
<text class="s" x="250" y="222" text-anchor="middle">sample rows</text>
<rect class="bx" x="370" y="70" width="90" height="34" rx="4"/>
<text class="s" x="415" y="91" text-anchor="middle">analyst</text>
<rect class="bx" x="370" y="128" width="90" height="34" rx="4"/>
<text class="s" x="415" y="149" text-anchor="middle">ML engineer</text>
<rect class="bx" x="370" y="186" width="90" height="34" rx="4"/>
<text class="s" x="415" y="207" text-anchor="middle">governance</text>
<path class="ln" d="M340,87 H370" marker-end="url(#r452ca)"/>
<path class="ln" d="M340,145 H370" marker-end="url(#r452ca)"/>
<path class="ln" d="M340,203 H370" marker-end="url(#r452ca)"/>
</svg>
<figcaption>Metadata from every system lands in one catalog, and every consumer searches the same index.</figcaption>
</figure>

- **Open standards.** DCAT 3 (W3C Recommendation, 22 August 2024) is the RDF vocabulary for describing catalogs, datasets, distributions and data services so that catalogs can be published and aggregated ([spec](https://www.w3.org/TR/vocab-dcat-3/)). OpenLineage is the event standard for lineage: job, run, dataset facets, including column-level lineage ([spec](https://openlineage.io/docs/spec/facets/dataset-facets/column_lineage_facet/)).
- **Tools.** Open-source catalogs include DataHub and OpenMetadata; commercial ones (Collibra, Atlan, Unity Catalog, Dataplex, Monte Carlo) add governance.
- **Lineage is the feature that pays.** Table-level tells you where a table comes from; column-level answers "what breaks if I drop this column?" (impact analysis) and "why is this dashboard wrong?" (root cause).
- **A catalog nobody curates is a graveyard.** Automate ingestion from the warehouse, make ownership mandatory in the contract, and classify (PII, confidential, public) at the source. Discovery is only as good as descriptions and owners.

Discovery connects to privacy through classification: the table with `customer_email` must be *findable* precisely so it can be governed.

## 5. Protecting your data

What you are protecting:

- **Direct identifiers**: name, email, phone, national id.
- **Quasi-identifiers**: ZIP, birth date, gender, rare diagnosis codes. Harmless alone, unique together.
- **Sensitive attributes**: salary, health, religion, location.
- **The model itself**: it can memorize and regurgitate training data.

**Removing names is not anonymization.** Sweeney (2000) showed that ZIP code + gender + date of birth uniquely identified 87% of the US population in 1990 census data ([paper](https://dataprivacylab.org/projects/identifiability/paper1.pdf)). That result is why every privacy method since talks about *linkage*, not deletion.

**The anonymization ladder** (each rung fixes the previous one's hole):

- **k-anonymity** (Sweeney): generalize or suppress until each record is indistinguishable from at least k−1 others on the quasi-identifiers. Hole: a group of k people can all share the same sensitive value (homogeneity), or background knowledge can still single someone out.
- **l-diversity** (Machanavajjhala et al.): each equivalence class has at least l well-represented values of the sensitive attribute. Hole: the values may be skewed.
- **t-closeness** (Li et al., ICDE 2007): the sensitive distribution inside each class is within t of the global distribution; the paper shows l-diversity is neither necessary nor sufficient to prevent attribute disclosure ([paper](https://doi.org/10.1109/icde.2007.367856)).

**Differential privacy: the modern answer.** DP promises something about the *output*, not the data. A randomized mechanism M is (ε, δ)-differentially private if for every pair of datasets D, D' differing in one person, and every set of outputs S:

    P[M(D) ∈ S] ≤ e^ε · P[M(D') ∈ S] + δ

One person's presence can change the odds of any answer by at most a factor e^ε ([Dwork & Roth](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)). Properties that make it usable: **post-processing is free** (no analysis of the output can weaken the guarantee), **composition adds up** (k queries cost about kε, or less with advanced accounting), and **the Laplace mechanism** answers a numeric query f by adding noise with scale Δf/ε, where Δf is the query's sensitivity.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="The same person's row at four levels: raw (email, ZIP, birth year, salary), pseudonymized (email hashed, but the key re-links it), k-anonymized with k=5 (ZIP and birth year coarsened, salary bucketed, five people share the row), and differentially private (a noisy aggregate where one person changes the answer by at most a factor e to the epsilon).">
<defs><marker id="r452pa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same row, four levels of protection</text>
<rect class="bxw" x="20" y="40" width="440" height="66" rx="5"/>
<text class="h" x="32" y="62">1 raw</text>
<text class="s mono" x="32" y="82">asha@mail 560001 1990 90k</text>
<text class="s m" x="32" y="99">one row = one person</text>
<path class="ln" d="M240,106 V124" marker-end="url(#r452pa)"/>
<rect class="bxw" x="20" y="124" width="440" height="66" rx="5"/>
<text class="h" x="32" y="146">2 pseudonymized</text>
<text class="s mono" x="32" y="166">9f2c@mail 560001 1990 90k</text>
<text class="s m" x="32" y="183">the key still re-links it</text>
<path class="ln" d="M240,190 V208" marker-end="url(#r452pa)"/>
<rect class="bx" x="20" y="208" width="440" height="66" rx="5"/>
<text class="h" x="32" y="230">3 k-anonymous, k=5</text>
<text class="s mono" x="32" y="250">*, 5600xx, 199x, 80-100k</text>
<text class="s m" x="32" y="267">5 people share this row</text>
<path class="ln" d="M240,274 V292" marker-end="url(#r452pa)"/>
<rect class="bxo" x="20" y="292" width="440" height="66" rx="5"/>
<text class="h" x="32" y="314">4 differentially private</text>
<text class="s mono" x="32" y="334">median salary = 92k + noise</text>
<text class="s m" x="32" y="351">one person moves it by at most e^ε</text>
</svg>
<figcaption>Each rung closes the previous one's hole; the last one protects an answer, not a row.</figcaption>
</figure>

**DP in practice, four flavors:**

- **Local DP**: each user randomizes before sending. Apple's "Learning with Privacy at Scale" (2017) collects emoji, health and Safari usage from hundreds of millions of devices, with a different ε per use case (reported as 2 for Health, 4 for emoji and Safari, 8 for QuickType and autoplay) ([paper](https://machinelearning.apple.com/research/learning-with-privacy-at-scale)). Strongest trust model, worst utility.
- **Central DP**: a trusted curator holds the raw data and releases noisy answers. Best utility, requires trust.
- **DP-SGD** (Abadi et al., CCS 2016): clip each example's gradient to a norm, add Gaussian noise, and track the budget with the moments accountant, so the *trained model* is private ([paper](https://dl.acm.org/doi/10.1145/2976749.2978318)).
- **PATE** (Papernot et al., ICLR 2017): teachers trained on disjoint partitions vote, the votes are noised, and a student learns from public data only ([paper](https://arxiv.org/abs/1610.05755)).

**Why not just anonymize?** Models leak. Membership inference recovers whether a record was in the training set, demonstrated against commercial ML-as-a-service models ([Shokri et al., S&P 2017](https://ieeexplore.ieee.org/document/7958568)). Extraction pulled names, phone numbers, emails and UUIDs out of GPT-2 ([Carlini et al., USENIX Security 2021](https://www.usenix.org/system/files/sec21-carlini-extracting.pdf)). Memorization concentrates on rare examples, and DP is the only guarantee that bounds it.

**Federated learning** (McMahan et al., AISTATS 2017) keeps raw data on devices and shares model updates ([paper](https://proceedings.mlr.press/v54/mcmahan17a.html)). It reduces data movement, but updates leak: it needs secure aggregation and DP to be a privacy story.

**Tooling and the legal floor.** PII detection and redaction: Presidio's analyzer (regex, deny lists, checksums, rule logic, NER models, context words) plus anonymizer (redact, replace, hash, encrypt) ([docs](https://github.com/microsoft/presidio/blob/main/docs/text_anonymization.md)). GDPR Article 5 sets the floor: lawfulness, fairness and transparency; purpose limitation; data minimisation; accuracy; storage limitation; integrity and confidentiality; accountability ([text](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32016R0679)).

**The hard part is ε.** It is a policy choice, not a math result. The 2020 US Census TopDown Algorithm used zCDP with a total budget of ρ = 2.63, about ε = 19.61 at δ = 10⁻¹⁰, chosen by weighing the accuracy of census products against reconstruction risk ([TDA paper](https://hdsr.mitpress.mit.edu/pub/7evz361i/download/pdf); [JSR-21 review](https://www2.census.gov/programs-surveys/decennial/2020/program-management/planning-docs/2020-census-data-products-privacy-methods.pdf)). Apple's local ε values are 2–8 *per use*, repeated across many uses. Dwork & Roth call ε "a moderately small constant" and no one agrees on the number; document who chose it, why, and what the utility cost was.

A practical order: **classify** (what is PII?), **minimize** (drop what the task does not need), **de-identify or tokenize**, **aggregate or train with DP** when releasing anything derived, **control access** (roles, encryption, audit logs), and **document** purpose and retention.

## The single fact

**Labels, quality, discovery and privacy are four audits of the same table: is the answer right (labels), is the content right (quality), can you find and own it (discovery), and may you use it on this person (privacy), and each audit needs evidence, not a claim.**

## What is still missing

- A hands-on run: GX suite + TFDV skew on a real table, cleanlab on a noisy label set, a DP aggregate with two ε values.
- Comparing catalog tools first-hand (DataHub vs OpenMetadata) on the same warehouse.
- The policy side of ε: who signs off in a company, and what a privacy review actually asks.

## Next targets

- Topic 453: "Data-centric AI" (the next topic in this section).
- Then 454: "Model development path" (Experimentation).
