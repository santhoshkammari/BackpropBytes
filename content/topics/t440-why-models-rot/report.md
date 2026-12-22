# 440 — Why Models Rot: The Three Moving Parts

**Part:** 12 MLOps
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A normal service has one thing to version: the code. A model in production has three: **code**, **data**, and **the model artifact itself**, with configuration and environment wrapped around all of them. Each part changes on its own schedule, each change alters the behavior of the served system, and none of the changes announces itself. That is the reason MLOps exists, and it is what "models rot" means: nothing is broken, the model is simply answering an older question than the one the world is now asking.

The ml-ops.org principles page states it as a build trigger: "The complete ML development pipeline includes three levels where changes can occur: Data, ML Model, and Code. This means that in machine learning-based systems, the trigger for a build might be the combination of a code change, data change or model change" ([ml-ops.org](https://ml-ops.org/content/mlops-principles)). Traditional CI/CD watches one of those three.

Sculley et al. made the same point the canonical way in *Hidden Technical Debt in Machine Learning Systems*: ML systems "have all of the maintenance problems of traditional code plus an additional set of ML-specific issues", and that debt "exists at the system level rather than the code level" ([NeurIPS 2015](https://papers.neurips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf)). The paper's most quoted figure is that only a small fraction of a real ML system is ML code; the rest is glue, data plumbing, serving, and monitoring. A mature system has been estimated at most 5% ML code and at least 95% everything else.

## Three artifacts, not one

| moving part | what counts | how it typically changes | how it is pinned |
|---|---|---|---|
| **code** | training script, feature code, serving code, configuration, library versions | refactor, bug fix, dependency upgrade, threshold change | git commit + lockfile + container digest |
| **data** | raw sources, joins, filters, labels, features, schema | upstream rename, new partner, backfill, relabel, sampling change | data snapshot or version (DVC, lakeFS) + schema |
| **model** | weights, hyperparameters, calibration, artifact format | retrain, tuning, new seed, fine-tune | model registry version + training metadata |

Add the **environment** (Python, CUDA, XGBoost, the serving image) and the **random seed**, and you have the full tuple that determines what a prediction means. Miss any element and you cannot rebuild the thing that is running. Change any element and you have, strictly speaking, a different model.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Code, data and model are three boxes that each change independently and all feed one served model, so any change produces a different system.">
<defs><marker id="t440a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">One served model, three moving parts</text>
<rect class="bxa" x="16" y="44" width="190" height="54" rx="6"/>
<text x="28" y="66">code</text>
<text class="s m" x="28" y="86">training + serving + config</text>
<rect class="bxw" x="16" y="118" width="190" height="54" rx="6"/>
<text x="28" y="140">data</text>
<text class="s m" x="28" y="160">sources, labels, features</text>
<rect class="bx" x="16" y="192" width="190" height="54" rx="6"/>
<text x="28" y="214">model</text>
<text class="s m" x="28" y="234">weights, params, artifact</text>
<path class="ln" d="M207,71 L282,120" marker-end="url(#t440a)"/>
<path class="ln" d="M207,145 H282" marker-end="url(#t440a)"/>
<path class="ln" d="M207,219 L282,171" marker-end="url(#t440a)"/>
<rect class="bxo" x="284" y="112" width="180" height="66" rx="6"/>
<text class="h" x="374" y="138" text-anchor="middle">served model</text>
<text class="s mono m" x="374" y="160" text-anchor="middle">fraud-v7</text>
<text class="s wa" x="374" y="206" text-anchor="middle">change any one</text>
<text class="s wa" x="374" y="224" text-anchor="middle">and it is a different model</text>
<text class="s m" x="16" y="278">Version all three, or you cannot say what you deployed.</text>
</svg>
<figcaption>Code, data and the model artifact each move on their own; the served system is the product of all three.</figcaption>
</figure>

## Part 1: code moves

Code is the part everyone already knows how to handle, which is exactly why it is dangerous: it feels solved. In ML, "code" is wider than the training script. It includes the feature computation that must agree between training and serving, the configuration that selects features and thresholds, the serving wrapper, and the dependency versions on both sides.

Sculley et al. call the configuration piece *configuration debt*: any large ML system has a wide range of configurable options, and configuration changes are changes to the system even when no line of Python changes. The same paper lists the classic anti-patterns that make code debt ML-specific: **glue code** between general-purpose learning packages, **pipeline jungles** in data preparation, **dead experimental codepaths** left behind by experiments, and **abstraction debt** where the system has no clean boundary at all.

The practical consequence is that a small code change can silently change the meaning of a feature. A normalization moved into the serving path but not the training path, a library upgrade that changes a default, a timezone fix applied in one place: each is a normal commit, and each can move the model's behavior without touching a weight. Shankar et al.'s interview study of 18 ML engineers found teams deliberately constraining changes to config files for this reason: fewer places for a random seed or a data-loading flag to be forgotten between experiment and production ([arXiv:2209.09125](https://arxiv.org/abs/2209.09125)).

## Part 2: data moves

Data is the part teams most often leave unversioned, and the part that moves most. Upstream schemas change, a new payment partner arrives with a different merchant encoding, a backfill rewrites history, a label definition is clarified, a sampling job starts dropping rows. Sculley et al.: *data dependencies cost more than code dependencies*, because compilers cannot statically analyze them.

Data problems also compound. Sambasivan et al.'s study of 53 practitioners building high-stakes AI systems defines **data cascades** as "compounding events causing negative, downstream effects from data issues, that result in technical debt over time". In their sample, **92% experienced at least one cascade** and **45.3% experienced two or more**; cascades were often detected only in deployment, sometimes after two or three years ([CHI 2021](https://dl.acm.org/doi/fullHtml/10.1145/3411764.3445518)). The four most common triggers were interacting with the physical world (54.7%), inadequate application-domain expertise (43.4%), conflicting reward systems (32.1%), and poor cross-organizational documentation (20.8%).

This is why data validation is a first-class step, not a nice-to-have. Breck et al.'s *Data Validation for Machine Learning* describes the validation system used in production at Google: compare incoming data against a schema, detect **training-serving skew** by comparing training and serving statistics, and detect **drift** between successive spans of data ([MLSys 2019](https://mlsys.org/Conferences/2019/doc/2019/167.pdf)). TensorFlow Data Validation exposes exactly those three checks, with drift and skew expressed as the L-infinity distance between feature distributions ([TFDV docs](https://www.tensorflow.org/tfx/data_validation)).

Data versioning closes the reproducibility half. DVC keeps a small `.dvc` pointer file in git and the actual dataset in remote storage, so a commit identifies an exact data snapshot ([DVC docs](https://dvc.org/doc/start/data-versioning)). lakeFS applies git-style branches and commits on top of object storage. A model registry can then record which data version trained which model version.

## Part 3: model moves

The model is a *derived* artifact:

```
model = train(code, data, hyperparameters, environment, seed)
```

It moves whenever any input moves, and it also moves when nothing in the repository does: scheduled retraining on fresh data produces a new artifact every week. A model registry exists to give those artifacts identity, lineage, and a lifecycle state (staging, production, archived) so that "the model" is a specific version and not a file someone copied to a server ([MLflow registry](https://mlflow.org/docs/latest/ml/model-registry)).

Versioning only the model is the common half-fix. It tells you what is serving, but not why it behaves as it does, and it cannot be rebuilt if the artifact is lost. Versioning code and data but not the model is the other half-fix: you can retrain, but you cannot prove that what is serving is what you retrained. The three parts have to be pinned together in one manifest.

## The coupling is the hard part

Three independently moving parts would already be a versioning problem. What makes ML systems genuinely difficult is that the parts are entangled. Sculley et al. name the principle **CACE: Changing Anything Changes Everything**. If the input distribution of feature `x1` changes, the learned importance and behavior of every other feature can change too, whether the model is retrained or adapting online. Hyperparameters, sampling, and data selection have the same property.

Two consequences matter in production:

- **Undeclared consumers.** A prediction written to a log or an API can be consumed by another system with no access control and no contract. Changing the model then breaks something you did not know existed.
- **Hidden feedback loops.** Two systems can influence each other through the world, not through code. A product recommender and a reviews ranker on the same page, or two trading models at different firms, can each move the other's input.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A loop: the model produces predictions, predictions drive decisions, decisions change user behaviour, and that behaviour becomes the next training data.">
<defs><marker id="t440b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="22">The loop that feeds itself</text>
<rect class="bxa" x="150" y="46" width="180" height="44" rx="6"/>
<text x="240" y="73" text-anchor="middle">model</text>
<rect class="bx" x="350" y="126" width="114" height="44" rx="6"/>
<text x="407" y="153" text-anchor="middle">predictions</text>
<rect class="bxw" x="150" y="206" width="180" height="44" rx="6"/>
<text x="240" y="233" text-anchor="middle">user behaviour</text>
<rect class="bx" x="16" y="126" width="114" height="44" rx="6"/>
<text x="73" y="145" text-anchor="middle">new training</text>
<text x="73" y="161" text-anchor="middle">data</text>
<path class="ln" d="M330,68 C366,68 407,94 407,124" marker-end="url(#t440b)"/>
<path class="ln" d="M407,170 C407,196 330,228 332,228" marker-end="url(#t440b)"/>
<path class="ln" d="M150,228 C100,228 73,196 73,172" marker-end="url(#t440b)"/>
<path class="ln" d="M73,124 C73,94 114,68 148,68" marker-end="url(#t440b)"/>
<text class="s wa" x="240" y="286" text-anchor="middle">the model trains on the world it helped create</text>
</svg>
<figcaption>A feedback loop: predictions change decisions, decisions change behaviour, and the changed behaviour becomes the next training set.</figcaption>
</figure>

## The world moves too: drift

Even if code, data pipeline, and model were frozen, the world keeps changing, which changes the relationship the model learned. The standard taxonomy comes from Moreno-Torres et al. ([Pattern Recognition 2012](https://www.sciencedirect.com/science/article/abs/pii/S0031320311002901)) and the concept-drift survey by Gama et al. ([ACM CSUR 2014](https://dl.acm.org/doi/10.1145/2523813)):

- **Covariate shift**: `P(X)` changes, `P(Y|X)` stays. New devices, new prices, new users.
- **Label shift** (prior probability shift): `P(Y)` changes, `P(X|Y)` stays. The fraud rate rises; the class mix moves.
- **Concept shift / concept drift**: `P(Y|X)` changes. The same input now means something else: a merchant that was legitimate becomes fraudulent, a word acquires a new sense.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three rows compare covariate shift where inputs move, label shift where the class mix moves, and concept shift where the input to outcome rule moves.">
<text class="h" x="16" y="22">Three ways the world moves the data</text>
<text x="16" y="54">1 · covariate shift</text>
<path class="gr" d="M16,116 H180"/>
<path class="ln" d="M28,116 C48,62 88,62 108,116"/>
<path class="la dash" d="M72,116 C92,58 132,58 152,116"/>
<text class="s m" x="200" y="76">P(X) moves: new users, devices, prices.</text>
<text class="s m" x="200" y="94">The input → outcome rule is unchanged.</text>
<text class="s m" x="200" y="112">Detectable without labels.</text>
<line class="gr" x1="16" y1="136" x2="464" y2="136"/>
<text x="16" y="164">2 · label shift</text>
<path class="gr" d="M16,226 H180"/>
<rect class="fa" x="34" y="186" width="22" height="40"/>
<rect class="fm" x="60" y="206" width="22" height="20"/>
<rect class="fa" x="112" y="166" width="22" height="60"/>
<rect class="fm" x="138" y="216" width="22" height="10"/>
<text class="s m" x="200" y="186">P(Y) moves: the class mix changes,</text>
<text class="s m" x="200" y="204">often because the business changed.</text>
<text class="s m" x="200" y="222">Needs labels to confirm.</text>
<line class="gr" x1="16" y1="246" x2="464" y2="246"/>
<text x="16" y="274">3 · concept shift</text>
<path class="gr" d="M16,330 H180"/>
<circle class="fa" cx="42" cy="316" r="4"/><circle class="fa" cx="70" cy="324" r="4"/><circle class="fa" cx="98" cy="318" r="4"/>
<circle class="fw" cx="60" cy="298" r="4"/><circle class="fw" cx="90" cy="304" r="4"/><circle class="fw" cx="124" cy="300" r="4"/>
<path class="ln" d="M30,326 L150,288"/>
<path class="la dash" d="M30,288 L150,326"/>
<text class="s m" x="200" y="296">P(Y|X) moves: the same input</text>
<text class="s m" x="200" y="314">now means something else.</text>
<text class="s m" x="200" y="332">Needs labels to confirm.</text>
</svg>
<figcaption>Covariate shift moves the inputs, label shift moves the class mix, concept shift moves the input-to-outcome rule; only the first is detectable without labels.</figcaption>
</figure>

Concept drift also has a *shape*: sudden (a pandemic, a policy change), gradual (one behavior replaces another), incremental (slow continuous change), and recurring (seasonality). The shape decides whether you need a detector, a retraining schedule, or a model that can adapt online. Classical detectors such as DDM watch the error rate, ADWIN watches the mean of a sliding window, and MMD compares distributions in a kernel space for multivariate data.

The blunt asymmetry: **input drift is observable without labels, concept drift is not**. That is why teams monitor feature distributions first and treat them as proxies, not proof.

## Why it fails silently

Software fails loudly: an exception, a 500, a crash. A model fails statistically: the API returns 200, the JSON is valid, latency is fine, and the number is wrong. The system looks healthy from every angle that traditional monitoring checks. The fraud chapter's opening image is exactly this: approval rate of fraudulent transactions creeping from 3% to 7% while every health check stays green.

The reasons are structural:

- **Ground truth is delayed or absent.** A fraud label may arrive weeks later, a churn label months later, a medical outcome never.
- **Aggregate metrics hide slice failures.** Overall accuracy can be flat while a subpopulation collapses.
- **The metric that matters is a business metric**, not accuracy, and it lives in another dashboard.
- **The feedback loop contaminates the evidence.** If the model's decisions change the outcomes it is later scored against, offline evaluation is measuring a world the model created.

Teams therefore layer proxies: input drift, prediction drift, confidence distributions, override rates, early arrears, and small human-labeled samples. Shankar et al. found MLEs routinely maintaining *dynamic* validation sets, adding every observed production failure back into evaluation, precisely because "the data is always changing". Their summary of the production workflow is four recurring tasks: data collection and labeling, experimentation, evaluation and deployment, and monitoring and response.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Four green health checks sit above a line chart whose accuracy falls from 92 percent to 74 percent, crossing an 80 percent alert line, with no exception raised.">
<text class="h" x="16" y="22">Green checks, falling quality</text>
<rect class="bxo" x="16" y="38" width="96" height="28" rx="5"/>
<text class="s ok" x="64" y="57" text-anchor="middle">200 OK</text>
<rect class="bxo" x="124" y="38" width="96" height="28" rx="5"/>
<text class="s ok" x="172" y="57" text-anchor="middle">p99 40 ms</text>
<rect class="bxo" x="232" y="38" width="96" height="28" rx="5"/>
<text class="s ok" x="280" y="57" text-anchor="middle">CPU 30%</text>
<rect class="bxo" x="340" y="38" width="124" height="28" rx="5"/>
<text class="s ok" x="402" y="57" text-anchor="middle">0 errors</text>
<path class="ln" d="M70,90 V230 H462"/>
<path class="lw" d="M70,112 C170,114 270,142 440,206"/>
<path class="gr dash" d="M70,172 H462"/>
<text class="s m" x="62" y="116" text-anchor="end">92%</text>
<text class="s m" x="62" y="176" text-anchor="end">80%</text>
<text class="s m" x="62" y="210" text-anchor="end">74%</text>
<text class="s wa" x="360" y="198">quality</text>
<text class="s m" x="452" y="190" text-anchor="end">alert line</text>
<text class="s m" x="70" y="250">month 0</text>
<text class="s m" x="440" y="250" text-anchor="end">month 3</text>
<text class="s m" x="16" y="264">No exception was ever raised.</text>
</svg>
<figcaption>Latency, error rate and resource use can all stay healthy while predictive quality falls through its alert line.</figcaption>
</figure>

## Training-serving skew

Training-serving skew is the special case where the same feature is computed two different ways: a different library version, a different join, a different window, a different default for missing values. Google's *Rules of Machine Learning* defines it as "a difference between performance during training and performance during serving", caused by "a discrepancy between how you handle data in the training and serving pipelines", "a change in the data between when you train and when you serve", or "a feedback loop between your model and your algorithm" ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)).

Two mechanisms keep it under control:

- **Point-in-time correctness.** For each labeled event, the training features must be the values that were actually available at that time, not the latest values in the table. A feature store's offline side exists to make that join correct; its online side serves the latest value at low latency ([Databricks](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series)).
- **Shared feature code.** One implementation used by both paths, tested by comparing statistics on a sample of serving traffic against training statistics, which is exactly the skew detector in TFX Data Validation.

## Feedback loops

Feedback loops deserve their own heading because they turn a monitoring problem into a causal one. In a **direct** loop the model influences its own training data: a recommender shows an item, users click it, the next model trains on those clicks and shows more of it. In a **hidden** loop two systems influence each other indirectly through the world.

The recommender version is studied as *degenerate feedback loops*: the system becomes increasingly confident about an increasingly narrow slice of the world, and the data that would correct it is never collected ([arXiv:1902.10730](https://arxiv.org/abs/1902.10730)). Fraud is the same shape: approving a transaction that turns out fraudulent removes it from the negative examples, so the next model sees a cleaner world than the one it operates in. Mitigations are boring and effective: hold out a random slice from the model's influence, keep exploration, log counterfactual decisions, and evaluate on the held-out slice.

## Four failures, four different moving parts

| case | what moved | what it teaches |
|---|---|---|
| **Google Flu Trends** | the world and the data | Search behavior changed (media coverage of flu changed what people searched), so the learned correlations stopped meaning the same thing. From 21 Aug 2011 to 1 Sep 2013, GFT over-reported flu in **100 of 108 weeks** ([Lazer et al., Science 2014](https://doi.org/10.1126/science.1248506)). |
| **Zillow Offers** | the model, against a business bet | The iBuying model priced homes, and those prices were real purchase offers. Zillow shut the business in Nov 2021 after roughly **$300M of inventory write-downs** and a Homes-segment loss around **$420M** in Q3 2021, cutting about a quarter of its staff ([NYT](https://www.nytimes.com/2021/11/02/business/zillow-q3-earnings-home-flipping-ibuying.html)). |
| **Epic Sepsis Model** | the validation context | A proprietary model used at hundreds of hospitals was externally validated at Michigan Medicine on **38,455 hospitalizations**: AUC **0.63** versus the vendor's reported 0.76-0.83, sensitivity 33%, PPV 12% ([Wong et al., JAMA Intern Med 2021](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/2781307)). Internal validation is not the world. |
| **Health-risk algorithm** | the label | A care-management algorithm predicted **cost** as a proxy for **need**. At the same risk score Black patients were sicker, because less was spent on them. Fixing the label would raise the share of Black patients receiving extra help from **17.7% to 46.5%** ([Obermeyer et al., Science 2019](https://doi.org/10.1126/science.aax2342)). |

The four cases move different parts: the world, the model-as-decision, the evaluation context, and the label. That is the point of the three-part frame: a failure report that says "the model was wrong" is not a diagnosis.

## What "not rotting" looks like

| job | instrument | what it catches |
|---|---|---|
| **pin** | one manifest per model version: code commit, data version, config, environment, seed; registry entry with lineage | "what is serving?" and "can we rebuild it?" |
| **validate** | schema + distribution checks at the data boundary; training/serving skew comparison | schema breaks, bad joins, silent NULLs, skew |
| **test** | ML Test Score: 28 assertions in four areas, seven each: features and data, model development, ML infrastructure, monitoring | production readiness before launch |
| **monitor** | input drift, prediction drift, performance proxies, delayed labels, slice metrics, business KPIs | silent decay, subpopulation failures |
| **respond** | retraining triggers (schedule, volume, drift, performance), shadow and champion-challenger, rollback to a previous version | acting without gambling the product |
| **document** | model cards: intended use, factors, metrics by group, ethical considerations ([Mitchell et al. 2019](https://arxiv.org/abs/1810.03993)) | misuse and forgotten assumptions |

The maturity ladder from Google's MLOps guide puts these in order: **level 0** is a manual notebook process with hand deployment; **level 1** automates the training pipeline, which gives continuous training; **level 2** adds CI/CD for the pipeline itself so components are built, tested, and deployed automatically ([Google Cloud](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)).

## Working rules

1. Pin all three parts plus config, environment, and seed in one manifest; a model version without lineage is a file, not a version.
2. Put the data under version control (DVC, lakeFS, or a snapshot with a schema) before you debug a bad prediction.
3. Validate data at every boundary; skew between training and serving is a bug, not a distribution.
4. Prefer labels to proxies and proxies to raw input drift, and say which one an alert is based on.
5. Watch slices and business metrics, not only the aggregate model metric.
6. Treat every retrain as a deploy: gate it, shadow it, canary it, and keep the old version ready.
7. Keep one simple fallback model; complexity is a debt that must be serviced.

## Related

- 441 From Notebook to Pipeline
- 442 The Full Lifecycle
- 443 MLOps Maturity Levels
- 444 ML Technical Debt
- Long read: MLOps (notes/mlops.html)
- Syllabus: 12 MLOps
