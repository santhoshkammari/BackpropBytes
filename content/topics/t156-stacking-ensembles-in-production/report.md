# 156 — Stacking & ensembles in production

**Part:** 04 Classical Machine Learning > Trees & Ensembles > Stacking & ensembles in production
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What this topic is about

Three questions, one answer each:

1. **Stacking: when one ensemble isn't enough.** Bagging and boosting combine many copies of one kind of model. Stacking combines *different kinds* of models by learning how to weigh them.
2. **Ensembles in production.** A blend that scores better offline is also more models to serve, version, monitor and pay for. The engineering is the hard part.
3. **The pattern everyone uses.** Diverse base layer → out-of-fold meta-features → a small regularized meta-learner → calibration → one serving graph → shadow or canary → per-member monitoring.

The one-sentence version: an ensemble turns *model accuracy* into *a system*, and in production the system, not the accuracy, is what you operate.

## The ensemble ladder

Three ways to combine models, distinguished by what is combined and how:

- **Bagging** (bootstrap aggregating): same learner, many samples of the data, average. It cuts *variance*. Random forest is bagging plus feature subsampling.
- **Boosting**: same learner, many rounds, each fitted to the previous round's errors. It cuts *bias*. AdaBoost, GBM, XGBoost, LightGBM, CatBoost.
- **Stacking**: different learners, one meta-learner trained on their predictions. It exploits *heterogeneity*.

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Three panels. Bagging: one learner trained on bootstrap samples, averaged. Boosting: one learner fitted round after round on the residual, summed. Stacking: several different learners whose predictions feed a meta-learner.">
<text class="h" x="20" y="20">Bagging</text>
<text class="h" x="190" y="20">Boosting</text>
<text class="h" x="360" y="20">Stacking</text>
<rect class="bx" x="20" y="36" width="120" height="30" rx="5"/>
<text class="s" x="80" y="55" text-anchor="middle">sample 1</text>
<rect class="bx" x="20" y="76" width="120" height="30" rx="5"/>
<text class="s" x="80" y="95" text-anchor="middle">sample 2</text>
<rect class="bx" x="20" y="116" width="120" height="30" rx="5"/>
<text class="s" x="80" y="135" text-anchor="middle">sample k</text>
<rect class="bxa" x="20" y="170" width="120" height="34" rx="5"/>
<text class="s" x="80" y="192" text-anchor="middle">average</text>
<path class="ln" d="M80,66 V76 M80,106 V116 M80,146 V170"/>
<rect class="bx" x="190" y="36" width="120" height="30" rx="5"/>
<text class="s" x="250" y="55" text-anchor="middle">round 1</text>
<rect class="bx" x="190" y="76" width="120" height="30" rx="5"/>
<text class="s" x="250" y="95" text-anchor="middle">round 2</text>
<rect class="bx" x="190" y="116" width="120" height="30" rx="5"/>
<text class="s" x="250" y="135" text-anchor="middle">round t</text>
<rect class="bxa" x="190" y="170" width="120" height="34" rx="5"/>
<text class="s" x="250" y="192" text-anchor="middle">weighted sum</text>
<path class="ln" d="M250,66 V76 M250,106 V116 M250,146 V170"/>
<rect class="bx" x="340" y="36" width="60" height="30" rx="5"/>
<text class="s" x="370" y="55" text-anchor="middle">GBM</text>
<rect class="bx" x="410" y="36" width="60" height="30" rx="5"/>
<text class="s" x="440" y="55" text-anchor="middle">NN</text>
<rect class="bx" x="340" y="76" width="60" height="30" rx="5"/>
<text class="s" x="370" y="95" text-anchor="middle">linear</text>
<rect class="bx" x="410" y="76" width="60" height="30" rx="5"/>
<text class="s" x="440" y="95" text-anchor="middle">k-NN</text>
<rect class="bxa" x="340" y="170" width="130" height="34" rx="5"/>
<text class="s" x="405" y="192" text-anchor="middle">meta-learner</text>
<path class="ln" d="M400,106 V140 H405 V170"/>
<path class="ln" d="M370,106 V140 M440,106 V140"/>
</svg>
<figcaption>Bagging averages one learner over data resamples; boosting adds one learner over rounds; stacking learns how much to trust each different learner.</figcaption>
</figure>

A useful mental model: bagging and boosting reduce the error of a *homogeneous* family; stacking reduces the error left after you have several *heterogeneous* ones. The second is where the returns are small but reliable, and where the operational cost is real.

## Stacking: Wolpert's stacked generalization

Stacked generalization (Wolpert, 1992) reframes combination as learning. Split the data into levels:

- **Level 0**: models `h_1 … h_M` trained on the raw features `x`.
- **Level 1**: a meta-model `g` trained on `z = (h_1(x), …, h_M(x))`, the base models' *predictions*, with the same label `y`.

At inference:

```
ŷ = g( h_1(x), h_2(x), …, h_M(x) )
```

Wolpert's key point is that `g` must learn from predictions made by models that did **not** see the corresponding label, or `g` learns the training-set overfit, not generalizable signal. He used cross-validation to produce those predictions. Simple averaging and "pick the best model" are special cases of `g`.

Why this can beat a weighted average: `g` can be nonlinear and can condition on other things. In practice `g` is almost always kept simple (linear or logistic with regularization), because the level-1 matrix has few, highly correlated columns.

## The out-of-fold discipline

This is the single most important implementation detail, and the one most stacks get wrong.

**Construction.** For `k` folds:

1. For fold `k`, train each base model on the other `k-1` folds.
2. Predict fold `k` with those models.
3. Every row ends up with a prediction from a model that never saw it.

The result is the **out-of-fold (OOF) matrix** `Z`, shape `(n, M)`. Train the meta-learner on `(Z, y)`.

<figure class="dg">
<svg viewBox="0 0 500 210" role="img" aria-label="Left: rows of a data matrix split into five folds. Right: the out-of-fold prediction matrix, where the block for fold 2 is filled by the model trained without fold 2, so every row comes from a model that never saw it.">
<text class="h" x="20" y="20">5-fold OOF</text>
<rect class="bx" x="20" y="34" width="60" height="110"/>
<rect class="bxw" x="20" y="60" width="60" height="22"/>
<text class="s" x="50" y="76" text-anchor="middle">fold 2</text>
<text class="s" x="50" y="52" text-anchor="middle">fold 1</text>
<text class="s" x="50" y="100" text-anchor="middle">fold 3</text>
<text class="s" x="50" y="120" text-anchor="middle">fold 4</text>
<text class="s" x="50" y="138" text-anchor="middle">fold 5</text>
<text class="s" x="120" y="20">train on the other 4 folds</text>
<path class="la" d="M80,71 H140" marker-end="url(#t156oa)"/>
<rect class="bxa" x="150" y="34" width="150" height="110"/>
<text class="s" x="225" y="80" text-anchor="middle">h2 predicts fold 2</text>
<text class="s" x="225" y="100" text-anchor="middle">(h2 never saw it)</text>
<text class="m" x="225" y="126" text-anchor="middle">repeat for folds 1, 3, 4, 5</text>
<rect class="bxo" x="330" y="34" width="150" height="110"/>
<text class="s" x="405" y="70" text-anchor="middle">Z: n rows x M cols</text>
<text class="s" x="405" y="92" text-anchor="middle">every row honest</text>
<text class="s" x="405" y="114" text-anchor="middle">meta-learner trains</text>
<text class="s" x="405" y="136" text-anchor="middle">on Z, not on in-fold</text>
<path class="la" d="M300,89 H330" marker-end="url(#t156oa)"/>
<text class="m" x="20" y="180">In-fold predictions leak: the meta-learner sees rows the base model memorized.</text>
<defs><marker id="t156oa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Every row of the meta-feature matrix comes from a base model that never saw that row, which is what makes the meta-learner's score honest.</figcaption>
</figure>

**What goes wrong without it.** If you fit the base models on all data and then use their in-sample predictions as meta-features, a flexible base model (deep tree, `k=1` k-NN) looks near-perfect on the training rows. The meta-learner gives it all the weight, and on test data that weight is wrong. The stack's cross-validation score is also optimistic, so you ship it believing a number that does not hold. Scikit-learn's `StackingClassifier` uses exactly this OOF scheme: its `cv` defaults to 5-fold and the meta-features come from `cross_val_predict` (https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).

**Leakage hides in preprocessing, not just in the split.** If you scale or impute before the folds, statistics from the held-out fold leak into training. Put preprocessing inside a `Pipeline` that is fitted per fold. With grouped data (user, document, patient), the folds must be grouped too; with time series, they must be chronological. Random `KFold` on grouped rows produces OOF features that share a user with their own training data.

**Two subtleties of the standard API.**

- `StackingClassifier` refits the base estimators on all of `X` after generating OOF predictions (`refit=True` by default). The meta-learner was trained on fold-model predictions but at serving time sees full-data-model predictions. Usually harmless, occasionally a distribution shift worth checking.
- For binary classification, `predict_proba` gives two collinear columns, so the implementation drops the first one. `passthrough=True` adds the raw features to the meta-features; it can help, and it can also hand the meta-learner enough capacity to overfit.
- `cv="prefit"` accepts already-fitted base models. The docs warn that the user is responsible for them never having seen the data the meta-learner trains on.

## Breiman: stacked regressions and non-negativity

Breiman's 1996 paper ("Stacked regressions", *Machine Learning* 24:49–64, https://link.springer.com/article/10.1007/BF00117832) took Wolpert's idea and asked a sharper question: what should `g` be, and how should it be constrained?

His observations, in the language we would use now:

- Build level-1 data by cross-validation.
- Fit the meta-learner by least squares.
- **Constrain the weights to be non-negative.**

Why non-negative matters: base-model predictions are highly correlated. Unconstrained least squares on collinear columns produces large positive and negative coefficients that cancel on the training set but explode on new data. Non-negativity is a strong, cheap regularizer that matches the intuition that a blend is a weighted average, not a set of bets against each other. Breiman found stacked regressions with non-negative weights competitive with or better than selecting the single best model.

This is the ancestor of the modern recipe: OOF features + simple regularized meta-learner + non-negativity or L2.

## Feature-weighted linear stacking (FWL)

Sill, Takacs, Mackey and Lin (arXiv:0911.0460, https://arxiv.org/abs/0911.0460) generalized the meta-learner: instead of one global weight per base model, let each weight be a function of **meta-features** `f(x)` (things like number of ratings, item popularity, user activity):

```
ŷ = Σ_j v_j(f(x)) z_j        v_j(f) = Σ_k w_jk f_k
```

So the blend weight for model `j` depends on the example. It is still bilinear, so it can be solved by alternating least squares, or as one big linear system over the tensor products `z_j · f_k`.

On the Netflix data, with 24 meta-features, FWL improved test RMSE over plain linear stacking by **19.72 basis points**. Treating the meta-features as ordinary inputs to the meta-learner (rather than as weight multipliers) gained only **1 basis point**. The lesson: the useful form is *modulating the blend*, not *adding capacity to the meta-learner*. And like everything else in stacking, it requires OOF predictions, or the weights learn the base models' memorization.

## Multi-layer stacks: AutoGluon

AutoGluon-Tabular (arXiv:2003.06505, https://arxiv.org/abs/2003.06505) is the clearest public description of a production-grade stack, and its design choices are worth copying:

- **Multi-layer stacking with skip connections.** Layer 2 can see the raw features and all of layer 1's predictions; layer 3 sees everything before it. This is stacking applied recursively.
- **OOF predictions only for higher layers.** Every layer trains on predictions generated by models that did not see those rows.
- **Repeated k-fold bagging** as the base layer: the same model family trained on many folds and seeds, which stabilizes the OOF features.
- **Ensemble selection** at the output layer: greedy weighted selection from the pool of fitted models, rather than a single meta-model.

The paper's ablations matter more than the leaderboard: removing multi-layer stacking (`NoMultiStack`) is a large regression, and on the Otto Kaggle competition AutoGluon placed 23rd of 3505 within a 24-hour budget, beating 99% of human participants. The recipe is not exotic; it is careful OOF discipline plus a lot of bagging.

## The Netflix Prize: when one ensemble isn't enough

The Netflix Prize is the best-documented case of stacking hitting its ceiling and its cost at the same time.

- The dataset: 100,480,507 ratings, 17,770 movies, 480,189 users. The Grand Prize threshold was RMSE 0.8563 on the quiz set, a 10% improvement over Cinematch (https://en.wikipedia.org/wiki/Netflix_Prize).
- **BigChaos** (https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BigChaos.pdf) describes blending as a learning problem in its own right: more than 100 base predictors, trained sequentially to minimize the *blend* RMSE rather than each predictor's own RMSE, a non-linear "probe" blend followed by a linear "quiz" blend, and blends of blends. The stopping point of each predictor was chosen by the blend's error, not its own.
- **BellKor** (https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BellKor.pdf) describes the combined solution's blending layer: gradient-boosted trees over the base predictors' outputs, a non-negative linear blend, and neural-network blends.
- By the end, the winning blend combined **476 predictor sets** (the submission named ALL-476).

<figure class="dg">
<svg viewBox="0 0 500 230" role="img" aria-label="Two stages. Stage one: many diverse base models, each with its own RMSE, feed a blend whose RMSE is what gets optimized. Stage two: the blend itself becomes an input to another blend, so the final entry has hundreds of models and one prediction per user-item pair.">
<text class="h" x="20" y="20">One model</text>
<text class="h" x="200" y="20">One blend</text>
<text class="h" x="380" y="20">Blend of blends</text>
<rect class="bx" x="20" y="36" width="110" height="26" rx="4"/>
<text class="s" x="75" y="53" text-anchor="middle">matrix factor.</text>
<rect class="bx" x="20" y="70" width="110" height="26" rx="4"/>
<text class="s" x="75" y="87" text-anchor="middle">neighborhood</text>
<rect class="bx" x="20" y="104" width="110" height="26" rx="4"/>
<text class="s" x="75" y="121" text-anchor="middle">GBDT</text>
<rect class="bx" x="20" y="138" width="110" height="26" rx="4"/>
<text class="s" x="75" y="155" text-anchor="middle">RBM, k-NN …</text>
<rect class="bxa" x="180" y="70" width="120" height="60" rx="5"/>
<text class="s" x="240" y="95" text-anchor="middle">linear blend</text>
<text class="s" x="240" y="113" text-anchor="middle">optimize blend RMSE</text>
<rect class="bxa" x="350" y="70" width="130" height="60" rx="5"/>
<text class="s" x="415" y="95" text-anchor="middle">nonlinear probe</text>
<text class="s" x="415" y="113" text-anchor="middle">+ linear quiz blend</text>
<path class="la" d="M130,49 H155 V90 H180" marker-end="url(#t156ca)"/>
<path class="la" d="M130,83 H180" marker-end="url(#t156ca)"/>
<path class="la" d="M130,117 H180" marker-end="url(#t156ca)"/>
<path class="la" d="M130,151 H155 V112 H180" marker-end="url(#t156ca)"/>
<path class="la" d="M300,100 H350" marker-end="url(#t156ca)"/>
<text class="m" x="20" y="190">Base models get better one at a time. The blend gets better by adding models and by learning the weights.</text>
<text class="m" x="20" y="210">Final entry: 476 predictor sets. One prediction per user-item pair.</text>
<defs><marker id="t156ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The Netflix blend optimized the blend's own error, then stacked blends on blends; the final system was hundreds of models deep.</figcaption>
</figure>

What the competition shows about "when one ensemble isn't enough": the last several percent came mostly from *combining*, not from new modelling ideas. It also shows the cost. A 476-model blend is 476 things to train, serve and debug per prediction. The research answer and the production answer diverge exactly here.

## Ensembles in production: what actually breaks

Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (NIPS 2015, https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf), is the standard text for this. The relevant points:

- **The CACE principle**: "Changing Anything Changes Everything." In an ensemble, improving one component can make the whole system worse, because the meta-learner's weights were fitted to the old component's errors. Never assume a base-model upgrade is monotone; re-evaluate the stack.
- **Entanglement**: the ensemble's members and the blend are coupled through the meta-learner. Retraining one member silently invalidates the weights.
- **Correction cascades**: fixing a weak model by stacking another model on top, which then needs its own fix. Stacks grow by accretion.
- **Undeclared consumers**: other teams read the ensemble's output; changing it breaks them silently.
- **Unstable data dependencies**: a base model that consumes a feature whose distribution moves can degrade without any code change.
- **Feedback loops**: the ensemble's decisions change the data it is trained on next.

The paper's summary line is the right one for this topic: ML systems are cheap to build and expensive to own, and ensembles multiply ownership.

## Latency, cost and the shape of the serving graph

An ensemble is a dataflow graph, and in production the graph is the unit of deployment.

**Latency.** If base models run in parallel, the ensemble's latency is roughly `max(model latency) + meta-learner latency + overhead`. That is good news for the mean and bad news for the tail: the slowest member sets the P95, and one model with a fat tail poisons the whole request. Mitigations: a per-model timeout with a fallback prediction, hedged requests, or caching the expensive members. The meta-learner itself is microseconds; the base layer is the entire budget.

**Cost.** Compute cost is the sum over members. A 10-model stack that gains 0.3% accuracy can cost 10× the inference. Do the arithmetic before the blend ships.

**Where to put the graph.**

- **Inside one serving process**: Triton's model ensembles let you declare a DAG of models (preprocessing, base models, postprocessing) and the server schedules the steps, so you avoid a network hop per member (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/server_guide/model_pipelines.html).
- **As one exported artifact**: compile the whole stack to ONNX and serve it with ONNX Runtime, which applies graph optimizations and picks execution providers per hardware (https://onnxruntime.ai/docs/). Fewer moving parts, less flexibility.
- **As an orchestrated service**: a Python service calling each member. Most flexible, most latency, most failure modes.

**The pattern everyone uses** is a hybrid: base models as independently deployed services (or one Triton ensemble), a thin meta-learner service, and a decision layer on top.

<figure class="dg">
<svg viewBox="0 0 500 260" role="img" aria-label="A serving graph. Features come from a feature store. Three base models score in parallel, a meta-learner combines them, a calibration step fixes the probabilities, a threshold makes the decision. Logs from every stage feed monitoring, which compares live distributions to training.">
<text class="h" x="20" y="20">Serving graph</text>
<rect class="bx" x="20" y="40" width="90" height="34" rx="5"/>
<text class="s" x="65" y="62" text-anchor="middle">feature store</text>
<rect class="bx" x="140" y="30" width="90" height="26" rx="4"/>
<text class="s" x="185" y="47" text-anchor="middle">GBM</text>
<rect class="bx" x="140" y="64" width="90" height="26" rx="4"/>
<text class="s" x="185" y="81" text-anchor="middle">NN</text>
<rect class="bx" x="140" y="98" width="90" height="26" rx="4"/>
<text class="s" x="185" y="115" text-anchor="middle">linear</text>
<rect class="bxa" x="260" y="54" width="90" height="46" rx="5"/>
<text class="s" x="305" y="74" text-anchor="middle">meta-</text>
<text class="s" x="305" y="92" text-anchor="middle">learner</text>
<rect class="bxa" x="380" y="54" width="100" height="46" rx="5"/>
<text class="s" x="430" y="74" text-anchor="middle">calibrate</text>
<text class="s" x="430" y="92" text-anchor="middle">+ threshold</text>
<path class="la" d="M110,57 H140" marker-end="url(#t156sa)"/>
<path class="la" d="M110,77 H140" marker-end="url(#t156sa)"/>
<path class="la" d="M110,97 H140" marker-end="url(#t156sa)"/>
<path class="la" d="M230,43 H245 V70 H260" marker-end="url(#t156sa)"/>
<path class="la" d="M230,77 H260" marker-end="url(#t156sa)"/>
<path class="la" d="M230,111 H245 V84 H260" marker-end="url(#t156sa)"/>
<path class="la" d="M350,77 H380" marker-end="url(#t156sa)"/>
<rect class="bxw" x="140" y="160" width="340" height="70" rx="5"/>
<text class="s" x="310" y="182" text-anchor="middle">monitoring: per-member output drift, disagreement,</text>
<text class="s" x="310" y="200" text-anchor="middle">final score drift, calibration, latency per stage</text>
<text class="s" x="310" y="218" text-anchor="middle">joined to outcomes when labels arrive</text>
<path class="ln dash" d="M305,100 V160"/>
<path class="ln dash" d="M430,100 V160"/>
<defs><marker id="t156sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Base models score in parallel, the meta-learner combines, calibration and a threshold decide, and every stage logs what monitoring needs.</figcaption>
</figure>

## Versioning: the ensemble is a tuple of versions

A model registry is not optional once there is more than one model. The unit you version is not a model but the **tuple**:

```
ensemble_version = (base_1@v, base_2@v, …, meta@v, calibration@v, feature_set@v)
```

Rules that follow:

- Pin every member by immutable version; never resolve "latest" at serving time.
- Store the meta-learner's training data (the OOF matrix) with the artifact, or you cannot reproduce or audit the weights.
- One component upgrade is a *new ensemble*, re-evaluated end to end. This is the CACE principle applied to release management.
- Keep the previous tuple deployable for rollback.

Feature stores (Feast, https://docs.feast.dev/) exist for the other half of the problem: the same feature definitions served offline for training and online for inference, with **point-in-time correctness** so a training row only sees feature values that existed at that row's timestamp. Without it, a stack's OOF features can look excellent because a feature was backfilled from the future.

Uber's Michelangelo (https://www.uber.com/blog/michelangelo-machine-learning-platform/) is one early public blueprint of the whole pattern: a feature store of about 10,000 features shared across teams, a versioned model repository, the same models served online and offline, P95 latency under 5 ms when features come from memory and under 10 ms when they must be fetched from Cassandra, hundreds of thousands of predictions per second, and monitoring that joins predictions to eventual outcomes. An ensemble is a small extra node in a graph like that; the graph is what makes it operable.

## Monitoring, drift and rollback

Chip Huyen's treatment of data distribution shifts (https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html) gives the vocabulary:

- **Covariate shift**: `P(x)` moves, `P(y|x)` stays. A base model's inputs drift.
- **Label shift**: `P(y)` moves.
- **Concept drift**: `P(y|x)` moves, which is the one no amount of input monitoring catches directly.

For an ensemble specifically:

- Monitor **each member**, not just the blend. The meta-learner compensates for a broken member and hides it; the blend's accuracy can stay flat while one member's outputs become constant.
- Monitor **disagreement** between members. Rising disagreement is an early warning before the blend's accuracy moves.
- Monitor the **final score distribution** and the **calibration** (reliability curve) on any labeled slice you can get.
- Monitor **latency per stage**, since the tail of one member is the tail of the request.
- Join predictions to **outcomes when labels arrive** (delayed conversion, human review) to get real accuracy, not proxies.

Rollout follows the standard release patterns: **shadow mode** (the new stack scores in parallel, changes nothing), then **canary** (a small slice of traffic, https://martinfowler.com/bliki/CanaryRelease.html), then full. A canary of an ensemble should compare not only the final metric but per-member behavior, or you learn that it is worse without learning why.

## Calibration: the blend is not automatically a probability

A stacked score is a number, not a probability. The meta-learner optimizes whatever loss you gave it; if that is log loss, it is calibrated in-sample but can drift out of calibration on new data. If it is AUC or a ranking objective, it is not calibrated at all.

From scikit-learn's calibration guide (https://scikit-learn.org/stable/modules/calibration.html):

- Random forests tend to be **under-confident** near 0 and 1 and push scores toward the middle; the reliability curve is sigmoid-shaped.
- **Platt scaling** (logistic fit on scores) is parametric and works with little data.
- **Isotonic regression** is non-parametric and needs roughly a thousand or more samples to be stable; with fewer it overfits.
- **Temperature scaling** rescales logits; it leaves the argmax unchanged, so accuracy does not move, but the probabilities (and every threshold on them) do.

If anything downstream uses a threshold (a fraud cutoff, a routing decision), calibrate after the meta-learner and verify the threshold on held-out data.

## Cheap ensembles: the alternatives to a stack

Often the right production answer is "get ensemble-like accuracy at single-model cost". The main patterns:

- **Distillation** (Hinton, Vinyals, Dean, arXiv:1503.02531): train one student on the ensemble's softened outputs. Inference cost returns to one model; you keep most of the accuracy and lose the diversity that made the ensemble robust.
- **Weight averaging / SWA** (Izmailov et al., arXiv:1803.05407): average the weights of several SGD iterates at the end of training. One model, no extra inference cost, wider optima.
- **Snapshot ensembles** (Huang et al., arXiv:1704.00109): cyclic learning rates, save the snapshots at each cycle's minimum, ensemble them (or average their weights). One training run, `M` models for free.
- **Model soups** (Wortsman et al., arXiv:2203.05482): average the weights of models fine-tuned with different hyperparameters. Improves accuracy and robustness with no inference cost.

The trade-off is explicit: a stack buys accuracy with *serving complexity*; these methods buy most of the accuracy with *training complexity*. For a latency-bound product, the second is usually the better trade.

## A practical playbook

1. **Start with one strong model and a baseline.** Measure it honestly. An ensemble is a complexity loan you repay in operations.
2. **Build the diverse base layer**: different inductive biases (GBM, linear, NN, k-NN), not ten copies of LightGBM.
3. **Generate OOF predictions with the same folds, pipelines and grouping rules you would use for evaluation.** No preprocessing outside the fold.
4. **Use a small meta-learner**: non-negative least squares, or L2 logistic regression. Add `passthrough` or FWL-style meta-features only if measured.
5. **Evaluate the stack against the best single model on the same honest split, with a variance estimate.** A 0.2% gain inside the noise is not a gain.
6. **Price it**: p95 latency, cost per 1k requests, number of services, number of on-call failure modes.
7. **Calibrate** if any decision depends on the score.
8. **Package** as one graph (Triton ensemble or ONNX) or one pinned tuple of versions.
9. **Shadow, then canary, then roll out**, comparing per-member behavior.
10. **Monitor members, disagreement, final score, calibration and latency.** Retrain triggers come from those, not from a calendar.

Rule #40 of Google's Rules of ML is blunt about the default: "Keep ensembles simple." The rest of the guide (https://developers.google.com/machine-learning/guides/rules-of-ml) is about training-serving skew, feature logging and a policy layer, which matter more for the blend's real accuracy than the choice of meta-learner.

## Common mistakes, collected

- Meta-features from in-fold predictions. The stack looks great and generalizes badly.
- Preprocessing fitted before the fold split.
- `KFold` on grouped or temporal data.
- A meta-learner with more capacity than the base layer (deep meta-model, many raw features via `passthrough`).
- Unconstrained weights on collinear predictions.
- Comparing the stack against a weak baseline and calling it a win.
- Shipping the stack without per-member monitoring, so a member's silent failure is invisible.
- Forgetting that the fold models and the served models are different objects.
- Letting the ensemble grow by accretion, one correction cascade at a time, with no owner of the graph.

## Recall

1. What are the two levels of a stack, and what does each learn?
2. Why must the meta-features be out-of-fold?
3. Why did Breiman constrain the blend weights to be non-negative?
4. What did FWL add, and what did it gain on Netflix?
5. What does the Netflix Prize show about the cost of ensembles?
6. Name three things a production ensemble needs that an offline blend does not.

<details><summary>Answers</summary>

1. Level 0 models learn from raw features; the level-1 meta-learner learns how to combine their predictions.
2. Otherwise the meta-learner sees predictions from models that memorized those rows, so it learns to trust overfit models and its score is optimistic.
3. Base predictions are highly correlated; unconstrained least squares gives large cancelling weights that do not generalize. Non-negativity is a cheap, strong regularizer consistent with averaging.
4. Weights that vary per example as a function of meta-features (weight multipliers, not extra inputs). 24 meta-features gained 19.72 basis points of test RMSE over linear stacking; meta-features as plain inputs gained only 1 basis point.
5. The winning blend had 476 predictor sets: the last gains came from combining, and the result is expensive to serve. Research accuracy and production cost diverge.
6. Any three of: versioned components (a pinned tuple), a serving graph, calibration, per-member monitoring, drift detection, shadow/canary rollout, latency and cost budgets, rollback.

</details>

## Sources

- Wolpert, "Stacked generalization", *Neural Networks* 5(2):241–259 (1992).
- Breiman, "Stacked regressions", *Machine Learning* 24:49–64 (1996): https://link.springer.com/article/10.1007/BF00117832
- Sill, Takacs, Mackey, Lin, "Feature-Weighted Linear Stacking" (2009): https://arxiv.org/abs/0911.0460
- scikit-learn, "Stacking" user guide and `StackingClassifier` API: https://scikit-learn.org/stable/modules/ensemble.html#stacking
- Erickson et al., "AutoGluon-Tabular" (2020): https://arxiv.org/abs/2003.06505
- BellKor, "The BellKor Solution to the Netflix Grand Prize" (2009): https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BellKor.pdf
- BigChaos, "The BigChaos Solution to the Netflix Grand Prize" (2009): https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BigChaos.pdf
- Netflix Prize overview: https://en.wikipedia.org/wiki/Netflix_Prize
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems" (2015): https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf
- Uber, "Meet Michelangelo: Uber's Machine Learning Platform": https://www.uber.com/blog/michelangelo-machine-learning-platform/
- Feast feature store docs: https://docs.feast.dev/
- NVIDIA Triton model pipelines: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/server_guide/model_pipelines.html
- ONNX Runtime docs: https://onnxruntime.ai/docs/
- Chip Huyen, "Data distribution shifts and monitoring" (2022): https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html
- scikit-learn, "Probability calibration": https://scikit-learn.org/stable/modules/calibration.html
- Martin Fowler, "Canary Release": https://martinfowler.com/bliki/CanaryRelease.html
- Google, "Rules of Machine Learning": https://developers.google.com/machine-learning/guides/rules-of-ml
- Hinton, Vinyals, Dean, "Distilling the Knowledge in a Neural Network" (2015): https://arxiv.org/abs/1503.02531
- Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization" (2018): https://arxiv.org/abs/1803.05407
- Huang et al., "Snapshot Ensembles" (2017): https://arxiv.org/abs/1704.00109
- Wortsman et al., "Model soups" (2022): https://arxiv.org/abs/2203.05482
