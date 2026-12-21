# 118 — What ML is

**Part:** 04 Classical Machine Learning
**Section:** Foundations & the End-to-End Workflow
**Status:** done
**Method:** long read in the same section → primary sources and docs → cross-check

## The short version

Machine learning is the study of programs that improve at a task from experience, instead of
following rules a person wrote by hand. Three ideas carry the whole field:

1. **Learning is fitting a function to data.** You have examples `(x, y)` and you search a space of
   candidate functions for one that predicts `y` from `x` well.
2. **What matters is generalization, not memory.** The model must do well on examples it never saw.
   Training performance is only a means to that end.
3. **Every learner needs an inductive bias.** With finite data, infinitely many functions fit
   perfectly. Something must prefer one over another. That preference is the bias, and it is why
   different algorithms disagree.

Everything else in the topic is vocabulary, taxonomy, and engineering built on those three.

## What ML actually is

### The historical line

- **Turing (1950)** ended "Computing Machinery and Intelligence" with the idea of a *child machine*:
  instead of programming an adult mind, build a child and educate it. That is learning as the route
  to intelligence, written before the term existed. [Turing 1950]
- **Samuel (1959)** wrote a checkers program that improved by playing, and coined *machine learning*
  for the field. His point was economic: let the computer learn from experience and you no longer
  hand-code every detail. [Samuel 1959]
- **The statistical turn (1990s).** Statistical learning theory put learning on a formal footing:
  risk, capacity, uniform convergence. Vapnik's *The Nature of Statistical Learning Theory* (1995)
  is the canonical statement. The question changed from "can a machine learn?" to "how many samples
  do we need for this guarantee?"

### The working definition

The definition most courses use is Mitchell's:

> A computer program is said to **learn** from experience **E** with respect to some class of tasks
> **T** and performance measure **P**, if its performance at tasks in T, as measured by P, improves
> with experience E. [Mitchell 1997, p. 2]

Each letter is a design decision:

| Letter | Meaning | Spam example |
|---|---|---|
| T | the task | label an email spam or not |
| P | the measure | accuracy, or F1 if spam is rare |
| E | the experience | 10,000 emails a person labeled |

The same task with a different P is a different learning problem. Accuracy on a 1% spam stream
rewards the model that always says "not spam"; recall or F1 does not. Choosing P is part of the
problem, not an afterthought.

### The formal version

Let `X` be the input space and `Y` the output space. A model is a function `f_θ : X → Y` from a
hypothesis class `H`, with parameters `θ`. A loss `L(ŷ, y)` scores one prediction. The true risk is

```
R(θ) = E_(x,y)~P [ L(f_θ(x), y) ]
```

which we cannot compute because `P` is unknown. We only have a sample and minimize the empirical risk

```
R̂(θ) = (1/n) Σ_i L(f_θ(x_i), y_i)
```

The gap between `R̂` and `R` is the thing the field worries about. Training minimizes `R̂`; science is
making sure `R` follows. [Vapnik 1995; Goodfellow et al. 2016, ch. 5]

### Why it works at all: the i.i.d. assumption

The usual assumption is that examples are drawn **independently** from the same distribution
(`i.i.d.`). It buys you a bridge from sample to population: the empirical average converges to the
expectation. Break it and the bridge falls:

- **Temporal data:** rows are correlated through time. A random split trains on next month to
  predict last month. Fix: split by time.
- **Grouped data:** many rows per customer or patient. Fix: split by entity.
- **Distribution shift:** the world changes after deployment. Fix: monitor, and retrain.

This is why data leakage is such a serious bug: it is a quiet violation of the assumption that the
test set is "unseen".

### Learning is optimization plus a search space

A concise way to see training:

```
choose H (the shape of the model)
choose L (what "wrong" costs)
minimize R̂(θ) over θ ∈ H        # usually by gradient descent
pick the θ with the best held-out performance
```

Two knobs live outside the optimization: `H` and `L`. Choosing `H` is model selection; choosing `L`
is choosing what you actually care about. The optimizer only does the inner job.

### Inductive bias is not a flaw

There are infinitely many functions that pass through a finite set of points. Pure consistency with
the data cannot pick one, so every learner brings a preference: linear models prefer straight
boundaries, trees prefer axis-aligned cuts, neural networks prefer compositions of simple
functions, k-NN prefers "nearby points have nearby labels". That is the **inductive bias**, "the set
of assumptions that the learner uses to predict outputs of given inputs that it has not
encountered". [Wikipedia, *Inductive bias*; Mitchell 1980]

Without a bias there is no generalization, only lookup. With the wrong bias, more data does not help.

### The no free lunch theorem

Wolpert (1996) for learning, Wolpert and Macready (1997) for optimization: averaged over *all*
possible objective functions (or target functions), every search or learning algorithm has the same
expected performance. There is no universally best algorithm.

Careful reading matters. It does not say all algorithms are equal on your problem. It says the
average over all possible problems hides all differences, and real problems are not drawn
uniformly from "all possible problems": they have structure. The theorem's practical message is
exactly that: you must exploit the structure of your problem, and you cannot skip model selection
by quoting a blog post. [Wolpert & Macready 1997; Domingos 2012]

## The three families

The classic split is by **what evidence you have**, not by what algorithm you use. The formulation
as supervised / unsupervised / reinforcement appears in every textbook and is how the three
paradigm boxes on Wikipedia's ML page are drawn. [Russell & Norvig 2020, ch. 19; Sutton & Barto 2018]

| Family | Evidence | Goal | Main tasks | Typical metric |
|---|---|---|---|---|
| Supervised | `(x, y)` pairs | predict `y` for new `x` | classification, regression | accuracy, F1, MAE, RMSE |
| Unsupervised | `x` only | find structure | clustering, dimensionality reduction, density estimation, anomaly detection | silhouette, reconstruction error |
| Reinforcement | reward from an environment | maximize return | control, games, robotics, alignment | cumulative reward |

### Supervised learning

The mapping `f: X → Y` is learned from labeled examples. If `Y` is a finite set of classes it is
**classification**; if `Y` is numeric it is **regression**. The same data can support both: "is this
email spam?" is classification, "how spammy is it, 0 to 1?" is regression.

The API of supervised learning is the one scikit-learn teaches:

```python
X, y = load_data()            # X: (n_samples, n_features), y: (n_samples,)
X_train, X_test, y_train, y_test = train_test_split(X, y)
model.fit(X_train, y_train)    # learn parameters
model.predict(X_test)         # generalize
```

Supervised learning is the workhorse of applied ML because most business questions already come
with a label somewhere in a database: did the customer churn, was the claim fraudulent, did the ad
get clicked. Its limit is the label: someone must pay to produce `y`, and label errors are learned
as faithfully as signal.

### Unsupervised learning

No labels. The algorithm is asked to summarize structure. The three tasks that matter:

- **Clustering** groups points by similarity (k-means, hierarchical, DBSCAN). The answer is not
  "the truth", it is "a grouping under this notion of distance". Different distance, different
  clusters.
- **Dimensionality reduction** finds a low-dimensional representation that keeps meaningful
  structure (PCA, t-SNE, autoencoders). Useful for compression, visualization and denoising.
- **Anomaly detection / density estimation** learns what "normal" looks like and flags deviations
  (fraud, defects, intrusions).

The honest weakness: without labels, nothing anchors the structure to what you care about. Clusters
may split by file length instead of topic. Evaluation is also harder: there is no y_test to score
against.

### Reinforcement learning

An **agent** observes a **state**, takes an **action**, and the **environment** returns a **reward**
and a next state. The goal is a **policy** `π(a|s)` that maximizes expected return, the
discounted sum of rewards. [Sutton & Barto 2018]

The central tension is **exploration vs exploitation**: the agent must try new actions to discover
better ones while still cashing in on what it knows. RL is the right frame when the data is a
trajectory of decisions, not a table of examples: games, robotics, resource allocation, and (through
RLHF) language-model alignment. It is usually the hardest of the three to get working because the
reward is often delayed, sparse or misspecified.

### The borders are porous

- **RLHF** starts with supervised fine-tuning and then uses reward-model + RL (InstructGPT).
  [Ouyang et al. 2022]
- **Imitation learning** is supervised learning on an expert's actions.
- **Self-play** generates its own supervised data inside an RL loop (AlphaGo, AlphaZero).
- **Clustering then labeling** is unsupervised followed by supervised.

The taxonomy is a map of the evidence, not a set of walls.

## The modern paradigms: beyond the three families

Three-family taxonomy was built for a world where data was a table and labels were the expensive part.
The 2010s changed what was expensive: compute and unlabeled data became abundant, human labels stayed
scarce. New paradigms describe what people actually do.

### Semi-supervised learning

Use a small labeled set and a large unlabeled set together. The intuition is that unlabeled data
reveals the shape of the distribution: if classes form clusters, a few labels can name the clusters.

- **Pseudo-labeling:** train on labeled data, predict the unlabeled data, add the confident
  predictions as labels, repeat.
- **Consistency regularization:** the same input under two augmentations should get the same
  prediction.
- **FixMatch** combines both: keep a pseudo-label only if the model is confident on a weakly
  augmented image, then train to match it on a strongly augmented version. Reported 94.93%
  on CIFAR-10 with 250 labels and 88.61% with 40 (four per class). [Sohn et al. 2020]

Use it when labels are expensive and unlabeled data is cheap: medical imaging, satellite, legal and
support text.

### Self-supervised learning

Manufacture the label from the data itself. No human is in the loop:

- **Language:** predict the next token (GPT) or a masked token (BERT). The text provides both input
  and label. BERT pre-trained on unlabeled text and fine-tuned with one extra layer beat task-specific
  models on eleven NLP tasks. [Devlin et al. 2019]
- **Vision:** predict missing patches (MAE), or match an image to its caption. CLIP trained on
  400 million image–text pairs and matched ResNet-50 on ImageNet zero-shot, without ImageNet's
  1.28 million labeled training images. [Radford et al. 2021]
- **Contrastive:** two views of the same thing should be close, different things far (SimCLR, MoCo).

This is the paradigm behind foundation models: the bottleneck moves from labeling to raw data and
compute. Some researchers still classify self-supervised learning as a form of unsupervised learning;
the distinction is that the loss is built from the data's own structure rather than from human
judgment. [Wikipedia, *Self-supervised learning*]

### The rest of the zoo

| Paradigm | Idea | One-line example |
|---|---|---|
| Transfer learning | reuse a model trained on one task for another | fine-tune ImageNet features |
| Few-shot / zero-shot | generalize from a handful of examples or instructions | a prompt with 3 examples |
| Meta-learning | learn the learning algorithm | learn an initialization that adapts fast |
| Multimodal | learn across text, image, audio jointly | CLIP, captioning |
| Active learning | choose which examples to label next | label the uncertain ones |
| Online learning | update as data streams | recommender systems |
| Weak supervision | noisy or indirect labels | rules, heuristics, distant labels |

### Generative models and the RLHF sandwich

A **discriminative** model learns `P(y|x)`; a **generative** model learns `P(x)` or `P(x, y)` and can
sample new data (VAEs, GANs, diffusion, autoregressive transformers). Modern LLM training is the whole
taxonomy at once: self-supervised pre-training, supervised fine-tuning on demonstrations, a reward
model trained on human comparisons, and RL (often PPO) against that reward. [Ouyang et al. 2022]

## The vocabulary that ties it all together

| Term | Symbol / API | Meaning | Spam filter |
|---|---|---|---|
| Instance / example | `x_i` | one row | one email |
| Feature | `X` column | a measured property | "contains 'free'" |
| Feature matrix | `X : (n, d)` | n examples, d features | 10k emails × 500 words |
| Label / target | `y : (n,)` | the answer | spam / not spam |
| Model / hypothesis | `f_θ` | a function from X to Y | logistic regression |
| Parameter | `θ` | learned from data | word weights |
| Hyperparameter | constructor arg | set before training | `C`, `max_depth` |
| Loss | `L(ŷ, y)` | per-example wrongness | cross-entropy |
| Objective | | what the optimizer minimizes | `R̂ + λ‖θ‖²` |
| Metric | | what humans care about | F1, precision@k |
| Training set | | used to fit | 60% |
| Validation set | | used to tune | 20% |
| Test set | | used once, at the end | 20% |
| Generalization | | performance on unseen data | F1 on test |
| Overfitting | | low train error, high test error | memorized emails |
| Underfitting | | high train and test error | a constant model |
| Inductive bias | | preferences before seeing data | axis-aligned splits |
| Capacity | | how complex `H` can get | number of leaves |
| Regularization | | penalty that lowers capacity | L2, early stopping, dropout |

### The pairs people confuse

- **Parameter vs hyperparameter.** A parameter is *learned* (`coef_`, `tree_.threshold`). A
  hyperparameter is *chosen* (`n_estimators`, `max_depth`, learning rate). In scikit-learn,
  constructor arguments are called parameters in the API but are "often called hyper-parameters in
  the literature"; learned state is stored in attributes that end with an underscore. [scikit-learn
  docs]
- **Loss vs metric.** Loss must be differentiable-ish and is what training optimizes. Metric is what
  you report. They can disagree: cross-entropy can improve while F1 falls. Optimize a proxy, but
  watch the metric.
- **Objective vs metric.** Zinkevich's distinction: a metric is any number the system reports; the
  objective is the one number the algorithm optimizes. [Zinkevich, *Rules of ML*]
- **Model vs algorithm.** The algorithm is the procedure (`fit`), the model is the result (the
  fitted object). People say "model" for both; the difference matters when you debug.

### The estimator API

scikit-learn made one protocol cover almost everything:

```
estimator.fit(X, y)        # learn
estimator.predict(X)       # predict
transformer.transform(X)   # change representation
pipeline.fit / predict    # chain them, and prevent leakage
```

`X` is `(n_samples, n_features)`; `y` is 1-D, one entry per row. For unsupervised tasks `y` is
omitted. That single convention is why a scaler, a PCA and a classifier can be swapped inside a
grid search. [scikit-learn, *Getting Started*]

### The workflow words

- **Train / validation / test.** Fit on train, tune on validation, report once on test.
- **Cross-validation.** Rotate the validation fold so every row is validated once (k-fold).
- **Baseline.** The dumbest credible predictor. A model that does not beat it is not progress.
- **Error analysis.** Read the mistakes, group them, fix the data or the features.
- **Data leakage.** Information at training time that will not exist at prediction time.
- **Distribution shift / drift.** `P(x, y)` changes after deployment.

## When NOT to use ML

The best ML engineers say "we do not need ML for this" quickly. ML is a tool with a cost, and the
cost is easy to hide.

### Use a rule, a query or a lookup instead when

- **The rule is exact and known.** A blacklist domain check, a tax table, a hard transaction limit.
  A hash lookup is microseconds, 100% accurate on its own terms, and does not degrade silently.
  Wrapping it in a model buys noise, latency and a debugging problem.
- **The problem is deterministic.** If the same input must always give the same output and the
  mapping is specified, code it.
- **A SQL query answers it.** "How many orders last month" is not a learning problem.
- **Nobody can act on the prediction.** A model whose output reaches a dashboard nobody reads is an
  expensive screensaver.

Zinkevich's first rule says it directly: *don't be afraid to launch a product without machine
learning*. The third says choose ML over a *complex* heuristic, not over a simple one: a simple
heuristic first, ML once you have data and the heuristic is unmaintainable. [Zinkevich]

### Use ML only when the pattern is real and learnable

Ask before starting:

1. **Do we have enough data?** Hundreds of labeled examples for a simple tabular task, thousands
   for hard ones. "Enough" is relative to `d` and to the noise, not an absolute number.
2. **Is there signal?** If `x` and `y` are unrelated, a model will still fit the training set. Check
   with a baseline and with a simple feature-`y` comparison.
3. **Is the distribution stable enough?** If the world changes every week, your model is stale every
   week. Budget for retraining or do not deploy.
4. **Can we serve and monitor it?** A model is a service: features at serving time, latency,
   versioning, drift alarms, an owner. Sculley et al. call this the hidden technical debt of ML
   systems, and the model code is a small part of the box.
5. **Does regulation or safety require an explanation or a guarantee?** If a wrong answer is catastrophic
   or a human must be able to audit every decision, a rule or a human process may be the right tool,
   or a hybrid with a fallback.
6. **What is the cost of a mistake?** False negatives in cancer screening and false positives in
   email spam are not the same problem. Sometimes the honest answer is "the asymmetric costs are
   not worth it".

### The hybrid is usually right

Production systems are rarely pure ML. Rules handle the clear cases (blacklisted sender, over-limit
transaction, legally required checks); the model handles the ambiguous middle. That is not a
compromise, it is good design: the rule is auditable and the model earns its keep where the rule
runs out.

### The other "not ML" mistakes

- **Not using statistics.** A/B test, confidence interval, power analysis. Many ML questions are
  inference questions.
- **Using ML for a causal question.** "Will this discount reduce churn?" is causal. A predictive
  model answers "who will churn", not "what would happen if". [Breiman 2001 is about the two
  cultures; causal inference is its own field]
- **Building before the baseline.** Always have the constant model and the one-feature rule.

## The mental model to keep

```
a learned model = a bias (H) + a loss (L) + an optimizer + data
a good model   = all of that, plus a validation scheme that mirrors deployment
```

The rest of classical ML is filling in the details of `H` (linear models, trees, k-NN, SVMs,
ensembles), `L` (cross-entropy, squared error, hinge), and the optimizer (closed form, SGD, boosting).

## Diagrams

### The generalization U-curve

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Error against model complexity. Training error keeps falling. Test error is high at the left (underfitting, high bias), lowest in the middle, and high again at the right (overfitting, high variance).">
<text class="h" x="20" y="22">The generalization U-curve</text>
<line class="ln" x1="60" y1="40" x2="60" y2="230"/>
<line class="ln" x1="60" y1="230" x2="456" y2="230"/>
<text class="s m" x="20" y="40">error</text>
<text class="s m" x="456" y="252" text-anchor="end">model complexity →</text>
<path class="la" d="M62,70 C140,150 260,200 450,214"/>
<path class="lw" d="M62,120 C140,205 210,208 260,180 C320,146 390,80 450,56"/>
<line class="gr dash" x1="250" y1="40" x2="250" y2="228"/>
<text class="s ok" x="250" y="36" text-anchor="middle">sweet spot</text>
<text class="s wa" x="80" y="190">underfit</text>
<text class="s m" x="80" y="208">high bias</text>
<text class="s wa" x="400" y="120" text-anchor="middle">overfit</text>
<text class="s m" x="400" y="138" text-anchor="middle">high variance</text>
<text class="s ac" x="440" y="206" text-anchor="end">train</text>
<text class="s" x="440" y="70" text-anchor="end">test</text>
<text class="s m" x="20" y="272">test error ≈ bias² + variance + noise</text>
</svg>
<figcaption>More capacity lowers training error forever, but test error turns up once the model starts memorizing noise.</figcaption>
</figure>

### The paradigm map

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Map of ML paradigms. The three classic families split by evidence: labels for supervised, no labels for unsupervised, reward for reinforcement. A dashed band below shows modern paradigms that blur the split: semi-supervised, self-supervised, transfer learning and RLHF.">
<defs><marker id="p118r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="130" y="10" width="220" height="34" rx="5"/>
<text x="240" y="32" text-anchor="middle">ML: learn f from data</text>
<path class="ln" d="M240,44 V58 H80 V86" marker-end="url(#p118r2a)"/>
<path class="ln" d="M240,58 V86" marker-end="url(#p118r2a)"/>
<path class="ln" d="M240,58 H400 V86" marker-end="url(#p118r2a)"/>
<text class="s m" x="86" y="74">labels</text>
<text class="s m" x="246" y="74">no labels</text>
<text class="s m" x="406" y="74">reward</text>
<rect class="bxa" x="10" y="88" width="140" height="44" rx="5"/>
<text x="80" y="105" text-anchor="middle">Supervised</text>
<text class="s m" x="80" y="122" text-anchor="middle">(x, y) pairs</text>
<rect class="bx" x="170" y="88" width="140" height="44" rx="5"/>
<text x="240" y="105" text-anchor="middle">Unsupervised</text>
<text class="s m" x="240" y="122" text-anchor="middle">x only</text>
<rect class="bx" x="330" y="88" width="140" height="44" rx="5"/>
<text x="400" y="105" text-anchor="middle">Reinforcement</text>
<text class="s m" x="400" y="122" text-anchor="middle">reward</text>
<text class="s" x="80" y="156" text-anchor="middle">classification</text>
<text class="s" x="80" y="176" text-anchor="middle">regression</text>
<text class="s" x="240" y="156" text-anchor="middle">clustering</text>
<text class="s" x="240" y="176" text-anchor="middle">dim. reduction</text>
<text class="s" x="240" y="196" text-anchor="middle">anomaly detection</text>
<text class="s" x="400" y="156" text-anchor="middle">policy</text>
<text class="s" x="400" y="176" text-anchor="middle">value</text>
<text class="s" x="400" y="196" text-anchor="middle">exploration</text>
<rect class="bx dash" x="10" y="222" width="460" height="106"/>
<text class="h" x="24" y="244">Modern paradigms blur the split</text>
<text class="s" x="24" y="268">semi-supervised: few labels</text>
<text class="s" x="24" y="290">self-supervised: data labels</text>
<text class="s" x="24" y="312">transfer: reuse a model</text>
<text class="s" x="250" y="268">RLHF: reward from people</text>
<text class="s" x="250" y="290">weak supervision: noisy</text>
<text class="s" x="250" y="312">meta-learning: learn to learn</text>
</svg>
<figcaption>The evidence picks the classic family; the modern paradigms sit between them, changing where the label comes from.</figcaption>
</figure>

## Recall

1. What decides which of the three classic families a problem belongs to?
2. State the no free lunch theorem and one thing it does *not* mean.
3. Why is an inductive bias necessary, not optional?
4. What is the difference between a parameter and a hyperparameter?
5. Give three signs that you should not use ML for a problem.

<details><summary>Answers</summary>

1. The evidence: labeled `(x, y)` pairs (supervised), `x` only (unsupervised), or reward from interacting with an environment (reinforcement).
2. Averaged over all possible target functions, every learning algorithm has the same expected performance. It does not mean all algorithms are equal on your data; real problems have structure, which a good bias exploits.
3. With finite data, infinitely many functions fit perfectly. Something must break the tie, or the learner cannot generalize beyond the training set.
4. A parameter is learned from data (`coef_`, split thresholds); a hyperparameter is chosen before training (`max_depth`, learning rate, regularization strength).
5. A known exact rule or lookup already solves it; there is no data or no signal; nobody can act on the output; the distribution is unstable and cannot be monitored; a mistake is too costly or must be fully explainable.

</details>

## Key facts

- ML learns a function from data; the goal is generalization to unseen data, not training accuracy.
- `X` is `(n_samples, n_features)`, `y` is one target per row; unsupervised tasks have no `y`.
- The three classic families are split by evidence: labels, no labels, reward.
- Modern paradigms (semi-, self-supervised, transfer, RLHF) change where the label comes from.
- Parameters are learned, hyperparameters are chosen; loss is optimized, metrics are reported.
- Every learner has an inductive bias; no free lunch says no bias is universally best.
- Don't use ML when a rule, query or lookup is exact, or when there is no data, no action, no monitoring.

## Sources

- Samuel, A. L. (1959). *Some Studies in Machine Learning Using the Game of Checkers*. IBM Journal of Research and Development 3(3), 210–229.
- Turing, A. M. (1950). *Computing Machinery and Intelligence*. Mind 59(236), 433–460.
- Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill. Definition on p. 2.
- Mitchell, T. M. (1980). *The Need for Biases in Learning Generalizations*. Rutgers CBM-TR-117.
- Vapnik, V. N. (1995). *The Nature of Statistical Learning Theory*. Springer.
- Goodfellow, I., Bengio, Y., Courville, A. (2016). *Deep Learning*. MIT Press. Ch. 5. https://www.deeplearningbook.org
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
- Russell, S., Norvig, P. (2020). *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson.
- Sutton, R. S., Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press. http://incompleteideas.net/book
- Wolpert, D. H. (1996). *The Lack of A Priori Distinctions Between Learning Algorithms*. Neural Computation 8(7), 1341–1390.
- Wolpert, D. H., Macready, W. G. (1997). *No Free Lunch Theorems for Optimization*. IEEE Transactions on Evolutionary Computation 1(1), 67–82.
- Domingos, P. (2012). *A Few Useful Things to Know About Machine Learning*. Communications of the ACM 55(10), 78–87.
- Breiman, L. (2001). *Statistical Modeling: The Two Cultures*. Statistical Science 16(3), 199–231.
- Bellman, R. E. (1961). *Adaptive Control Processes*. Princeton University Press. (Origin of "curse of dimensionality".)
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS 28.
- Zinkevich, M. *Rules of Machine Learning: Best Practices for ML Engineering*. Google. https://developers.google.com/machine-learning/guides/rules-of-ml
- scikit-learn developers. *Getting Started* and *User Guide*. https://scikit-learn.org/stable/getting_started.html
- Sohn, K. et al. (2020). *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*. NeurIPS 2020. https://arxiv.org/abs/2001.07685
- Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. https://arxiv.org/abs/1810.04805
- Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). https://arxiv.org/abs/2103.00020
- Ouyang, L. et al. (2022). *Training language models to follow instructions with human feedback* (InstructGPT). https://arxiv.org/abs/2203.02155
- LeCun, Y., Bengio, Y., Hinton, G. (2015). *Deep Learning*. Nature 521, 436–444.
- Wikipedia summaries cross-checked: *Machine learning*, *Supervised learning*, *Unsupervised learning*, *Reinforcement learning*, *Self-supervised learning*, *Inductive bias*, *Overfitting*, *Curse of dimensionality*, *Arthur Samuel (computer scientist)*, *Computing Machinery and Intelligence*.
