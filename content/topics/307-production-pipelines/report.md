# 307 — Shipping it

**Part:** 08 NLP & Applications
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A text classifier in a notebook is a function from a string to a label. A text classifier in production is a loop: data → model → decision → logs → labels → data, with a clock on every arrow. Most of the work lives between "the notebook says 0.92 F1" and "the product uses it every day".

Running example: a support-ticket router. Each ticket goes to one of ~40 queues, or to a human when the model is unsure. Tickets arrive continuously. The routing decision is visible immediately, but whether it was right is known only after an agent handles the ticket, days or weeks later.

The note covers:

- the pipeline stages and what each one owns,
- train/serve skew and why a random split lies,
- calibration, thresholds and abstain bands,
- metrics under imbalance, and per slice,
- drift versus delayed labels, and what can be watched without labels,
- human review, annotation and weak supervision,
- long documents and the serving budget,
- testing, releasing and rolling back.

---

## The shape of the system

Nine stages, each with an owner and an artifact:

1. **Ingest** — raw text plus metadata: source, language, tenant, timestamp.
2. **Preprocess** — normalization, language ID, truncation or chunking. The tokenizer version is pinned.
3. **Model** — the classifier. It returns scores, not just labels.
4. **Decision** — calibrate, threshold, abstain, apply business rules.
5. **Serve** — batching, timeouts, fallbacks, caching.
6. **Log** — input hash, features, scores, decision, model version, latency.
7. **Monitor** — drift, confidence, review rate, complaints.
8. **Label** — human review, random audits, delayed outcomes.
9. **Learn** — error analysis → data fixes → retrain → gate → release.

Two rules from the rest of this repo apply here unchanged: *own the run* (a script existing is not done; done is the stage's output measured on real artifacts) and *verify by running* (the worker's "done" is a claim).

---

## Deep reads

### Source 1: Rules of Machine Learning (Zinkevich, Google)

**URL:** https://developers.google.com/machine-learning/guides/rules-of-ml

- Rule #29: at serving time, save the exact feature set and pipe it back into training.
- Rule #31: a table joined at training time can change before serving time.
- Rule #32: re-use code between the training and serving pipelines whenever possible.
- Rule #33: if the model is trained on data until January 5th, test it on January 6th and after.
- Rule #34: in filtering tasks, trade a little short-term performance for clean data. Hold out ~1% of traffic, send it to the user anyway, and use those unbiased examples as training data.
- Rule #36: positional features create feedback loops. Shown first gets clicked more.
- Rule #37: measure training/serving skew, and break it down by cause.

These rules are a decade old and still the best single checklist. #33 and #34 are the two that most offline evaluations get wrong.

### Source 2: Text classification guide (Google)

**URL:** https://developers.google.com/machine-learning/guides/text-classification

- Six steps: gather data, prepare it, choose a model, tune it, evaluate it, deploy it.
- The evaluation step is explicit about small data, class imbalance and slices.
- Step 6 (https://developers.google.com/machine-learning/guides/text-classification/step-6): production data must follow the same distribution as training and evaluation data; re-evaluate regularly by collecting more data; retrain when the distribution changes.

The deploy step is three sentences, and two of them are about monitoring and retraining. That ratio is the point.

### Source 3: Hidden Technical Debt in ML Systems (Sculley et al., NeurIPS 2015)

**URL:** https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html

- The model is a tiny part of the system. The rest is data dependencies, configuration, glue code.
- **CACE principle:** Changing Anything Changes Everything. Any change to input, hyperparameter or data changes the output.
- **Pipeline jungles:** data cleaning and feature extraction grow into a tangle nobody can reproduce.
- **Configuration debt:** thousands of config lines with no tests.
- **Undeclared consumers:** other systems silently read your output.
- Feedback loops and dead experimental code paths accumulate like interest.
- Data dependencies cost more than code dependencies: one bad upstream table silently poisons everything.

### Source 4: The ML Test Score (Breck et al., Google)

**URL:** https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/

- A rubric of **28 tests** in four areas: data, model, infrastructure, monitoring.
- Monitoring is treated as a first-class area, not an afterthought.
- The score is per area, so a system that trains well but has no monitoring is visibly not production-ready.
- Many of the tests are boring and mechanical: schema checks, missing-value checks, training/serving feature skew tests, model staleness alarms, prediction distribution comparisons.

This is the answer to "how do I know it is ready to ship" that does not rely on vibes.

### Source 5: On Calibration of Modern Neural Networks (Guo et al., 2017)

**URL:** https://arxiv.org/abs/1706.04599

- Modern neural networks are often **overconfident**: the predicted probability is higher than the observed accuracy.
- Calibration matters when the probability drives a decision: thresholding, abstaining, cost-weighted routing, ranking.
- Reliability diagram: bin predictions, plot mean predicted probability against observed fraction positive.
- ECE (Expected Calibration Error) summarizes the gap, but it depends on the binning.
- **Temperature scaling** (one parameter, fitted on held-out data) is simple and effective, and it does not change the ranking (argmax stays the same).

### Source 6: The Precision-Recall plot is more informative than the ROC plot (Saito & Rehmsmeier, 2015)

**URL:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432

- Under class imbalance, ROC curves look optimistic because the huge number of true negatives keeps FPR low.
- The PR curve's no-skill baseline is the prevalence `P/(P+N)`, not 0.5. On a 2% positive rate, a PR-AUC of 0.3 can still be useful, while ROC-AUC of 0.9 may be meaningless.
- Conclusion: use PR when positives are rare; report both if the audience expects ROC.

### Source 7: scikit-learn user guide

**URLs:**
- https://scikit-learn.org/stable/modules/calibration.html
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/modules/classification_threshold.html

- Calibration guide: Platt scaling (sigmoid) and isotonic regression, Brier score, reliability curves. Fit the calibrator on data the model did not train on.
- Metrics guide: precision, recall, F1, and the averaging modes. Micro favors frequent classes, macro treats classes equally, weighted follows support. `average="macro"` on 40 queues is the honest number; accuracy hides the long tail.
- Common pitfalls: data leakage (fitting a scaler or selector on all data before CV), improper CV on imbalanced data, preprocessing outside the CV loop.
- Threshold guide: the default 0.5 is arbitrary. Tune the decision threshold from the precision-recall trade-off and the cost of each error.

### Source 8: Beyond Accuracy: Behavioral Testing of NLP Models with CheckList (Ribeiro et al., 2020)

**URL:** https://arxiv.org/abs/2005.04118

- Accuracy on a held-out set overestimates generalization.
- Three test families:
  - **minimum functionality** — simple, hand-written cases that must work;
  - **invariance** — a change that must not change the output (typos, casing, swapped names);
  - **directional expectation** — a change that must move the output in a direction (add "not" to a positive sentence; add a refund request to a billing ticket).
- Write tests per capability and per behavior, then run them on every model change.
- The tests are cheap to write and catch things no aggregate metric catches.

### Source 9: Characterizing Concept Drift (Webb et al., 2016)

**URL:** https://arxiv.org/abs/1511.03816

- Drift is any change in the joint distribution of inputs and target. The taxonomy matters because different changes need different responses.
- **Covariate shift:** `P(X)` changes, `P(Y|X)` stays. Retraining on the new inputs often helps.
- **Label shift:** `P(Y)` changes. Re-weight or re-calibrate the priors.
- **Concept drift:** `P(Y|X)` changes. The old labels are now wrong for the same input; you need new labels.
- Drift detection is not drift handling. A detector tells you the distribution moved; it does not tell you which kind moved.

### Source 10: Data distribution shifts and monitoring (Chip Huyen)

**URL:** https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html

- Production data differs from training data; edge cases dominate; feedback loops are degenerate.
- **Natural labels** (clicks, outcomes) give a delayed, biased signal. Where they exist, exploit them; where they do not, monitor proxies.
- Monitor three layers: features, predictions, and (when labels arrive) performance.
- Slice the data: a model can be fine on average and broken on one segment.
- Detect drift, then decide: do nothing, retrain, or fix the data.

### Source 11: DistilBERT (Sanh et al., 2019)

**URL:** https://arxiv.org/abs/1910.01108

- Knowledge distillation: a small student trained on the teacher's soft outputs.
- 40% fewer parameters, 60% faster inference, ~97% of BERT's GLUE performance.
- The production move: keep the big model for offline labeling and evaluation, ship the small one, and check that the small one's slices are not worse.

### Source 12: Bag of Tricks for Efficient Text Classification (Joulin et al., 2016)

**URL:** https://arxiv.org/abs/1607.01759

- fastText: linear classifier on n-gram features, hierarchical softmax.
- Often on par with deep classifiers for topic classification, and many orders of magnitude faster.
- Can train on a billion words in minutes on a multicore CPU.

The lesson is not "always use fastText". It is: **measure the accuracy difference between the cheap baseline and the expensive model**. If it is one point, the cheap model wins on cost, latency and maintenance.

### Source 13: Longformer (Beltagy et al., 2020)

**URL:** https://arxiv.org/abs/2004.05150

- Self-attention is O(n²) in sequence length. Longformer uses a sliding window plus global attention on a few tokens: O(n).
- Built for long documents, where a BERT-style 512-token limit would chop the input.

Long inputs are the norm in ticket routing, contracts and reports. Truncation is a silent accuracy bug; know how much text you drop.

### Source 14: Hierarchical Attention Networks (Yang et al., NAACL 2016)

**URL:** https://aclanthology.org/N16-1174/

- Word-level attention builds a sentence vector; sentence-level attention builds a document vector.
- The hierarchy matches the structure of a long document, and the attention weights are inspectable.
- Pages 1480–1489 in the proceedings.

### Source 15: A Gentle Introduction to Conformal Prediction (Angelopoulos & Bates, 2021)

**URL:** https://arxiv.org/abs/2107.07511

- A prediction set with a **coverage guarantee** under exchangeability: with probability 1−α, the true label is in the set. No model assumptions.
- Split conformal: calibrate a nonconformity score on held-out data, take its quantile, apply it to new points.
- For classification this gives set-valued predictions: `{billing, refund}` means the model cannot separate them. That is a principled abstain rule, better than a raw softmax threshold.
- The guarantee is marginal, not per-group. Check coverage per slice; it can fail exactly where it matters.

### Source 16: Snorkel (Ratner et al., 2017)

**URL:** https://arxiv.org/abs/1711.10160

- Labeling functions (regex, heuristics, third-party models) vote; a generative label model estimates their accuracies and combines them into probabilistic labels.
- Training data creation is the bottleneck, not the model.
- The labels are noisy and correlated. The label model is the correction.

### Source 17: Learning with Confident Examples: Rank Pruning (Northcutt et al., 2017)

**URL:** https://arxiv.org/abs/1705.01936

- Binary classification with label noise that flips positives and negatives at different rates.
- Rank pruning estimates the noise rates from confident examples, prunes the noisy ones, and retrains.
- Human labels are not ground truth. Treat them as a noisy measurement with a known-ish process.

### Source 18: Human-in-the-loop Machine Learning: A Macro-Micro Perspective (Wang et al., 2022)

**URL:** https://arxiv.org/abs/2202.10564

- A review of where humans enter the ML lifecycle: labeling, feature engineering, model selection, evaluation, deployment.
- The useful production pattern is not "human fixes everything": it is a queue with priorities, guidelines, and a way to feed decisions back.

### Source 19: Data drift detection (Evidently)

**URL:** https://docs.evidentlyai.com/metrics/explainer_drift

- Compares a reference dataset with the current one, column by column.
- Defaults:
  - small data (≤1000 rows): numerical → two-sample KS; categorical (or ≤5 unique) → chi-square; binary → Z-test on proportions. Drift when p ≤ 0.05.
  - larger data (>1000 rows): numerical → Wasserstein distance; categorical → Jensen–Shannon divergence. Drift when the distance ≥ 0.1.
  - text → domain classifier: a classifier is trained to separate reference from current. Drift when ROC-AUC > 0.55 (>1000 rows), or above the 95th percentile of a random classifier's AUC (small data).
- Dataset-level drift: the default is "50% of columns drifted".
- PSI, KL divergence and others are available, with the same ≥ 0.1 default threshold.

A threshold of 0.1 on a distance is a convention, not physics. Pick a threshold by how often it fires on known-good data and whether the alarm leads to an action.

### Source 20: Performance estimation without labels (NannyML)

**URL:** https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html

- **CBPE** (confidence-based performance estimation) estimates accuracy, precision, recall, F1, ROC-AUC from the model's confidence scores.
- Assumptions, stated plainly in the docs:
  - the monitored model returns **well-calibrated probabilities**;
  - **no covariate shift into previously unseen regions**;
  - **no concept drift**;
  - the sample is large enough.
- CBPE handles ordinary covariate shift well. It cannot see concept drift, because `P(Y|X)` changing is invisible without ground truth.
- Calibration is checked with ECE on reference data; isotonic regression is applied only if it lowers ECE.

This is the honest version of "we monitor accuracy without labels": an estimate, with assumptions you can test, not a measurement.

### Source 21: Inference serving

**URLs:**
- https://huggingface.co/docs/transformers/en/pipeline_tutorial
- https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

- Hugging Face `Pipeline`: batching with `batch_size`, device and dtype options. A pipeline is a convenience wrapper, not a serving system.
- Triton dynamic batching: `max_batch_size`, `preferred_batch_size`, `max_queue_delay_microseconds`. Larger batches raise throughput and lower cost per item, but every request waits for the batch to fill: the tail gets worse.
- ONNX Runtime quantization: int8 weights, dynamic or static (QDQ). Roughly 4× smaller weights and faster CPU inference, at some accuracy cost that must be measured per slice.

### Source 22: MLOps: continuous delivery and automation pipelines (Google Cloud)

**URL:** https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning

- MLOps levels: manual (0), ML pipeline automation with continuous training (1), full CI/CD for the ML pipeline (2).
- Level 1 automates training when data changes. Level 2 adds automated testing of data, model and pipeline, and automated deployment.
- The doc separates CI (build/test the pipeline components), CD (deploy the pipeline), and CT (retrain continuously).

### Source 23: Moderation guide (OpenAI)

**URL:** https://platform.openai.com/docs/guides/moderation

- The moderation endpoint returns per-category scores for text and images.
- Use the scores to enforce policy, filter content, route a request for review, or intervene on an account.
- Per-category thresholds, not one global threshold: the cost of a false positive differs by category.
- The endpoint is free; the review queue is not. Thresholds set the queue size.

---

## Offline to online: the gap

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="The same 60 days of data split two ways. A random split scatters test points among train points, so test looks like train. A time split trains on the first 42 days and tests on the last 18, which is what production does.">
<defs><marker id="r307a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Splitting the same 60 days two ways</text>
<text class="s m" x="100" y="66" text-anchor="end">random</text>
<rect class="bxa" x="110" y="48" width="15" height="26"/>
<rect class="bxa" x="127" y="48" width="15" height="26"/>
<rect class="bxo" x="144" y="48" width="15" height="26"/>
<rect class="bxa" x="161" y="48" width="15" height="26"/>
<rect class="bxa" x="178" y="48" width="15" height="26"/>
<rect class="bxo" x="195" y="48" width="15" height="26"/>
<rect class="bxo" x="212" y="48" width="15" height="26"/>
<rect class="bxa" x="229" y="48" width="15" height="26"/>
<rect class="bxa" x="246" y="48" width="15" height="26"/>
<rect class="bxo" x="263" y="48" width="15" height="26"/>
<rect class="bxa" x="280" y="48" width="15" height="26"/>
<rect class="bxa" x="297" y="48" width="15" height="26"/>
<rect class="bxo" x="314" y="48" width="15" height="26"/>
<rect class="bxa" x="331" y="48" width="15" height="26"/>
<rect class="bxa" x="348" y="48" width="15" height="26"/>
<rect class="bxo" x="365" y="48" width="15" height="26"/>
<rect class="bxa" x="382" y="48" width="15" height="26"/>
<rect class="bxa" x="399" y="48" width="15" height="26"/>
<rect class="bxo" x="416" y="48" width="15" height="26"/>
<rect class="bxa" x="433" y="48" width="15" height="26"/>
<text class="s m" x="100" y="126" text-anchor="end">by time</text>
<rect class="bxa" x="110" y="108" width="15" height="26"/>
<rect class="bxa" x="127" y="108" width="15" height="26"/>
<rect class="bxa" x="144" y="108" width="15" height="26"/>
<rect class="bxa" x="161" y="108" width="15" height="26"/>
<rect class="bxa" x="178" y="108" width="15" height="26"/>
<rect class="bxa" x="195" y="108" width="15" height="26"/>
<rect class="bxa" x="212" y="108" width="15" height="26"/>
<rect class="bxa" x="229" y="108" width="15" height="26"/>
<rect class="bxa" x="246" y="108" width="15" height="26"/>
<rect class="bxa" x="263" y="108" width="15" height="26"/>
<rect class="bxa" x="280" y="108" width="15" height="26"/>
<rect class="bxa" x="297" y="108" width="15" height="26"/>
<rect class="bxa" x="314" y="108" width="15" height="26"/>
<rect class="bxa" x="331" y="108" width="15" height="26"/>
<rect class="bxo" x="348" y="108" width="15" height="26"/>
<rect class="bxo" x="365" y="108" width="15" height="26"/>
<rect class="bxo" x="382" y="108" width="15" height="26"/>
<rect class="bxo" x="399" y="108" width="15" height="26"/>
<rect class="bxo" x="416" y="108" width="15" height="26"/>
<rect class="bxo" x="433" y="108" width="15" height="26"/>
<path class="ln" d="M110,160 H448" marker-end="url(#r307a)"/>
<text class="s m" x="110" y="178">day 0</text>
<text class="s m" x="448" y="178" text-anchor="end">day 60</text>
<text class="s m" x="20" y="206">random: test points sit next to train points.</text>
<text class="s m" x="20" y="228">by time: the test set is the future, like production.</text>
</svg>
<figcaption>Orange is train, green is test. A random split measures interpolation; a time split measures extrapolation, which is the only thing production ever asks for.</figcaption>
</figure>

The three leaks a random split hides:

1. **Time.** Ticket wording, products and queues change. A model that saw next week's tickets during training looks better than it is. Rule #33.
2. **Train/serve skew.** The notebook tokenizes with `transformers==4.x`, the service pins another version, or the service truncates at 256 tokens while the notebook used 512. The model is fine; the input is different. Measure it: log serving features and compare their distribution with training features (Rule #37).
3. **Feedback bias.** The labels come from what the system already showed or routed. If the router sends a ticket to queue A, the agent in queue A labels it as A. The model then learns from its own choices. Fix: hold out a random slice, or use inverse propensity weighting (Rules #34, #36).

And one more that is not a leak but a mismatch: **the offline metric is not the product metric**. Offline F1 treats all queues equally; the product cares about the cost of a misroute, the wait time of the queue, and the reviewer's time.

## The decision layer: calibration, threshold, abstain

A classifier outputs a score. A product needs an action. Between them sit three choices.

### 1. Calibrate

A softmax is a ranking, not a probability. Neural nets are often overconfident (Guo et al.), so a 0.9 does not mean 90% correct. Fit a calibrator (temperature, Platt, isotonic) on held-out data, check the reliability diagram, and refit it after every retrain.

Why it matters here: the threshold and the abstain band are statements about probability. If the probabilities are wrong, the band does the wrong thing.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A reliability diagram. The perfect-calibration diagonal goes from bottom left to top right. The raw model curve sits below it: at a predicted probability of 1 the observed fraction is about 0.78, so the model is overconfident. After temperature scaling the curve lies close to the diagonal.">
<text class="h" x="20" y="22">Reliability diagram: are the probabilities real?</text>
<path class="ln" d="M70,240 H290"/>
<path class="ln" d="M70,240 V50"/>
<text class="s m" x="70" y="258" text-anchor="middle">0</text>
<text class="s m" x="180" y="258" text-anchor="middle">0.5</text>
<text class="s m" x="290" y="258" text-anchor="middle">1</text>
<text class="s m" x="62" y="244" text-anchor="end">0</text>
<text class="s m" x="62" y="149" text-anchor="end">0.5</text>
<text class="s m" x="62" y="54" text-anchor="end">1</text>
<text class="s m" x="180" y="280" text-anchor="middle">predicted probability</text>
<text class="s m" x="30" y="145" text-anchor="middle" transform="rotate(-90 30 145)">observed fraction</text>
<path class="ln dash" d="M70,240 L290,50"/>
<path class="lw" d="M70,240 C110,225 150,195 185,165 C220,135 255,108 290,92"/>
<path class="lo" d="M70,240 C110,208 150,172 185,140 C220,108 255,76 290,50"/>
<path class="lw" d="M320,90 H350"/>
<text class="s wa" x="356" y="94">raw</text>
<path class="lo" d="M320,115 H350"/>
<text class="s ok" x="356" y="119">temperature</text>
<path class="ln dash" d="M320,140 H350"/>
<text class="s m" x="356" y="144">perfect</text>
<text class="s m" x="320" y="180">ECE = mean gap</text>
<text class="s m" x="320" y="198">to the diagonal</text>
<text class="s m" x="320" y="230">sketch: shape</text>
<text class="s m" x="320" y="248">matters, not</text>
<text class="s m" x="320" y="266">exact points</text>
</svg>
<figcaption>Below the diagonal means overconfident: the model says 0.9 and is right 0.7 of the time. Temperature scaling moves the curve onto the diagonal without changing the ranking.</figcaption>
</figure>

### 2. Pick the threshold from costs

With calibrated `p = P(y=1|x)` and costs `C_fp`, `C_fn`, the expected cost of predicting positive is `(1-p)·C_fn`, and of predicting negative is `p·C_fp`. Predict positive when:

```
p · C_fp  <  (1 - p) · C_fn
p*  =  C_fn / (C_fn + C_fp)
```

- `C_fn = C_fp` → 0.5.
- A missed fraud is 100× a false alarm → `p* = 100/101 ≈ 0.99`: only act when very sure.
- A spam filter where a false positive costs 20× a missed spam → `p* = 1/21 ≈ 0.05`: act aggressively.

Tune the threshold on validation data, report the test-set metrics at that threshold, and re-check it when the class mix changes.

### 3. Abstain into a review band

Two thresholds, not one: `p ≥ t_hi` → auto label 1, `p ≤ t_lo` → auto label 0, in between → human.

The band is a **capacity decision**, not only a quality decision. If 5% of 1M tickets per day go to review, that is 50k reviews per day. If a reviewer handles 300, you need ~170 reviewers. Set the band from the queue you can staff, then measure the quality you get.

## Metrics that survive imbalance and slices

- **Accuracy is a trap** when one class is 95% of traffic. A constant predictor gets 0.95.
- **Report per class**: precision, recall, F1 for each of the 40 queues. Then macro-average. The long tail is the product.
- **PR-AUC** for the rare positive class; ROC-AUC only alongside it, and explain the baseline.
- **Top-k / top-1** if the output is a shortlist rather than a single label.
- **Calibration**: Brier score and the reliability diagram, next to the discrimination metrics.
- **Slices**: queue, source, language, document length, tenant, time period. A model that is 0.90 overall and 0.55 on long documents is a 0.55 model for the people who write long documents.
- **Confidence intervals**: bootstrap over the test set. With 200 positives, a ±3 point swing is noise.
- **Cost-weighted confusion matrix**: the metric the business actually pays.

One more: **report the test set once**. Every peek at the test set to choose a threshold turns it into a validation set.

## Drift, delayed labels, and what can actually be watched

What can be watched, in order of how much it costs:

1. **Operational**: latency, error rate, timeout rate, queue depth, cost per 1k requests. These are available in seconds and catch outages, not quality drops.
2. **Input drift**: text length, language mix, token count, OOV rate, top terms, embedding drift, domain-classifier AUC. Available immediately. It says "the input changed", not "the model is wrong".
3. **Prediction drift**: label mix, confidence histogram, abstain rate. A sudden shift in the confidence histogram is often the earliest quality signal. Available immediately, and it can also fire for harmless reasons.
4. **Proxy outcomes**: click, escalation, re-open, complaint, appeal, agent reassignment. Delayed and biased, but correlated with quality.
5. **Delayed ground truth**: verified labels, audit samples. The only real measurement, and the slowest.
6. **Estimated performance**: CBPE/DLE from confidence scores. Useful under its assumptions (calibrated, no concept drift). Treat it as a smoke detector, not a certificate.

The response matrix:

- input drift + stable confidence → probably harmless, check slices.
- input drift + shifted confidence → investigate now; this is the early warning.
- concept drift (labels prove the relationship changed) → retrain with fresh labels; no amount of reweighting fixes it.
- performance drop with no drift → label noise or a serving bug (skew). Check the pipeline before retraining.

**Retraining triggers** should be written down before launch: a schedule (weekly), a threshold (macro-F1 drops 3 points on the audit sample), a drift alarm (three consecutive windows), or a backlog (review queue > N days).

## Human review and the data loop

The review queue is both a safety net and a data collection instrument. It is biased: it only contains items the model found hard or uncertain. That is good for finding errors and bad for estimating precision.

Run two queues:

- **Targeted review**: abstain band, low confidence, high business cost, complaints. Fast feedback on the model's weak spots.
- **Random audit**: a uniform sample of all traffic, maybe 0.1–1%, fully labeled. This is the only unbiased estimate of production quality. Rules of ML #34 is the same idea.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The feedback loop: the model scores all items, only the top-k are shown, labels come only from what was shown, and the next model trains on those labels. The fix is a random 1% slice shown anyway, whose clean labels flow back into training.">
<defs><marker id="r307b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">The feedback loop, and the fix</text>
<rect class="bx" x="20" y="40" width="140" height="48" rx="6"/>
<text x="90" y="60" text-anchor="middle">model scores</text>
<text class="s m" x="90" y="76" text-anchor="middle">all items</text>
<rect class="bx" x="170" y="40" width="140" height="48" rx="6"/>
<text x="240" y="60" text-anchor="middle">top-k shown</text>
<text class="s m" x="240" y="76" text-anchor="middle">to users</text>
<rect class="bxo" x="320" y="40" width="140" height="48" rx="6"/>
<text x="390" y="60" text-anchor="middle">1% shown anyway</text>
<text class="s m" x="390" y="76" text-anchor="middle">at random</text>
<rect class="bxw" x="170" y="170" width="140" height="48" rx="6"/>
<text x="240" y="190" text-anchor="middle">labels only from</text>
<text class="s m" x="240" y="206" text-anchor="middle">what was shown</text>
<rect class="bxw" x="20" y="170" width="140" height="48" rx="6"/>
<text x="90" y="190" text-anchor="middle">retrain on</text>
<text class="s m" x="90" y="206" text-anchor="middle">those labels</text>
<rect class="bxo" x="320" y="170" width="140" height="48" rx="6"/>
<text x="390" y="190" text-anchor="middle">unbiased labels</text>
<text class="s m" x="390" y="206" text-anchor="middle">for those items</text>
<path class="ln" d="M160,64 H170" marker-end="url(#r307b)"/>
<path class="ln dash" d="M310,64 H320" marker-end="url(#r307b)"/>
<path class="ln" d="M240,88 V170" marker-end="url(#r307b)"/>
<path class="ln" d="M170,194 H160" marker-end="url(#r307b)"/>
<path class="ln" d="M90,170 V88" marker-end="url(#r307b)"/>
<path class="lo" d="M390,88 V170" marker-end="url(#r307b)"/>
<path class="lo dash" d="M390,218 V250 H90 V218" marker-end="url(#r307b)"/>
<text class="s wa" x="250" y="130">position bias</text>
<text class="s ok" x="240" y="268" text-anchor="middle">clean labels</text>
<text class="s m" x="20" y="292">Shown first is clicked more (Rules of ML #36).</text>
</svg>
<figcaption>Labels are generated by the model's own choices, so the next model learns to repeat them. A random slice breaks the loop; the rest of the queue keeps finding errors.</figcaption>
</figure>

Annotation mechanics that matter:

- A written guideline with positive and negative examples per queue, not a one-page slide.
- Gold questions with known answers; drop or retrain annotators who fail them.
- Double-label a fraction, measure agreement (Cohen's κ), adjudicate disagreements. High disagreement usually means the taxonomy is ambiguous, not that the annotators are bad.
- Log the annotator, the timestamp and the guideline version with every label.
- Active learning (label the uncertain items) saves money; it also skews the sample, so keep the random audit separate.
- Weak supervision (Snorkel) can bootstrap labels from heuristics, but the label model's assumptions (conditional independence of labeling functions) are usually violated. Validate against the gold set.

Label noise is not a detail. Rank pruning exists because human labels flip at different rates for positives and negatives. If you train on noisy labels without handling them, the model learns the noise.

## Long documents and the serving budget

Text classification is often a long-document problem in disguise: tickets have threads, contracts have hundreds of pages, reports have appendices.

Handling, cheapest first:

1. **Truncate** at `max_length` (head, tail, or head+tail). Cheapest; silently drops information. Measure accuracy against the full-document ceiling before accepting it.
2. **Chunk + aggregate**: classify each chunk, aggregate (max, mean, or a small attention layer). Costs `n_chunks` forward passes.
3. **Hierarchical model** (HAN): word attention → sentence vectors → sentence attention. Matches the structure and is cheaper than full attention over the document.
4. **Long-context model** (Longformer-style): linear attention, one pass. More capacity, more cost.

Serving budget:

- Latency is a **distribution**, not a mean. Report p50, p95, p99. A 120 ms mean with a 900 ms p99 is a bad product.
- Dynamic batching raises throughput and lowers cost per item, but adds queue delay. `max_queue_delay_microseconds` is a product decision: 10 ms of waiting buys a bigger batch and a lower bill.
- Quantization (int8) and distillation (DistilBERT: 40% smaller, 60% faster, ~97% of the quality) buy headroom. Re-run the slice metrics after each one; the average may hold while one queue collapses.
- Cache by input hash when repeats are common (templates, auto-replies).
- Set a timeout and a fallback: a default queue, a keyword rule, or the human queue. A slow classifier is worse than a simple rule.
- Load test with the real token-length distribution, not with 128-token samples.

## Testing, releasing, rolling back

Tests, from cheap to expensive:

- **Unit**: preprocessing, truncation, label mapping, threshold math.
- **Golden files**: fixed inputs → expected outputs. Catches tokenizer and config changes.
- **Behavioral** (CheckList): minimum functionality, invariance (typos, casing), directional (add "refund" to a billing ticket).
- **Slice regression**: a fixed evaluation set per queue, with a pass/fail delta per slice.
- **Skew test**: the same raw request through the training and serving pipelines; features must match.
- **Load test**: p95 under the expected concurrency.
- **Shadow**: run the new model on live traffic, log both, compare offline.

Release sequence: offline gate → shadow (no user impact) → canary (1–5%) → full. Guardrail metrics at each step: latency, error rate, abstain rate, complaint rate, audit F1. Roll back on any guardrail breach; keep the previous model warm.

Version everything that can change a prediction: code, model weights, tokenizer, config, data snapshot, label taxonomy. A model without its data version is not reproducible. A prediction without its model version is not debuggable.

---

## Practical defaults

- Split by time. Keep a random validation set only for tuning.
- Calibrate, then threshold by cost. Write the threshold and the costs in the config.
- Two thresholds, not one: the review band is a staffing plan.
- Report macro-F1, PR-AUC, per-queue recall, and the reliability diagram.
- Slice by length, source, language, and queue before believing the average.
- Monitor input drift, confidence, and abstain rate from day one; add CBPE only if calibrated; add delayed labels when the audit pipeline exists.
- Hold out a random traffic slice for clean labels.
- Keep a random audit next to the targeted review queue.
- Log the model version with every prediction.
- Shadow, canary, roll back.
- Retrain on a trigger, not on a hunch.

## Sources

- Zinkevich, *Rules of Machine Learning*: https://developers.google.com/machine-learning/guides/rules-of-ml
- Google, *Text classification*: https://developers.google.com/machine-learning/guides/text-classification
- Sculley et al., *Hidden Technical Debt in ML Systems*, NeurIPS 2015: https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html
- Breck et al., *The ML Test Score*: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/
- Guo et al., *On Calibration of Modern Neural Networks*: https://arxiv.org/abs/1706.04599
- Saito & Rehmsmeier, *The Precision-Recall Plot Is More Informative than the ROC Plot*: https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432
- scikit-learn, *Probability calibration*: https://scikit-learn.org/stable/modules/calibration.html
- scikit-learn, *Metrics and scoring*: https://scikit-learn.org/stable/modules/model_evaluation.html
- scikit-learn, *Common pitfalls*: https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn, *Tuning the decision threshold*: https://scikit-learn.org/stable/modules/classification_threshold.html
- Ribeiro et al., *CheckList*: https://arxiv.org/abs/2005.04118
- Webb et al., *Characterizing Concept Drift*: https://arxiv.org/abs/1511.03816
- Huyen, *Data distribution shifts and monitoring*: https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html
- Sanh et al., *DistilBERT*: https://arxiv.org/abs/1910.01108
- Joulin et al., *Bag of Tricks for Efficient Text Classification*: https://arxiv.org/abs/1607.01759
- Beltagy et al., *Longformer*: https://arxiv.org/abs/2004.05150
- Yang et al., *Hierarchical Attention Networks*, NAACL 2016: https://aclanthology.org/N16-1174/
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*: https://arxiv.org/abs/2107.07511
- Ratner et al., *Snorkel*: https://arxiv.org/abs/1711.10160
- Northcutt et al., *Rank Pruning*: https://arxiv.org/abs/1705.01936
- Wang et al., *Human-in-the-loop ML: A Macro-Micro Perspective*: https://arxiv.org/abs/2202.10564
- Evidently, *Data drift*: https://docs.evidentlyai.com/metrics/explainer_drift
- NannyML, *Performance estimation*: https://nannyml.readthedocs.io/en/stable/how_it_works/performance_estimation.html
- Hugging Face, *Pipeline tutorial*: https://huggingface.co/docs/transformers/en/pipeline_tutorial
- NVIDIA, *Triton batching*: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
- ONNX Runtime, *Quantization*: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- Google Cloud, *MLOps: continuous delivery and automation pipelines*: https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning
- OpenAI, *Moderation*: https://platform.openai.com/docs/guides/moderation

## Next targets

- 308: Named Entity Recognition
- The RBI retrieval pipeline: the same loop with a reranker and a generator
