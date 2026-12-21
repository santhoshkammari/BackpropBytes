# 129 — Classification metrics

**Part:** 04 Classical Machine Learning > Honest Evaluation: Splits, Cross-Validation, Leakage & Metrics > Classification metrics
**Status:** done
**Started:** 2026-12-21
**Method:** Primary sources (papers, library docs) -> one running example -> every number worked by hand -> notes -> report

## What we are looking at

A classifier makes a hard prediction per example: positive or negative. Every binary metric in this report is arithmetic on the four counts that come out of comparing those predictions with the truth. Once you see the four counts, the rest is deciding which ratios matter for your problem. The running example: a bank screens 10,000 transactions, 100 of them fraudulent (1%), and the model flags 85 frauds plus 50 legitimate transactions.

## The four cells

For binary classification, each example lands in one of four buckets. Rows are the truth, columns are the prediction (the convention used by `sklearn.metrics.confusion_matrix`, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html):

| | predicted positive | predicted negative |
|---|---|---|
| **actually positive** | TP — true positive | FN — false negative |
| **actually negative** | FP — false positive | TN — true negative |

- **TP** = 85: fraud, flagged.
- **FN** = 15: fraud, missed.
- **FP** = 50: legitimate, flagged (false alarm).
- **TN** = 9,850: legitimate, left alone.

Row totals: 100 actual positives, 9,900 actual negatives. Column totals: 135 flagged, 9,865 not flagged. Total 10,000.

The names come from signal detection theory: a radar operator in the 1940s had to separate enemy planes from birds, and the same four outcomes (hit, miss, false alarm, correct rejection) describe every detector since (https://en.wikipedia.org/wiki/Confusion_matrix).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The 2 by 2 confusion matrix with TP, FN, FP and TN. Precision reads the predicted-positive column, recall reads the actual-positive row, F1 uses both, MCC uses all four cells, and accuracy uses TP plus TN.">
<text class="s m" x="145" y="48" text-anchor="middle">said +</text>
<text class="s m" x="255" y="48" text-anchor="middle">said −</text>
<text class="s" x="84" y="103" text-anchor="end">is +</text>
<text class="s" x="84" y="159" text-anchor="end">is −</text>
<rect class="bxo" x="90" y="70" width="110" height="56"/>
<text x="145" y="103" text-anchor="middle">TP</text>
<rect class="bxw" x="200" y="70" width="110" height="56"/>
<text x="255" y="103" text-anchor="middle">FN</text>
<rect class="bxw" x="90" y="126" width="110" height="56"/>
<text x="145" y="159" text-anchor="middle">FP</text>
<rect class="bx" x="200" y="126" width="110" height="56"/>
<text x="255" y="159" text-anchor="middle">TN</text>
<rect class="la" x="86" y="66" width="118" height="120" rx="4"/>
<rect class="lo dash" x="86" y="66" width="228" height="64" rx="4"/>
<text class="s ac" x="366" y="92">precision</text>
<text class="s ac" x="366" y="110">TP/(TP+FP)</text>
<text class="s ok" x="366" y="150">recall</text>
<text class="s ok" x="366" y="168">TP/(TP+FN)</text>
<text class="s" x="20" y="220">F1 = harmonic mean of the two</text>
<text class="s" x="20" y="242">MCC uses all four cells at once</text>
<text class="s" x="20" y="264">accuracy = (TP + TN) / all</text>
<text class="s m" x="20" y="288">every metric is a ratio of these counts</text>
</svg>
<figcaption>Each metric is a different way of reading the same four cells.</figcaption>
</figure>

## Accuracy and the accuracy paradox

`Accuracy = (TP + TN) / (TP + TN + FP + FN) = 9,935 / 10,000 = 99.35%`.

Sounds excellent. Now compare with a model that does nothing: always predict "legit". It gets 9,900 / 10,000 = 99.0%. The real model beats total ignorance by 0.35 points, while its recall is 85% and the dummy's is 0.

This is the **accuracy paradox**: with imbalanced classes, a trivial majority-class predictor scores high, and accuracy cannot tell it apart from a useful model (https://en.wikipedia.org/wiki/Accuracy_paradox). Accuracy gives one point per correct prediction regardless of class, so the 99% majority class drowns the 1% that matters. The courtroom version: a judge who always says "not guilty" is 99% accurate in a world where 99% of defendants are innocent, and completely useless.

Accuracy is fine when classes are balanced and both mistakes cost the same. Otherwise it is a vanity number.

## Precision: the courtroom standard

`Precision = TP / (TP + FP) = 85 / 135 = 63.0%`.

Of everything the model flagged, how much was real? Here about 4 in 10 alarms are false. If a human analyst investigates every flag, a third of the day goes to ghosts; after enough false alarms, people stop trusting the system.

The courtroom analogy is the Blackstone ratio, "better that ten guilty persons escape than that one innocent suffer" (https://en.wikipedia.org/wiki/Blackstone%27s_ratio). It prioritizes not convicting the innocent: a false positive. Precision is exactly that priority. It matters when a false alarm is expensive: a spam filter sending a real contract to junk, moderation deleting a legitimate post, a fraud team freezing an honest customer's card.

Precision is easy to game: flag only the three transactions you are 99.99% sure about and precision is 100%, while 97 frauds walk. It says nothing about what you missed.

## Recall: the cancer screening standard

`Recall = TP / (TP + FN) = 85 / 100 = 85%`.

Of all real positives, how many did we catch? Also called sensitivity or the true positive rate; `1 − recall` is the miss rate. Cancer screening is the canonical case: a false negative is a tumor that goes undetected, which is far worse than a follow-up biopsy on a healthy patient (the same trade-off is spelled out in the scikit-learn threshold guide, https://scikit-learn.org/stable/modules/classification_threshold.html). Airport security and defect inspection share the shape: the dangerous mistake is letting a positive through.

Recall is just as easy to game the other way: flag every transaction and recall is 100%, precision is 1%, and the fraud team quits.

## The tug of war

Precision and recall pull against each other through the decision threshold. Flag everything: recall 1, precision = prevalence (1% here). Flag nothing: recall 0 and precision is 0/0, conventionally 0. In between, raising the threshold usually raises precision and always lowers recall (recall is monotone non-increasing in the threshold; precision is not guaranteed monotone, because it depends on both FP and TP).

Their denominators are the two column/row totals: precision looks down the flagged column, recall looks across the positive row. They share TP, which is why improving one by moving the threshold usually hurts the other.

## F1 and the harmonic mean

`F1 = 2PR / (P + R) = 2 × 0.6296 × 0.85 / (0.6296 + 0.85) = 0.7234`.

F1 is the harmonic mean of precision and recall, from van Rijsbergen's *Information Retrieval* (1979). It equals the Dice coefficient `2TP / (2TP + FP + FN)` (Dice 1945; Sørensen 1948), and `F1 = 2J/(1+J)` where J is the Jaccard index.

Why harmonic and not arithmetic? Suppose P = 1.0 and R = 0.01. The arithmetic mean is 0.505, which sounds mediocre but acceptable. The harmonic mean is `2 × 1 × 0.01 / 1.01 = 0.0198`, about 2%, which screams that the model catches almost nothing. The harmonic mean is bounded by the smaller value: a strong side cannot hide a broken one.

F1 has two known weaknesses, both stressed by Chicco & Jurman (2020, https://doi.org/10.1186/s12864-019-6413-7):

1. It ignores TN completely. It never asks how well the majority class is handled.
2. It is asymmetric: swapping which class is called positive changes the score, even though a symmetric metric should not care.

When the two errors have different prices, use F-beta: `Fβ = (1+β²)PR / (β²P + R)`. β = 2 weights recall twice as much (screening), β = 0.5 weights precision twice as much (spam filtering).

## MCC: the metric that is hard to game

The Matthews correlation coefficient (Matthews 1975, https://doi.org/10.1016/0005-2795(75)90109-9) is the Pearson correlation between the binary truth and the binary prediction. For a 2×2 table it is the phi coefficient:

`MCC = (TP×TN − FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))`

For the fraud model: `(85×9850 − 50×15) / √(135×100×9900×9865) = 836,500 / 1,148,241 = 0.7285`.

Properties that matter:

- Range −1 (every prediction wrong) to +1 (perfect), with 0 meaning no better than chance.
- Uses all four cells, so it cannot be inflated by ignoring the majority class.
- Symmetric: swapping the positive label leaves it unchanged (the numerator and denominator both flip sign/are symmetric).
- Undefined when any of the four factors is zero (a row or column is constant); scikit-learn returns 0 in that case (https://scikit-learn.org/stable/modules/generated/sklearn.metrics.matthews_corrcoef.html).

Chicco & Jurman (2020) argue MCC is the most reliable single number for imbalanced binary problems, and Chicco et al. (2021, https://doi.org/10.1186/s13040-021-00244-z) extend the argument against balanced accuracy. Their killer example (call it A1): TP = 90, FN = 1, TN = 0, FP = 9. Accuracy is 0.90, F1 is 0.947, precision is 0.909, recall is 0.989, and MCC is −0.032. The model gets almost nothing right on the negative class, and only MCC says so.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="On one set of predictions, accuracy is 0.90 and F1 is 0.947, but MCC is minus 0.03, barely below zero on its minus one to plus one scale.">
<text class="h" x="20" y="22">Same predictions</text>
<text class="s" x="20" y="58">accuracy</text>
<rect class="bx" x="110" y="44" width="126" height="22" rx="2"/>
<text class="s" x="242" y="60">0.90</text>
<text class="s" x="20" y="92">F1</text>
<rect class="bxo" x="110" y="78" width="132.6" height="22" rx="2"/>
<text class="s" x="248.6" y="94">0.947</text>
<text class="s m" x="20" y="126">both look near-perfect</text>
<text class="h" x="340" y="22">MCC</text>
<line class="ln" x1="380" y1="44" x2="380" y2="184"/>
<text class="s m" x="370" y="48" text-anchor="end">+1</text>
<text class="s m" x="370" y="118" text-anchor="end">0</text>
<text class="s m" x="370" y="188" text-anchor="end">−1</text>
<circle class="fw" cx="380" cy="120.2" r="4.5"/>
<text class="s wa" x="392" y="124">−0.03</text>
<text class="s m" x="392" y="146">no better</text>
<text class="s m" x="392" y="162">than chance</text>
</svg>
<figcaption>Accuracy and F1 say the model is good; MCC, which also counts the zero true negatives, says it is not.</figcaption>
</figure>

## The smoke detector dial: threshold selection

Classifiers usually output a score, and a threshold turns the score into a decision. The smoke detector analogy: crank sensitivity up and it catches every fire, plus toast and hot showers (high recall, low precision); turn it down and it stays quiet until the house is fully on fire (high precision, low recall). No setting gives both, because the score distributions overlap.

The default cut in scikit-learn's binary `predict` is hard-coded at probability 0.5 (or decision score 0), and the docs say plainly it is "most certainly not ideal for most use cases" (https://scikit-learn.org/stable/modules/classification_threshold.html).

If the model is calibrated and costs are constant, the optimal threshold is computable. Predicting positive costs `(1−p)·C_FP` in expectation; predicting negative costs `p·C_FN`. Predict positive when

`p > C_FP / (C_FP + C_FN)`.

With a miss at $5,000 and a false alarm at $50: `50 / 5,050 ≈ 0.0099`. Flag anything with more than a 1% chance of fraud. That is Elkan's cost-sensitive result (Elkan 2001, "The Foundations of Cost-Sensitive Learning") and it is why the 0.5 default is arbitrary: it silently assumes the two mistakes cost the same.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Expected cost of each decision against the fraud probability. Saying fraud costs 50 times one minus p; saying legit costs 5000 times p. They cross at p about 0.01, far left of the default 0.5.">
<text class="s ac" x="70" y="36">say fraud: (1 − p) × $50</text>
<text class="s wa" x="70" y="54">say legit: p × $5000</text>
<line class="ln" x1="60" y1="220" x2="440" y2="220"/>
<line class="ln" x1="60" y1="60" x2="60" y2="220"/>
<text class="s m" x="54" y="224" text-anchor="end">0</text>
<text class="s m" x="54" y="188" text-anchor="end">50</text>
<text class="s m" x="54" y="152" text-anchor="end">100</text>
<text class="s m" x="54" y="116" text-anchor="end">150</text>
<text class="s m" x="54" y="80" text-anchor="end">200</text>
<text class="s m" x="54" y="44" text-anchor="end">250</text>
<text class="s m" x="60" y="238" text-anchor="middle">0</text>
<text class="s m" x="136" y="238" text-anchor="middle">0.01</text>
<text class="s m" x="212" y="238" text-anchor="middle">0.02</text>
<text class="s m" x="288" y="238" text-anchor="middle">0.03</text>
<text class="s m" x="364" y="238" text-anchor="middle">0.04</text>
<text class="s m" x="440" y="238" text-anchor="middle">0.05</text>
<path class="la" d="M60,184 L98,184.2 L136,184.4 L174,184.5 L212,184.7 L250,184.9 L288,185.1 L326,185.3 L364,185.4 L402,185.6 L440,185.8"/>
<path class="lw" d="M60,220 L98,202 L136,184 L174,166 L212,148 L250,130 L288,112 L326,94 L364,76 L402,58 L440,40"/>
<line class="gr dash" x1="135.2" y1="184.4" x2="135.2" y2="220"/>
<circle class="fw" cx="135.2" cy="184.4" r="3.5"/>
<text class="s ac" x="140" y="170">cross at p = 50/5050 ≈ 0.01</text>
<text class="s m" x="60" y="262">left: saying legit is cheaper</text>
<text class="s m" x="240" y="262">right: saying fraud is cheaper</text>
<text class="s wa" x="434" y="32" text-anchor="end">0.5 is far right: cost $2500</text>
</svg>
<figcaption>The two expected costs cross near 0.01, not 0.5: the default threshold is only optimal when both mistakes cost the same.</figcaption>
</figure>

In practice you do not have to solve it by hand. Sweep candidate thresholds on validation data and score each with the business cost (`total_cost = C_FP × FP + C_FN × FN`); pick the minimum. `TunedThresholdClassifierCV` does exactly that with internal cross-validation (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html). In the scikit-learn German credit example the default 0.5 gave a business score of −209 and the tuned cut of 0.03 gave −143 on the test set (https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html). Note the tuned threshold is 0.03, not the theoretical 1/6: the model's probabilities are not calibrated, which is why you tune on data instead of trusting the formula blindly.

Two cautions:
- Tune the threshold on validation folds, never on the test set; otherwise the threshold is fitted and the test score is optimistic. The same docs show `cv="prefit"` on training data producing an overfit threshold with a wide flat plateau.
- If the threshold is chosen from probabilities, check calibration first (reliability diagram, Platt scaling or isotonic regression).

## Which metric to report

| Metric | Reads | Reach for it when | Watch out |
|---|---|---|---|
| Accuracy | TP + TN over all | classes balanced, costs symmetric | majority-class trap |
| Precision | TP / (TP + FP) | false alarms are expensive | gameable by flagging rarely |
| Recall | TP / (TP + FN) | misses are dangerous | gameable by flagging everything |
| F1 | harmonic mean of P and R | both matter equally, one number | ignores TN; asymmetric |
| F-beta | weighted harmonic mean | one error clearly matters more | still ignores TN |
| MCC | all four cells | imbalanced binary, one honest number | undefined on degenerate predictions |
| ROC-AUC | ranking over all thresholds | comparing models, balanced-ish data | optimistic under heavy imbalance |
| PR-AUC / AP | ranking of the positive class | positives are rare | baseline = prevalence |

I usually report the confusion matrix, precision, recall, F1 and MCC together, plus PR-AUC when positives are rare. If forced to one number for an imbalanced binary problem, MCC.

## Multi-class in one paragraph

With K classes the matrix is K×K and each class gets its own precision, recall and F1. Macro averages them unweighted (every class counts equally, including the 12 mountain lions), micro pools the counts and computes once (equals accuracy for single-label problems), weighted averages by support (big classes dominate). The choice is a value judgment about which classes matter, not a technical detail.

## Common mistakes

- Reporting accuracy on an imbalanced problem without the baseline.
- Comparing F1 across datasets with different prevalence: the same model scores differently.
- Choosing the threshold on the test set.
- Treating ROC-AUC as decision quality: it ranks, it does not pick a cut.
- Optimizing a metric that is a proxy for the cost you actually care about (Goodhart's law).
- Forgetting that `precision = 0` when nothing is flagged (0/0), and that MCC is undefined when a row or column is constant.
- Computing F1 with the wrong positive label: it is asymmetric.
- Averaging per-class F1 with `macro` while claiming you care about overall performance.

## Sources

- Confusion matrix: https://en.wikipedia.org/wiki/Confusion_matrix
- Accuracy paradox: https://en.wikipedia.org/wiki/Accuracy_paradox
- Precision and recall: https://en.wikipedia.org/wiki/Precision_and_recall
- F-score: https://en.wikipedia.org/wiki/F-score ; van Rijsbergen, *Information Retrieval*, 1979
- Matthews correlation / phi coefficient: https://en.wikipedia.org/wiki/Phi_coefficient ; Matthews 1975, https://doi.org/10.1016/0005-2795(75)90109-9
- Chicco & Jurman 2020, BMC Genomics 21:6, https://doi.org/10.1186/s12864-019-6413-7
- Chicco, Tötsch & Jurman 2021, BioData Mining 14:13, https://doi.org/10.1186/s13040-021-00244-z
- Powers 2011, https://arxiv.org/abs/2010.16061
- Saito & Rehmsmeier 2015, https://doi.org/10.1371/journal.pone.0118432
- scikit-learn threshold tuning: https://scikit-learn.org/stable/modules/classification_threshold.html
- scikit-learn cost-sensitive example: https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html
- Elkan 2001, "The Foundations of Cost-Sensitive Learning", https://cseweb.ucsd.edu/~elkan/rescale.pdf
