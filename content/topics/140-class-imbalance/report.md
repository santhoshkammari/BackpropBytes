# 140 — Class imbalance

**Part:** 04 Classical Machine Learning > Data Preparation & Feature Engineering > Class imbalance
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

**Class imbalance** is the case where the classes in a classification problem are not represented in comparable numbers: 1 fraud in 100 transactions, 10 cancers in 1000 scans, one defective part in a batch. "A dataset is imbalanced if the classification categories are not approximately equally represented. Often real-world data sets are predominately composed of 'normal' examples with only a small percentage of 'abnormal' or 'interesting' examples." (Chawla et al., SMOTE, JAIR 2002: https://arxiv.org/abs/1106.1813)

The usual measure is the **imbalance ratio (IR)**, "the proportion of the majority class relative to the minority class" (Wainer 2023: https://arxiv.org/abs/1810.07168). IR = 99 means 99 majority examples per minority example, i.e. a positive rate of 1%.

<figure class="dg">
<svg viewBox="0 0 440 170" role="img" aria-label="A hundred dots: ninety-nine grey ones and one accent dot. They stand for a 1 percent positive class, an imbalance ratio of 99 to 1.">
<text class="h" x="20" y="22">1% positive: 99 negatives for every positive</text>
<circle class="fm" cx="25" cy="45" r="5.5"/>
<circle class="fm" cx="44" cy="45" r="5.5"/>
<circle class="fm" cx="63" cy="45" r="5.5"/>
<circle class="fm" cx="82" cy="45" r="5.5"/>
<circle class="fm" cx="101" cy="45" r="5.5"/>
<circle class="fm" cx="120" cy="45" r="5.5"/>
<circle class="fm" cx="139" cy="45" r="5.5"/>
<circle class="fm" cx="158" cy="45" r="5.5"/>
<circle class="fm" cx="177" cy="45" r="5.5"/>
<circle class="fm" cx="196" cy="45" r="5.5"/>
<circle class="fm" cx="215" cy="45" r="5.5"/>
<circle class="fm" cx="234" cy="45" r="5.5"/>
<circle class="fm" cx="253" cy="45" r="5.5"/>
<circle class="fm" cx="272" cy="45" r="5.5"/>
<circle class="fm" cx="291" cy="45" r="5.5"/>
<circle class="fm" cx="310" cy="45" r="5.5"/>
<circle class="fm" cx="329" cy="45" r="5.5"/>
<circle class="fm" cx="348" cy="45" r="5.5"/>
<circle class="fm" cx="367" cy="45" r="5.5"/>
<circle class="fm" cx="386" cy="45" r="5.5"/>
<circle class="fm" cx="25" cy="64" r="5.5"/>
<circle class="fm" cx="44" cy="64" r="5.5"/>
<circle class="fm" cx="63" cy="64" r="5.5"/>
<circle class="fm" cx="82" cy="64" r="5.5"/>
<circle class="fm" cx="101" cy="64" r="5.5"/>
<circle class="fm" cx="120" cy="64" r="5.5"/>
<circle class="fm" cx="139" cy="64" r="5.5"/>
<circle class="fm" cx="158" cy="64" r="5.5"/>
<circle class="fm" cx="177" cy="64" r="5.5"/>
<circle class="fm" cx="196" cy="64" r="5.5"/>
<circle class="fm" cx="215" cy="64" r="5.5"/>
<circle class="fm" cx="234" cy="64" r="5.5"/>
<circle class="fm" cx="253" cy="64" r="5.5"/>
<circle class="fm" cx="272" cy="64" r="5.5"/>
<circle class="fm" cx="291" cy="64" r="5.5"/>
<circle class="fm" cx="310" cy="64" r="5.5"/>
<circle class="fm" cx="329" cy="64" r="5.5"/>
<circle class="fa" cx="348" cy="64" r="5.5"/>
<circle class="fm" cx="367" cy="64" r="5.5"/>
<circle class="fm" cx="386" cy="64" r="5.5"/>
<circle class="fm" cx="25" cy="83" r="5.5"/>
<circle class="fm" cx="44" cy="83" r="5.5"/>
<circle class="fm" cx="63" cy="83" r="5.5"/>
<circle class="fm" cx="82" cy="83" r="5.5"/>
<circle class="fm" cx="101" cy="83" r="5.5"/>
<circle class="fm" cx="120" cy="83" r="5.5"/>
<circle class="fm" cx="139" cy="83" r="5.5"/>
<circle class="fm" cx="158" cy="83" r="5.5"/>
<circle class="fm" cx="177" cy="83" r="5.5"/>
<circle class="fm" cx="196" cy="83" r="5.5"/>
<circle class="fm" cx="215" cy="83" r="5.5"/>
<circle class="fm" cx="234" cy="83" r="5.5"/>
<circle class="fm" cx="253" cy="83" r="5.5"/>
<circle class="fm" cx="272" cy="83" r="5.5"/>
<circle class="fm" cx="291" cy="83" r="5.5"/>
<circle class="fm" cx="310" cy="83" r="5.5"/>
<circle class="fm" cx="329" cy="83" r="5.5"/>
<circle class="fm" cx="348" cy="83" r="5.5"/>
<circle class="fm" cx="367" cy="83" r="5.5"/>
<circle class="fm" cx="386" cy="83" r="5.5"/>
<circle class="fm" cx="25" cy="102" r="5.5"/>
<circle class="fm" cx="44" cy="102" r="5.5"/>
<circle class="fm" cx="63" cy="102" r="5.5"/>
<circle class="fm" cx="82" cy="102" r="5.5"/>
<circle class="fm" cx="101" cy="102" r="5.5"/>
<circle class="fm" cx="120" cy="102" r="5.5"/>
<circle class="fm" cx="139" cy="102" r="5.5"/>
<circle class="fm" cx="158" cy="102" r="5.5"/>
<circle class="fm" cx="177" cy="102" r="5.5"/>
<circle class="fm" cx="196" cy="102" r="5.5"/>
<circle class="fm" cx="215" cy="102" r="5.5"/>
<circle class="fm" cx="234" cy="102" r="5.5"/>
<circle class="fm" cx="253" cy="102" r="5.5"/>
<circle class="fm" cx="272" cy="102" r="5.5"/>
<circle class="fm" cx="291" cy="102" r="5.5"/>
<circle class="fm" cx="310" cy="102" r="5.5"/>
<circle class="fm" cx="329" cy="102" r="5.5"/>
<circle class="fm" cx="348" cy="102" r="5.5"/>
<circle class="fm" cx="367" cy="102" r="5.5"/>
<circle class="fm" cx="386" cy="102" r="5.5"/>
<circle class="fm" cx="25" cy="121" r="5.5"/>
<circle class="fm" cx="44" cy="121" r="5.5"/>
<circle class="fm" cx="63" cy="121" r="5.5"/>
<circle class="fm" cx="82" cy="121" r="5.5"/>
<circle class="fm" cx="101" cy="121" r="5.5"/>
<circle class="fm" cx="120" cy="121" r="5.5"/>
<circle class="fm" cx="139" cy="121" r="5.5"/>
<circle class="fm" cx="158" cy="121" r="5.5"/>
<circle class="fm" cx="177" cy="121" r="5.5"/>
<circle class="fm" cx="196" cy="121" r="5.5"/>
<circle class="fm" cx="215" cy="121" r="5.5"/>
<circle class="fm" cx="234" cy="121" r="5.5"/>
<circle class="fm" cx="253" cy="121" r="5.5"/>
<circle class="fm" cx="272" cy="121" r="5.5"/>
<circle class="fm" cx="291" cy="121" r="5.5"/>
<circle class="fm" cx="310" cy="121" r="5.5"/>
<circle class="fm" cx="329" cy="121" r="5.5"/>
<circle class="fm" cx="348" cy="121" r="5.5"/>
<circle class="fm" cx="367" cy="121" r="5.5"/>
<circle class="fm" cx="386" cy="121" r="5.5"/>
<text class="s m" x="20" y="150">grey = negative (99)</text>
<text class="s ac" x="200" y="150">accent = positive (1)</text>
</svg>
<figcaption>One positive among a hundred cases. A model can be 99% accurate here by never predicting the positive class.</figcaption>
</figure>

Imbalance is not automatically a problem. If the minority class is easy to separate and both error types cost the same, a skewed training set can still give a good classifier. It becomes a problem when the model optimizes a metric the skew hides, or when there are so few minority examples that the model cannot learn their shape. He and Garcia group the difficulties into four: class imbalance itself, small sample size, overlapping classes, and small within-class disjuncts (He & Garcia 2009: https://doi.org/10.1109/TKDE.2008.239). The fix is therefore rarely "just resample".

## Why accuracy lies

Take 1000 test cases with 10 positives (prevalence 1%). Three models:

| model | TP | FP | FN | TN | accuracy | precision | recall | F1 | balanced acc | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: always negative | 0 | 0 | 10 | 990 | **0.990** | – | 0.000 | 0.000 | 0.500 | 0.000 |
| B: decent | 8 | 20 | 2 | 970 | 0.978 | 0.286 | 0.800 | 0.421 | 0.890 | 0.468 |
| C: trigger-happy | 10 | 100 | 0 | 890 | 0.900 | 0.091 | **1.000** | 0.167 | 0.949 | 0.286 |

Model A never predicts the positive class, misses all 10 cases, and still scores 99% accuracy. Model B catches 8 of 10 and is far more useful, but its accuracy is *lower* than A's. Accuracy is the share of all cases classified correctly, so when one class owns 99% of the data, ignoring the other class is nearly free. This is why accuracy (and its multi-class cousin, micro-averaged F1, which equals accuracy for single-label problems) is the wrong headline metric under skew.

<figure class="dg">
<svg viewBox="0 0 440 330" role="img" aria-label="Two confusion matrices for 1000 cases with 10 positives. Always negative: TP 0, FP 0, FN 10, TN 990, accuracy 99.0 percent, recall 0, MCC 0. Decent model: TP 8, FP 20, FN 2, TN 970, accuracy 97.8 percent, recall 0.8, MCC 0.47.">
<text class="h" x="20" y="22">Same 1000 cases, 10 positive</text>
<text class="s m" x="30" y="48">A: always negative</text>
<rect class="bx" x="30" y="58" width="110" height="40"/>
<text class="s mono" x="85" y="82" text-anchor="middle">TP 0</text>
<rect class="bx" x="140" y="58" width="110" height="40"/>
<text class="s mono" x="195" y="82" text-anchor="middle">FP 0</text>
<rect class="bxw" x="30" y="98" width="110" height="40"/>
<text class="s mono" x="85" y="122" text-anchor="middle">FN 10</text>
<rect class="bx" x="140" y="98" width="110" height="40"/>
<text class="s mono" x="195" y="122" text-anchor="middle">TN 990</text>
<text class="s" x="270" y="82">accuracy 0.990</text>
<text class="s wa" x="270" y="102">recall 0.000</text>
<text class="s wa" x="270" y="122">MCC 0.000</text>
<text class="s m" x="30" y="170">B: decent</text>
<rect class="bxo" x="30" y="180" width="110" height="40"/>
<text class="s mono" x="85" y="204" text-anchor="middle">TP 8</text>
<rect class="bxw" x="140" y="180" width="110" height="40"/>
<text class="s mono" x="195" y="204" text-anchor="middle">FP 20</text>
<rect class="bxw" x="30" y="220" width="110" height="40"/>
<text class="s mono" x="85" y="244" text-anchor="middle">FN 2</text>
<rect class="bxo" x="140" y="220" width="110" height="40"/>
<text class="s mono" x="195" y="244" text-anchor="middle">TN 970</text>
<text class="s" x="270" y="204">accuracy 0.978</text>
<text class="s ok" x="270" y="224">recall 0.800</text>
<text class="s ok" x="270" y="244">MCC 0.468</text>
<text class="s m" x="270" y="58">columns</text>
<text class="s m" x="270" y="76">predicted</text>
<text class="s m" x="30" y="290">Better model, lower accuracy:</text>
<text class="s m" x="30" y="308">accuracy hides the 10 positives.</text>
</svg>
<figcaption>The always-negative model wins on accuracy while detecting nothing. The decent model loses accuracy and gains recall, MCC and a real signal.</figcaption>
</figure>

## The metrics that survive skew

With TP, FP, FN, TN:

- **Precision** = TP / (TP + FP): of the cases flagged positive, how many are positive. Costs false alarms.
- **Recall / sensitivity / TPR** = TP / (TP + FN): of the real positives, how many were caught.
- **Specificity / TNR** = TN / (TN + FP): of the real negatives, how many were left alone.
- **F1** = 2·P·R / (P + R): harmonic mean, punishes a lopsided precision/recall.
- **Balanced accuracy** = (TPR + TNR) / 2: each class gets equal weight regardless of size (scikit-learn: https://scikit-learn.org/stable/modules/model_evaluation.html).
- **MCC** = (TP·TN − FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)): a correlation between predictions and labels in [−1, 1], 0 = chance. Chicco and Jurman argue it is more informative than F1 and accuracy because it only grows when all four cells of the confusion matrix improve (Chicco & Jurman 2020: https://doi.org/10.1186/s12864-019-6413-7).
- **Cohen's kappa**: agreement corrected for chance.
- **ROC AUC**: probability that a random positive is scored above a random negative; threshold-free.
- **PR AUC / average precision (AP)**: area under precision-recall; AP = Σ (R_n − R_{n−1})·P_n, i.e. precision weighted by the recall gained at each threshold.
- **Brier score**: mean squared error of predicted probabilities; it scores calibration and sharpness, not just ranking.

Two curves, two baselines. The ROC curve plots TPR against FPR, and a random classifier is the diagonal from (0,0) to (1,1) no matter how skewed the data is. The PR curve plots precision against recall, and a random classifier sits at precision = **prevalence** (0.01 in our 1000/10 example), not 0.5. That different baseline is why PR is harsher and more informative under imbalance: Saito and Rehmsmeier show that ROC plots on imbalanced data can be visually deceptive, while PRC plots give a better read of future performance because they evaluate the fraction of true positives among positive predictions (Saito & Rehmsmeier 2015: https://doi.org/10.1371/journal.pone.0118432).

Davis and Goadrich add the precise relationship: a curve dominates in ROC space **if and only if** it dominates in PR space, but the two spaces interpolate differently, and "algorithms that optimize the area under the ROC curve are not guaranteed to optimize the area under the PR curve" (Davis & Goadrich 2006: https://doi.org/10.1145/1143844.1143874). Holzmann and Klar recommend starting with ROC (it does not depend on prevalence) and then adding recall against 1 − precision for the prevalence values that matter in practice (Holzmann & Klar 2024: https://arxiv.org/abs/2404.07661).

<figure class="dg">
<svg viewBox="0 0 440 240" role="img" aria-label="Two sketches of the same model. On the ROC axes the curve looks strong, far above the diagonal. On the precision-recall axes the same model looks mediocre because the no-skill line sits at the prevalence, here 0.1, not at zero.">
<text class="h" x="20" y="22">Same model, two spaces</text>
<text class="s m" x="30" y="44">ROC: no-skill = diagonal</text>
<path class="ln" d="M40,190 H200"/>
<path class="ln" d="M40,190 V60"/>
<text class="s m" x="36" y="204" text-anchor="end">0</text>
<text class="s m" x="196" y="204" text-anchor="middle">1</text>
<text class="s m" x="34" y="64" text-anchor="end">1</text>
<text class="s m" x="120" y="218" text-anchor="middle">FPR</text>
<path class="ln dash" d="M40,190 L200,60"/>
<path class="la" d="M40,190 C70,120 110,80 200,64"/>
<text class="s m" x="250" y="44">PR: no-skill = prevalence</text>
<path class="ln" d="M260,190 H420"/>
<path class="ln" d="M260,190 V60"/>
<text class="s m" x="256" y="204" text-anchor="end">0</text>
<text class="s m" x="416" y="204" text-anchor="middle">1</text>
<text class="s m" x="254" y="64" text-anchor="end">1</text>
<text class="s m" x="340" y="218" text-anchor="middle">recall</text>
<path class="ln dash" d="M260,177 H420"/>
<text class="s m" x="416" y="181" text-anchor="end">0.1</text>
<path class="la" d="M260,177 C300,120 340,110 420,120"/>
<text class="s ac" x="120" y="90" text-anchor="middle">looks great</text>
<text class="s ac" x="340" y="145" text-anchor="middle">looks average</text>
</svg>
<figcaption>ROC is blind to prevalence: the diagonal is the same at any prevalence. PR puts the no-skill line at the prevalence, so it shows how hard the problem really is.</figcaption>
</figure>

My advice: declare the metric before modeling, and report at least one threshold-free metric (ROC AUC or AP), one threshold metric at a chosen operating point (recall at fixed precision, or F1), the confusion matrix, and the prevalence. A single number is a story; the matrix is the evidence.

## The families of fixes

There are six broad families, and they change different things (imbalanced-learn user guide: https://imbalanced-learn.org/stable/introduction.html; He & Garcia 2009):

| family | idea | examples | what it changes |
|---|---|---|---|
| over-sampling | add minority cases | random oversampling, SMOTE, ADASYN, BorderlineSMOTE | training distribution |
| under-sampling | drop majority cases | random undersampling, Tomek links, ENN, NearMiss, ClusterCentroids | training distribution |
| hybrid | over then clean | SMOTE + Tomek, SMOTE + ENN | training distribution |
| algorithm-level | charge more for minority errors | `class_weight`, cost matrix, focal loss | the loss |
| decision-level | move the cut-off | threshold tuning, prior correction | the decision |
| ensemble | many balanced learners | BalancedBagging, EasyEnsemble, RUSBoost, BalancedRandomForest | both |

A seventh, often the best, is to change the problem: if positives are 0.1% and labels are unreliable, anomaly detection or a ranking model may fit better than a binary classifier.

## Random over- and under-sampling

**Random oversampling (ROS)** duplicates randomly chosen minority examples until the classes are balanced. It is one line (`RandomOverSampler`) and it works because it makes the minority class cost more in the loss: a duplicated point is counted twice. Its weakness is that it adds no information; exact copies encourage memorization, and with very flexible models this is a real overfitting risk. Buda et al. tested it on CNNs across MNIST, CIFAR-10 and ImageNet and found oversampling dominant in almost all scenarios, and (unlike classical models) no overfitting in their CNN experiments (Buda et al. 2018: https://arxiv.org/abs/1710.05381).

**Random undersampling (RUS)** deletes majority examples until the classes are balanced. It is cheap, it speeds up training, and it can help when the majority class is redundant. It throws data away, which hurts when the majority class is diverse, and it changes the prior: a model trained on 50/50 data outputs probabilities as if the world were 50/50, so predicted risks are inflated unless you recalibrate or correct the prior afterwards.

<figure class="dg">
<svg viewBox="0 0 440 210" role="img" aria-label="Three rows. Original: 12 majority squares and 3 minority dots. Oversampling: the same majority plus the 3 minority dots repeated four times, 12 and 12. Undersampling: majority cut to 3, minority 3.">
<text class="h" x="20" y="22">Resampling the training set</text>
<text class="s m" x="20" y="44">original: 12 majority, 3 minority</text>
<rect class="bx" x="25" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="41" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="57" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="73" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="89" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="105" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="121" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="137" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="153" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="169" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="185" y="52" width="12" height="12" rx="2"/>
<rect class="bx" x="201" y="52" width="12" height="12" rx="2"/>
<circle class="fa" cx="233" cy="58" r="5"/>
<circle class="fa" cx="249" cy="58" r="5"/>
<circle class="fa" cx="265" cy="58" r="5"/>
<text class="s m" x="20" y="104">oversample: minority repeated 4x, 12 / 12</text>
<rect class="bx" x="25" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="41" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="57" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="73" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="89" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="105" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="121" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="137" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="153" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="169" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="185" y="112" width="12" height="12" rx="2"/>
<rect class="bx" x="201" y="112" width="12" height="12" rx="2"/>
<circle class="fa" cx="233" cy="118" r="5"/>
<circle class="fa" cx="249" cy="118" r="5"/>
<circle class="fa" cx="265" cy="118" r="5"/>
<circle class="la" cx="281" cy="118" r="4.5"/>
<circle class="la" cx="297" cy="118" r="4.5"/>
<circle class="la" cx="313" cy="118" r="4.5"/>
<circle class="la" cx="329" cy="118" r="4.5"/>
<circle class="la" cx="345" cy="118" r="4.5"/>
<circle class="la" cx="361" cy="118" r="4.5"/>
<circle class="la" cx="377" cy="118" r="4.5"/>
<circle class="la" cx="393" cy="118" r="4.5"/>
<circle class="la" cx="409" cy="118" r="4.5"/>
<text class="s m" x="20" y="164">undersample: majority cut to 3, 3 / 3</text>
<rect class="bx" x="25" y="172" width="12" height="12" rx="2"/>
<rect class="bx" x="41" y="172" width="12" height="12" rx="2"/>
<rect class="bx" x="57" y="172" width="12" height="12" rx="2"/>
<circle class="fa" cx="89" cy="178" r="5"/>
<circle class="fa" cx="105" cy="178" r="5"/>
<circle class="fa" cx="121" cy="178" r="5"/>
</svg>
<figcaption>Oversampling copies the minority (no new information), undersampling discards the majority (lost information). Both change the training prior.</figcaption>
</figure>

## SMOTE

**SMOTE** (Synthetic Minority Over-sampling TEchnique) creates new minority points instead of copies. For each minority example x, pick one of its k nearest *minority* neighbours x_nn, draw a random number δ uniform in [0, 1], and place a new point on the segment between them:

```
x_new = x + δ · (x_nn − x)
```

"Depending upon the amount of over-sampling required, neighbors from the k nearest neighbors are randomly chosen. Our implementation currently uses five nearest neighbors. For instance, if the amount of over-sampling needed is 200%, only two neighbors from the five nearest neighbors are chosen and one sample is generated in the direction of each." (Chawla et al. 2002: https://arxiv.org/abs/1106.1813)

The paper's worked example: x = (6, 4), neighbour = (4, 3), difference = (−2, −1), so the new sample is `(6,4) + rand(0-1)·(-2,-1)`.

<figure class="dg">
<svg viewBox="0 0 440 270" role="img" aria-label="Two minority points A at (1,3) and B at (5,6). SMOTE draws a random number delta, here 0.4, and places a synthetic point at A plus delta times B minus A, which is (2.6,4.2) on the segment.">
<text class="h" x="20" y="22">SMOTE interpolates between minority neighbours</text>
<path class="ln" d="M60,220 H380"/>
<path class="ln" d="M60,220 V40"/>
<text class="s m" x="380" y="238" text-anchor="end">feature 1</text>
<text class="s m" x="48" y="46" text-anchor="end">f2</text>
<path class="la dash" d="M113,143 L327,66"/>
<circle class="fa" cx="113" cy="143" r="6"/>
<text class="s mono" x="100" y="160" text-anchor="end">A (1, 3)</text>
<circle class="fa" cx="327" cy="66" r="6"/>
<text class="s mono" x="338" y="62">B (5, 6)</text>
<circle class="fo" cx="199" cy="112" r="7"/>
<text class="s ok mono" x="210" y="108">new (2.6, 4.2)</text>
<path class="lo" d="M113,143 L199,112"/>
<path class="lo" d="M199,112 L327,66"/>
<text class="s m" x="145" y="140">delta = 0.4</text>
<text class="s m" x="145" y="158">1 - delta</text>
<text class="s mono" x="60" y="258">new = A + 0.4 * (B - A)</text>
</svg>
<figcaption>A synthetic point lands on the line between two real minority points. δ controls where; the neighbour choice controls which line.</figcaption>
</figure>

Why it can beat plain duplication: the SMOTE paper argues that replicating a minority point makes a decision tree carve a very specific region around it, while synthetic points spread the minority region along the direction of its neighbours. It "forces focused learning and introduces a bias towards the minority class", and the authors report that SMOTE combined with random under-sampling beat plain under-sampling in ROC space across their experiments (Chawla et al. 2002).

## SMOTE's blind spots and the variants

SMOTE is a heuristic, not a solution:

- **It is label-blind inside the segment.** It picks a nearest *minority* neighbour but the segment can cross a majority region, creating a point where the model should say "negative". G-SMOTE documents exactly this failure: an instance near the decision boundary and its neighbour can produce "a noisy observation" (Douzas & Bacao 2017: https://arxiv.org/abs/1709.07377).
- **It duplicates in dense areas.** If the minority cluster is tight, the new points pile up near existing ones; small k makes it worse.
- **High dimensions hurt.** Nearest neighbours become far and nearly equidistant, so the interpolation direction is close to random.
- **Nominal features need SMOTE-NC.** The paper's extension computes the median of the standard deviations of the continuous features and adds it as a penalty for each differing nominal feature in the distance; the synthetic nominal value is the most frequent value among the k neighbours (Chawla et al. 2002).
- **It can leak if applied before splitting.** See the protocol section.

Variants worth knowing (imbalanced-learn over-sampling guide: https://imbalanced-learn.org/stable/over_sampling.html): **BorderlineSMOTE** only generates near minority points that sit close to the boundary; **ADASYN** puts more points where the minority is harder to learn; **SVMSMOTE** uses SVM support vectors to choose the region; **KMeansSMOTE** clusters first and oversamples dense clusters; **G-SMOTE** replaces the segment with a truncated hyper-spheroid around each minority point, recovering SMOTE as a special case. The hybrid samplers combine SMOTE with cleaning: **SMOTE + Tomek links** and **SMOTE + ENN** remove points that end up ambiguous (imbalanced-learn combination guide: https://imbalanced-learn.org/stable/combine.html).

None of these is automatically better. Wainer's evaluation across 58 datasets found the best algorithm varies by metric and family, and recommends testing the top candidates rather than trusting a default (Wainer 2023: https://arxiv.org/abs/1810.07168).

## Class weights, thresholds and losses

**Class weights** multiply the loss of each class, usually inversely with its frequency. In scikit-learn, `class_weight='balanced'` uses `n_samples / (n_classes * count_class)`, so a class with 10 examples among 1000 gets 50× the weight of a class with 500 (scikit-learn LogisticRegression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). This is equivalent to changing the prior, and it shifts the effective decision threshold. It is cheap, needs no new rows, and works with any estimator that accepts weights.

**Threshold tuning** leaves the model alone and moves the cut-off on the predicted score. If the default 0.5 is not the operating point you need, pick t on a validation set to maximize the metric you actually care about (recall at precision ≥ 0.8, F1, expected cost). The ranking metrics (ROC AUC, AP) do not change; only the confusion matrix does. Report the threshold with the number, or nobody can reproduce it.

**Focal loss** reshapes cross-entropy so easy examples contribute less:

```
FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)
```

with γ = 2, an example at p_t = 0.9 gets 100× lower loss than cross-entropy, and one at p_t ≈ 0.968 gets 1000× lower; the authors found γ = 2 best and used α = 0.25 in their experiments (Lin et al. 2017: https://arxiv.org/abs/1708.02002). It was designed for dense object detection, where the foreground is a tiny fraction of anchors, and it is now common in any heavily skewed neural task.

## Ensembles

Instead of one balanced sample, train many models on different balanced samples and average them (imbalanced-learn ensemble guide: https://imbalanced-learn.org/stable/ensemble.html):

- **BalancedBaggingClassifier**: bagging where each base estimator is trained on a random undersample of the majority class.
- **EasyEnsembleClassifier**: many AdaBoost learners, each on a different balanced undersample.
- **RUSBoostClassifier**: boosting with random undersampling at each iteration, so hard minority cases get more weight.
- **BalancedRandomForestClassifier**: each tree sees a balanced bootstrap.

Ensembles usually keep more majority information than a single undersample, at the cost of training time and a model that is harder to explain.

## What the evidence actually says

This is where the topic gets honest, and it is worth reading the primary evaluations rather than the folklore.

- **Oversampling is the most consistent winner in CNNs** for ROC AUC, and thresholding should be applied when the number of correctly classified cases matters; the optimal undersampling ratio depends on the imbalance (Buda et al. 2018: https://arxiv.org/abs/1710.05381).
- **But the winner depends on the metric.** Across 58 datasets and eight metrics, "the effectiveness of each strategy significantly varies depending on the metric used"; for AUC or G-mean, oversampling is highly recommended (Wainer 2023: https://arxiv.org/abs/1810.07168).
- **Resampling does not create discrimination.** In logistic-regression simulations, "correcting class imbalance did not result in better prediction models ... The imbalance corrections resulted in inaccurate probability estimates without improving discrimination in terms of AUROC" (van den Goorbergh et al. 2022: https://arxiv.org/abs/2202.09101). If you need probabilities, resampling is dangerous unless you recalibrate.
- **PR beats ROC for skewed evaluation**, but only if you plot the right baseline (Saito & Rehmsmeier 2015; Davis & Goadrich 2006).
- **Imbalance is one problem among several.** Overlap, noise, small sample size and within-class imbalance often matter more than the ratio itself (He & Garcia 2009; Johnson & Khoshgoftaar 2019: https://doi.org/10.1186/s40537-019-0192-5; Ghosh et al. 2022: https://doi.org/10.1007/s10994-022-06268-8).
- **In NLP**, the skew is everywhere and the right remedy is task-specific: resampling, loss weighting, data augmentation and staged training all have wins and losses (Henning et al. 2022: https://arxiv.org/abs/2210.04675).

The pattern: resampling changes *what the model pays attention to*, not *what it can see*. It helps when the problem is attention; it does not help when the classes overlap or the minority sample is too small to learn from. That is why the checklist below starts with the metric and the split, not with SMOTE.

## A protocol that does not fool you

1. **Split first, stratified.** Keep the test set at the natural prevalence; the model must be judged on the world it will meet.
2. **Resample only inside the training folds.** "There is a common pitfall that corresponds to resample the entire dataset before splitting it into a train and a test partitions ... we might use information of samples which will be later used as testing samples which is the typical data leakage issue." (imbalanced-learn common pitfalls: https://imbalanced-learn.org/stable/common_pitfalls.html) Use an `imblearn.pipeline.Pipeline` so the sampler is fitted per fold and never sees validation data.
3. **Fix the metric before you start.** Accuracy is banned under skew. Use AP or ROC AUC for ranking, plus recall/precision or expected cost at the operating point.
4. **Tune the threshold on validation data**, never on the test set, and report it.
5. **Report the confusion matrix and the prevalence**, not just one score.
6. **Report uncertainty.** Repeated stratified CV or bootstrap intervals; a 0.02 AP difference on 10 positives is likely noise.
7. **Check calibration if the score is a probability.** Reliability diagram and Brier score; recalibrate after any resampling that changes the prior.
8. **Slice by group.** Overall recall can hide a subgroup where the model is blind.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="Wrong flow: resample the whole dataset, then split, so the test set is balanced and optimistic. Right flow: split first, resample only inside the training folds, keep the test set at the real prevalence.">
<defs><marker id="r140fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where resampling goes</text>
<text class="s wa" x="20" y="48">wrong: resample then split</text>
<rect class="bx" x="20" y="58" width="100" height="34" rx="5"/>
<text class="s mono" x="70" y="80" text-anchor="middle">all data</text>
<rect class="bxw" x="150" y="58" width="110" height="34" rx="5"/>
<text class="s mono" x="205" y="80" text-anchor="middle">resample 50/50</text>
<rect class="bx" x="290" y="58" width="60" height="34" rx="5"/>
<text class="s mono" x="320" y="80" text-anchor="middle">split</text>
<path class="ln" d="M120,75 H148" marker-end="url(#r140fa)"/>
<path class="ln" d="M260,75 H288" marker-end="url(#r140fa)"/>
<text class="s wa" x="290" y="110">test is balanced:</text>
<text class="s wa" x="290" y="126">too optimistic</text>
<text class="s ok" x="20" y="166">right: split then resample the train folds</text>
<rect class="bx" x="20" y="176" width="100" height="34" rx="5"/>
<text class="s mono" x="70" y="198" text-anchor="middle">all data</text>
<rect class="bx" x="150" y="176" width="70" height="34" rx="5"/>
<text class="s mono" x="185" y="198" text-anchor="middle">split</text>
<path class="ln" d="M120,193 H148" marker-end="url(#r140fa)"/>
<rect class="bxo" x="245" y="150" width="175" height="40" rx="5"/>
<text class="s mono" x="332" y="168" text-anchor="middle">train: resample in CV</text>
<text class="s m" x="332" y="184" text-anchor="middle">fit the sampler per fold</text>
<rect class="bx" x="245" y="205" width="175" height="40" rx="5"/>
<text class="s mono" x="332" y="223" text-anchor="middle">test: untouched</text>
<text class="s m" x="332" y="239" text-anchor="middle">real prevalence</text>
<path class="ln" d="M220,186 H243" marker-end="url(#r140fa)"/>
<path class="ln" d="M220,200 H243" marker-end="url(#r140fa)"/>
<text class="s m" x="20" y="272">Leakage makes the score look better</text>
<text class="s m" x="20" y="290">and the model worse in production.</text>
</svg>
<figcaption>Resampling before the split balances the test set and leaks information. Split first, resample inside each training fold, leave the test set alone.</figcaption>
</figure>

## Code

A minimal correct setup. `imblearn.pipeline.Pipeline` fits the sampler inside each CV fold, so the validation fold is never resampled:

```python
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

pipe = Pipeline([
    ("smote", SMOTE(k_neighbors=5, random_state=0)),
    ("model", HistGradientBoostingClassifier(random_state=0)),
])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_validate(pipe, X_train, y_train, cv=cv,
                        scoring={"ap": "average_precision", "roc": "roc_auc"})
print(scores["test_ap"].mean(), scores["test_roc"].mean())
```

Then fit on all of `X_train`, pick the threshold on a validation split, and touch `X_test` once.

## Summary

- Imbalance is a problem of **metric, prior and information**, not just counts.
- Accuracy is useless at 1% positives; use AP, ROC AUC, balanced accuracy, MCC, and a confusion matrix at a chosen threshold.
- PR's no-skill line is the prevalence; ROC's is the diagonal. That is why PR is harsher.
- Resampling changes the prior and the attention; it does not add information, and it can wreck calibration.
- SMOTE interpolates between minority neighbours: better than copies in many cases, but it can synthesize noise near the boundary and struggles in high dimensions.
- Class weights and threshold tuning are cheap first moves; ensembles are the expensive, often stronger option.
- The only reliable rule is the protocol: split first, resample inside the fold, declare the metric, tune the threshold on validation, and report the matrix.
