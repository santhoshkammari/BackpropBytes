# Anomaly Detection

*Finding the weird stuff in your data*

## Idea
Bad cases are rare and keep changing, so we learn what "normal" looks like and flag what does not fit. This section goes from the one-line z-score to autoencoders, then to fair evaluation and life in production.

## Picture
```mermaid
flowchart LR
  A["Lots of normal data<br/>few anomalies"] --> B["Learn normal"]
  B --> C["Z-score<br/>one feature"]
  B --> D["Mahalanobis<br/>correlated features"]
  B --> E["Isolation Forest<br/>short path = anomaly"]
  B --> F["LOF<br/>local density"]
  B --> G["One-Class SVM<br/>kernel boundary"]
  B --> H["Autoencoder<br/>high reconstruction error"]
  C --> I["Score and threshold"]
  D --> I
  E --> I
  F --> I
  G --> I
  H --> I
  I --> J["Evaluate: PR-AUC, Precision at k"]
  J --> K["Production: drift, retrain, recalibrate"]
```

Anomaly detection fits poorly in supervised-learning box. No tidy train/test split, no clear loss function, no accuracy target. Still shows up in real work — manufacturing alerts, fraud pipelines, ML model health checks. Here comes dive.

Anomaly detection — also called outlier detection or novelty detection — identifies data points that deviate meaningfully from expected pattern. Field gained momentum in late 1990s and early 2000s because credit-card fraud, network intrusion, and industrial monitoring needed automated detection. Today it powers fraudulent-transaction detection, defective-product flagging, and sensor-drift detection in IoT systems.

## The Core Flip — Learning Normal to Find Abnormal

Most machine learning learns target: given features, predict label. Anomaly detection flips script. We learn what **normal** looks like, then flag points that do not fit. Reason: cannot collect all bad stuff. Fraudsters invent new tricks. Manufacturing defects appear in unseen forms. Sensor failures produce readings no engineer put in training set. Abnormal space is huge and shifting; normal space is more stable and well sampled.

Concrete example. Small factory has packaging machine with three temperature sensors — motor, sealing head, conveyor belt. Healthy day: motor near 70°C, sealing head near 150°C, conveyor near 35°C. We have thousands of hours of normal data. We have maybe two true overheating incidents in past year. Binary classifier with two positive examples fails. Model that memorizes shape of normal and screams on difference works.

Core idea: learn normal, flag different. This thread connects every method in this section, from one-line z-score to deep autoencoder. Keep it in mind. It's compass.

## Z-Score — The Simplest Detector

Z-score sits in every statistician's pocket. It measures how many standard deviations point lies from mean: **z = (x − μ) / σ**, where μ is mean and σ is standard deviation. z = 0 means reading sits at average. z = 3 means three standard deviations above. Classic rule: flag anything with |z| > 3 as anomalous.

Factory example. Motor-temperature sensor has five recent readings: 69, 71, 70, 72, 68. Mean is 70. Standard deviation is about 1.58. New reading 74 gives z = (74 − 70) / 1.58 ≈ 2.53 — elevated but within bounds. Reading 85 gives z ≈ 9.49 — far outside seen range. That one deserves alert.

Z-score is univariate. It looks at one feature at time. It also assumes data is roughly Gaussian. If sensor readings are skewed or heavy-tailed, ±3 threshold misfires — too many false alarms or missed anomalies. Still, for quick sanity check on one well-behaved measurement, nothing beats it for simplicity and interpretability.

#### 💡 When z-scores break

Multiple modes break z-scores. Mean and standard deviation stop being useful summaries. Reading between two humps can get low z-score even when region holds no real data. For multimodal data, use density-based methods farther down page.

## Mahalanobis Distance — Handling Correlated Features

Here z-score breaks. Factory has three sensors, not one. Motor temperature and sealing-head temperature are correlated because both share heating element. Z-score checks each sensor alone, so 78°C on motor and 160°C on sealing head may look only mildly high. Combination can still be danger sign — motor unusually cool relative to sealing head. We need distance measure that follows shape and orientation of data cloud, not one that isolates each dimension.

Mahalanobis distance does this. Formula:

**D(x) = √( (x − μ)ᵀΣ⁻¹ (x − μ) )**

Piece breakdown. **x** is point we score — vector of three sensor readings. **μ** is mean vector, one average per sensor. **Σ** is covariance matrix; it captures how much each sensor varies and how sensors vary *together*. **Σ⁻¹** is inverse; it effectively "un-correlates" features. **(x − μ)ᵀ** turns column vector into row so matrix multiplication works. Square root brings result back to distance units.

Intuition matters. Imagine normal data as elongated ellipse in 2D — cigar tilted 45 degrees. Euclidean distance, or independent z-scores, draws circles around center, so tip-of-cigar point looks as far away as point far off to side. Tip point is normal. Mahalanobis distance draws ellipses that match actual data shape. Tip gets small distance. Side point gets large distance. Same idea: measure "how many standard deviations away" along data's natural axes, not coordinate axes.

Practical gotcha. Estimating covariance matrix Σ needs enough data for number of features. If training data contains outliers, those outliers drag covariance toward themselves and look less anomalous. Chicken-and-egg problem. Fix: **Minimum Covariance Determinant (MCD)**, robust estimator that finds subset of points — typically 50–75% of data — whose covariance matrix has smallest determinant, effectively ignoring extreme points when computing covariance. Scikit-learn provides this via `sklearn.covariance.MinCovDet`.

## Isolation Forest — The Workhorse

Statistical methods start journey, but real data breaks distributional assumptions. We want tool with no shape assumptions and easy handling for fifty features or three. Isolation Forest, published by Liu, Ting, and Zhou in 2008, fits job. Industry uses it as default first anomaly detector for good reason.

### Random Chopping: The Core Intuition

Core intuition: random chopping. Whole log needs many chops; small twig gets isolated fast. Anomalies are twigs. Normal points are log chunks. Number of random chops needed to isolate point becomes anomaly score.

More precise view. Isolation Forest builds ensemble of **isolation trees**. Each tree repeatedly picks random feature and random split value between current minimum and maximum, then partitions data. Process stops when each point sits alone in leaf or tree hits maximum depth. Point isolated after few splits has short **path length**. Point inside dense cluster needs many splits and gets long path length.

### A Tiny Walk-Through

Tiny example. Six 2D points: five in tight cluster around (5, 5), one outlier at (−3, 8). Build one isolation tree. First split: feature x₁, split value 1.0. Outlier goes left alone. Path length: 1. Normal points go right and need several more splits, giving path lengths of 3–5. Average across many trees. Outlier keeps shortest path.

### The Scoring Formula

Raw path lengths become score between 0 and 1:

**s(x, n) = 2^(−E(h(x)) / c(n))**

Score pieces. **E(h(x))** is average path length of point x across forest. **c(n)** is average path length of unsuccessful search in Binary Search Tree (BST) with n points; it normalizes scores across dataset sizes. s near 1 means very short paths and likely anomaly. s near 0.5 means average path length and blended-in point. Scores near 0 mean points deeper than average and solidly normal. BST normalization stays because it gives well-calibrated scores across very different datasets.

### The contamination Parameter — The One Knob That Matters

Key knob: `contamination`. In scikit-learn `IsolationForest`, it tells model what fraction of training data you believe is anomalous. It shifts decision threshold on internal anomaly scores: too high flags normal points, too low misses real anomalies. Use domain knowledge. If fraud is about 0.1% of transactions, set `contamination=0.001`. If you do not know, set `contamination="auto"` and work with raw `decision_function` scores, then choose threshold from cost of false positives vs missed detections.

Factory data goes through it now.

```python
import numpy as np
from sklearn.ensemble import IsolationForest

# Five normal readings from 3 sensors: [motor, sealing_head, conveyor]
X_normal = np.array([
    [70, 150, 35],
    [69, 148, 34],
    [71, 152, 36],
    [70, 149, 35],
    [72, 151, 34],
])
# Simulate more normal data by adding small noise
rng = np.random.RandomState(42)
X_train = X_normal[rng.choice(5, size=200)] + rng.normal(0, 1.5, (200, 3))

# New readings to score — one normal, one suspicious
X_test = np.array([
    [71, 150, 35],   # looks perfectly normal
    [85, 140, 50],   # motor and conveyor running hot, sealing head cool
])

iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iso.fit(X_train)

scores = iso.decision_function(X_test)  # higher = more normal
preds = iso.predict(X_test)             # 1 = normal, -1 = anomaly
for i, (s, p) in enumerate(zip(scores, preds)):
    label = "normal" if p == 1 else "ANOMALY"
    print(f"Reading {i}: score={s:.3f}  → {label}")
```

First reading scores positive; it sits well inside normal cloud. Second reading has hot motor, cool sealing head, and warm conveyor, so score goes negative and detector flags it. Two hundred trees and one `fit` call give working detector.

#### 💡 Extended Isolation Forest

Classic Isolation Forest uses one-axis splits, so decision boundaries are axis-aligned. Bias appears when anomalies lie along diagonal directions in feature space. **Extended Isolation Forest** (Hariri et al., 2019) uses random hyperplane cuts instead, so it captures anomalies in any orientation better. PyPI package `eif` provides implementation.

## Local Outlier Factor — Density-Aware Detection

Isolation Forest is powerful, but blind spot exists: it applies same suspicion across whole feature space. Normal data can live in clusters with very different densities. Factory may have daytime mode with tight cluster and nighttime "low-power" mode with wider spread. Point between clusters may not get short isolation path, but region still has no real data. Need density-aware method.

This is **Local Outlier Factor (LOF)**. Use **neighborhood watch** intuition. Each data point is house. LOF asks: "Is this house's neighborhood as densely populated as its neighbors' neighborhoods?" If nearby streets are crowded but your immediate area is empty, you stand out — even if city center is close.

### The Mechanics, Step by Step

LOF uses three layers. First, find **k nearest neighbors** for each point, usually k = 10–50. Next, compute **reachability distance** from A to B: max(actual distance A→B, B's k-distance). This prevents tiny distances inside very tight clusters and smooths local density estimate.

Next, compute **Local Reachability Density (LRD)** of each point: inverse of average reachability distance to its k neighbors. High LRD means dense neighborhood. Low LRD means spread-out neighbors. Finally, compute **LOF score**: average ratio of neighbors' LRDs to point's own LRD. Score near 1.0 means density matches neighbors; point fits in. Score well above 1.0 means local neighborhood is much sparser than neighbors' neighborhoods; point stands out.

```python
from sklearn.neighbors import LocalOutlierFactor

# Same factory data as before
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.05,
    novelty=False  # scoring the training data itself
)
lof_preds = lof.fit_predict(X_train)
lof_scores = lof.negative_outlier_factor_  # more negative = more anomalous

n_anomalies = (lof_preds == -1).sum()
print(f"LOF flagged {n_anomalies} points out of {len(X_train)}")
```

Code scores every point in training set. Points deep inside dense regions get scores close to −1, which scikit-learn confusingly treats as normal. Points in sparse regions get much more negative scores.

#### ⚙️ novelty=True vs novelty=False

With `novelty=False`, LOF runs in **transductive** mode and scores training data itself. Call `fit_predict`; get label for every training point. With `novelty=True`, LOF runs in **inductive** mode. Train on clean data, then call `predict` on new unseen points. Production usually wants this: train on yesterday's known-good sensor readings, then score today's stream.

LOF shines on clusters with different densities. That is exactly where Isolation Forest struggles. Cost exists. Distance computations degrade in high dimensions — "curse of dimensionality" — and naive implementation is O(n²) in memory and time without spatial indexing. Beyond about 100K points, use approximate nearest neighbors or choose different method.

## One-Class SVM — A Boundary in Kernel Space

One-Class SVM takes different path. Instead of distances, densities, or path lengths, it learns **decision boundary** that wraps around normal data. Points outside boundary are anomalous.

Mechanics borrow from classic Support Vector Machine. Algorithm maps data into high-dimensional space with **kernel function**, usually Radial Basis Function or RBF kernel, then finds hyperplane that separates data from origin with maximum margin. Key parameter is **ν (nu)**. It controls trade-off: `nu=0.05` allows up to 5% of training points outside boundary. It is also upper bound on outlier fraction and lower bound on support-vector fraction.

One-Class SVM works on small, clean datasets with sharp boundary between normal and abnormal. Training cost scales between O(n²) and O(n³), so method becomes impractical past about 10,000 points. For larger data, Isolation Forest is almost always better. Literature and legacy codebases still use One-Class SVM, and some niche cases — small sensor datasets with very clean training data — still fit it well.

## Autoencoders — The Photocopier That Catches Imposters

Autoencoder intuition. Train photocopier only on cat pictures. Cat photos reconstruct well — whiskers, ears, tails. Feed dog photo. Output looks wrong: blurry ears, curled tail, wrong snout. **Reconstruction error** goes high. High error becomes anomaly signal.

An **autoencoder** is neural network trained to reconstruct its own input. Encoder compresses input into low-dimensional **latent representation**; decoder reconstructs original input from bottleneck. Train on normal data. Network learns patterns of normality in bottleneck. At inference time, normal inputs reconstruct with low error, while anomalous inputs — patterns unseen during training — reconstruct poorly and produce high error.

Threshold setting is hard. One approach: compute reconstruction errors on validation set of known-normal data, then set threshold at 95th or 99th percentile. Another: use handful of known anomalies for calibration. Strong starting point: plot reconstruction-error distribution and look for natural gap between normal and anomalous regions. Human judgment still matters.

Two variants matter. **LSTM autoencoders** use Long Short-Term Memory recurrent layers in encoder and decoder, so they fit time-series anomaly detection well — exactly what factory sensors produce. They reconstruct windows of sequential readings, catching unusual temporal patterns instead of only unusual single values. **Variational Autoencoders (VAEs)** add probabilistic view: each input maps to distribution in latent space, not single point. That gives natural anomaly score — reconstruction probability — instead of raw error, which can be easier to calibrate.

## Evaluation — Why This Is Harder Than Classification

Evaluation is harder than classification. Core reason: anomalies are rare, often below 1% of data. This rarity breaks evaluation tools built for balanced classification.

### The Accuracy Trap

Accuracy is trap. Model that predicts "normal" for every input can reach 99.97% accuracy on credit-card fraud data. Number is useless. It says nothing about finding 0.03% that matters. Use metrics that focus on rare positives.

### PR-AUC over ROC-AUC

**ROC-AUC** measures trade-off between true positive rate and false positive rate. Balanced classification uses it often, but anomaly detection suffers from it. When positive class is tiny, even mediocre model can keep false positive rate low in relative terms and inflate ROC-AUC. Model that catches 50% of frauds while flagging 1% of normal transactions looks good on ROC-AUC. In operations, 1% of million normal transactions means 10,000 false alarms. Terrible result.

**PR-AUC** is more honest. Precision asks: "Of flagged points, how many are real anomalies?" Recall asks: "Of real anomalies, how many did model catch?" PR curve plots precision against recall across thresholds, and area under curve penalizes many false positives. When anomaly rate is below 1%, PR-AUC gives more realistic picture of real-world performance.

### Precision@k — The Operational Metric

Operational teams care about top alerts, not whole ranking. Fraud team that can review 200 alerts per day needs quality in top 200. **Precision@k** asks: of k most anomalous points, how many are truly anomalous? If 180 of top 200 are real, Precision@200 is 0.9 and team wins. If only 40 are real, team wastes 80% of time no matter what PR-AUC says.

#### 🎯 A practical guideline

Practical rule. Report PR-AUC during development for model comparison. Report Precision@k for stakeholders, with k matching daily review capacity or operational budget. Together they cover model selection and operational readiness.

## Production Reality — Drift, Thresholds, and Retraining

Notebook success is easy. Six months of production success is different challenge. Gap between them kills most projects.

### Concept Drift

Normal changes over time. Factory machine runs cooler in winter and hotter in summer. Fraud model trained on last year's attacks misses this year's schemes. This is **concept drift**: statistical properties shift, and old anomalies can become new normal, or reverse. If you ignore drift, precision degrades until detector misses real anomalies or floods team with false alarms.

### Retraining Strategies

Common strategy: periodic retraining on sliding window of recent data — example, retrain weekly on last 30 days. Works when drift is gradual. Faster drift may need daily retraining or online learning updates. Hard part: keep retraining data clean. Burst of undetected anomalies can contaminate window, and model learns them as normal. Some teams keep human-reviewed "gold standard" dataset updated less often but with higher confidence.

### Threshold Calibration Over Time

Stable model still needs moving threshold. Seasonal patterns, business growth, and data-volume changes can shift anomaly-score distribution. Teams often set threshold once, then forget it. Months later detector flags nothing because score distribution drifted upward. Fix: monitor score distribution continuously, alert on alert rate itself, and recalibrate thresholds monthly or whenever distribution shifts by more than one standard deviation.

## Which Method When?

Method choice depends on data size, dimensionality, density structure, and operational constraints. No single method wins everywhere.

| **Method** | **Best When** | **Avoid When** | **Scales To** | **Key Assumption** |
|---|---|---|---|---|
| **Z-Score** | Single feature, roughly Gaussian | Correlated features, multimodal data | Any size | Unimodal, symmetric distribution |
| **Mahalanobis Distance** | Few correlated features, Gaussian-ish | High dimensions, contaminated training data | Any size (with MCD for robustness) | Elliptical distribution |
| **Isolation Forest** | General default — no distributional assumptions | Variable-density clusters | Millions of rows | Anomalies are few and different |
| **Local Outlier Factor** | Variable-density clusters | High dimensions (>50), very large datasets | ~100K rows | Local density is meaningful |
| **One-Class SVM** | Small data, clean training set, sharp boundary | Large data, messy or overlapping boundaries | ~10K rows | Smooth boundary in kernel space |
| **Autoencoder** | Complex patterns, images, time series, high dimensions | Small data, no deep learning infrastructure | Any size (GPU) | Normal data has learnable structure |

Default workflow: start with Isolation Forest. If data shows multi-density structure, try LOF. If features are low-dimensional and roughly Gaussian, check Mahalanobis distance first for speed and interpretability. Use autoencoders when data is rich enough to justify complexity — sensor time series, images, high-dimensional embeddings. Use One-Class SVM last, for small clean datasets where nothing else fits.

## Recall
1. Why does anomaly detection learn "normal" instead of training a classifier on anomalies?
2. When does the z-score fail, and what does Mahalanobis distance add?
3. How does Isolation Forest score a point, and what does the contamination parameter do?
4. What does an LOF score well above 1.0 mean?
5. How does an autoencoder flag an anomaly, and how can you set its threshold?
6. Why is PR-AUC better than ROC-AUC here, and why report Precision@k?
7. What is concept drift, and how do teams handle it?

<details><summary>Answers</summary>

1. The abnormal space is huge and keeps shifting (new fraud tricks, unseen defects), and there are very few examples of it. Normal space is more stable and well sampled.
2. It looks at one feature at a time and assumes roughly Gaussian, unimodal data; skew, heavy tails or several modes make the ±3 rule misfire. Mahalanobis uses the covariance matrix, so it measures distance along the data's natural, correlated axes (ellipses, not circles).
3. Random splits on random features isolate points; anomalies get isolated in few splits (short average path length), giving a score near 1. Contamination is the fraction of training data you believe is anomalous; it shifts the decision threshold.
4. The point's local neighborhood is much sparser than its neighbors' neighborhoods, so it stands out.
5. Trained only on normal data, it reconstructs normal inputs well and unseen patterns badly, so high reconstruction error is the anomaly signal. Set the threshold at the 95th or 99th percentile of errors on known-normal validation data, calibrate with a few known anomalies, or look for a gap in the error distribution.
6. With a tiny positive class, ROC-AUC stays high even with many false alarms in absolute numbers; PR-AUC penalizes false positives. Precision@k matches what the review team can handle each day (e.g. the top 200 alerts).
7. Normal changes over time (seasons, new attacks). Retrain on a sliding window of recent, clean data, keep a human-reviewed gold set, monitor the score distribution and alert rate, and recalibrate thresholds.

</details>

## Related on BackpropBytes
- [141 — Spatial Search — Finding Neighbors, and Knowing When to Stop](../topics/141-spatial-search-finding-neighbors-and-knowing-when-to-stop.html)
- [119 — Catastrophic cancellation; fixes: Kahan summation, Welford variance](../topics/119-catastrophic-cancellation-fixes-kahan-summation-welford-variance.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [12 MLOps](../parts/12-mlops.html)
