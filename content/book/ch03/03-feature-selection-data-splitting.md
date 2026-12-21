# Feature Selection & Data Splitting

*Selection · Splitting · Leakage*

## Idea
Pick only the features that help, and split data so the test score is honest. If either step is wrong, the reported performance means nothing.

## Picture
```mermaid
flowchart TD
    accTitle: Feature Selection & Data Splitting
    accDescr: Flowchart: All engineered features; Filter methods variance, correlation, mutual information; Wrapper methods RFE with CV; Embedded methods tree importance, Lasso; Selected ...
  A["All engineered features"] --> B["Filter methods<br/>variance, correlation, mutual information"]
  B --> C["Wrapper methods<br/>RFE with CV"]
  B --> D["Embedded methods<br/>tree importance, Lasso"]
  C --> E["Selected features"]
  D --> E
  F["Full dataset"] --> G["Test set first<br/>sealed envelope"]
  F --> H["Train and validation"]
  H --> I["Split strategy<br/>stratified, time-based, group-based"]
  I --> J["Cross-validation for tuning"]
  E --> J
  J --> K["One final test score"]
  G --> K
```

Shipped fraud detection model. Validation looked brilliant, production no better than coin flip. Culprit: careless split leaked answer; features smuggled target into input.

Feature selection chooses input variables model sees. Data splitting partitions dataset for training, tuning, final evaluation. Together, they decide whether reported performance means anything. Get one wrong, build on sand.

## The Kitchen Pantry Problem

Imagine cooking dish, someone dumps whole grocery store on counter. Every spice, every grain, every obscure sauce. More ingredients do not make better cook. They make you slower, confused, more likely to ruin dinner with ingredient that does not belong.

Features work same way. You engineered 200 — transaction amount, time since last purchase, merchant category, IP geolocation, user age, 195 more. Many are noise. Some are near-duplicates. Few truly predict. Feature selection finds helpers, throws rest away.

This matters more than most realize. **Curse of dimensionality**: more features make feature space volume explode exponentially. Data points that felt dense in five dimensions become isolated specks in 500. Distance metrics break down — "nearest" and "farthest" neighbors end up almost equally far. This is **Hughes phenomenon**. Past some point, more features hurt model.

First time I read that more features could make things worse, I did not believe it. Felt like saying more information is bad. Math says otherwise. With 20 data points and 200 features, model lacks examples for general pattern. It memorizes. It overfits. Then it fails on new data.

Kitchen pantry analogy stays with us. First throw out stale ingredients. Then remove duplicates. Then taste-test rest to find ones that matter.

## Variance Threshold — Throwing Out the Dead Weight

First question for any feature: does it vary? Feature with same value in 99.99% of rows carries almost no information. Like spice jar full of air — takes counter space, adds nothing.

Consider tiny dataset of six customers in fraud system. One column is "country" and every row says "US." Feature has zero variance. It cannot distinguish fraud from legitimate transactions because value is same for everyone.

```python
from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=0.01)
X_filtered = selector.fit_transform(X)
kept = selector.get_support().sum()
print(f"Kept {kept} of {X.shape[1]} features")
```

Threshold 0.01 removes any feature with variance below 1%. For binary features, variance 0.01 means one value appears 99.5% of time, other 0.5%. Effectively dead.

This is fast — milliseconds, even on large datasets. Pantry version: open jars, throw out empty or expired ones. Great selection? No. Good counter cleanup before real work? Yes.

Limitation obvious: variance says nothing about predictive value. Feature with high variance can still be pure noise. Need something smarter.

## Correlation — Catching the Copycats

Two features moving in lockstep carry same information. If "transaction\_amount\_usd" and "transaction\_amount\_cents" both exist — one is 100× other — keeping both is redundant. Model gains nothing from second copy. Some models, like linear regression, get real numerical problems from multicollinearity.

**Pearson correlation** measures linear relationship between two variables on scale from −1 to +1. Correlation 0.95 means two features are nearly identical in linear signal.

```python
import numpy as np
import pandas as pd

corr_matrix = pd.DataFrame(X_filtered).corr().abs()
upper_triangle = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)
redundant = [col for col in upper_triangle.columns
             if any(upper_triangle[col] > 0.90)]
```

We scan upper triangle of correlation matrix to avoid self-comparisons and double-counting, then flag anything above 0.90. From each highly correlated pair, drop one — usually feature with lower individual correlation to target.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="A 4 by 4 correlation grid for usd, cents, age and hour. Only the upper triangle is read. The usd and cents cell is 1.00, above 0.90, so one of the pair is dropped."><title>A 4 by 4 correlation grid for usd, cents, age and hour. Only the upper triangle is read. The usd and cents cell is 1.00, above 0.90, so one of the pair is dropped.</title><desc>Read only the upper triangle; any pair above 0.90 is a copycat, so drop one of them (example values).</desc>
<text class="h" x="20" y="22">|corr|, upper triangle only</text>
<text class="s m" x="122" y="42" text-anchor="middle">usd</text>
<text class="s m" x="186" y="42" text-anchor="middle">cents</text>
<text class="s m" x="250" y="42" text-anchor="middle">age</text>
<text class="s m" x="314" y="42" text-anchor="middle">hour</text>
<text class="s m" x="80" y="76" text-anchor="end">usd</text>
<text class="s m" x="80" y="116" text-anchor="end">cents</text>
<text class="s m" x="80" y="156" text-anchor="end">age</text>
<text class="s m" x="80" y="196" text-anchor="end">hour</text>
<rect class="bx" x="90" y="50" width="64" height="40" rx="0"/>
<text class="s m" x="122" y="75" text-anchor="middle">·</text>
<rect class="bxw" x="154" y="50" width="64" height="40" rx="0"/>
<text class="mono s wa" x="186" y="75" text-anchor="middle">1.00</text>
<rect class="bxa" x="218" y="50" width="64" height="40" rx="0"/>
<text class="mono s" x="250" y="75" text-anchor="middle">0.12</text>
<rect class="bxa" x="282" y="50" width="64" height="40" rx="0"/>
<text class="mono s" x="314" y="75" text-anchor="middle">0.05</text>
<rect class="bx" x="90" y="90" width="64" height="40" rx="0"/>
<text class="s m" x="122" y="115" text-anchor="middle">·</text>
<rect class="bx" x="154" y="90" width="64" height="40" rx="0"/>
<text class="s m" x="186" y="115" text-anchor="middle">·</text>
<rect class="bxa" x="218" y="90" width="64" height="40" rx="0"/>
<text class="mono s" x="250" y="115" text-anchor="middle">0.12</text>
<rect class="bxa" x="282" y="90" width="64" height="40" rx="0"/>
<text class="mono s" x="314" y="115" text-anchor="middle">0.05</text>
<rect class="bx" x="90" y="130" width="64" height="40" rx="0"/>
<text class="s m" x="122" y="155" text-anchor="middle">·</text>
<rect class="bx" x="154" y="130" width="64" height="40" rx="0"/>
<text class="s m" x="186" y="155" text-anchor="middle">·</text>
<rect class="bx" x="218" y="130" width="64" height="40" rx="0"/>
<text class="s m" x="250" y="155" text-anchor="middle">·</text>
<rect class="bxa" x="282" y="130" width="64" height="40" rx="0"/>
<text class="mono s" x="314" y="155" text-anchor="middle">0.08</text>
<rect class="bx" x="90" y="170" width="64" height="40" rx="0"/>
<text class="s m" x="122" y="195" text-anchor="middle">·</text>
<rect class="bx" x="154" y="170" width="64" height="40" rx="0"/>
<text class="s m" x="186" y="195" text-anchor="middle">·</text>
<rect class="bx" x="218" y="170" width="64" height="40" rx="0"/>
<text class="s m" x="250" y="195" text-anchor="middle">·</text>
<rect class="bx" x="282" y="170" width="64" height="40" rx="0"/>
<text class="s m" x="314" y="195" text-anchor="middle">·</text>
<text class="s wa" x="360" y="80">&gt; 0.90:</text>
<text class="s wa" x="360" y="98">cents = 100</text>
<text class="s wa" x="360" y="116">× usd</text>
<text class="s ok" x="360" y="146">drop one</text>
<text class="s ok" x="360" y="164">of the pair</text>
<text class="s m" x="20" y="232">lower half and diagonal skipped: no repeats</text>
</svg>
<figcaption>Read only the upper triangle; any pair above 0.90 is a copycat, so drop one of them (example values).</figcaption>
</figure>

Pantry version: notice three bottles of olive oil — regular, extra virgin, "premium" that tastes same as extra virgin. Keep one. Toss duplicates.

But Pearson fails here. Pearson measures only *linear* relationships. If feature X and target Y relate in curved, U-shaped, or other nonlinear way, Pearson can return near zero — as if no relationship exists. For "distance from city center" predicting house prices, prices may be high in city core and wealthy suburbs but low between. Pearson shrugs: "no correlation." Omission lie.

## Mutual Information — The Nonlinear Detective

**Mutual information** does not care about relationship shape. It asks more basic question: how much does knowing one variable reduce uncertainty about other? If knowing customer's "average transaction amount" strongly helps predict fraud — linear, quadratic, weird staircase, anything — mutual information catches it.

Value ranges from 0 (complete independence — knowing one tells you nothing about other) upward toward infinity (knowing one perfectly determines other). Unlike Pearson's tidy −1 to +1, MI values are not directly comparable across datasets. Good for ranking features inside one dataset.

```python
from sklearn.feature_selection import mutual_info_classif

mi_scores = mutual_info_classif(X, y, random_state=42)
ranking = np.argsort(mi_scores)[::-1]

for i in ranking[:10]:
    print(f"Feature {i}: MI = {mi_scores[i]:.3f}")
```

I am still building intuition for MI estimation under hood — it partitions feature space and estimates probability densities, which gets computationally hairy with many features. But as ranking tool, it is remarkably reliable. Think metal detector that finds only iron (Pearson) versus one that finds any metal (MI).

These three techniques — variance threshold, correlation filtering, mutual information ranking — are **filter methods**. Name fits: they filter with statistics alone, without training model. Fast. Model-agnostic. Good first pass. But they judge each feature alone, or in pairs for correlation. They can miss features weak alone but strong together. For that, need different approach.

## Wrapper Methods — Search with Feedback

What if, instead of scoring features with statistics, we train model, check performance, then ask: "What happens if I remove this feature?" Core wrapper idea. Wrap model inside search loop — try subsets, measure performance, converge on best set.

**Recursive Feature Elimination (RFE)** is most common wrapper. It trains model on all features, ranks them by importance — coefficients for linear models, impurity reduction for trees — removes least important one, repeats. Cooking competition version: each round, weakest ingredient goes home.

```python
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier

rfe = RFECV(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    step=1, cv=5, scoring="f1", min_features_to_select=5
)
rfe.fit(X_train, y_train)
print(f"Optimal feature count: {rfe.n_features_}")
```

RFECV adds cross-validation, so you get reliable performance estimate at each feature count. Optimal number is where CV score peaks.

Cost is real. With 200 features and 5-fold CV, you train about 1,000 models. If each takes minute, compute bill is 16 hours. Bad for daily production pipeline. Fine for one-time feature audit on new dataset.

Subtle instability too. RFE can produce different feature sets from slightly different data samples, especially when features are correlated. If features A and B carry similar information, one run may keep A and drop B, another may do opposite. **Stability selection** helps: run selection on many random subsamples, keep only features that survive consistently. Compute cost grows again.

Pantry version: instead of eyeballing ingredients, cook 1,000 versions of dish, each time leaving one ingredient out, then see which removals change nothing. Thorough. Exhausting.

## Embedded Methods — Selection Baked Into Training

What if model itself decides which features matter while learning? That is embedded methods. Feature selection is not separate step — it is built into training.

Tree-based models like Random Forest and XGBoost naturally produce **feature importance scores**. Every time tree splits on feature, it records how much split reduced prediction error. Features used often, high in tree, get high importance. Features trees rarely use get low importance.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

importances = rf.feature_importances_
top_10 = np.argsort(importances)[-10:][::-1]
for idx in top_10:
    print(f"Feature {idx}: importance = {importances[idx]:.4f}")
```

This is computationally free — you already planned to train model, and importance scores come as byproduct. Limitation: scores are specific to model that made them. Feature Random Forest ignores may matter a lot to neural network with different inductive biases.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Filter methods score features with statistics and no model. Wrapper methods like RFE loop: train with CV, drop the weakest, repeat, about 1,000 models. Embedded methods train once and read importances or Lasso zeros."><title>Filter methods score features with statistics and no model. Wrapper methods like RFE loop: train with CV, drop the weakest, repeat, about 1,000 models. Embedded methods train once and read importances or Lasso zeros.</title><desc>Filters skip the model, wrappers retrain in a loop, embedded methods get selection free from one training run.</desc>
<defs><marker id="b0303a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0303b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Filter</text>
<text class="s ok" x="460" y="24" text-anchor="end">ms, no model</text>
<rect class="bx" x="20" y="34" width="110" height="34" rx="5"/><text class="s" x="75" y="55.2" text-anchor="middle">features</text>
<line class="ln" x1="130" y1="51" x2="156" y2="51" marker-end="url(#b0303a)"/>
<rect class="bx" x="158" y="34" width="150" height="34" rx="5"/><text class="s" x="233" y="55.2" text-anchor="middle">stats: var, corr, MI</text>
<line class="ln" x1="308" y1="51" x2="334" y2="51" marker-end="url(#b0303a)"/>
<rect class="bxo" x="336" y="34" width="124" height="34" rx="5"/><text class="s" x="398" y="55.2" text-anchor="middle">keep / drop</text>
<text class="h" x="20" y="104">Wrapper (RFE)</text>
<text class="s wa" x="460" y="104" text-anchor="end">~1,000 models</text>
<rect class="bx" x="20" y="114" width="110" height="34" rx="5"/><text class="s" x="75" y="135.2" text-anchor="middle">features</text>
<line class="la" x1="130" y1="131" x2="156" y2="131" marker-end="url(#b0303b)"/>
<rect class="bxa" x="158" y="114" width="150" height="34" rx="5"/><text class="s" x="233" y="135.2" text-anchor="middle">train + CV score</text>
<line class="la" x1="308" y1="131" x2="334" y2="131" marker-end="url(#b0303b)"/>
<rect class="bxw" x="336" y="114" width="124" height="34" rx="5"/><text class="s" x="398" y="135.2" text-anchor="middle">drop weakest</text>
<path class="la dash" d="M398,148 V168 H233 V150" marker-end="url(#b0303b)"/>
<text class="s ac" x="316" y="184" text-anchor="middle">repeat until CV score peaks</text>
<text class="h" x="20" y="222">Embedded</text>
<text class="s ok" x="460" y="222" text-anchor="end">free byproduct</text>
<rect class="bx" x="20" y="232" width="110" height="34" rx="5"/><text class="s" x="75" y="253.2" text-anchor="middle">features</text>
<line class="ln" x1="130" y1="249" x2="156" y2="249" marker-end="url(#b0303a)"/>
<rect class="bxa" x="158" y="232" width="150" height="34" rx="5"/><text class="s" x="233" y="253.2" text-anchor="middle">train once</text>
<line class="ln" x1="308" y1="249" x2="334" y2="249" marker-end="url(#b0303a)"/>
<rect class="bxo" x="336" y="232" width="124" height="34" rx="5"/><text class="s" x="398" y="245.2" text-anchor="middle">importance</text><text class="s" x="398" y="261.2" text-anchor="middle">or Lasso zeros</text>
<text class="s m" x="20" y="292">200 features × 5 folds ≈ 1,000 fits ≈ 16 h</text>
</svg>
<figcaption>Filters skip the model, wrappers retrain in a loop, embedded methods get selection free from one training run.</figcaption>
</figure>

## The L1 Geometry That Makes Lasso Special

**L1 regularization**, also called Lasso, does what L2 (Ridge) cannot: it drives feature coefficients to exactly zero. Not close. Exactly zero. Feature is gone. That makes Lasso real feature selector.

Reason: geometry. Hard to visualize beyond two dimensions, but 2D picture is enough. You want best coefficients for linear model. Without regularization, solution lands at unconstrained optimum. Add constraint: sum of absolute coefficient values must stay below budget.

In 2D, L1 constraint region is diamond — square rotated 45 degrees. L2 constraint region is circle. Loss function makes elliptical contours around unconstrained optimum. Expand contours until they touch constraint region. With L2 circle, touch point can be anywhere on smooth boundary — almost never axis, so both coefficients stay nonzero. With L1 diamond, contours usually hit corner first, and corners sit on axes where one coefficient is exactly zero.

Whole trick. Sharp corners of L1 diamond act like feature guillotine.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Two panels with axes w1 and w2. Loss ellipses grow from the unconstrained best fit. They first touch the L1 diamond at a corner on the w2 axis, so w1 is zero. They touch the L2 circle on its smooth edge, so both weights stay nonzero."><title>Two panels with axes w1 and w2. Loss ellipses grow from the unconstrained best fit. They first touch the L1 diamond at a corner on the w2 axis, so w1 is zero. They touch the L2 circle on its smooth edge, so both weights stay nonzero.</title><desc>The loss ellipse hits the diamond at a corner, where one weight is exactly zero; the circle has no corners.</desc>
<text class="h" x="20" y="22">L1 (Lasso): diamond</text>
<line class="ln" x1="30" y1="190" x2="230" y2="190"/>
<line class="ln" x1="100" y1="246" x2="100" y2="50"/>
<text class="s m" x="226" y="206" text-anchor="end">w1</text>
<text class="s m" x="94" y="58" text-anchor="end">w2</text>
<path class="bxa" d="M150,190 L100,140 L50,190 L100,240z"/>
<path class="ln" d="M180.4,149.1 L181.2,147.5 L181.9,145.9 L182.4,144.2 L182.8,142.4 L183.0,140.6 L183.1,138.7 L183.1,136.7 L182.9,134.8 L182.6,132.7 L182.1,130.7 L181.4,128.6 L180.7,126.4 L179.8,124.3 L178.7,122.2 L177.5,120.0 L176.2,117.8 L174.8,115.7 L173.2,113.6 L171.6,111.4 L169.8,109.3 L167.9,107.3 L165.9,105.2 L163.8,103.3 L161.6,101.3 L159.3,99.4 L156.9,97.6 L154.5,95.8 L152.0,94.1 L149.4,92.5 L146.8,90.9 L144.1,89.4 L141.4,88.0 L138.7,86.7 L136.0,85.5 L133.2,84.3 L130.4,83.3 L127.6,82.4 L124.8,81.6 L122.1,80.8 L119.3,80.2 L116.6,79.7 L114.0,79.3 L111.3,79.1 L108.8,78.9 L106.2,78.8 L103.8,78.9 L101.4,79.1 L99.1,79.3 L96.9,79.7 L94.7,80.2 L92.7,80.8 L90.8,81.6 L89.0,82.4 L87.2,83.3 L85.7,84.3 L84.2,85.5 L82.8,86.7 L81.6,88.0 L80.5,89.4 L79.6,90.9 L78.8,92.5 L78.1,94.1 L77.6,95.8 L77.2,97.6 L77.0,99.4 L76.9,101.3 L76.9,103.3 L77.1,105.2 L77.4,107.3 L77.9,109.3 L78.6,111.4 L79.3,113.6 L80.2,115.7 L81.3,117.8 L82.5,120.0 L83.8,122.2 L85.2,124.3 L86.8,126.4 L88.4,128.6 L90.2,130.7 L92.1,132.7 L94.1,134.8 L96.2,136.7 L98.4,138.7 L100.7,140.6 L103.1,142.4 L105.5,144.2 L108.0,145.9 L110.6,147.5 L113.2,149.1 L115.9,150.6 L118.6,152.0 L121.3,153.3 L124.0,154.5 L126.8,155.7 L129.6,156.7 L132.4,157.6 L135.2,158.4 L137.9,159.2 L140.7,159.8 L143.4,160.3 L146.0,160.7 L148.7,160.9 L151.2,161.1 L153.8,161.2 L156.2,161.1 L158.6,160.9 L160.9,160.7 L163.1,160.3 L165.3,159.8 L167.3,159.2 L169.2,158.4 L171.0,157.6 L172.8,156.7 L174.3,155.7 L175.8,154.5 L177.2,153.3 L178.4,152.0 L179.5,150.6 L180.4,149.1z"/>
<path class="ln dash" d="M197.6,159.1 L198.7,157.0 L199.6,154.8 L200.3,152.5 L200.9,150.1 L201.2,147.6 L201.3,145.1 L201.2,142.5 L201.0,139.8 L200.5,137.1 L199.9,134.3 L199.0,131.5 L198.0,128.6 L196.8,125.8 L195.4,122.9 L193.8,120.0 L192.0,117.1 L190.1,114.2 L188.0,111.4 L185.8,108.5 L183.3,105.7 L180.8,102.9 L178.1,100.2 L175.3,97.5 L172.3,94.9 L169.3,92.4 L166.1,89.9 L162.9,87.5 L159.5,85.2 L156.1,83.0 L152.5,80.9 L149.0,79.0 L145.4,77.1 L141.7,75.3 L138.0,73.7 L134.3,72.2 L130.5,70.8 L126.8,69.5 L123.1,68.4 L119.4,67.5 L115.7,66.7 L112.1,66.0 L108.5,65.5 L105.0,65.1 L101.5,64.8 L98.1,64.8 L94.8,64.8 L91.6,65.1 L88.5,65.5 L85.6,66.0 L82.7,66.7 L80.0,67.5 L77.4,68.4 L74.9,69.5 L72.6,70.8 L70.5,72.2 L68.5,73.7 L66.7,75.3 L65.1,77.1 L63.6,79.0 L62.4,80.9 L61.3,83.0 L60.4,85.2 L59.7,87.5 L59.1,89.9 L58.8,92.4 L58.7,94.9 L58.8,97.5 L59.0,100.2 L59.5,102.9 L60.1,105.7 L61.0,108.5 L62.0,111.4 L63.2,114.2 L64.6,117.1 L66.2,120.0 L68.0,122.9 L69.9,125.8 L72.0,128.6 L74.2,131.5 L76.7,134.3 L79.2,137.1 L81.9,139.8 L84.7,142.5 L87.7,145.1 L90.7,147.6 L93.9,150.1 L97.1,152.5 L100.5,154.8 L103.9,157.0 L107.5,159.1 L111.0,161.0 L114.6,162.9 L118.3,164.7 L122.0,166.3 L125.7,167.8 L129.5,169.2 L133.2,170.5 L136.9,171.6 L140.6,172.5 L144.3,173.3 L147.9,174.0 L151.5,174.5 L155.0,174.9 L158.5,175.2 L161.9,175.2 L165.2,175.2 L168.4,174.9 L171.5,174.5 L174.4,174.0 L177.3,173.3 L180.0,172.5 L182.6,171.6 L185.1,170.5 L187.4,169.2 L189.5,167.8 L191.5,166.3 L193.3,164.7 L194.9,162.9 L196.4,161.0 L197.6,159.1z"/>
<circle class="fm" cx="130" cy="120" r="3"/>
<circle class="fw" cx="100" cy="140" r="5"/>
<text class="s wa" x="20" y="262">touch at corner:</text>
<text class="s wa" x="20" y="280">w1 = 0 exactly</text>
<text class="h" x="260" y="22">L2 (Ridge): circle</text>
<line class="ln" x1="270" y1="190" x2="470" y2="190"/>
<line class="ln" x1="340" y1="246" x2="340" y2="50"/>
<text class="s m" x="466" y="206" text-anchor="end">w1</text>
<text class="s m" x="334" y="58" text-anchor="end">w2</text>
<circle class="bxa" cx="340" cy="190" r="50"/>
<path class="ln" d="M408.9,142.5 L409.5,141.3 L410.1,140.0 L410.5,138.7 L410.8,137.3 L410.9,135.9 L411.0,134.4 L411.0,132.9 L410.8,131.4 L410.6,129.8 L410.2,128.2 L409.7,126.6 L409.1,125.0 L408.4,123.3 L407.6,121.7 L406.7,120.0 L405.7,118.3 L404.6,116.7 L403.4,115.0 L402.1,113.4 L400.7,111.8 L399.2,110.2 L397.7,108.6 L396.1,107.1 L394.4,105.6 L392.6,104.1 L390.8,102.7 L388.9,101.3 L387.0,100.0 L385.0,98.7 L383.0,97.5 L380.9,96.4 L378.8,95.3 L376.7,94.3 L374.6,93.4 L372.5,92.5 L370.3,91.7 L368.2,91.0 L366.0,90.3 L363.9,89.8 L361.8,89.3 L359.7,88.9 L357.6,88.6 L355.6,88.4 L353.6,88.3 L351.7,88.2 L349.8,88.3 L347.9,88.4 L346.1,88.6 L344.4,88.9 L342.8,89.3 L341.2,89.8 L339.7,90.3 L338.3,91.0 L337.0,91.7 L335.8,92.5 L334.6,93.4 L333.6,94.3 L332.7,95.3 L331.8,96.4 L331.1,97.5 L330.5,98.7 L329.9,100.0 L329.5,101.3 L329.2,102.7 L329.1,104.1 L329.0,105.6 L329.0,107.1 L329.2,108.6 L329.4,110.2 L329.8,111.8 L330.3,113.4 L330.9,115.0 L331.6,116.7 L332.4,118.3 L333.3,120.0 L334.3,121.7 L335.4,123.3 L336.6,125.0 L337.9,126.6 L339.3,128.2 L340.8,129.8 L342.3,131.4 L343.9,132.9 L345.6,134.4 L347.4,135.9 L349.2,137.3 L351.1,138.7 L353.0,140.0 L355.0,141.3 L357.0,142.5 L359.1,143.6 L361.2,144.7 L363.3,145.7 L365.4,146.6 L367.5,147.5 L369.7,148.3 L371.8,149.0 L374.0,149.7 L376.1,150.2 L378.2,150.7 L380.3,151.1 L382.4,151.4 L384.4,151.6 L386.4,151.7 L388.3,151.8 L390.2,151.7 L392.1,151.6 L393.9,151.4 L395.6,151.1 L397.2,150.7 L398.8,150.2 L400.3,149.7 L401.7,149.0 L403.0,148.3 L404.2,147.5 L405.4,146.6 L406.4,145.7 L407.3,144.7 L408.2,143.6 L408.9,142.5z"/>
<path class="ln dash" d="M422.2,150.1 L423.0,148.5 L423.7,146.8 L424.3,145.1 L424.7,143.2 L424.9,141.3 L425.0,139.4 L425.0,137.3 L424.8,135.3 L424.4,133.2 L423.9,131.0 L423.3,128.9 L422.5,126.7 L421.5,124.5 L420.4,122.2 L419.2,120.0 L417.9,117.8 L416.4,115.5 L414.8,113.3 L413.0,111.1 L411.2,109.0 L409.2,106.8 L407.1,104.7 L405.0,102.7 L402.7,100.6 L400.3,98.7 L397.9,96.8 L395.4,94.9 L392.8,93.2 L390.1,91.5 L387.4,89.9 L384.6,88.3 L381.8,86.9 L379.0,85.5 L376.2,84.3 L373.3,83.1 L370.4,82.0 L367.5,81.1 L364.7,80.2 L361.8,79.5 L359.0,78.8 L356.2,78.3 L353.4,77.9 L350.7,77.6 L348.0,77.4 L345.4,77.4 L342.8,77.4 L340.4,77.6 L338.0,77.9 L335.7,78.3 L333.5,78.8 L331.4,79.5 L329.4,80.2 L327.5,81.1 L325.7,82.0 L324.1,83.1 L322.6,84.3 L321.2,85.5 L319.9,86.9 L318.8,88.3 L317.8,89.9 L317.0,91.5 L316.3,93.2 L315.7,94.9 L315.3,96.8 L315.1,98.7 L315.0,100.6 L315.0,102.7 L315.2,104.7 L315.6,106.8 L316.1,109.0 L316.7,111.1 L317.5,113.3 L318.5,115.5 L319.6,117.8 L320.8,120.0 L322.1,122.2 L323.6,124.5 L325.2,126.7 L327.0,128.9 L328.8,131.0 L330.8,133.2 L332.9,135.3 L335.0,137.3 L337.3,139.4 L339.7,141.3 L342.1,143.2 L344.6,145.1 L347.2,146.8 L349.9,148.5 L352.6,150.1 L355.4,151.7 L358.2,153.1 L361.0,154.5 L363.8,155.7 L366.7,156.9 L369.6,158.0 L372.5,158.9 L375.3,159.8 L378.2,160.5 L381.0,161.2 L383.8,161.7 L386.6,162.1 L389.3,162.4 L392.0,162.6 L394.6,162.6 L397.2,162.6 L399.6,162.4 L402.0,162.1 L404.3,161.7 L406.5,161.2 L408.6,160.5 L410.6,159.8 L412.5,158.9 L414.3,158.0 L415.9,156.9 L417.4,155.7 L418.8,154.5 L420.1,153.1 L421.2,151.7 L422.2,150.1z"/>
<circle class="fm" cx="370" cy="120" r="3"/>
<circle class="fo" cx="361.9" cy="145" r="5"/>
<text class="s ok" x="260" y="262">touch on smooth edge:</text>
<text class="s ok" x="260" y="280">both w1, w2 ≠ 0</text>
<text class="s m" x="20" y="306">small dot: best fit with no limit</text>
</svg>
<figcaption>The loss ellipse hits the diamond at a corner, where one weight is exactly zero; the circle has no corners.</figcaption>
</figure>

```python
from sklearn.linear_model import LassoCV
import numpy as np

lasso = LassoCV(cv=5, random_state=42).fit(X_train, y_train)
surviving = np.where(lasso.coef_ != 0)[0]
eliminated = np.where(lasso.coef_ == 0)[0]
print(f"Lasso kept {len(surviving)} features, eliminated {len(eliminated)}")
```

Regularization strength — controlled by lambda, which LassoCV tunes via cross-validation — sets how tight diamond is. Tighter diamond means fewer surviving features, higher bias, lower variance. Turn dial. Get tradeoff.

## The Sealed Envelope — Why Splitting Matters

Think of test set as sealed envelope with final exam. Study all you want (training). Quiz yourself with practice tests (validation). Envelope stays sealed until real exam. Peek during studying, score means nothing — memorization, not understanding.

Analogy not perfect, but lesson is. Test set gives honest, unbiased estimate of performance on unseen data. Each time you inspect test results and then tweak model, you tear envelope open more. Eventually it stops being test and becomes second practice exam. Reported "test accuracy" becomes self-lie.

Early career, I treated data splitting like formality. Split, train, evaluate, done. Then one deployment failed spectacularly — model's 97% validation accuracy became 52% in production. Lesson: how you split matters as much as what you build.

## Train, Validation, Test — Three Distinct Jobs

Make this concrete with fraud detection system. We have 100,000 transactions. We split them into three sets. Each has different job.

**Training set** is where model learns. It sees examples, adjusts parameters, builds internal picture of fraud. **Validation set** is tuning workbench. Use it to compare hyperparameters, try feature sets, decide on regularization. You will inspect validation scores many times. Fine — that is job. **Test set** is final one-time scorecard. Touch once. Report number. Live with result.

Common split ratios are 70/15/15 or 80/10/10. Conventions, not laws. With millions of rows, 98/1/1 can work — 1% of million is still 10,000 examples. With few hundred rows, fixed validation set is too noisy. Cross-validation is better.

```python
from sklearn.model_selection import train_test_split

# Always carve out the test set first — then split the remainder
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
)
```

Notice two-step process. First extract test set — seal envelope. Then split remainder into train and validation. 0.176 looks strange because 17.6% of remaining 85% is about 15% of total. We pass `stratify=y` to preserve fraud/legitimate ratio in each set. More soon.

<figure class="dg">
<svg viewBox="0 0 480 206" role="img" aria-label="A bar of 100,000 rows. Step 1 seals 15 percent as test. Step 2 splits the other 85,000 with 0.176, giving a validation set of about 15 percent and a train set of about 70 percent."><title>A bar of 100,000 rows. Step 1 seals 15 percent as test. Step 2 splits the other 85,000 with 0.176, giving a validation set of about 15 percent and a train set of about 70 percent.</title><desc>Seal the test set first, then split the rest; 0.176 of the 85% is about 15% of all rows.</desc>
<text class="h" x="20" y="22">100,000 transactions</text>
<rect class="bx" x="20" y="36" width="374" height="34" rx="0"/>
<text class="s" x="207" y="58" text-anchor="middle">temp: 85,000</text>
<rect class="bxw" x="394" y="36" width="66" height="34" rx="0"/>
<text class="s wa" x="427" y="58" text-anchor="middle">test</text>
<text class="s wa" x="20" y="92">step 1: test_size=0.15, sealed</text>
<rect class="bxa" x="20" y="110" width="308" height="34" rx="0"/>
<text class="s" x="174" y="132" text-anchor="middle">train ≈ 70,040</text>
<rect class="bxo" x="328" y="110" width="66" height="34" rx="0"/>
<text class="s ok" x="361" y="132" text-anchor="middle">val</text>
<rect class="bxw" x="394" y="110" width="66" height="34" rx="0"/>
<text class="s wa" x="427" y="132" text-anchor="middle">test</text>
<text class="s ac" x="20" y="166">step 2: 0.176 × 85,000 ≈ 14,960 ≈ 15%</text>
<text class="s m" x="20" y="194">70 / 15 / 15, stratify=y keeps fraud %</text>
<path class="ln dash" d="M394.0,70 V110"/>
</svg>
<figcaption>Seal the test set first, then split the rest; 0.176 of the 85% is about 15% of all rows.</figcaption>
</figure>

## Data Leakage — Contaminating the Crime Scene

If splitting keeps evaluation honest, leakage is how that discipline breaks. **Data leakage** happens when information unavailable at prediction time sneaks into training.

Analogy: crime scene. Detectives seal scene, wear gloves, log evidence. If investigator walks through in street shoes, tracks mud everywhere, touches things bare-handed, evidence is contaminated. Case falls apart in court. Leakage contaminates model evidence same way. Metrics look strong. Production truth says otherwise.

Several common sources cause this. Sneaky ones.

**Preprocessing leakage** is most common one in practice. You compute feature mean and standard deviation across *entire* dataset, then split. Now scaler carries test-set information into training. Fix is rigid: split first, then fit all preprocessors — scalers, imputers, encoders — on training set only, and apply fitted transformers to validation and test. Scikit-learn `Pipeline` enforces this automatically. Good practitioners do not scale outside pipeline.

**Target leakage** is subtler. Feature derived from target — or available only *after* target is known — hands model answer directly. In loan default model, "total\_payments\_made" is answer in disguise: if customer defaulted, payments stopped. At prediction time, when loan is issued, that number does not exist yet. Hospital mortality model using "total blood transfused" has same problem — total is finalized only after patient outcome is known.

**Temporal leakage** happens when time-ordered data gets shuffled randomly. Stock price model that sees tomorrow's data during training will look spectacular in validation and useless in practice. Fix comes below: time-based splitting.

**Group leakage** happens when same entity appears in both training and test. If patient has 20 medical records and 15 go to training while 5 go to test, model can learn patient-specific patterns — it recognizes patient, not general medicine.

Telltale sign of leakage is always same: performance looks too good. If model hits 99.8% accuracy on problem where domain experts expect 85%, do not celebrate. Investigate. Suspiciously good results come from leakage far more often than algorithmic brilliance.

## Stratified Splits — Preserving the Balance

Back to fraud detection dataset: suppose 2% of transactions are fraud. In random 80/20 split of 1,000 examples, test set gets 200 examples. Average fraud count is only 4. Random variation can easily give test set 0 or 1 fraud cases, making fraud evaluation meaningless.

**Stratified splitting** ensures every partition preserves original class distribution. If full dataset is 2% fraud, training is 2% fraud, validation is 2% fraud, test is 2% fraud. No accidents.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Two grids of 200 test rows. A random split by bad luck holds only 1 fraud row. A stratified split holds exactly 4, the expected 2 percent."><title>Two grids of 200 test rows. A random split by bad luck holds only 1 fraud row. A stratified split holds exactly 4, the expected 2 percent.</title><desc>A random 200-row test set can end up with 1 fraud case; stratifying locks in the expected 4.</desc>
<text class="h" x="20" y="22">Test set: 200 rows, 2% fraud</text>
<text class="s wa" x="20" y="46">random split</text>
<rect class="bx" x="20" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="66" width="7" height="7" rx="1"/>
<rect class="fa" x="190" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="20" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="30" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="40" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="50" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="60" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="70" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="80" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="90" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="100" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="110" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="120" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="130" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="140" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="150" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="160" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="170" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="180" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="190" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="200" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="210" y="146" width="7" height="7" rx="1"/>
<text class="s wa" x="20" y="176">fraud rows: 1</text>
<text class="s ok" x="256" y="46">stratified</text>
<rect class="bx" x="256" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="56" width="7" height="7" rx="1"/>
<rect class="fa" x="376" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="56" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="66" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="76" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="86" width="7" height="7" rx="1"/>
<rect class="fa" x="366" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="86" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="96" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="106" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="116" width="7" height="7" rx="1"/>
<rect class="fa" x="336" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="116" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="126" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="286" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="136" width="7" height="7" rx="1"/>
<rect class="bx" x="256" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="266" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="276" y="146" width="7" height="7" rx="1"/>
<rect class="fa" x="286" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="296" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="306" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="316" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="326" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="336" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="346" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="356" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="366" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="376" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="386" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="396" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="406" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="416" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="426" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="436" y="146" width="7" height="7" rx="1"/>
<rect class="bx" x="446" y="146" width="7" height="7" rx="1"/>
<text class="s ok" x="256" y="176">fraud rows: 4</text>
<text class="s m" x="20" y="202">expected 4; random luck can give 0 or 1</text>
</svg>
<figcaption>A random 200-row test set can end up with 1 fraud case; stratifying locks in the expected 4.</figcaption>
</figure>

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    train_fraud_pct = y[train_idx].mean() * 100
    val_fraud_pct = y[val_idx].mean() * 100
    print(f"Fold {fold}: train {train_fraud_pct:.1f}% fraud, val {val_fraud_pct:.1f}% fraud")
```

For classification problems, always use `stratify=y` in splits. Almost no downside. Big protection against bad luck.

For regression, target is continuous, so you cannot stratify directly. Workaround: bin target into quantile buckets and stratify on bins. Not perfect. Prevents all extreme values from landing in one split.

```python
import pandas as pd

y_binned = pd.qcut(y, q=5, labels=False, duplicates="drop")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y_binned, random_state=42
)
```

## Time-Based Splits — Never Peek at the Future

Everything so far assumes data points are independent — order does not matter. For time series, that assumption is catastrophically wrong.

If you predict tomorrow's stock price and training set contains data from yesterday and next week, model peeked at future. Random shuffling destroys temporal structure that defines problem. Only valid approach: split on time. Train on past, validate on near future, test on farther future.

```python
df = df.sort_values("timestamp")

train = df[df["timestamp"] < "2023-01-01"]
val   = df[df["timestamp"].between("2023-01-01", "2023-06-30")]
test  = df[df["timestamp"] >= "2023-07-01"]
```

I still dislike this emotionally. You put recent data — most relevant data — into test set instead of training. Every instinct says use freshest data for training. Alternative is self-deception. Time series model evaluated with shuffled splits gives beautiful metrics that mean nothing.

For cross-validation on temporal data, sklearn provides `TimeSeriesSplit`. It uses expanding window. Each later fold trains on all data up to cutoff and validates on data immediately after. No fold trains on future data.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Five folds along a time axis. Each fold trains on all data up to a cutoff and validates on the next block. The train window grows each fold and never includes later data."><title>Five folds along a time axis. Each fold trains on all data up to a cutoff and validates on the next block. The train window grows each fold and never includes later data.</title><desc>Expanding window: every fold trains on the past and validates on the block just after it.</desc>
<defs><marker id="b0303c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">TimeSeriesSplit(n_splits=5)</text>
<text class="s m" x="20" y="57">fold 0</text>
<rect class="bxa" x="70" y="40" width="60" height="20" rx="2"/>
<rect class="bxo" x="130" y="40" width="60" height="20" rx="2"/>
<rect class="bx" x="190" y="40" width="240" height="20" rx="2"/>
<text class="s m" x="20" y="87">fold 1</text>
<rect class="bxa" x="70" y="70" width="120" height="20" rx="2"/>
<rect class="bxo" x="190" y="70" width="60" height="20" rx="2"/>
<rect class="bx" x="250" y="70" width="180" height="20" rx="2"/>
<text class="s m" x="20" y="117">fold 2</text>
<rect class="bxa" x="70" y="100" width="180" height="20" rx="2"/>
<rect class="bxo" x="250" y="100" width="60" height="20" rx="2"/>
<rect class="bx" x="310" y="100" width="120" height="20" rx="2"/>
<text class="s m" x="20" y="147">fold 3</text>
<rect class="bxa" x="70" y="130" width="240" height="20" rx="2"/>
<rect class="bxo" x="310" y="130" width="60" height="20" rx="2"/>
<rect class="bx" x="370" y="130" width="60" height="20" rx="2"/>
<text class="s m" x="20" y="177">fold 4</text>
<rect class="bxa" x="70" y="160" width="300" height="20" rx="2"/>
<rect class="bxo" x="370" y="160" width="60" height="20" rx="2"/>
<line class="ln" x1="70" y1="200" x2="430" y2="200" marker-end="url(#b0303c)"/>
<text class="s m" x="428" y="218" text-anchor="end">time</text>
<rect class="bxa" x="20" y="232" width="14" height="12" rx="2"/>
<text class="s" x="40" y="243">train: all past</text>
<rect class="bxo" x="180" y="232" width="14" height="12" rx="2"/>
<text class="s" x="200" y="243">val: right after</text>
<rect class="bx" x="350" y="232" width="14" height="12" rx="2"/>
<text class="s m" x="370" y="243">unused</text>
</svg>
<figcaption>Expanding window: every fold trains on the past and validates on the block just after it.</figcaption>
</figure>

```python
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    print(f"Fold {fold}: train {len(train_idx)} samples, val {len(val_idx)} samples")
```

In finance, practitioners go further with **purging and embargo**. Purging removes training samples that overlap validation window when labels are computed over periods crossing boundary. Embargo adds gap between training and validation to block autocorrelation leakage. Not academic niceties. Difference between trustworthy backtest and lying one.

## Group-Based Splits — Keeping Entities Together

In medical studies, one patient can contribute dozens of data points — lab results across visits, multiple scans, repeated measurements. If some records land in training and others in test, model can learn patient identity instead of disease. It memorizes faces, not medicine.

**Group-based splitting** keeps all records from same entity in same partition. If patient 42 is in training set, all records for patient 42 stay in training set.

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Eight records from patients A, B and C. A random split puts patients A and C in both train and test. GroupKFold keeps each patient whole: A and C in train, B in test."><title>Eight records from patients A, B and C. A random split puts patients A and C in both train and test. GroupKFold keeps each patient whole: A and C in train, B in test.</title><desc>Random splits leak a patient into both sides; group splits keep each patient on one side.</desc>
<text class="h" x="20" y="22">Records of 3 patients: A, B, C</text>
<text class="h" x="20" y="52">random split</text>
<text class="s m" x="20" y="72">train</text>
<rect class="bxw" x="20" y="78" width="26" height="26" rx="3"/>
<text class="mono s wa" x="33" y="96" text-anchor="middle">A</text>
<rect class="bxw" x="50" y="78" width="26" height="26" rx="3"/>
<text class="mono s wa" x="63" y="96" text-anchor="middle">A</text>
<rect class="bx" x="80" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="93" y="96" text-anchor="middle">B</text>
<rect class="bx" x="110" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="123" y="96" text-anchor="middle">B</text>
<rect class="bxw" x="140" y="78" width="26" height="26" rx="3"/>
<text class="mono s wa" x="153" y="96" text-anchor="middle">C</text>
<text class="s m" x="20" y="132">test</text>
<rect class="bxw" x="20" y="138" width="26" height="26" rx="3"/>
<text class="mono s wa" x="33" y="156" text-anchor="middle">A</text>
<rect class="bxw" x="50" y="138" width="26" height="26" rx="3"/>
<text class="mono s wa" x="63" y="156" text-anchor="middle">C</text>
<rect class="bxw" x="80" y="138" width="26" height="26" rx="3"/>
<text class="mono s wa" x="93" y="156" text-anchor="middle">C</text>
<text class="s wa" x="20" y="190">A and C on both sides:</text>
<text class="s wa" x="20" y="208">model knows the patient</text>
<line class="gr" x1="238" y1="40" x2="238" y2="214"/>
<text class="h" x="256" y="52">GroupKFold</text>
<text class="s m" x="256" y="72">train</text>
<rect class="bx" x="256" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="269" y="96" text-anchor="middle">A</text>
<rect class="bx" x="286" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="299" y="96" text-anchor="middle">A</text>
<rect class="bx" x="316" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="329" y="96" text-anchor="middle">A</text>
<rect class="bx" x="346" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="359" y="96" text-anchor="middle">C</text>
<rect class="bx" x="376" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="389" y="96" text-anchor="middle">C</text>
<rect class="bx" x="406" y="78" width="26" height="26" rx="3"/>
<text class="mono s" x="419" y="96" text-anchor="middle">C</text>
<text class="s m" x="256" y="132">test</text>
<rect class="bx" x="256" y="138" width="26" height="26" rx="3"/>
<text class="mono s" x="269" y="156" text-anchor="middle">B</text>
<rect class="bx" x="286" y="138" width="26" height="26" rx="3"/>
<text class="mono s" x="299" y="156" text-anchor="middle">B</text>
<text class="s ok" x="256" y="190">each patient on one side</text>
<text class="s ok" x="256" y="208">only: tests new people</text>
</svg>
<figcaption>Random splits leak a patient into both sides; group splits keep each patient on one side.</figcaption>
</figure>

```python
from sklearn.model_selection import GroupKFold

gkf = GroupKFold(n_splits=5)
for train_idx, val_idx in gkf.split(X, y, groups=df["patient_id"]):
    train_patients = df["patient_id"].iloc[train_idx].nunique()
    val_patients = df["patient_id"].iloc[val_idx].nunique()
    print(f"Train: {train_patients} patients, Val: {val_patients} patients")
```

This goes far beyond medicine. Multiple reviews from same user. Multiple images from same camera. Multiple transactions from same account. Whenever data has grouping structure, random splitting breaks independence and inflates metrics. Group splits preserve evaluation integrity.

## Cross-Validation — When One Split Isn't Enough

With small dataset, any single train/validation split is noisy. Move few examples and accuracy swings 5%. That does not tell you about model. It tells you about luck of draw.

**K-fold cross-validation** fixes this by making K different splits, each time using different chunk as validation set and averaging results. Every example serves as validation exactly once. Estimate variance drops. Performance picture gets much more stable.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Five rows, one per fold. Each row holds five chunks; a different chunk is the validation set each time, giving scores s1 to s5 that are averaged."><title>Five rows, one per fold. Each row holds five chunks; a different chunk is the validation set each time, giving scores s1 to s5 that are averaged.</title><desc>Each chunk takes one turn as validation; the five scores give a mean and a spread.</desc>
<text class="h" x="20" y="22">5-fold cross-validation</text>
<text class="s m" x="20" y="57">fold 1</text>
<rect class="bxo" x="90" y="40" width="68" height="20" rx="2"/>
<text class="s ok" x="124" y="55" text-anchor="middle">val</text>
<rect class="bxa" x="162" y="40" width="68" height="20" rx="2"/>
<rect class="bxa" x="234" y="40" width="68" height="20" rx="2"/>
<rect class="bxa" x="306" y="40" width="68" height="20" rx="2"/>
<rect class="bxa" x="378" y="40" width="68" height="20" rx="2"/>
<text class="s m" x="454" y="55">s1</text>
<text class="s m" x="20" y="87">fold 2</text>
<rect class="bxa" x="90" y="70" width="68" height="20" rx="2"/>
<rect class="bxo" x="162" y="70" width="68" height="20" rx="2"/>
<text class="s ok" x="196" y="85" text-anchor="middle">val</text>
<rect class="bxa" x="234" y="70" width="68" height="20" rx="2"/>
<rect class="bxa" x="306" y="70" width="68" height="20" rx="2"/>
<rect class="bxa" x="378" y="70" width="68" height="20" rx="2"/>
<text class="s m" x="454" y="85">s2</text>
<text class="s m" x="20" y="117">fold 3</text>
<rect class="bxa" x="90" y="100" width="68" height="20" rx="2"/>
<rect class="bxa" x="162" y="100" width="68" height="20" rx="2"/>
<rect class="bxo" x="234" y="100" width="68" height="20" rx="2"/>
<text class="s ok" x="268" y="115" text-anchor="middle">val</text>
<rect class="bxa" x="306" y="100" width="68" height="20" rx="2"/>
<rect class="bxa" x="378" y="100" width="68" height="20" rx="2"/>
<text class="s m" x="454" y="115">s3</text>
<text class="s m" x="20" y="147">fold 4</text>
<rect class="bxa" x="90" y="130" width="68" height="20" rx="2"/>
<rect class="bxa" x="162" y="130" width="68" height="20" rx="2"/>
<rect class="bxa" x="234" y="130" width="68" height="20" rx="2"/>
<rect class="bxo" x="306" y="130" width="68" height="20" rx="2"/>
<text class="s ok" x="340" y="145" text-anchor="middle">val</text>
<rect class="bxa" x="378" y="130" width="68" height="20" rx="2"/>
<text class="s m" x="454" y="145">s4</text>
<text class="s m" x="20" y="177">fold 5</text>
<rect class="bxa" x="90" y="160" width="68" height="20" rx="2"/>
<rect class="bxa" x="162" y="160" width="68" height="20" rx="2"/>
<rect class="bxa" x="234" y="160" width="68" height="20" rx="2"/>
<rect class="bxa" x="306" y="160" width="68" height="20" rx="2"/>
<rect class="bxo" x="378" y="160" width="68" height="20" rx="2"/>
<text class="s ok" x="412" y="175" text-anchor="middle">val</text>
<text class="s m" x="454" y="175">s5</text>
<text class="s m" x="20" y="212">every row is val exactly once</text>
<text class="s ac" x="20" y="232">report: mean ± std of s1..s5</text>
<text class="s wa" x="20" y="252">test set stays sealed outside</text>
</svg>
<figcaption>Each chunk takes one turn as validation; the five scores give a mean and a spread.</figcaption>
</figure>

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring="f1")
print(f"F1: {scores.mean():.3f} ± {scores.std():.3f}")
```

5-fold is standard default. 10-fold is slightly more stable but costs twice as much. Leave-one-out, where K equals sample count, is elegant in theory but painfully slow beyond few hundred rows and still gives high-variance estimates.

Real power of cross-validation: it lets you use all data for both training and evaluation, which matters when data is scarce. But it does not replace test set. Cross-validation is for model development and hyperparameter tuning. Test set stays sealed envelope for final evaluation.

## Handling Class Imbalance

When 99% of transactions are legitimate and 1% are fraud, model that always predicts "legitimate" gets 99% accuracy and catches zero fraud. Accuracy is meaningless. Model is useless. This is class imbalance. It touches feature selection — some features matter only for minority class — and splitting — you need stratification so minority class stays represented.

Three approaches handle this. In practice, you often combine them.

**Resampling** changes what model sees during training. SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic minority examples by interpolating between real ones — pick two fraud cases and generate new point between them in feature space. Better than duplicating existing minority examples, which causes overfitting. Critical rule: resample training set only. Never validation or test. Resampled evaluation sets inflate metrics.

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

**Class weights** tell model to care more about minority-class errors. Instead of treating every misclassification equally, weighted model penalizes missed fraud case 99× more than false flag on legitimate one. Most sklearn estimators support this via `class_weight="balanced"`, which sets weights inversely proportional to class frequencies.

```python
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(class_weight="balanced", random_state=42)
rf.fit(X_train, y_train)
```

**Better metrics** avoid accuracy trap. Precision, recall, F1, AUC-ROC each show different part of story. With imbalanced data, these numbers matter. Chapter 4 covers them in depth.

## Recall
1. What is the curse of dimensionality (Hughes phenomenon)?
2. Why can Pearson correlation miss a useful feature, and what catches it?
3. Why does L1 (Lasso) drive coefficients to exactly zero when L2 does not?
4. Why carve out the test set first, and why is the second test_size 0.176?
5. When do you use stratified, time-based and group-based splits?
6. Where may SMOTE be applied?

<details><summary>Answers</summary>

1. More features make the feature space volume explode. Points become isolated and 'nearest' and 'farthest' neighbors end up almost equally far, so past some point more features hurt the model.
2. Pearson sees only linear relationships; a U-shaped relation can give near zero. Mutual information catches a relationship of any shape.
3. The L1 constraint region is a diamond with corners on the axes, and loss contours usually touch a corner first, where one coefficient is zero. The L2 circle is smooth, so the touch point is almost never on an axis.
4. The test set is the sealed envelope and must be removed before anything else. 17.6% of the remaining 85% is about 15% of the total.
5. Stratified: classification, to keep class ratios in every split. Time-based: time-ordered data, train on past and test on future. Group-based: when one entity (patient, user) has many records, keep them in one partition.
6. Only to the training set. Never to validation or test sets, because resampled evaluation sets inflate metrics.

</details>

## Related on BackpropBytes
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
