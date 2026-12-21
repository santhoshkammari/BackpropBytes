# Cross-Validation

*Core Skill*

## Idea
One train/test split gives a lucky or unlucky number. Cross-validation tests the model on several splits, and the right split type (stratified, time-based, grouped, nested) keeps the score honest.

## Picture
```mermaid
flowchart TD
    accTitle: Cross-Validation
    accDescr: Flowchart: Which CV to use?; Data has time order?; Time Series Split; Data has groups?; Group K-Fold; Classification?; ...
  S["Which CV to use?"] --> T{"Data has time order?"}
  T -->|"yes"| TS["Time Series Split"]
  T -->|"no"| G{"Data has groups?"}
  G -->|"yes"| GK["Group K-Fold"]
  G -->|"no"| C{"Classification?"}
  C -->|"yes"| SK["Stratified K-Fold"]
  C -->|"no"| KF["K-Fold"]
  TS --> N["Also tuning? Wrap in nested CV"]
  GK --> N
  SK --> N
  KF --> N
  N --> P["Preprocessing inside a Pipeline"]
```

**Cross-validation** family of techniques for estimating how well model will perform on unseen data. Core idea goes back to 1930s (Larson, 1931), but version most people use — K-Fold — was formalized by Geisser and Stone in 1970s. Since then, standard tool for evaluating models, comparing algorithms, and tuning hyperparameters in research and industry.

## The Trust Problem with a Single Split

Start concrete. Small company. 2,000 customer support emails collected. 300 spam. 1,700 legitimate. Job: build spam classifier.

Textbook move: split data — 80% for training, 20% for testing — train model, measure accuracy on test set. Result: 94.5%. Looks good.

Then colleague shuffles data differently and runs same experiment. She gets 91.2%. Same model, same algorithm, same hyperparameters. Different shuffle. Accuracy drops 3.3 points. Third shuffle: 96.1%.

Model didn't change. *Data partition* changed. Five-point swing between worst and best split says nothing about model. Says luck of draw — which spam emails land in test set, which legitimate ones land in training.

<figure class="dg">
<svg viewBox="0 0 480 170" role="img" aria-label="Dot plot of accuracy for the same model on three shuffles: 91.2, 94.5 and 96.1 percent, a swing of about five points."><title>Dot plot of accuracy for the same model on three shuffles: 91.2, 94.5 and 96.1 percent, a swing of about five points.</title><desc>Only the shuffle changed, yet the score moved by about five points.</desc>
<text class="h" x="20" y="22">Same model, three shuffles</text>
<text class="s wa" x="258.143" y="44" text-anchor="middle">≈5-point swing</text>
<path class="lw" d="M125.1,58 V50 H391.1 V58"/>
<text class="s" x="125.143" y="76" text-anchor="middle">91.2%</text>
<circle class="fa" cx="125.1" cy="92" r="6"/>
<text class="s" x="304.286" y="76" text-anchor="middle">94.5%</text>
<circle class="fa" cx="304.3" cy="92" r="6"/>
<text class="s" x="391.143" y="76" text-anchor="middle">96.1%</text>
<circle class="fa" cx="391.1" cy="92" r="6"/>
<line class="ln" x1="60" y1="112" x2="440" y2="112"/>
<line class="ln" x1="60" y1="108" x2="60" y2="116"/>
<text class="s m" x="60" y="132" text-anchor="middle">90</text>
<line class="ln" x1="114.286" y1="108" x2="114.286" y2="116"/>
<text class="s m" x="114.286" y="132" text-anchor="middle">91</text>
<line class="ln" x1="168.571" y1="108" x2="168.571" y2="116"/>
<text class="s m" x="168.571" y="132" text-anchor="middle">92</text>
<line class="ln" x1="222.857" y1="108" x2="222.857" y2="116"/>
<text class="s m" x="222.857" y="132" text-anchor="middle">93</text>
<line class="ln" x1="277.143" y1="108" x2="277.143" y2="116"/>
<text class="s m" x="277.143" y="132" text-anchor="middle">94</text>
<line class="ln" x1="331.429" y1="108" x2="331.429" y2="116"/>
<text class="s m" x="331.429" y="132" text-anchor="middle">95</text>
<line class="ln" x1="385.714" y1="108" x2="385.714" y2="116"/>
<text class="s m" x="385.714" y="132" text-anchor="middle">96</text>
<line class="ln" x1="440" y1="108" x2="440" y2="116"/>
<text class="s m" x="440" y="132" text-anchor="middle">97</text>
<text class="s m" x="20" y="160">one split = one lucky or unlucky draw</text>
</svg>
<figcaption>Only the shuffle changed, yet the score moved by about five points.</figcaption>
</figure>

Think this way. To judge chef, do not use one dish from one night. Oven may be bad. Ingredients may be off. Watch multiple meals, different nights, different ingredients. Same idea behind cross-validation: don't judge model on one random slice. Judge on several.

Single test score = anecdote. Distribution of test scores = evidence.

## Building K-Fold by Hand

Make this tangible. Forget 2,000 emails for moment. Imagine ten emails. Label A through J. Three spam (C, F, I), seven legitimate.

Want to evaluate classifier without wasting data or depending on one lucky split. So divide ten emails into five groups — **folds** — with two emails each.

Folds: 1 [A, B]. 2 [C, D]. 3 [E, F]. 4 [G, H]. 5 [I, J].

Now run five rounds. Round 1: hold out Fold 1 as test set, train on Folds 2 through 5 (eight emails). Measure accuracy on Fold 1. Round 2: hold out Fold 2, train on rest. Keep going until every fold serves as test set once.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Five rounds of 5-fold cross-validation on emails A to J. In each round a different fold of two emails is the test set and the other eight emails train the model; the five scores are averaged."><title>Five rounds of 5-fold cross-validation on emails A to J. In each round a different fold of two emails is the test set and the other eight emails train the model; the five scores are averaged.</title><desc>Each round tests on a new fold; every email is tested once and trains four times.</desc>
<text class="s m" x="120" y="36" text-anchor="middle">fold 1</text>
<text class="s m" x="186" y="36" text-anchor="middle">fold 2</text>
<text class="s m" x="252" y="36" text-anchor="middle">fold 3</text>
<text class="s m" x="318" y="36" text-anchor="middle">fold 4</text>
<text class="s m" x="384" y="36" text-anchor="middle">fold 5</text>
<text class="s" x="20" y="66">round 1</text>
<rect class="bxa" x="90" y="46" width="60" height="30" rx="4"/>
<text class="mono" x="110" y="66" text-anchor="middle">A</text>
<text class="mono" x="130" y="66" text-anchor="middle">B</text>
<rect class="bx" x="156" y="46" width="60" height="30" rx="4"/>
<text class="mono wa" x="176" y="66" text-anchor="middle">C</text>
<text class="mono" x="196" y="66" text-anchor="middle">D</text>
<rect class="bx" x="222" y="46" width="60" height="30" rx="4"/>
<text class="mono" x="242" y="66" text-anchor="middle">E</text>
<text class="mono wa" x="262" y="66" text-anchor="middle">F</text>
<rect class="bx" x="288" y="46" width="60" height="30" rx="4"/>
<text class="mono" x="308" y="66" text-anchor="middle">G</text>
<text class="mono" x="328" y="66" text-anchor="middle">H</text>
<rect class="bx" x="354" y="46" width="60" height="30" rx="4"/>
<text class="mono wa" x="374" y="66" text-anchor="middle">I</text>
<text class="mono" x="394" y="66" text-anchor="middle">J</text>
<text class="s ac" x="424" y="66">acc 1</text>
<text class="s" x="20" y="102">round 2</text>
<rect class="bx" x="90" y="82" width="60" height="30" rx="4"/>
<text class="mono" x="110" y="102" text-anchor="middle">A</text>
<text class="mono" x="130" y="102" text-anchor="middle">B</text>
<rect class="bxa" x="156" y="82" width="60" height="30" rx="4"/>
<text class="mono wa" x="176" y="102" text-anchor="middle">C</text>
<text class="mono" x="196" y="102" text-anchor="middle">D</text>
<rect class="bx" x="222" y="82" width="60" height="30" rx="4"/>
<text class="mono" x="242" y="102" text-anchor="middle">E</text>
<text class="mono wa" x="262" y="102" text-anchor="middle">F</text>
<rect class="bx" x="288" y="82" width="60" height="30" rx="4"/>
<text class="mono" x="308" y="102" text-anchor="middle">G</text>
<text class="mono" x="328" y="102" text-anchor="middle">H</text>
<rect class="bx" x="354" y="82" width="60" height="30" rx="4"/>
<text class="mono wa" x="374" y="102" text-anchor="middle">I</text>
<text class="mono" x="394" y="102" text-anchor="middle">J</text>
<text class="s ac" x="424" y="102">acc 2</text>
<text class="s" x="20" y="138">round 3</text>
<rect class="bx" x="90" y="118" width="60" height="30" rx="4"/>
<text class="mono" x="110" y="138" text-anchor="middle">A</text>
<text class="mono" x="130" y="138" text-anchor="middle">B</text>
<rect class="bx" x="156" y="118" width="60" height="30" rx="4"/>
<text class="mono wa" x="176" y="138" text-anchor="middle">C</text>
<text class="mono" x="196" y="138" text-anchor="middle">D</text>
<rect class="bxa" x="222" y="118" width="60" height="30" rx="4"/>
<text class="mono" x="242" y="138" text-anchor="middle">E</text>
<text class="mono wa" x="262" y="138" text-anchor="middle">F</text>
<rect class="bx" x="288" y="118" width="60" height="30" rx="4"/>
<text class="mono" x="308" y="138" text-anchor="middle">G</text>
<text class="mono" x="328" y="138" text-anchor="middle">H</text>
<rect class="bx" x="354" y="118" width="60" height="30" rx="4"/>
<text class="mono wa" x="374" y="138" text-anchor="middle">I</text>
<text class="mono" x="394" y="138" text-anchor="middle">J</text>
<text class="s ac" x="424" y="138">acc 3</text>
<text class="s" x="20" y="174">round 4</text>
<rect class="bx" x="90" y="154" width="60" height="30" rx="4"/>
<text class="mono" x="110" y="174" text-anchor="middle">A</text>
<text class="mono" x="130" y="174" text-anchor="middle">B</text>
<rect class="bx" x="156" y="154" width="60" height="30" rx="4"/>
<text class="mono wa" x="176" y="174" text-anchor="middle">C</text>
<text class="mono" x="196" y="174" text-anchor="middle">D</text>
<rect class="bx" x="222" y="154" width="60" height="30" rx="4"/>
<text class="mono" x="242" y="174" text-anchor="middle">E</text>
<text class="mono wa" x="262" y="174" text-anchor="middle">F</text>
<rect class="bxa" x="288" y="154" width="60" height="30" rx="4"/>
<text class="mono" x="308" y="174" text-anchor="middle">G</text>
<text class="mono" x="328" y="174" text-anchor="middle">H</text>
<rect class="bx" x="354" y="154" width="60" height="30" rx="4"/>
<text class="mono wa" x="374" y="174" text-anchor="middle">I</text>
<text class="mono" x="394" y="174" text-anchor="middle">J</text>
<text class="s ac" x="424" y="174">acc 4</text>
<text class="s" x="20" y="210">round 5</text>
<rect class="bx" x="90" y="190" width="60" height="30" rx="4"/>
<text class="mono" x="110" y="210" text-anchor="middle">A</text>
<text class="mono" x="130" y="210" text-anchor="middle">B</text>
<rect class="bx" x="156" y="190" width="60" height="30" rx="4"/>
<text class="mono wa" x="176" y="210" text-anchor="middle">C</text>
<text class="mono" x="196" y="210" text-anchor="middle">D</text>
<rect class="bx" x="222" y="190" width="60" height="30" rx="4"/>
<text class="mono" x="242" y="210" text-anchor="middle">E</text>
<text class="mono wa" x="262" y="210" text-anchor="middle">F</text>
<rect class="bx" x="288" y="190" width="60" height="30" rx="4"/>
<text class="mono" x="308" y="210" text-anchor="middle">G</text>
<text class="mono" x="328" y="210" text-anchor="middle">H</text>
<rect class="bxa" x="354" y="190" width="60" height="30" rx="4"/>
<text class="mono wa" x="374" y="210" text-anchor="middle">I</text>
<text class="mono" x="394" y="210" text-anchor="middle">J</text>
<text class="s ac" x="424" y="210">acc 5</text>
<text class="s m" x="20" y="244">highlighted: test fold · spam (marked): C, F, I</text>
<text class="s ok" x="20" y="266">CV score = mean of acc 1 … acc 5</text>
</svg>
<figcaption>Each round tests on a new fold; every email is tested once and trains four times.</figcaption>
</figure>

End result: five accuracy scores — one per round. Average them. That average estimates how model performs on unseen emails.

Two things matter. First, every email gets used for testing once and for training four times. Nothing wasted. Second, final estimate does not depend on one lucky split, because every fold gets a turn. Better deal than one 80/20 split, especially when data is scarce.

Procedure called **K-Fold Cross-Validation**. Workhorse of model evaluation. In toy example, k = 5. In practice, common choices are k=5 and k=10. Why those numbers?

## Choosing k — The Estimate's Own Bias-Variance Tradeoff

This tripped me up for while. When people discuss bias-variance tradeoff of cross-validation, they mean bias and variance *of performance estimate itself*, not model bias and variance. CV score is estimator. Like any estimator, it has its own accuracy and stability.

When k is small — say k=2 — each fold uses only 50% of data for training. Models trained on half data are worse than models trained on most data. So per-fold scores are pessimistic. Estimate has **high bias** — it systematically underestimates performance of model trained on all data. Upside: two training sets differ a lot, so two scores add genuinely independent information. That keeps estimate **variance** low.

When k is large — say k = n, Leave-One-Out Cross-Validation (LOOCV) — each fold trains on n−1 examples, almost whole dataset. Bias is tiny. Surprise: estimate variance actually *increases*. Feels backward first time. Training on nearly all data sounds stable. But training sets overlap almost completely — difference between any two is one data point — so models are nearly identical, and per-fold scores are highly correlated. Averaging highly correlated numbers barely reduces variance. If one data point is influential — outlier or mislabeled example — leaving it out swings score hard.

Sweet spot sits between extremes. Kohavi's 1995 empirical study — still heavily cited — found k=10 usually gives best tradeoff: low enough bias (train on 90% of data per fold) and enough diversity between folds to keep variance manageable. k=5 is nearly as good and takes half time. Reason 5 and 10 became community defaults.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Bar chart of training share per fold: k=2 trains on 50 percent, k=5 on 80, k=10 on 90, and leave-one-out on all but one row, with the bias and variance trade for each."><title>Bar chart of training share per fold: k=2 trains on 50 percent, k=5 on 80, k=10 on 90, and leave-one-out on all but one row, with the bias and variance trade for each.</title><desc>Small k trains on too little (pessimistic); k = n gives near-identical folds (jumpy); 5 and 10 sit between.</desc>
<text class="h" x="20" y="22">Training share per fold</text>
<text class="s" x="20" y="54">k = 2</text>
<rect class="bxw" x="100" y="38" width="130" height="22" rx="2"/>
<text class="s" x="236" y="54">50%</text>
<text class="s wa" x="100" y="76">pessimistic: high bias</text>
<text class="s" x="20" y="100">k = 5</text>
<rect class="bxo" x="100" y="84" width="208" height="22" rx="2"/>
<text class="s" x="314" y="100">80%</text>
<text class="s m" x="100" y="122">nearly as good, half the time</text>
<text class="s" x="20" y="146">k = 10</text>
<rect class="bxo" x="100" y="130" width="234" height="22" rx="2"/>
<text class="s" x="340" y="146">90%</text>
<text class="s ok" x="100" y="168">Kohavi 1995: best trade</text>
<text class="s" x="20" y="192">LOOCV</text>
<rect class="bxw" x="100" y="176" width="258.7" height="22" rx="2"/>
<text class="s" x="364.7" y="192">n−1</text>
<text class="s wa" x="100" y="214">near-same folds: high variance</text>
</svg>
<figcaption>Small k trains on too little (pessimistic); k = n gives near-identical folds (jumpy); 5 and 10 sit between.</figcaption>
</figure>

In practice, I use 5-fold for exploratory work and early experiments. For final performance reporting — number that goes in paper or stakeholder presentation — I use 10, or Repeated K-Fold (more later).

```python
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
import numpy as np

X, y = load_breast_cancer(return_X_y=True)
model = RandomForestClassifier(n_estimators=100, random_state=42)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')

print(f"Fold scores: {scores}")
print(f"Mean accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
# Fold scores: [0.9649 0.9561 0.9474 0.9649 0.9558]
# Mean accuracy: 0.9578 ± 0.0068
```

`shuffle=True` matters. Without it, folds follow original row order — catastrophic if data was sorted by class label. First fold could be all negatives, last fold all positives. Always shuffle unless data has time dimension (coming next).

But standard K-Fold has blind spot. It ignores class balance. If 15% of emails are spam, one fold might get 25% spam and another 5%. Model trained without spam-heavy fold barely sees spam. Need smarter split.

## Stratified K-Fold — Why Class Balance Matters

Back to spam classifier. Out of 2,000 emails, 300 are spam — 15%. In standard 5-fold split, each fold has 400 emails. On average, each fold should hold about 60 spam emails. But averages hide trouble. Random chance can give one fold 90 spam emails and another 30.

When fold with 90 spam emails becomes test set, model trained on fewer spam examples. When fold with 30 spam emails is test set, model looks great — only because test set underrepresents hard cases. Fold scores bounce around because splits are imbalanced, not because model changed.

**Stratified K-Fold** fixes this. Each fold gets about same class proportions as full dataset. If full dataset is 15% spam, each fold stays near 15% spam. Mechanics stay same as regular K-Fold — five rounds, hold one out, average scores — but example-to-fold assignment is constrained to preserve class ratios.

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="Spam emails per fold of 400. A random split can give folds 90, 30, 60, 60 and 60 spam. Stratified K-Fold gives every fold 60, which is 15 percent."><title>Spam emails per fold of 400. A random split can give folds 90, 30, 60, 60 and 60 spam. Stratified K-Fold gives every fold 60, which is 15 percent.</title><desc>A random split can pile spam into one fold; stratified folds each keep the same 15% spam.</desc>
<text class="h" x="20" y="22">K-Fold, random</text>
<text class="s m" x="20" y="40">spam per fold of 400</text>
<line class="ln" x1="24" y1="170" x2="222" y2="170"/>
<line class="gr dash" x1="24" y1="110" x2="222" y2="110"/>
<rect class="bxw" x="34" y="80" width="26" height="90" rx="2"/>
<text class="s" x="47" y="74" text-anchor="middle">90</text>
<text class="s m" x="47" y="188" text-anchor="middle">1</text>
<rect class="bxw" x="72" y="140" width="26" height="30" rx="2"/>
<text class="s" x="85" y="134" text-anchor="middle">30</text>
<text class="s m" x="85" y="188" text-anchor="middle">2</text>
<rect class="bxa" x="110" y="110" width="26" height="60" rx="2"/>
<text class="s" x="123" y="104" text-anchor="middle">60</text>
<text class="s m" x="123" y="188" text-anchor="middle">3</text>
<rect class="bxa" x="148" y="110" width="26" height="60" rx="2"/>
<text class="s" x="161" y="104" text-anchor="middle">60</text>
<text class="s m" x="161" y="188" text-anchor="middle">4</text>
<rect class="bxa" x="186" y="110" width="26" height="60" rx="2"/>
<text class="s" x="199" y="104" text-anchor="middle">60</text>
<text class="s m" x="199" y="188" text-anchor="middle">5</text>
<text class="s wa" x="20" y="212">scores bounce</text>
<text class="h" x="260" y="22">Stratified</text>
<text class="s m" x="260" y="40">spam per fold of 400</text>
<line class="ln" x1="264" y1="170" x2="462" y2="170"/>
<line class="gr dash" x1="264" y1="110" x2="462" y2="110"/>
<rect class="bxa" x="274" y="110" width="26" height="60" rx="2"/>
<text class="s" x="287" y="104" text-anchor="middle">60</text>
<text class="s m" x="287" y="188" text-anchor="middle">1</text>
<rect class="bxa" x="312" y="110" width="26" height="60" rx="2"/>
<text class="s" x="325" y="104" text-anchor="middle">60</text>
<text class="s m" x="325" y="188" text-anchor="middle">2</text>
<rect class="bxa" x="350" y="110" width="26" height="60" rx="2"/>
<text class="s" x="363" y="104" text-anchor="middle">60</text>
<text class="s m" x="363" y="188" text-anchor="middle">3</text>
<rect class="bxa" x="388" y="110" width="26" height="60" rx="2"/>
<text class="s" x="401" y="104" text-anchor="middle">60</text>
<text class="s m" x="401" y="188" text-anchor="middle">4</text>
<rect class="bxa" x="426" y="110" width="26" height="60" rx="2"/>
<text class="s" x="439" y="104" text-anchor="middle">60</text>
<text class="s m" x="439" y="188" text-anchor="middle">5</text>
<text class="s ok" x="260" y="212">each fold 15%</text>
<text class="s m" x="20" y="236">dashed line: 60 spam = 15% of 400</text>
</svg>
<figcaption>A random split can pile spam into one fold; stratified folds each keep the same 15% spam.</figcaption>
</figure>

For classification tasks, Stratified K-Fold should be default. Not nice option. Default.

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')

print(f"Stratified scores: {scores}")
print(f"Mean accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
# Stratified scores: [0.9561 0.9737 0.9561 0.9649 0.9469]
# Mean accuracy: 0.9596 ± 0.0090
```

Useful scikit-learn trivia: pass integer to `cv=5` for classifier, library silently uses Stratified K-Fold under hood. For regressors, plain K-Fold. Helpful default. Still, be explicit — future you reading code in six months avoids silent magic.

Stratification solves class balance problem. But it still assumes something fundamental: any email can sit next to any other email, order does not matter, shuffling is fine. For many real-world problems, wrong.

## Time Series Split — When Shuffling Is a Crime

Change scenario. Instead of static pile of 2,000 emails, imagine emails arriving over time — hundred per week for twenty weeks. Want to predict whether next week's emails are spam. Data has timestamp. Timestamp matters.

If we shuffle these emails and split into folds, model may train on Week 18 and test on Week 3. Future information predicts past. That is **temporal leakage**, one of most expensive mistakes in applied ML. Teams chase phantom accuracy for months because of this — offline metrics look spectacular, production model is useless. Gap comes from leakage.

Back to chef analogy. Temporal leakage is like letting chef taste dish *after* judges score it, then pretending chef cooked it that way from start. Performance looks amazing. Story is fiction.

**Time Series Split** respects arrow of time. It uses expanding training window: Fold 1 trains on earliest data and tests on next chunk. Fold 2 trains on everything from Fold 1's training *and* test data, then tests on next chunk after that. Training set always comes before test set in time. Always.

```python
from sklearn.model_selection import TimeSeriesSplit
import numpy as np

n_samples = 1000
tscv = TimeSeriesSplit(n_splits=5)

for i, (train_idx, test_idx) in enumerate(tscv.split(np.arange(n_samples))):
    print(f"Fold {i}: Train [{train_idx[0]}..{train_idx[-1]}] "
          f"({len(train_idx)} samples) → "
          f"Test [{test_idx[0]}..{test_idx[-1]}] "
          f"({len(test_idx)} samples)")
# Fold 0: Train [0..165]   (166 samples) → Test [166..332]  (167 samples)
# Fold 1: Train [0..332]   (333 samples) → Test [333..499]  (167 samples)
# Fold 2: Train [0..499]   (500 samples) → Test [500..666]  (167 samples)
# Fold 3: Train [0..666]   (667 samples) → Test [667..833]  (167 samples)
# Fold 4: Train [0..833]   (834 samples) → Test [834..999]  (166 samples)
```

<figure class="dg">
<svg viewBox="0 0 480 244" role="img" aria-label="TimeSeriesSplit with 5 splits on 1000 rows: the training window grows from 166 to 834 rows and each test chunk of about 167 rows always comes right after it in time."><title>TimeSeriesSplit with 5 splits on 1000 rows: the training window grows from 166 to 834 rows and each test chunk of about 167 rows always comes right after it in time.</title><desc>The training window only grows forward, and the test chunk always comes after it in time.</desc>
<text class="h" x="20" y="22">TimeSeriesSplit(n_splits=5), 1000 rows</text>
<text class="s" x="20" y="53">fold 0</text>
<rect class="bxa" x="80" y="38" width="63.08" height="20" rx="2"/>
<text class="s" x="111.54" y="53" text-anchor="middle">166</text>
<rect class="bxo" x="143.08" y="38" width="63.46" height="20" rx="2"/>
<text class="s" x="174.81" y="53" text-anchor="middle">167</text>
<text class="s" x="20" y="83">fold 1</text>
<rect class="bxa" x="80" y="68" width="126.54" height="20" rx="2"/>
<text class="s" x="143.27" y="83" text-anchor="middle">333</text>
<rect class="bxo" x="206.54" y="68" width="63.46" height="20" rx="2"/>
<text class="s" x="238.27" y="83" text-anchor="middle">167</text>
<text class="s" x="20" y="113">fold 2</text>
<rect class="bxa" x="80" y="98" width="190" height="20" rx="2"/>
<text class="s" x="175" y="113" text-anchor="middle">500</text>
<rect class="bxo" x="270" y="98" width="63.46" height="20" rx="2"/>
<text class="s" x="301.73" y="113" text-anchor="middle">167</text>
<text class="s" x="20" y="143">fold 3</text>
<rect class="bxa" x="80" y="128" width="253.46" height="20" rx="2"/>
<text class="s" x="206.73" y="143" text-anchor="middle">667</text>
<rect class="bxo" x="333.46" y="128" width="63.46" height="20" rx="2"/>
<text class="s" x="365.19" y="143" text-anchor="middle">167</text>
<text class="s" x="20" y="173">fold 4</text>
<rect class="bxa" x="80" y="158" width="316.92" height="20" rx="2"/>
<text class="s" x="238.46" y="173" text-anchor="middle">834</text>
<rect class="bxo" x="396.92" y="158" width="63.08" height="20" rx="2"/>
<text class="s" x="428.46" y="173" text-anchor="middle">166</text>
<line class="ln" x1="80" y1="196" x2="460" y2="196"/>
<line class="ln" x1="80" y1="192" x2="80" y2="200"/>
<text class="s m" x="80" y="214" text-anchor="middle">0</text>
<line class="ln" x1="270" y1="192" x2="270" y2="200"/>
<text class="s m" x="270" y="214" text-anchor="middle">500</text>
<line class="ln" x1="460" y1="192" x2="460" y2="200"/>
<text class="s m" x="460" y="214" text-anchor="middle">1000</text>
<text class="s m" x="20" y="236">left bar: train · right bar: test</text>
<text class="s m" x="460" y="236" text-anchor="end">time →</text>
</svg>
<figcaption>The training window only grows forward, and the test chunk always comes after it in time.</figcaption>
</figure>

Notice training set grows with each fold. First fold trains on very little data, so score may be poor. Not problem — this reflects reality. Early in time series, you do not have much history to learn from.

For financial data, story gets subtler. Marcos López de Prado introduced **purged cross-validation** in *Advances in Financial Machine Learning*. Idea: even after splitting by time, some training samples may have label windows overlapping test period. Purging removes contaminated training samples. Add **embargo** period — buffer between training and test — to guard against delayed information leakage from slow market reactions. If you work with financial time series, read this.

Rule is iron-clad: if rows have timestamps, do not shuffle. Use Time Series Split. If domain has delayed effects, add purging. No exceptions.

## Group K-Fold — When Your Data Has Families

Back to email classifier. New wrinkle: 50 users are power users, each contributing dozens of emails. If Alice's emails appear in both training and testing, model may learn *Alice's writing style* instead of learning what makes email spam. Performance on Alice's test emails looks great. Performance on brand-new user is much worse.

This is **group leakage**. Model learned source, not pattern. Shows up everywhere: medical imaging where one patient contributes multiple scans, NLP datasets where one author writes multiple documents, sensor data where one device generates thousands of readings.

**Group K-Fold** keeps all data from same group in same fold. All of Alice's emails stay together — either all in training or all in testing, never split across both. You provide `groups` array telling splitter which rows belong together.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Four users with five emails each. Plain K-Fold puts some of Alice's emails in test and the rest in train. Group K-Fold puts all of Alice's emails in test and none in train."><title>Four users with five emails each. Plain K-Fold puts some of Alice's emails in test and the rest in train. Group K-Fold puts all of Alice's emails in test and none in train.</title><desc>Group K-Fold keeps each user whole: all of Alice's emails sit on one side.</desc>
<text class="h" x="20" y="22">K-Fold by row</text>
<text class="s" x="20" y="55">Alice</text>
<rect class="fa" x="80" y="42" width="18" height="18" rx="3"/>
<rect class="bx" x="104" y="42" width="18" height="18" rx="3"/>
<rect class="bx" x="128" y="42" width="18" height="18" rx="3"/>
<rect class="fa" x="152" y="42" width="18" height="18" rx="3"/>
<rect class="bx" x="176" y="42" width="18" height="18" rx="3"/>
<text class="s" x="20" y="85">user 2</text>
<rect class="bx" x="80" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="104" y="72" width="18" height="18" rx="3"/>
<rect class="fa" x="128" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="152" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="176" y="72" width="18" height="18" rx="3"/>
<text class="s" x="20" y="115">user 3</text>
<rect class="bx" x="80" y="102" width="18" height="18" rx="3"/>
<rect class="fa" x="104" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="128" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="152" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="176" y="102" width="18" height="18" rx="3"/>
<text class="s" x="20" y="145">user 4</text>
<rect class="bx" x="80" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="104" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="128" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="152" y="132" width="18" height="18" rx="3"/>
<rect class="fa" x="176" y="132" width="18" height="18" rx="3"/>
<text class="s wa" x="20" y="180">Alice on both sides</text>
<text class="h" x="260" y="22">Group K-Fold</text>
<text class="s" x="260" y="55">Alice</text>
<rect class="fa" x="320" y="42" width="18" height="18" rx="3"/>
<rect class="fa" x="344" y="42" width="18" height="18" rx="3"/>
<rect class="fa" x="368" y="42" width="18" height="18" rx="3"/>
<rect class="fa" x="392" y="42" width="18" height="18" rx="3"/>
<rect class="fa" x="416" y="42" width="18" height="18" rx="3"/>
<text class="s" x="260" y="85">user 2</text>
<rect class="bx" x="320" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="344" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="368" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="392" y="72" width="18" height="18" rx="3"/>
<rect class="bx" x="416" y="72" width="18" height="18" rx="3"/>
<text class="s" x="260" y="115">user 3</text>
<rect class="bx" x="320" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="344" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="368" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="392" y="102" width="18" height="18" rx="3"/>
<rect class="bx" x="416" y="102" width="18" height="18" rx="3"/>
<text class="s" x="260" y="145">user 4</text>
<rect class="bx" x="320" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="344" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="368" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="392" y="132" width="18" height="18" rx="3"/>
<rect class="bx" x="416" y="132" width="18" height="18" rx="3"/>
<text class="s ok" x="260" y="180">Alice only in test</text>
<text class="s m" x="20" y="220">filled: test email · open: train email</text>
</svg>
<figcaption>Group K-Fold keeps each user whole: all of Alice's emails sit on one side.</figcaption>
</figure>

```python
from sklearn.model_selection import GroupKFold
import numpy as np

# 100 samples from 20 users (5 emails each)
X = np.random.randn(100, 10)   # placeholder features
y = np.random.randint(0, 2, 100)
groups = np.repeat(np.arange(20), 5)
gkf = GroupKFold(n_splits=5)
for i, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    assert train_groups.isdisjoint(test_groups)
    print(f"Fold {i}: Train users={sorted(train_groups)}")
    print(f"         Test  users={sorted(test_groups)}")
```

Question to ask: could model be recognizing *source* instead of *pattern*? If answer is yes — or maybe — you need group-aware splitting. Multiple essays from same student, multiple transactions from same customer, multiple frames from same video. If natural grouping exists, respect it.

## The Preprocessing Trap

Experienced people make this mistake. I still almost make it sometimes.

Scenario: before training model, you need to scale features — subtract mean, divide by standard deviation. Sensible. You do this:

```python
# THE WRONG WAY — don't do this
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.random.randn(200, 10)
y = np.random.randint(0, 2, 200)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # fits on ALL data, including future test folds
scores = cross_val_score(LogisticRegression(), X_scaled, y, cv=5)
```

Scaler learned mean and standard deviation from *all* data — including examples that later become test fold. Every test fold is subtly contaminated. Model features were computed using information it should not have seen.

Leak size depends on dataset. Sometimes barely matters. Sometimes difference between model that looks production-ready and model that falls apart on real data. Healthcare team building sepsis prediction model learned this hard way — cross-validated metrics looked excellent, deployed model performed much worse, root cause was imputation computed on full dataset before splitting.

Fix is elegant: use **Pipeline**. It wraps preprocessing and modeling into one object. When cross-validation holds out fold, pipeline fits scaler only on training folds and transforms test fold with training-only statistics. No leakage.

```python
# THE RIGHT WAY
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
import numpy as np

X = np.random.randn(200, 10)
y = np.random.randint(0, 2, 200)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
scores = cross_val_score(pipe, X, y, cv=5, scoring='accuracy')
```

This applies to everything that learns from data: scalers, imputers, encoders, feature selectors, dimensionality reduction. If it has `fit()`, it belongs inside pipeline. No exceptions.

## Nested CV — Honest Scores When You're Also Tuning

Subtle trap. Many people hit it. I hit it too.

You use 5-fold CV to try different hyperparameter combinations — tree counts, max depth, regularization strength. For each combination, record average CV score. Pick winner. Then report that winning score as model's expected performance.

Honest? No. Reason:

You searched, say, 12 hyperparameter combinations and picked one that scored highest on *those particular folds*. Even if each individual CV was fair, *selecting best* introduces optimistic bias. Same logic as testing on training set, one level higher. Hyperparameters were fit to CV folds, and now you evaluate on those same folds.

Back to chef analogy. Like asking chef to cook five dishes, then reporting score of best dish as average skill level. Best dish is optimistic picture.

**Nested cross-validation** fixes this with two loops. Outer loop splits data into train/test folds for unbiased evaluation. Inner loop runs inside each outer training set to tune hyperparameters. Outer test fold is never touched during tuning. So outer scores are honest — true out-of-sample performance, including cost of choosing hyperparameters.

```python
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)

# Inner loop: tune hyperparameters
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 10, None]
}
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=inner_cv,
    scoring='accuracy',
    n_jobs=-1
)

# Outer loop: evaluate generalization honestly
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nested_scores = cross_val_score(grid_search, X, y, cv=outer_cv, scoring='accuracy')

print(f"Nested CV scores: {nested_scores}")
print(f"Unbiased estimate: {nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
```

When do you need this? Whenever you tune hyperparameters *and* report final performance in same experiment. If you have completely separate held-out test set that you never use for decisions, single-level CV for tuning is fine. But if paper or dashboard quotes CV score as "expected performance," that number must come from outer loop. Cost is computational — 5 outer folds × 3 inner folds × 12 hyperparameter combos = 180 model fits. Worth it for honesty.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Nested cross-validation: the outer loop has 5 folds. Inside each outer training part, an inner 3-fold grid search tries 12 combinations, refits the best one, and the outer test fold scores it. That is 180 fits."><title>Nested cross-validation: the outer loop has 5 folds. Inside each outer training part, an inner 3-fold grid search tries 12 combinations, refits the best one, and the outer test fold scores it. That is 180 fits.</title><desc>The inner loop tunes on the outer training part only; the outer test fold never sees the tuning.</desc>
<defs><marker id="b0403g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0403g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Nested CV: tune inside, score outside</text>
<text class="s m" x="20" y="48">outer loop: 5 folds</text>
<rect class="bx" x="20" y="56" width="88" height="30" rx="5"/>
<text class="s" x="64" y="74.4" text-anchor="middle">train</text>
<rect class="bx" x="108" y="56" width="88" height="30" rx="5"/>
<text class="s" x="152" y="74.4" text-anchor="middle">train</text>
<rect class="bx" x="196" y="56" width="88" height="30" rx="5"/>
<text class="s" x="240" y="74.4" text-anchor="middle">train</text>
<rect class="bx" x="284" y="56" width="88" height="30" rx="5"/>
<text class="s" x="328" y="74.4" text-anchor="middle">train</text>
<rect class="bxw" x="372" y="56" width="88" height="30" rx="5"/>
<text class="s" x="416" y="74.4" text-anchor="middle">test</text>
<path class="ln dash" d="M20,88 V128"/>
<path class="ln dash" d="M372,88 V128"/>
<text class="s m" x="196" y="114" text-anchor="middle">inner loop: 3 folds</text>
<rect class="bx" x="20" y="130" width="117.33" height="30" rx="5"/>
<text class="s" x="78.665" y="148.4" text-anchor="middle">fit</text>
<rect class="bx" x="137.33" y="130" width="117.33" height="30" rx="5"/>
<text class="s" x="195.995" y="148.4" text-anchor="middle">fit</text>
<rect class="bxa" x="254.66" y="130" width="117.33" height="30" rx="5"/>
<text class="s" x="313.325" y="148.4" text-anchor="middle">val</text>
<path class="ln" d="M196,160 V180" marker-end="url(#b0403g1)"/>
<rect class="bxa" x="20" y="182" width="352" height="34" rx="5"/>
<text class="s" x="196" y="202.4" text-anchor="middle">GridSearchCV: 12 combos × 3 folds</text>
<path class="ln" d="M196,216 V236" marker-end="url(#b0403g1)"/>
<rect class="bx" x="20" y="238" width="352" height="30" rx="5"/>
<text class="s" x="196" y="256.4" text-anchor="middle">best combo → refit on outer train</text>
<path class="la" d="M372,253 H416 V88" marker-end="url(#b0403g2)"/>
<text class="s ac" x="422" y="176">score</text>
<text class="s m" x="20" y="296">5 outer × 3 inner × 12 combos = 180 fits</text>
</svg>
<figcaption>The inner loop tunes on the outer training part only; the outer test fold never sees the tuning.</figcaption>
</figure>

## Comparing Models on the Same Folds

If you compare two models — Random Forest versus Logistic Regression — on *different* random folds, comparison is apples to oranges. One model may get lucky folds. Other gets hard ones. Difference comes from splits, not algorithms.

Fix is simple: use same fold assignments for both models. Then difference between their scores on each fold is genuine head-to-head comparison on identical data.

**Repeated K-Fold** makes comparison sharper. It runs full K-Fold procedure multiple times with different shuffles — 10 repeats of 5-fold gives 50 paired scores. More data points mean more statistical power to detect small differences.

```python
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.datasets import load_breast_cancer
from scipy import stats
import numpy as np

X, y = load_breast_cancer(return_X_y=True)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=42))

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
rf_scores = cross_val_score(rf, X, y, cv=cv, scoring='accuracy')
lr_scores = cross_val_score(lr, X, y, cv=cv, scoring='accuracy')

print(f"Random Forest:       {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
print(f"Logistic Regression: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")

diff = rf_scores - lr_scores
print(f"\nPer-fold diff (RF - LR): {diff.mean():.4f} ± {diff.std():.4f}")

t_stat, p_value = stats.ttest_rel(rf_scores, lr_scores)
print(f"Paired t-test: t={t_stat:.3f}, p={p_value:.4f}")
```

Per-fold difference is most informative number. If Random Forest wins on 45 of 50 folds, convincing even if average gap is small. If it wins on 28 and loses on 22, models are equivalent in practice — pick simpler one.

Word of caution. With 50 repeated folds, you have lots of statistical power. A 0.2% accuracy difference can show up as "statistically significant" at p &lt; 0.05. That does not mean it matters. Users will not see 0.2%. Production will not feel 0.2%. Shift data distribution and it disappears. Always pair p-value with actual magnitude. If two models are within noise, prefer simpler one.

One more subtlety: standard paired t-test assumes fold scores are independent. They are not — folds share training data. For repeated K-Fold, **Nadeau–Bengio corrected test** adjusts for this dependence. In practice, uncorrected test usually gives right direction, but if you write paper, use correction.

## Reading the Tea Leaves — What Fold Scores Tell You

Most people compute mean CV score, maybe standard deviation, then move on. That throws away information.

Always print individual fold scores. If four folds score 0.95 and one scores 0.82, that bad fold matters more than mean. Something about that data slice is different — subpopulation model struggles with, cluster of noisy labels, distribution shift. Understanding *why* fold is hard teaches more about problem than average ever will.

Different fold-score patterns usually mean:

If fold scores have **high variance on small data**, each fold is small, noisy sample. Real fix: more data. Repeated K-Fold is band-aid — it averages over more random shuffles and gives tighter confidence interval.

If one or two folds are **dramatically worse** than rest, data likely contains subpopulation or context shift. Some folds hold cluster of unusual examples — different region, different time period, different user segment. Valuable signal. It says model performance varies by context, and production will show same thing.

If fold scores are **suspiciously uniform** and mean is **suspiciously high**, check for data leakage. When information leaks from test to train, model performs consistently well everywhere — too well. Scariest pattern because it looks like success.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Three dot plots of five fold scores each. Wide spread means small noisy data. Four folds at 0.95 and one at 0.82 means a subgroup or shift. All folds equal and very high means check for leakage."><title>Three dot plots of five fold scores each. Wide spread means small noisy data. Four folds at 0.95 and one at 0.82 means a subgroup or shift. All folds equal and very high means check for leakage.</title><desc>Look at the five dots, not only their mean: the pattern tells you what to fix.</desc>
<text class="s ac" x="20" y="26">wide spread → get more data</text>
<line class="gr" x1="120" y1="34" x2="120" y2="74"/>
<line class="gr" x1="200" y1="34" x2="200" y2="74"/>
<line class="gr" x1="280" y1="34" x2="280" y2="74"/>
<line class="gr" x1="360" y1="34" x2="360" y2="74"/>
<line class="gr" x1="440" y1="34" x2="440" y2="74"/>
<line class="ln" x1="120" y1="54" x2="440" y2="54"/>
<circle class="fa" cx="184.0" cy="54" r="4.5"/>
<circle class="fa" cx="232.0" cy="54" r="4.5"/>
<circle class="fa" cx="280.0" cy="54" r="4.5"/>
<circle class="fa" cx="360.0" cy="54" r="4.5"/>
<circle class="fa" cx="392.0" cy="54" r="4.5"/>
<text class="s wa" x="20" y="92">one fold far worse → subgroup</text>
<line class="gr" x1="120" y1="100" x2="120" y2="140"/>
<line class="gr" x1="200" y1="100" x2="200" y2="140"/>
<line class="gr" x1="280" y1="100" x2="280" y2="140"/>
<line class="gr" x1="360" y1="100" x2="360" y2="140"/>
<line class="gr" x1="440" y1="100" x2="440" y2="140"/>
<line class="ln" x1="120" y1="120" x2="440" y2="120"/>
<circle class="fa" cx="152.0" cy="120" r="4.5"/>
<circle class="fa" cx="360.0" cy="105" r="4.5"/>
<circle class="fa" cx="360.0" cy="115" r="4.5"/>
<circle class="fa" cx="360.0" cy="125" r="4.5"/>
<circle class="fa" cx="360.0" cy="135" r="4.5"/>
<text class="s wa" x="20" y="158">equal and very high → leak?</text>
<line class="gr" x1="120" y1="166" x2="120" y2="206"/>
<line class="gr" x1="200" y1="166" x2="200" y2="206"/>
<line class="gr" x1="280" y1="166" x2="280" y2="206"/>
<line class="gr" x1="360" y1="166" x2="360" y2="206"/>
<line class="gr" x1="440" y1="166" x2="440" y2="206"/>
<line class="ln" x1="120" y1="186" x2="440" y2="186"/>
<circle class="fa" cx="416.0" cy="181" r="4.5"/>
<circle class="fa" cx="416.0" cy="191" r="4.5"/>
<circle class="fa" cx="424.0" cy="176" r="4.5"/>
<circle class="fa" cx="424.0" cy="186" r="4.5"/>
<circle class="fa" cx="424.0" cy="196" r="4.5"/>
<text class="s m" x="120" y="232" text-anchor="middle">0.80</text>
<text class="s m" x="200" y="232" text-anchor="middle">0.85</text>
<text class="s m" x="280" y="232" text-anchor="middle">0.90</text>
<text class="s m" x="360" y="232" text-anchor="middle">0.95</text>
<text class="s m" x="440" y="232" text-anchor="middle">1.00</text>
<text class="s m" x="20" y="232">score</text>
</svg>
<figcaption>Look at the five dots, not only their mean: the pattern tells you what to fix.</figcaption>
</figure>

I always look at worst fold first. If worst fold is acceptable for use case, model is ready. If not, mean does not matter.

## The Decision Guide

| **Technique** | **When to Reach for It** | **What It Gives You** | **What It Costs** |
|---|---|---|---|
| **Hold-Out** | Large datasets (100k+ rows), quick sanity checks | Speed, simplicity | Unstable estimates on small data; wastes test data |
| **K-Fold** | General-purpose default for regression | Stable estimate; every sample tested once | Ignores class balance, time, and groups |
| **Stratified K-Fold** | Classification — this is your actual default | Preserves class ratios; stable across folds | Classification only; doesn't handle time or groups |
| **LOOCV** | Tiny datasets (&lt;100 samples) | Maximum training data; deterministic | High variance as an estimator; computationally brutal |
| **Time Series Split** | Any data with temporal ordering | Prevents future→past leakage | Earlier folds train on less data |
| **Group K-Fold** | Data with natural groups (patients, users, devices) | Prevents group-level leakage | Uneven fold sizes; need a meaningful group label |
| **Nested CV** | Tuning + reporting performance in same experiment | Unbiased performance despite hyperparameter search | Expensive (outer × inner × param combos) |
| **Repeated K-Fold** | Final model comparisons; tight confidence intervals | Lower variance estimate; more statistical power | n\_repeats × k models to train |

Decision tree in your head: data has time component? Time Series Split. Data has groups? Group K-Fold. Classification? Stratified K-Fold. Regression? K-Fold. Also tuning hyperparameters? Wrap it in nested CV. Need compare two models? Use same folds and inspect paired differences.

## Recall
1. Why does LOOCV have high variance as an estimator, even though each fold trains on almost all data?
2. Why should Stratified K-Fold be the default for classification?
3. When must you use Time Series Split, and what goes wrong if you shuffle?
4. Why is the best score from a hyperparameter search not an honest performance estimate, and what fixes it?

<details><summary>Answers</summary>

1. The training sets overlap almost completely, so the models are nearly identical and the per-fold scores are highly correlated. Averaging correlated numbers barely reduces variance, and one influential point can swing the score.
2. It keeps about the same class proportions in each fold as in the full dataset, so fold scores do not bounce around because of imbalanced splits.
3. When rows have timestamps. Shuffling lets the model train on the future and test on the past (temporal leakage), so offline metrics look great but the production model is useless.
4. Selecting the best of many combinations on the same folds adds optimistic bias. Nested cross-validation fixes it: an inner loop tunes, an outer loop evaluates on folds never used for tuning.

</details>

## Related on BackpropBytes
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [188 — Point-in-time feature extraction](../topics/188-point-in-time-feature-extraction.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
- [04 Classical Machine Learning · Full syllabus](../syllabus/04-classical-machine-learning.html)
