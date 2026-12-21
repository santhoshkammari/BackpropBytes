# 127 — Cross-Validation: When One Split Isn't Enough

**Part:** 04 Classical Machine Learning > Honest Evaluation: Splits, Cross-Validation, Leakage & Metrics
**Status:** done

## What this covers

Cross-validation (CV) is the family of resampling methods that estimate a model's error by training and testing it on several different partitions of the same data. This note builds it from the trust problem with a single split, through K-fold by hand and the meaning of *k*, to leave-one-out, repeated CV and nested CV. It ends with the split variants that keep the number honest when data has groups, time order or a tuning step.

## The trust problem with a single split

Running example, used through the whole section: a company has 2,000 support emails, 300 spam and 1,700 legitimate. Split 80/20: 1,600 train, 400 test. Train a classifier, measure accuracy: **94.5%**.

A colleague shuffles differently and reruns the same experiment: **91.2%**. A third shuffle: **96.1%**. Same algorithm, same hyperparameters, same model class. Only the partition changed, and the score moved by about five points.

The score is a mean over a finite test sample. For accuracy p on m test rows, the standard error is √(p(1−p)/m). At p = 0.95 and m = 400 that is about **1.1 points**. A swing of a few points across three shuffles is ordinary. Nothing is wrong with the model; the estimate is just noisy.

<figure class="dg">
<svg viewBox="0 0 480 190" role="img" aria-label="Sketch of three estimators of the same model's error: a single split spans a wide range, 5-fold a narrower one, and repeated 5-fold the narrowest.">
<text class="h" x="20" y="20">Same model, three estimators</text>
<text class="s m" x="20" y="50">one split</text>
<line class="lw" x1="90" y1="45" x2="430" y2="45"/>
<circle class="fw" cx="260" cy="45" r="5"/>
<text class="s m" x="20" y="100">5-fold</text>
<line class="la" x1="150" y1="95" x2="370" y2="95"/>
<circle class="fa" cx="260" cy="95" r="5"/>
<text class="s m" x="20" y="150">5×10 repeated</text>
<line class="lo" x1="200" y1="145" x2="320" y2="145"/>
<circle class="fo" cx="260" cy="145" r="5"/>
<text class="s m" x="440" y="172" text-anchor="end">width: how much the score moves when only the split changes</text>
</svg>
<figcaption>Sketch, not measured: averaging over more partitions shrinks the part of the error that comes from the shuffle.</figcaption>
</figure>

There is a second problem hiding in that example. Once you compare twenty models on the same test set and keep the best one, the test set has become a validation set. Its score is now optimistic, because information from the test rows leaked into the choice. A test set is only honest if you look at it once, at the end.

So one split answers "how did this model do on these 400 rows?" The question we actually have is "how will this procedure do on rows it has never seen?" Those are different questions, and the second one needs more than one draw.

## Building K-fold by hand

Take ten emails, A through J, three of them spam (C, F, I). Divide them into five **folds** of two: `[A,B] [C,D] [E,F] [G,H] [I,J]`.

Run five rounds. In round r, hold out fold r and train on the other eight emails, then score on the held-out two. After five rounds, every email has been tested exactly once and trained on four times. Average the five scores.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Ten emails A to J against five rounds. Each email is the test set in exactly one round and trains in the other four; spam emails C, F and I are marked with a star.">
<text class="h" x="20" y="20">10 emails, 5 folds: who is tested when</text>
<text class="s wa" x="20" y="46">* spam</text>
<text class="s m" x="150" y="46" text-anchor="middle">round 1</text>
<text class="s m" x="200" y="46" text-anchor="middle">round 2</text>
<text class="s m" x="250" y="46" text-anchor="middle">round 3</text>
<text class="s m" x="300" y="46" text-anchor="middle">round 4</text>
<text class="s m" x="350" y="46" text-anchor="middle">round 5</text>
<text class="s mono" x="96" y="69" text-anchor="end">A</text>
<rect class="bxa" x="128" y="56" width="44" height="18" rx="2"/>
<text class="s ac" x="150" y="69" text-anchor="middle">T</text>
<rect class="bx" x="178" y="56" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="56" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="56" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="56" width="44" height="18" rx="2"/>
<text class="s mono" x="96" y="91" text-anchor="end">B</text>
<rect class="bxa" x="128" y="78" width="44" height="18" rx="2"/>
<text class="s ac" x="150" y="91" text-anchor="middle">T</text>
<rect class="bx" x="178" y="78" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="78" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="78" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="78" width="44" height="18" rx="2"/>
<text class="s mono wa" x="96" y="113" text-anchor="end">C*</text>
<rect class="bx" x="128" y="100" width="44" height="18" rx="2"/>
<rect class="bxa" x="178" y="100" width="44" height="18" rx="2"/>
<text class="s ac" x="200" y="113" text-anchor="middle">T</text>
<rect class="bx" x="228" y="100" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="100" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="100" width="44" height="18" rx="2"/>
<text class="s mono" x="96" y="135" text-anchor="end">D</text>
<rect class="bx" x="128" y="122" width="44" height="18" rx="2"/>
<rect class="bxa" x="178" y="122" width="44" height="18" rx="2"/>
<text class="s ac" x="200" y="135" text-anchor="middle">T</text>
<rect class="bx" x="228" y="122" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="122" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="122" width="44" height="18" rx="2"/>
<text class="s mono" x="96" y="157" text-anchor="end">E</text>
<rect class="bx" x="128" y="144" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="144" width="44" height="18" rx="2"/>
<rect class="bxa" x="228" y="144" width="44" height="18" rx="2"/>
<text class="s ac" x="250" y="157" text-anchor="middle">T</text>
<rect class="bx" x="278" y="144" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="144" width="44" height="18" rx="2"/>
<text class="s mono wa" x="96" y="179" text-anchor="end">F*</text>
<rect class="bx" x="128" y="166" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="166" width="44" height="18" rx="2"/>
<rect class="bxa" x="228" y="166" width="44" height="18" rx="2"/>
<text class="s ac" x="250" y="179" text-anchor="middle">T</text>
<rect class="bx" x="278" y="166" width="44" height="18" rx="2"/>
<rect class="bx" x="328" y="166" width="44" height="18" rx="2"/>
<text class="s mono" x="96" y="201" text-anchor="end">G</text>
<rect class="bx" x="128" y="188" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="188" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="188" width="44" height="18" rx="2"/>
<rect class="bxa" x="278" y="188" width="44" height="18" rx="2"/>
<text class="s ac" x="300" y="201" text-anchor="middle">T</text>
<rect class="bx" x="328" y="188" width="44" height="18" rx="2"/>
<text class="s mono" x="96" y="223" text-anchor="end">H</text>
<rect class="bx" x="128" y="210" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="210" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="210" width="44" height="18" rx="2"/>
<rect class="bxa" x="278" y="210" width="44" height="18" rx="2"/>
<text class="s ac" x="300" y="223" text-anchor="middle">T</text>
<rect class="bx" x="328" y="210" width="44" height="18" rx="2"/>
<text class="s mono wa" x="96" y="245" text-anchor="end">I*</text>
<rect class="bx" x="128" y="232" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="232" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="232" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="232" width="44" height="18" rx="2"/>
<rect class="bxa" x="328" y="232" width="44" height="18" rx="2"/>
<text class="s ac" x="350" y="245" text-anchor="middle">T</text>
<text class="s mono" x="96" y="267" text-anchor="end">J</text>
<rect class="bx" x="128" y="254" width="44" height="18" rx="2"/>
<rect class="bx" x="178" y="254" width="44" height="18" rx="2"/>
<rect class="bx" x="228" y="254" width="44" height="18" rx="2"/>
<rect class="bx" x="278" y="254" width="44" height="18" rx="2"/>
<rect class="bxa" x="328" y="254" width="44" height="18" rx="2"/>
<text class="s ac" x="350" y="267" text-anchor="middle">T</text>
<text class="s m" x="20" y="300">T = test · every email is tested once and trained four times</text>
<text class="s m" x="20" y="320">every round tests 2 emails and trains on the other 8</text>
</svg>
<figcaption>Each row has exactly one T, and each column has exactly two: the folds partition the data, and every round holds out a different fold.</figcaption>
</figure>

In code, the loop is almost embarrassingly small:

```python
import numpy as np
from sklearn.model_selection import KFold

def cv_score(model, X, y, k=5, seed=0):
    scores = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        model.fit(X[tr], y[tr])
        scores.append(model.score(X[te], y[te]))
    return np.array(scores)

s = cv_score(model, X, y)
print(s.mean(), s.std(ddof=1) / np.sqrt(len(s)))   # the ± people quote
```

Two details worth pausing on. First, `KFold` does **not** shuffle by default; if the CSV is sorted by label, the first fold is all one class. Second, the printed `s.std()/sqrt(k)` is the naive standard error. It assumes the fold scores are independent, and they are not, because the training sets overlap. It is a spread indicator, not a confidence interval.

## K-fold fundamentals ⭐

**Definition.** Split the n rows into k disjoint folds of roughly equal size. For fold r, fit the model on the other k−1 folds and predict fold r. With equal folds, the CV estimate is exactly the mean loss over the n out-of-fold predictions:

```
err_CV = (1/n) · Σ_i L( y_i , ŷ_i^(−κ(i)) )
```

where κ(i) is the fold containing row i and ŷ_i^(−κ(i)) is the prediction for row i from the model that never saw fold κ(i). This identity is the reason to prefer the per-row version: with unequal folds, "mean of fold means" and "mean of rows" differ, so say which one you mean.

**What it is an estimate of.** Not the training error (optimistic: the model has seen those rows) and not the error of the final model on new data exactly. It estimates the risk of the *learning procedure* trained on (k−1)n/k rows, averaged over training sets and test points from the same distribution. That is a subtle but real distinction: Bates, Hastie and Tibshirani (2023) prove that for ordinary least squares, CV estimates the average prediction error of models fit on other training sets of that size, not the prediction error of the model at hand, fit on all n rows. The gap is the learning-curve gap between n(1−1/k) and n rows. For big n or a flat learning curve it is negligible; for small n it can matter.

**Properties worth remembering.**

- Every row is tested exactly once, so there is no waste and no overlap between test sets.
- It is slightly **pessimistic** for the error of the full-data model, because each fold's model trains on less data. More folds means less pessimism.
- Fold scores are **dependent**: any two training sets share (k−2)n/k rows. So the k scores are not k independent measurements.
- It inherits every assumption of exchangeability. If rows are grouped or ordered in time, plain K-fold can be badly optimistic, which is what the variants later fix.
- It measures the whole pipeline that you put inside the loop, nothing more. If scaling or feature selection happens outside, the estimate is for a different, leaky procedure.

**Variance.** There are two sources: the random partition (which rows land in which fold) and the finite test sample. Bengio and Grandvalet (2004) show there is no universal, distribution-free unbiased estimator of the variance of K-fold CV. Their eigen-analysis explains why the naive estimator, which ignores the correlation between fold errors, is grossly optimistic. This is a theorem, not a small-sample annoyance: you cannot get a reliable ± from fold scores alone. Bates et al. show that standard CV intervals can undercover badly, and propose an extra nested loop to estimate the variance.

## Choosing k: the estimate's own bias-variance tradeoff

Here "bias" and "variance" describe the *CV estimate*, not the model. The estimate is an estimator, and it has its own error.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Two curves against k: the pessimism bias of the estimate falls as k grows, while the variance of the estimate rises, crossing in the 5 to 10 region.">
<text class="h" x="20" y="20">The estimate's own bias-variance trade</text>
<path class="ln" d="M60,200 H450"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="70" y="34">error of the estimate</text>
<line class="gr dash" x1="190" y1="40" x2="190" y2="200"/>
<line class="gr dash" x1="280" y1="40" x2="280" y2="200"/>
<path class="lw" d="M100,88 C150,118 240,150 400,180"/>
<path class="la" d="M100,176 C160,156 230,120 400,56"/>
<text class="s wa" x="404" y="184">bias</text>
<text class="s ac" x="404" y="54">variance</text>
<text class="s m" x="100" y="220" text-anchor="middle">2</text>
<text class="s m" x="190" y="220" text-anchor="middle">5</text>
<text class="s m" x="280" y="220" text-anchor="middle">10</text>
<text class="s m" x="400" y="220" text-anchor="middle">n (LOO)</text>
<text class="s m" x="235" y="244" text-anchor="middle">the 5–10 zone</text>
<line class="gr" x1="60" y1="200" x2="60" y2="204"/>
</svg>
<figcaption>Small k trains on too little data (pessimistic); large k makes the folds nearly identical (jumpy). 5 and 10 sit in between.</figcaption>
</figure>

**Bias falls as k grows.** A fold model trains on n(1−1/k) rows: 50% at k = 2, 80% at k = 5, 90% at k = 10, almost 100% at k = n. If the learning curve is still rising at n(1−1/k), the smaller training set makes the error look worse than it will be for the final model. That is an upward (pessimistic) bias for error, and it shrinks as k grows.

**Variance rises as k grows.** The training sets become more and more alike, so their errors are more correlated, and averaging correlated numbers buys less. At k = n every model trains on n−1 of the same n points. The classic intuition: with one influential point (an outlier or a mislabeled row), leaving it out changes the fit a lot, and the n scores are not interchangeable draws.

**Cost rises linearly.** k fits per evaluation, and k times the inference.

So there is no free lunch, and no universal best k:

- k = 5 trains on 80%, needs 5 fits: the default for exploration.
- k = 10 trains on 90%, needs 10 fits: the default for reporting.
- k = n (LOO) is nearly unbiased but expensive and often jumpy.
- k = 2 is cheap, very pessimistic, but its two folds are the least correlated.

Kohavi's 1995 empirical study is the one usually credited with making 10 the default: 10-fold came out best overall, 5-fold nearly as good, and leave-one-out was often worse. The exact ranking depends on the datasets and learners, so treat "10" as a strong default, not a law. The scikit-learn docs give the same practical rule (5 or 10 over LOO) but note the other side: if the learning curve is steep where the fold model sits, 5- or 10-fold can *overestimate* the error while LOO is nearly unbiased.

## Leave-one-out validation

Leave-one-out (LOO) is K-fold with k = n: train n times, each on all but one row, and test on the single left-out row. It is the exhaustive version of leave-p-out, and it uses almost all the data for every fit, so its bias is tiny.

Its weakness is variance and cost. The n training sets differ by one row, so the n errors are highly correlated; averaging them does not shrink uncertainty the way 1/√n suggests. With an unstable learner, a single influential point can move the average a lot. And n fits is expensive for anything but tiny models.

For linear regression there is a beautiful shortcut. Fit once, get the hat matrix H = X(XᵀX)⁻¹Xᵀ, and let h_i be the i-th leverage (diagonal of H). Then

```
LOO-MSE = (1/n) · Σ_i ( (y_i − ŷ_i) / (1 − h_i) )²
```

so leave-one-out costs one fit, not n. The 1/(1−h_i) factor is the point: a high-leverage row has a small residual under the full fit, because it pulls the line toward itself, so the raw residual understates its out-of-fold error. The correction undoes that pull. This quantity is the PRESS statistic, and it is why LOO was popular long before computers made n refits cheap.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Left: five points with one influential outlier, and a steep fitted line. Right: the outlier is held out, the line is much flatter, so the score for that one point is very different from the others.">
<text class="h" x="20" y="20">Why one left-out point can swing the score</text>
<text class="s m" x="120" y="42" text-anchor="middle">all points</text>
<text class="s m" x="360" y="42" text-anchor="middle">outlier held out</text>
<line class="ln" x1="20" y1="200" x2="230" y2="200"/>
<line class="ln" x1="250" y1="200" x2="460" y2="200"/>
<path class="la" d="M35,190 L220,65"/>
<circle class="fm" cx="60" cy="170" r="4"/>
<circle class="fm" cx="90" cy="160" r="4"/>
<circle class="fm" cx="120" cy="155" r="4"/>
<circle class="fm" cx="150" cy="145" r="4"/>
<circle class="fw" cx="190" cy="70" r="6"/>
<path class="lo" d="M265,177 L450,128"/>
<circle class="fm" cx="290" cy="170" r="4"/>
<circle class="fm" cx="320" cy="160" r="4"/>
<circle class="fm" cx="350" cy="155" r="4"/>
<circle class="fm" cx="380" cy="145" r="4"/>
<circle class="bxw dash" cx="420" cy="70" r="6"/>
<text class="s wa" x="420" y="58" text-anchor="middle">held out</text>
<text class="s wa" x="120" y="222" text-anchor="middle">line follows the outlier</text>
<text class="s ok" x="360" y="222" text-anchor="middle">line follows the bulk</text>
</svg>
<figcaption>The outlier's own LOO error is large and unlike the other n−1 errors, so the n scores are not exchangeable draws and their average is jumpy.</figcaption>
</figure>

One more LOO fact worth knowing: for many model-selection problems LOO is asymptotically equivalent to AIC (Stone, 1977). AIC is efficient but not consistent, so LOO can keep a too-large model when the true model is among the candidates. Low bias is not the same as good selection.

## Repeated cross-validation

One K-fold run is still one random partition. Shuffle again, run again, and you get another k scores. **Repeated cross-validation** does this R times and averages all R·k scores.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three 5-fold runs on different shuffles, each producing five scores, all averaged into one estimate.">
<text class="h" x="20" y="20">Repeated 5-fold, R = 3</text>
<text class="s m" x="20" y="56">run 1</text>
<rect class="bx" x="100" y="42" width="50" height="22" rx="3"/>
<rect class="bxa" x="156" y="42" width="50" height="22" rx="3"/>
<rect class="bx" x="212" y="42" width="50" height="22" rx="3"/>
<rect class="bx" x="268" y="42" width="50" height="22" rx="3"/>
<rect class="bx" x="324" y="42" width="50" height="22" rx="3"/>
<text class="s m" x="20" y="106">run 2</text>
<rect class="bx" x="100" y="92" width="50" height="22" rx="3"/>
<rect class="bx" x="156" y="92" width="50" height="22" rx="3"/>
<rect class="bxa" x="212" y="92" width="50" height="22" rx="3"/>
<rect class="bx" x="268" y="92" width="50" height="22" rx="3"/>
<rect class="bx" x="324" y="92" width="50" height="22" rx="3"/>
<text class="s m" x="20" y="156">run 3</text>
<rect class="bx" x="100" y="142" width="50" height="22" rx="3"/>
<rect class="bx" x="156" y="142" width="50" height="22" rx="3"/>
<rect class="bx" x="212" y="142" width="50" height="22" rx="3"/>
<rect class="bx" x="268" y="142" width="50" height="22" rx="3"/>
<rect class="bxa" x="324" y="142" width="50" height="22" rx="3"/>
<text class="s ac" x="390" y="58">5 scores</text>
<text class="s ac" x="390" y="108">5 scores</text>
<text class="s ac" x="390" y="158">5 scores</text>
<path class="ln" d="M250,175 V190" marker-end="url(#r127a)"/>
<rect class="bxo" x="130" y="194" width="220" height="30" rx="4"/>
<text class="s ok" x="240" y="214" text-anchor="middle">mean of 15 scores</text>
<defs><marker id="r127a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Each run reshuffles the folds. Averaging across runs removes some of the luck of one partition.</figcaption>
</figure>

What it buys: less Monte Carlo noise from the partition, so model comparisons are more stable. What it does not buy: less bias from the training-set size, and no protection from leakage. It also does not make the R·k scores independent, so do not feed them into a t-test as if they were R·k samples.

Practical settings: 10-fold × 5 repeats, or 5-fold × 10 repeats, are common. Cost is R·k fits. For comparing two models, repeat with the *same* partitions for both and look at the paired differences per fold. Dietterich's 5×2 CV is the small-sample version: five repeats of 2-fold, ten paired differences, then a t-test.

## Nested CV: honest when you tune

If you use CV to pick the best hyperparameter and then report that best CV score, the number is optimistic. The reason is not mysterious: you took the minimum of many noisy estimates. Even if every configuration had the same true error, the minimum would look good by luck. Varma and Simon (2006) made this concrete on synthetic data with no signal: the tuned classifier's CV error averaged **37.8%** for shrunken centroids and **41.7%** for an SVM, when the true error was 50%. On more than a fifth of the datasets the bias exceeded 20 points.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Outer five folds estimate the error; inside each outer training set an inner five-fold loop tunes the hyperparameter, then the chosen model is scored on the outer test fold.">
<text class="h" x="20" y="20">Nested CV: outer estimates, inner tunes</text>
<text class="s m" x="20" y="50">outer</text>
<rect class="bx" x="90" y="36" width="54" height="22" rx="3"/>
<rect class="bx" x="150" y="36" width="54" height="22" rx="3"/>
<rect class="bxa" x="210" y="36" width="54" height="22" rx="3"/>
<rect class="bx" x="270" y="36" width="54" height="22" rx="3"/>
<rect class="bx" x="330" y="36" width="54" height="22" rx="3"/>
<text class="s ac" x="237" y="52" text-anchor="middle">test</text>
<text class="s m" x="390" y="52">score</text>
<path class="ln" d="M120,62 V84" marker-end="url(#r127b)"/>
<text class="s m" x="20" y="100">inner</text>
<rect class="bx" x="90" y="86" width="42" height="20" rx="3"/>
<rect class="bxo" x="138" y="86" width="42" height="20" rx="3"/>
<rect class="bx" x="186" y="86" width="42" height="20" rx="3"/>
<rect class="bx" x="234" y="86" width="42" height="20" rx="3"/>
<rect class="bx" x="282" y="86" width="42" height="20" rx="3"/>
<text class="s ok" x="159" y="100" text-anchor="middle">val</text>
<text class="s m" x="20" y="140">for each C: inner score, keep the best C</text>
<text class="s m" x="20" y="162">refit on the whole outer train set</text>
<path class="ln" d="M120,120 H330 V68" marker-end="url(#r127b)"/>
<rect class="bxo" x="90" y="184" width="300" height="30" rx="4"/>
<text class="s ok" x="240" y="204" text-anchor="middle">outer score = honest estimate of "tune + train"</text>
<defs><marker id="r127b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The tuning happens inside each outer training set, so the outer test fold never influences the chosen C.</figcaption>
</figure>

Cost: with k outer and l inner folds, each candidate configuration needs k·l fits, plus refits. A 5×5 nested CV over 20 configurations is 500 fits, which is why people use it for the final number and plain CV during exploration.

Two different uses, keep them apart:

- **Tuning:** run CV on all data, pick the best configuration, refit on all data. You get a model, but no honest score.
- **Reporting:** run nested CV. You get an honest score for the *procedure*, but not a single model to ship.

Do both when it matters: nested CV for the number in the report, and an inner CV on all data for the final hyperparameters.

## Which split when

| Data has | Use | Why |
|---|---|---|
| exchangeable rows, regression | `KFold(shuffle=True)` | rows are interchangeable |
| class labels | `StratifiedKFold` | keeps the class ratio in every fold |
| groups (patient, user, document, device) | `GroupKFold` | no group may sit on both sides |
| both classes and groups | `StratifiedGroupKFold` | both constraints at once |
| time order | `TimeSeriesSplit` or forward chaining | training is always in the past |
| time order and overlapping labels | purged CV with an embargo | drop rows whose label window overlaps the test |
| a tuning step | nested CV | selection and scoring on different loops |
| spatial autocorrelation | block CV by region | nearby rows are not independent |

Some rules that go with the table:

- **Preprocess inside the loop.** Imputation, scaling, target encoding, feature selection, PCA and SMOTE are all data-dependent. Fit them on the training fold only, apply to the test fold. `Pipeline` exists for this.
- **Never shuffle time.** Shuffling a time series lets the model train on the future and test on the past. The score goes up, production goes down.
- **Purge and embargo.** If a label is computed over a window (e.g. "price up in the next 5 days"), training rows near the test window carry information about it. Purging drops them; an embargo adds a gap after the test block. This is López de Prado's recipe in *Advances in Financial Machine Learning* (2018). Cerqueira, Torgo and Mozetič (2020) compare CV variants on time series and find that for non-stationary real data, out-of-sample methods that preserve time order are the most accurate; plain CV can still work for stationary series.
- **Keep groups whole.** Splitting a patient's scans across folds measures "recognize this patient", not "diagnose a new patient".

## Mistakes that survive the average

Averaging fixes luck, not procedure. The errors below are still there after 10,000 folds:

1. **Tuning on the folds you report.** The score is a minimum over noise. Fix with nested CV or a final untouched test set.
2. **Preprocessing before splitting.** Scaling on all data, selecting features on all data, or resampling before CV leaks the test rows into training. The estimate can be near-perfect on pure noise.
3. **Shuffling ordered data.** Time series, but also any file that is sorted by date or by label.
4. **Splitting groups.** Same user, patient, document or device on both sides.
5. **Reading the fold spread as a confidence interval.** Folds are correlated; the naive SE is too small, and there is no universal unbiased variance estimator (Bengio & Grandvalet, 2004).
6. **Comparing many models and reporting the best.** The maximum over noisy estimates is biased upward. Use the same folds, look at paired differences, and correct for the number of comparisons.
7. **Reporting a single number for class-imbalanced data.** Accuracy can be 99% while every minority row is wrong. Stratify and report per-class or ranking metrics.
8. **Trusting CV under distribution shift.** CV estimates risk under the same distribution. It says nothing about next year's data, a new hospital or a new language.

The short version: CV answers "how well would this procedure do on another sample from this population?" It cannot answer "will it work in production?" for you.

## Sources

Primary papers and references used here:

- Arlot, S. and Celisse, A. (2010). *A survey of cross-validation procedures for model selection.* Statistics Surveys 4:40–79. https://arxiv.org/abs/0907.4728
- Bates, S., Hastie, T. and Tibshirani, R. (2023). *Cross-validation: what does it estimate and how well does it do it?* JASA. https://arxiv.org/abs/2104.00673
- Bengio, Y. and Grandvalet, Y. (2004). *No unbiased estimator of the variance of K-fold cross-validation.* JMLR 5:1089–1105. https://www.jmlr.org/papers/v5/grandvalet04a.html
- Cawley, G. C. and Talbot, N. L. C. (2010). *On over-fitting in model selection and subsequent selection bias in performance evaluation.* JMLR 11:2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
- Cerqueira, V., Torgo, L. and Mozetič, I. (2020). *Evaluating time series forecasting models: an empirical study on performance estimation methods.* Machine Learning 109:1997–2028. https://arxiv.org/abs/1905.11744
- Dietterich, T. G. (1998). *Approximate statistical tests for comparing supervised classification learning algorithms.* Neural Computation 10(7):1895–1923.
- Efron, B. and Tibshirani, R. (1997). *Improvements on cross-validation: the .632+ bootstrap method.* JASA 92:548–560.
- Kohavi, R. (1995). *A study of cross-validation and bootstrap for accuracy estimation and model selection.* IJCAI 1995.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- Roberts, D. R. et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography 40:913–929.
- Stone, M. (1974). *Cross-validatory choice and assessment of statistical predictions.* JRSS-B 36:111–147.
- Stone, M. (1977). *An asymptotic equivalence of choice of model by cross-validation and Akaike's criterion.* JRSS-B 39:44–47.
- Varma, S. and Simon, R. (2006). *Bias in error estimation when using cross-validation for model selection.* BMC Bioinformatics 7:91. https://doi.org/10.1186/1471-2105-7-91
- scikit-learn user guide, §3.1 *Cross-validation: evaluating estimator performance.* https://scikit-learn.org/stable/modules/cross_validation.html
- Wikipedia, *Cross-validation (statistics).* https://en.wikipedia.org/wiki/Cross-validation_(statistics)
- The long read in this section: `content/book/ch04/03-cross-validation.md`.
