# 122 — Bias–variance tradeoff

**Part:** 04 Classical Machine Learning · Generalization
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A model is fitted on one random training set and then judged on new data. Its expected error on that new data is not one number but a sum: how far the model's *average* prediction sits from the truth (**bias**), how much the prediction *wobbles* when the training set changes (**variance**), and the noise in the target that no model can remove. The **tradeoff** is that the usual way to reduce one is to increase the other: a more flexible model follows the data more closely (bias down) but follows its accidents too (variance up); a stiffer model ignores accidents (variance down) but also misses real structure (bias up). Knowing which term dominates tells you which fix to apply, and the decomposition is an exact identity for squared loss, not a heuristic.

## A thermometer and three bad models

A lab buys three thermometers and compares each with a true 100° bath, reading it again and again.

- **A** reads 102° every single time. Repeatable, wrong. High bias, zero variance.
- **B** reads 97°, 99°, 100°, 101°, 103° over five tries: average 100°, but jumpy. Zero bias, high variance.
- **C** reads 98°, 100°, 102°, 104°, 106°: average 102° and jumpy. Both.

One reading cannot tell them apart: A and B could both show 101° once. You need the **whole distribution of readings**, i.e. many imagined training sets. That is the central move of the whole topic: bias is a property of the *average* over training sets, variance is a property of the *spread* around that average, and a single fitted model gives you one dot from that distribution.

The fixes also differ. A needs recalibration (a different model family, better features): no amount of extra readings will center it. B needs averaging or more data: its center is already right. C needs both.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three models as readings on a number line around the true 100 degrees. A always reads 102, B scatters from 97 to 103 around 100, C scatters from 98 to 106 around 102.">
<path class="gr dash" d="M250,34 V280"/>
<text class="s m" x="250" y="24" text-anchor="middle">true 100°</text>
<text class="s h" x="60" y="52">A: steady, always 2° high</text>
<path class="ln" d="M60,80 H440"/>
<circle class="fa" cx="300" cy="74" r="4"/>
<circle class="fa" cx="300" cy="78" r="4"/>
<circle class="fa" cx="300" cy="82" r="4"/>
<circle class="fa" cx="300" cy="86" r="4"/>
<rect class="bxa" x="295" y="92" width="10" height="10"/>
<text class="s m" x="288" y="102" text-anchor="end">avg 102°</text>
<text class="s h" x="60" y="132">B: right on average, jumpy</text>
<path class="ln" d="M60,160 H440"/>
<circle class="fa" cx="175" cy="160" r="4"/>
<circle class="fa" cx="225" cy="160" r="4"/>
<circle class="fa" cx="250" cy="160" r="4"/>
<circle class="fa" cx="275" cy="160" r="4"/>
<circle class="fa" cx="325" cy="160" r="4"/>
<rect class="bxa" x="245" y="172" width="10" height="10"/>
<text class="s m" x="238" y="182" text-anchor="end">avg 100°</text>
<text class="s h" x="60" y="212">C: off and jumpy</text>
<path class="ln" d="M60,240 H440"/>
<circle class="fa" cx="200" cy="240" r="4"/>
<circle class="fa" cx="250" cy="240" r="4"/>
<circle class="fa" cx="300" cy="240" r="4"/>
<circle class="fa" cx="350" cy="240" r="4"/>
<circle class="fa" cx="400" cy="240" r="4"/>
<rect class="bxa" x="295" y="252" width="10" height="10"/>
<text class="s m" x="288" y="262" text-anchor="end">avg 102°</text>
</svg>
<figcaption>Each dot is one reading, the square is the average, the dashed line is the truth. A is centered wrong and tight; B is centered right but wide; C is both.</figcaption>
</figure>

## Two ways to be wrong

The tradeoff has two familiar failure modes, and they are the two ends of one dial.

| | High bias (underfitting) | High variance (overfitting) |
|---|---|---|
| Training error | High | Very low |
| Test error | High | High |
| Gap (test − train) | Small | Large |
| Cause | Model family cannot express the truth; too much regularization | Model follows this sample's noise; too little data or too much capacity |
| Typical fix | More capacity, better features, less regularization | More data, regularization, ensembling, early stopping |

A straight line through a sine wave has high bias: even with infinite data it is wrong. A degree-15 polynomial on 25 noisy points has high variance: with a different 25 points it changes completely. The deadly one is variance, because the training error looks great and gives no warning; only held-out error shows it.

Note the word **bias** here is not a moral failing of the model. It is the error that survives averaging over training sets, and some bias is necessary: a learner with zero bias would fit every possible data set equally well, including pure noise (the "no free lunch" argument). Bias is the assumption that lets a finite sample generalize.

## The dartboard

Accuracy versus precision, the classic two-by-two:

- **low bias, low variance** (accurate and precise): hits clustered on the bullseye. The model you want.
- **low bias, high variance** (accurate, imprecise): scattered around the bullseye. More data or averaging tightens it.
- **high bias, low variance** (inaccurate, precise): tight cluster away from the center. More data does not help; you need a different model.
- **high bias, high variance**: scattered and off-center. Worst case.

The bullseye is f(x), each hit is f̂_D(x) from one training set, and the center of the cluster is E_D[f̂_D(x)]. Bias is the distance from the cluster center to the bullseye; variance is the size of the cluster. The picture makes the key asymmetry visible: **more data shrinks the cluster, it does not move it.**

## The mathematical decomposition

Setup: `y = f(x) + ε` with `E[ε] = 0`, `Var(ε) = σ²`, and ε independent of the training set D. Fit `f̂_D` on D. Fix a test point x. Then

```
E_{D,ε}[(y − f̂_D(x))²]
  = E[(f(x) + ε − f̂)²]
  = E[(f − f̂)²] + 2 E[ε (f − f̂)] + E[ε²]
  = E_D[(f − f̂_D)²] + σ²                         (E[ε]=0, ε independent of D)
  = E_D[((f − E f̂) + (E f̂ − f̂_D))²] + σ²
  = (f − E f̂)² + E_D[(f̂_D − E f̂)²] + σ²         (cross term has mean 0)
  = Bias² + Variance + Noise
```

with

- `Bias(f̂(x)) = E_D[f̂_D(x)] − f(x)`
- `Variance(f̂(x)) = E_D[(f̂_D(x) − E_D[f̂_D(x)])²]`
- `Noise = σ² = E[(y − f(x))²]`

The second equality is just expanding the square; the third kills the cross term because ε is mean-zero and independent of D and f̂; the last re-centers f̂ around its mean and kills the new cross term because `E_D[E f̂ − f̂] = 0`. Nothing here assumes a particular model. It is an identity about the *algorithm* (the whole map D → f̂_D), not about one fitted model.

Averaging over x (if x is random) gives the integrated version: `MSE = E_x[Bias²] + E_x[Variance] + E_x[σ²(x)]`.

Sign convention: some texts write `Bias = f − E f̂`, which is the negative of the above. The squared term is identical, so only the definition line changes; when comparing formulas, check the sign.

## Error decomposition foundations

Five things that make the identity reliable in practice:

1. **There are three expectations, and they are nested.** Over the noise ε (the new label), over the training set D, and sometimes over x. Most confusion in the wild comes from mixing them: variance is over D, not over ε; the noise term is over ε, not over D.
2. **It only needs `y = f + ε`, `E[ε] = 0`, and ε independent of D.** Heavy tails are fine (the second moment just has to exist).
3. **Squared loss is special.** The cross term vanishes only because of the quadratic. For **0-1 loss** there is no unique decomposition: several are in use and each defines "bias" differently (Kong & Dietterich 1995; Kohavi & Wolpert 1996; Domingos 2000). A clean additive version survives for **Bregman divergences** (squared loss, log loss / KL): Bayes error + bias + variance (Pfau 2013).
4. **The noise term is the Bayes error** for squared loss: the best possible predictor is f(x) itself and its error is σ². In classification the irreducible part is the label uncertainty `E_x[1 − max_y P(y|x)]`, which is zero only if classes are separable.
5. **The identity is pointwise.** Bias can be positive at one x and negative at another and cancel in the average; the noise can vary with x (heteroscedastic). Look at curves, not just the average, when the average looks surprisingly good.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The expected squared error splits into three boxes: squared bias, variance, and noise.">
<defs><marker id="bv2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="14" width="240" height="48" rx="6"/>
<text class="h" x="240" y="36" text-anchor="middle">expected squared error</text>
<text class="s mono" x="240" y="53" text-anchor="middle">E[(y − f̂(x))²]</text>
<path class="ln" d="M240,62 V92" marker-end="url(#bv2a)"/>
<path class="ln" d="M80,96 H400"/>
<path class="ln" d="M80,96 V118" marker-end="url(#bv2a)"/>
<path class="ln" d="M240,96 V118" marker-end="url(#bv2a)"/>
<path class="ln" d="M400,96 V118" marker-end="url(#bv2a)"/>
<rect class="bx" x="15" y="122" width="130" height="102" rx="6"/>
<text class="h" x="80" y="146" text-anchor="middle">bias²</text>
<text class="s mono" x="80" y="168" text-anchor="middle">(E f̂ − f)²</text>
<text class="s m" x="80" y="192" text-anchor="middle">model too simple,</text>
<text class="s m" x="80" y="208" text-anchor="middle">underfits</text>
<rect class="bx" x="175" y="122" width="130" height="102" rx="6"/>
<text class="h" x="240" y="146" text-anchor="middle">variance</text>
<text class="s mono" x="240" y="168" text-anchor="middle">E[(f̂ − E f̂)²]</text>
<text class="s m" x="240" y="192" text-anchor="middle">too sensitive</text>
<text class="s m" x="240" y="208" text-anchor="middle">to the sample</text>
<rect class="bx" x="335" y="122" width="130" height="102" rx="6"/>
<text class="h" x="400" y="146" text-anchor="middle">noise</text>
<text class="s mono" x="400" y="168" text-anchor="middle">σ² = E[(y − f)²]</text>
<text class="s m" x="400" y="192" text-anchor="middle">irreducible:</text>
<text class="s m" x="400" y="208" text-anchor="middle">no model can win</text>
<text class="s m" x="240" y="254" text-anchor="middle">the three terms add up to the total, exactly</text>
</svg>
<figcaption>One identity, three causes. The noise box is a floor; only the first two boxes respond to modelling choices.</figcaption>
</figure>

## Signal and noise separation

`f(x)` is the **signal**, ε is the **noise**, and the decomposition separates what the learner can fix from what it cannot. Three useful refinements:

- **Noise floor as a stopping rule.** Estimate σ² (repeated measurements at the same x, or the plateau of a learning curve) and compare test error with it. If test error is already ≈ σ², more tuning is wasted; the remaining gap is measurement, not model.
- **Deterministic noise** (Abu-Mostafa, *Learning from Data*): when the target is noiseless but too complex for the hypothesis class H, the part of f that H cannot represent behaves exactly like noise to the learner. That is why a too-simple model has a high error floor even on clean data, and why "irreducible" depends on the model family you allow.
- **Aleatoric vs epistemic**: aleatoric = the noise in the data-generating process (irreducible); epistemic = uncertainty from limited data or knowledge (reducible with more data or a better model). The bias² + variance terms are the epistemic part, σ² the aleatoric part.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Error against training set size: variance falls, bias stays, total error approaches the noise floor.">
<path class="ln" d="M60,250 H440"/>
<path class="ln" d="M60,250 V30"/>
<text class="s m" x="440" y="272" text-anchor="end">training set size →</text>
<text class="s m" x="60" y="20">error</text>
<path class="gr dash" d="M60,232.4 L440,232.4"/>
<text class="s m" x="70" y="226">noise σ²</text>
<path class="lw" d="M60.0,56.4 L79.0,70.9 L98.0,83.7 L117.0,95.0 L136.0,105.1 L155.0,114.2 L174.0,122.4 L193.0,129.9 L212.0,136.8 L231.0,143.3 L250.0,149.4 L269.0,155.2 L288.0,160.7 L307.0,166.0 L326.0,171.0 L345.0,175.8 L364.0,180.3 L383.0,184.5 L402.0,188.5 L421.0,192.1 L440.0,195.4"/>
<path class="lo" d="M60.0,129.0 L79.0,143.8 L98.0,156.7 L117.0,168.1 L136.0,178.1 L155.0,186.8 L174.0,194.5 L193.0,201.3 L212.0,207.2 L231.0,212.4 L250.0,217.0 L269.0,221.0 L288.0,224.6 L307.0,227.7 L326.0,230.4 L345.0,232.8 L364.0,234.9 L383.0,236.7 L402.0,238.3 L421.0,239.8 L440.0,241.0"/>
<path class="la" d="M60.0,195.0 L79.0,194.8 L98.0,194.6 L117.0,194.6 L136.0,194.7 L155.0,194.9 L174.0,195.4 L193.0,196.2 L212.0,197.2 L231.0,198.5 L250.0,200.0 L269.0,201.8 L288.0,203.7 L307.0,205.9 L326.0,208.2 L345.0,210.6 L364.0,213.0 L383.0,215.4 L402.0,217.7 L421.0,219.9 L440.0,222.0"/>
<text class="s wa" x="66" y="50">total</text>
<text class="s ok" x="66" y="120">variance</text>
<text class="s ac" x="66" y="186">bias²</text>
</svg>
<figcaption>More data is the variance fix: the variance curve collapses toward zero while the bias curve barely moves, so the total error approaches the bias-plus-noise floor.</figcaption>
</figure>

## The alternate training set perspective

The decomposition is easiest to *believe* if you imagine the experiment literally: fix x, draw many training sets D₁ … D_M, fit the same algorithm on each, and look at the cloud of predictions.

- The **average** of the cloud is a model with zero variance and the same bias. Its error is bias² + σ².
- Any **single** member has the extra variance as a penalty. The variance is exactly the price of having only one training set.
- Averaging the cloud (if you could) would remove the variance. You cannot get the cloud, but you can approximate it by resampling.

That one picture explains most of the standard toolbox:

- **Bagging** (bootstrap aggregating): average B models fitted on bootstrap samples. Bias is roughly unchanged (each model sees nearly the full data), variance becomes `ρσ² + (1−ρ)σ²/B` for correlation ρ between models. Independent models (ρ = 0) divide variance by B; correlated ones bottom out at ρσ². That is why bagging helps deep trees (unstable, high variance) and does almost nothing for linear regression (already stable).
- **Boosting**: fit models sequentially on the residual, so it mostly reduces **bias**; it can add variance, which is why it needs shrinkage, small trees and early stopping.
- **kNN**: at a fixed x, `Variance = σ²/k` exactly, while bias is a monotone increasing function of k. k is a flexibility dial pointing the other way from polynomial degree.
- **Ridge**: increasing λ shrinks coefficients, which increases bias² and decreases variance; the λ that minimizes MSE is not 0 in general.
- **More data**: the variance term shrinks (≈ 1/n for smooth parametric models), bias stays.

The **U-curve** is the sum of these: test error against capacity first falls (bias dominated) and then rises (variance dominated). The minimum is where `dBias²/dCapacity = −dVariance/dCapacity`, but there is no analytic way to find it in practice, so you measure it with cross-validation. Training error is monotone decreasing and cannot show the U at all, which is why it cannot choose capacity.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Several models feed into an average; the average keeps the bias and divides the variance.">
<defs><marker id="bv2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="28" width="110" height="36" rx="6"/>
<text class="s" x="75" y="50" text-anchor="middle">tree 1</text>
<rect class="bx" x="20" y="84" width="110" height="36" rx="6"/>
<text class="s" x="75" y="106" text-anchor="middle">tree 2</text>
<text class="s m" x="75" y="140" text-anchor="middle">⋮</text>
<rect class="bx" x="20" y="152" width="110" height="36" rx="6"/>
<text class="s" x="75" y="174" text-anchor="middle">tree B</text>
<path class="ln" d="M130,46 L214,102" marker-end="url(#bv2b)"/>
<path class="ln" d="M130,102 L214,111" marker-end="url(#bv2b)"/>
<path class="ln" d="M130,170 L214,120" marker-end="url(#bv2b)"/>
<rect class="bxa" x="218" y="84" width="110" height="52" rx="6"/>
<text class="h" x="273" y="106" text-anchor="middle">average</text>
<text class="s mono" x="273" y="124" text-anchor="middle">f̄ = mean f̂ᵦ</text>
<path class="ln" d="M328,110 H386" marker-end="url(#bv2b)"/>
<rect class="bxo" x="390" y="84" width="72" height="52" rx="6"/>
<text class="l" x="426" y="118" text-anchor="middle">f̄</text>
<text class="s" x="20" y="212">bias: same as one model</text>
<text class="s" x="240" y="212">variance: ρσ² + (1−ρ)σ²/B</text>
</svg>
<figcaption>Averaging many fitted models keeps their common bias but cancels the part of their variance that is independent.</figcaption>
</figure>

## Bias: systematic error

The word is used in three communities for the same thing: error that does not average away.

- **Statistics**: `bias(θ̂) = E[θ̂] − θ`. The sample mean is unbiased; the n−1 sample variance is deliberately biased so that it is unbiased for σ²; shrinkage estimators (ridge, James–Stein) are biased but can have lower MSE. The estimator identity `MSE(θ̂) = bias(θ̂)² + Var(θ̂)` is the same algebra as the prediction one.
- **Measurement**: systematic vs random error; accuracy vs precision; a miscalibrated scale reads consistently high. Calibration of probabilistic classifiers is this idea in ML clothes: the average predicted probability should match the observed frequency.
- **Machine learning**: the *inductive bias* is the set of assumptions in H (linear models: strong; 1-NN: weak). It is not a bug: it is what lets the model generalize from a finite sample. Regularization, priors, early stopping, pruning, max depth and smoothing are all deliberate injections of bias to buy a larger reduction in variance.

The practical rule that follows: **when error is bias-dominated, change the model or the features; when it is variance-dominated, add data, regularize or average.** Applying the wrong fix feels like effort with no progress.

## Beyond the U-curve

The classical U assumes the model cannot interpolate the data. Modern over-parameterized models can drive training error to zero and then keep improving as capacity grows, the **double descent** phenomenon: after the interpolation threshold, variance falls again (Belkin et al. 2019). The decomposition still holds; the shape of the variance term is what changes. Also, a model with many parameters is not automatically high variance (Neal et al. 2018), so "complexity" should mean something measured (effective degrees of freedom), not the raw parameter count.

## Deep reads

**Wikipedia, "Bias–variance tradeoff"** (https://en.wikipedia.org/wiki/Bias%E2%80%93variance_tradeoff)
- "The bias error is an error from erroneous assumptions in the learning algorithm. High bias can cause an algorithm to miss the relevant relations between features and target outputs (underfitting)."
- "The variance is an error from sensitivity to small fluctuations in the training set. High variance may result from an algorithm modeling the random noise in the training data (overfitting)."
- "The bias–variance decomposition is a way of analyzing a learning algorithm's expected generalization error with respect to a particular problem as a sum of three terms, the bias, variance, and a quantity called the irreducible error, resulting from noise in the problem itself."
- "Since all three terms are non-negative, the irreducible error forms a lower bound on the expected error on unseen samples."
- kNN closed form: `E[(y−f̂(x))²|X=x] = (f(x) − 1/k Σ f(Nᵢ(x)))² + σ²/k + σ²`; "the bias (first term) is a monotone rising function of k, while the variance (second term) drops off as k is increased."
- "boosting combines many 'weak' (high bias) models in an ensemble that has lower bias than the individual models, while bagging combines 'strong' learners in a way that reduces their variance."
- "It is an often made fallacy to assume that complex models must have high variance."

**Scott Fortmann-Roe, "Understanding the Bias-Variance Tradeoff"** (http://scott.fortmann-roe.com/docs/BiasVariance.html, 2012)
- "Error due to Bias: ... the difference between the expected (or average) prediction of our model and the correct value which we are trying to predict."
- "Error due to Variance: ... the variability of a model prediction for a given data point."
- `Err(x) = (E[f̂(x)] − f(x))² + E[(f̂(x) − E[f̂(x)])²] + σ²_ε`
- "the sweet spot for any model is the level of complexity at which the increase in bias is equivalent to the reduction in variance", `dBias/dComplexity = −dVariance/dComplexity`.
- "In Random Forests ... the bias of the full model is equivalent to the bias of a single decision tree ... averaging them the variance of the final model can be greatly reduced."

**Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, §7.3** (https://hastie.su.domains/ElemStatLearn/)
- `Err(x₀) = σ²_ε + [E f̂(x₀) − f(x₀)]² + E[f̂(x₀) − E f̂(x₀)]²` = irreducible error + bias² + variance.
- The expected test error is what model selection should target; training error is a biased-down estimate of it.

**James, Witten, Hastie & Tibshirani, *ISLR*, §2.2.3** (https://www.statlearning.com/)
- The expected test MSE of a prediction at x₀ splits into `Var(f̂(x₀)) + [Bias(f̂(x₀))]² + Var(ε)`; the last term is irreducible.

**Geman, Bienenstock & Doursat, "Neural Networks and the Bias/Variance Dilemma", *Neural Computation* 4(1):1–58, 1992** (https://direct.mit.edu/neco/article/4/1/1-58/5624)
- The paper that made the dilemma central: for neural nets, it is "a tradeoff between the bias and the variance of the estimator", and no architecture escapes it. Wikipedia summarizes one of its results: under reasonable assumptions the bias of 1-NN vanishes as the training set grows.

**C3DS, "Bias–Variance and Learning Curves", §52** (https://ssc.ucsf.edu/c3ds/ml-bias-variance.html)
- `E[(Y − f̂_D(x₀))²] = σ² + (E_D[f̂_D(x₀)] − f(x₀))² + E_D[(f̂_D(x₀) − E_D[f̂_D(x₀)])²]` (§52.1, credited to Geman et al. 1992 and Hastie et al. 2009).
- "The bias is the difference between the average prediction, over all training sets the procedure could have received, and the true value. The variance is the spread of the predictions around that average."

**Domingos, "A Unified Bias-Variance Decomposition for Zero-One and Squared Loss", AAAI 2000** (https://cdn.aaai.org/AAAI/2000/AAAI00-086.pdf)
- "we define bias and variance for an arbitrary loss function, and show that the resulting decomposition specializes to the standard one for the squared-loss case, and to a close relative of Kong and Dietterich's (1995) one for the zero-one case."

**Belkin, Hsu, Ma & Mandal, "Reconciling modern machine-learning practice and the classical bias–variance trade-off", PNAS 2019** (https://www.pnas.org/doi/full/10.1073/pnas.1903070116)
- "This 'double-descent' curve subsumes the textbook U-shaped bias–variance trade-off curve by showing how increasing model capacity beyond the point of interpolation results in improved performance."

**Neal et al., "A Modern Take on the Bias-Variance Tradeoff in Neural Networks", arXiv:1810.08591** (https://arxiv.org/abs/1810.08591)
- Shows variance is not monotone in network width for over-parameterized nets; the classical "more parameters = more variance" intuition is too simple.

**Abu-Mostafa, Magdon-Ismail & Lin, *Learning from Data*, §1.4.2** (https://work.caltech.edu/telecourse)
- Noisy targets as `P(y|x)` instead of `y = f(x)`; and the idea of deterministic noise: the part of a deterministic target the hypothesis class cannot fit behaves like noise.

**Encyclopedia of Mathematics, "Biased estimator"** (https://encyclopediaofmath.org/wiki/Biased_estimator)
- "If the function b(θ) = E_θ{T} − f(θ) is not identically equal to zero ... then T is called a biased estimator of f(θ) and b(θ) is called the bias or systematic error of T."

**Scikit-learn, "Single estimator versus bagging: bias-variance decomposition"** (https://scikit-learn.org/stable/auto_examples/ensemble/plot_bias_variance.html)
- "the bias term measures the average amount by which the predictions of the estimator differ from the predictions of the best possible estimator for the problem (i.e., the Bayes model). The variance term measures the variability of the predictions of the estimator when fit over different random instances of the same problem."

**Ridge vignette, genridge** (https://cloud.r-project.org/web/packages/genridge/vignettes/genridge.html)
- "the bias of the estimates increases as λ increases, but their sampling variance decreases as λ increases."

## The single fact

**`E[(y − f̂(x))²] = (E_D f̂ − f)² + E_D[(f̂ − E_D f̂)²] + σ²`: bias², variance and noise add exactly, and pushing one down usually pushes another up, so capacity should minimize their sum, never one term alone.**

## What is still missing

- Double descent in full (topic 124 covers it): what exactly happens to each term past the interpolation threshold.
- The Bayesian view: posterior predictive mean and variance, and a proper epistemic/aleatoric split.
- Decompositions for other losses: 0-1, MAE, quantile, and the Bregman family in detail.
- The variance of the cross-validation estimate itself: choosing capacity with a noisy estimate of the U.
- Bias–variance for causal estimators and for models that are tuned on the same data they are evaluated on.

## Next targets

- 123 Regularization toolkit
- 124 Beyond the classical U-curve
