# 121 — Learning theory: what learning can promise

**Part:** 04 Classical Machine Learning
**Section:** Foundations & the End-to-End Workflow
**Status:** done
**Started:** 2026-12-21
**Prereq:** 03 Math › Probability & Statistics
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every learner makes a promise of the form "if the world is like this, then my error will be small". Learning theory studies the "if" and the "then" separately: which assumptions are hidden in a model, what guarantee they buy, and how many examples the guarantee costs. It is the fine print on every benchmark score.

The topic has two halves:

1. **The logic of the promise.** Inductive bias (you must prefer some generalization), no free lunch (you cannot prefer everything equally), PAC learning (how much data a promise costs), and the VC dimension (which classes can be learned at all).
2. **The geometry that makes it affordable.** The curse of dimensionality (why more features usually hurt), the manifold hypothesis (why they usually do not, for real data), and the modern corrections: double descent, benign overfitting, implicit bias.

The spine of the whole argument:

- You cannot learn without a bias (Mitchell; no free lunch).
- If the hypothesis class has finite VC dimension, you can learn with m ≈ (VC + ln(1/δ)) / ε².
- If the data lies on a low-dimensional manifold, you can learn even when the class is huge, because the cost follows the intrinsic dimension.
- If the algorithm is stable, or has a good prior, you can learn without bounding the class at all.
- Deep nets are huge, fit noise, and still generalize: the last three points plus implicit bias and double descent are the current explanation.

## Deep reads

### Source 1: Valiant (1984) A Theory of the Learnable
**URL:** https://dl.acm.org/doi/pdf/10.1145/1968.1972
- Learning is "knowledge acquisition in the absence of explicit programming": a program gets examples and must return a general rule. The paper makes that precise enough to prove theorems about.
- The three ingredients of the protocol: an information-gathering mechanism (examples from an unknown distribution), a notion of what counts as a good rule (error), and a cost measure (samples and time).
- The PAC promise: for every distribution, with probability at least 1 − δ, the output has error at most ε, and the sample size and running time are polynomial in 1/ε, 1/δ and the concept description length. "Probably" = δ, "approximately" = ε.
- The distribution is unknown but fixed, and there is no assumption on it. That is why the guarantee transfers: a bound that holds for all D needs no knowledge of the D that generated your data.
- Positive results: simple propositional classes (conjunctions of literals and relatives) are learnable in this model. The framework also separates information-theoretic learnability from computational learnability: a class can be learnable in principle and still too hard to learn in polynomial time.

### Source 2: Vapnik and Chervonenkis (1971) On the uniform convergence of relative frequencies
**URL:** https://courses.physics.illinois.edu/ece544na/fa2014/vapnik71.pdf
- The question: when does the empirical frequency of an event estimate its probability *uniformly* over a whole class of events? ERM lives or dies on this.
- Uniform convergence can fail in the simplest setting: over the class of all events, there is always some event that fits the sample and has any probability you like on new data.
- The sufficient condition depends only on the class, not on the distribution. Let the **growth function** m_S(r) be the most dichotomies S can cut out of any r points. If m_S(r) grows slower than 2^r, uniform convergence holds.
- The **VC dimension** is the largest r with m_S(r) = 2^r. Finite VC implies polynomial growth (Sauer's lemma: m_S(r) ≤ Σ_{i≤d} C(r,i) ≤ (er/d)^d), which implies uniform convergence, which implies ERM is consistent.
- The classical inequality: P{sup_S |ν − P| > ε} ≤ 4 m_S(2n) exp(−nε²/8). No assumption on P appears: this is the origin of "distribution-free".

### Source 3: Blumer, Ehrenfeucht, Haussler, Warmuth (1987, 1989)
- 1987, "Occam's razor": if a hypothesis comes from a class of size |H| and fits the data, then with probability 1 − δ its error is at most (ln|H| + ln(1/δ))/m. Short hypotheses generalize; that is the first quantitative Occam's razor.
- 1989, "Learnability and the Vapnik–Chervonenkis dimension": in the binary classification setting, PAC learnability is equivalent to finite VC dimension.
- Both directions matter. Finite VC ⇒ ERM with enough samples works. Infinite VC ⇒ no learner works: an adversary finds a shattered set and puts a distribution on it where any hypothesis must look right on the sample and be wrong off it.
- This closes the loop from Source 2: capacity is the price of the promise.

### Source 4: Ehrenfeucht, Haussler, Kearns, Valiant (1989) A general lower bound
**URL:** https://www.sciencedirect.com/science/article/pii/0890-5401(89)90002-3
- Matching lower bounds: no algorithm can beat the VC rates in the worst case. Realizable case Ω((d + ln(1/δ))/ε); agnostic case Ω((d + ln(1/δ))/ε²).
- Together with the upper bounds this gives Θ((d + ln(1/δ))/ε) and Θ((d + ln(1/δ))/ε²): the VC dimension is not just sufficient, it is the right coordinate.
- The proof idea is adversarial: a hard distribution concentrated on d shattered points plus rare points that punish any unsampled region. A learner that has not seen enough examples cannot distinguish the good hypothesis from a bad one.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A distribution D gives a sample S of m examples to a learner A, which returns h. On the sample we can measure the empirical risk R-hat; on new data the true risk R is unknown. The guarantee says R is at most R-hat plus epsilon, with probability at least 1 minus delta.">
<defs><marker id="p121a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What a guarantee promises</text>
<rect class="bxa" x="20" y="40" width="110" height="36" rx="6"/>
<text class="s" x="75" y="63" text-anchor="middle">unknown D</text>
<path class="ln" d="M130,58 H162" marker-end="url(#p121a1)"/>
<rect class="bx" x="162" y="40" width="126" height="36" rx="6"/>
<text class="s" x="225" y="63" text-anchor="middle">sample S ~ D^m</text>
<path class="ln" d="M288,58 H320" marker-end="url(#p121a1)"/>
<rect class="bx" x="320" y="40" width="120" height="36" rx="6"/>
<text class="s" x="380" y="63" text-anchor="middle">learner A</text>
<path class="ln" d="M380,76 V100" marker-end="url(#p121a1)"/>
<rect class="bxo" x="320" y="100" width="120" height="34" rx="6"/>
<text class="s" x="380" y="122" text-anchor="middle">h = A(S)</text>
<text class="s m" x="20" y="108">on S we can measure:</text>
<text class="s mono" x="20" y="128">R̂(h) = mean loss</text>
<text class="s m" x="20" y="152">on new data we want:</text>
<text class="s mono" x="20" y="172">R(h) = E[loss]</text>
<path class="ln" d="M20,196 H440"/>
<circle class="fa" cx="120" cy="196" r="4"/>
<circle class="fw" cx="200" cy="196" r="4"/>
<text class="s ac" x="120" y="186" text-anchor="middle">R̂</text>
<text class="s wa" x="200" y="186" text-anchor="middle">R</text>
<path class="gr dash" d="M120,204 H200"/>
<text class="s" x="160" y="222" text-anchor="middle">gap ≤ ε</text>
<text class="s ok" x="240" y="222">with probability 1 − δ over S</text>
<text class="s m" x="20" y="244">ε shrinks with m: about sqrt((VC + ln(1/δ)) / m)</text>
</svg>
<figcaption>The promise is two-sided: the observable R̂ is on the sample, the unknown R is on new data, and the theory bounds the gap, not the risk itself.</figcaption>
</figure>

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Log-log plot: sample size m against 1 over epsilon. The agnostic PAC bound rises as epsilon to the minus two (slope 2); the realizable bound rises as epsilon to the minus one (slope 1). With VC dimension 101 and delta 0.05, epsilon 0.1 costs about 10 thousand samples and epsilon 0.01 about 1 million.">
<text class="h" x="20" y="22">Sample size m vs accuracy 1/ε (log–log)</text>
<path class="ln" d="M60,210 H450"/>
<path class="ln" d="M60,210 V40"/>
<text class="s m" x="60" y="232" text-anchor="middle">1</text>
<text class="s m" x="255" y="232" text-anchor="middle">10</text>
<text class="s m" x="450" y="232" text-anchor="middle">100</text>
<text class="s m" x="52" y="214" text-anchor="end">1</text>
<text class="s m" x="52" y="129" text-anchor="end">10³</text>
<text class="s m" x="52" y="44" text-anchor="end">10⁶</text>
<path class="la" d="M60,153 L255,96 L450,40"/>
<path class="lo" d="M60,153 L255,125 L450,96"/>
<text class="s ac" x="100" y="80">agnostic: m ∝ 1/ε²</text>
<text class="s ok" x="100" y="175">realizable: m ∝ 1/ε</text>
<text class="s m" x="20" y="252">linear classifier in 100 dims: VC = 101, δ = 0.05</text>
</svg>
<figcaption>Both bounds are straight lines on log–log axes; the agnostic line has slope 2, the realizable one slope 1. Doubling accuracy in the agnostic case costs 4× the data.</figcaption>
</figure>

## The fundamental theorem of statistical learning

For binary classification with the 0–1 loss, these are all equivalent (Shalev-Shwartz and Ben-David, *Understanding Machine Learning*, Theorem 6.7):

- the class H has finite VC dimension;
- H is PAC learnable (realizable case);
- H is agnostic PAC learnable;
- uniform convergence holds over H;
- ERM is an agnostic PAC learner for H.

And the sample complexity is fixed by d = VC(H) up to constants:

| guarantee | samples |
|---|---|
| agnostic, error ≤ ε | m = Θ((d + ln(1/δ)) / ε²) |
| realizable, error ≤ ε | m = Θ((d + ln(1/δ)) / ε) |
| finite class H, |H| = N | m = Θ((ln N + ln(1/δ)) / ε²) |

The finite-class case is the same statement with ln N playing the role of d, since VC ≤ log₂ N.

### VC dimension: the zoo

| hypothesis class | VC dimension |
|---|---|
| thresholds on R (half-lines) | 1 |
| intervals on R | 2 |
| axis-aligned rectangles in R² | 4 |
| linear classifiers (affine hyperplanes) in R^d | d + 1 |
| sinusoids sin(θx) | ∞ |
| ReLU network, W weights, L layers | O(WL log W), Ω(WL log(W/L)) |

- Halfspaces: d+1 points in general position (affinely independent) can be shattered; no d+2 can, because Radon's theorem forces a linear dependence. So VC = d+1.
- Neural nets (Bartlett, Harvey, Liaw, Mehrabian 2019): the VC dimension grows roughly linearly in the weight count times depth, up to logs. At AlexNet scale (tens of millions of weights) the implied sample bound is astronomical, and no dataset comes close. This is why VC bounds are honest but useless for deep learning.

## Beyond VC: algorithm-dependent bounds

VC is worst-case over the class and ignores the data and the algorithm. Three refinements matter:

1. **Rademacher complexity.** R_m(H) = E_{S,σ} sup_h (1/m) Σ σ_i h(x_i): how well the class can fit pure noise on this sample. With probability 1 − δ, for all h: R(h) ≤ R̂(h) + 2R_m(H) + sqrt(ln(1/δ)/(2m)). For linear classifiers with ||w|| ≤ B and ||x|| ≤ Λ, R_m ≤ BΛ/√m, so a margin γ bound gives gap ≈ Λ/(γ√m). The bound is data-dependent and explains why SVMs work: the effective complexity is the margin, not d.
2. **PAC-Bayes** (McAllester 1999). For any prior P chosen before the data, with probability 1 − δ, every posterior Q over hypotheses satisfies risk(Q) ≤ empirical(Q) + sqrt((KL(Q||P) + ln(2√m/δ))/(2m)). The posterior may be chosen after seeing the data; the KL price is how far the data moved you. This is the main route to non-vacuous bounds for compressed networks.
3. **Algorithmic stability** (Bousquet and Elisseeff 2002). If replacing one example changes the output's loss by at most β (uniform stability), then E[gap] ≤ 2β, and a high-probability version adds a term that scales like sqrt(ln(1/δ)/m). Strongly convex regularized ERM is stable with β = O(1/(λm)). No hypothesis-class count appears; the algorithm is the object.

The trade is visible: VC bounds are tight for small classes but vacuous for deep nets; Rademacher and PAC-Bayes are tighter on real nets but need a prior, a norm, or a margin; stability is exact for convex problems but hard to prove for SGD.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A two by two grid: in a smooth world the CNN does well and a lookup table does badly; in an arbitrary world the lookup table does well and the CNN does badly. Averaged over all worlds both score one half.">
<text class="h" x="20" y="22">No free lunch: a prior buys one world</text>
<text class="s m" x="240" y="48" text-anchor="middle">smooth world</text>
<text class="s m" x="395" y="48" text-anchor="middle">arbitrary world</text>
<text class="s" x="140" y="89" text-anchor="end">CNN</text>
<text class="s" x="140" y="139" text-anchor="end">lookup</text>
<rect class="bxo" x="160" y="64" width="160" height="40" rx="6"/>
<text class="s" x="240" y="89" text-anchor="middle">good</text>
<rect class="bxw" x="330" y="64" width="130" height="40" rx="6"/>
<text class="s" x="395" y="89" text-anchor="middle">bad</text>
<rect class="bxw" x="160" y="114" width="160" height="40" rx="6"/>
<text class="s" x="240" y="139" text-anchor="middle">bad</text>
<rect class="bxo" x="330" y="114" width="130" height="40" rx="6"/>
<text class="s" x="395" y="139" text-anchor="middle">good</text>
<text class="s m" x="20" y="185">averaged over every possible world:</text>
<rect class="bx" x="20" y="195" width="200" height="18" rx="3"/>
<text class="s mono" x="120" y="209" text-anchor="middle">CNN: 1/2</text>
<rect class="bx" x="240" y="195" width="200" height="18" rx="3"/>
<text class="s mono" x="340" y="209" text-anchor="middle">lookup: 1/2</text>
</svg>
<figcaption>Each bias wins somewhere and loses elsewhere; the average over all problems is identical. The only question is whether your prior matches the world you care about.</figcaption>
</figure>

### Source 5: Mitchell (1980) The Need for Biases in Learning Generalizations
**URL:** https://www.cs.cmu.edu/~tom/pubs/NeedForBias_1980.pdf
- Definition: a bias is any basis for choosing one generalization over another, other than strict consistency with the training instances.
- Without a bias every consistent hypothesis is equally justified, so the learner has no reason to output one rather than another: generalization is not well-defined.
- Biases are not a defect to remove; they are what learning is. The interesting question is which biases are justifiable for a domain.
- Modern vocabulary: **restriction bias** (the hypothesis space itself: only linear models), **preference bias** (an ordering inside the space: simplest, largest margin), **representational bias** (the features and architecture: locality, equivariance).

### Source 6: Wolpert (1996), Wolpert and Macready (1997) No free lunch
**URL:** https://ieeexplore.ieee.org/document/585893
- Supervised NFL: averaged uniformly over all target functions f: X→Y, every learning algorithm has the same expected off-training-set error. For binary Y that average is exactly 1/2 at every unseen point.
- Proof idea: fix an unseen x. Under a uniform prior over f, f(x) is independent of the labels seen, so every prediction is a coin flip.
- Optimization NFL (1997): averaged over all cost functions, every algorithm has the same performance distribution after the same number of evaluations. "For any algorithm, any elevated performance over one class of problems is offset by performance over another class."
- What it does not say: it does not say all algorithms are equal on real problems. It says differences come entirely from the prior over problems. A learner matched to a domain can win; a universal one cannot.
- Corollary for practice: a benchmark comparison measures the match between an algorithm's bias and the benchmark distribution, not general intelligence.

### Source 7: Bellman (1961) Adaptive Control Processes
**URL:** https://www.jstor.org/stable/j.ctt183ph6v
- The phrase "curse of dimensionality" comes from dynamic programming: the number of states (grid points) grows exponentially with the number of variables, so computation explodes.
- The same wall appears in function approximation: a grid with n points per axis in d dimensions has n^d points.
- This is the default. Without structure, d features cost exponentially; every method that beats it is exploiting structure.

### Source 8: Beyer, Goldstein, Ramakrishnan, Shaft (1999) When is nearest neighbor meaningful?
**URL:** https://link.springer.com/chapter/10.1007/3-540-49257-7_15
- Under broad conditions (i.i.d. dimensions, bounded variance), (D_max − D_min)/D_min → 0 as d → ∞: the nearest and the farthest neighbor become indistinguishable.
- Empirically this already happens at 10–15 dimensions on real and synthetic data.
- Consequence: kNN and spatial indexes lose meaning unless the data has low intrinsic dimension or a metric adapted to it.
- Not a universal law: heavy-tailed or correlated dimensions can behave differently; the condition is on the distance distribution, not on d alone.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bar chart of the share of a ball's volume in its outer ten percent shell, for dimensions 1, 5, 10, 50, 100 and 500: 0.10, 0.41, 0.65, 0.99, about 1, about 1. The bars for 100 and 500 reach the top.">
<text class="h" x="20" y="22">Share of a ball's volume in the outer 10% shell</text>
<path class="ln" d="M50,200 H440"/>
<path class="ln" d="M50,200 V40"/>
<path class="ln" d="M50,40 H58"/>
<path class="ln" d="M50,120 H58"/>
<path class="ln" d="M50,200 H58"/>
<text class="s m" x="42" y="44" text-anchor="end">1</text>
<text class="s m" x="42" y="124" text-anchor="end">0.5</text>
<text class="s m" x="42" y="204" text-anchor="end">0</text>
<rect class="bxa" x="70" y="184" width="44" height="16"/>
<rect class="bxa" x="130" y="134" width="44" height="66"/>
<rect class="bxa" x="190" y="96" width="44" height="104"/>
<rect class="bxa" x="250" y="41" width="44" height="159"/>
<rect class="bxa" x="310" y="40" width="44" height="160"/>
<rect class="bxa" x="370" y="40" width="44" height="160"/>
<text class="s mono" x="92" y="196" text-anchor="middle">0.10</text>
<text class="s mono" x="152" y="196" text-anchor="middle">0.41</text>
<text class="s mono" x="212" y="196" text-anchor="middle">0.65</text>
<text class="s mono" x="272" y="196" text-anchor="middle">0.99</text>
<text class="s mono" x="332" y="196" text-anchor="middle">≈1</text>
<text class="s mono" x="392" y="196" text-anchor="middle">≈1</text>
<text class="s m" x="92" y="220" text-anchor="middle">1</text>
<text class="s m" x="152" y="220" text-anchor="middle">5</text>
<text class="s m" x="212" y="220" text-anchor="middle">10</text>
<text class="s m" x="272" y="220" text-anchor="middle">50</text>
<text class="s m" x="332" y="220" text-anchor="middle">100</text>
<text class="s m" x="392" y="220" text-anchor="middle">500</text>
<text class="s m" x="222" y="242" text-anchor="middle">dimension d</text>
</svg>
<figcaption>Once d is large, "inside" a ball is essentially empty: almost all volume is a thin skin near the surface, so covering space needs exponentially many points.</figcaption>
</figure>

### Source 9: Hughes (1968), Trunk (1979) The peaking phenomenon
- With a fixed sample, the expected classification error as a function of the number of features often first falls and then rises: more features help until the estimation error catches up.
- Trunk's clean example: if the class means are known, adding features is monotone good; if the means must be estimated from n samples, the error curve peaks.
- This is the practical face of the curse: d is free, n is not. Adding features adds information but also parameters to estimate.

### Source 10: Cayton (2005) Algorithms for manifold learning
**URL:** https://cseweb.ucsd.edu/~lcayton/resexam.pdf
- The manifold hypothesis: many data sets are only artificially high-dimensional. They are samples from a d-dimensional manifold embedded in a D-dimensional space, where d reflects a few underlying parameters.
- Manifold learning (Isomap, LLE, Laplacian eigenmaps, semidefinite embedding, ...) tries to recover those parameters, preserving neighborhoods or geodesic distances.
- The hypothesis is both generative (few degrees of freedom) and geometric (distances should be measured along the manifold, not through the ambient space).

### Source 11: Fefferman, Mitter, Narayanan (2016) Testing the manifold hypothesis
**URL:** https://oar.princeton.edu/bitstream/88435/pr1p471/1/1310.0425.pdf
- Formalizes the hypothesis and develops a statistical test for whether data are concentrated near a manifold.
- Learning-theoretic payoff: for a Lipschitz target on a d-dimensional manifold, the sample complexity is governed by d, not by the ambient D (up to constants and log factors). Without the manifold assumption, D rules.
- The improvement is not an artifact of one algorithm: lower bounds show that the intrinsic-dimension rate is the right one.
- Caveats: the manifold must be smooth enough and well sampled; the test can fail under noise or multi-scale structure.

### Source 12: Pope, Zhu, Abdelkader, Goldblum, Goldstein (2021) The intrinsic dimension of images
**URL:** https://arxiv.org/html/2104.08894v1
- Image intrinsic dimension is far below pixel count: estimates for ImageNet-like data are in the 26–43 range depending on the estimator and subset, against 150528 = 3·224·224 pixel dimensions.
- ID is not a fixed property of a dataset: augmentations and corruptions change it.
- Learning speed tracks ID: models trained on lower-ID data converge faster; ID predicts better than raw dimension.
- Caveat: ID estimators disagree, and recent work shows common estimators do not reliably recover the true ID of representations. Treat the number as a scale, not a constant.

### Source 13: Belkin, Hsu, Ma, Mandal (2019) Reconciling modern machine learning practice
**URL:** https://www.pnas.org/doi/full/10.1073/pnas.1903070116
- **Double descent**: test error falls, peaks near the interpolation threshold (where the model can just fit the training data), then falls again as the model grows.
- The classical U-curve describes only the first part. The second descent contradicts "more capacity = more overfitting".
- Seen for random features, decision trees, and two-layer nets; the peak tracks the sample size.
- Lesson: raw capacity is not the right coordinate. What matters is the geometry of the fitted function and the spectrum of the data.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Test error against model size: it falls, rises to a sharp peak at the interpolation threshold where the model can just fit the training data, then falls again in the overparameterized region.">
<text class="h" x="20" y="22">Double descent</text>
<path class="ln" d="M60,200 H450"/>
<path class="ln" d="M60,200 V40"/>
<text class="s m" x="450" y="222" text-anchor="end">model size →</text>
<text class="s m" x="20" y="52">test error</text>
<polyline class="la" points="70,110 90,130 115,148 145,160 175,166 200,167 220,160 235,140 245,105 250,55 255,100 265,128 285,142 315,150 355,155 400,157 440,158"/>
<path class="gr dash" d="M250,55 V200"/>
<text class="s m" x="250" y="220" text-anchor="middle">interpolation threshold</text>
<text class="s m" x="115" y="188">underfit</text>
<text class="s ac" x="300" y="112">overparameterized:</text>
<text class="s ac" x="300" y="130">error falls again</text>
</svg>
<figcaption>The classical U-curve ends at the peak. Past it, the model interpolates the data and test error still improves, so "bigger" is not the same as "overfit".</figcaption>
</figure>

### Source 14: Zhang, Bengio, Hardt, Recht, Vinyals (2017) Understanding deep learning requires rethinking generalization
**URL:** https://dl.acm.org/doi/10.1145/3446776
- State-of-the-art CNNs fit random labels and random pixels perfectly: training error is no guide to generalization.
- Explicit regularization (weight decay, dropout, data augmentation) does not explain the gap: the same nets fit noise with or without it.
- Finite-sample expressivity: a depth-2 net with about 2n + d parameters can fit n arbitrary samples.
- Conclusion: generalization is about the algorithm–data interaction (implicit bias, data structure), not just the size of the hypothesis class.

### Source 15: Bartlett, Long, Lugosi, Tsigler (2020) Benign overfitting in linear regression
**URL:** https://www.pnas.org/doi/10.1073/pnas.1907378117
- The minimum-norm interpolant can have near-optimal risk even though it fits the noise exactly: **benign overfitting**.
- Conditions are spectral: a few large covariance directions carry the signal, and the tail is spread over many tiny directions so the pseudo-inverse does not amplify the noise.
- With the wrong spectrum (a few large noise directions) interpolation is catastrophic.
- So "overparameterized = overfit" fails in both directions: interpolation is safe or deadly depending on geometry, not on parameter count.

### Source 16: Soudry, Hoffer, Nacson, Gunasekar, Srebro (2018) The implicit bias of gradient descent on separable data
**URL:** http://jmlr.org/papers/volume19/18-188/18-188.pdf
- On separable data with logistic loss and no regularization, gradient descent's direction converges to the hard-margin SVM solution.
- The norm grows like log t, and the margin converges only logarithmically: the loss looks converged long before the classifier is.
- The optimizer is itself a regularizer: it picks the "simplest" solution in its implicit geometry.
- The result extends to other monotone losses, multiclass settings, and some deep settings.

### Source 17: McAllester (1999) PAC-Bayesian model averaging; Bousquet and Elisseeff (2002) Stability and generalization
**URL (stability):** https://www.jmlr.org/papers/volume2/bousquet02a/bousquet02a.pdf
- PAC-Bayes: for any prior P fixed before the data, with probability 1 − δ, every posterior Q satisfies risk(Q) ≤ empirical(Q) + sqrt((KL(Q||P) + ln(2√m/δ))/(2m)).
- The bound is data-dependent: Q can be chosen after seeing the data, and the KL measures how far the data moved you from the prior.
- Stability: if replacing one example changes the output's loss by at most β, the expected gap is at most 2β. Regularized ERM is stable with β = O(1/(λm)).
- These are the two main ways around a vacuous VC bound: algorithm-dependent quantities instead of a worst-case class size.
- PAC-Bayes has produced non-vacuous (if loose) bounds for compressed deep nets; stability is tight for strongly convex problems and harder to establish for SGD.

### Source 18: Solomonoff (1964), Rissanen (1978), Blumer et al. (1987): the Occam thread
**URL (Solomonoff overview):** https://lup.lub.lu.se/luur/download?fileOId=3577215&func=downloadFile&recordOId=3577211
- Universal prior M(x) = Σ_{p: U(p) outputs x} 2^{−|p|}: shorter programs get exponentially more weight.
- For every computable source μ: KL(μ_{1:n} || M_{1:n}) ≤ K(μ) + O(log n). The mixture pays at most the description length of the truth.
- MDL (Rissanen): choose the model minimizing the total code length of the model plus the data.
- Occam's razor in learning is thus a theorem about mixture priors, not a law of nature: it holds because short descriptions cover many possibilities with little weight each.
- Domingos (1999) separates the two readings: "simplicity is a goal" and "simplicity is a means". Only the second is justified, and only under the prior that generates the data.
- It is incomputable in practice (K is not computable), so we use codes: regularization, architecture constraints, compression.

### Source 19: Inductive bias in modern architectures: CNN vs ViT, graph networks
**URLs:** https://iopscience.iop.org/article/10.1088/1742-5468/ac9830 (ConViT) · https://arxiv.org/html/1806.01203v1 (Battaglia et al.)
- CNN: locality and translation equivariance are built in by convolution and weight sharing. Sample-efficient on images, but the assumption may not match non-local structure.
- ViT: global attention has almost no spatial prior. It needs more data, but scales better when data is plentiful.
- ConViT: initialize attention to be convolutional, then let it learn to leave locality. The prior helps as a starting point, not as a cage.
- Graph networks: a relational inductive bias (entities, edges, message passing) for physics and structured domains.
- The pattern: architecture is a prior. More prior gives more sample efficiency and less ceiling flexibility.

### Source 20: The geometry that makes high dimensions livable
**URL (blessing):** https://royalsocietypublishing.org/rsta/article/376/2118/20170237/115529/Blessing-of-dimensionality-mathematical
- Concentration: a Lipschitz function of many independent variables is nearly constant. The ball's volume sits in a thin shell, and Gaussian norms are sqrt(d) ± O(1).
- Blessing of dimensionality: the same concentration can make problems easier. Random points in high dimension become linearly separable with overwhelming probability, distances stabilize, and anomaly detection simplifies.
- But concentration also destroys nearest-neighbor structure (Source 8). Whether it is a curse or a blessing depends on whether you need stable aggregates (good) or local geometry (bad).
- Intrinsic dimension resolves both: if data lie on a d-manifold, use d for the cost and D only for the embedding.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Left: a square holding a curved one-dimensional set with sample points on it, labelled ambient dimension 150528. Right: the same points laid out along a straight coordinate line, labelled intrinsic dimension 26 to 43.">
<defs><marker id="p121a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Manifold hypothesis: D pixels, d real directions</text>
<rect class="bx" x="20" y="40" width="200" height="150" rx="6"/>
<path class="la" d="M40,165 C 60,95 95,105 110,140 S 140,180 160,120 S 190,85 205,115"/>
<circle class="fa" cx="57" cy="127" r="3.5"/>
<circle class="fa" cx="77" cy="113" r="3.5"/>
<circle class="fa" cx="96" cy="119" r="3.5"/>
<circle class="fa" cx="121" cy="160" r="3.5"/>
<circle class="fa" cx="133" cy="166" r="3.5"/>
<circle class="fa" cx="146" cy="153" r="3.5"/>
<circle class="fa" cx="184" cy="84" r="3.5"/>
<circle class="fa" cx="195" cy="95" r="3.5"/>
<text class="s m" x="120" y="212" text-anchor="middle">ambient: D = 150528</text>
<path class="ln" d="M225,115 H262" marker-end="url(#p121a5)"/>
<text class="s" x="243" y="103" text-anchor="middle">learn</text>
<text class="s" x="243" y="133" text-anchor="middle">d axes</text>
<rect class="bx" x="270" y="40" width="190" height="150" rx="6"/>
<path class="ln" d="M290,115 H440"/>
<circle class="fo" cx="290" cy="115" r="3.5"/>
<circle class="fo" cx="311" cy="115" r="3.5"/>
<circle class="fo" cx="332" cy="115" r="3.5"/>
<circle class="fo" cx="353" cy="115" r="3.5"/>
<circle class="fo" cx="374" cy="115" r="3.5"/>
<circle class="fo" cx="395" cy="115" r="3.5"/>
<circle class="fo" cx="416" cy="115" r="3.5"/>
<circle class="fo" cx="437" cy="115" r="3.5"/>
<text class="s m" x="365" y="140" text-anchor="middle">d coordinates</text>
<text class="s m" x="365" y="212" text-anchor="middle">intrinsic: d ≈ 26–43</text>
</svg>
<figcaption>The same data, seen in the ambient space (left) and in its intrinsic coordinates (right). Learning cost follows d, not D.</figcaption>
</figure>

## The single fact

Generalization is a trade. You can promise low error only by restricting something, and every restriction is an assumption. VC restricts the class, PAC-Bayes restricts the prior, stability restricts the algorithm, the manifold hypothesis restricts the data. No free lunch says the restriction cannot be avoided; the craft is choosing the one that matches the world.

## Summary table: what buys what

| assumption | guarantee |
|---|---|
| H has VC dimension d | R ≤ R̂ + O(sqrt((d + ln(1/δ))/m)) |
| Q is close to a prior P | R(Q) ≤ R̂(Q) + O(sqrt((KL(Q‖P) + ln(1/δ))/m)) |
| algorithm is β-stable | gap ≤ 2β + O(sqrt(ln(1/δ)/m)) |
| data on a d-manifold | sample cost scales with (1/ε)^d |
| margins γ, norms Λ | gap ≈ Λ/(γ√m) |
| nothing | no uniform guarantee (no free lunch) |

## Open questions / what is still missing

- **A tight theory for deep nets.** The bounds that hold are loose; the ones that are tight apply to small classes. Double descent, benign overfitting and implicit bias describe pieces, not a unified explanation.
- **Compute-aware theory.** Sample complexity ignores time. Some classes are learnable with few samples and infeasible time, and some deep nets trade time for samples.
- **Distribution shift.** PAC assumes train and test come from the same D. Most deployed failures are shifts, and the theory there is much thinner.
- **Language and discrete structure.** The manifold story is clean for images and audio; tokens are discrete, and the right geometry is still being argued about.
- **Which bias is right?** No free lunch says you must choose; it does not say how to choose. Cross-validation and benchmarks are the empirical answer, and they are only as good as their coverage.

## Source list

1. L. G. Valiant (1984). A theory of the learnable. *Communications of the ACM* 27(11):1134–1142. https://dl.acm.org/doi/pdf/10.1145/1968.1972
2. V. N. Vapnik and A. Ya. Chervonenkis (1971). On the uniform convergence of relative frequencies of events to their probabilities. *Theory of Probability and Its Applications* 16(2):264–280. https://courses.physics.illinois.edu/ece544na/fa2014/vapnik71.pdf
3. A. Blumer, A. Ehrenfeucht, D. Haussler, M. Warmuth (1987). Occam's razor. *Information Processing Letters* 24(6):377–380. (1989) Learnability and the Vapnik–Chervonenkis dimension. *Journal of the ACM* 36(4):929–965.
4. A. Ehrenfeucht, D. Haussler, M. Kearns, L. Valiant (1989). A general lower bound on the number of examples needed for learning. *Information and Computation* 82(3):247–261. https://www.sciencedirect.com/science/article/pii/0890-5401(89)90002-3
5. T. M. Mitchell (1980). The need for biases in learning generalizations. Rutgers CS tech report CBM-TR-117. https://www.cs.cmu.edu/~tom/pubs/NeedForBias_1980.pdf
6. D. H. Wolpert (1996). The lack of a priori distinctions between learning algorithms. *Neural Computation* 8(7):1341–1390. D. H. Wolpert and W. G. Macready (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation* 1(1):67–82. https://ieeexplore.ieee.org/document/585893
7. R. Bellman (1961). *Adaptive Control Processes: A Guided Tour*. Princeton University Press. https://www.jstor.org/stable/j.ctt183ph6v
8. K. Beyer, J. Goldstein, R. Ramakrishnan, U. Shaft (1999). When is "nearest neighbor" meaningful? *ICDT*, 217–235. https://link.springer.com/chapter/10.1007/3-540-49257-7_15
9. G. F. Hughes (1968). On the mean accuracy of statistical pattern recognizers. *IEEE Transactions on Information Theory* 14(1):55–63. S. B. Trunk (1979). A problem of dimensionality: a simple example. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 1(3):306–307.
10. L. Cayton (2005). Algorithms for manifold learning. UCSD technical report CS2008-0923. https://cseweb.ucsd.edu/~lcayton/resexam.pdf
11. C. Fefferman, S. Mitter, H. Narayanan (2016). Testing the manifold hypothesis. *Journal of the American Mathematical Society* 29(4):983–1049. https://oar.princeton.edu/bitstream/88435/pr1p471/1/1310.0425.pdf
12. P. Pope, C. Zhu, A. Abdelkader, M. Goldblum, T. Goldstein (2021). The intrinsic dimension of images and its impact on learning. *ICLR*. https://arxiv.org/html/2104.08894v1
13. M. Belkin, D. Hsu, S. Ma, S. Mandal (2019). Reconciling modern machine-learning practice and the classical bias–variance trade-off. *PNAS* 116(32):15849–15854. https://www.pnas.org/doi/full/10.1073/pnas.1903070116
14. C. Zhang, S. Bengio, M. Hardt, B. Recht, O. Vinyals (2017). Understanding deep learning requires rethinking generalization. *ICLR*; *Communications of the ACM* 64(3):107–115 (2021). https://dl.acm.org/doi/10.1145/3446776
15. P. L. Bartlett, P. M. Long, G. Lugosi, A. Tsigler (2020). Benign overfitting in linear regression. *PNAS* 117(48):30063–30070. https://www.pnas.org/doi/10.1073/pnas.1907378117
16. P. L. Bartlett, N. Harvey, C. Liaw, A. Mehrabian (2019). Nearly-tight VC-dimension and pseudodimension bounds for piecewise linear neural networks. *JMLR* 20(63):1–17. https://www.jmlr.org/papers/volume20/17-612/17-612.pdf
17. D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, N. Srebro (2018). The implicit bias of gradient descent on separable data. *JMLR* 19(70):1–57. http://jmlr.org/papers/volume19/18-188/18-188.pdf
18. D. A. McAllester (1999). PAC-Bayesian model averaging. *COLT*, 164–170. O. Bousquet and A. Elisseeff (2002). Stability and generalization. *JMLR* 2:499–526. https://www.jmlr.org/papers/volume2/bousquet02a/bousquet02a.pdf
19. R. J. Solomonoff (1964). A formal theory of inductive inference. *Information and Control* 7(1–2):1–22, 224–254. J. Rissanen (1978). Modeling by shortest data description. *Automatica* 14(5):465–471. P. Domingos (1999). The role of Occam's razor in knowledge discovery. *Data Mining and Knowledge Discovery* 3:409–425. https://link.springer.com/article/10.1023/A:1009868929893
20. H. d'Ascoli, H. Touvron, M. Leavitt, A. Morcos, G. Biroli, L. Sagun (2021). ConViT: improving vision transformers with soft convolutional inductive biases. *J. Stat. Mech.* 114005. https://iopscience.iop.org/article/10.1088/1742-5468/ac9830 · P. W. Battaglia et al. (2018). Relational inductive biases, deep learning, and graph networks. https://arxiv.org/html/1806.01203v1
21. S. Shalev-Shwartz and S. Ben-David (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press. (Fundamental theorem, Theorem 6.7; sample complexity, Theorems 6.8 and 6.9.)
