# 154 — Bagging → random forest

**Part:** 04 Classical Machine Learning
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A decision tree is a low-bias, high-variance learner. Grow it deep and it can fit almost any training set; change a few labels and the splits near the root can change completely. Bagging and random forests are the first serious answer to that: build many trees and average them. They are also the cleanest place to see the two levers of an ensemble, because the whole method is one formula:

    Var(average of B trees) = ρσ² + (1 − ρ)σ² / B

Average more trees and the second term shrinks. That is bagging. Make the trees less alike and the first term shrinks. That is the random forest. Everything below is the details of those two moves, what they cost, and what the measurements actually show.

## The Problem with a Single Tree

A deep unpruned tree has low bias and high variance. For squared error at a point x, the expected error splits cleanly:

    E[(y − f̂(x))²] = σ²_noise + (f(x) − E f̂(x))² + Var(f̂(x))

The first term is irreducible. The second is bias, the third is variance. A fully grown tree pushes the bias term down and lets the variance term explode: it is fitting the particular sample, not the distribution.

Breiman's point in the bagging paper is that the size of the problem depends on the learner, not the data alone: "The vital element is the instability of the prediction method. If perturbing the learning set can cause significant changes in the predictor constructed, then bagging can improve accuracy." A tree is about as unstable as a common learner gets: one different point can flip a split, which flips everything below it.

For 0/1 loss the decomposition Breiman uses is not the squared-error one, but the conclusion is the same: the prediction error is the Bayes error plus a bias term plus a variance term, and aggregating many versions of an unstable classifier attacks the variance term directly.

A single tree is still worth having: fast, interpretable, no scaling, mixed feature types. The next two ideas only make sense because that tree is cheap enough to build a few hundred times.

## The Committee Idea

Take B models f̂_1, …, f̂_B and average them:

    f̂_avg(x) = (1/B) Σ_b f̂_b(x)

For squared error, the bias of the average is the average of the biases (the expectation is linear, so nothing gets worse there), and the variance of the average is at most the average variance (Jensen). So averaging is free on bias and strictly good on variance whenever the members differ.

If the B members have common variance σ² and pairwise correlation ρ, the variance of their average is exact:

    Var((1/B) Σ_b f̂_b) = (1/B²) [Bσ² + B(B−1)ρσ²]
                        = ρσ² + (1 − ρ)σ² / B

Two regimes matter. For small B the second term dominates and each new tree helps. For large B the second term vanishes and the variance stops at ρσ², the floor set by how alike the trees are. Adding trees cannot go below the floor; only decorrelating them can. This is the entire design logic of the random forest: it is bagging plus a mechanism that lowers ρ.

For classification, the classic argument is Condorcet's: if each of B independent classifiers is right with probability p > 1/2, the majority is right with probability going to 1 as B grows. Real trees are not independent, so the same caveat returns: correlation sets the ceiling. Averaging predicted probabilities instead of labels is also possible, and is usually the better move when the probabilities mean something.

<figure class="dg">
<svg viewBox="0 0 540 300" role="img" aria-label="Variance of the average of B members, in units of a single member's variance, for correlation 0.8, 0.5 and 0.2. All curves start at 1 for B equal to 1 and fall toward their floor rho. For 0.8 the curve flattens near 0.8 after about 20 members; for 0.2 it keeps falling fast.">
<text class="h" x="20" y="22">Variance of the average: ρσ² + (1−ρ)σ²/B</text>
<path class="ln" d="M70,250 H500"/>
<path class="ln" d="M70,250 V40"/>
<text class="s m" x="62" y="254" text-anchor="end">0</text>
<text class="s m" x="62" y="201.5" text-anchor="end">0.25</text>
<text class="s m" x="62" y="149" text-anchor="end">0.50</text>
<text class="s m" x="62" y="96.5" text-anchor="end">0.75</text>
<text class="s m" x="62" y="44" text-anchor="end">1.0</text>
<text class="s m" x="285" y="278" text-anchor="middle">number of members B</text>
<text class="s m" x="22" y="145" text-anchor="middle" transform="rotate(-90 22 145)">variance / σ²</text>
<path class="gr" d="M70,82.0 H500"/>
<path class="gr" d="M70,145.0 H500"/>
<path class="gr" d="M70,208.0 H500"/>
<path class="la" d="M70.0,40.0 L74.4,54.0 L78.8,61.0 L87.6,68.0 L96.3,71.5 L105.1,73.6 L113.9,75.0 L131.4,76.8 L149.0,77.8 L184.1,79.0 L236.7,79.9 L324.5,80.6 L500.0,81.2"/>
<path class="lo" d="M70.0,40.0 L74.4,75.0 L78.8,92.5 L87.6,110.0 L96.3,118.8 L105.1,124.0 L113.9,127.5 L131.4,131.9 L149.0,134.5 L184.1,137.5 L236.7,139.8 L324.5,141.5 L500.0,142.9"/>
<path class="lw" d="M70.0,40.0 L74.4,96.0 L78.8,124.0 L87.6,152.0 L96.3,166.0 L105.1,174.4 L113.9,180.0 L131.4,187.0 L149.0,191.2 L184.1,196.0 L236.7,199.6 L324.5,202.4 L500.0,204.6"/>
<text class="s ac" x="497" y="74" text-anchor="end">ρ = 0.8</text>
<text class="s ok" x="497" y="136" text-anchor="end">ρ = 0.5</text>
<text class="s wa" x="497" y="198" text-anchor="end">ρ = 0.2</text>
<text class="s m" x="20" y="294">By B = 50 the second term is at most 2% of σ²: the floor is what is left.</text>
</svg>
<figcaption>More members only remove the second term; the floor ρσ² is set by how correlated the trees are, which is why random forests attack correlation instead of just adding trees.</figcaption>
</figure>

## Bootstrap Sampling

The bootstrap treats the empirical distribution F̂ as a stand-in for the unknown F. A bootstrap sample Z* of size n is drawn from the training data uniformly with replacement:

    Z* = {z*_1, …, z*_n},   z*_i ~ Uniform{z_1, …, z_n}

Each original point z_j is drawn k_j times, where k_j ~ Binomial(n, 1/n). So E[k_j] = 1, and

    P(z_j not drawn) = (1 − 1/n)^n → e⁻¹ ≈ 0.368
    expected unique fraction = 1 − (1 − 1/n)^n → 1 − e⁻¹ ≈ 0.632

About a third of the rows are missing from every bootstrap sample, and about a third are duplicates (some rows appear two, three or more times). The sample has the same size as the original, but a different empirical distribution: it is a noisy copy.

Check it numerically: for n = 100, drawing 2000 bootstrap samples gave a unique fraction of **0.635 ± 0.032**, against the limit 1 − e⁻¹ = 0.632. The finite-n formula 1 − (1 − 1/100)^100 = 0.634 is inside one standard deviation.

The alternative is subsampling without replacement (m of n rows), which is what `max_samples` does in scikit-learn when `bootstrap=False`. Both create perturbed training sets; Breiman's bagging used the bootstrap, and the with-replacement version is what gives every row a fixed probability of being left out, which is what makes the out-of-bag estimate work.

<figure class="dg">
<svg viewBox="0 0 520 260" role="img" aria-label="One bootstrap draw of size 10, shown as counts under the 10 original items: counts 2, 0, 1, 3, 1, 0, 1, 1, 0, 1. They sum to 10 draws but only 7 items appear; 3 are absent.">
<text class="h" x="20" y="22">One bootstrap sample of n = 10</text>
<text class="s m" x="40" y="52">original items</text>
<rect class="bxa" x="40" y="64" width="40" height="30"/>
<text class="s mono" x="60" y="84" text-anchor="middle">1</text>
<rect class="bx dash" x="84" y="64" width="40" height="30"/>
<text class="s mono m" x="104" y="84" text-anchor="middle">2</text>
<rect class="bxa" x="128" y="64" width="40" height="30"/>
<text class="s mono" x="148" y="84" text-anchor="middle">3</text>
<rect class="bxa" x="172" y="64" width="40" height="30"/>
<text class="s mono" x="192" y="84" text-anchor="middle">4</text>
<rect class="bxa" x="216" y="64" width="40" height="30"/>
<text class="s mono" x="236" y="84" text-anchor="middle">5</text>
<rect class="bx dash" x="260" y="64" width="40" height="30"/>
<text class="s mono m" x="280" y="84" text-anchor="middle">6</text>
<rect class="bxa" x="304" y="64" width="40" height="30"/>
<text class="s mono" x="324" y="84" text-anchor="middle">7</text>
<rect class="bxa" x="348" y="64" width="40" height="30"/>
<text class="s mono" x="368" y="84" text-anchor="middle">8</text>
<rect class="bx dash" x="392" y="64" width="40" height="30"/>
<text class="s mono m" x="412" y="84" text-anchor="middle">9</text>
<rect class="bxa" x="436" y="64" width="40" height="30"/>
<text class="s mono" x="456" y="84" text-anchor="middle">10</text>
<text class="h" x="40" y="132">times drawn</text>
<text class="s mono" x="60" y="160" text-anchor="middle">2</text>
<text class="s mono wa" x="104" y="160" text-anchor="middle">0</text>
<text class="s mono" x="148" y="160" text-anchor="middle">1</text>
<text class="s mono" x="192" y="160" text-anchor="middle">3</text>
<text class="s mono" x="236" y="160" text-anchor="middle">1</text>
<text class="s mono wa" x="280" y="160" text-anchor="middle">0</text>
<text class="s mono" x="324" y="160" text-anchor="middle">1</text>
<text class="s mono" x="368" y="160" text-anchor="middle">1</text>
<text class="s mono wa" x="412" y="160" text-anchor="middle">0</text>
<text class="s mono" x="456" y="160" text-anchor="middle">1</text>
<text class="s" x="40" y="196">counts sum to 10, but only 7 items appear: 3 are left out.</text>
<text class="s" x="40" y="220">P(item absent) = (1 − 1/n)ⁿ → e⁻¹ ≈ 0.368</text>
<text class="s ok" x="40" y="244">measured, n = 100: 0.635 ± 0.032 unique</text>
</svg>
<figcaption>Resampling with replacement duplicates some rows and drops others; the dropped third is exactly the out-of-bag set.</figcaption>
</figure>

## Bagging

Bagging (bootstrap aggregating, Breiman 1996) is the committee idea with bootstrap samples as the source of diversity:

    for b = 1..B:
        Z*_b = bootstrap sample of the training set
        f̂*_b = fit the base learner on Z*_b
    f̂_bag(x) = average_b f̂*_b(x)          (regression)
             = plurality vote over b      (classification)

Everything is independent across b, so it is embarrassingly parallel, and it is not boosting: no member ever looks at another member's errors. It can only reduce variance. If the base learner is stable, bagging does nothing or slightly hurts, because the members are nearly identical and the perturbation only adds noise. Breiman showed the win is large for trees and can be negative for k-NN. The condition is instability, not "tree".

On real data the effect is large. Measured on Friedman1 regression (600 train rows, 2000 test rows, 300 trees, one fully grown tree as base):

| model | test MSE | mean pairwise tree correlation |
|---|---|---|
| single tree | 11.006 | — |
| bagging (all 10 features per split) | **4.591** | 0.687 |
| random forest, m = 3 | 5.002 | 0.513 |
| random forest, m = 1 | 8.996 | 0.236 |

And on a 3-class, 20-feature classification problem (1000 train, 2000 test, 300 trees): single tree accuracy 0.795, bagging 0.876. The single tree is not a weak model; it is an unstable one, and repetition is what fixes unstable.

How many trees? Breiman's 2001 paper proves the generalization error converges as B → ∞, so adding trees does not overfit in that limit. A later systematic study (JMLR 2017, "To Tune or Not to Tune the Number of Trees") points out that the test error can wobble and sometimes rise slightly with B, so "more is always better" is an empirical habit, not a theorem about finite samples. In practice: raise B until the OOB/validation curve is flat, typically a few hundred.

## Classification and Regression Votes

The aggregation should match the loss.

- **Squared error (regression):** the arithmetic mean. It is the minimizer of squared error, and the bias of the mean is the mean of the biases.
- **Absolute error:** the median. **Quantile loss:** the corresponding quantile. Averaging would be wrong under these losses.
- **Classification, hard vote:** each tree votes for one class, the most frequent class wins.
- **Classification, soft vote:** average the predicted class probabilities, then take the argmax.

Soft voting keeps confidence. A tree that says 0.95 for A contributes more than one that says 0.51. Hard voting throws that away and turns every tree into one equal vote. Soft voting is generally preferred when the base probabilities are meaningful, because the averaged probability vector is a better estimate of P(y | x) and it minimizes expected Brier/log loss. Two caveats: deep trees are badly calibrated (confident and wrong), and with balanced, easy problems the two often tie.

Measured, 3 classes, 300 trees: bagging hard vote 0.876, soft vote 0.876; RF m = 4 both 0.875; RF m = 1 both 0.814. A tie in every case. That is honest: the argmax of the average probability agreed with the majority of argmaxes on this test set. It is not a theorem, and on harder or imbalanced data soft voting usually pulls ahead.

Ties in a hard vote (possible with even B, or with 3+ classes) need a rule: class order, or fall back to the soft average. scikit-learn's `BaggingClassifier` predicts the class with the highest mean predicted probability when the base estimator has `predict_proba`, and falls back to plurality voting when it does not.

<figure class="dg">
<svg viewBox="0 0 520 320" role="img" aria-label="Five trees with probabilities. Trees 1 to 3 say A, trees 4 and 5 say B, so the hard vote is 3 to 2 for A. Averaging the probabilities gives A 0.46 and B 0.54, so the soft vote is B.">
<text class="h" x="20" y="22">Same five trees, two aggregations</text>
<rect class="bx" x="30" y="42" width="84" height="40" rx="4"/>
<text class="s mono" x="72" y="60" text-anchor="middle">t1: A .9</text>
<text class="s mono" x="72" y="76" text-anchor="middle">B .1</text>
<rect class="bx" x="124" y="42" width="84" height="40" rx="4"/>
<text class="s mono" x="166" y="60" text-anchor="middle">t2: A .8</text>
<text class="s mono" x="166" y="76" text-anchor="middle">B .2</text>
<rect class="bx" x="218" y="42" width="84" height="40" rx="4"/>
<text class="s mono" x="260" y="60" text-anchor="middle">t3: A .6</text>
<text class="s mono" x="260" y="76" text-anchor="middle">B .4</text>
<rect class="bx" x="312" y="42" width="84" height="40" rx="4"/>
<text class="s mono" x="354" y="60" text-anchor="middle">t4: A 0</text>
<text class="s mono" x="354" y="76" text-anchor="middle">B 1</text>
<rect class="bx" x="406" y="42" width="84" height="40" rx="4"/>
<text class="s mono" x="448" y="60" text-anchor="middle">t5: A 0</text>
<text class="s mono" x="448" y="76" text-anchor="middle">B 1</text>
<text class="h" x="30" y="126">Hard vote: count the winners</text>
<rect class="bxa" x="30" y="140" width="120" height="34" rx="4"/>
<text class="s mono" x="90" y="162" text-anchor="middle">A: 3 votes</text>
<rect class="bx" x="160" y="140" width="120" height="34" rx="4"/>
<text class="s mono" x="220" y="162" text-anchor="middle">B: 2 votes</text>
<text class="s ac" x="300" y="163">→ A wins</text>
<text class="h" x="30" y="212">Soft vote: average the probabilities</text>
<rect class="bx" x="30" y="226" width="120" height="34" rx="4"/>
<text class="s mono" x="90" y="248" text-anchor="middle">A: .46</text>
<rect class="bxo" x="160" y="226" width="120" height="34" rx="4"/>
<text class="s mono" x="220" y="248" text-anchor="middle">B: .54</text>
<text class="s ok" x="300" y="249">→ B wins</text>
<text class="s m" x="30" y="290">A = (0.9 + 0.8 + 0.6 + 0 + 0) / 5 = 0.46</text>
<text class="s m" x="30" y="310">B = (0.1 + 0.2 + 0.4 + 1 + 1) / 5 = 0.54</text>
</svg>
<figcaption>Hard vote counts trees; soft vote weights them by confidence. Here they disagree, and soft vote picks B.</figcaption>
</figure>

## Random Forest

Random forests (Breiman 2001) are bagging plus one change: at every split, only a random subset of m of the p features is considered. The full algorithm (ESL Algorithm 15.1):

    for b = 1..B:
        draw a bootstrap sample Z*_b
        grow a tree T_b on Z*_b, unpruned:
            at each node, pick m features at random from the p
            find the best split among those m
            split until the node is pure (classification) or has n_min rows
    aggregate the B trees

Why this helps is exactly the variance formula. Bagged trees all see every feature, so the strongest feature tends to win the root split in every tree; the trees then share their biggest structure and ρ stays high. Restricting each split to m features forces different trees to use different features, so their errors become less alike: ρ falls, and the floor ρσ² falls with it.

The cost is bias. A tree that can only choose among m features at a node may pick a worse split, so each tree is weaker. m is the dial between those forces:

- m = p: plain bagging, lowest bias, highest correlation.
- m = 1: every split uses one random feature, lowest correlation, weakest trees.
- Rules of thumb (ESL): m = √p for classification, m = p/3 for regression. Breiman tried 1 and log₂(p)+1 and found m = 1 surprisingly effective.

The measured run shows the trade-off in one table. On Friedman1 (10 features, 5 informative, only 600 training rows) lowering m dropped correlation 0.687 → 0.513 → 0.236 but raised MSE 4.591 → 5.002 → 8.996. The correlation went down exactly as advertised; the error went up because the trees got too weak for the small sample. On the classification problem m = 4 was a wash against bagging (0.875 vs 0.876). The default is a starting point, not a law: tune m on validation data.

**Out-of-bag score.** Each row is missing from about a third of the bootstrap samples. Predict row i with only the trees that never saw it, and you get a held-out prediction for every row without a separate split. Breiman's OOB paper shows this is close to leave-one-out cross-validation. It is free, it is already computed while training, and it is the right default way to pick B and m.

**Feature importance.** Mean decrease in impurity (MDI) is the default in scikit-learn and is biased toward continuous and high-cardinality features. Permutation importance on the OOB rows is better but still biased when features are correlated (Strobl et al. 2007). When importance drives a decision, use conditional permutation or drop-column importance, and check whether the correlated feature carries the same signal.

**A gotcha worth knowing.** In scikit-learn, `RandomForestClassifier` defaults to `max_features="sqrt"`, but `RandomForestRegressor` defaults to `max_features=1.0`, which means all features. The library's regression default is therefore bagging, not a random forest. Set `max_features` explicitly for regression.

**Theory.** Lin and Jeon (2006) show a forest behaves like an adaptive nearest-neighbor method. Scornet, Biau and Vert (2015) prove consistency for Breiman's algorithm on additive regression under specific assumptions. The math is real but narrow; practice rests more on the variance formula and a large pile of benchmarks.

## Random Feature Subsets

The mechanism is small but worth spelling out, because "random forest" is often used loosely.

At each node, draw m features without replacement from the p available, search for the best split only among them, split, then draw a fresh subset at each child. The subset is per node, not per tree: one tree can use feature 3 at the root and never again below. That is different from the random subspace method (Ho 1998), which gives each whole tree its own subspace, and from Amit and Geman's randomized search over features for shape recognition.

Extremely randomized trees (ExtraTrees, Geurts et al. 2006) push further: they also pick the split threshold at random (among the m features), which lowers variance more but raises bias. It is often faster, because no exhaustive threshold search is needed.

In scikit-learn the knob is `max_features` (int = count, float = fraction, "sqrt", "log2", None = all). `n_estimators` is B, `bootstrap`/`max_samples` control the resampling, `oob_score=True` turns on the OOB estimate, and `n_jobs` parallelizes. The forest is deterministic given `random_state`: the random feature draws come from the same generator, so a fixed seed reproduces the whole forest.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="A node with six features. Two are drawn at random, f2 and f5, and the best split among them is on f2. The children each draw a new pair: f1 and f6 on the left, f3 and f4 on the right.">
<text class="h" x="20" y="22">m = 2 of p = 6, drawn again at every node</text>
<rect class="bxa" x="190" y="40" width="140" height="40" rx="4"/>
<text class="s mono" x="260" y="65" text-anchor="middle">root</text>
<rect class="bx" x="40" y="112" width="34" height="26"/>
<text class="s mono m" x="57" y="130" text-anchor="middle">f1</text>
<rect class="bxa" x="78" y="112" width="34" height="26"/>
<text class="s mono" x="95" y="130" text-anchor="middle">f2</text>
<rect class="bx" x="116" y="112" width="34" height="26"/>
<text class="s mono m" x="133" y="130" text-anchor="middle">f3</text>
<rect class="bx" x="154" y="112" width="34" height="26"/>
<text class="s mono m" x="171" y="130" text-anchor="middle">f4</text>
<rect class="bxa" x="192" y="112" width="34" height="26"/>
<text class="s mono" x="209" y="130" text-anchor="middle">f5</text>
<rect class="bx" x="230" y="112" width="34" height="26"/>
<text class="s mono m" x="247" y="130" text-anchor="middle">f6</text>
<text class="s m" x="282" y="130">sampled: f2, f5</text>
<text class="s" x="282" y="150">best split among them: f2</text>
<path class="la" d="M240,80 V104 H95 V112"/>
<path class="la" d="M280,80 V104 H425 V112"/>
<rect class="bx" x="250" y="170" width="170" height="36" rx="4"/>
<text class="s mono" x="335" y="193" text-anchor="middle">left child</text>
<rect class="bx" x="250" y="228" width="170" height="36" rx="4"/>
<text class="s mono" x="335" y="251" text-anchor="middle">right child</text>
<path class="ln" d="M230,152 V188 H250"/>
<path class="ln" d="M290,152 V246 H250"/>
<text class="s ac" x="30" y="194">left draws f1, f6</text>
<text class="s ac" x="30" y="252">right draws f3, f4</text>
<text class="s m" x="30" y="286">each node: sample m, split, resample in the children</text>
</svg>
<figcaption>The feature subset is redrawn at every node, which is what makes trees differ deep in their structure, not only at the root.</figcaption>
</figure>

## Tree Disagreement

Correlation is the quantity that sets the variance floor, so it is worth measuring directly. For regression, take the B trees' predictions on test points, form the B×B correlation matrix, and average the off-diagonal entries. Measured on the Friedman1 test set:

| model | mean pairwise correlation ρ | ρσ² floor as a share of one tree's variance |
|---|---|---|
| bagging | 0.687 | 69% |
| RF m = 3 | 0.513 | 51% |
| RF m = 1 | 0.236 | 24% |

Read the second column carefully: it is ρ, not ρ times the tree's own σ² (which changes with m). It says that with bagging, even an infinite number of trees leaves about 69% of the single-tree variance; the forest can only get below that by making the trees less alike. The m = 1 row shows the trap: the lowest correlation and the worst error, because each tree is much weaker. Diversity is a means, not the goal.

For classification ESL gives the useful bound:

    PE ≤ ρ̄ (1 − s²) / s²

where s is the strength (how much better than random a tree is) and ρ̄ is the mean correlation. If s is close to 0, the bound is huge no matter how low ρ is: weak trees cannot be saved by disagreement. If s is high, lowering ρ tightens the guarantee. It is the same lesson as the variance formula, in classification form.

Practical ways to create disagreement: different bootstrap samples, different feature subsets per split, random thresholds (ExtraTrees), different tree depths, or different base algorithms entirely. Boosting creates it sequentially by focusing on mistakes, which is why it can also cut bias; bagging and forests create it in parallel and cut variance. The two are complementary, which is why the next topics in the curriculum are boosting and stacking.

## The Measured Run

All numbers above come from one script, run with Python 3.11, numpy 2.3.5, scipy 1.17.1, scikit-learn 1.8.0:

- **Bootstrap:** n = 100, 2000 draws of `rng.integers(0, n, n)`, unique fraction averaged.
- **Regression:** `make_friedman1(n_samples=2600, n_features=10, noise=1.0)`, 600 train / 2000 test, 300 estimators, `DecisionTreeRegressor` as the base, MSE on the test set. Friedman1 is 5 informative features out of 10, so it is also a test of what feature hiding does when half the features are noise.
- **Classification:** `make_classification(n_samples=3000, n_features=20, n_informative=6, n_classes=3, class_sep=1.0)`, 1000 train / 2000 test, 300 estimators, accuracy. Hard vote = argmax of per-class counts; soft vote = argmax of the averaged `predict_proba`.
- **Correlation:** mean of the off-diagonal entries of `np.corrcoef` over the trees' test predictions.

The core of it, in ten lines:

```python
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.tree import DecisionTreeRegressor

tree = DecisionTreeRegressor(random_state=0)
bag  = BaggingRegressor(tree, n_estimators=300, random_state=0).fit(Xtr, ytr)
rf   = RandomForestRegressor(n_estimators=300, max_features=3,
                             random_state=0).fit(Xtr, ytr)

# correlation of the trees' predictions
P = np.stack([t.predict(Xte) for t in rf.estimators_])
rho = np.corrcoef(P)[np.triu_indices(300, 1)].mean()
```

One honest reading of the regression row: on this small, low-dimensional problem bagging beat RF. That is not a contradiction of Breiman's result; it is the bias-variance trade-off showing up when n is small and half the features are informative. On wide, noisy data the correlation reduction usually pays for itself. The correct move is to tune m with OOB or validation data, not to trust a default.

## The Single Fact

Bagging averages unstable learners to cut variance; a random forest lowers the correlation between those learners by hiding features at each split. The variance of the average is ρσ² + (1 − ρ)σ²/B, so with enough trees only ρ matters, and every extra unit of decorrelation costs some tree strength.

## What is still missing

- **Boosting** (topic 155): sequential, error-focused, bias-reducing. It is the other half of the tree-ensemble story.
- **Stacking** (topic 156): learning the combination instead of averaging.
- **Theory:** consistency proofs exist only under strong conditions; the gap between theory and practice is still wide.
- **Calibration:** forest probabilities are under-confident in some regions and over-confident in others; isotonic or Platt calibration may be needed downstream.
- **Error estimates:** the .632 and .632+ bootstrap (Efron & Tibshirani 1997) are better than naive OOB in small samples.

## Next targets

- 155 Boosting lineage (AdaBoost → GBM → XGBoost → LightGBM → CatBoost → tabular FMs)
- 156 Stacking & ensembles in production
- Long read: `content/book/ch05/04-ensemble-methods.md`

## Sources

- Breiman, L. (1996). *Bagging Predictors.* Machine Learning 24, 123–140. https://link.springer.com/content/pdf/10.1007/BF00058655.pdf
- Breiman, L. (2001). *Random Forests.* Machine Learning 45, 5–32. https://link.springer.com/article/10.1023/A:1010933404324
- Breiman, L. *Out-of-bag estimation.* https://www.stat.berkeley.edu/~breiman/OOBestimation.pdf
- Breiman, L. *Bias, variance, and arcing classifiers.* https://www.stat.berkeley.edu/~breiman/arcall96.pdf
- Hastie, T., Tibshirani, R., Friedman, J. *The Elements of Statistical Learning*, ch. 15 (Random Forests). https://hastie.su.domains/ElemStatLearn/
- Dietterich, T. (2000). *An Experimental Comparison of Three Methods for Constructing Ensembles of Decision Trees.* Machine Learning 40, 139–157. https://link.springer.com/article/10.1023/A:1007607513941
- Ho, T. K. (1998). *The Random Subspace Method for Constructing Decision Forests.* IEEE TPAMI 20(8), 832–844.
- Amit, Y., Geman, D. (1997). *Shape Quantization and Recognition with Randomized Trees.* Neural Computation 9(7), 1545–1588.
- Geurts, P., Ernst, D., Wehenkel, L. (2006). *Extremely Randomized Trees.* Machine Learning 63, 3–42. https://link.springer.com/content/pdf/10.1007/s10994-006-6226-1.pdf
- Lin, Y., Jeon, Y. (2006). *Random Forests and Adaptive Nearest Neighbors.* JASA 101(474), 578–590. https://www.jstor.org/stable/27590719
- Scornet, E., Biau, G., Vert, J.-P. (2015). *Consistency of Random Forests.* Annals of Statistics 43(4), 1716–1741. https://projecteuclid.org/journals/annals-of-statistics/volume-43/issue-4/Consistency-of-random-forests/10.1214/15-AOS1321.full
- Strobl, C., Boulesteix, A.-L., Zeileis, A., Hothorn, T. (2007). *Bias in Random Forest Variable Importance Measures.* BMC Bioinformatics 8:25. https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-25
- Oshiro, T. et al. (2017). *To Tune or Not to Tune the Number of Trees in Random Forest.* JMLR 18. https://jmlr.org/papers/v18/17-269.html
- Efron, B., Tibshirani, R. (1997). *Improvements on Cross-Validation: The .632+ Bootstrap Method.* JASA 92(438). https://www.tandfonline.com/doi/abs/10.1080/01621459.1997.10474007
- scikit-learn. *Ensembles: Gradient boosting, random forests, bagging, voting, stacking.* https://scikit-learn.org/stable/modules/ensemble.html
- C3DS, UC San Francisco. *Bagging and Random Forests* (notes). https://ssc.ucsf.edu/c3ds/ml-random-forests.html
