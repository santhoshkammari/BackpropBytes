# 430 — Explainability & interpretability

**Part:** 11 Retrieval, Search & Generative Models > Trustworthy ML: Fairness, Privacy, Explainability
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

A model that predicts well but cannot say why is a machine that makes decisions you can only accept or reject. That is fine for a movie recommender and not fine for a loan, a diagnosis, or a sentence. This note is about the tools that try to open the box: what an explanation even is, why we want one, when the model is already understandable, when it is worth trading accuracy for that, and the four workhorses of feature-effect explanation (PDP, ICE, ALE) plus LIME, the local surrogate.

The honest version up front: none of these methods tells you the truth about the model. Each answers a narrow question under assumptions that are easy to forget. The skill is knowing which question you asked and which assumption you just bought.

## Explanation, defined

There is no single agreed definition, and that is not a small academic quibble: it changes what you are allowed to claim. The most useful starting point is human: Christoph Molnar quotes Biran and Cotton's definition, "Interpretability is the degree to which a human can understand the cause of a decision." That puts the human, not the algorithm, at the center. Kim, Khanna and Koyejo put it operationally: a method is interpretable if a user can correctly and efficiently predict the method's results. Doshi-Velez and Kim define interpretability as the ability to explain or present a model's behavior in understandable terms to a human, and they stress that the need for it comes from an incomplete problem formalization: the prediction is not the whole thing you wanted.

Two words float around this: *interpretability* and *explainability*. Many papers use them interchangeably. Molnar follows Roscher et al.: interpretability maps an abstract model concept into an understandable form, while explainability is the stronger term that adds context about audience and purpose. That distinction is worth keeping. A coefficient is interpretable. A sentence telling Priya which two facts caused her rejection, and what she can do about them, is explainable.

Zachary Lipton's *The Mythos of Model Interpretability* is the best cold shower. He separates two things people keep merging:

- **Transparency**: you can understand the mechanism. He splits it again into *simulatability* (a human can step through it), *decomposability* (each part has an intuitive meaning), and *algorithmic transparency* (you understand how it learns).
- **Post-hoc explanation**: the model is opaque, and a second method produces an approximate rationale.

Lipton's point is that "linear model = interpretable, deep net = not" is lazy. A linear model with a thousand correlated features is not something a human can hold. A small neural net can be more simulatable than a giant regression. Interpretability is a property of the model *plus the human plus the question*, not a checkbox on the architecture.

Tim Miller's survey adds the psychology. People do not want a complete causal account; they want:

- **contrastive** explanations ("why this instead of that?"),
- **selected** causes (one or two, not all),
- **social** explanations (shaped for the listener),
- focused on the **abnormal** cause (the surprising one).

Good machine explanations inherit these preferences. A complete feature-attribution dump is not a good explanation for a human even when it is perfectly faithful.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An explanation branches into local explanations of one prediction and global explanations of the whole model; each branches again into explanations from an inherently interpretable model or from a post-hoc method such as LIME, PDP or ALE.">
<defs><marker id="t430a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One word, many promises</text>
<rect class="bxa" x="175" y="36" width="130" height="36" rx="5"/>
<text x="240" y="59" text-anchor="middle">explanation</text>
<path class="la" d="M220,72 L130,100" marker-end="url(#t430a)"/>
<path class="la" d="M260,72 L350,100" marker-end="url(#t430a)"/>
<rect class="bx" x="40" y="104" width="180" height="44" rx="5"/>
<text x="130" y="123" text-anchor="middle">local</text>
<text class="s m" x="130" y="140" text-anchor="middle">why this prediction?</text>
<rect class="bx" x="260" y="104" width="180" height="44" rx="5"/>
<text x="350" y="123" text-anchor="middle">global</text>
<text class="s m" x="350" y="140" text-anchor="middle">how does the model behave?</text>
<path class="ln" d="M110,148 L70,172" marker-end="url(#t430a)"/>
<path class="ln" d="M150,148 L180,172" marker-end="url(#t430a)"/>
<path class="ln" d="M330,148 L300,172" marker-end="url(#t430a)"/>
<path class="ln" d="M370,148 L410,172" marker-end="url(#t430a)"/>
<rect class="bxo" x="20" y="176" width="100" height="36" rx="5"/>
<text class="s" x="70" y="198" text-anchor="middle">inherent</text>
<rect class="bxw" x="130" y="176" width="100" height="36" rx="5"/>
<text class="s" x="180" y="198" text-anchor="middle">post-hoc</text>
<rect class="bxo" x="250" y="176" width="100" height="36" rx="5"/>
<text class="s" x="300" y="198" text-anchor="middle">inherent</text>
<rect class="bxw" x="360" y="176" width="100" height="36" rx="5"/>
<text class="s" x="410" y="198" text-anchor="middle">post-hoc</text>
<text class="s m" x="70" y="236" text-anchor="middle">linear, tree</text>
<text class="s m" x="180" y="236" text-anchor="middle">LIME, SHAP,</text>
<text class="s m" x="180" y="252" text-anchor="middle">counterfactual</text>
<text class="s m" x="300" y="236" text-anchor="middle">EBM, small tree</text>
<text class="s m" x="410" y="236" text-anchor="middle">PDP, ALE,</text>
<text class="s m" x="410" y="252" text-anchor="middle">global surrogate</text>
<text class="s ok" x="240" y="284" text-anchor="middle">the same tool can land in more than one box</text>
</svg>
<figcaption>The same method can be local or global depending on what you read from it; the inherent versus post-hoc split is a separate question.</figcaption>
</figure>

## Why explainability matters

The reasons cluster into four groups, and it helps to name which one you are in before choosing a method.

**To trust and to use.** A prediction is often an input to an action, not the end. A radiologist will not act on a heatmap they cannot check against the image. A loan officer needs to know when the model is out of its depth. Explanations also support human learning: a model can teach the expert something about the data, which is one way interpretability pays for itself.

**To debug and to audit.** This is the most concrete use. Molnar's husky-versus-wolf story is the canonical example: the classifier looked accurate until an explanation showed it was keying on snow, not the animal. Interpretability is how you find the shortcut, the leakage, the feature that encodes a protected attribute. It is also how you check fairness and robustness claims instead of taking them on faith.

**To be legal and contestable.** Under GDPR Article 22 a person has safeguards around solely automated decisions with legal or similarly significant effects, including human intervention and the right to contest; Articles 15 and Recitals 63 and 71 supply the transparency language. The EU AI Act adds transparency duties for high-risk systems, and in the US the Equal Credit Opportunity Act has required specific reasons for adverse credit decisions for decades. A SHAP chart is not automatically a legal reason code. The gap between "we can attribute" and "we can justify to the person affected" is where most real deployments live.

**To do science.** When a model is the thing that learned from data, the model becomes a source of knowledge. Interpretability is how you extract it: which pixels, genes, words or interactions actually drive the outcome.

There are also cases where you should *not* want interpretability (Molnar lists them, following Doshi-Velez and Kim). If the stakes are low, an explanation is overhead. If the problem is well studied and the failure modes are known, you may not learn anything. And if the system can be gamed, an explanation can be an attack surface: an applicant told exactly which box to tick will tick it without becoming a better borrower. Explanations are not free, and they are not always good.

## Inherently interpretable models

The alternative to explaining a black box is to build a box you can see through. The classic members:

- **Linear and logistic regression.** Each coefficient is the change in the outcome (or log-odds) for a one-unit change, holding the rest fixed. That "holding the rest fixed" is the catch, and correlated features make coefficients unstable and easy to over-read.
- **Decision trees and rule lists.** Each path is a conjunction of conditions. A shallow tree is readable; a deep one is not, and a single split can encode a proxy for a protected attribute.
- **Generalized additive models (GAMs).** The prediction is a sum of per-feature functions, `g(E[Y]) = β0 + f1(x1) + ... + fp(xp)`. You can plot each `fj` and read the shape. The default has no interactions, which is both the point and the limitation.
- **GA2M and the Explainable Boosting Machine (EBM).** Add pairwise interaction terms to a GAM. Lou et al. introduced the pairwise version at KDD 2013, and Caruana et al. showed the healthcare payoff in 2015 with a pneumonia model that was competitive while still being intelligible. EBMs are trained with round-robin boosting and exposed in the InterpretML toolkit. In practice they are the strongest argument that "interpretable" does not have to mean "underfits".
- **Prototype and example-based models.** k-nearest neighbors explains itself as "these are the cases you resemble", for better and for worse.
- **Constrained models.** Monotonic constraints, sparsity penalties, and small interaction budgets are not a separate family; they are how you push any model toward interpretability.

Two warnings. First, inherent interpretability is a spectrum, not a binary: a GAM with one feature is a plot; a GAM with 500 features is 500 plots nobody reads. Second, a plausible-looking component can be doing something else. Attention is the standard example: Jain and Wallace showed that attention weights are frequently uncorrelated with gradient-based importance, and that different attention distributions can give the same prediction. Attention is a mechanism, not an explanation.

## The interpretability-accuracy tradeoff

The story everyone knows: simple models are interpretable but weak, complex models are accurate but opaque, so you pick a point on the curve. That story is true sometimes and oversold often.

Cynthia Rudin's *Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead* makes the case that the tradeoff is often an excuse. Her argument has several legs:

- For many tabular problems, interpretable models such as EBMs and well-built GAMs are close enough in accuracy that the "we need the black box" claim does not hold.
- Post-hoc explanations can be unfaithful, unstable, or manipulable, and a high-stakes decision should not rest on an approximation of an approximation.
- The **Rashomon set** undercuts the premise. For a given dataset there are usually many models with essentially equal accuracy. If the set contains an interpretable model, choosing the opaque one is not an accuracy decision; it is a habit. Rudin argues this is a reason to *require* interpretable models in high-stakes settings: when many good models exist, the burden shifts to showing why the black box is necessary.

That does not erase the tradeoff. On large image, speech, or language tasks, the accuracy gap can be real and large. The honest position is: measure the gap on your task before accepting it, and when it is real, decide explicitly what accuracy you are trading for what kind of understanding. For a movie ranking, take the accuracy. For a sentence, a loan, or a diagnosis, Rudin's position is that the default should flip.

There is a second tradeoff inside every post-hoc method: **fidelity versus comprehensibility**. An explanation that is perfectly faithful is the model itself. An explanation that is perfectly comprehensible is one sentence. Every real method sits between, and the compression is lossy. A surrogate tree with R² = 0.7 against the black box explains 70% of its variance and silently drops the rest. You are allowed to use it; you are not allowed to forget it.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Left: the familiar tradeoff curve, with an interpretable model at low accuracy and a black box at high accuracy. Right: the Rashomon picture, where many models sit in a top accuracy band and both a simple and a complex model are in it, so the black box is not needed for accuracy.">
<text class="h" x="20" y="22">The story vs the set of good models</text>
<rect class="bx" x="16" y="36" width="214" height="218" rx="5"/>
<text class="s" x="123" y="58" text-anchor="middle">the tradeoff story</text>
<line class="ln" x1="40" y1="80" x2="40" y2="230"/>
<line class="ln" x1="40" y1="230" x2="214" y2="230"/>
<path class="lw dash" d="M50,92 Q120,100 204,220"/>
<circle class="fo" cx="58" cy="96" r="5"/>
<text class="s" x="70" y="92">glass box</text>
<circle class="fw" cx="196" cy="212" r="5"/>
<text class="s" x="204" y="206" text-anchor="end">black box</text>
<text class="s m" x="46" y="246">interpretable →</text>
<text class="s m" x="0" y="0" transform="translate(22,155) rotate(-90)" text-anchor="middle">accuracy</text>
<rect class="bx" x="250" y="36" width="214" height="218" rx="5"/>
<text class="s" x="357" y="58" text-anchor="middle">what benchmarks show</text>
<line class="ln" x1="274" y1="80" x2="274" y2="230"/>
<line class="ln" x1="274" y1="230" x2="448" y2="230"/>
<rect class="bxo dash" x="280" y="84" width="162" height="38"/>
<text class="s ok" x="361" y="78" text-anchor="middle">Rashomon set</text>
<circle class="fo" cx="300" cy="103" r="5"/>
<circle class="fw" cx="410" cy="103" r="5"/>
<text class="s" x="300" y="140" text-anchor="middle">simple</text>
<text class="s" x="410" y="140" text-anchor="middle">complex</text>
<text class="s m" x="355" y="160" text-anchor="middle">same accuracy</text>
<circle class="fm" cx="292" cy="184" r="4"/>
<circle class="fm" cx="320" cy="206" r="4"/>
<circle class="fm" cx="344" cy="176" r="4"/>
<circle class="fm" cx="370" cy="214" r="4"/>
<circle class="fm" cx="398" cy="190" r="4"/>
<circle class="fm" cx="426" cy="218" r="4"/>
<text class="s m" x="360" y="246" text-anchor="middle">models →</text>
<text class="s m" x="0" y="0" transform="translate(256,155) rotate(-90)" text-anchor="middle">accuracy</text>
<text class="s wa" x="240" y="284" text-anchor="middle">if a simple model ties the black box, the accuracy excuse is gone</text>
<text class="s m" x="240" y="308" text-anchor="middle">Rudin: measure the gap before you trade understanding for accuracy</text>
</svg>
<figcaption>The familiar curve on the left hides the Rashomon reality on the right: many models tie at the top, and some of them are interpretable.</figcaption>
</figure>

## Partial dependence plots

Partial dependence (Friedman, 2001, in the gradient boosting paper) asks: if I force every instance to have value `v` for feature `j`, what is the average prediction? Formally, for a feature subset `S`,

`f_S(x_S) = E_{X_C}[ f(x_S, X_C) ]`

and in practice you average over the rows you have:

`f_S(x_S) ≈ (1/n) Σ_i f(x_S, x_C^(i))`

That is one loop over `n` rows for each grid point, so it is `O(n × grid)` predictions: cheap, model-agnostic, and easy to draw. For classification, plot the predicted probability of the class you care about. For categorical features, set every row to the category and average.

Read it as the **average marginal effect**. If the feature is independent of the others, it is exactly the average prediction when the feature takes that value. The curve shows linear, monotone, threshold, or U-shaped relationships, and it can be computed for two features at once (a heatmap) because that is as much as a human can look at.

The failure modes are all versions of one problem. The average is taken over the *marginal* distribution of the other features, so when features are correlated it evaluates combinations that never occur. The house example: at living area 30 m², it averages over houses with 10 rooms because the room distribution is taken as a whole, even though a 10-room house is never 30 m²; at 200 m² it may average over 1-room flats. The model was never trained there, and its extrapolation is noise. The same issue makes PDPs misleading for causal reading: the curve is causal for the *model* (you intervene on an input), not necessarily for the world (Zhao and Hastie make this distinction).

Two more limits: a PDP is an average, so it can be flat while every subgroup is strongly affected in opposite directions; and it hides the data distribution, so a dramatic-looking wiggle at the edge may be based on five points. Always draw the rug.

## Individual conditional expectation (ICE) plots

ICE (Goldstein, Kapelner, Bleich and Pitkin, 2015) fixes the averaging problem by not averaging. For each instance `i`, draw its own curve over the grid of feature `j`, holding that instance's other features fixed:

`ICE_i(v) = f(v, x_{-j}^(i))`

The PDP is literally the mean of the ICE curves. What you gain is **heterogeneity**: if the curves fan out, the feature's effect depends on the other features, which is an interaction. If they cross, a flat PDP can hide a strong effect that is positive for one half of the data and negative for the other. Color the curves by another feature and ICE becomes a cheap interaction detector.

Two refinements. **Centered ICE (c-ICE)** subtracts each curve's value at an anchor point, so all curves start at zero and you compare shapes rather than levels. **Derivative ICE (d-ICE)** plots the local slope; with no interaction every instance should have the same derivative, so spread in d-ICE is spread in interaction.

ICE has its own costs. Only one feature fits on the page. With thousands of instances the plot is a hairball, so you sample curves or add transparency. And it inherits the correlation problem: if `x_j` is correlated with the rest, a point on an ICE curve may be an impossible instance. ICE makes the PDP honest about heterogeneity; it does not fix the data geometry.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A fan of individual conditional expectation curves, some rising and some falling, with an almost flat partial dependence curve through the middle. The average hides that the feature helps one half of the instances and hurts the other.">
<text class="h" x="20" y="22">Same average, opposite stories</text>
<line class="ln" x1="50" y1="34" x2="50" y2="220"/>
<line class="ln" x1="50" y1="220" x2="460" y2="220"/>
<text class="s m" x="255" y="244" text-anchor="middle">feature value →</text>
<text class="s m" x="34" y="34" text-anchor="middle">pred</text>
<path class="gr" d="M60,190 C150,180 300,120 440,60"/>
<path class="gr" d="M60,90 C150,110 300,170 440,210"/>
<path class="gr" d="M60,150 C150,145 300,155 440,150"/>
<path class="gr" d="M60,170 C150,160 300,130 440,100"/>
<path class="gr" d="M60,120 C150,130 300,160 440,180"/>
<path class="la" d="M60,144 C150,145 300,146 440,145"/>
<text class="s m" x="452" y="52" text-anchor="end">one line = one instance (ICE)</text>
<text class="s ac" x="452" y="140" text-anchor="end">thick = average (PDP)</text>
<text class="s wa" x="452" y="200" text-anchor="end">curves cross: interaction</text>
<text class="s m" x="255" y="266" text-anchor="middle">the average says "no effect"; the lines disagree</text>
</svg>
<figcaption>ICE draws one curve per instance. Here the curves rise and fall in opposite directions, so their average is flat: the PDP would report no effect.</figcaption>
</figure>

## Accumulated local effects

ALE (Apley and Zhu, 2020) is the fix for the correlation problem. The idea in one sentence: instead of averaging predictions, average *changes* in prediction within small windows of the feature, then accumulate them.

For a grid of intervals over feature `j`, the uncentered effect in interval `k` is

`Δ_k = (1/n_k) Σ_{i in interval k} [ f(z_k, x_{-j}^(i)) − f(z_{k−1}, x_{-j}^(i)) ]`

and the ALE curve is the running sum of `Δ_k`, centered so its mean over the data is zero.

Why it works: inside an interval the other features stay at values that actually occur with that range of `x_j`, so no impossible instances are created. And because you take a difference, the contribution of the other features cancels: if `x2` is constant within the window, `f(x_j + δ, x2) − f(x_j, x2)` contains only `x_j`'s local effect. PDP averages predictions over the marginal distribution and extrapolates; the M-plot averages over the conditional distribution but mixes in correlated features (omitted-variable bias); ALE averages *local differences* over the conditional distribution and blocks both.

Cost: `O(n)` in the worst case (one interval per instance), so it is faster than PDP with a fine grid. The 2-D ALE surface shows only the second-order interaction, because the main effects are subtracted; that is a feature when you want pure interaction and a trap when you read it as a total effect.

Limits: the curve is only interpretable *locally*: you can compare neighboring intervals, but on a strongly correlated feature the accumulated jump across distant intervals is not a statement about changing the feature for one instance. The number of intervals is a smoothing choice (too many gives a shaky curve, too few hides structure). Categorical features have no natural order, so implementations invent one (often by similarity), and the order changes the plot. There is no ICE companion. And ALE still cannot make a strongly correlated pair interpretable one at a time; if two features always move together, only their joint effect is meaningful.

Rule of thumb from Molnar: if features are uncorrelated, use the simpler PDP (and ICE). If they are correlated and PDP and ALE agree, the PDP reading is fine. If they disagree, trust ALE.

<figure class="dg">
<svg viewBox="0 0 480 325" role="img" aria-label="Three estimated effect curves for the same feature when it is correlated with another: the partial dependence curve is steepest, the marginal plot is also steep, and the accumulated local effects curve is flatter and centered. The first two credit the feature with the correlated feature's effect; ALE uses local differences.">
<text class="h" x="20" y="22">x1 and x2 move together: who gets the credit?</text>
<line class="ln" x1="60" y1="40" x2="60" y2="230"/>
<line class="ln" x1="60" y1="230" x2="440" y2="230"/>
<text class="s m" x="34" y="44" text-anchor="middle">pred</text>
<text class="s m" x="250" y="252" text-anchor="middle">x1 →</text>
<path class="lw" d="M70,204 L420,74"/>
<path class="la dash" d="M70,214 L420,94"/>
<path class="lo" d="M70,170 L420,130"/>
<path class="lw" d="M70,270 H110"/>
<text class="s wa" x="118" y="274">PDP: force x1, average over all x2</text>
<path class="la dash" d="M70,290 H110"/>
<text class="s ac" x="118" y="294">M-plot: average only nearby x2</text>
<path class="lo" d="M70,310 H110"/>
<text class="s ok" x="118" y="314">ALE: average local differences</text>
</svg>
<figcaption>When x2 rises with x1, PDP and the marginal plot give x1 the credit for x2's effect; ALE only compares predictions inside each local window.</figcaption>
</figure>

## LIME: local surrogates

LIME (Local Interpretable Model-agnostic Explanations; Ribeiro, Singh and Guestrin, 2016) explains one prediction by fitting an interpretable model in its neighborhood. The objective is

`ξ(x) = argmin_{g in G} L(f, g, π_x) + Ω(g)`

where `f` is the black box, `g` is the interpretable surrogate (sparse linear model or small tree), `π_x` is a proximity kernel around the instance, `L` is a fidelity loss, and `Ω` is a complexity penalty.

The recipe:

1. Take the instance `x` you want to explain.
2. Generate perturbed versions of it. For text, delete words; for images, turn superpixels on or off; for tabular data, sample each feature from a normal fitted to the training column.
3. Get the black box's prediction for each perturbation.
4. Weight each perturbation by its distance to `x`.
5. Fit a sparse interpretable model to that weighted dataset.
6. Read the non-zero coefficients as the explanation.

The surrogate is only required to be faithful *locally*, and the local R² is a useful honesty check on each explanation. It works across modalities, which is why it became so popular, and it can use interpretable representations (words, superpixels) that differ from the model's internal features.

The problems are not small:

- **The neighborhood is arbitrary.** The kernel width decides what counts as local. In the Python implementation it is `0.75 * sqrt(n_features)`, a heuristic with no derivation; Molnar shows that changing it can flip the sign of an explanation. There is no principled way to choose it.
- **The sampling ignores feature correlation** (for tabular data), so it can query the black box on points that are impossible and learn from the answers.
- **The explanations are unstable.** Alvarez-Melis and Jaakkola showed that nearby instances can get very different explanations; resampling changes the surrogate. If the explanation changes when you change the random seed, it is not a fact about the model.
- **The method can be gamed.** Slack et al. showed that a deliberately biased classifier can be disguised from LIME and SHAP.
- **The complexity `K` is chosen by the user**, which is the fidelity-comprehensibility tradeoff again, in one dial.

LIME's family is worth knowing: **Anchors** (Ribeiro et al., 2018) look for a high-precision rule that "anchors" a prediction (if-then with coverage), **SHAP** (Lundberg and Lee, 2017) assigns additive Shapley-value attributions with a game-theoretic guarantee, **counterfactuals** (Wachter et al., 2018) answer "what would have to change?", and **global surrogates** fit an interpretable model to the whole black box (and report R²). They all answer different questions. Choosing among them is a question about the audience, not about which one is "best".

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The LIME pipeline: take one prediction, sample perturbed neighbors, weight them by distance, fit a sparse linear surrogate, and read off the top coefficients. Different kernel widths or samples give different explanations.">
<defs><marker id="t430d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LIME: explain one row with a local model</text>
<rect class="bxa" x="120" y="36" width="240" height="36" rx="5"/>
<text x="240" y="59" text-anchor="middle">black box f: one prediction</text>
<path class="ln" d="M240,72 V88" marker-end="url(#t430d)"/>
<rect class="bx" x="120" y="92" width="240" height="36" rx="5"/>
<text x="240" y="115" text-anchor="middle">sample neighbors x′</text>
<path class="ln" d="M240,128 V144" marker-end="url(#t430d)"/>
<rect class="bx" x="120" y="148" width="240" height="36" rx="5"/>
<text x="240" y="171" text-anchor="middle">weight by distance πx</text>
<path class="ln" d="M240,184 V200" marker-end="url(#t430d)"/>
<rect class="bx" x="120" y="204" width="240" height="36" rx="5"/>
<text x="240" y="227" text-anchor="middle">fit sparse surrogate g</text>
<path class="ln" d="M240,240 V256" marker-end="url(#t430d)"/>
<rect class="bxo" x="120" y="260" width="240" height="36" rx="5"/>
<text x="240" y="283" text-anchor="middle">read top-k coefficients</text>
<rect class="bxw" x="40" y="308" width="400" height="18" rx="4"/>
<text class="s wa" x="240" y="321" text-anchor="middle">new kernel or new sample → a different explanation</text>
</svg>
<figcaption>LIME fits a small model around one prediction. The neighborhood and the sampling are design choices, and the explanation inherits their uncertainty.</figcaption>
</figure>

## Evaluating explanations

An explanation is a claim, so it needs a check. Molnar and Robnik-Šikonja group the properties:

- **Fidelity**: does the explanation reproduce the black box's predictions? For a surrogate, R² on held-out points; for a local method, local R².
- **Stability**: do similar instances get similar explanations? LIME's sampling makes this measurable and often bad.
- **Consistency**: do two models that predict the same thing get the same explanation? Not always desirable: if the models are different, the Rashomon effect says explanations *should* differ.
- **Comprehensibility**: can the intended human use it? This is the one that no automatic metric captures.
- **Certainty, novelty, representativeness**: does the explanation say when the model is unsure, when the instance is far from the data, and how many instances it covers?

Doshi-Velez and Kim give three evaluation levels: **application-grounded** (domain experts on the real task), **human-grounded** (laypeople on simplified tasks), and **functionally grounded** (a proxy metric, used when the human experiments are known to transfer).

Two cautionary results are worth carrying. Adebayo et al. ran *sanity checks* on saliency maps and found that some methods are essentially independent of the model and the data: randomize the weights, and the explanation barely changes. Hooker et al. proposed ROAR (remove and retrain) and found that many popular interpretability methods perform no better than random feature importance once you account for the retraining effect. Both results are about deep-learning attribution more than PDP or ALE, but the lesson is general: a pretty explanation is not evidence, and every method class needs its own sanity check.

## What to actually do

A short working checklist, distilled from the sources:

1. Name the audience and the decision the explanation supports. A regulator, a developer, and the affected person need different artifacts.
2. Prefer an inherently interpretable model when the accuracy gap is small or unmeasured. Measure it before assuming the black box is necessary.
3. For a global feature effect: start with PDP plus ICE. If features are correlated, compute ALE and compare. Do not read a PDP across regions with no data.
4. For a local explanation: use LIME or SHAP as a hypothesis generator, check stability by resampling, and check local fidelity. Never present a single unstable attribution as the reason.
5. Keep fidelity and comprehensibility separate in the report: say what the explanation approximates and what it leaves out.
6. Remember that an explanation of a model is not an explanation of the world. PDP and ALE describe the model's function; only a causal design describes reality.

The one-line summary: interpretability is not a property you add at the end, it is a decision about who needs to understand what, and every method trades one kind of truth for another.

## Recall
1. How do the "transparency" and "post-hoc explanation" notions of interpretability differ, and why does Lipton call the linear-versus-deep distinction lazy?
2. Why is a PDP biased when features are correlated, and what does ALE do differently?
3. What does an ICE plot show that a PDP hides?
4. What is LIME optimizing, and why is its neighborhood choice a problem?
5. What is the Rashomon set, and how does it weaken the interpretability-accuracy tradeoff?

<details><summary>Answers</summary>

1. Transparency means the mechanism itself is understandable (simulatable, decomposable, algorithmically transparent); post-hoc explanation approximates an opaque model after the fact. Lipton argues interpretability depends on the human and the context: a huge linear model is not understandable, and a small neural net can be, so architecture alone does not settle it.
2. PDP forces a feature value and averages over the marginal distribution of the rest, creating unrealistic combinations when features are correlated. ALE averages prediction differences inside local intervals of the conditional distribution, then accumulates, so correlated features cancel instead of contaminating the curve.
3. Heterogeneity: one curve per instance reveals interactions and opposite-direction effects that can cancel in the PDP average.
4. LIME minimizes a weighted fidelity loss plus a complexity penalty to fit a sparse interpretable surrogate around one instance. The kernel width defines the neighborhood, is chosen by heuristic, and can change or flip the explanation.
5. The set of models with essentially equal accuracy. If an interpretable model is in it, an opaque model is not needed for accuracy, so the claimed tradeoff does not justify the black box.

</details>

## References
- Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* The Annals of Statistics 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Goldstein, A., Kapelner, A., Bleich, J., Pitkin, E. (2015). *Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation.* Journal of Computational and Graphical Statistics 24(1), 44–65. https://doi.org/10.1080/10618600.2014.907095 · arXiv:1309.6392
- Apley, D. W., Zhu, J. (2020). *Visualizing the Effects of Predictor Variables in Black Box Supervised Learning Models.* JRSS-B 82(4), 1059–1086. https://doi.org/10.1111/rssb.12377 · arXiv:1612.08468
- Ribeiro, M. T., Singh, S., Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD. arXiv:1602.04938
- Lundberg, S., Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS. arXiv:1705.07874
- Doshi-Velez, F., Kim, B. (2017). *Towards A Rigorous Science of Interpretable Machine Learning.* arXiv:1702.08608
- Lipton, Z. C. (2018). *The Mythos of Model Interpretability.* Communications of the ACM / ICML WHI. arXiv:1606.03490
- Rudin, C. (2019). *Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead.* Nature Machine Intelligence 1, 206–215. arXiv:1811.10154
- Miller, T. (2019). *Explanation in Artificial Intelligence: Insights from the Social Sciences.* Artificial Intelligence 267, 1–38. arXiv:1706.07269
- Molnar, C. (2022). *Interpretable Machine Learning.* https://christophm.github.io/interpretable-ml-book/
- Adebayo, J. et al. (2018). *Sanity Checks for Saliency Maps.* NeurIPS. arXiv:1810.03292
- Hooker, S., Erhan, D., Kindermans, P.-J., Kim, B. (2019). *A Benchmark for Interpretability Methods in Deep Neural Networks.* NeurIPS. arXiv:1806.10758
- Jain, S., Wallace, B. C. (2019). *Attention is not Explanation.* NAACL. arXiv:1902.10186
- Arrieta, A. B. et al. (2020). *Explainable Artificial Intelligence (XAI): Concepts, Taxonomies, Opportunities and Challenges toward Responsible AI.* Information Fusion. arXiv:1910.10045
- Lou, Y., Caruana, R., Gehrke, J., Hooker, G. (2013). *Accurate Intelligible Models with Pairwise Interactions.* KDD.
- Caruana, R. et al. (2015). *Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission.* KDD.
- Ribeiro, M. T., Singh, S., Guestrin, C. (2018). *Anchors: High-Precision Model-Agnostic Explanations.* AAAI.
- Wachter, S., Mittelstadt, B., Russell, C. (2018). *Counterfactual Explanations Without Opening the Black Box.* Harvard Journal of Law & Technology 31(2).

## Related on BackpropBytes
- [Explainability & Interpretability for Responsible AI](../notes/explainability-interpretability-for-responsible-ai.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
