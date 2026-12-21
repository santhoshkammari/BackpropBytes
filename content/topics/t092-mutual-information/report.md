# Mutual information: what do these variables share?

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Mutual information `I(X; Y)` is how much uncertainty about one variable is removed by observing the other. It is the KL divergence between the joint distribution and the product of the marginals, `I(X;Y) = D_KL(p(x,y) || p(x)p(y))`, so it is nonnegative and zero exactly when the two variables are independent. The entropy form `I(X;Y) = H(X) + H(Y) - H(X,Y) = H(Y) - H(Y|X)` makes it the overlap of two uncertainty circles; the chain rule makes it additive across variables; and the data processing inequality says no function of `X` can carry more information about `Y` than `X` already does. For a fair bit sent through a channel that flips it 10% of the time, `I = 1 - H_b(0.1) = 0.531` bits `= 0.368` nats, with `H(X) = H(Y) = 0.693`, `H(X|Y) = H(Y|X) = 0.325` and `H(X,Y) = 1.018` nats. For a `d`-dimensional Gaussian with per-coordinate correlation `ρ`, `I = -d/2 · log(1 - ρ²)`, which is 0.83 nats per coordinate at `ρ = 0.9`. Exact MI needs the true densities; every estimator from `k`-NN to neural critics trades bias against variance, and no distribution-free high-confidence lower bound from `N` samples can exceed `O(log N)`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two overlapping circles for the entropy of X and Y. The overlap is mutual information, 0.368 nats for a bit through a 10 percent flip channel. The left-only part is H of X given Y, 0.325, the right-only part is H of Y given X, 0.325, and both circles together are the joint entropy 1.018.">
<text class="s ac" x="150" y="30" text-anchor="middle">H(X) = 0.693</text><text class="s ac" x="330" y="30" text-anchor="middle">H(Y) = 0.693</text>
<circle class="bxa" cx="185" cy="130" r="88"/>
<circle class="bxa" cx="295" cy="130" r="88"/>
<path class="bxo" d="M240,61.3 A88,88 0 0,1 240,198.7 A88,88 0 0,1 240,61.3 Z"/>
<text class="s" x="132" y="126" text-anchor="middle">H(X|Y)</text><text class="s m" x="132" y="144" text-anchor="middle">0.325</text>
<text class="s ok" x="240" y="126" text-anchor="middle">I(X;Y)</text><text class="s m" x="240" y="144" text-anchor="middle">0.368</text>
<text class="s" x="348" y="126" text-anchor="middle">H(Y|X)</text><text class="s m" x="348" y="144" text-anchor="middle">0.325</text>
<path class="ln" d="M95,232 v8 h290 v-8"/>
<text class="s" x="240" y="262" text-anchor="middle">H(X,Y) = 1.018 nats</text>
<text class="s m" x="20" y="286">I = H(X) + H(Y) − H(X,Y) = 0.368</text>
</svg>
<figcaption>For a fair bit through a 10% flip channel, the circles overlap by 0.368 nats; the joint entropy is the whole shaded area.</figcaption>
</figure>

## Deep reads

### Source 1: Shannon (1948), Cover & Thomas (2006), Duchi's statistics notes, Dive into Deep Learning §25.6
**URL:** https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf · https://web.stanford.edu/class/stats311/lecture-notes.pdf · https://d2l.ai/chapter_mdl-information-theory/mdl-mutual-information.html
**Author:** Claude E. Shannon; Thomas Cover and Joy Thomas; John Duchi; Zhang, Lipton, Li and Smola

- Shannon's 1948 paper "A Mathematical Theory of Communication" founded the field: it defined the entropy of a source, the mutual information between input and output of a channel, and channel capacity as the maximum mutual information over input distributions.
- Duchi's notes define it directly as a KL divergence: `I(X;Y) := D_KL(P_XY || P_X × P_Y)`, and then derive `I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)`. The KL form is the one that makes nonnegativity and the independence condition immediate.
- The third identity follows from the chain rule `H(X,Y) = H(X) + H(Y|X)`: `I(X;Y) = H(X) + H(Y) - H(X,Y)`. For two variables the three forms are the same number, not three different measures.
- Mutual information is symmetric, `I(X;Y) = I(Y;X)`, because swapping `X` and `Y` leaves `p(x,y)/(p(x)p(y))` unchanged. It is bounded by `I(X;Y) ≤ min(H(X), H(Y))`, with `I(X;X) = H(X)`.
- It is invariant under invertible transformations: `I(f(X); g(Y)) = I(X;Y)` for bijections `f` and `g`. It is *not* invariant under arbitrary transformations, and it is not a metric (no triangle inequality). The variation of information `VI = H(X|Y) + H(Y|X)` is a metric built from it.
- The pointwise form `PMI(x,y) = log[p(x,y)/(p(x)p(y))]` is the per-event log ratio; mutual information is its expectation under the joint, `I = E[PMI]`. PMI can be negative for a single pair even though the average is nonnegative.
- Conditional mutual information `I(X;Y|Z) = H(X|Z) - H(X|Y,Z)` obeys the chain rule `I(X;Y,Z) = I(X;Z) + I(X;Y|Z)`. It is nonnegative for every `Z`, which is exactly what proves the data processing inequality.
- Fano's inequality ties MI back to prediction error: `H(X|Y) ≤ H_b(P_e) + P_e log(|X|-1)`. High MI with `Y` forces low error when guessing `X`, so MI is a lower-bound-style certificate for a classifier.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The chain rule as a flow: the joint entropy H of X and Y splits into H of X plus H of Y given X. Equivalently the mutual information is the uncertainty in Y before X is seen, H of Y, minus the uncertainty left after, H of Y given X. The diagram also shows that I is at most both H of X and H of Y.">
<defs><marker id="t092s1v1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="200" height="40" rx="5"/><text class="s" x="120" y="45" text-anchor="middle">H(X,Y) joint uncertainty</text>
<path class="ln" d="M220,40 H280" marker-end="url(#t092s1v1)"/>
<rect class="bxa" x="290" y="20" width="170" height="40" rx="5"/><text class="s" x="375" y="45" text-anchor="middle">H(X) + H(Y|X)</text>
<text class="s m" x="20" y="86">before seeing X, Y is uncertain by</text>
<rect class="bx" x="20" y="96" width="200" height="40" rx="5"/><text class="s" x="120" y="121" text-anchor="middle">H(Y)</text>
<text class="s m" x="240" y="121" text-anchor="middle">minus</text>
<rect class="bx" x="290" y="96" width="170" height="40" rx="5"/><text class="s" x="375" y="121" text-anchor="middle">H(Y|X) left after</text>
<path class="lo" d="M120,136 V160 H240 V180" marker-end="url(#t092s1v1)"/><path class="lo" d="M375,136 V160 H240 V180" marker-end="url(#t092s1v1)"/>
<rect class="bxo" x="140" y="182" width="200" height="42" rx="5"/><text class="s" x="240" y="208" text-anchor="middle">I(X;Y) = reduction</text>
<line class="gr" x1="20" y1="246" x2="460" y2="246"/>
<text class="s" x="20" y="272">ceiling 1: I(X;Y) ≤ H(X)</text>
<text class="s" x="20" y="292">ceiling 2: I(X;Y) ≤ H(Y)</text>
</svg>
<figcaption>Mutual information is the part of Y's uncertainty that reading X removes, and it can never exceed the uncertainty of either variable.</figcaption>
</figure>

### Source 2: Kraskov, Stögbauer & Grassberger (2004) and Dive into Deep Learning §25.7
**URL:** https://journals.aps.org/pre/abstract/10.1103/PhysRevE.69.066138 · https://d2l.ai/chapter_mdl-information-theory/mdl-mi-estimation.html
**Author:** Alexander Kraskov, Harald Stögbauer, Peter Grassberger

- The KSG estimator replaces fixed histogram bins with adaptive `k`-nearest-neighbor boxes. In the joint `(x,y)` space it uses the Chebyshev (max-norm) distance, so a ball is a square in 2-D and a hypercube in higher dimensions; the half-width `r_i` of the box around point `i` is set by its `k`-th neighbor.
- The trick is to reuse the *same* scale `r_i` in both marginal spaces: count `n_x` points with `|x - x_i| < r_i` and `n_y` points with `|y - y_i| < r_i`. The volume terms then cancel, leaving only digamma functions: `I_KSG = ψ(k) + ψ(N) - ⟨ψ(n_x + 1) + ψ(n_y + 1)⟩` (KSG's type-I variant; type II uses a slightly different count and formula).
- With `k = 1` it resolves structure down to the smallest scale in the sample; resolution is higher where points are dense. The bias comes mostly from nonuniform density inside the smallest resolved box and scales like `k/N` for `N` points.
- The estimator is constructed to vanish (up to fluctuations) when the variables are independent, for any marginals and dimension. `k = 4` is the value commonly recommended by the authors; the d2l experiments use `m = 5`.
- It breaks down in high dimension for a geometric reason: with `N = 2000` and `m = 5`, a box holds `m/N = 0.0025` of the points. If points were uniform in `2d` dimensions, that box would span `(m/N)^(1/(2d))` of each axis: 0.05 at `d = 1`, 0.47 at `d = 4`, 0.83 at `d = 16`. But the dependence lives in a thin band: at `ρ = 0.9`, each coordinate of `Y` given `X` has std 0.44, about 0.07 of the sample span. The box that is supposed to be "local" is wider than the whole signal.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A scatter of points in the joint X-Y plane. Around one point i, the distance to its k-th nearest neighbor sets a square box of half-width r. A vertical strip of the same half-width counts n-x points for the X marginal, a horizontal strip counts n-y for the Y marginal. The shared scale is what makes the volume terms cancel.">
<text class="h" x="20" y="22">KSG: one scale, three counts</text>
<line class="ln" x1="50" y1="250" x2="450" y2="250"/><line class="ln" x1="50" y1="250" x2="50" y2="50"/>
<text class="s m" x="450" y="272" text-anchor="end">x</text><text class="s m" x="34" y="56" text-anchor="end">y</text>
<rect class="bxa dash" x="180" y="70" width="140" height="180"/>
<rect class="bx dash" x="180" y="100" width="140" height="150"/>
<rect class="bx dash" x="100" y="160" width="300" height="90"/>
<circle class="fa" cx="250" cy="205" r="6"/><text class="s ac" x="250" y="228" text-anchor="middle">i</text>
<circle class="fm" cx="200" cy="130" r="4"/><circle class="fm" cx="310" cy="140" r="4"/><circle class="fm" cx="220" cy="235" r="4"/>
<circle class="fm" cx="120" cy="180" r="4"/><circle class="fm" cx="380" cy="225" r="4"/><circle class="fm" cx="330" cy="80" r="4"/>
<circle class="fm" cx="90" cy="90" r="4"/><circle class="fm" cx="410" cy="110" r="4"/>
<text class="s" x="320" y="90">box: k-th neighbor</text>
<text class="s" x="320" y="106">sets r</text>
<text class="s m" x="196" y="64">n_x counts in this strip</text>
<text class="s m" x="410" y="176" text-anchor="end">n_y counts in this strip</text>
<text class="s mono" x="20" y="290">I = ψ(k) + ψ(N) − ⟨ψ(n_x+1) + ψ(n_y+1)⟩</text>
</svg>
<figcaption>Reusing the k-th neighbor radius in both marginal spaces cancels the volume terms; only the digamma counts remain.</figcaption>
</figure>

### Source 3: Gao et al. (2015), McAllester & Stratos (2020), Song & Ermon (2020)
**URL:** http://proceedings.mlr.press/v38/gao15.pdf · https://proceedings.mlr.press/v108/mcallester20a.html · https://arxiv.org/abs/1910.06222
**Author:** Shuyang Gao, Greg Ver Steeg, Aram Galstyan; David McAllester, Karl Stratos; Jiaming Song, Stefano Ermon

- Gao, Ver Steeg and Galstyan show that `k`-NN estimators have a critical flaw: when the true MI is large (strong dependence), the neighbors in the joint space are dominated by the dependence and the marginal counts are badly estimated, so the estimator can be far below the truth even with many samples.
- McAllester and Stratos prove a distribution-free barrier: any high-confidence lower bound on MI estimated from `N` samples cannot be larger than `O(ln N)`. This is not a weakness of one estimator; it is a property of the problem. Contrastive bounds with a batch of `K` are one instance of it.
- Song and Ermon show that for standard variational estimators such as MINE, the variance can grow exponentially with the true MI. They also show estimators fail basic self-consistency checks: MI should not increase under a deterministic function (data processing) and should add under independent coordinates. Many estimators violate both in practice.
- The practical lesson: always report the estimator, the sample size, the batch size and the dimension together. A number without those is not an MI measurement.

### Source 4: Belghazi et al. (2018), MINE
**URL:** https://arxiv.org/abs/1801.04062 · https://proceedings.mlr.press/v80/belghazi18a.html
**Author:** Mohamed Ishmael Belghazi, Aristide Baratin, Sai Rajeswar, Sherjil Ozair, Yoshua Bengio, Aaron Courville, R Devon Hjelm

- MINE estimates MI by gradient descent over a neural network, using the Donsker–Varadhan dual representation of KL: `D_KL(P || Q) = sup_T E_P[T] - log(E_Q[e^T])`. Put `P = p(x,y)` and `Q = p(x)p(y)`, and the same supremum is `I(X;Y)`.
- The critic `T_θ : X × Y → R` is a "statistics network". The estimator is `I_θ = E_{p(x,y)}[T_θ] - log E_{p(x)p(y)}[e^{T_θ}]`, evaluated with joint samples and shuffled pairs from the product of marginals. It is a lower bound for any `θ`, and the bound is tight when `T_θ = log[p(x,y)/(p(x)p(y))] + c` (the PMI plus a constant).
- The optimal critic is not unique: adding a constant to `T` leaves the DV objective unchanged. This matters when comparing it with NWJ, which pins the constant by its `e^{-1}` normalization.
- The naive minibatch gradient is biased because the expectation of a ratio is not the ratio of expectations. MINE replaces the partition function in the denominator by an exponential moving average of past minibatches, which reduces that bias for small learning rates.
- The paper proves strong consistency under assumptions on the critic family and sample size, and applies MINE to adversarial generative models, inference in bidirectional models, and the information bottleneck.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="MINE training loop. Joint pairs (x,y) and shuffled pairs (x,y-prime) both go through the statistics network T-theta. The joint mean of T minus the log of the marginal mean of e to the T is the DV lower bound. An exponential moving average of the marginal term stabilizes the gradient, which updates the network.">
<defs><marker id="t092s4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t092s4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="190" height="48" rx="5"/><text class="s" x="115" y="40" text-anchor="middle">joint pairs (x,y)</text><text class="s m" x="115" y="58" text-anchor="middle">real samples</text>
<rect class="bx" x="270" y="20" width="190" height="48" rx="5"/><text class="s" x="365" y="40" text-anchor="middle">shuffled pairs (x,y′)</text><text class="s m" x="365" y="58" text-anchor="middle">product of marginals</text>
<path class="ln" d="M115,68 V104" marker-end="url(#t092s4a)"/><path class="ln" d="M365,68 V104" marker-end="url(#t092s4a)"/>
<rect class="bx" x="140" y="106" width="200" height="44" rx="5"/><text class="s" x="240" y="126" text-anchor="middle">statistics network T_θ</text><text class="s m" x="240" y="142" text-anchor="middle">x, y → one score</text>
<path class="ln" d="M240,150 V184" marker-end="url(#t092s4a)"/>
<rect class="bx" x="30" y="186" width="200" height="52" rx="5"/><text class="s" x="130" y="206" text-anchor="middle">mean over joint</text><text class="s mono m" x="130" y="226" text-anchor="middle">E_p[T_θ]</text>
<rect class="bx" x="250" y="186" width="200" height="52" rx="5"/><text class="s" x="350" y="206" text-anchor="middle">log mean over shuffled</text><text class="s mono m" x="350" y="226" text-anchor="middle">log E_{p×p}[e^T]</text>
<path class="la" d="M230,212 H248" marker-end="url(#t092s4b)"/><text class="s ac" x="240" y="204" text-anchor="middle">−</text>
<rect class="bxo" x="90" y="262" width="300" height="40" rx="5"/><text class="s" x="240" y="287" text-anchor="middle">lower bound I_θ ≤ I(X;Y)</text>
<path class="lo" d="M350,238 V260" marker-end="url(#t092s4a)"/>
<text class="s m" x="20" y="322">denominator kept as an EMA → smaller gradient bias</text>
</svg>
<figcaption>MINE turns the KL dual into a trainable lower bound: score joint and shuffled pairs, subtract the log partition function, and keep that denominator smooth.</figcaption>
</figure>

### Source 5: Poole et al. (2019), On Variational Bounds of Mutual Information
**URL:** https://arxiv.org/abs/1905.06922 · https://proceedings.mlr.press/v97/poole19a.html
**Author:** Ben Poole, Sherjil Ozair, Aäron van den Oord, Alexander A. Alemi, George Tucker

- The paper unifies the zoo of MI bounds in one framework: Barber–Agakov (BA), Donsker–Varadhan (DV/MINE), Nguyen–Wainwright–Jordan (NWJ) and InfoNCE are all lower bounds of the same KL, differing in the critic constraint.
- BA needs a normalized decoder `q(x|y)`: `I ≥ H(X) + E[log q(x|y)]`, tight iff `q(x|y) = p(x|y)`. It is the only bound here that needs `H(X)` and a normalized density.
- DV uses an unnormalized critic and is tight at `T = PMI + c`; NWJ is tight at `T = 1 + PMI` and replaces the log-partition by its tangent `e^{-1} E_Q[e^T]`, removing the log outside the expectation.
- InfoNCE is the multi-sample version: `I ≥ log K - L_NCE`, tight at a critic `f(x,y) = log p(y|x) + c(y)`. It never exceeds `log K`: a perfect classifier over `K` candidates has proved only that it can tell `K` candidates apart. With the exact critic the estimate is roughly `-log(e^{-I} + 1/K)`, so it is loose when `I` is large.
- The single-sample bounds (NWJ, DV) are unbiased with the optimal critic but high variance; InfoNCE is low variance but biased. The paper's `I_α` family interpolates between them with a parameter `α`.
- The paper also proves that MINE's "bias-corrected gradient" is the gradient of a different lower bound, which explains why it helps even though it is not a gradient correction of the original objective.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Four variational lower bounds stacked as a ladder. Barber-Agakov needs a normalized decoder. Donsker-Varadhan is the MINE bound with an unnormalized critic and high variance. NWJ pins the critic constant. InfoNCE uses K samples, has low variance, and is capped at log K.">
<defs><marker id="t092s5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one KL, four lower bounds</text>
<rect class="bx" x="20" y="36" width="440" height="56" rx="5"/>
<text class="s" x="34" y="58">Barber–Agakov</text><text class="s mono" x="34" y="78">I ≥ H(X) + E[log q(x|y)]</text><text class="s m" x="360" y="68">needs normalized q</text>
<rect class="bxa" x="20" y="104" width="440" height="56" rx="5"/>
<text class="s" x="34" y="126">Donsker–Varadhan = MINE</text><text class="s mono" x="34" y="146">I ≥ E_p[T] − log E_{p×p}[e^T]</text><text class="s m" x="360" y="136">any critic, high var</text>
<rect class="bx" x="20" y="172" width="440" height="56" rx="5"/>
<text class="s" x="34" y="194">NWJ</text><text class="s mono" x="34" y="214">I ≥ E_p[T] − e⁻¹ E_{p×p}[e^T]</text><text class="s m" x="360" y="204">tight at 1 + PMI</text>
<rect class="bxo" x="20" y="240" width="440" height="56" rx="5"/>
<text class="s" x="34" y="262">InfoNCE</text><text class="s mono" x="34" y="282">I ≥ log K − L_NCE</text><text class="s ok" x="360" y="272">low var, ≤ log K</text>
<path class="ln" d="M240,92 V102" marker-end="url(#t092s5a)"/><path class="ln" d="M240,160 V170" marker-end="url(#t092s5a)"/><path class="ln" d="M240,228 V238" marker-end="url(#t092s5a)"/>
<text class="s m" x="20" y="320">going down: more samples, lower variance, more bias</text>
</svg>
<figcaption>All four are lower bounds on the same KL; they differ in what the critic must be and in where they sit on the bias-variance line.</figcaption>
</figure>

### Source 6: van den Oord, Li & Vinyals (2018), Contrastive Predictive Coding
**URL:** https://arxiv.org/abs/1807.03748
**Author:** Aäron van den Oord, Yazhe Li, Oriol Vinyals

- CPC learns a representation by predicting future latent states with an autoregressive model, and trains it with InfoNCE: given an anchor `c_t`, the true future `x_{t+k}` and `N-1` negatives drawn from the proposal, the loss is the cross-entropy of picking the positive among `N` candidates.
- The optimal critic is proportional to the density ratio `p(x_{t+k}|c_t)/p(x_{t+k})`, independent of the number of negatives. So the model learns a ratio, not a full density.
- The paper states `I(x_{t+k}; c_t) ≥ log N - L_N`, tighter as `N` grows. The bound is also capped by `log N`, so more negatives raise the ceiling but never remove it.
- InfoNCE is NCE with the positive class included in the denominator. It is the same loss that appears in SimCLR, CLIP, MoCo and many other contrastive methods, where "views" replace future/past.

### Source 7: Williams & Beer (2010), McGill (1954), Watanabe (1960)
**URL:** https://arxiv.org/abs/1004.2515 · https://en.wikipedia.org/wiki/Interaction_information · https://en.wikipedia.org/wiki/Total_correlation
**Author:** Paul L. Williams, Randall D. Beer; William McGill; Satosi Watanabe

- The two-variable Venn picture does not generalize to three or more variables as a set of nonnegative atoms. Interaction information (McGill 1954) is the symmetric multivariate extension `I(X;Y;Z) = I(X;Y) - I(X;Y|Z)`, and it can be positive *or* negative. For XOR (`Y = X1 ⊕ X2`): `I(X1;Y) = 0` but `I(X1;Y|X2) = 1`, so the interaction is `−1` bit: pure synergy. When `X1 = X2 = Y`: `I(X1;Y) = 1` and `I(X1;Y|X2) = 0`, so it is `+1` bit: pure redundancy.
- Total correlation (Watanabe 1960), also called multi-information, is `C(X1..Xn) = Σ H(Xi) - H(X1..Xn) = D_KL(p(x1..xn) || ∏ p(xi))`. For two variables it is exactly `I(X;Y)`; for three it counts all the dependence beyond the marginals, not a signed interaction.
- Williams and Beer's partial information decomposition (PID) proposes the finer split `I(X1,X2;Y) = Red + Unq1 + Unq2 + Syn`, with a redundancy lattice over source sets. Their `I_min` redundancy is the average over outcomes of the minimum information any source provides about that outcome.
- The atoms are not unique: different redundancy measures (`I_min`, `I_MMI`, BROJA, and others) give different PIDs on the same distribution. There is no universal agreement, and no measure satisfies every desired axiom at once.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Two information decompositions of one target bit from two source bits. Left, XOR: the target is the XOR of the sources, each source alone gives zero, the pair gives one bit, so the whole bar is synergy. Right, copy: both sources equal the target, each source alone gives one bit, so the whole bar is redundancy.">
<text class="h" x="20" y="22">one bit from two sources, two ways</text>
<text class="s" x="20" y="52">XOR: Y = X1 ⊕ X2</text>
<rect class="bx" x="20" y="64" width="180" height="26"/><text class="s" x="110" y="82" text-anchor="middle">Unq1 = 0</text>
<rect class="bx" x="200" y="64" width="180" height="26"/><text class="s" x="290" y="82" text-anchor="middle">Unq2 = 0</text>
<rect class="bx" x="380" y="64" width="80" height="26"/><text class="s" x="420" y="82" text-anchor="middle">Red = 0</text>
<rect class="bxo" x="20" y="96" width="440" height="26"/><text class="s ok" x="240" y="114" text-anchor="middle">Syn = 1 bit</text>
<text class="s m" x="20" y="142">I(X1;Y) = 0 · I(X2;Y) = 0 · I(X1,X2;Y) = 1</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="s" x="20" y="188">copy: Y = X1 = X2</text>
<rect class="bx" x="20" y="200" width="120" height="26"/><text class="s" x="80" y="218" text-anchor="middle">Unq1 = 0</text>
<rect class="bx" x="140" y="200" width="120" height="26"/><text class="s" x="200" y="218" text-anchor="middle">Unq2 = 0</text>
<rect class="bxa" x="260" y="200" width="200" height="26"/><text class="s ac" x="360" y="218" text-anchor="middle">Red = 1 bit</text>
<rect class="bx" x="20" y="232" width="440" height="26"/><text class="s" x="240" y="250" text-anchor="middle">Syn = 0 bit</text>
<text class="s m" x="20" y="278">I(X1;Y) = 1 · I(X2;Y) = 1 · I(X1,X2;Y) = 1</text>
<text class="s m" x="20" y="310">pairwise MI does not say which part is shared: the PID does, given a redundancy measure.</text>
</svg>
<figcaption>The same total of one bit decomposes completely differently: XOR has all of it in synergy, copy has all of it in redundancy.</figcaption>
</figure>

### Source 8: Tishby, Pereira & Bialek (1999); Tishby & Zaslavsky (2015); Shwartz-Ziv & Tishby (2017); Alemi et al. (2017)
**URL:** https://arxiv.org/abs/1503.02406 · https://arxiv.org/abs/1703.00810 · https://arxiv.org/abs/1612.00410
**Author:** Naftali Tishby, Fernando Pereira, William Bialek; Naftali Tishby, Noga Zaslavsky; Ravid Shwartz-Ziv, Naftali Tishby; Alexander Alemi, Ian Fischer, Joshua Dillon, Kevin Murphy

- The information bottleneck (IB) asks for a representation `T` of input `X` that keeps as much as possible about target `Y`: minimize `I(X;T) - β I(T;Y)` over `p(t|x)`. The Markov chain `Y → X → T` makes `I(T;Y) ≤ I(X;Y)` by the data processing inequality: a representation cannot create information about the label that the input did not have.
- `β` is the exchange rate: high `β` buys prediction, low `β` buys compression. The IB curve is the set of optimal `(I(X;T), I(T;Y))` points; each `β` selects one.
- Tishby and Zaslavsky analyze deep networks as chains of such representations and derive finite-sample generalization bounds. Shwartz-Ziv and Tishby plot each layer on the information plane and report two phases during training: a fitting phase where `I(T;Y)` rises, then a compression phase where `I(X;T)` falls.
- The compression phase is debated. Networks with saturating activations such as tanh show it; ReLU networks often do not, and MI estimates in high dimension are themselves unreliable. What is not debated is the tradeoff: a representation that keeps everything is just the input, and one that keeps nothing cannot predict.
- Deep VIB makes IB trainable with a variational bound: `I(Z;Y)` is lower-bounded with a decoder `q(y|z)`, and `I(Z;X)` is upper-bounded by `KL(p(z|x) || r(z))` with a prior `r(z)` (often a standard Gaussian). The resulting loss is `E[log q(y|z)] - β KL(p(z|x) || r(z))`, which is the VAE-style ELBO with a predictive decoder.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="The information bottleneck plane: horizontal axis is memory of the input I of T and X, vertical axis is prediction I of T and Y. The feasible region lies below the ceiling I of X and Y. The optimal IB curve rises from the origin to the ceiling. A small beta sits at the compression end, a large beta at the prediction end.">
<defs><marker id="t092s8a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t092s8b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,250 H450" marker-end="url(#t092s8a)"/><path class="ln" d="M60,250 V40" marker-end="url(#t092s8a)"/>
<text class="s m" x="450" y="272" text-anchor="end">I(X;T) memory of input →</text>
<text class="s m" x="68" y="52">I(T;Y) prediction ↑</text>
<line class="gr dash" x1="60" y1="86" x2="420" y2="86"/><text class="s m" x="424" y="82" text-anchor="end">ceiling I(X;Y)</text>
<path class="lo" d="M60,250 C140,190 220,140 300,110 S390,90 420,86" marker-end="url(#t092s8b)"/>
<circle class="fa" cx="150" cy="186" r="5"/><text class="s ac" x="160" y="190">small β: compress</text>
<circle class="fo" cx="330" cy="102" r="5"/><text class="s ok" x="340" y="106">large β: predict</text>
<text class="s m" x="60" y="290">minimize I(X;T) − β I(T;Y): each β picks one point on the curve</text>
</svg>
<figcaption>A representation moves along the IB curve: it can trade memory of the input for prediction of the target, never going above the input's own information about the target.</figcaption>
</figure>

### Source 9: Hjelm et al. (2019), Tschannen et al. (2020), Wang & Isola (2020), Chen et al. (2020), Radford et al. (2021)
**URL:** https://arxiv.org/abs/1808.06670 · https://arxiv.org/abs/1907.13625 · https://arxiv.org/abs/2005.10242 · https://arxiv.org/abs/2002.05709 · https://arxiv.org/abs/2103.00020
**Author:** R Devon Hjelm et al.; Michael Tschannen et al.; Tongzhou Wang, Phillip Isola; Ting Chen et al.; Alec Radford et al.

- Deep InfoMax applies the InfoMax principle: maximize MI between the input and the encoder output, plus a local MI term between local features and the global representation. Structure matters: locality in the objective changes the representation. It uses a neural critic and a Jensen-Shannon-style bound rather than the exact MI.
- Tschannen et al. argue that the success of MI maximization cannot be attributed to MI alone. MI is invariant under invertible transformations, so it says nothing about how usable the representation is; the encoder, the critic family and the negative sampling do the real work. A good critic can make a bad representation look good on the MI objective.
- Wang and Isola identify two properties of the contrastive loss that correlate with downstream performance: alignment (positive pairs close) and uniformity (features spread on the hypersphere). They are a more operational account than "maximize MI".
- SimCLR: strong data augmentation, a nonlinear projection head between representation and loss, and large batches of negatives; the composition of augmentations matters more than the exact contrastive objective. CLIP: image-caption pairs from 400M web pairs, trained with a symmetric InfoNCE over the batch, so the image encoder learns to match its caption among many distractors.
- In every one of these methods the MI being maximized is between *views*, not between the representation and the label. Downstream label information is only indirectly encouraged, and the batch size sets the `log K` ceiling on what the objective can even measure.

## The single fact

Mutual information is the KL divergence between the joint and the product of marginals, `I(X;Y) = D_KL(p(x,y) || p(x)p(y))`; it is nonnegative, symmetric, zero exactly at independence, and invariant under invertible transformations, and every practical estimate of it trades bias for variance under a hard ceiling (`log K` for InfoNCE, `O(log N)` for any distribution-free high-confidence lower bound from `N` samples).

## Source list

1. Shannon, *A Mathematical Theory of Communication* (1948) — entropy, mutual information, channel capacity.
2. Cover & Thomas, *Elements of Information Theory* (2006) and Duchi's STATS 311 notes — definitions, identities, Fano.
3. Kraskov, Stögbauer & Grassberger, *Estimating mutual information* (2004) — the KSG `k`-NN estimator.
4. Gao, Ver Steeg & Galstyan, *Efficient estimation of mutual information for strongly dependent variables* (2015) — `k`-NN failure under strong dependence.
5. McAllester & Stratos, *Formal Limitations on the Measurement of Mutual Information* (2020) — the `O(log N)` barrier.
6. Song & Ermon, *Understanding the Limitations of Variational Mutual Information Estimators* (2020) — exponential variance, self-consistency failures.
7. Belghazi et al., *MINE: Mutual Information Neural Estimation* (2018) — the DV estimator, EMA gradients.
8. Poole et al., *On Variational Bounds of Mutual Information* (2019) — unified bounds, `I_α`, InfoNCE proof.
9. van den Oord, Li & Vinyals, *Representation Learning with Contrastive Predictive Coding* (2018) — InfoNCE.
10. Williams & Beer, *Nonnegative Decomposition of Multivariate Information* (2010); McGill (1954); Watanabe (1960) — interaction information, total correlation, PID.
11. Tishby, Pereira & Bialek (1999); Tishby & Zaslavsky (2015); Shwartz-Ziv & Tishby (2017); Alemi et al., *Deep Variational Information Bottleneck* (2017).
12. Hjelm et al., *Learning deep representations by mutual information estimation and maximization* (2019); Tschannen et al., *On Mutual Information Maximization for Representation Learning* (2020); Wang & Isola (2020); Chen et al., *SimCLR* (2020); Radford et al., *CLIP* (2021).
