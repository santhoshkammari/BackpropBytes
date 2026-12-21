# 088 (t088) — 03 Math › Probability › Limit theorems & concentration

**Part:** 03 Mathematical Foundations
**Section:** Probability: Axioms → Random Variables → Expectation → Limit Theorems
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Limit theorems are the bridge from "a random variable" to "a number you can trust".
- The **law of large numbers (LLN)** says the sample average converges to the mean.
- The **central limit theorem (CLT)** says the *error* of that average is approximately Gaussian, at rate 1/√n.
- **Concentration inequalities** turn both into finite-sample, high-probability statements: "with probability at least 1 − δ, the error is at most ε".

They are why an SGD gradient estimate is usable, why a test-set accuracy is a usable estimate of true accuracy, and why geometry in high dimensions is surprisingly well-behaved.
This note follows one ladder: modes of convergence → LLN → CLT (and its rate) → concentration (scalar, martingale, matrix) → what each buys in ML → where they fail.

---

## Deep reads

### Source 1: Law of Large Numbers notes (ECE 534, Illinois)
**URL:** https://courses.grainger.illinois.edu/ece534/fa2026/Notes2026/ECE534L9,10.pdf

- Proves the weak law from Markov's inequality and the strong law from the Borel–Cantelli lemma (a subsequence of perfect squares, then a sandwich for all n).
- Same second-moment computation gives a mean-square LLN for merely *uncorrelated* variables.
- Kolmogorov's proof of the SLLN under the minimal assumption `E|X| < ∞`.
- Three examples: Gaussian samples, the empirical CDF, and the Cauchy counterexample.
- **Cauchy:** `E|X| = ∞`; the sample mean has the *same* Cauchy distribution as one sample, for every n. No LLN, no CLT.
- [checked]

### Source 2: Seneta, "A Tricentenary history of the Law of Large Numbers" (Bernoulli 19(4), 2013)
**URL:** https://projecteuclid.org/journals/bernoulli/volume-19/issue-4/A-Tricentenary-history-of-the-Law-of-Large-Numbers/10.3150/12-BEJSP12.pdf

- The WLLN starts as **Jacob Bernoulli's theorem** (1713, *Ars Conjectandi*): the binomial frequency converges to p.
- De Moivre's theorem pushed the normal approximation of binomials; Uspensky and Khinchin gave the ultimate 1930s forms.
- Bernoulli's theorem has two faces: a limit theorem (n → ∞) and a *bound* for finite n. The finite-n face is the concentration inequality.
- [checked]

### Source 3: Le Cam, "The Central Limit Theorem Around 1935" (Statistical Science, 1986)
**URL:** https://projecteuclid.org/journals/statistical-science/volume-1/issue-1/The-Central-Limit-Theorem-Around-1935/10.1214/ss/1177013818.full

- History of the necessary-and-sufficient conditions for Gaussian approximation of sums.
- Contributions of Laplace, Poisson, Lindeberg (1922), Bernstein, Kolmogorov, Feller (1935), Lévy (1935); the chapter closed with Feller–Lévy and a result of Cramér (1936).
- [checked]

### Source 4: Berry–Esseen theorem (Wolfram MathWorld)
**URL:** https://mathworld.wolfram.com/Berry-EsseenTheorem.html

- Statement: for iid variables with mean 0, variance σ² and finite third absolute moment ρ = E|X|³,
  `sup_x |F_n(x) − Φ(x)| ≤ C · ρ / (σ³ √n)`.
- The rate is exactly 1/√n and no better rate is possible in general.
- The optimal constant: `C ≤ 0.4748` (Shevtsova 2011) and `C ≥ 0.4097` (Esseen 1956). Berry (1941) and Esseen (1942) each gave the theorem; the constants kept shrinking.
- [checked]

### Source 5: Sub-Gaussian random variables (Rigollet, MIT 18.997 chapter)
**URL:** https://ocw.mit.edu/courses/18-s997-high-dimensional-statistics-spring-2015/a69e2f53bb2eeb9464520f3027fc61e6_MIT18_S997S15_Chapter1.pdf

- `X` is sub-Gaussian with variance proxy σ² if `E[e^{sX}] ≤ e^{σ² s² / 2}` for all s.
- Equivalent up to constants to a Gaussian tail: `P(|X| ≥ t) ≤ 2 e^{−t²/(2σ²)}`.
- Sub-exponential: the MGF bound only for `|s| ≤ 1/λ`; tail `~ e^{−t/λ}`.
- If `X` is sub-Gaussian then `X² − E X²` is sub-exponential. That trick is what makes covariance estimation work.
- Bernstein's inequality for sums of sub-exponential variables follows from a Chernoff bound.
- [checked]

### Source 6: Tropp, "User-friendly tail bounds for sums of random matrices" (2011)
**URL:** https://tropp.caltech.edu/papers/Tro11-User-Friendly-preprint.pdf

- Noncommutative analogues of Azuma, Bennett, Bernstein, Chernoff, Hoeffding and McDiarmid.
- **Matrix Bernstein:** independent, zero-mean, self-adjoint `X_k` with `‖X_k‖ ≤ R` and `σ² = ‖Σ E X_k²‖`:
  `P(λ_max(Σ X_k) ≥ t) ≤ d · exp(−t²/2 / (σ² + R t/3))`.
- The dimension `d` enters only as a prefactor; the exponent has the same shape as the scalar case.
- [checked]

### Source 7: Concentration of measure notes (Yufei Zhao, MIT 18.226)
**URL:** https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec18-23.pdf

- **Azuma–Hoeffding:** for a martingale `Z_0..Z_n` with `|Z_i − Z_{i−1}| ≤ 1`,
  `P(|Z_n − Z_0| ≥ t) ≤ 2 e^{−t²/(2n)}`.
- Proof via the martingale-difference MGF and a Chernoff step.
- The vertex-exposure and edge-exposure martingales for a random graph's chromatic number are the standard example: reveal one vertex (or edge) at a time.
- [checked]

### Source 8: McDiarmid's inequality notes (Lalley, Chicago)
**URL:** http://galton.uchicago.edu/~lalley/Courses/383/Concentration.pdf

- **Bounded differences:** if `f` changes by at most `c_k` when coordinate k changes, then
  `P(|f(X) − E f(X)| ≥ α) ≤ 2 exp(−2α² / Σ c_k²)`.
- Proof: Doob martingale `Y_k = E[f | X_1..X_k]`, then Azuma.
- Hoeffding is the special case `f = Σ X_i` with `c_i = b_i − a_i`.
- [checked]

### Source 9: Hoeffding's inequality (Wolfram MathWorld)
**URL:** https://mathworld.wolfram.com/HoeffdingInequality.html

- For independent `a_i ≤ X_i ≤ b_i` and `S_n = Σ X_i`:
  `P(S_n − E S_n ≥ t) ≤ exp(−2t² / Σ (b_i − a_i)²)`, and the two-sided version gets a factor 2.
- For [0,1] variables and the mean: `P(|X̄ − μ| ≥ t) ≤ 2 e^{−2nt²}`.
- No variance assumption; boundedness alone buys exponential tails.
- [checked]

### Source 10: Bernstein's inequality (Mara Daniels, MIT notes)
**URL:** https://maradan.me/notes/Bernstein%20Inequality.html

- The `Ber(σ², a)` condition: `log E e^{λ(X−EX)} ≤ λ²σ²/2` for `0 ≤ λ ≤ 1/a`.
- Result: `P(X − E X > t) ≤ exp(−(t²/(2σ²)) ∧ (t/(2a)))` (the two regimes).
- Perspective: an *interpolation* between a sub-Gaussian bound (moderate t) and a sub-exponential bound (large t).
- Hoeffding only sees the range. Bernstein sees the variance, so it is much tighter when the variance is small.
- [checked]

### Source 11: Johnson–Lindenstrauss theorem (Yale pinewiki)
**URL:** http://cs.yale.edu/homes/aspnes/pinewiki/JohnsonLindenstraussTheorem.html

- `n` points in high dimension can be projected to `k = O(log n / ε²)` dimensions while preserving every pairwise distance within `1 ± ε`.
- Proof: for one vector, `‖Au‖²` concentrates around `‖u‖²` (a sum of k sub-exponential-ish terms), then a union bound over `C(n,2)` pairs.
- This is why random projection, and why embeddings can be low-dimensional.
- [checked]

### Source 12: Marchenko–Pastur law (physicskit docs)
**URL:** https://cpoli.github.io/physicskit/api/gallery/rmt/wishart/plot_marchenko_pastur_law.html

- For an `n × m` data matrix with aspect ratio `γ = n/m`, the empirical spectral density of `W/m = XX†/m` converges to the MP law on `[λ_−, λ_+] = [(1 − √γ)², (1 + √γ)²] · σ²`.
- Density `p(x) = √((λ_+ − x)(x − λ_−)) / (2π γ σ² x)`.
- Even for pure isotropic noise, sample covariance eigenvalues are spread out in high dimensions. This is the null model you compare real spectra against.
- [checked]

### Source 13: Delta method and MLE asymptotics (CMU 10-703 / 36-705 style notes)
**URL:** http://www.cs.cmu.edu/~psarkar/sds383c_16/lecture2_scribe.pdf

- Slutsky: if `X_n → X` in distribution and `Y_n → c` in probability, then `X_n + Y_n → X + c` and `X_n Y_n → cX`.
- **Delta method:** if `√n(θ̂ − θ) → N(0, σ²)` and `g'` exists and is nonzero,
  `√n(g(θ̂) − g(θ)) → N(0, σ² g'(θ)²)`.
- **MLE:** `√n(θ̂ − θ) → N(0, I(θ)^{−1})`, with I the Fisher information. Asymptotic normality plus invariance.
- This is the CLT applied to the score, plus Taylor expansion. Two limit theorems in one line.
- [checked]

### Source 14: Smith et al., "On the Generalization Benefit of Noise in SGD" (ICML 2020)
**URL:** https://proceedings.mlr.press/v119/smith20a/smith20a.pdf

- For `N ≫ B ≫ 1`, the CLT models the gradient noise as Gaussian with covariance inversely proportional to batch size:
  `ω_{i+1} − ω_i ≈ −ε (dC/dω + ν_i/√B)`, with `E[ν_i ν_jᵀ] = F(ω_i) δ_ij`.
- Temperature `T = ε/B`: learning rate and batch size trade off. Large batch at fixed ε = colder, less noise.
- Noise helps generalization, and the noise scale is a first-class hyperparameter.
- [checked]

### Source 15: Simsekli, Sagun, Gürbüzbalaban, "A Tail-Index Analysis of Stochastic Gradient Noise" (ICML 2019)
**URL:** https://proceedings.mlr.press/v97/simsekli19a.html

- The Gaussian assumption for gradient noise can fail in deep nets; the tail index is much heavier than Gaussian.
- Under the *generalized* CLT, the noise converges to a heavy-tailed α-stable random variable, so SGD is an SDE driven by a Lévy process, with jumps.
- Jumps let the process escape narrow minima to wider ones. A theoretical reason SGD prefers flat minima.
- This is the "when the CLT assumptions fail" case, in production.
- [checked]

### Source 16: Glivenko–Cantelli theorem (Gaenssler & Stute, Encyclopedia of Statistical Sciences)
**URL:** https://sites.stat.washington.edu/jaw/JAW-papers/NR/jaw-gaenssler.ess.83.pdf

- `F_n` the empirical CDF: for fixed x, `n F_n(x)` is Binomial(n, F(x)), so `E F_n = F`, `Var = F(1−F)/n`, and the WLLN + de Moivre–Laplace CLT apply pointwise.
- **Glivenko–Cantelli:** `sup_x |F_n(x) − F(x)| → 0` almost surely. Uniform convergence, not just pointwise.
- **DKW inequality:** `P(sup_x |F_n − F| ≥ ε) ≤ 2 e^{−2nε²}`. Massart (1990) proved the constant 2 is sharp.
- This is the cleanest "uniform law of large numbers" and the basis for calibration checks, KS tests and confidence bands.

### Source 17: Rademacher complexity notes (UBC CPSC 532D)
**URL:** https://www.cs.ubc.ca/~dsuth/532D/26w1/notes/5-rademacher.pdf

- `E sup_{h∈H} (L_D(h) − L_Z(h)) ≤ 2 R_m(H)` for [0,1] losses: the generalization gap is controlled by how well H can fit random signs.
- Then McDiarmid concentrates `sup_h (L_D − L_Z)` around its mean, because changing one sample changes it by at most 1/m.
- Result: with probability ≥ 1 − δ, for all h,
  `L_D(h) ≤ L_Z(h) + 2 R_m(H) + √(log(1/δ)/(2m))`.
- For linear classes `R_m` is `O(‖w‖ · max‖x‖ / √m)`. The 1/√m is the CLT rate showing up in learning theory.

### Source 18: Random matrix theory in deep learning (Physica A, 2022)
**URL:** https://www.sciencedirect.com/science/article/abs/pii/S0378437121009432

- Hessians of neural network losses at critical points show local spectral statistics matching the Gaussian Orthogonal Ensemble (GOE).
- Under strong simplifying assumptions (independent inputs and weights), Hessians at critical points are described by classical random matrix ensembles: GOE, Wishart.
- **Wigner semicircle** (Wigner 1955): for a symmetric matrix with iid entries of variance 1, the empirical spectrum converges to the semicircle on `[−2, 2]`.
- Practical read: bulk-plus-outliers. The bulk is universal (MP/semicircle); the interesting signal lives in the few eigenvalues outside it.

### Source 19: Concentration of measure: Lévy (Numdam survey)
**URL:** https://www.numdam.org/article/AST_1988__157-158__273_0.pdf

- The phenomenon was first noticed by P. Lévy on the family of Euclidean spheres `{S_n}`: a 1-Lipschitz function on a high-dimensional sphere is almost constant.
- Precursor: E. Borel (~1914), a geometric interpretation of the LLN: nearly all the volume of the sphere sits in a thin band around the equator.
- Milman (1971) turned it into the "spherical isoperimetric" proof behind Dvoretzky's theorem. Modern form: `P(|f − E f| ≥ t) ≤ 2 e^{−t²/(2L²)}` for 1-Lipschitz f on a Gaussian space.
- [checked]

### Source 20: Twelve proofs of the Markov inequality (Eremenko, Cambridge)
**URL:** https://www.damtp.cam.ac.uk/user/na/people/Alexei/papers/markov.pdf

- History: Chebyshev (1867) first studied Markov's inequality; A. Markov proved the polynomial derivative version in 1889.
- The probabilistic inequality `P(X ≥ a) ≤ E X / a` for `X ≥ 0` is the base of the whole ladder.
- Also Bienaymé (1853) → Chebyshev, the other half of "Chebyshev's inequality".
- [checked]

---

## Synthesis

### Modes of convergence

For random variables `X_n → X`:

| Mode | Meaning | Notation |
|---|---|---|
| Almost sure | `P(X_n → X) = 1` | `X_n → X` a.s. |
| In probability | `P(|X_n − X| ≥ ε) → 0` for each ε | `X_n → X` in prob. |
| In L^p | `E|X_n − X|^p → 0` | `X_n →_p X` |
| In distribution | `F_n(x) → F(x)` at continuity points | `X_n ⇒ X` |

Implications: a.s. ⇒ probability ⇒ distribution; L^p ⇒ probability ⇒ distribution (for p ≥ 1). The converses are all false in general, and each failure has a standard counterexample:
- probability but not a.s.: a 0/1 sequence on shrinking intervals that slides around the unit interval.
- distribution but not probability: `X_n = 1/n` with probability 1/2 and `−1/n` otherwise → 0 in distribution but not exactly.
- a.s. but not L¹: `X_n = n` on an event of probability 1/n → 0 a.s., but `E X_n = 1`.

The LLN asks for the first three modes (with X a constant), the CLT for the last (with a Gaussian limit).

### LLN

**Weak LLN (Khinchin, 1929):** if `X_1, X_2, …` are iid and `E|X_1| < ∞`, then `X̄_n → μ` in probability. With finite variance it is one line from Chebyshev:
`P(|X̄_n − μ| ≥ ε) ≤ σ²/(n ε²) → 0`.

**Strong LLN (Kolmogorov):** under the same condition, `X̄_n → μ` almost surely. Moreover, `E|X_1| < ∞` is *necessary*: if the sample mean converges a.s. to a finite limit, then the mean exists.

The nuance that matters:
- Finite variance is *not* needed for the LLN, only a finite mean.
- But without a mean (Cauchy, Pareto with α ≤ 1), the sample average does not settle at all. For the standard Cauchy, `X̄_n` is again standard Cauchy for every n. More samples do not help.
- In heavy-tailed cases with `E|X|^p < ∞` for some `p < 2`, the generalized CLT applies: the rescaled sum converges to an α-stable law, not a Gaussian, and the scaling is `n^{1/α}` instead of `√n`.

### CLT

**Lindeberg–Lévy:** iid `X_i` with mean μ and variance σ² ∈ (0, ∞):
`√n (X̄_n − μ)/σ ⇒ N(0, 1)`, equivalently `(S_n − nμ)/(σ√n) ⇒ N(0,1)`.

**Lindeberg–Feller:** for independent (not identically distributed) summands, the CLT holds iff the Lindeberg condition holds: for every ε > 0,
`Σ E[(X_k − μ_k)² 1{|X_k − μ_k| > ε s_n}] / s_n² → 0`, with `s_n² = Σ Var X_k`.
This is the "no single term dominates" condition. It fails exactly when one term is comparable to the total variance.

**Rate (Berry–Esseen):** with third absolute moment `ρ = E|X|³`,
`sup_x |F_n(x) − Φ(x)| ≤ C ρ/(σ³ √n)`, `C ∈ [0.4097, 0.4748]`.
So the normal approximation has error `O(1/√n)` in the worst case, and that is sharp. The constant depends on the skewness/kurtosis-like ratio `ρ/σ³`; a heavily skewed distribution needs a much larger n.

The `n ≥ 30` rule is a folklore, not a theorem. It comes from the Berry–Esseen bound being smallish for mildly skewed distributions at n = 30. For skewed or heavy-tailed data, 30 can be far too small; for symmetric bounded data, much less is fine.

**Delta method and MLE:** if `√n(θ̂ − θ) ⇒ N(0, σ²)`, then for smooth `g`, `√n(g(θ̂) − g(θ)) ⇒ N(0, σ² g'(θ)²)`. For an MLE, `√n(θ̂ − θ) ⇒ N(0, I(θ)^{−1})`, which is the CLT applied to the score function plus a Taylor expansion.

**Why the Gaussian is special:** if a sum of many small independent contributions is to have a limit law, and each contribution is negligible, the limit is necessarily Gaussian (Lévy–Khinchin). If contributions are *not* negligible, the limit can be α-stable. The Gaussian is the fixed point of "add and rescale by √n"; the α-stable laws are fixed points under `n^{1/α}`.

### Concentration

The ladder, each step assuming more and giving much more:

1. **Markov:** `X ≥ 0` → `P(X ≥ t) ≤ E X / t`. Decays like `1/t`.
2. **Chebyshev:** `P(|X − μ| ≥ t) ≤ σ²/t²`. Decays like `1/t²`. For the mean of n samples, `σ²/(n t²)`.
3. **Chernoff (MGF):** `P(X ≥ t) ≤ inf_{λ>0} e^{−λt} E e^{λX}`. Whatever the MGF is, optimize λ. Exponential decay if the MGF is finite in a neighborhood.
4. **Hoeffding:** bounded independent variables → `P(|S − ES| ≥ t) ≤ 2 exp(−2t²/Σ(b_i − a_i)²)`. Needs only bounds.
5. **Bernstein:** bounded/variance-aware → `P(|S| ≥ t) ≲ exp(−t²/(2v + 2Bt/3))`. Sub-Gaussian for moderate t, sub-exponential for large t. Wins over Hoeffding when `v ≪ B²`.
6. **Sub-Gaussian / sub-exponential:** the abstract currency. `ψ₂` and `ψ₁` Orlicz norms; sums of sub-Gaussians are sub-Gaussian with `σ² = Σσ_k²`; products and squares move you one class up.
7. **McDiarmid (bounded differences):** any `f` of independent coordinates with coordinate sensitivities `c_k` → `2 exp(−2t²/Σc_k²)`.
8. **Azuma–Hoeffding:** martingale differences bounded by `c_k` → `2 exp(−t²/(2Σc_k²))`. The right tool when the dependence is sequential (online learning, random graphs, adaptive sampling).
9. **Matrix Bernstein:** the same with self-adjoint matrices, `P(λ_max ≥ t) ≤ d exp(−t²/2/(σ² + Rt/3))`. The tool for covariance matrices, embeddings, and spectral norms.

Rule of thumb for what each assumption buys:
- mean only → `1/t`.
- mean + variance → `1/t²`.
- MGF in a neighborhood (or bounded) → `e^{−ct}` or `e^{−ct²}`.
- independence is what lets you add the variances or MGF exponents. Dependence is what breaks the ladder, and Martingales are the standard repair.

**The high-probability version beats the CLT for decisions.** The CLT gives the shape of the error but not a guaranteed bound. Concentration gives a `δ` and an `ε`: "with probability 1−δ, `|X̄ − μ| ≤ √(log(2/δ)/(2n))`" (Hoeffding). The `√log(1/δ)` factor is the price of a guaranteed statement.

### Where it shows up in ML

- **SGD noise.** Minibatch gradient = mean of b iid gradients + noise. CLT: noise ≈ Gaussian with covariance `Σ/b`; so the "temperature" is `ε/b`. Big batch → less noise → different implicit regularization. If gradients are heavy-tailed, the generalized CLT says α-stable noise instead, and SGD behaves like a jump process (flat-minima preference).
- **Generalization.** Empirical risk → true risk is a uniform LLN over the hypothesis class. Rademacher complexity + McDiarmid give `gap = O(√(complexity/m) + √(log(1/δ)/m))`. The 1/√m is the CLT rate.
- **Calibration and tests.** `sup_x |F_n − F|` is controlled by DKW; that is what makes reliability diagrams, KS tests and conformal prediction bands honest.
- **High-dimensional geometry.** Concentration of measure on the sphere: a 1-Lipschitz function is nearly constant in dimension d, with fluctuations `e^{−ct² d}`. That is why random projections work (JL), why Gaussian annuli have most of their mass near radius `√d`, and why distances concentrate.
- **Random matrices.** Wigner semicircle + Marchenko–Pastur are the null spectra. Neural Hessians show GOE statistics in the bulk; the outliers are the signal. Sample covariance in high dimension is *not* close to the population covariance; eigenvalue bias (`λ±`) is a fact, not a bug.
- **PAC-Bayes and concentration over priors:** the same MGF trick applied to a KL divergence instead of a sum.

### Where it fails

- **No mean:** Cauchy, Pareto α ≤ 1. LLN and CLT both fail; the sample mean is as noisy as one sample.
- **Heavy tails with finite mean but infinite variance:** LLN holds, CLT fails; the limit is α-stable and the rate `n^{1/α}` is slower than `√n`. This is exactly the Simsekli et al. gradient-noise finding.
- **Dependence:** a martingale is fine (Azuma), a general mixing process needs mixing coefficients. A deterministic sequence can have a perfect sample mean and no randomness.
- **Non-stationarity:** the LLN assumes one distribution. In continual learning or data drift, the "mean" is moving.
- **Small n and skew:** Berry–Esseen says the error scales with `ρ/σ³√n`; log-normal or exponential data at n=30 look nothing like a bell.
- **Concentration can be vacuous:** Hoeffding with range `(b−a)` is useless when the range is huge even though the variance is tiny. That is why Bernstein exists.
- **Union bounds blow up:** `m` hypotheses at confidence δ each need `log m` extra samples. Uniform convergence is `log` more expensive than pointwise.

### Gotchas

- CLT is about `√n(X̄ − μ)`, not `X̄`. `X̄ → μ` (LLN), and the *fluctuation* around μ shrinks like `1/√n` with a Gaussian shape.
- The LLN does not need a variance; the CLT does. Kolmogorov's SLLN needs only `E|X| < ∞`.
- "Converges in distribution" does not mean the random variables converge. Only the laws do.
- `E X_n → E X` is not implied by `X_n ⇒ X` unless uniform integrability is added.
- Hoeffding's 2 in the exponent `2nt²/(b−a)²` is the reason a confidence interval of width ε costs `n = O(log(1/δ)/ε²)` samples, independent of the dimension (for bounded losses).
- The `2` in the two-sided bounds is just the union bound over the two tails; it barely matters.

## Sources

- Seneta, E. (2013). *A Tricentenary history of the Law of Large Numbers.* Bernoulli 19(4), 1088–1121. https://projecteuclid.org/journals/bernoulli/volume-19/issue-4/A-Tricentenary-history-of-the-Law-of-Large-Numbers/10.3150/12-BEJSP12.pdf
- Le Cam, L. (1986). *The Central Limit Theorem Around 1935.* Statistical Science 1(1). https://projecteuclid.org/journals/statistical-science/volume-1/issue-1/The-Central-Limit-Theorem-Around-1935/10.1214/ss/1177013818.full
- ECE 534 notes, University of Illinois. *Laws of Large Numbers.* https://courses.grainger.illinois.edu/ece534/fa2026/Notes2026/ECE534L9,10.pdf
- MathWorld. *Berry–Esseen Theorem.* https://mathworld.wolfram.com/Berry-EsseenTheorem.html
- MathWorld. *Hoeffding Inequality.* https://mathworld.wolfram.com/HoeffdingInequality.html
- Rigollet, P. (2015). *18.997 High-Dimensional Statistics, Chapter 1: Sub-Gaussian Random Variables.* MIT OCW. https://ocw.mit.edu/courses/18-s997-high-dimensional-statistics-spring-2015/a69e2f53bb2eeb9464520f3027fc61e6_MIT18_S997S15_Chapter1.pdf
- Tropp, J. A. (2012). *User-friendly tail bounds for sums of random matrices.* Foundations of Computational Mathematics 12, 389–434. https://tropp.caltech.edu/papers/Tro11-User-Friendly-preprint.pdf
- Zhao, Y. (2022). *Concentration of Measure*, MIT 18.226 lecture notes. https://ocw.mit.edu/courses/18-226-probabilistic-methods-in-combinatorics-fall-2022/mit18_226_f22_lec18-23.pdf
- Lalley, S. *Concentration inequalities*, University of Chicago. http://galton.uchicago.edu/~lalley/Courses/383/Concentration.pdf
- Daniels, M. *Bernstein Inequality*, MIT notes. https://maradan.me/notes/Bernstein%20Inequality.html
- Aspnes, J. *Johnson-Lindenstrauss Theorem*, Yale. http://cs.yale.edu/homes/aspnes/pinewiki/JohnsonLindenstraussTheorem.html
- physicskit docs. *The Marchenko–Pastur Law.* https://cpoli.github.io/physicskit/api/gallery/rmt/wishart/plot_marchenko_pastur_law.html
- Sarkar, P. (2016). *Delta method and Fisher information*, CMU notes. http://www.cs.cmu.edu/~psarkar/sds383c_16/lecture2_scribe.pdf
- Smith, S. L., Kindermans, P.-J., Ying, C., Le, Q. V. (2020). *On the Generalization Benefit of Noise in Stochastic Gradient Descent.* ICML. https://proceedings.mlr.press/v119/smith20a/smith20a.pdf
- Simsekli, U., Sagun, L., Gürbüzbalaban, M. (2019). *A Tail-Index Analysis of Stochastic Gradient Noise in Deep Neural Networks.* ICML. https://proceedings.mlr.press/v97/simsekli19a.html
- Gaenssler, P., Stute, W. (1983). *Glivenko–Cantelli Theorems.* Encyclopedia of Statistical Sciences. https://sites.stat.washington.edu/jaw/JAW-papers/NR/jaw-gaenssler.ess.83.pdf
- Suth, D. (2026). *Rademacher Complexity*, UBC CPSC 532D notes. https://www.cs.ubc.ca/~dsuth/532D/26w1/notes/5-rademacher.pdf
- *Appearance of Random Matrix Theory in deep learning.* Physica A (2022). https://www.sciencedirect.com/science/article/abs/pii/S0378437121009432
- *The heritage of P. Lévy in geometrical functional analysis.* Astérisque 157–158 (1988). https://www.numdam.org/article/AST_1988__157-158__273_0.pdf
- Eremenko, A. *Twelve Proofs of the Markov Inequality.* https://www.damtp.cam.ac.uk/user/na/people/Alexei/papers/markov.pdf
- Vershynin, R. (2018). *High-Dimensional Probability.* Cambridge University Press.
- Wainwright, M. J. (2019). *High-Dimensional Statistics: A Non-Asymptotic Viewpoint.* Cambridge University Press.
- Boucheron, S., Lugosi, G., Massart, P. (2013). *Concentration Inequalities: A Nonasymptotic Theory of Independence.* Oxford University Press.
