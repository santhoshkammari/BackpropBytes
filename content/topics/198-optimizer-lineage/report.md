# 198 — Optimizer lineage: SGD → Momentum/Nesterov → AdaGrad/RMSprop → Adam → AdamW → Muon

**Part:** 05 Deep Learning > Optimization — Optimizers & Learning-Rate Schedules > Optimizer lineage
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read primary sources → cross-confirm → report

## The one-sentence version

Every optimizer in this lineage is SGD plus one or two additions: **memory** of past gradients (momentum), a **per-parameter scale** taken from the size of past gradients (AdaGrad, RMSprop), **both** (Adam), decay moved **outside** that scale (AdamW), or the whole matrix update **orthogonalized** (Muon).

The lineage is not a list of replacements. Each step fixes one specific failure of the previous step, and the failure is usually visible on a two-parameter quadratic before it is visible on a network.

## Historical context

| Year | Method | Paper / source | What it added |
|---:|---|---|---|
| 1951 | Stochastic approximation (SGD) | Robbins & Monro, *A Stochastic Approximation Method*, Ann. Math. Statist. 22(3):400–407 (https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-3/A-Stochastic-Approximation-Method/10.1214/aoms/1177729586.full) | step along a noisy gradient with a shrinking step size |
| 1964 | Heavy ball / momentum | Polyak, *Some methods of speeding up the convergence of iteration methods*, USSR Comput. Math. & Math. Phys. 4(5) (https://doi.org/10.1016/0041-5553(64)90137-5) | velocity = accumulating past gradients |
| 1983 | Accelerated gradient | Nesterov, *A method of solving a convex programming problem with convergence rate O(1/k²)*, Dokl. Akad. Nauk SSSR 269:543–547 (https://www.mathnet.ru/php/archive.phtml?jrnid=dan&option_lang=eng&paperid=46009&wshow=paper) | gradient at a look-ahead point, O(1/k²) |
| 2011 | AdaGrad | Duchi, Hazan & Singer, JMLR 12:2121–2159 (http://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf) | per-coordinate learning rate from Σg² |
| 2012 | RMSprop | Hinton, Coursera lecture 6e; Tieleman & Hinton, *Lecture 6.5* (https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf) | replace Σg² by an exponential moving average |
| 2014 | Adam | Kingma & Ba, arXiv:1412.6980, ICLR 2015 (https://arxiv.org/abs/1412.6980) | momentum + RMSprop + bias correction |
| 2018 | Shampoo | Gupta, Koren & Singer, ICML 2018 (https://arxiv.org/abs/1802.09568) | full-matrix preconditioning, Kronecker-factored |
| 2019 | AdamW | Loshchilov & Hutter, ICLR 2019 (https://arxiv.org/abs/1711.05101) | decoupled weight decay |
| 2024 | Muon | Jordan, *Muon: An optimizer for hidden layers* (https://kellerjordan.github.io/posts/muon/); Bernstein & Newhouse, *Modular Duality in Deep Learning* (https://arxiv.org/abs/2410.21265) | orthogonalize the momentum matrix |

The dates hide a useful pattern: the 1960s–1980s produced the **theory of acceleration**, the 2010s produced the **adaptive scaling** that made deep networks trainable without hand-tuned per-layer rates, and the 2020s are producing **geometry-aware** updates (Shampoo, Muon) that treat a weight matrix as a matrix rather than as a bag of independent numbers.

## The pattern: memory + geometry

Write a first-order update as

```
θ ← θ − η · d
```

Two independent questions decide `d`:

1. **Memory** — is `d` only today's gradient `g`, or an average of recent gradients?
2. **Geometry** — is the step measured in the same units for every coordinate (plain ℓ₂), coordinate-wise (diagonal), or as a matrix (spectral)?

| Optimizer | Memory | Geometry |
|---|---|---|
| SGD | none | ℓ₂ ball |
| Momentum / Nesterov | EMA of `g` | ℓ₂ ball with inertia |
| AdaGrad | full sum of `g²` | diagonal, growing |
| RMSprop | EMA of `g²` | diagonal, moving |
| Adam | EMA of `g` and `g²` | diagonal, moving, bias-corrected |
| AdamW | same as Adam | same, but decay outside the step |
| Shampoo | `GGᵀ` and `GᵀG` | full matrix, Kronecker |
| Muon | EMA of `G` | spectral (matrix) |

Every entry in the table is a different answer to "what does the update remember, and in what norm is it small?"

## SGD + Momentum: giving the ball a memory

### Ball rolling intuition

Vanilla SGD is a hiker who looks at the slope under their feet, takes one step, and forgets everything (Goodfellow, Bengio & Courville, *Deep Learning*, §8.3: https://www.deeplearningbook.org/). Momentum replaces the hiker with a heavy ball rolling downhill (Polyak 1964; Distill, *Why Momentum Really Works*: https://distill.pub/2017/momentum/). A ball does not re-decide at every point: it carries speed. On a slope that keeps pointing the same way it accelerates; on a slope that keeps flipping sign it is smoothed out.

The physical picture is worth keeping because it predicts the two regimes:

- **Consistent gradient** (valley floor): velocity adds up, so the step is roughly `1/(1−β)` times a single gradient.
- **Alternating gradient** (ravine walls): the terms cancel, so the velocity stays small and the bouncing is damped.

### Momentum in ravines

The ravine is the canonical badly conditioned problem: curvature is huge across the valley and tiny along it, so `κ = λ_max/λ_min ≫ 1`.

Model the loss locally as a convex quadratic

```
f(w) = ½ wᵀ A w − bᵀ w,   A = Q diag(λ₁ … λₙ) Qᵀ
```

In the eigenbasis of `A` the problem splits into `n` independent 1-D problems (Distill: https://distill.pub/2017/momentum/). Gradient descent shrinks eigen-error `i` by `|1 − αλᵢ|` per step. A single `α` must serve every `λᵢ`, so it is limited by the steep direction (`α ≤ 2/λ_max`), and the flat direction then moves at rate `1 − αλ_min ≈ 1 − 2/κ`: about `κ` steps.

Momentum gives each direction **two** coupled modes, like a damped spring. At critical damping, `β = (1 − √(αλᵢ))²`, the slow mode decays at `1 − √(αλᵢ)` instead of `1 − αλᵢ` (Distill). With the optimal step and momentum over all directions,

```
α* = (2 / (√λ₁ + √λₙ))² ,   β* = ((√λₙ − √λ₁)/(√λₙ + √λ₁))²
rate GD       = (κ − 1)/(κ + 1)
rate momentum = (√κ − 1)/(√κ + 1)
```

The same pair appears in Polyak's original analysis of the heavy ball on strongly convex quadratics (https://fmin.xyz/docs/methods/fom/heavy_ball.html; Waldspurger lecture notes: https://www.ceremade.dauphine.fr/~waldspurger/tds/22_23_s1/advanced_gradient_descent.pdf). The condition number has been square-rooted.

Two side effects are worth knowing:

- Momentum **allows larger step sizes**: the stability range grows from `αλ < 2` to `αλ < 2 + 2β` (Distill).
- Momentum **creates its own oscillations**. The optimal asymptotic parameters are not always the fastest finite-time choice; the loss curve is no longer monotone (Distill; Waldspurger notes).

### The update equation

The two conventions below differ only by whether `(1−β)` is written explicitly:

```python
# A. EMA convention (the average is honest)
v = beta * v + (1 - beta) * g
theta -= lr * v

# B. PyTorch SGD convention (dampening = 0)
v = beta * v + g
theta -= lr * v
```

`A` and `B` are the same algorithm with `lr_B = lr_A / (1 − β)` (PyTorch SGD docs: https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html). The heavy-ball form is the same recursion written as a second-order difference:

```
θ_{t+1} = θ_t − α g_t + β (θ_t − θ_{t−1})
```

PyTorch's implementation has two details that surprise people (https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html):

- the momentum buffer is initialized to the **first gradient**, not to zero;
- `dampening` defaults to 0, so momentum is *not* a normalized EMA by default.

### Exponential moving average

`v_t = β v_{t−1} + (1−β) g_t` unrolls to

```
v_t = (1−β) Σ_{k=0}^{t−1} β^k g_{t−k}
```

so the gradient from `k` steps ago carries weight `β^k` (normalized weights, sum `1 − β^t`). This is the same EMA primitive that later appears twice inside Adam and once inside RMSprop and Muon. Useful numbers:

| β | effective window `1/(1−β)` | half-life `ln ½ / ln β` |
|---:|---:|---:|
| 0.9 | 10 steps | ≈ 6.6 steps |
| 0.95 | 20 steps | ≈ 13.5 steps |
| 0.99 | 100 steps | ≈ 69 steps |
| 0.999 | 1000 steps | ≈ 693 steps |

The half-life is where the weight `β^k` falls to ½; the effective window is where the *sum* of weights reaches `1 − 1/e`-ish scale (the geometric sum is `1/(1−β)` in the limit). Both say the same thing: `1/(1−β)` is the memory length.

### Momentum coefficient β

- `β = 0` is plain SGD.
- `β = 0.9` is the default in PyTorch and in most vision recipes; `β = 0.95` is Muon's default; `β = 0.99` is common for RNNs (Sutskever et al. used up to `0.995`–`0.999`: https://proceedings.mlr.press/v28/sutskever13.html).
- Sutskever et al. found that a **schedule** from 0.5 up to `μ_max` worked best, and that lowering momentum to 0.9 at the very end of training allowed finer convergence (https://proceedings.mlr.press/v28/sutskever13.html).
- Adam's two betas are different objects: `β₁ = 0.9` is the gradient EMA, `β₂ = 0.999` the squared-gradient EMA.

Because `β` multiplies the effective learning rate by `1/(1−β)`, raising `β` without lowering `lr` is a hidden learning-rate increase. This is exactly why optimizer migrations need to rescale `lr`: moving from SGD `β=0.9` to `β=0.99` multiplies the step by 10 if `lr` is unchanged (Leen & Moody 1993, effective learning rate `μ_eff = μ₀/(1−β)`: https://proceedings.neurips.cc/paper_files/paper/1993/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html; *When and Why Momentum Accelerates SGD*: https://arxiv.org/abs/2306.09000).

### Convergence speedup

For a `μ`-strongly convex, `L`-smooth quadratic with `κ = L/μ`:

- gradient descent: `((κ−1)/(κ+1))^k`
- heavy ball: `((√κ−1)/(√κ+1))^k`

so reaching a factor `ε` takes `≈ κ log(1/ε)` steps for GD and `≈ √κ log(1/ε)` for momentum (Distill; Georgia Tech ECE 6270 notes: https://mdav.ece.gatech.edu/ece-6270-spring2021/notes/07-accelerated-firstorder.pdf). For `κ = 1000` the notes quote a factor-of-30 reduction in iterations; for `κ = 100` the comparison is `≈100` vs `≈10` iterations per log-factor.

Nesterov's method goes one step further on the *convex* problem: `O(1/k²)` instead of `O(1/k)`, and this is optimal among first-order methods (Nesterov 1983; Su, Boyd & Candès, JMLR 17 (2016): http://www.jmlr.org/papers/volume17/15-084/15-084.pdf). For strongly convex problems the same method is linear with `√κ`; Nesterov's 1983 paper itself bounds the iterations per halving of the residual by `4√(L/m) − 1`.

A caveat that matters in practice: in the **stochastic** gradient case Nesterov momentum does not improve the asymptotic rate (Goodfellow et al., §8.3.3: https://www.deeplearningbook.org/). The gains there come from variance reduction and from a better direction, not from a better worst-case rate.

### Nesterov momentum

Nesterov's idea: do not evaluate the gradient where you are, evaluate it where momentum is about to take you (Nesterov 1983; Goodfellow §8.3.3; Sutskever et al. 2013).

```
lookahead = θ − α β v
g = ∇f(lookahead)
v = β v + g
θ = θ − α v
```

PyTorch writes the same thing as `g ← g + μ b` after `b ← μ b + g` (https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html). Why it helps: plain momentum overshoots when the velocity has piled up before a minimum; the look-ahead gradient already points back uphill, so the update brakes one step earlier (Goodfellow §8.3.3; D2L momentum: https://d2l.ai/chapter_optimization/momentum.html).

Sutskever et al. found NAG consistently better than classical momentum, especially at high `μ` (0.995, 0.999), on deep autoencoders and RNNs (https://proceedings.mlr.press/v28/sutskever13.html). The improvement is usually small but consistent; PyTorch exposes it as `nesterov=True`.

## The adaptive revolution: AdaGrad → RMSprop

Momentum fixes oscillation but every parameter still shares one learning rate. AdaGrad (Duchi, Hazan & Singer 2011) gives each coordinate its own:

```
G_t = G_{t−1} + g_t²
θ_t = θ_{t−1} − η g_t / (√G_t + ε)
```

The regret bound is `R(T) = O(√T)`, and for a box of diameter `D∞` it reads `R(T) ≤ √2 D∞ Σᵢ √(Σ_t g_{t,i}²)` (Duchi et al. 2011; D2L adaptive methods: https://d2l.ai/chapter_optimization/adagrad.html). A coordinate with a long, loud gradient history gets a small step; a rare coordinate keeps a large one. This is why AdaGrad was a big win for sparse features (NLP embeddings, recommenders) and why its bound can beat SGD's `O(√(dT))` on sparse data.

The flaw is structural: `G` only grows, so `η/√G → 0` and learning effectively stops (D2L RMSprop: https://d2l.ai/chapter_optimization/rmsprop.html). RMSprop (Hinton 2012) replaces the sum with an EMA:

```
v_t = γ v_{t−1} + (1−γ) g_t²
θ_t = θ_{t−1} − η g_t / (√v_t + ε)
```

Now old gradients fade and the effective rate can rise again when recent gradients shrink. It was never a peer-reviewed paper: the canonical reference is Hinton's Coursera lecture and the Tieleman & Hinton lecture notes (https://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf). Typical `γ` is 0.9 in the lecture, 0.99 in PyTorch's default. Frameworks even disagree on where `ε` goes: PyTorch does `√v + ε`, TensorFlow does `√(v + ε)` (https://docs.pytorch.org/docs/stable/generated/torch.optim.RMSprop.html).

## Adam: momentum + adaptivity + bias correction

Adam (Kingma & Ba 2014) keeps both EMAs:

```
m = β₁ m + (1−β₁) g          # first moment: direction
v = β₂ v + (1−β₂) g²         # second moment: size
m̂ = m/(1−β₁ᵗ),  v̂ = v/(1−β₂ᵗ)   # bias correction
θ ← θ − η m̂/(√v̂ + ε)
```

Defaults: `η = 1e-3`, `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8` (https://arxiv.org/abs/1412.6980; PyTorch Adam: https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html).

**Bias correction.** Both EMAs start at zero, so after `t` steps they are scaled by `1−β^t` in expectation; dividing by that removes the startup bias (Kingma & Ba, §3). At `t = 1` the correction is exact and the update is `−η · sign(g)`: Adam's first step is sign descent, whatever the gradient magnitude (D2L Adam: https://d2l.ai/chapter_optimization/adam.html). Without correction, the first step would be `(1−β₁)/√(1−β₂) ≈ 3.16×` too large with the defaults.

**Why `√v` works.** The ratio `m̂/√v̂` behaves like a signal-to-noise ratio: near an optimum the direction becomes noisy, the ratio shrinks, and the step shrinks without an explicit schedule. Kingma and Ba describe this as a trust region around the current parameter (https://arxiv.org/abs/1412.6980).

**Known flaw.** Reddi, Kale & Kumar (ICLR 2018) gave a one-dimensional convex counterexample where Adam's average regret does not vanish, because `√v_t/α_t` is not monotone; AMSGrad keeps the running maximum of `v` to restore the guarantee (https://arxiv.org/abs/1904.09237). In practice plain Adam still works, but this is why `amsgrad` exists in PyTorch.

**β₂ in LLMs.** `β₂ = 0.999` averages ~1000 steps. Long-sequence and large-model training often uses `β₂ = 0.95` (D2L Adam mentions it for LLM training: https://d2l.ai/chapter_optimization/adam.html; Muon's reference AdamW uses `(0.9, 0.95)`: https://github.com/KellerJordan/Muon/blob/master/muon.py).

## AdamW: decoupled weight decay

In SGD, weight decay and L2 regularization are the same update after rescaling by the learning rate:

```
θ ← θ − η(∇L + λθ)  =  (1 − ηλ)θ − η∇L
```

In Adam they are not. The L2 gradient `λθ` goes through `÷√v̂`, so a coordinate with a large gradient history gets *less* decay: the regularizer is scaled per coordinate and fights the preconditioner (Loshchilov & Hutter 2019: https://arxiv.org/abs/1711.05101; D2L AdamW: https://d2l.ai/chapter_optimization/adamw.html).

AdamW applies decay to the weights directly, outside the moments:

```
θ ← θ − η (m̂/(√v̂ + ε) + λθ)
```

For SGD the two forms coincide when `λ' = λ/η`; for Adam no L2 coefficient reproduces weight decay exactly (Loshchilov & Hutter, Proposition 2). PyTorch defaults: `Adam(weight_decay=0)` (coupled L2), `AdamW(weight_decay=0.01)`; typical useful values are 0.01–0.1, and 0.1 is standard for LLM pretraining (https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

Practical consequence: if someone says "Adam" in a modern recipe they almost always mean AdamW, and copying an AdamW `weight_decay` into `torch.optim.Adam` gives a much stronger, differently shaped penalty.

## Muon: orthogonalizing the momentum

### The step before: Shampoo

Shampoo (Gupta, Koren & Singer 2018) keeps a full-matrix preconditioner per layer, factored as `L = Σ GGᵀ` and `R = Σ GᵀG`:

```
W ← W − η L^{−1/4} G R^{−1/4}
```

This is a structured approximation to full-matrix AdaGrad (https://arxiv.org/abs/1802.09568; D2L Muon: https://d2l.ai/chapter_optimization/muon.html). Bernstein & Newhouse observed that if the accumulation is removed (`L = GGᵀ`, `R = GᵀG`) and `G = USVᵀ`, the update collapses to

```
L^{−1/4} G R^{−1/4} = U S^{−1/2} · S · S^{−1/2} Vᵀ = UVᵀ
```

i.e. the orthogonalized gradient (https://kellerjordan.github.io/posts/muon/).

### The update

Muon = SGD-momentum, then orthogonalize the momentum matrix:

```
M_t = μ M_{t−1} + G_t
O_t = NewtonSchulz5(M_t)      # ≈ U Vᵀ
W_t = W_{t−1} − η (O_t + λ W_{t−1})
```

The name is **MomentUm Orthogonalized by Newton-Schulz** (https://kellerjordan.github.io/posts/muon/). Nesterov-style momentum is the default because it worked slightly better in every test (same source; https://github.com/KellerJordan/Muon).

### Why orthogonalize?

The steepest-descent argument: if the update is constrained in **spectral norm**, `‖ΔW‖₂ ≤ 1`, then the direction that decreases the linearized loss `⟨G, ΔW⟩` most is `UVᵀ` (Bernstein & Newhouse 2024: https://arxiv.org/abs/2410.21265; Bernstein, *Deriving Muon*: https://jeremybernste.in/writing/deriving-muon). A weight matrix is an operator on hidden vectors, so measuring its change with an operator norm is more natural than measuring each coordinate separately (Moonlight: https://arxiv.org/abs/2502.16982).

The empirical argument: momentum updates for transformer matrices are ill-conditioned and nearly low-rank; a few singular directions dominate. Setting all singular values to 1 amplifies the rare directions that still matter for learning (https://kellerjordan.github.io/posts/muon/; https://pytorch.org/blog/using-muon-optimizer-with-deepspeed/).

### Newton–Schulz in five steps

For any odd polynomial `p`, `p(USVᵀ) = U p(S) Vᵀ`, so an odd matrix polynomial acts directly on the singular values (Bernstein & Newhouse; https://jeremybernste.in/writing/deriving-muon). The iteration used by Muon is the quintic

```
X ← aX + (b A + c A²) X,   A = XXᵀ
```

with `(a,b,c) = (3.4445, −4.7750, 2.0315)`, after dividing by `‖X‖_F` so all singular values start in `[0,1]` (https://kellerjordan.github.io/posts/muon/; https://github.com/KellerJordan/Muon/blob/master/muon.py). The coefficients are tuned for speed, not for convergence: the iteration maps the spectrum into roughly `[0.7, 1.3]` rather than exactly 1, and that is enough. Five steps suffice, and the iteration is stable in bfloat16, which is the whole reason it beats an SVD or a coupled Newton iteration (Keller Jordan).

### Cost, scaling, and where it is used

- **FLOPs:** at most `6Tnm²` extra per matrix (`T` = 5 iterations), i.e. an overhead of `T·m/B` where `B` is the tokens per batch: 0.7% for NanoGPT speedrun, 0.5% for a 405B-scale model (https://kellerjordan.github.io/posts/muon/).
- **Memory:** one momentum buffer, versus Adam's two moments (https://pytorch.org/blog/using-muon-optimizer-with-deepspeed/).
- **Scaling:** the orthogonalized update has spectral norm ≈ 1. Moonlight rescales it to update RMS 0.2 (`0.2√max(rows, cols)`), matching Adam's typical update RMS of 0.2–0.4 so AdamW hyperparameters transfer (https://arxiv.org/abs/2502.16982; Su Jianlin's note: https://kexue.fm/archives/10739). Keller's code uses `√(max(1, fan_out/fan_in))` instead (https://github.com/KellerJordan/Muon).
- **Where:** only 2-D hidden weights; embeddings, the head, scalars and vectors stay on AdamW (https://kellerjordan.github.io/posts/muon/). Q, K and V are orthogonalized separately, which works better than one fused QKV matrix (same source).
- **Evidence at scale:** Muon improved the NanoGPT speedrun by 1.35× and reached GPT-2 XL-level HellaSwag in 10 H100-hours vs 13.3 for AdamW at 1.5B parameters (Keller Jordan). Moonlight (3B/16B MoE, 5.7T tokens) reports ≈2× compute efficiency over AdamW (https://arxiv.org/abs/2502.16982). Kimi K2 (1T total, 32B active) trained on 15.5T tokens with MuonClip, Muon plus QK-Clip (https://arxiv.org/abs/2507.20534). GLM-4.5 (355B) uses Muon with RMS 0.2, `μ = 0.95`, `N = 5` (https://arxiv.org/abs/2508.06471).

### What Muon does not solve

Orthogonalization does not fix exploding attention logits: Kimi K2 needed QK-Clip, and switching AdamW→Muon mid-run can raise the loss (https://arxiv.org/abs/2507.20534; Berkeley lecture notes: http://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture10.pdf). It also does not replace a schedule, a warmup, or weight decay.

## The lineage as a table

| Optimizer | Year | State per parameter | Update | Norm it is steepest descent in |
|---|---:|---|---|---|
| SGD | 1951 | none | `−ηg` | ℓ₂ |
| Momentum | 1964 | `v` | `−ηv` | ℓ₂ with inertia |
| Nesterov | 1983 | `v` | `−η(g + βv)` | ℓ₂ at look-ahead point |
| AdaGrad | 2011 | `G = Σg²` | `−ηg/√G` | diagonal Mahalanobis |
| RMSprop | 2012 | `v = EMA(g²)` | `−ηg/√v` | diagonal, moving |
| Adam | 2014 | `m, v` | `−ηm̂/√v̂` | diagonal, moving, bias-corrected |
| Shampoo | 2018 | `L, R` | `−ηL^{−1/4}GR^{−1/4}` | full-matrix Kronecker |
| AdamW | 2019 | `m, v` | `−η(m̂/√v̂ + λθ)` | diagonal + decoupled decay |
| Muon | 2024 | `M` | `−η UVᵀ` | spectral |

## Practical guidance

- **Default for transformers / fine-tuning:** AdamW, `lr = 1e-3` from scratch, `1e-5 … 5e-5` for fine-tuning, `weight_decay = 0.01 … 0.1`, with warmup + cosine.
- **ConvNets from scratch:** SGD + momentum 0.9 (+ Nesterov), `lr ≈ 0.1`, cosine, weight decay `1e-4`. Vision still often prefers SGD's flat minima.
- **LLM pretraining:** AdamW, `lr ≈ 3e-4`, `β₂ = 0.95`, cosine to ~10% of peak, 2000-step warmup, `wd = 0.1`.
- **Large-matrix pretraining with Muon:** Muon for 2-D hidden weights, AdamW for embeddings, head, norms and biases; tune the shared `lr` and weight decay, keep `μ = 0.95`, five Newton–Schulz steps.

## Recall

1. Why does momentum help in a ravine, in one sentence per direction (across the walls, along the floor)?
2. `β = 0.9` in the EMA convention: what is the effective learning rate and how many steps does the memory span?
3. What exactly changes in AdamW, and why is an L2 penalty in Adam not the same thing?
4. What does Muon replace, and why is the spectral norm the natural choice for a weight matrix?

<details><summary>Answers</summary>

1. Across the walls the gradient flips sign each step, so the EMA cancels it and the bouncing is damped. Along the floor the gradient keeps its sign, so the EMA accumulates it and the step grows by `1/(1−β)`.
2. The update magnitude is `1/(1−β) = 10×` a single gradient, and the memory spans about 10 steps (half-life ≈ 6.6).
3. AdamW applies weight decay directly to the weights, outside the moments; with L2 the decay term goes into the gradient and is divided by `√v̂`, so coordinates with large gradient history are regularized less.
4. Muon replaces the momentum matrix by its nearest semi-orthogonal matrix `UVᵀ` (via Newton–Schulz). Spectral norm measures how much the update can change a layer's output, which is the operator a weight matrix actually is.

</details>

## Related on BackpropBytes

- [05 Deep Learning](../parts/05-deep-learning.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
- Long read in the same section: [Optimization Algorithms & Schedules](../notes/optimization-algorithms-schedules.html)
