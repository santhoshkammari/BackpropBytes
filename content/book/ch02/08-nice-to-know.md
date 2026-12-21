# Nice to Know

## Idea

A field guide to math topics you will meet later in papers and interviews. The goal is to recognize each one and know where to dig, not to master it now.

## Picture

```mermaid
flowchart TD
    accTitle: Nice to Know
    accDescr: Flowchart: Nice to know; Linear algebra tensors, pseudoinverse, RMT; Calculus Neural ODEs, SDEs, implicit diff; Probability copulas, exponential family; Optimization mirror ...
  A["Nice to know"] --> B["Linear algebra<br/>tensors, pseudoinverse, RMT"]
  A --> C["Calculus<br/>Neural ODEs, SDEs, implicit diff"]
  A --> D["Probability<br/>copulas, exponential family"]
  A --> E["Optimization<br/>mirror descent, proximal"]
  A --> F["Information theory<br/>rate-distortion, f-divergences"]
  A --> G["Numerical<br/>NF4, Kahan, matrix-free"]
  A --> H["Deeper waters<br/>measure theory, RKHS, OT"]
  A --> I["Interview gotchas"]
```

**TL;DR:** First reaction to most topics: "I'll never need this." Then paper cites Itô's lemma, interview asks about pseudoinverse. Wish I spent 30 minutes earlier. Not syllabus — field guide. Enough to recognize what you're looking at. Enough to know where to dig when it matters.

## Linear Algebra

### Tensor Decomposition (CP, Tucker)

Matrices handle 2D data. Lots of data refuses 2D: user × item × time in recommendation systems, spatial × spectral × temporal in remote sensing, NN layer weights when stacking attention heads. Flattening 3-way array to matrix loses structure that may matter.

**Tensor decompositions** are higher-dimensional SVD analog. **CP decomposition** (CANDECOMP/PARAFAC) writes tensor as sum of rank-one outer products — SVD's more ambitious cousin. **Tucker decomposition** more general: produces compressed core tensor multiplied by factor matrices along each mode — more flexibility, more parameters.

In practice: compressing convolutional layers (decomposing 4D weight tensor), multi-relational knowledge graph embeddings, signal processing where data is naturally multi-way. Algorithms iterative, decompositions generally not unique, rank selection as unsettled as for matrices — meaning not very.

### Kronecker Product

**Kronecker product** A ⊗ B builds block matrix by replacing each entry aᵢⱼ with scaled matrix aᵢⱼB. Natural algebraic structure for operations acting simultaneously on two spaces — sounds abstract until you see it everywhere.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 2 by 2 matrix A Kronecker a 2 by 2 matrix B gives a 4 by 4 block matrix. The top-left block is a11 times B, the top-right a12 times B, the bottom-left a21 times B, the bottom-right a22 times B."><title>A 2 by 2 matrix A Kronecker a 2 by 2 matrix B gives a 4 by 4 block matrix. The top-left block is a11 times B, the top-right a12 times B, the bottom-left a21 times B, the bottom-right a22 times B.</title><desc>The Kronecker product swaps every entry of A for that entry times the whole matrix B.</desc>
<rect class="bx" x="20" y="86" width="30" height="30"/><text class="s" x="35" y="106" text-anchor="middle">a₁₁</text>
<rect class="bx" x="50" y="86" width="30" height="30"/><text class="s" x="65" y="106" text-anchor="middle">a₁₂</text>
<rect class="bx" x="20" y="116" width="30" height="30"/><text class="s" x="35" y="136" text-anchor="middle">a₂₁</text>
<rect class="bx" x="50" y="116" width="30" height="30"/><text class="s" x="65" y="136" text-anchor="middle">a₂₂</text>
<text class="s" x="50" y="166" text-anchor="middle">A: 2×2</text>
<text class="l" x="100" y="122" text-anchor="middle">⊗</text>
<rect class="bx" x="120" y="86" width="30" height="30"/><text class="s" x="135" y="106" text-anchor="middle">b₁₁</text>
<rect class="bx" x="150" y="86" width="30" height="30"/><text class="s" x="165" y="106" text-anchor="middle">b₁₂</text>
<rect class="bx" x="120" y="116" width="30" height="30"/><text class="s" x="135" y="136" text-anchor="middle">b₂₁</text>
<rect class="bx" x="150" y="116" width="30" height="30"/><text class="s" x="165" y="136" text-anchor="middle">b₂₂</text>
<text class="s" x="150" y="166" text-anchor="middle">B: 2×2</text>
<text class="l" x="235" y="122" text-anchor="middle">=</text>
<rect class="bxa" x="270" y="46" width="48" height="48"/><text class="s" x="294" y="75" text-anchor="middle">a₁₁b₁₁</text>
<rect class="bxa" x="318" y="46" width="48" height="48"/><text class="s" x="342" y="75" text-anchor="middle">a₁₁b₁₂</text>
<rect class="bxa" x="270" y="94" width="48" height="48"/><text class="s" x="294" y="123" text-anchor="middle">a₁₁b₂₁</text>
<rect class="bxa" x="318" y="94" width="48" height="48"/><text class="s" x="342" y="123" text-anchor="middle">a₁₁b₂₂</text>
<rect class="bxo" x="372" y="46" width="48" height="48"/><text class="s" x="396" y="75" text-anchor="middle">a₁₂b₁₁</text>
<rect class="bxo" x="420" y="46" width="48" height="48"/><text class="s" x="444" y="75" text-anchor="middle">a₁₂b₁₂</text>
<rect class="bxo" x="372" y="94" width="48" height="48"/><text class="s" x="396" y="123" text-anchor="middle">a₁₂b₂₁</text>
<rect class="bxo" x="420" y="94" width="48" height="48"/><text class="s" x="444" y="123" text-anchor="middle">a₁₂b₂₂</text>
<rect class="bxo" x="270" y="148" width="48" height="48"/><text class="s" x="294" y="177" text-anchor="middle">a₂₁b₁₁</text>
<rect class="bxo" x="318" y="148" width="48" height="48"/><text class="s" x="342" y="177" text-anchor="middle">a₂₁b₁₂</text>
<rect class="bxo" x="270" y="196" width="48" height="48"/><text class="s" x="294" y="225" text-anchor="middle">a₂₁b₂₁</text>
<rect class="bxo" x="318" y="196" width="48" height="48"/><text class="s" x="342" y="225" text-anchor="middle">a₂₁b₂₂</text>
<rect class="bxa" x="372" y="148" width="48" height="48"/><text class="s" x="396" y="177" text-anchor="middle">a₂₂b₁₁</text>
<rect class="bxa" x="420" y="148" width="48" height="48"/><text class="s" x="444" y="177" text-anchor="middle">a₂₂b₁₂</text>
<rect class="bxa" x="372" y="196" width="48" height="48"/><text class="s" x="396" y="225" text-anchor="middle">a₂₂b₂₁</text>
<rect class="bxa" x="420" y="196" width="48" height="48"/><text class="s" x="444" y="225" text-anchor="middle">a₂₂b₂₂</text>
<text class="s" x="369" y="34" text-anchor="middle">A ⊗ B: 4×4</text>
<text class="s ac" x="20" y="268">block (1,1) = a₁₁·B, block (1,2) = a₁₂·B, …</text>
<text class="s m" x="20" y="290">(m×n) ⊗ (p×q) → (mp × nq)</text>
</svg>
<figcaption>The Kronecker product swaps every entry of A for that entry times the whole matrix B.</figcaption>
</figure>

In GNNs, message-passing often involves adjacency structure ⊗ feature transformations. Multi-task learning: task and input covariance relationship naturally Kroneckerian. Vectorizing matrix equations: vec(AXB) = (Bᵀ ⊗ A) vec(X) turns matrix problem into vector problem. K-FAC exploits Kronecker structure to make Fisher matrix inversion tractable.

### Matrix Square Root

**Matrix square root** S of positive semidefinite matrix A satisfies S² = A. Multiple such S exist — want unique symmetric positive semidefinite one, computed via eigendecomposition: diagonalize A, take sqrt of eigenvalues, rotate back.

Appears in neural style transfer: matching sqrt of feature covariance (Gram matrix) between content and style images transfers artistic texture. Also in natural gradient: update direction requires inverse square root of Fisher matrix — expensive enough that implementations approximate it. K-FAC uses Kronecker structure to make approximation cheap enough to run.

### Pseudoinverse (Moore-Penrose)

Regular inverse requires square, full-rank matrix. Real problems rarely cooperate on either count. **Moore-Penrose pseudoinverse** A⁺ handles any shape and rank: gives minimum-norm least-squares solution to Ax = b. If A is full-rank and square, A⁺ = regular inverse — useful special case worth remembering for interviews.

Computed from SVD: invert nonzero singular values, leave zero ones. Intuition: invert "informative" directions of A, ignore directions where A provides no information. Appears in linear regression theory (normal equations), over- and under-parameterized model analysis, initialization schemes needing controlled pseudoinverse-like mappings.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="A equals U Sigma V transpose, with Sigma diagonal sigma 1, sigma 2, 0. The pseudoinverse A plus equals V Sigma plus U transpose, where Sigma plus holds 1 over sigma 1, 1 over sigma 2, and keeps the 0."><title>A equals U Sigma V transpose, with Sigma diagonal sigma 1, sigma 2, 0. The pseudoinverse A plus equals V Sigma plus U transpose, where Sigma plus holds 1 over sigma 1, 1 over sigma 2, and keeps the 0.</title><desc>The pseudoinverse undoes A along the directions A keeps and ignores the directions A wipes out.</desc>
<text class="h" x="20" y="24">A = U Σ Vᵀ</text>
<text class="s m" x="20" y="44">rank 2: one singular value is 0</text>
<text class="mono" x="40" y="96" text-anchor="middle">U</text>
<rect class="bxa" x="80" y="56" width="52" height="30"/><text class="s" x="106" y="76" text-anchor="middle">σ₁</text>
<rect class="bx" x="132" y="56" width="52" height="30"/><text class="s m" x="158" y="76" text-anchor="middle">0</text>
<rect class="bx" x="184" y="56" width="52" height="30"/><text class="s m" x="210" y="76" text-anchor="middle">0</text>
<rect class="bx" x="80" y="86" width="52" height="30"/><text class="s m" x="106" y="106" text-anchor="middle">0</text>
<rect class="bxa" x="132" y="86" width="52" height="30"/><text class="s" x="158" y="106" text-anchor="middle">σ₂</text>
<rect class="bx" x="184" y="86" width="52" height="30"/><text class="s m" x="210" y="106" text-anchor="middle">0</text>
<rect class="bx" x="80" y="116" width="52" height="30"/><text class="s m" x="106" y="136" text-anchor="middle">0</text>
<rect class="bx" x="132" y="116" width="52" height="30"/><text class="s m" x="158" y="136" text-anchor="middle">0</text>
<rect class="bx" x="184" y="116" width="52" height="30"/><text class="s" x="210" y="136" text-anchor="middle">0</text>
<text class="mono" x="270" y="96" text-anchor="middle">Vᵀ</text>
<text class="s ac" x="300" y="80">invert σ ≠ 0</text><text class="s wa" x="300" y="116">leave 0 as 0</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="h" x="20" y="186">A⁺ = V Σ⁺ Uᵀ</text>
<text class="mono" x="40" y="238" text-anchor="middle">V</text>
<rect class="bxo" x="80" y="198" width="52" height="30"/><text class="s" x="106" y="218" text-anchor="middle">1/σ₁</text>
<rect class="bx" x="132" y="198" width="52" height="30"/><text class="s m" x="158" y="218" text-anchor="middle">0</text>
<rect class="bx" x="184" y="198" width="52" height="30"/><text class="s m" x="210" y="218" text-anchor="middle">0</text>
<rect class="bx" x="80" y="228" width="52" height="30"/><text class="s m" x="106" y="248" text-anchor="middle">0</text>
<rect class="bxo" x="132" y="228" width="52" height="30"/><text class="s" x="158" y="248" text-anchor="middle">1/σ₂</text>
<rect class="bx" x="184" y="228" width="52" height="30"/><text class="s m" x="210" y="248" text-anchor="middle">0</text>
<rect class="bx" x="80" y="258" width="52" height="30"/><text class="s m" x="106" y="278" text-anchor="middle">0</text>
<rect class="bx" x="132" y="258" width="52" height="30"/><text class="s m" x="158" y="278" text-anchor="middle">0</text>
<rect class="bx" x="184" y="258" width="52" height="30"/><text class="s" x="210" y="278" text-anchor="middle">0</text>
<text class="mono" x="270" y="238" text-anchor="middle">Uᵀ</text>
<text class="s m" x="300" y="222">A is m×n,</text><text class="s m" x="300" y="240">A⁺ is n×m</text>
<text class="s ok" x="20" y="312">square, full rank: no zeros, so A⁺ = A⁻¹</text>
</svg>
<figcaption>The pseudoinverse undoes A along the directions A keeps and ignores the directions A wipes out.</figcaption>
</figure>

### Random Matrix Theory

Surprising fact: large matrix of i.i.d. random entries has eigenvalue distribution that's not random-looking — follows precise deterministic law called **Marchenko-Pastur distribution**. Bulk eigenvalue spectrum shape depends only on aspect ratio, not specific entries. This is **random matrix theory**.

Why care? Eigenvalue spectrum of randomly initialized weight matrix should look like Marchenko-Pastur. After training it often doesn't — few eigenvalues "spike" out of bulk, corresponding to directions network actually learned. Diagnostic: compare empirical eigenvalue spectrum to Marchenko-Pastur prediction for same-shape random matrix. Eigenvalues outside bulk = learned structure; inside bulk = noise. Some initialization schemes and implicit regularization analyses build directly on this.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Sketch of an eigenvalue histogram. Random weights give a smooth Marchenko-Pastur bulk with a sharp right edge. After training, a few eigenvalues spike out beyond the edge; they are the learned directions."><title>Sketch of an eigenvalue histogram. Random weights give a smooth Marchenko-Pastur bulk with a sharp right edge. After training, a few eigenvalues spike out beyond the edge; they are the learned directions.</title><desc>Eigenvalues inside the predicted bulk look like noise; the few that spike past its edge are what the network learned.</desc>
<defs><marker id="b0208c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">weight eigenvalues (sketch)</text>
<path class="ln" d="M40,200 H460" marker-end="url(#b0208c1)"/><text class="s m" x="460" y="220" text-anchor="end">eigenvalue</text>
<path class="ln" d="M40,200 V50" marker-end="url(#b0208c1)"/><text class="s m" x="48" y="56">count</text>
<polygon class="bx" points="67.5,200.0 67.8,174.4 68.9,150.8 70.5,130.6 72.9,114.7 75.9,103.2 79.5,95.6 83.7,91.5 88.5,90.0 93.9,90.5 99.7,92.5 106.1,95.5 112.8,99.2 120.0,103.3 127.6,107.6 135.4,112.1 143.5,116.6 151.8,121.1 160.3,125.5 168.9,129.8 177.5,134.0 186.1,138.1 194.7,142.0 203.2,145.9 211.5,149.7 219.6,153.3 227.4,156.8 235.0,160.3 242.2,163.7 248.9,167.0 255.3,170.2 261.1,173.3 266.5,176.4 271.3,179.5 275.5,182.5 279.1,185.5 282.1,188.4 284.5,191.3 286.1,194.2 287.2,197.1 287.5,200.0"/>
<text class="s" x="140" y="186" text-anchor="middle">bulk: noise</text>
<text class="s m" x="110" y="78" text-anchor="middle">Marchenko-Pastur</text>
<line class="lw dash" x1="287.5" y1="60" x2="287.5" y2="200"/><text class="s wa" x="293" y="72">bulk edge</text>
<rect class="bxa" x="366" y="168" width="10" height="32"/><rect class="bxa" x="424" y="176" width="10" height="24"/>
<text class="s ac" x="400" y="148" text-anchor="middle">spikes:</text><text class="s ac" x="400" y="164" text-anchor="middle">learned</text>
<text class="s m" x="30" y="242">random init: bulk only; after training: bulk + spikes</text>
</svg>
<figcaption>Eigenvalues inside the predicted bulk look like noise; the few that spike past its edge are what the network learned.</figcaption>
</figure>

## Calculus

### Neural ODEs

Residual network update: hₜ₊₁ = hₜ + f(hₜ). Make layers thinner and more numerous, discrete update approaches continuous ODE: dh/dt = f(h, t, θ). That's **Neural ODEs** — parameterize derivative of hidden state with NN, use black-box ODE solver to integrate forward.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="A hidden state over depth. A ResNet takes 3 discrete jumps h0 to h3, each adding f of h. A Neural ODE follows a smooth curve h of t that an ODE solver integrates. The adjoint method gets gradients with constant memory."><title>A hidden state over depth. A ResNet takes 3 discrete jumps h0 to h3, each adding f of h. A Neural ODE follows a smooth curve h of t that an ODE solver integrates. The adjoint method gets gradients with constant memory.</title><desc>Many tiny residual steps become one smooth path dh/dt = f(h, t, θ) that an ODE solver follows.</desc>
<defs><marker id="b0208d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,210 H460" marker-end="url(#b0208d1)"/><text class="s m" x="460" y="228" text-anchor="end">depth / time t</text>
<path class="ln" d="M50,210 V30" marker-end="url(#b0208d1)"/><text class="s m" x="58" y="36">hidden state h</text>
<polyline class="la" points="60.0,176.0 67.8,168.9 75.5,161.8 83.3,154.8 91.0,147.9 98.8,141.0 106.5,134.3 114.3,127.7 122.0,121.3 129.8,115.1 137.6,109.1 145.3,103.3 153.1,97.8 160.8,92.5 168.6,87.6 176.3,82.9 184.1,78.6 191.8,74.6 199.6,71.0 207.3,67.8 215.1,64.9 222.9,62.4 230.6,60.3 238.4,58.6 246.1,57.4 253.9,56.5 261.6,56.1 269.4,56.0 277.1,56.4 284.9,57.3 292.7,58.5 300.4,60.2 308.2,62.2 315.9,64.7 323.7,67.5 331.4,70.7 339.2,74.3 346.9,78.3 354.7,82.6 362.4,87.2 370.2,92.1 378.0,97.3 385.7,102.8 393.5,108.6 401.2,114.6 409.0,120.8 416.7,127.2 424.5,133.7 432.2,140.4 440.0,147.3"/>
<polyline class="ln dash" points="60.0,176.0 186.7,77.2 313.3,63.8 440.0,147.3"/>
<circle class="fm" cx="60.0" cy="176.0" r="5"/>
<circle class="fm" cx="186.7" cy="77.2" r="5"/>
<circle class="fm" cx="313.3" cy="63.8" r="5"/>
<circle class="fm" cx="440.0" cy="147.3" r="5"/>
<text class="s" x="60.0" y="200.0" text-anchor="middle">h₀</text>
<text class="s" x="186.7" y="101.2" text-anchor="middle">h₁</text>
<text class="s" x="313.3" y="87.8" text-anchor="middle">h₂</text>
<text class="s" x="440.0" y="171.3" text-anchor="middle">h₃</text>
<line class="ln dash" x1="60" y1="248" x2="90" y2="248"/><text class="s" x="98" y="252">ResNet: h + f(h), 3 jumps</text>
<line class="la" x1="290" y1="248" x2="320" y2="248"/><text class="s ac" x="328" y="252">ODE: dh/dt</text>
</svg>
<figcaption>Many tiny residual steps become one smooth path dh/dt = f(h, t, θ) that an ODE solver follows.</figcaption>
</figure>

Memory efficiency genuine. Standard backprop through ODE solver requires storing all intermediate states. Instead, **adjoint method** solves second ODE backwards to compute gradients — constant memory regardless of solver steps. Cost: slower, less predictable forward passes. Cited in continuous-time dynamics, latent SDEs, irregularly sampled time series where discrete-layer assumption is awkward.

### Variational Calculus

Standard calculus: what value of x minimizes f(x)? **Variational calculus**: what *function* q(x) minimizes functional F[q]? Functional takes function as input, returns scalar. Setup: F[q] = ∫ L(q(x), q'(x), x) dx; optimal q satisfies **Euler-Lagrange equation** — "derivative equals zero" condition for functionals.

Most important ML application: variational inference. Writing ELBO, asking "what distribution q(z) minimizes KL(q||p)?" — that's variational calculus. Connection not always explicit in deep learning tutorials, but it's there. Physics-informed NNs, optimal control, normalizing flow theory all use same machinery.

### Stochastic Calculus / SDEs

ODEs describe deterministic dynamics. **Stochastic differential equations** add noise: dX = f(X, t) dt + g(X, t) dW, where dW is infinitesimal Wiener process increment. Brownian motion is nowhere differentiable — breaks ordinary calculus. **Itô's lemma** replaces chain rule here — has extra second-derivative term from roughness of noise.

Stopped being niche when diffusion models arrived. Score-based models like DDPM and continuous-time extensions are *literally* SDEs. Forward process adds noise via specific SDE; reverse process removes noise via related SDE involving score function ∇ₓ log p(x). Want to understand why diffusion works mathematically — not just recipe but why — read stochastic calculus.

### Implicit Differentiation

Most functions explicit: given x, compute y = f(x). Sometimes y defined as fixed point of g(x, y) = 0 — solve numerically, want gradients through that solve. **Implicit differentiation** computes dy/dx = −(∂g/∂y)⁻¹ (∂g/∂x) without re-solving or unrolling solver.

**Deep equilibrium models** define output layer as fixed point of transformation, backpropagate via implicit differentiation. **iMAML** and other meta-learning algorithms differentiate through inner optimization loops this way — avoids memory explosion from unrolling hundreds of gradient steps. How you backpropagate through "run gradient descent until convergence."

## Probability & Statistics

### Copulas

Pearson correlation measures only linear dependence — misleading when marginals are non-Gaussian. Two variables can have zero correlation but strong dependence. Correlation says nothing about tail behavior, which is often where things go wrong.

**Copulas** separate marginals from dependence structure. Sklar's theorem: any joint distribution = copula applied to marginals — copula captures co-movement, stripped of individual shapes. **Gaussian copula**: dependence structure of multivariate Gaussian with arbitrary marginals. **Clayton copula**: strong lower-tail dependence — models things failing together when both bad. 2008 financial crisis partly a story of Gaussian copulas for mortgage defaults missing correlated tail events.

### Sufficient Statistics

Collecting data to estimate parameter — how much do you need to keep? **Sufficient statistic** T(X) captures everything about θ in data: distribution of X given T(X) doesn't depend on θ. Mean and variance sufficient for Gaussian. Sum of Bernoulli sample sufficient for success probability.

Matters for two reasons. First: tells you when to safely compress data without losing estimation power — useful for streaming or distributed settings. Second: connects to exponential family — every exponential family has finite-dimensional sufficient statistic, reason that family is mathematically tractable. Underlies Rao-Blackwell theorem: improve any unbiased estimator by conditioning on sufficient statistic.

### Exponential Family

Gaussian, Bernoulli, Poisson, Gamma, Beta, Dirichlet — unrelated-looking until written in common form. Every **exponential family** member: p(x | η) = h(x) exp(η · T(x) − A(η)), where η are **natural parameters**, T(x) sufficient statistic, A(η) log-partition function normalizing everything. Pattern unlocked: gradients, conjugate priors, MLE all follow same template.

Log-partition function A(η) convex; gradient gives mean of sufficient statistic: E[T(x)] = ∇A(η). Fitting exponential family = moment matching: match model's expected sufficient statistics to empirical ones. GLMs, variational inference with structured approximations, natural gradient theory all live here. Most useful unifying framework in classical statistics.

### Survival Analysis

**Survival analysis** handles time-to-event outcomes: churn, bearing failure, patient relapse. Often can't observe outcome for everyone — study ends, customer still active, patient still alive. This is **censoring**. Ignoring censored observations biases every estimate.

Methods handle this gracefully. **Kaplan-Meier estimator**: nonparametric survival curve accounting for censoring at each time step. **Cox proportional hazards model**: estimates covariate effects on relative event risk without assuming baseline hazard shape — semiparametric, elegant, practically useful. Deep survival models like DeepSurv graft NN onto Cox framework. Building churn or predictive maintenance models without accounting for censoring? Estimates wrong in systematic direction.

### Causal Discovery (PC, FCI)

Most ML models learn X and Y are associated, not that X causes Y. Fine sometimes. But for understanding mechanisms, designing interventions, or building models that generalize under distribution shift — correlation not enough. **Causal discovery** algorithms learn actual directed causal graph from observational data — no experiments.

**PC algorithm**: start with fully connected undirected graph, remove edges where conditional independence found, orient edges via orientation rules. **FCI**: extends PC to handle latent confounders. Neither gives certainty — gives Markov equivalence class of graphs consistent with conditional independence tests. Can sometimes identify impossible causal directions even without unique true graph. Useful for ruling out wrong stories.

## Optimization

### Mirror Descent

Gradient descent assumes Euclidean parameter space and Euclidean distance as right measure of movement. Not always appropriate. Parameters on probability simplex: L2 gradient step leaves simplex, projection required. Projection wasteful, breaks natural geometry.

**Mirror descent** replaces Euclidean distance with **Bregman divergence** matching constraint set geometry. For simplex, natural choice is KL divergence — gives exponentiated gradient algorithm, stays on simplex without projection. Foundation of online learning theory; clarifies why different algorithms suit different geometries. Online mirror descent in regret analyses = this.

### Proximal Operators

Gradient descent needs smooth objective. Add L1 regularization — creates exactly-zero weights — and objective has non-differentiable term. Subgradients exist but converge slowly. **Proximal operators**: split into smooth and non-smooth parts, gradient step on smooth, proximal step on non-smooth.

**Proximal operator** of g: prox_g(v) = argmin\_x [g(x) + ½‖x − v‖²]. For L1: this is **soft thresholding** — push values toward zero by λ, set to exactly zero if within λ of origin. Why LASSO produces sparse solutions. ISTA and FISTA (accelerated) alternate gradient steps on smooth loss with proximal steps on regularizer. Right tool for combining smooth losses with structured sparsity penalties.

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="Soft thresholding, the proximal operator of the L1 penalty. Output is exactly 0 for inputs between minus lambda and lambda. Outside that band the output runs parallel to y equals v, moved toward zero by lambda."><title>Soft thresholding, the proximal operator of the L1 penalty. Output is exactly 0 for inputs between minus lambda and lambda. Outside that band the output runs parallel to y equals v, moved toward zero by lambda.</title><desc>Small values inside [−λ, λ] become exactly zero; bigger ones keep their sign but lose λ.</desc>
<defs><marker id="b0208e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">soft thresholding (L1 prox)</text>
<path class="ln" d="M40,150 H450" marker-end="url(#b0208e1)"/><text class="s m" x="450" y="170" text-anchor="end">input v</text>
<path class="ln" d="M240,264 V36" marker-end="url(#b0208e1)"/><text class="s m" x="248" y="44">output</text>
<line class="gr dash" x1="150" y1="240" x2="330" y2="60"/><text class="s m" x="196" y="250">y = v</text>
<rect class="bxo" x="190" y="140" width="100" height="20"/>
<path class="la" d="M90,250 L190,150 H290 L400,40"/>
<line class="ln dash" x1="190" y1="160" x2="190" y2="176"/><line class="ln dash" x1="290" y1="160" x2="290" y2="176"/>
<text class="s" x="190" y="192" text-anchor="middle">−λ</text><text class="s" x="290" y="192" text-anchor="middle">λ</text>
<path class="lw" d="M320,74 V116"/>
<text class="s ok" x="240" y="216" text-anchor="middle">set to exactly 0</text>
<text class="s ok" x="20" y="282">inside [−λ, λ]: output 0, so weights go sparse</text>
<text class="s wa" x="20" y="300">outside: moved toward 0 by λ (red gap)</text>
</svg>
<figcaption>Small values inside [−λ, λ] become exactly zero; bigger ones keep their sign but lose λ.</figcaption>
</figure>

### Frank-Wolfe

Constrained optimization usually: project unconstrained gradient step onto feasible set. Projection can be expensive — matrix norm balls, trace norm constraints, complex polytopes may require solving convex program each step.

**Frank-Wolfe algorithm** (conditional gradient) avoids projection. Finds constraint set vertex most aligned with negative gradient — linear minimization, often much cheaper. Moves toward that vertex via convex combination. Iterates naturally feasible at every step. Cost: sublinear convergence in general. But where projection expensive and constraint vertices easily computable — nuclear norm balls in matrix completion — Frank-Wolfe often wins in practice.

### Alternating Minimization

Some optimization problems factor into two variable groups where fixing one makes the other easy. **Alternating minimization** exploits this: fix one, optimize other, swap, repeat. Not directly minimizing joint objective, but works on surprising number of problems.

Non-negative matrix factorization: given W and H, solving for H with W fixed is least-squares, vice versa. EM alternates E-step (compute expected sufficient statistics) and M-step (maximize expected log-likelihood). K-means alternates assignment and centroid recomputation. None guaranteed global optima; all converge to local optima reliably — in practice often good enough. Pattern worth recognizing: suggests clean implementation for problems that look joint and hard.

## Information Theory

### Rate-Distortion Theory

Lossless compression floor: can't compress below Shannon entropy. Accept reconstruction error, go further. **Rate-distortion theory** characterizes this tradeoff: for distortion level D, minimum bits R(D) needed to encode source. R(D) is rate-distortion function — fundamental limit for lossy compression.

Matters for ML because representation learning is implicitly compression. **Information bottleneck** frames learning as finding compressed representation Z of input X retaining max information about Y — rate-distortion with semantic distortion measure. Neural compression codecs explicitly target rate-distortion bound. When someone claims "compact" or "efficient" representation, rate-distortion theory makes it precise.

### Channel Capacity

Shannon's noisy channel coding theorem: for any noisy channel, maximum rate C (**channel capacity**) exists. Below C: transmit with arbitrarily low error probability, no matter how noisy. Above C: errors unavoidable. Boundary sharp.

For ML: information-theoretic generalization bounds, capacity of NNs as communication channels, communication-efficient distributed learning with bandwidth-limited gradient transmission. Also genuinely beautiful result that justifies information theory as its own discipline.

### Rényi Entropy

Shannon entropy is one member of parametric family. **Rényi entropy** of order α: H\_α(X) = (1/(1−α)) log Σ p\_i^α. α → 1: Shannon entropy. α = 0: log of support size. α = 2: collision entropy (probability two independent draws match). α → ∞: **min-entropy**, determined by most likely outcome.

Min-entropy: conservative uncertainty measure — "how uncertain is worst case?" not "how uncertain is average case?" Right measure for cryptographic and privacy applications where adversary picks best attack. Differential privacy's composition theorems and moments accountant use Rényi divergences to track privacy budget across adaptive queries. Implementing or analyzing differential privacy? Rényi divergences appear repeatedly.

### f-Divergences

KL divergence: most used distribution discrepancy measure, but one choice among many. **f-divergence** D\_f(P‖Q) = E\_Q[f(dP/dQ)] defined by convex f with f(1) = 0. f(t) = t log t: forward KL. f(t) = −log t: reverse KL. f(t) = (t−1)²: χ². f(t) = |t−1|/2: total variation. All measure distributional mismatch but penalize different discrepancy types.

Became practical when GANs arrived. Original GAN minimizes Jensen-Shannon divergence (an f-divergence). f-GAN shows any f-divergence recoverable as minimax game objective. Different choices → different training dynamics and mode-dropping behavior. Understanding f-divergences: unified view of why GAN variants exist and what tradeoffs they make — not ad hoc modifications.

## Numerical Computing

### Mixed Precision Beyond fp16

fp16: halve memory, roughly same accuracy with careful gradient scaling. Industry went further. **INT8 inference**: weights in 8-bit integers — quantization rounds to discrete grid, accuracy loss small with careful calibration. INT8 often faster due to higher hardware throughput than fp16.

More recent: **NF4** (4-bit NormalFloat), introduced with **QLoRA**. NF4 designed for approximately normal weight distributions: places 16 quantization levels non-uniformly, denser near zero where most weights cluster. Better reconstruction than uniform 4-bit. QLoRA: NF4 for frozen base weights, full precision for trainable LoRA adapters — fine-tune 65B models on single consumer GPU. Trend clear: go as low in bit-width as possible without measurable task degradation. NF4 + INT8 are current practical endpoints.

### Kahan Summation

Floating-point addition not associative. Naïve loop summing 10⁶ numbers accumulates rounding error — running sum grows large, small addends rounded away. Usually fine for ML workloads. For gradient accumulators, long-sequence statistics, or summing many small numbers: silently degrades precision in hard-to-debug ways.

**Kahan summation** fixes this: keep compensation variable c tracking rounding error from last addition. Each step: adjust new term by c before adding, compute new c from what got lost. Result: near full-precision sums over millions of additions, cost of handful of extra ops per step. Disproportionately clever for how simple it is to implement.

### Matrix-Free Methods

Hessian of NN loss has as many rows and columns as parameters. 100M parameters = 10¹⁶-element matrix — can't store it. But Hessian-vector products cheap: forward + backward pass gives gradient; second backward pass through gradient gives Hv for any v. Key operation for **matrix-free methods**.

**Conjugate gradient** solves linear systems using only matrix-vector products, never matrix itself. **Lanczos iteration** computes extreme eigenvalues and eigenvectors same way. **Randomized SVD** estimates top singular vectors via few matrix-vector products. Essential for second-order optimization (K-FAC, Hessian-free), loss landscape analysis (Hessian spectrum), large-scale kernel methods where kernel matrix is too large to materialize. Abstraction: "I have operator, not matrix" — powerful.

### Structured Matrices

**Toeplitz matrix**: constant values along each diagonal — (i,j) entry depends only on i−j. Structure appears in any shift-invariant linear operation — exactly what convolution is. **Circulant matrix**: Toeplitz with periodic boundary conditions, last row wraps to first. Key fact: circulant matrices diagonalized by DFT — any circulant multiplication done in O(n log n) via FFT.

Why frequency-domain convolution is faster for large kernels. Why state space models like S4 process sequences efficiently. Why convolutional layer eigenvalue analysis has clean spectral form. Broader class of **structured matrices** — low-displacement-rank, butterfly, others — captures linear transforms computable in O(n log n) instead of O(n²). Active neural architecture research: replace dense weight matrices with structured ones, retain expressivity, gain efficiency.

## The Deeper Waters

Everything above: detours from first year or two of serious ML work. What follows is further out. Shows up when reading theory papers carefully, working in differential geometry or physics-inspired ML, or when senior researcher says something you want to actually understand. Not suggesting study these now. Suggesting: when you hear the words, don't dismiss them as out of reach.

### Measure Theory

ML-course probability is informal about what "probability space" means. **Measure theory** makes it rigorous: probability space = set Ω, **σ-algebra** of measurable events, probability measure assigning [0,1] values. σ-algebra exists because not every subset of Ω can be consistently assigned a probability — obvious once you've seen the paradoxes it prevents.

Payoff: **Lebesgue integration**, generalizing Riemann integral to complicated discontinuous functions. Expectations in probability are Lebesgue integrals. "Almost surely" — as in "converges almost surely" — means "except on set of measure zero." Don't need measure theory to do ML. But first time you read formal convergence proof and every step cites measure theory, you'll want at least the vocabulary.

### Functional Analysis & RKHS

Linear algebra: finite-dimensional vector spaces. **Functional analysis** extends same ideas — inner products, norms, orthogonality, projections — to infinite-dimensional function spaces. **Hilbert space**: inner product space that's complete (no convergent sequences with missing limits). Square-integrable functions form Hilbert space. So do kernel-defined function spaces.

**Reproducing kernel Hilbert space (RKHS)**: Hilbert space where point evaluation is continuous linear functional — evaluation has representer in space. Mathematical foundation for kernel trick: instead of explicit infinite-dimensional feature space, work with kernel k(x, x') = ⟨φ(x), φ(x')⟩ computing inner products implicitly. **Representer theorem**: solution to any regularized kernel learning problem = finite linear combination of kernels at training points — why infinite-dimensional features produce finite solutions. Want to understand kernel methods deeper than "dot products in big space"? RKHS is language.

### Topology & Topological Data Analysis

Topology studies properties preserved under continuous deformation — stretching and bending, not tearing or gluing. Coffee mug and donut topologically equivalent (one hole each); sphere and torus are not. **Topological data analysis (TDA)**: track how "shape" of point cloud changes as scale varies — recording when components appear/merge, loops form/fill, voids appear/close.

This is **persistent homology** — produces persistence diagram summarizing multi-scale topological structure. ML applications: loss landscape analysis (are minima connected? connected manifold of good solutions explaining why different training runs find similar models?), mode connectivity in NNs, feature engineering for data where shape matters. Still research-level tool, not production. But topology language increasingly appearing in NN theory papers.

### Group Theory & Geometric Deep Learning

**Group**: set with associative binary operation, identity, and inverses. Integers under addition form group. Sphere rotations form group. Permutations of n elements form group. Groups formalize **symmetry** — symmetry is everywhere in ML.

CNNs equivariant to translations: translate input, feature maps translate correspondingly. Equivariance hard-codes translation symmetry into architecture instead of learning from data. **Geometric deep learning** generalizes: given symmetry group G, build NNs equivariant to G. **E(3)-equivariant GNNs**: equivariant to 3D rotations, reflections, translations — essential for molecular property prediction where properties don't depend on orientation. **Lie groups**: continuous groups with differentiable structure, enabling gradient-based optimization over group. Framework makes architecture choices in geometric and physics-inspired models transparent.

### Information Geometry

Probability distributions form manifold — smooth curved space. Natural geometry given by **Fisher information matrix**, acting as Riemannian metric: defines distance between nearby distributions invariant to reparameterization. This is **information geometry** — mathematical foundation for why natural gradient matters.

Gradient descent moves in parameter space, treating all directions equally. Nearby Euclidean parameters can be very different distributions; nearby distributions can be very different parameters. **Natural gradient** moves in distribution space: premultiply gradient by inverse Fisher matrix, correcting for statistical manifold curvature. Converges faster than ordinary gradient descent in parameter-invariant sense. K-FAC approximates natural gradient cheaply. Amari's information geometry: one of the better bridges between differential geometry and statistics.

### Optimal Transport

Two piles of dirt. Reshape one into other. **Optimal transport**: minimum total work required (mass × distance moved). Minimum cost = **Wasserstein distance** (Earth Mover's Distance) between distributions. Unlike KL divergence, Wasserstein defined even when distributions have non-overlapping support — matters enormously in practice.

Prominent in ML via **Wasserstein GANs** — replaced Jensen-Shannon divergence with Wasserstein for smoother gradients and more stable training. Broader uses: distribution alignment in domain adaptation, comparing point clouds in 3D shape analysis, training set selection, geometrically-aware loss functions. **Sinkhorn algorithm** computes approximate OT efficiently via entropy regularization — practical at ML scale.

### Category Theory

**Category theory**: mathematics of structure and composition. Category = objects + morphisms (arrows) + composition rules. **Functor**: maps between categories preserving structure. **Natural transformation**: maps between functors. Captures compositional structure of mathematical objects, abstracted from specific details.

Furthest from daily ML practice, but not decorative. "Backprop as Functor" formulates reverse-mode AD as functor between categories — clean compositional account of why backprop works. Categorical thinking appears in differentiable programming framework design and understanding algebraic structure of model composition. Category theory at "read Wikipedia several times" level probably fine for most ML work. But knowing it exists and what it claims: worth more than knowing nothing.

## Interview Gotchas

These are questions where answer feels obvious, you say it, it's wrong.

### Eigenvalues, Zero, and Nilpotent Matrices

All eigenvalues zero doesn't mean matrix is zero. **Nilpotent matrix** has all zero eigenvalues but is itself nonzero — classic example: strictly upper-triangular matrix. Zero eigenvalues describe characteristic polynomial, not matrix entries. Don't confuse "all eigenvalues zero" with "matrix is zero."

### Zero Covariance Is Not Independence

Zero covariance = no *linear* relationship. Two variables can have zero covariance and wildly dependent distributions — classic: X uniform on [−1, 1], Y = X². Zero covariance because positive and negative parts cancel; knowing X tells you Y exactly. Everyone says they know this. Gets wrong in the moment.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Points with X uniform on minus 1 to 1 and Y equal to X squared lie on a parabola. The best straight line through them is flat at the mean of Y, one third, so the covariance is zero, yet X fixes Y exactly."><title>Points with X uniform on minus 1 to 1 and Y equal to X squared lie on a parabola. The best straight line through them is flat at the mean of Y, one third, so the covariance is zero, yet X fixes Y exactly.</title><desc>The left half slopes down and the right half slopes up, so the linear trend cancels to zero while Y still depends fully on X.</desc>
<defs><marker id="b0208f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,220 H450" marker-end="url(#b0208f1)"/><text class="s m" x="450" y="240" text-anchor="end">X</text>
<path class="ln" d="M240,230 V30" marker-end="url(#b0208f1)"/><text class="s m" x="248" y="38">Y = X²</text>
<polyline class="la" points="60.0,60.0 69.0,75.6 78.0,90.4 87.0,104.4 96.0,117.6 105.0,130.0 114.0,141.6 123.0,152.4 132.0,162.4 141.0,171.6 150.0,180.0 159.0,187.6 168.0,194.4 177.0,200.4 186.0,205.6 195.0,210.0 204.0,213.6 213.0,216.4 222.0,218.4 231.0,219.6 240.0,220.0 249.0,219.6 258.0,218.4 267.0,216.4 276.0,213.6 285.0,210.0 294.0,205.6 303.0,200.4 312.0,194.4 321.0,187.6 330.0,180.0 339.0,171.6 348.0,162.4 357.0,152.4 366.0,141.6 375.0,130.0 384.0,117.6 393.0,104.4 402.0,90.4 411.0,75.6 420.0,60.0"/>
<circle class="fa" cx="90.8" cy="110.1" r="4"/>
<circle class="fa" cx="145.3" cy="175.7" r="4"/>
<circle class="fa" cx="348.5" cy="161.9" r="4"/>
<circle class="fa" cx="269.6" cy="215.7" r="4"/>
<circle class="fa" cx="93.9" cy="114.6" r="4"/>
<circle class="fa" cx="215.9" cy="217.1" r="4"/>
<circle class="fa" cx="232.5" cy="219.7" r="4"/>
<circle class="fa" cx="117.5" cy="145.9" r="4"/>
<circle class="fa" cx="324.4" cy="184.8" r="4"/>
<circle class="fa" cx="100.9" cy="124.5" r="4"/>
<circle class="fa" cx="200.8" cy="212.4" r="4"/>
<circle class="fa" cx="246.0" cy="219.8" r="4"/>
<circle class="fa" cx="215.0" cy="216.9" r="4"/>
<circle class="fa" cx="271.2" cy="215.2" r="4"/>
<line class="lw dash" x1="50" y1="166.7" x2="430" y2="166.7"/>
<text class="s m" x="60" y="240" text-anchor="middle">−1</text><text class="s m" x="420" y="240" text-anchor="middle">1</text>
<text class="s" x="440" y="186.7" text-anchor="end">mean Y = ⅓</text>
<text class="s wa" x="240" y="266" text-anchor="middle">best straight line: flat, so cov = 0</text>
<text class="s ok" x="240" y="286" text-anchor="middle">but X tells you Y exactly</text>
</svg>
<figcaption>The left half slopes down and the right half slopes up, so the linear trend cancels to zero while Y still depends fully on X.</figcaption>
</figure>

### Jensen's Inequality and E[f(X)] ≠ f(E[X])

For nonlinear f, E[f(X)] ≠ f(E[X]). For convex f, E[f(X)] ≥ f(E[X]) — **Jensen's inequality**. Concave f: flips. Comes up constantly: expected loss under stochastic training ≠ loss at expected parameters; ensemble expected prediction ≠ prediction at mean weights; expected perplexity ≠ perplexity at expected distribution. Paper "lower bounds" something using Jensen? This is what they're doing.

### Medical Tests and Base Rates

Test for rare disease is 99% accurate (1% false positive, 1% false negative). You test positive. Probability you have disease? Most say 99%. Depends entirely on base rate. One in 10,000 have it: most positives are false positives — even very accurate test. Bayes' theorem. Failure: ignoring prior. ML lesson: when classifier says "positive," ask how rare positive class is before trusting it.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Out of 1,000,000 people, 100 are sick and 999,900 are healthy. The test flags 99 of the sick and 1 percent of the healthy, 9,999 people. Of the 10,098 positives only 99 are sick, about 1 percent."><title>Out of 1,000,000 people, 100 are sick and 999,900 are healthy. The test flags 99 of the sick and 1 percent of the healthy, 9,999 people. Of the 10,098 positives only 99 are sick, about 1 percent.</title><desc>When the disease is rare, false alarms from the huge healthy group swamp the true positives.</desc>
<defs><marker id="b0208g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="150" y="10" width="180" height="34" rx="6"/><text class="s" x="240" y="32" text-anchor="middle">1,000,000 people</text>
<path class="ln" d="M190,44 L122,72" marker-end="url(#b0208g1)"/><path class="ln" d="M290,44 L358,72" marker-end="url(#b0208g1)"/>
<text class="s m" x="140" y="56" text-anchor="end">1 in 10,000</text>
<rect class="bxa" x="40" y="74" width="160" height="34" rx="6"/><text class="s" x="120" y="96" text-anchor="middle">sick: 100</text>
<rect class="bx" x="280" y="74" width="160" height="34" rx="6"/><text class="s" x="360" y="96" text-anchor="middle">healthy: 999,900</text>
<path class="ln" d="M120,108 V136" marker-end="url(#b0208g1)"/><path class="ln" d="M360,108 V136" marker-end="url(#b0208g1)"/>
<text class="s m" x="128" y="126">99% caught</text><text class="s m" x="368" y="126">1% false alarm</text>
<rect class="bxo" x="40" y="138" width="160" height="34" rx="6"/><text class="s" x="120" y="160" text-anchor="middle">test +: 99</text>
<rect class="bxw" x="280" y="138" width="160" height="34" rx="6"/><text class="s" x="360" y="160" text-anchor="middle">test +: 9,999</text>
<text class="h" x="20" y="206">all positives: 99 + 9,999 = 10,098</text>
<rect class="bxw" x="20" y="218" width="440" height="22"/><rect class="bxo" x="20" y="218" width="4.3" height="22"/>
<text class="s ok" x="20" y="258">sick: 99 of 10,098</text><text class="s wa" x="460" y="258" text-anchor="end">false alarms</text>
<text class="s" x="240" y="288" text-anchor="middle">P(sick | +) ≈ 0.98%, not 99%</text>
</svg>
<figcaption>When the disease is rare, false alarms from the huge healthy group swamp the true positives.</figcaption>
</figure>

### PCA and Uniform Variance

PCA finds directions of maximum variance. If all features have equal variance and all directions equally informative, PCA finds... something, but not meaningful. Principal components sensitive to noise, not signal. Assumes genuine variance structure exists. Isotropic data — variance uniform in all directions — PCA output essentially arbitrary. Dimensionality reduction will hurt, not help.

### The Pseudoinverse of a Full-Rank Square Matrix

If A is square and full-rank, A⁺ = A⁻¹. Pseudoinverse reduces to ordinary inverse exactly when ordinary inverse exists. Common interview question: "what does formula reduce to in this special case?" Knowing A⁺ = A⁻¹ when inverse exists signals understanding pseudoinverse, not just memorizing definition.

### The Softmax Jacobian

Jacobian of softmax σ(z) has specific structure. Diagonal entries: σᵢ(1 − σᵢ). Off-diagonal: −σᵢσⱼ. Matrix form: J = diag(σ) − σσᵀ. Symmetric, rank-deficient (rank n−1), positive semidefinite. Rank deficiency: softmax outputs sum to one, so one direction where Jacobian is identically zero. Deriving cross-entropy gradient updates by hand or debugging custom softmax? This structure tells you exactly what to expect.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The 3 by 3 softmax Jacobian: diagonal entries sigma i times 1 minus sigma i, off-diagonal entries minus sigma i sigma j. For sigma equals 0.090, 0.245, 0.665 the numbers are shown; each row sums to 0, so the Jacobian times the all-ones vector is zero and the rank is n minus 1."><title>The 3 by 3 softmax Jacobian: diagonal entries sigma i times 1 minus sigma i, off-diagonal entries minus sigma i sigma j. For sigma equals 0.090, 0.245, 0.665 the numbers are shown; each row sums to 0, so the Jacobian times the all-ones vector is zero and the rank is n minus 1.</title><desc>Every row of the softmax Jacobian sums to zero, so moving all logits up together changes nothing.</desc>
<text class="h" x="20" y="22">J = diag(σ) − σσᵀ, n = 3</text>
<rect class="bxa" x="80" y="36" width="96" height="34"/><text class="s" x="128" y="58" text-anchor="middle">σ₁(1−σ₁)</text>
<rect class="bx" x="176" y="36" width="96" height="34"/><text class="s" x="224" y="58" text-anchor="middle">−σ₁σ₂</text>
<rect class="bx" x="272" y="36" width="96" height="34"/><text class="s" x="320" y="58" text-anchor="middle">−σ₁σ₃</text>
<rect class="bx" x="80" y="70" width="96" height="34"/><text class="s" x="128" y="92" text-anchor="middle">−σ₂σ₁</text>
<rect class="bxa" x="176" y="70" width="96" height="34"/><text class="s" x="224" y="92" text-anchor="middle">σ₂(1−σ₂)</text>
<rect class="bx" x="272" y="70" width="96" height="34"/><text class="s" x="320" y="92" text-anchor="middle">−σ₂σ₃</text>
<rect class="bx" x="80" y="104" width="96" height="34"/><text class="s" x="128" y="126" text-anchor="middle">−σ₃σ₁</text>
<rect class="bx" x="176" y="104" width="96" height="34"/><text class="s" x="224" y="126" text-anchor="middle">−σ₃σ₂</text>
<rect class="bxa" x="272" y="104" width="96" height="34"/><text class="s" x="320" y="126" text-anchor="middle">σ₃(1−σ₃)</text>
<text class="s m" x="20" y="168">example: σ = [0.090, 0.245, 0.665]</text>
<rect class="bxa" x="80" y="180" width="96" height="34"/><text class="mono s" x="128" y="202" text-anchor="middle">0.082</text>
<rect class="bx" x="176" y="180" width="96" height="34"/><text class="mono s" x="224" y="202" text-anchor="middle">−0.022</text>
<rect class="bx" x="272" y="180" width="96" height="34"/><text class="mono s" x="320" y="202" text-anchor="middle">−0.060</text>
<rect class="bx" x="80" y="214" width="96" height="34"/><text class="mono s" x="128" y="236" text-anchor="middle">−0.022</text>
<rect class="bxa" x="176" y="214" width="96" height="34"/><text class="mono s" x="224" y="236" text-anchor="middle">0.185</text>
<rect class="bx" x="272" y="214" width="96" height="34"/><text class="mono s" x="320" y="236" text-anchor="middle">−0.163</text>
<rect class="bx" x="80" y="248" width="96" height="34"/><text class="mono s" x="128" y="270" text-anchor="middle">−0.060</text>
<rect class="bx" x="176" y="248" width="96" height="34"/><text class="mono s" x="224" y="270" text-anchor="middle">−0.163</text>
<rect class="bxa" x="272" y="248" width="96" height="34"/><text class="mono s" x="320" y="270" text-anchor="middle">0.223</text>
<text class="s ok" x="378" y="202">sum 0</text><text class="s ok" x="378" y="236">sum 0</text><text class="s ok" x="378" y="270">sum 0</text>
<text class="s" x="20" y="306">symmetric; J·[1,1,1] = 0, so rank is n − 1</text>
<text class="s m" x="20" y="324">outputs sum to 1: one direction never changes</text>
</svg>
<figcaption>Every row of the softmax Jacobian sums to zero, so moving all logits up together changes nothing.</figcaption>
</figure>

## Recall

1. How is the Moore-Penrose pseudoinverse computed, and what does it reduce to for a full-rank square matrix?
2. Why did stochastic calculus stop being niche?
3. What does the proximal operator of the L1 penalty do?
4. Why can Wasserstein distance work when KL divergence fails?
5. Give the classic example of zero covariance without independence.

<details><summary>Answers</summary>

1. From the SVD: invert the nonzero singular values and leave the zero ones. For a square full-rank matrix, A⁺ = A⁻¹.
2. Diffusion models arrived. Score-based models are literally SDEs: the forward process adds noise and the reverse process removes it using the score function ∇ₓ log p(x).
3. It is soft thresholding: it pushes values toward zero by λ and sets them to exactly zero if they are within λ of the origin. This is why LASSO gives sparse solutions.
4. Wasserstein distance is defined even when the distributions have non-overlapping support, so it still gives useful gradients (used in Wasserstein GANs).
5. X uniform on [−1, 1] and Y = X². The covariance is zero because positive and negative parts cancel, but knowing X tells you Y exactly.

</details>

## Related on BackpropBytes

- [133 — The Deeper Waters](../topics/133-the-deeper-waters.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [03 Mathematical Foundations · Full syllabus](../syllabus/03-mathematical-foundations.html)
