# 083 — Backpropagation & Automatic Differentiation

**Part:** 03 Mathematical Foundations > Decompositions & Calculus: Eigen → SVD → PCA → Gradients → Autodiff
**Status:** done
**Started:** 2026-12-21
**Method:** Search → deep-read sources → source notes → report

## What we are looking at

Backpropagation is the chain rule applied to a whole computation graph in reverse, once. It is the algorithm that made neural networks trainable, and it is a special case of **reverse-mode automatic differentiation** (AD): given a scalar loss and a program built from differentiable pieces, one backward sweep returns the derivative with respect to every input and every parameter at a small constant multiple of the forward cost (Rumelhart, Hinton & Williams, *Nature* 323:533–536, 1986; Baydin, Pearlmutter, Radul & Siskind, *JMLR* 18(153), 2018).

The whole idea in one line: a network is a long composition of simple functions, the derivative of a composition is a product of local Jacobians, and multiplying that product from the output end (a vector times matrices) is cheap when the output is a scalar.

## Backpropagation: the chain rule, industrialized

For a composition

```
y = f_L(f_{L-1}( … f_2(f_1(x)) … ))
```

the chain rule says the total derivative is the product of the local ones:

```
J = J_L · J_{L-1} · … · J_2 · J_1 ,     J_i = ∂f_i/∂(input of f_i)
```

Each `J_i` describes one small op (add, multiply, matmul, exp, relu …) and is cheap to apply. The expensive object is the product. Two things make it tractable:

1. **Never form the matrices.** Only products of a matrix with a vector are needed.
2. **Choose the multiplication order.** For a scalar output (a loss), start from the left:

```
vᵀJ = (… ((vᵀJ_L) · J_{L-1}) … ) · J_1 ,    v = 1
```

Every step is a vector-times-matrix product: one row of the Jacobian at a time. That is reverse mode. Start from the right instead, `J·v`, and each step is a matrix-times-vector product: one column per sweep. That is forward mode. Both are exact; they differ only in cost.

"Backpropagation" is reverse mode plus the bookkeeping that does this product in reverse topological order and **sums** contributions wherever paths meet. Nothing more.

**History.** Reverse accumulation was described by Seppo Linnainmaa (1970 thesis; 1976 paper in *BIT*). Paul Werbos applied it to neural networks in his 1974 Harvard thesis. Rumelhart, Hinton and Williams (1986) showed it learns useful internal representations, which is what made it famous; LeCun and Parker published closely related ideas at about the same time. The AD survey (Baydin et al. 2018) traces the full lineage.

## Why backprop matters

The gradient of a loss with respect to `n` parameters has `n` entries. Any method whose cost grows with `n` is hopeless once `n` is a million or a billion. Backprop computes **all** `n` partials in one backward sweep, at a cost independent of `n` (up to the constant). That is the difference between "can train a network" and "cannot". Every `.backward()` in PyTorch, every `tape.gradient`, every `jax.grad` is this algorithm.

It matters twice: for **scale** (billions of parameters, one sweep) and for **composition** (any program built from differentiable ops, no matter how many layers, branches or loops actually ran, can be differentiated).

## Brute force fails

Three obvious alternatives, and why each loses:

1. **Numerical finite differences.** Perturb each parameter by `h`, evaluate the loss, divide: `(f(θ + h·eᵢ) − f(θ)) / h`. That is `n + 1` loss evaluations for a forward difference, `2n` for a central one. It also has two competing errors: truncation `O(h)` (forward) or `O(h²)` (central), and round-off `O(ε/h)`. The best step balances them, around `√ε` forward and `ε^(1/3)` central, giving a best error around `1e-8` and `1e-11` in float64. For `n = 1,000,000` that is a million forward passes, per gradient step.
2. **Symbolic differentiation.** Differentiate the expression tree and simplify. Exact, but the expressions grow: repeated products of Jacobians can blow up in size, and data-dependent control flow (loops, `if`) has no fixed expression to differentiate.
3. **Forward-mode AD.** One sweep gives `J·v` for one direction `v`: one column. For the full gradient of a scalar output with respect to `n` inputs, that is `n` sweeps, again one per parameter.

Reverse mode gives `m` sweeps for `m` outputs. A loss has `m = 1`. So one forward pass plus one backward pass yields the whole gradient.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Evaluation counts for a gradient with n equal to one million parameters, on a log scale from 1 to 10 million. Reverse mode needs about 3 forward-pass equivalents, a tiny bar near the left. Forward AD needs n, one million. Finite differences need n plus 1. Central differences need 2n, two million. The last three bars reach almost the right edge.">
<text class="h" x="20" y="24">forward-pass equivalents for one gradient (log scale)</text>
<text class="s m" x="150" y="48" text-anchor="end">n = 1,000,000</text>
<rect class="bxo" x="160" y="74" width="10" height="18"/>
<text class="s mono" x="178" y="88">≈ 3</text>
<rect class="bxa" x="160" y="114" width="278" height="18"/>
<text class="s mono" x="166" y="128">1,000,000</text>
<rect class="bxw" x="160" y="154" width="278" height="18"/>
<text class="s mono" x="166" y="168">1,000,001</text>
<rect class="bxw dash" x="160" y="194" width="292" height="18"/>
<text class="s mono" x="166" y="208">2,000,000</text>
<text class="s m" x="150" y="88" text-anchor="end">reverse mode</text>
<text class="s m" x="150" y="128" text-anchor="end">forward AD</text>
<text class="s m" x="150" y="168" text-anchor="end">finite diff.</text>
<text class="s m" x="150" y="208" text-anchor="end">central diff.</text>
<path class="ln" d="M160,230 H485"/>
<path class="ln" d="M160,230 v5 M206,230 v5 M253,230 v5 M299,230 v5 M346,230 v5 M392,230 v5 M438,230 v5 M485,230 v5"/>
<text class="s mono m" x="160" y="252" text-anchor="middle">1</text>
<text class="s mono m" x="206" y="252" text-anchor="middle">10</text>
<text class="s mono m" x="253" y="252" text-anchor="middle">100</text>
<text class="s mono m" x="299" y="252" text-anchor="middle">1k</text>
<text class="s mono m" x="346" y="252" text-anchor="middle">10k</text>
<text class="s mono m" x="392" y="252" text-anchor="middle">100k</text>
<text class="s mono m" x="438" y="252" text-anchor="middle">1M</text>
<text class="s mono m" x="485" y="252" text-anchor="middle">10M</text>
<text class="s m" x="20" y="284">reverse mode stays a constant few, however large n grows</text>
</svg>
<figcaption>On a log scale, reverse mode is a dot near 1 while finite differences and forward mode sit at n (or 2n): six orders of magnitude apart at a million parameters.</figcaption>
</figure>

## Forward pass: build the path

The forward pass does two jobs: it computes the output, and it records the path it took.

- Each op receives inputs, produces outputs, and records an edge from each input to the output.
- Each op may also **save** data it will need later: the input values, the output, a mask, a max index, the shape.
- The result is a directed acyclic graph (a **tape** when ops are appended in execution order) whose nodes are values and whose edges are ops.

Example: `f(x, y, z) = (x + y) · z` with `x = 2, y = 3, z = 4` gives `q = x + y = 5` and `f = q · z = 20`. The graph is `x, y → q → f` and `z → f`.

Nothing about the backward pass is possible without this record. The forward pass is the "build the path" half; the backward pass is the "walk it in reverse" half.

## The backward pass: one seed, all partials

Define the **adjoint** (cotangent) of a node `u` as `∂f/∂u`: how much the final output changes per unit change of `u`.

1. **Seed:** `∂f/∂f = 1`.
2. **Order:** process nodes in reverse topological order (output first, inputs last).
3. **Local rule:** for an op with inputs `uᵢ` and output `v`, do

```
adjoint(uᵢ) += adjoint(v) · ∂v/∂uᵢ
```

The `+=` is the multivariate chain rule: if `uᵢ` feeds several consumers, one term arrives along each path and the terms add.

For the example:

- `f = q·z`: `∂f/∂q = z = 4`, `∂f/∂z = q = 5`.
- `q = x + y`: `∂q/∂x = 1`, `∂q/∂y = 1`.
- Multiply along the path: `∂f/∂x = 4·1 = 4`, `∂f/∂y = 4·1 = 4`.

Multi-path example: `f = x·y + x`. There are two paths from `x`: through the product (slope `y`) and through the direct edge (slope `1`). So `∂f/∂x = y + 1`, and `∂f/∂y = x`. Same rule, just two terms.

<figure class="dg">
<svg viewBox="0 0 480 470" role="img" aria-label="Top panel: the forward graph of f = (x + y) times z with x = 2, y = 3, z = 4, q = 5 and f = 20. Bottom panel: the same graph in reverse. The seed at f is 1. The local derivative from f to q is z = 4, from f to z is q = 5, from q to x is 1 and from q to y is 1. So the adjoints are q = 4, z = 5, x = 4 and y = 4.">
<defs><marker id="bp83a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">forward: evaluate and record</text>
<rect class="bx" x="30" y="44" width="90" height="34" rx="5"/><text x="75" y="66" text-anchor="middle">x = 2</text>
<rect class="bx" x="30" y="104" width="90" height="34" rx="5"/><text x="75" y="126" text-anchor="middle">y = 3</text>
<rect class="bxa" x="180" y="74" width="110" height="34" rx="5"/><text x="235" y="96" text-anchor="middle">q = x + y = 5</text>
<rect class="bx" x="180" y="164" width="110" height="34" rx="5"/><text x="235" y="186" text-anchor="middle">z = 4</text>
<rect class="bxo" x="350" y="119" width="110" height="34" rx="5"/><text x="405" y="141" text-anchor="middle">f = q · z = 20</text>
<path class="ln" d="M120,61 L180,85" marker-end="url(#bp83a)"/>
<path class="ln" d="M120,121 L180,97" marker-end="url(#bp83a)"/>
<path class="ln" d="M290,91 L350,130" marker-end="url(#bp83a)"/>
<path class="ln" d="M290,181 L350,142" marker-end="url(#bp83a)"/>
<text class="s m" x="150" y="60" text-anchor="middle">x + y</text>
<text class="s m" x="320" y="102" text-anchor="middle">q · z</text>
<text class="h" x="20" y="252">backward: seed 1, multiply local slopes</text>
<rect class="bxo" x="350" y="274" width="110" height="34" rx="5"/><text x="405" y="296" text-anchor="middle">f: 1</text>
<rect class="bxa" x="180" y="274" width="110" height="34" rx="5"/><text x="235" y="296" text-anchor="middle">q: 4</text>
<rect class="bx" x="180" y="364" width="110" height="34" rx="5"/><text x="235" y="386" text-anchor="middle">z: 5</text>
<rect class="bx" x="30" y="274" width="90" height="34" rx="5"/><text x="75" y="296" text-anchor="middle">x: 4</text>
<rect class="bx" x="30" y="364" width="90" height="34" rx="5"/><text x="75" y="386" text-anchor="middle">y: 4</text>
<path class="la" d="M350,291 H290" marker-end="url(#bp83a)"/>
<path class="la" d="M350,300 L290,375" marker-end="url(#bp83a)"/>
<path class="la" d="M180,291 H120" marker-end="url(#bp83a)"/>
<path class="la" d="M180,300 L120,375" marker-end="url(#bp83a)"/>
<text class="s ac" x="320" y="283" text-anchor="middle">∂f/∂q = z = 4</text>
<text class="s ac" x="320" y="348" text-anchor="middle">∂f/∂z = q = 5</text>
<text class="s ac" x="150" y="283" text-anchor="middle">∂q/∂x = 1</text>
<text class="s ac" x="150" y="348" text-anchor="middle">∂q/∂y = 1</text>
<text class="s m" x="20" y="428">node: adjoint ∂f/∂node · edge: local derivative</text>
<text class="s ok" x="20" y="450">∂f/∂x = 4 · 1 = 4, ∂f/∂z = 5</text>
</svg>
<figcaption>Forward fills the values; backward carries one seed number from the output and multiplies it by each local slope on the way to the inputs.</figcaption>
</figure>

## Universal pattern

Strip the names and every autodiff system is the same three-part machine:

1. **Values + graph.** Tensors (or scalars) plus a record of the ops that produced them: a define-by-run tape in PyTorch and TensorFlow eager, a traced program in JAX, plain Python objects in micrograd.
2. **Local derivative rules.** One per primitive op, written as a vector-Jacobian product (VJP) for reverse mode, a Jacobian-vector product (JVP) for forward mode. A handful of ops covers almost everything: add, multiply, matmul, exp, log, max, reshape, transpose, slice.
3. **An engine.** Topological order, a seed, accumulation at fan-in, and the returned vector of partials.

The differences between frameworks are packaging, not mathematics:

- **JVP vs VJP.** Forward mode computes `J·v` (one column per sweep). Reverse mode computes `vᵀ·J` (one row per sweep). For `f: Rⁿ → Rᵐ`, a full Jacobian costs `n` forward sweeps or `m` reverse sweeps.
- **Eager vs traced.** PyTorch records ops as they run; JAX traces a Python function into a program and then transforms it (`grad`, `jvp`, `vjp`, `vmap`, `jit` compose).
- **Dynamic vs static.** In eager mode the tape only contains the branches that actually ran, so data-dependent control flow is free. A traced/compiled graph must handle control flow explicitly.
- **Higher order.** The backward pass is itself composed of differentiable ops, so it can be differentiated again: Hessian-vector products come from composing forward and reverse mode (forward-over-reverse or reverse-over-forward) at a few times the cost of a gradient. A full Hessian is `n` such products.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="The Jacobian J is m by n, drawn here as a grid with 4 rows and 8 columns. Forward mode computes J times v, which fills one column per sweep, so 8 sweeps fill all of J. Reverse mode computes v transposed times J, which fills one row per sweep, so 4 sweeps fill all of J. For a scalar loss m is 1, so reverse mode needs one sweep.">
<text class="h" x="20" y="24">J is m × n: here 4 outputs, 8 inputs</text>
<rect class="bxa" x="80" y="60" width="20" height="80"/>
<path class="ln" d="M40,60 H200 V140 H40 Z"/>
<path class="gr" d="M60,60 V140 M80,60 V140 M100,60 V140 M120,60 V140 M140,60 V140 M160,60 V140 M180,60 V140"/>
<path class="gr" d="M40,80 H200 M40,100 H200 M40,120 H200"/>
<rect class="bxo" x="280" y="100" width="160" height="20"/>
<path class="ln" d="M280,60 H440 V140 H280 Z"/>
<path class="gr" d="M300,60 V140 M320,60 V140 M340,60 V140 M360,60 V140 M380,60 V140 M400,60 V140 M420,60 V140"/>
<path class="gr" d="M280,80 H440 M280,100 H440 M280,120 H440"/>
<text class="s ac" x="120" y="168" text-anchor="middle">forward: Jv</text>
<text class="s m" x="120" y="188" text-anchor="middle">one column per sweep</text>
<text class="s m" x="120" y="206" text-anchor="middle">8 sweeps for all of J</text>
<text class="s ok" x="360" y="168" text-anchor="middle">reverse: vᵀJ</text>
<text class="s m" x="360" y="188" text-anchor="middle">one row per sweep</text>
<text class="s m" x="360" y="206" text-anchor="middle">4 sweeps for all of J</text>
<text class="s ok" x="20" y="242">scalar loss: m = 1 → reverse needs just 1 sweep</text>
<text class="s m" x="20" y="264">n = 8 inputs, m = 4 outputs</text>
</svg>
<figcaption>Forward mode fills the Jacobian a column at a time, reverse mode a row at a time; a scalar loss has a single row, so one reverse sweep gets the whole gradient.</figcaption>
</figure>

## Automatic differentiation: how the machine actually does it

AD is not numerical differentiation and it is not symbolic differentiation. It differentiates the **executed program**, op by op, with exact local derivatives and the chain rule.

| | numerical | symbolic | automatic |
|---|---|---|---|
| what it differentiates | sampled values of f | an expression | the program that runs |
| result | approximation | exact formula | exact derivative of the program, up to floating point |
| cost | n + 1 evaluations (forward) | expression can blow up | a constant multiple of one evaluation |
| control flow, loops | works | hard | works (it follows what ran) |
| typical use | gradient checks | closed-form math | training, `grad`, `vjp` |

How an implementation actually does it:

- **Tracing or overloading.** Each tensor is either recorded as an op node (PyTorch, TF eager) or the function is traced into a program (JAX). Ops are the primitives; the graph is whatever ran.
- **VJP rules per op.** For `z = f(x)`: `x̄ += z̄ · J_f(x)`. For `C = A·B`: `Ā = C̄·Bᵀ`, `B̄ = Aᵀ·C̄`. For `y = exp(x)`: `x̄ += ȳ · y`. Each rule is a few lines; the hard part is bookkeeping and testing.
- **Topological order.** The engine sorts the graph so every node is processed after its consumers in the backward pass, and sums at fan-in.
- **Saved tensors.** The forward pass keeps the activations (or inputs) each VJP needs. That is the real memory cost: it grows with depth and batch size. **Checkpointing** recomputes segments in the backward pass instead of storing everything: `O(√n)` memory for `n` layers at the price of one extra forward pass (Chen, Xu, Zhang & Guestrin, 2016).
- **Higher order.** `create_graph=True` in PyTorch, or `grad(grad(f))` in JAX, differentiates the backward pass itself.

Concrete engines:

- **PyTorch.** Dynamic graph, define-by-run. `requires_grad=True` tensors record ops. `loss.backward()` runs reverse mode and **accumulates** into `.grad` (zero it each step). The graph is freed after backward unless `retain_graph=True`. `torch.no_grad()` and `inference_mode` skip recording (inference also skips version counters). `torch.autograd.grad` returns gradients without touching `.grad`. `gradcheck` compares against finite differences in float64.
- **TensorFlow.** `with tf.GradientTape() as tape:` records; `tape.gradient(y, x)` returns the gradient. By default a tape is non-persistent (one gradient per tape); only trainable variables are watched unless you call `tape.watch(x)`; a disconnected path returns `None`.
- **JAX.** Pure functions plus transforms: `jax.grad`, `jax.value_and_grad`, `jax.jvp`, `jax.vjp`, `jax.hessian`, `jax.vmap` (per-example gradients), `jax.jit`, `jax.checkpoint` (rematerialization). Arrays are immutable; the function is traced and the transform is applied to the trace.
- **micrograd** (Karpathy). A scalar `Value` with `data`, `grad` and a `_backward` closure. The engine is a topological sort and a loop calling `_backward` in reverse order. The pedagogical point: autograd is about a hundred lines; the tensor library is all the rest.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A two-layer network drawn as two columns. The forward column runs down: x with shape d, h = W1 x + b1 with shape h, a = relu(h) with shape h, y hat = W2 a with shape k, and the loss with shape 1. The backward column runs up: the seed 1, then d y hat with shape k, then da = W2 transpose d y hat with shape h, then dh = da times relu prime with shape h, then dx = W1 transpose dh with shape d. Side outputs are dW2 = d y hat a transpose with shape k by h, and dW1 = dh x transpose with shape h by d.">
<defs><marker id="bp83b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">forward ↓</text>
<text class="h" x="270" y="24">backward ↑</text>
<rect class="bx" x="20" y="40" width="190" height="34" rx="5"/><text class="mono" x="115" y="62" text-anchor="middle">x  (d)</text>
<rect class="bx" x="20" y="100" width="190" height="34" rx="5"/><text class="mono" x="115" y="122" text-anchor="middle">h = W1x + b1  (h)</text>
<rect class="bx" x="20" y="160" width="190" height="34" rx="5"/><text class="mono" x="115" y="182" text-anchor="middle">a = relu(h)  (h)</text>
<rect class="bx" x="20" y="220" width="190" height="34" rx="5"/><text class="mono" x="115" y="242" text-anchor="middle">ŷ = W2a  (k)</text>
<rect class="bx" x="20" y="280" width="190" height="34" rx="5"/><text class="mono" x="115" y="302" text-anchor="middle">L  (1)</text>
<rect class="bxa" x="270" y="40" width="190" height="34" rx="5"/><text class="mono" x="365" y="62" text-anchor="middle">dx = W1ᵀ dh  (d)</text>
<rect class="bxa" x="270" y="100" width="190" height="34" rx="5"/><text class="mono" x="365" y="122" text-anchor="middle">dh = da ⊙ relu'  (h)</text>
<rect class="bxa" x="270" y="160" width="190" height="34" rx="5"/><text class="mono" x="365" y="182" text-anchor="middle">da = W2ᵀ dŷ  (h)</text>
<rect class="bxa" x="270" y="220" width="190" height="34" rx="5"/><text class="mono" x="365" y="242" text-anchor="middle">dŷ  (k)</text>
<rect class="bxo" x="270" y="280" width="190" height="34" rx="5"/><text class="mono" x="365" y="302" text-anchor="middle">seed = 1</text>
<path class="ln" d="M115,74 V100" marker-end="url(#bp83b)"/>
<path class="ln" d="M115,134 V160" marker-end="url(#bp83b)"/>
<path class="ln" d="M115,194 V220" marker-end="url(#bp83b)"/>
<path class="ln" d="M115,254 V280" marker-end="url(#bp83b)"/>
<path class="lo" d="M365,280 V254" marker-end="url(#bp83b)"/>
<path class="lo" d="M365,220 V194" marker-end="url(#bp83b)"/>
<path class="lo" d="M365,160 V134" marker-end="url(#bp83b)"/>
<path class="lo" d="M365,100 V74" marker-end="url(#bp83b)"/>
<text class="s wa" x="270" y="152">dW1 = dh xᵀ  (h×d)</text>
<text class="s wa" x="270" y="272">dW2 = dŷ aᵀ  (k×h)</text>
<text class="s m" x="20" y="340">saved in forward: x, h, a → that is the memory cost</text>
</svg>
<figcaption>Every backward step is a VJP with the same shape as its forward value; parameter gradients are side outputs, and the forward activations must be kept.</figcaption>
</figure>

## What backprop does NOT do

- **It does not update the weights.** It returns `∂L/∂θ`; the optimizer (SGD, momentum, Adam) chooses the step. Backprop + loss + optimizer = training.
- **It does not check itself.** A wrong VJP, a detached tensor, an in-place op or a wrong index gives a wrong gradient with no error. `gradcheck` against finite differences in float64 is the check.
- **It does not handle non-differentiable points exactly.** ReLU at 0, `abs` at 0, ties in `max`: frameworks pick a convention (PyTorch uses 0 for `relu'(0)`), which is a subgradient or a heuristic, not a derivative.
- **It does not make the loss convex or find the global minimum.** It gives a local slope; gradient descent can still get stuck, oscillate or diverge.
- **It does not decide architecture, initialization, learning rate, batch size or data.**
- **It does not fix conditioning.** The gradient can be tiny in some directions and huge in others; that is the Hessian's spectrum, not a bug in the chain rule.
- **It does not include randomness for free.** Sampling needs the reparameterization trick (or a score-function estimator).
- **It does not differentiate through discrete choices.** `argmax`, sampling and hard attention have no gradient; straight-through estimators and policy gradients are different machinery.
- **It is not memory-free.** Activations are saved; deep nets pay for it, hence checkpointing.
- **It does not give uncertainty or error bars.**

## The gradient problem

The backward pass multiplies many Jacobians:

```
∂L/∂h₁ = J₂ᵀ · J₃ᵀ · … · J_Lᵀ · ∂L/∂h_L
```

Magnitudes multiply. If the typical singular value of a layer Jacobian is `σ`, the gradient scales like `σ^L`: `σ < 1` vanishes exponentially, `σ > 1` explodes.

- **Sigmoid:** `σ'(z) = σ(z)(1 − σ(z)) ≤ 0.25`. Twenty sigmoid layers give at most `0.25²⁰ ≈ 1e-12`: early layers get essentially no signal.
- **tanh:** derivative at most 1, and it saturates to 0 for large inputs.
- **ReLU:** derivative 0 or 1, so active paths do not shrink; but units can die, and the kinks give noisy ("shattered") gradients.
- **Symptoms:** early layers barely move, gradient norms shrink or spike, loss goes to NaN/inf.
- **Fixes:** residual connections (an identity path makes `J = I + small`, so the gradient has a route that does not shrink), normalization (batch/layer), good initialization (Xavier/He keep variance across layers), gating (an LSTM cell state has an additive path), gradient clipping for explosions, lower learning rate.
- **Diagnostics:** per-layer gradient norms, activation statistics, `gradcheck`, loss scale.

The Hessian view: vanishing and exploding gradients are ill-conditioning. Optimizers that use curvature or per-coordinate scaling (Adam) help, but they do not cure a badly conditioned problem.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A log-scale plot of the gradient scale against network depth for a stack of sigmoids. Each layer multiplies by at most 0.25, so at 10 layers the scale is about 1e-6 and at 20 layers about 1e-12. A straight line falls from 1 at layer 0 to 1e-12 at layer 20.">
<text class="h" x="20" y="24">sigmoid stack: at most 0.25 per layer</text>
<text class="s m" x="20" y="48">gradient scale (log)</text>
<path class="ln" d="M70,60 V250 H440"/>
<path class="ln" d="M70,60 h-5 M70,104 h-5 M70,148 h-5 M70,192 h-5 M70,236 h-5"/>
<text class="s mono m" x="62" y="64" text-anchor="end">1</text>
<text class="s mono m" x="62" y="108" text-anchor="end">1e-3</text>
<text class="s mono m" x="62" y="152" text-anchor="end">1e-6</text>
<text class="s mono m" x="62" y="196" text-anchor="end">1e-9</text>
<text class="s mono m" x="62" y="240" text-anchor="end">1e-12</text>
<text class="s mono m" x="70" y="268" text-anchor="middle">0</text>
<text class="s mono m" x="160" y="268" text-anchor="middle">5</text>
<text class="s mono m" x="250" y="268" text-anchor="middle">10</text>
<text class="s mono m" x="340" y="268" text-anchor="middle">15</text>
<text class="s mono m" x="430" y="268" text-anchor="middle">20</text>
<text class="s m" x="430" y="288" text-anchor="middle">layers</text>
<polyline class="lw" fill="none" points="70,60 160,104 250,148 340,192 430,236"/>
<circle class="fw" cx="70" cy="60" r="3"/>
<circle class="fw" cx="160" cy="104" r="3"/>
<circle class="fw" cx="250" cy="148" r="3"/>
<circle class="fw" cx="340" cy="192" r="3"/>
<circle class="fw" cx="430" cy="236" r="3"/>
<text class="s wa" x="260" y="140">10 layers: 0.25^10 ≈ 1e-6</text>
<text class="s wa" x="420" y="224" text-anchor="end">20 layers: 0.25^20 ≈ 1e-12</text>
</svg>
<figcaption>Multiplying a slope of at most 0.25 per sigmoid layer makes the gradient decay exponentially with depth on a log scale.</figcaption>
</figure>

## Key numbers

- Reverse mode: `m` sweeps for `m` outputs; a scalar loss is `m = 1`. Forward mode: `n` sweeps for `n` inputs.
- Cost of one reverse sweep: a small constant multiple of one forward pass (practically about 2–3× for loss plus gradient in a typical network).
- Finite differences: `n + 1` evaluations (forward), `2n` (central); best error about `1e-8` and `1e-11` in float64.
- Sigmoid derivative: at most `0.25`; `0.25²⁰ ≈ 1e-12`.
- Checkpointing: `O(√n)` memory for `n` layers with one extra forward pass (Chen et al. 2016).
- Jacobian by forward mode: `n` sweeps; by reverse mode: `m` sweeps. Hessian-vector product: a few times one gradient.

## Sources

- Rumelhart, Hinton & Williams, "Learning representations by back-propagating errors", *Nature* 323:533–536, 1986. https://doi.org/10.1038/323533a0
- Linnainmaa, "Taylor expansion of the accumulated rounding error", *BIT* 16:146–160, 1976; Werbos, "Beyond Regression" (Harvard thesis), 1974.
- Baydin, Pearlmutter, Radul & Siskind, "Automatic Differentiation in Machine Learning: a Survey", *JMLR* 18(153):1–43, 2018. https://jmlr.org/papers/v18/17-468.html
- Griewank & Walther, *Evaluating Derivatives*, SIAM, 2008.
- Chen, Xu, Zhang & Guestrin, "Training Deep Nets with Sublinear Memory Cost", 2016. https://arxiv.org/abs/1604.06174
- Pascanu, Mikolov & Bengio, "On the difficulty of training recurrent neural networks", 2013. https://arxiv.org/abs/1211.5063
- JAX autodiff cookbook: https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html
- PyTorch autograd mechanics: https://pytorch.org/docs/stable/notes/autograd.html
- TensorFlow automatic differentiation: https://www.tensorflow.org/guide/autodiff
- colah, "Calculus on Computational Graphs: Backpropagation": https://colah.github.io/posts/2015-08-Backprop/
- Karpathy, micrograd: https://github.com/karpathy/micrograd
