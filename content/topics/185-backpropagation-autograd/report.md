# 185 — Backpropagation & autograd

**Part:** 05 Deep Learning > Backpropagation, Gradient Flow & Normalization
**Status:** done
**Started:** 2026-12-21
**Method:** Read the section long read (`notes/backpropagation.html`) → search primary sources → cross-check facts in two or more sources → report

## What this topic is about

Backpropagation is reverse-mode automatic differentiation applied to a neural network's scalar loss. It answers one question for every parameter: if this parameter moves a little, how much does the loss move? Autograd is the software machinery that records the forward computation as a graph, then replays it backward, multiplying local derivatives by the chain rule.

The short version: backprop = the chain rule, run backward through a computational graph. One backward pass gives every weight its blame signal (its gradient) for about the cost of one more forward pass. That is why deep learning is possible (Rumelhart, Hinton & Williams 1986: https://doi.org/10.1038/323533a0; Baydin et al. 2018: https://www.jmlr.org/papers/volume18/17-468/17-468.pdf).

## Why This Matters — The Problem That Demands Backprop

Training a network means minimizing a scalar loss `L(θ)` over `θ ∈ Rⁿ`. Every first-order optimizer needs `∇L`. So the real question is not "how do we differentiate a function" but "how do we get `n` partial derivatives without paying `n` times".

The answer is a cost theorem, not a trick. For any function `f: Rⁿ → R` computed by a straight-line program, all `n` partial derivatives can be computed with at most a small constant multiple of the work of evaluating `f`, independent of `n` (Baur & Strassen 1983: https://doi.org/10.1016/0304-3975(83)90110-X; Griewank & Walther, *Evaluating Derivatives*). The constant is usually quoted as 4 (5 in Griewank's more conservative operation count). Reverse mode is the algorithm that attains this "cheap gradient principle".

This is the difference between a demo and a product. A 175-billion-parameter model needs a 175-billion-dimensional gradient at every step; any method whose cost scales with `n` is off the table by many orders of magnitude (Brown et al. 2020, GPT-3: https://arxiv.org/abs/2005.14165).

## The Brute Force Approach (And Why It Fails)

**Numerical differentiation.** Nudge one weight by a tiny `ε`, rerun the forward pass, divide the change in loss by `ε`:

```text
∂L/∂wᵢ ≈ (L(w + ε·eᵢ) − L(w)) / ε
```

That is one extra forward pass per parameter, so `n + 1` forward passes for the whole gradient. Worse, it is an approximation with two competing errors: truncation error falls as `ε` shrinks, while floating-point cancellation error grows as `ε` shrinks. For the forward difference the total error is roughly `ε_machine/ε + ε·|f''|`, minimized at `ε ≈ √ε_machine`, giving a best accuracy of only about `√ε_machine ≈ 10⁻⁸` in float64 (https://cs357.cs.illinois.edu/textbook/notes/finite-difference.html; https://aalexan3.math.ncsu.edu/articles/num_diff.pdf). Central differences do better (`ε^{1/3}`, error `ε^{2/3} ≈ 10⁻¹¹`) but cost two evaluations per parameter.

So numerical differentiation is slow *and* inaccurate. Its only remaining job in deep learning is **gradient checking**: compare a hand-written backward pass against finite differences on a small example (CS231n: https://cs231n.github.io/optimization-2/).

**Symbolic differentiation.** Apply derivative rules to the expression and simplify. The result is exact, but expressions swell: each chain-rule step can roughly double the expression size, so a 50-layer network produces a derivative expression large enough to choke a computer algebra system. It also has no answer for loops, branches or data-dependent control flow (Baydin et al. 2018; Speelpenning 1980: https://www.osti.gov/servlets/purl/5254402).

**Automatic differentiation (AD).** Neither of the above. AD does not build a derivative expression; it evaluates the derivative *values* by running the original program's elementary operations with derivative rules attached. It is exact to machine precision (it uses analytic local derivatives, not finite differences), it costs a small constant multiple of the function, and it handles loops and conditionals because it differentiates the program that actually ran (Baydin et al. 2018; Griewank & Walther).

## Forward Pass: Building Something to Backpropagate Through

The forward pass computes the prediction and, in an autograd system, records the graph. A tiny 2-2-1 network makes the arithmetic visible: two inputs, two ReLU hidden units, one sigmoid output, binary cross-entropy loss. Inputs `x₁ = 1.0`, `x₂ = 0.5`, target `y = 1`.

Parameters (nine: six weights, three biases):

```text
w₁₁ = 0.3   w₁₂ = 0.7   b₁ = 0.1     (→ h₁)
w₂₁ = −0.2  w₂₂ = 0.5   b₂ = 0.0     (→ h₂)
v₁ = 0.6    v₂ = −0.4   b₃ = 0.1     (→ output)
```

### Forward pass computation

Each hidden neuron computes a pre-activation (weighted sum plus bias), then applies ReLU:

```text
z₁ = w₁₁x₁ + w₁₂x₂ + b₁ = 0.3(1.0) + 0.7(0.5) + 0.1 = 0.75
z₂ = w₂₁x₁ + w₂₂x₂ + b₂ = −0.2(1.0) + 0.5(0.5) + 0.0 = 0.05
h₁ = ReLU(0.75) = 0.75
h₂ = ReLU(0.05) = 0.05
```

The output neuron combines them and squashes with a sigmoid:

```text
z₃ = v₁h₁ + v₂h₂ + b₃ = 0.6(0.75) + (−0.4)(0.05) + 0.1 = 0.53
ŷ  = σ(z₃) = 1 / (1 + e^(−0.53)) ≈ 0.6295
```

The pre-activations matter later: ReLU's derivative depends on the *sign of z*, and sigmoid's derivative is expressed through its output `ŷ`.

### Loss calculation

Binary cross-entropy measures the gap between the predicted probability and the target:

```text
L = −[y·log(ŷ) + (1−y)·log(1−ŷ)] = −log(0.6295) ≈ 0.4629   (when y = 1)
```

The network said 0.63 when the answer was 1. The loss is a single number, and the whole backward pass starts from it.

## The Chain Rule — Signal Through Stages

Think of a factory line. Station A shapes metal, B paints it, C labels it. A defective product comes out; how much would a small improvement in raw material help? Each station has an amplification factor, and the effects multiply: A amplifies ×2, B ×1, C ×0.5, so the whole line amplifies 2 × 1 × 0.5 = 1.

For three nested functions `output = f(g(h(x)))`:

```text
d(output)/dx = f′(g(h(x))) · g′(h(x)) · h′(x)
```

A neural network *is* such a composition: weighted sum, ReLU, weighted sum, sigmoid, loss. Each operation contributes a **local derivative**; the product of local derivatives along a path is the total derivative. That product is the gradient. Backprop is nothing more than evaluating this product from the output side, one node at a time (Goodfellow, Bengio & Courville, *Deep Learning*, §6.5: https://www.deeplearningbook.org/contents/mlp.html; CS231n: https://cs231n.github.io/optimization-2/).

When a variable feeds several downstream paths (a branch), the chain rule sums the contributions: `∂L/∂x = Σ_paths (∂L/∂outₚ)(∂outₚ/∂x)`. This is why autograd code uses `+=` and not `=` when depositing gradients, and why PyTorch's `.grad` accumulates between backward calls (https://docs.pytorch.org/docs/main/notes/autograd.html).

### Chain Rule and Gradient Flow

The gradient is a product of many factors, and products are fragile. If every layer multiplies the signal by 0.25 (the maximum slope of a sigmoid), four layers leave `0.25⁴ = 0.004` — 99.6% of the signal gone. Ten layers leave `0.25¹⁰ ≈ 10⁻⁶`. Early layers then learn almost nothing. This is the **vanishing gradient problem**, analyzed formally by Hochreiter (1991: https://www.bioinf.jku.at/publications/older/3804.pdf; summary: https://people.idsia.ch/~juergen/fundamentaldeeplearningproblem.html).

The mirror image is **exploding gradients**: factors above 1 compound, `2⁵⁰ ≈ 10¹⁵` after 50 layers, and updates blow up. Recurrent nets suffer both because backpropagation through time multiplies the same weight matrix at every step (Werbos 1990: https://ieeexplore.ieee.org/document/58337).

The fixes all attack the product: ReLU (derivative exactly 1 for positive units), careful initialization (Xavier/Glorot 2010: https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf; He et al. 2015: https://arxiv.org/abs/1502.01852), residual connections (derivative of `x + block(x)` w.r.t. `x` includes the identity term; He et al. 2015: https://arxiv.org/abs/1512.03385), normalization (Ioffe & Szegedy 2015: https://arxiv.org/abs/1502.03167), and gradient clipping (tames explosion, not vanishing). Topic 186 goes deeper.

## Backward Pass: Tracing the Blame

Start at the loss and walk backward, applying the chain rule at each operation. Every node receives an **upstream gradient** and multiplies it by its **local derivative** to produce the gradient for each input.

### Loss to output pre-activation

For BCE with sigmoid, the sigmoid derivative `ŷ(1−ŷ)` cancels against the cross-entropy derivative, leaving the famously clean error signal:

```text
∂L/∂z₃ = ŷ − y = 0.6295 − 1.0 = −0.3705
```

The sign is meaningful: the loss falls if `z₃` rises, because `ŷ` is too low when the target is 1.

### Output layer gradients

For `z₃ = v₁h₁ + v₂h₂ + b₃`, the local derivative with respect to a weight is the input wired to it:

```text
∂L/∂v₁ = (∂L/∂z₃)·h₁ = (−0.3705)(0.75)  = −0.2779
∂L/∂v₂ = (∂L/∂z₃)·h₂ = (−0.3705)(0.05)  = −0.0185
∂L/∂b₃ = (∂L/∂z₃)·1                     = −0.3705
```

Magnitudes carry intuition: `v₁` feeds the strongly active `h₁` and gets big blame; `v₂` feeds the nearly silent `h₂` and gets little.

### Error to the hidden layer

The same weights route the error signal backward:

```text
∂L/∂h₁ = (∂L/∂z₃)·v₁ = (−0.3705)(0.6)  = −0.2223
∂L/∂h₂ = (∂L/∂z₃)·v₂ = (−0.3705)(−0.4) = +0.1482
```

`h₂`'s gradient is positive because `v₂` is negative: a negative weight flips the blame sign. Weights route signals forward and blame backward.

### Through the ReLU gate

ReLU's derivative is 1 where `z > 0` and 0 otherwise. Both pre-activations were positive, so the gates are open:

```text
∂L/∂z₁ = ∂L/∂h₁ · 1 = −0.2223
∂L/∂z₂ = ∂L/∂h₂ · 1 = +0.1482
```

If `z₂` had been negative, `∂L/∂z₂` would be 0, every weight feeding that neuron would get zero gradient, and the neuron could never recover: the **dying ReLU** problem (Karpathy 2016: https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b).

### Hidden layer gradients

```text
∂L/∂w₁₁ = (∂L/∂z₁)·x₁ = −0.2223    ∂L/∂w₁₂ = (∂L/∂z₁)·x₂ = −0.1112    ∂L/∂b₁ = −0.2223
∂L/∂w₂₁ = (∂L/∂z₂)·x₁ = +0.1482    ∂L/∂w₂₂ = (∂L/∂z₂)·x₂ = +0.0741    ∂L/∂b₂ = +0.1482
```

One backward pass, nine gradients. The optimizer then does its own job: subtract `learning_rate × gradient` from each weight.

### The universal pattern

```text
gradient for a weight = (upstream error signal) × (input to that weight)
gradient for an input  = (upstream error signal) × (weight connecting to it)
```

For a batch of vectors this is `dW = g xᵀ` and `dx = Wᵀ g`; for a matrix product `Y = AB` it is `dA = G Bᵀ` and `dB = Aᵀ G`. The same rule, with each activation's local derivative inserted, covers convolution, recurrence, attention and normalization (Goodfellow et al. §6.5.6).

## Autograd: the Machinery Underneath

### Computational graphs

AD works on the computational graph of the program: a directed acyclic graph whose nodes are operations and whose edges are values flowing between them (Goodfellow et al. §6.5.1). In PyTorch, a tensor with `requires_grad=True` joins the graph; every result stores a `grad_fn` pointing at the operation that made it. The graph is rebuilt on every forward pass, which is what allows ordinary Python control flow to change the computation from iteration to iteration (https://docs.pytorch.org/docs/main/notes/autograd.html).

### Reverse mode vs forward mode

Both modes are AD; they differ in which direction derivatives propagate.

- **Forward mode (JVP)** pushes a tangent vector forward: seed one input, get the derivative of every output with respect to that input. Cost: one sweep per input, so `n` sweeps for a full gradient. Memory does not grow with depth, because nothing has to be stored for a later pass (https://docs.jax.dev/en/latest/301/cookbook.html).
- **Reverse mode (VJP)** pulls a cotangent vector backward: seed the single scalar output with 1, get the derivative with respect to every input in one sweep. Cost: one sweep per output, so one sweep for a scalar loss.

Neural nets have millions of inputs (parameters) and one output (loss), so reverse mode wins by a factor of `n` (Baydin et al. 2018; JAX docs). The price is memory: reverse mode must keep the forward values to compute local derivatives on the way back, so its memory grows with the depth of the graph.

### Vector–Jacobian products

The backward rule for an op never materializes the full Jacobian. Given `y = f(x)` with Jacobian `J = ∂y/∂x` and an upstream vector `v = ∂L/∂y`, it computes `vᵀJ = ∂L/∂x` directly: a vector–Jacobian product (VJP), also called the pullback. PyTorch's `backward()` is exactly this; for a non-scalar output you must supply the vector `v` yourself, and `torch.autograd.functional.vjp` exposes the product directly (https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html; https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html). JAX builds `vjp` as "linearize, then transpose" (https://docs.jax.dev/en/latest/301/cookbook.html).

### Topological order and accumulation

A node's backward may only run once all its consumers have deposited their contributions. The standard implementation topologically sorts the graph, seeds the output's gradient with 1, and calls each node's backward in reverse topological order. Karpathy's micrograd makes this explicit in about 100 lines: a `Value` object with `data`, `grad`, `_prev` and a `_backward` closure per operation, plus a depth-first topological sort (https://github.com/karpathy/micrograd; https://www.youtube.com/watch?v=VMj-3S1tku0).

### PyTorch specifics that bite

- `.grad` **accumulates**: each `backward()` adds to existing gradients. Forget `optimizer.zero_grad()` and gradients grow every batch (https://docs.pytorch.org/docs/main/notes/autograd.html).
- The graph is **freed after `backward()`** unless `retain_graph=True`; a second backward on the same graph errors.
- `create_graph=True` records the backward itself, enabling higher-order derivatives (Hessians, Hessian-vector products). `torch.autograd.grad` returns gradients instead of accumulating them into `.grad`.
- `torch.no_grad()` disables graph recording for inference; `.detach()` cuts one tensor off the graph while the rest keeps gradients (target networks, stop-gradient tricks).
- **In-place operations** on tensors needed by the backward pass can invalidate saved values; autograd raises an error when it detects this (https://discuss.pytorch.org/t/runtime-error-on-loss-backward-one-of-the-variables-needed-for-gradient-computation-has-been-modified-by-an-inplace-operation/121379).
- Forward mode is available too: `torch.func.jvp`, `torch.autograd.forward_ad`.

## Memory: The Hidden Cost, and Checkpointing

The backward pass needs the forward activations, so autograd trades memory for time: roughly one saved tensor per operation, `O(depth)` for a deep net, which in long-sequence models can exceed the weights themselves.

**Gradient checkpointing** stores only a few activations (checkpoints) and recomputes the rest from the nearest checkpoint during the backward pass. For an `n`-layer chain split into `√n` segments the memory is `O(√n)` at the cost of one extra forward pass (Chen, Xu, Zhang & Guestrin 2016: https://arxiv.org/abs/1604.06174). Their ImageNet experiment trains a 1000-layer ResNet with under 7 GB instead of 48 GB, measured about 30% extra runtime, and the extreme plan reaches `O(log n)` memory with `O(n log n)` recomputation (see also Griewank 1992: https://doi.org/10.1080/10556789208805505). PyTorch exposes it as `torch.utils.checkpoint`.

Optimal Jacobian accumulation is itself NP-complete in general (Naumann 2008: https://doi.org/10.1007/s10107-006-0042-z), which is why frameworks use heuristics and why checkpointing plans are hand-tuned heuristics too.

## What Backprop Does NOT Do

Three jobs are often misattributed to it (Goodfellow et al. §6.5; long read):

1. **It does not update weights.** It computes gradients; SGD, momentum, Adam and friends consume them. Backprop does not care which optimizer runs.
2. **It does not find a global minimum.** The loss is non-convex with saddles and plateaus; backprop only reports the local steepest direction.
3. **It does not choose an architecture.** It differentiates whatever differentiable graph exists.

The three-step dance is: forward pass (what the net does) → backward pass (how each weight contributed to the error) → optimizer step (how to fix it). Backprop is step 2, the whole job.

## History in One Paragraph

Forward-mode AD as a general method was described by Wengert (1964: https://dl.acm.org/doi/10.1145/355586.364791). Reverse mode was first written down by Seppo Linnainmaa in his 1970 master's thesis (in Finnish) and published in English in 1976; Paul Werbos's 1974 Harvard thesis ("Beyond Regression") cast it for ordered systems and later applied it to neural networks, calling it "dynamic feedback"; Bert Speelpenning's Jake (1980: https://www.osti.gov/servlets/purl/5254402) was the first fully automatic reverse-mode implementation from a general-purpose program. Rumelhart, Hinton and Williams (1986) popularized it for neural nets, with independent discoveries by Parker (1985) and LeCun (1988: https://new.math.uiuc.edu/MathMLseminar/seminarPapers/LeCunBackprop1988.pdf). The continuous-time ancestor is the adjoint method / Pontryagin maximum principle in control theory (Griewank 2012: https://www.maths.tcd.ie/EMIS/journals/DMJDMV/vol-ismp/52_griewank-andreas-b.pdf; Baydin et al. 2018; Schmidhuber's annotated history: https://arxiv.org/abs/2212.11279).

## Recall

1. Why is numerical differentiation impractical for training, and where is it still used?
2. Why does reverse mode need one sweep for a scalar loss while forward mode needs one per parameter?
3. In the 2-2-1 example, what is `∂L/∂z₃` and why is it so simple?
4. What is the universal pattern for a linear layer `z = Wx + b`?
5. What does checkpointing trade, and roughly how much?

<details><summary>Answers</summary>

1. It needs `n + 1` forward passes for `n` parameters and is only accurate to about `√ε_machine` (≈10⁻⁸ in float64) because of the truncation/round-off trade-off. It survives as gradient checking.
2. Reverse mode propagates from the single output and computes a VJP at each node, so all input derivatives arrive in one sweep. Forward mode propagates from one input at a time and needs `n` sweeps to fill the gradient.
3. `∂L/∂z₃ = ŷ − y = −0.3705`: for BCE with sigmoid, the sigmoid derivative `ŷ(1−ŷ)` cancels the denominators from the cross-entropy derivative.
4. Weight gradient = upstream gradient × input to the weight; input gradient = upstream gradient × weight. In matrix form `dW = g xᵀ`, `dx = Wᵀg` (and `dA = G Bᵀ`, `dB = AᵀG` for `Y = AB`).
5. It trades compute for memory: keep `√n` checkpoints and recompute segments during backward, giving `O(√n)` memory instead of `O(n)` for about one extra forward pass (measured ≈30% more runtime).

</details>

## Related on BackpropBytes

- [03 Backpropagation](../notes/backpropagation.html) — the long read of this section
- [051 — Gradient checking](051-gradient-checking.html)
- [045 — Context Managers — PyTorch's Train, Eval, and No-Grad](045-context-managers-pytorchs-train-eval-and-no-grad.html)
- [052 — Training loop stability](052-training-loop-stability.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
