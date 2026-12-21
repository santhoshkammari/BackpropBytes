# Optimization Algorithms & Schedules

## Idea
The optimizer picks the step direction. The schedule picks the step size over time. AdamW with linear warmup and cosine decay is the safe default for most tasks.

## Picture
```mermaid
flowchart LR
    accTitle: Optimization Algorithms & Schedules
    accDescr: Flowchart: Vanilla SGD one step, no memory; SGD + Momentum; Adagrad; RMSprop; Adam; AdamW; ...
  A["Vanilla SGD<br/>one step, no memory"] -->|"add velocity"| B["SGD + Momentum"]
  B -->|"per-parameter LR"| C["Adagrad"]
  C -->|"moving average of g squared"| D["RMSprop"]
  D -->|"momentum + adaptivity"| E["Adam"]
  E -->|"decoupled weight decay"| F["AdamW"]
  F --> G["Schedule: linear warmup"]
  G --> H["Cosine annealing"]
  H --> I["Flat minimum<br/>generalizes well"]
```

Train neural network = navigate rugged, high-dimensional loss landscape, find weights that generalize. SGD starts here: compute gradient, step. Momentum gives SGD memory; stops ravine bounce. Adam adapts separate learning rate for every parameter from running gradient stats; model converges without heroic LR tuning. AdamW fixes subtle but important weight decay bug in Adam; use this. For learning rate schedule, modern default: cosine annealing with linear warmup. Optimizer picks direction. Schedule controls stride length. **AdamW + cosine + warmup** handles 90% of cases.

Most people treat optimizer like dropdown menu: pick Adam, set `lr=1e-3`, move on. But gap between “model sort of converges” and “model converges to something that generalizes” lives in gradient steps and how you shrink them over time. Same architecture can produce wildly different test accuracy from optimizer and schedule choice.

Plan: start with simplest picture — loss function as terrain — then walk from vanilla SGD to modern AdamW + cosine + warmup recipe behind transformers and LLMs. Running example: tiny image classifier sorting cats, dogs, and birds. Start with toy 2-parameter model so landscape becomes visible. Scale up when intuition is solid.

**Before we start:** section assumes you already know what gradient is and how backpropagation computes it. If shaky, Chapter 2 (Calculus) and backpropagation section earlier in this book cover it. We won’t re-derive chain rule here.

Walk landscape.

### What We’ll Cover

- Loss landscape — terrain, valleys, flat beats sharp
- Vanilla SGD — simplest step
- SGD + Momentum — ball gets memory
- Adaptive revolution: Adagrad → RMSprop
- Adam — momentum plus adaptivity
- AdamW — default choice
- *Transition: direction to stride length*
- Learning rate schedules — why they matter
- Warmup — survive first steps
- Cosine annealing — modern default decay
- One-cycle policy — super-convergence
- Beyond defaults: LAMB, LARS, SWA
- Practical recipe
- Wrap-up & resources

## The Loss Landscape

Tiny model with two learnable weights, `w1` and `w2`, classifies images into cat, dog, or bird. **Loss function** — number telling you how wrong predictions are — forms surface above `(w1, w2)` plane. Every point on plane is different weight pair. Height is loss. Training means finding low point.

For two-parameter toy, you can plot surface directly. Looks like terrain — hills, valleys, saddle points, plateaus. **Saddle point** looks like minimum in one direction, maximum if you turn 90 degrees, like middle of horse saddle. Real networks have millions of parameters and absurdly high-dimensional terrain, but intuition transfers: optimizer is hiker navigating landscape, using different strategy to find low ground.

Key insight: **flat minima generalize better than sharp ones.** Flat minimum is wide valley — nudge weights slightly, like when evaluating on new data, and loss barely changes. Sharp minimum is narrow spike — perturb weights and loss shoots up. Much of optimizer and schedule design steers model toward wide, flat valleys. Momentum, mini-batch noise, and learning rate schedules help make this happen.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Two loss curves. A wide flat valley: moving the weight a little barely changes the loss. A narrow sharp valley: the same small move makes the loss shoot up."><title>Two loss curves. A wide flat valley: moving the weight a little barely changes the loss. A narrow sharp valley: the same small move makes the loss shoot up.</title><desc>Nudge the weights by the same small amount: a flat valley keeps the loss low, a sharp valley does not.</desc>
<defs><marker id="b0801a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">Flat minimum</text>
<text class="h" x="270" y="24">Sharp minimum</text>
<path class="ln" d="M30,42 V200 H230"/>
<path class="ln" d="M270,42 V200 H470"/>
<text class="s m" x="36" y="52">loss</text>
<text class="s m" x="276" y="52">loss</text>
<text class="s m" x="226" y="216" text-anchor="end">weight</text>
<text class="s m" x="466" y="216" text-anchor="end">weight</text>
<path class="la" d="M40,80 Q125,245 210,80"/>
<path class="la" d="M345,60 Q375,264 405,60"/>
<path class="gr dash" d="M125,162 V200 M149,156 V200"/>
<path class="gr dash" d="M375,162 V200 M399,97 V200"/>
<circle class="fa" cx="125" cy="162.5" r="4"/>
<circle class="fo" cx="149" cy="156" r="4"/>
<circle class="fa" cx="375" cy="162" r="4"/>
<circle class="fw" cx="399" cy="97" r="4"/>
<path class="lw" d="M412,160 V101" marker-end="url(#b0801a)"/>
<text class="s" x="137" y="214" text-anchor="middle">Δw</text>
<text class="s" x="387" y="214" text-anchor="middle">Δw</text>
<text class="s ok" x="30" y="240">same Δw: loss barely moves</text>
<text class="s wa" x="270" y="240">same Δw: loss shoots up</text>
</svg>
<figcaption>Nudge the weights by the same small amount: a flat valley keeps the loss low, a sharp valley does not.</figcaption>
</figure>

Landscape is **non-convex**. No clean march toward one global minimum. Many local minima. Many saddle points. Vast plateaus where gradient is nearly zero. Good news: in high dimensions, most local minima are roughly as good as global one. Bad news: saddle points and plateaus can trap naïve optimizer for thousands of steps. Motivation set. Start hiking.

## Vanilla SGD: The Simplest Step

**Stochastic Gradient Descent** is starting point for deep learning optimizers. Idea is simple: compute loss gradient for each weight on mini-batch, then step in opposite direction.

```python
# Vanilla SGD update for one parameter
theta = theta - lr * gradient
```

That’s whole algorithm. For cat/dog/bird classifier, each training step grabs mini-batch of 32 images, computes current loss, backpropagates for gradient on every weight, then nudges each weight downhill by `lr * gradient`.

It works. Models train this way. But watch vanilla SGD run and three problems appear fast.

First, **every parameter gets same learning rate**. Rarely activated early feature detector and heavily used final classifier weight get identical step size. Bad fit. Second, **ravine oscillation**: if loss surface is steep in one direction and shallow in another, SGD bounces across steep walls and crawls along valley floor. Third, **noise**. Mini-batch gradients are noisy estimates of true gradient. Vanilla SGD amplifies noise because it has no memory — each step starts from scratch, blind to previous steps.

Back to terrain analogy: vanilla SGD is hiker who checks slope under feet, takes one downhill step, forgets everything, repeats. No memory of travel direction. No sense of scale. Enough motivation for first big upgrade.

## SGD + Momentum: Giving the Ball a Memory

Replace forgetful hiker with heavy ball rolling downhill. Ball does not stop and re-evaluate every point — it builds speed in direction it keeps rolling. If terrain oscillates side-to-side, ball’s momentum cancels those jolts. If terrain slopes one way, ball accelerates.

That’s **momentum**. Add **velocity** vector `v` that stores exponential moving average of past gradients. Each step, velocity keeps fraction of old direction and adds new gradient.

```python
# SGD with momentum
v = momentum * v + gradient        # accumulate velocity
theta = theta - lr * v             # step using velocity, not raw gradient
```

`momentum` coefficient is usually `0.9`, so 90% of previous velocity survives. Effect on cat/dog/bird classifier is dramatic: where gradient keeps flipping sign, like ravine walls, velocity averages toward zero and damps oscillation. Where gradient points same way, like valley floor, velocity builds and speeds progress. On toy surface, momentum turns zigzag path into near-straight line toward minimum.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Contour lines of a long narrow valley. Vanilla SGD zigzags across the steep walls and moves slowly along the floor. SGD with momentum takes a smooth, almost straight path to the minimum."><title>Contour lines of a long narrow valley. Vanilla SGD zigzags across the steep walls and moves slowly along the floor. SGD with momentum takes a smooth, almost straight path to the minimum.</title><desc>Same narrow valley: plain SGD zigzags, while velocity averages out the side-to-side pushes and speeds up along the floor.</desc>
<defs><marker id="b0801b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0801c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Vanilla SGD</text>
<text class="h" x="260" y="24">SGD + momentum</text>
<ellipse class="gr" cx="130" cy="120" rx="100" ry="40"/><ellipse class="gr" cx="130" cy="120" rx="70" ry="28"/><ellipse class="gr" cx="130" cy="120" rx="42" ry="17"/><ellipse class="gr" cx="130" cy="120" rx="16" ry="6"/>
<ellipse class="gr" cx="370" cy="120" rx="100" ry="40"/><ellipse class="gr" cx="370" cy="120" rx="70" ry="28"/><ellipse class="gr" cx="370" cy="120" rx="42" ry="17"/><ellipse class="gr" cx="370" cy="120" rx="16" ry="6"/>
<line class="gr" x1="240" y1="40" x2="240" y2="222"/>
<path class="lw" d="M40,104 L52,148 L66,96 L80,146 L94,100 L108,138 L120,108 L128,122" marker-end="url(#b0801b)"/>
<path class="la" d="M280,104 C300,126 330,121 364,120" marker-end="url(#b0801c)"/>
<circle class="fo" cx="130" cy="120" r="4"/>
<circle class="fo" cx="370" cy="120" r="4"/>
<circle class="fm" cx="40" cy="104" r="3"/>
<circle class="fm" cx="280" cy="104" r="3"/>
<text class="s m" x="44" y="72">start</text>
<text class="s m" x="284" y="72">start</text>
<text class="s wa" x="130" y="190" text-anchor="middle">bounces across steep walls</text>
<text class="s wa" x="130" y="210" text-anchor="middle">crawls along the floor</text>
<text class="s ac" x="370" y="190" text-anchor="middle">zigzags cancel out</text>
<text class="s ac" x="370" y="210" text-anchor="middle">momentum = 0.9 keeps 90%</text>
</svg>
<figcaption>Same narrow valley: plain SGD zigzags, while velocity averages out the side-to-side pushes and speeds up along the floor.</figcaption>
</figure>

### Nesterov Accelerated Gradient

Yurii Nesterov added clever twist: don’t compute gradient at current position. First *look ahead* to where momentum would carry you. Compute gradient *there*.

```python
# Nesterov momentum (conceptual)
lookahead = theta - lr * momentum * v
gradient = compute_gradient(lookahead)
v = momentum * v + gradient
theta = theta - lr * v
```

Why help? Standard momentum can overshoot — ball rolls past minimum because velocity piled up. Nesterov says: peek ahead. If uphill coming, pull back. Result: corrective, anticipatory step. Improvement over standard momentum is usually small but consistent. PyTorch makes it one flag:

```python
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.1, momentum=0.9, nesterov=True
)
```

SGD with momentum, Nesterov or not, remains workhorse for vision models. Many ResNet and EfficientNet papers use SGD+momentum with carefully tuned learning rate schedule. It often finds flatter minima than Adam-family optimizers, which often means better generalization. Catch: LR schedule tuning takes effort. High reward. High effort. That trade-off pushed next optimizer wave.

**Limitation that motivates what’s next:** momentum fixes oscillation, but every parameter still gets same learning rate. Parameter hit by large, frequent gradients and parameter seeing tiny, rare gradients both step by `lr`. We need per-parameter adaptation.

## The Adaptive Revolution: From Adagrad to RMSprop

In 2011, John Duchi and collaborators published **Adagrad** (Adaptive Gradient). Big idea: no single global learning rate. Use *per-parameter* learning rate that adapts from that parameter’s gradient history.

Adagrad accumulates *sum* of squared gradients for each parameter in variable `G`. Update divides learning rate by `√G`:

```python
# Adagrad (conceptual, one parameter)
G = G + gradient ** 2
theta = theta - (lr / (sqrt(G) + epsilon)) * gradient
```

For cat/dog/bird classifier, imagine two parameters: one in final dense layer seeing strong gradients every batch, one in early convolutional filter activating only on rare edge patterns. Adagrad gives first parameter small effective LR because `G` is huge.

Second parameter gets large effective LR because `G` is small. Optimizer automatically gives more learning to parameters that need it. Big win for sparse problems — NLP embeddings and recommender systems.

But Adagrad has fatal flaw: `G` only grows. Sum never resets. Over training, `G` gets bigger, effective learning rate shrinks toward zero, optimizer almost stops learning. For dense networks trained many epochs, this breaks things.

Geoffrey Hinton proposed fix in 2012, in unpublished Coursera lecture. Canonical reference for **RMSprop** is lecture slides, not peer-reviewed paper. Fix: don’t sum squared gradients forever. Use **exponential moving average** of squared gradients. Recent history matters more. Old history fades.

```python
# RMSprop (conceptual, one parameter)
G = decay * G + (1 - decay) * gradient ** 2
theta = theta - (lr / (sqrt(G) + epsilon)) * gradient
```

With `decay = 0.99`, gradients from 500 steps ago barely matter in `G`. Effective learning rate can rise again if recent gradients get smaller. Dying-LR problem solved. RMSprop became default adaptive optimizer for a while and still appears in reinforcement learning codebases and RNN training. Next optimizer combined both ideas seen so far — momentum and per-parameter adaptivity — into one algorithm.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Effective learning rate over training steps. Adagrad's rate keeps falling toward zero. RMSprop's rate falls, then rises again when recent gradients get small."><title>Effective learning rate over training steps. Adagrad's rate keeps falling toward zero. RMSprop's rate falls, then rises again when recent gradients get small.</title><desc>Adagrad divides by a sum that never shrinks, so its step dies; RMSprop forgets old gradients, so its step can recover.</desc>
<text class="s m" x="56" y="34">effective LR</text>
<path class="ln" d="M50,40 V210 H462"/>
<text class="s m" x="462" y="228" text-anchor="end">step</text>
<line class="gr dash" x1="290" y1="44" x2="290" y2="210"/>
<text class="s m" x="296" y="58">recent grads small</text>
<path class="lw dash" d="M56,60 C120,140 250,185 455,196"/>
<path class="la" d="M56,60 C100,130 170,150 290,150 C330,150 350,95 455,88"/>
<text class="s ac" x="455" y="80" text-anchor="end">rises again</text>
<text class="s wa" x="455" y="186" text-anchor="end">→ 0</text>
<path class="lw dash" d="M50,248 H80"/>
<text class="s" x="88" y="252">Adagrad: G = sum of all g², only grows</text>
<path class="la" d="M50,268 H80"/>
<text class="s" x="88" y="272">RMSprop: G = moving average, old g² fades</text>
</svg>
<figcaption>Adagrad divides by a sum that never shrinks, so its step dies; RMSprop forgets old gradients, so its step can recover.</figcaption>
</figure>

## Adam: Momentum Meets Adaptivity

Adam (Adaptive Moment Estimation, Kingma & Ba 2014) is probably most used optimizer in deep learning history. Important part is *why* it works, not memorizing four math lines. Build it from pieces we already have.

Adam tracks two quantities for every parameter. **First moment** `m` is exponential moving average of gradient itself — momentum piece. It tells you recent gradient *direction*. **Second moment** `v` is exponential moving average of *squared* gradient — RMSprop piece. It tells you recent gradient *magnitude* for that parameter.

```python
# Adam update (simplified, one parameter)
m = beta1 * m + (1 - beta1) * gradient        # first moment (momentum)
v = beta2 * v + (1 - beta2) * gradient ** 2   # second moment (RMSprop)

# Bias correction
m_hat = m / (1 - beta1 ** t)
v_hat = v / (1 - beta2 ** t)

theta = theta - lr * m_hat / (sqrt(v_hat) + epsilon)
```

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Adam data flow: the gradient feeds two moving averages, m for direction and v for size. Both get bias correction. The step divides m_hat by the square root of v_hat."><title>Adam data flow: the gradient feeds two moving averages, m for direction and v for size. Both get bias correction. The step divides m_hat by the square root of v_hat.</title><desc>One gradient feeds two running averages: m says which way, v says how big; dividing by √v gives each weight its own step size.</desc>
<defs><marker id="b0801d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="170" y="12" width="140" height="36" rx="6"/><text x="240" y="35" text-anchor="middle">gradient g</text>
<path class="la" d="M210,48 L130,86" marker-end="url(#b0801d)"/>
<path class="la" d="M270,48 L350,86" marker-end="url(#b0801d)"/>
<rect class="bx" x="20" y="88" width="210" height="52" rx="6"/>
<text class="s mono" x="125" y="109" text-anchor="middle">m = β₁·m + (1−β₁)·g</text>
<text class="s m" x="125" y="129" text-anchor="middle">direction, β₁ = 0.9</text>
<rect class="bx" x="250" y="88" width="210" height="52" rx="6"/>
<text class="s mono" x="355" y="109" text-anchor="middle">v = β₂·v + (1−β₂)·g²</text>
<text class="s m" x="355" y="129" text-anchor="middle">size, β₂ = 0.999</text>
<path class="ln" d="M125,140 V162" marker-end="url(#b0801d)"/>
<path class="ln" d="M355,140 V162" marker-end="url(#b0801d)"/>
<rect class="bx" x="40" y="164" width="170" height="34" rx="6"/>
<text class="s mono" x="125" y="186" text-anchor="middle">m_hat = m/(1−β₁^t)</text>
<rect class="bx" x="270" y="164" width="170" height="34" rx="6"/>
<text class="s mono" x="355" y="186" text-anchor="middle">v_hat = v/(1−β₂^t)</text>
<path class="la" d="M125,198 L205,232" marker-end="url(#b0801d)"/>
<path class="la" d="M355,198 L275,232" marker-end="url(#b0801d)"/>
<rect class="bxo" x="90" y="234" width="300" height="36" rx="6"/>
<text class="s mono" x="240" y="257" text-anchor="middle">θ ← θ − lr·m_hat/(√v_hat + ε)</text>
<text class="s wa" x="125" y="298" text-anchor="middle">large v: smaller step</text>
<text class="s ok" x="355" y="298" text-anchor="middle">small v: bigger step</text>
</svg>
<figcaption>One gradient feeds two running averages: m says which way, v says how big; dividing by √v gives each weight its own step size.</figcaption>
</figure>

Division by `√v` creates per-parameter magic. Parameters receiving large, frequent gradients build large `v`, which *shrinks* effective step size. Optimizer moves cautiously on already well-constrained weights. Parameters with rare or small gradients keep small `v`, so effective step size gets *larger*. Optimizer explores harder where signal is weak. That automatic per-parameter LR scaling is why Adam often converges faster than SGD with less tuning.

### Bias Correction: The Startup Fix

Both `m` and `v` start at zero. In first few steps, both are biased toward zero because history is tiny. Without correction, effective learning rate early in training would be too small and model would barely move.

Bias correction term `m / (1 - β₁^t)` fixes this. At step `t=1` with `β₁=0.9`, denominator is `1 - 0.9 = 0.1`, so `m` gets multiplied by 10×. By step `t=20`, correction is tiny. Startup fix. Matters early. Fades fast.

### The Default Hyperparameters

Original paper proposed defaults that survived a decade of scrutiny:

- `β₁ = 0.9` — momentum decay for the first moment
- `β₂ = 0.999` — decay for the second moment (slower, so the magnitude estimate is more stable)
- `ε = 1e-8` — prevents division by zero
- `lr = 0.001` — starting point; almost always needs a schedule on top

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

**The fine-tuning trap:** Adam’s default LR of `1e-3` is for training from scratch. If you fine-tune pretrained model, like BERT for text classification or pretrained ResNet for cat/dog/bird classifier, `1e-3` can blast pretrained weights out of good loss-landscape region. Use `1e-5` to `5e-5` for fine-tuning. Wrong LR can make fine-tuned model worse than frozen pretrained one.

**Limitation:** Adam combines momentum and adaptivity well, but subtle problem remains in how it interacts with regularization. Next stop: optimizer you should use.

## AdamW: What You Should Actually Use

AdamW is not “Adam with weight decay added on.” It fixes real bug in how original Adam handles regularization. Difference matters.

### The Bug in Adam + L2

Weight decay is standard regularization: penalize large weights by adding term proportional to weight magnitude to loss, pushing weights smaller. In vanilla SGD, weight decay and L2 regularization are mathematically equivalent — adding `λ · θ²` to loss produces gradient term `2λθ`, which matches directly shrinking each weight by fraction `λ` each step.

But in Adam, equivalence breaks. If you implement weight decay as L2 regularization, weight decay gradient `2λθ` flows through Adam’s adaptive mechanism — it gets divided by `√v` like everything else. Result: parameters with large accumulated squared gradients, large `v`, get *weaker* weight decay. Regularization stops being uniform. Large weights in high-gradient regions escape penalty. Optimizer fights regularizer.

### The Fix: Decoupled Weight Decay

Loshchilov and Hutter (2019) proposed clean fix: apply weight decay *directly to weights*, completely outside gradient-based update. Keep it out of moments. Keep adaptive scaling away from it.

```python
# Adam + L2 (the broken way)
gradient = gradient + weight_decay * theta     # decay inside gradient
m = beta1 * m + (1 - beta1) * gradient        # decay pollutes moments
v = beta2 * v + (1 - beta2) * gradient ** 2
theta = theta - lr * m_hat / (sqrt(v_hat) + eps)

# AdamW (the correct way)
m = beta1 * m + (1 - beta1) * gradient        # clean gradient only
v = beta2 * v + (1 - beta2) * gradient ** 2
theta = theta - lr * m_hat / (sqrt(v_hat) + eps)   # adaptive step
theta = theta - lr * weight_decay * theta           # decay applied separately
```

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Left, Adam plus L2: the decay term joins the gradient, goes through the moments and is divided by the square root of v. Right, AdamW: the clean gradient goes through Adam, and the decay shrinks the weights in a separate step."><title>Left, Adam plus L2: the decay term joins the gradient, goes through the moments and is divided by the square root of v. Right, AdamW: the clean gradient goes through Adam, and the decay shrinks the weights in a separate step.</title><desc>The only change is where the decay goes: inside the gradient (scaled by √v) or applied straight to the weights.</desc>
<defs><marker id="b0801e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="24" text-anchor="middle">Adam + L2</text>
<text class="h" x="360" y="24" text-anchor="middle">AdamW</text>
<line class="gr" x1="240" y1="10" x2="240" y2="308"/>
<rect class="bxw" x="30" y="44" width="180" height="34" rx="6"/><text class="s" x="120" y="66" text-anchor="middle">g + λ·θ</text><path class="ln" d="M120,78 V94" marker-end="url(#b0801e)"/><rect class="bx" x="30" y="96" width="180" height="34" rx="6"/><text class="s" x="120" y="118" text-anchor="middle">moments m, v</text><path class="ln" d="M120,130 V146" marker-end="url(#b0801e)"/><rect class="bxw" x="30" y="148" width="180" height="34" rx="6"/><text class="s" x="120" y="170" text-anchor="middle">÷ (√v + ε)</text><path class="ln" d="M120,182 V198" marker-end="url(#b0801e)"/><rect class="bx" x="30" y="200" width="180" height="34" rx="6"/><text class="s" x="120" y="222" text-anchor="middle">update θ</text>
<rect class="bxa" x="270" y="44" width="180" height="34" rx="6"/><text class="s" x="360" y="66" text-anchor="middle">g only</text><path class="ln" d="M360,78 V94" marker-end="url(#b0801e)"/><rect class="bx" x="270" y="96" width="180" height="34" rx="6"/><text class="s" x="360" y="118" text-anchor="middle">moments m, v</text><path class="ln" d="M360,130 V146" marker-end="url(#b0801e)"/><rect class="bx" x="270" y="148" width="180" height="34" rx="6"/><text class="s" x="360" y="170" text-anchor="middle">÷ (√v + ε)</text><path class="ln" d="M360,182 V198" marker-end="url(#b0801e)"/><rect class="bx" x="270" y="200" width="180" height="34" rx="6"/><text class="s" x="360" y="222" text-anchor="middle">update θ</text><path class="ln" d="M360,234 V250" marker-end="url(#b0801e)"/><rect class="bxo" x="270" y="252" width="180" height="34" rx="6"/><text class="s" x="360" y="274" text-anchor="middle">θ −= lr·λ·θ</text>
<text class="s wa" x="120" y="270" text-anchor="middle">decay is divided by √v:</text>
<text class="s wa" x="120" y="288" text-anchor="middle">large-v weights escape it</text>
<text class="s ok" x="360" y="308" text-anchor="middle">same shrink for all weights</text>
</svg>
<figcaption>The only change is where the decay goes: inside the gradient (scaled by √v) or applied straight to the weights.</figcaption>
</figure>

Code difference looks tiny — one moved line. Training effect is not tiny. With AdamW, regularization does what you intend: it pushes *all* weights toward zero uniformly, regardless of gradient history. Model generalizes better because regularization stays consistent.

```python
# AdamW in PyTorch — this should be your default
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.01    # typical range: 0.01 to 0.1
)
```

If someone says “Adam” in modern context, they usually mean AdamW. It is default optimizer for transformers, large language models, and most modern architectures. Virtually every GPT, BERT, and Vision Transformer paper uses AdamW. Use `torch.optim.AdamW`, not `torch.optim.Adam`.

## Learning Rate Schedules: Why They Matter

Optimizer gives *direction* of step. **Learning rate schedule** controls *how far* you step, and how distance changes during training. Wrong schedule is common reason model trains but fails to generalize.

Back to hiking analogy. Early in training, you are on high plateau — random weights, terrible loss, need big strides to get somewhere useful. Late in training, you are near good valley — big strides overshoot and bounce off walls. You need tiny steps into flat bottom.

Fixed learning rate is compromise that is almost never optimal. Set it high for early progress and you overshoot later. Set it low for precise convergence and first 80% of training is wasted. Learning rate schedule automates transition: large steps early, small steps later.

Schedule is not nice-to-have. Schedule is load-bearing infrastructure. Break it into pieces.

## Warmup: Surviving the First Few Steps

First training steps are ugly. Weights are randomly initialized, so gradients are mostly noise in arbitrary directions. If you use Adam, moment estimates `m` and `v` start at zero and have not converged yet — bias correction helps, but estimates are still unreliable. If you use batch normalization, running statistics are not stable yet.

Large steps on garbage gradients cause early training instability: loss spikes, NaNs appear, model sometimes never recovers. **Linear warmup** fixes this: start with very small learning rate and linearly ramp to target LR over set number of steps.

```python
warmup_steps = 1000
target_lr = 1e-3

for step in range(total_steps):
    if step < warmup_steps:
        lr = target_lr * (step / warmup_steps)
    else:
        lr = decay_schedule(step)   # cosine, step decay, etc.

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
```

At step 0, LR is almost zero. At step 500, it is half target. At step 1000, it reaches full target LR, then decay schedule takes over. Ramp gives Adam’s moment estimates time to become useful, gives batch norm statistics time to stabilize, and stops one garbage gradient from causing irreversible damage.

Typical warmup length is **5–10% of total training steps**. For 100-epoch ImageNet run, that is roughly 5 epochs. For transformer fine-tuning, maybe 500–2000 steps. Warmup is especially critical for transformer architectures — attention mechanism is sensitive to initialization, and large early learning rates can collapse attention weights. Original “Attention Is All You Need” paper used warmup for reason. Every major LLM training run since followed.

## Cosine Annealing: The Modern Default

After warmup, you need decay strategy for learning rate. Most popular modern choice is **cosine annealing**: LR follows cosine curve from peak value down to minimum, often near zero.

Formula is straightforward. If `t` is current step and `T` is total number of steps:

```python
# Cosine annealing formula
lr_t = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * t / T))
```

At `t=0`, cosine is 1, so `lr_t = lr_max`. At `t=T`, cosine is −1, so `lr_t = lr_min`. Between them, decay stays smooth and spends more time at moderate learning rates than at either extreme.

Why does this beat older step decay, dropping LR by 10× at fixed epoch milestones? Step decay creates discontinuities — model cruises at one LR, then rug gets pulled. Training dynamics change abruptly, and first few epochs after drop often get wasted while optimizer re-adjusts. Cosine annealing avoids these shocks. Curve stays smooth, model spends more time at intermediate learning rates where updates still matter, and gentle tail gives many steps to settle into flat region of landscape.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Learning rate over training. A short linear warmup ramps up to the peak. Cosine decay then falls smoothly to the floor. Step decay, drawn dashed, holds flat and then drops by ten times at fixed points."><title>Learning rate over training. A short linear warmup ramps up to the peak. Cosine decay then falls smoothly to the floor. Step decay, drawn dashed, holds flat and then drops by ten times at fixed points.</title><desc>Warmup ramps up, then cosine glides down; step decay holds flat and then drops the rug in sudden 10× falls.</desc>
<text class="s m" x="56" y="34">learning rate</text>
<path class="ln" d="M50,40 V222 H462"/>
<text class="s m" x="462" y="240" text-anchor="end">step</text>
<text class="s m" x="44" y="64" text-anchor="end">max</text>
<text class="s m" x="44" y="222" text-anchor="end">min</text>
<path class="lw dash" d="M90,60 H210 V204 H330 V218 H450"/>
<path class="la" d="M50,220 L90,60"/>
<path class="la" d="M90,60.0 L105,60.7 L120,62.7 L135,66.0 L150,70.6 L165,76.3 L180,83.1 L195,90.9 L210,99.5 L225,108.8 L240,118.6 L255,128.7 L270,139.0 L285,149.3 L300,159.4 L315,169.2 L330,178.5 L345,187.1 L360,194.9 L375,201.7 L390,207.4 L405,212.0 L420,215.3 L435,217.3 L450,218.0"/>
<line class="gr dash" x1="90" y1="56" x2="90" y2="222"/>
<text class="s ac" x="96" y="250">warmup: 5–10% of steps</text>
<text class="s ac" x="290" y="118">cosine: smooth</text>
<text class="s wa" x="218" y="150">step decay:</text>
<text class="s wa" x="218" y="168">sudden ÷10</text>
</svg>
<figcaption>Warmup ramps up, then cosine glides down; step decay holds flat and then drops the rug in sudden 10× falls.</figcaption>
</figure>

```python
# Cosine annealing in PyTorch
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_epochs,   # one full cosine half-cycle
    eta_min=1e-6          # floor LR
)

for epoch in range(total_epochs):
    train_one_epoch(model, optimizer)
    scheduler.step()
```

### Cosine with Warm Restarts

Variant worth knowing: **cosine annealing with warm restarts** (SGDR, Loshchilov & Hutter 2017). LR decays near zero on cosine curve, then *snaps back* to initial LR and decays again. Each restart is deliberate shock that can help optimizer escape local minimum. Later cycles are often longer, like doubling period each time, giving model more time to converge.

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,       # steps in the first cycle
    T_mult=2      # each subsequent cycle is 2x longer
)
```

Warm restarts are less common than plain cosine in transformer training, but they appear in vision tasks and ensemble methods where you want diverse models from different restart points.

## One-Cycle Policy: Super-Convergence

Leslie Smith’s **one-cycle policy** is more aggressive schedule built on counterintuitive insight: **high learning rate in middle of training acts like regularizer.** High LR stops model from settling into sharp minima too early. It forces more exploration of loss landscape and favors wide, flat valleys that generalize better.

Schedule has three phases: ramp LR from small value to high peak, hold near peak briefly, then anneal it down to value much smaller than start. Momentum cycles inversely — high momentum when LR is low, low momentum when LR is high — because high LR already gives lots of exploration, and extra momentum can turn that into instability.

```python
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=0.01,
    total_steps=total_steps,
    pct_start=0.3,         # 30% of training is the warmup ramp
    anneal_strategy='cos'  # cosine decay after the peak
)

# CRITICAL: step per batch, not per epoch
for batch in train_loader:
    loss = train_step(model, batch, optimizer)
    scheduler.step()
```

**Gotcha that bites everyone once:** `OneCycleLR` counts steps per *batch*. If you call `scheduler.step()` per epoch instead, schedule stretches across whole run, LR peak arrives at wrong time, and performance quietly drops. Bug does not crash. Bug gives mediocre results. You blame model.

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="One-cycle schedule over batch steps. The learning rate ramps up to max_lr 0.01 at 30 percent of steps, then anneals with a cosine to a value far below the start. Momentum moves the other way: lowest when the learning rate is highest."><title>One-cycle schedule over batch steps. The learning rate ramps up to max_lr 0.01 at 30 percent of steps, then anneals with a cosine to a value far below the start. Momentum moves the other way: lowest when the learning rate is highest.</title><desc>LR climbs to its peak at 30% of the batch steps and then anneals; momentum mirrors it.</desc>
<text class="s m" x="56" y="34">learning rate</text>
<path class="ln" d="M50,40 V222 H462"/>
<path class="la" d="M50,200.0 L60,197.6 L70,190.6 L80,179.5 L90,165.0 L100,148.1 L110,130.0 L120,111.9 L130,95.0 L140,80.5 L150,69.4 L160,62.4 L170,60.0 L182,60.7 L193,62.7 L205,65.9 L217,70.5 L228,76.1 L240,82.8 L252,90.5 L263,99.0 L275,108.2 L287,117.8 L298,127.8 L310,138.0 L322,148.2 L333,158.2 L345,167.8 L357,177.0 L368,185.5 L380,193.2 L392,199.9 L403,205.5 L415,210.1 L427,213.3 L438,215.3 L450,216.0"/>
<line class="gr dash" x1="170" y1="44" x2="170" y2="316"/>
<text class="s ac" x="178" y="52">max_lr = 0.01</text>
<text class="s" x="58" y="100">ramp up</text>
<text class="s" x="330" y="112">cosine anneal</text>
<text class="s m" x="56" y="250">momentum</text>
<path class="ln" d="M50,256 V316 H462"/>
<path class="lo" d="M50,266.0 L60,266.7 L70,268.7 L80,271.9 L90,276.0 L100,280.8 L110,286.0 L120,291.2 L130,296.0 L140,300.1 L150,303.3 L160,305.3 L170,306.0 L182,305.8 L193,305.3 L205,304.5 L217,303.3 L228,301.9 L240,300.1 L252,298.2 L263,296.0 L275,293.7 L287,291.2 L298,288.6 L310,286.0 L322,283.4 L333,280.8 L345,278.3 L357,276.0 L368,273.8 L380,271.9 L392,270.1 L403,268.7 L415,267.5 L427,266.7 L438,266.2 L450,266.0"/>
<text class="s ok" x="200" y="262">high LR, low momentum</text>
<text class="s m" x="170" y="334" text-anchor="middle">pct_start = 0.3</text>
<text class="s wa" x="462" y="350" text-anchor="end">x-axis = batches, not epochs</text>
</svg>
<figcaption>LR climbs to its peak at 30% of the batch steps and then anneals; momentum mirrors it.</figcaption>
</figure>

Smith found that one-cycle policy can reach same final accuracy in far fewer epochs, a phenomenon he called **super-convergence**. It pairs especially well with SGD+momentum. High-LR phase does something similar to large-batch training — it smooths loss landscape from optimizer’s view and biases trajectory toward flat minima.

## Beyond the Defaults: LAMB, LARS, and SWA

Three more optimizers worth knowing, even if you do not use them daily.

**LARS** (Layer-wise Adaptive Rate Scaling) and **LAMB** (Layer-wise Adaptive Moments optimizer for Batch training) solve specific problem: with very large batch sizes in distributed training, effective learning rate becomes too aggressive for some layers and too timid for others. LARS, used with SGD, and LAMB, used with Adam, compute separate trust ratio for each layer, scaling learning rate by ratio of layer weight norm to gradient norm. This keeps relative update magnitude consistent across layers regardless of batch size. Google’s BERT famously used LAMB on batches of 65,536 sequences. If you are not doing large-batch distributed training, you usually do not need these. But they appear in large-scale ML system design interviews.

**Stochastic Weight Averaging (SWA)** takes different path. Instead of optimizing harder, it averages weights from multiple late-training points. Idea comes from flat minima principle: average of several points near minimum likely lands closer to *center* of flat region than any single point. In practice, train normally until LR has decayed a lot, then keep training with constant or cyclical LR while maintaining running average of weights. At end, use averaged weights for inference.

```python
# SWA in PyTorch (built-in support)
from torch.optim.swa_utils import AveragedModel, SWALR

swa_model = AveragedModel(model)
swa_scheduler = SWALR(optimizer, swa_lr=0.05)

for epoch in range(swa_start, total_epochs):
    train_one_epoch(model, optimizer)
    swa_model.update_parameters(model)
    swa_scheduler.step()

# After training: update batch norm stats for swa_model
torch.optim.swa_utils.update_bn(train_loader, swa_model)
```

SWA is cheap: no extra optimizer state, minimal compute overhead. It can improve generalization by 0.5–1.5% on vision tasks. Good interview topic. Good last-mile performance trick.

## The Practical Recipe

After theory, here is practical default. Recipe works for vast majority of tasks. You will see it in most modern codebases.

```python
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

model = YourModel()
optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

# With warmup
warmup_steps = int(0.05 * total_steps)   # 5% warmup

for step in range(total_steps):
    if step < warmup_steps:
        lr_scale = step / warmup_steps
        for pg in optimizer.param_groups:
            pg['lr'] = 1e-3 * lr_scale

    loss = train_step(model, batch, optimizer)

    if step >= warmup_steps:
        scheduler.step()
```

That is AdamW + cosine annealing + linear warmup. It handles 90% of cases. For remaining 10%, use domain-specific adjustments:

**Computer vision from scratch** (ResNets, ConvNets): SGD + momentum (0.9) + Nesterov, LR=0.1, cosine annealing. Vision has decades of SGD tuning recipes, and SGD still often wins on generalization for these architectures. Weight decay around 1e-4.

**Computer vision fine-tuning** (pretrained backbone + new head): AdamW, LR=1e-4 to 5e-5, linear decay or short cosine. Pretrained weights are already good, so use gentle updates. Consider differential learning rates — lower LR for early layers, higher for new head.

**NLP and Transformers**: AdamW, LR=1e-4 to 5e-4, cosine decay with linear warmup (5–10% of total steps). This matches original BERT recipe. It barely changed since.

**LLM pre-training**: AdamW, LR around 3e-4, cosine decay to 10% of peak, 2000-step warmup. β₂ is sometimes lowered to 0.95 for stability with very long sequences. Weight decay 0.1.

**Quick prototyping**: Adam, even plain Adam is fine, LR=1e-3, no schedule. Get something running. Validate data pipeline and architecture. Optimize training recipe later.

**The checkpoint gotcha:** When resuming training from checkpoint, you *must* save and restore optimizer state (`optimizer.state_dict()`) and scheduler state (`scheduler.state_dict()`) along with model weights. If you load only model weights, Adam’s moment estimates reset to zero, scheduler restarts from step 0, warmup runs again, and training quality silently degrades. Model still trains. Model is worse. You may not notice until evaluation.

### The LR Finder

Before committing to learning rate, find good starting point empirically. Leslie Smith’s LR finder (2017) works like this: start with tiny LR, train for one epoch while exponentially increasing LR each batch, and record loss at each step. Plot loss versus LR on log scale. Ideal LR is where loss is **decreasing fastest** — steepest downward slope — not where loss reaches minimum. Minimum usually means LR is already too high for stable long-term training. Steepest descent marks most efficient learning zone.

```python
def lr_finder(model, train_loader, optimizer, criterion,
              lr_start=1e-7, lr_end=10, num_steps=100):
    lrs, losses = [], []
    lr_mult = (lr_end / lr_start) ** (1 / num_steps)
    lr = lr_start

    model.train()
    data_iter = iter(train_loader)

    for step in range(num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)
        x, y = batch
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

        lrs.append(lr)
        losses.append(loss.item())
        lr *= lr_mult

        if step > 0 and loss.item() > 4 * min(losses):
            break

    return lrs, losses
```

Run this. Plot with `plt.plot(lrs, losses); plt.xscale('log')`. Look for steepest downhill segment. That is your learning rate neighborhood.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="LR finder plot: loss against learning rate on a log scale from 1e-7 to 10. Loss is flat at first, then drops steeply, reaches a minimum, then shoots up. Pick the steepest drop, not the minimum."><title>LR finder plot: loss against learning rate on a log scale from 1e-7 to 10. Loss is flat at first, then drops steeply, reaches a minimum, then shoots up. Pick the steepest drop, not the minimum.</title><desc>Raise the LR every batch and watch the loss: the steepest downhill part marks a good LR, the bottom is already too far.</desc>
<defs><marker id="b0801f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0801g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="56" y="34">loss</text>
<path class="ln" d="M50,40 V210 H460"/>
<text class="s mono" x="50" y="228" text-anchor="middle">1e-7</text>
<text class="s mono" x="150" y="228" text-anchor="middle">1e-5</text>
<text class="s mono" x="250" y="228" text-anchor="middle">1e-3</text>
<text class="s mono" x="350" y="228" text-anchor="middle">1e-1</text>
<text class="s mono" x="450" y="228" text-anchor="middle">10</text>
<text class="s m" x="460" y="250" text-anchor="end">learning rate (log scale)</text>
<path class="la" d="M50,72 C130,72 170,74 200,86 C235,100 255,160 285,178 C305,190 325,190 345,176 C365,160 380,110 392,52"/>
<circle class="fo" cx="248" cy="140" r="5"/>
<circle class="fw" cx="320" cy="186" r="5"/>
<path class="lo" d="M196,150 L240,142" marker-end="url(#b0801f)"/>
<text class="s ok" x="190" y="164" text-anchor="end">steepest drop:</text>
<text class="s ok" x="190" y="182" text-anchor="end">pick here</text>
<text class="s wa" x="320" y="204" text-anchor="middle">minimum: already too high</text>
<text class="s wa" x="400" y="60">stop: loss</text>
<text class="s wa" x="400" y="78">&gt; 4 × min</text>
</svg>
<figcaption>Raise the LR every batch and watch the loss: the steepest downhill part marks a good LR, the bottom is already too far.</figcaption>
</figure>

## Recall
1. What are the three problems of vanilla SGD?
2. Why does Adagrad stop learning on long runs, and how does RMSprop fix it?
3. What is the bug in Adam + L2 regularization, and how does AdamW fix it?
4. Why do you need warmup at the start of training?
5. With `OneCycleLR`, how often must you call `scheduler.step()`?

<details><summary>Answers</summary>

1. Every parameter gets the same learning rate; it oscillates across ravines; it amplifies mini-batch noise because it has no memory of past steps.
2. Adagrad sums squared gradients forever, so `G` only grows and the effective LR shrinks toward zero. RMSprop uses an exponential moving average of squared gradients, so old history fades.
3. With L2, the decay term `2λθ` goes through Adam's adaptive scaling (divided by `√v`), so parameters with large gradient history get weaker decay. AdamW applies weight decay directly to the weights, outside the moments.
4. At the start, weights are random, gradients are mostly noise, Adam's moment estimates are not reliable, and BatchNorm statistics are not stable. Large steps on these gradients cause loss spikes and NaNs.
5. Once per batch, not once per epoch. Stepping per epoch stretches the schedule and quietly lowers performance.

</details>

## Related on BackpropBytes
- [143 — Prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
