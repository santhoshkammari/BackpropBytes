# ML Optimization

## Idea
Training is walking downhill on a loss landscape in fog. This section builds the modern optimizer stack step by step: gradient descent, mini-batches, learning rate, momentum, Adam and AdamW, schedules, and clipping.

## Picture
```mermaid
flowchart LR
    accTitle: ML Optimization
    accDescr: Flowchart: Loss function; Gradient via backpropagation; Gradient descent step; Mini-batch SGD; Momentum and Nesterov; AdaGrad, RMSprop; ...
  L["Loss function"] --> G["Gradient via backpropagation"]
  G --> GD["Gradient descent step"]
  GD --> MB["Mini-batch SGD"]
  MB --> M["Momentum and Nesterov"]
  M --> AD["AdaGrad, RMSprop"]
  AD --> A["Adam"]
  A --> AW["AdamW: decoupled weight decay"]
  AW --> S["Warmup plus cosine schedule"]
  S --> C["Gradient clipping"]
  C --> R["Full training recipe"]
```

**TL;DR:** Optimization makes model learn — loss defines what "wrong" means, gradient descent finds parameter values that minimize it. Learning rate matters most. SGD noisy, but noise helps. Momentum smooths chaos. Adam adapts learning rates per-parameter; practical default for almost everything. AdamW fixes Adam weight decay bug. Learning rate schedules (warmup + cosine decay) and gradient clipping complete modern recipe. Backpropagation powers all of it by making gradient computation feasible.

Every call to `optimizer.step()` runs full optimization algorithm. No intuition, no chance when training fails to converge. This section builds intuition from ground up.

Optimization in machine learning finds best parameter values for model. Formalized before ML in operations research and numerical analysis. Modern deep learning mix — stochastic gradient descent, momentum, adaptive learning rates — came together around 2012–2015. Today, engine behind neural networks, language models, recommendation systems learning from data.

## What Does "Wrong" Mean? The Loss Function

Imagine model predicting house prices. One input — square footage. One output — price. Model simple: multiply square footage by *w* (**weight**), add *b* (**bias**), get prediction.

```python
predicted_price = w * square_footage + b
```

*w* and *b* random now. Model says 1,500 sqft house costs $47. Wrong. Question: *how* wrong? Need number capturing wrongness. That number is **loss** — single value measuring distance between predictions and reality. Common choice: **mean squared error**. Take difference between each prediction and actual price, square it (negative and positive errors no longer cancel), average across houses.

```python
# Our tiny dataset: 3 houses
actual_prices  = [300_000, 450_000, 200_000]
predicted      = [47, 47, 47]       # random initial predictions

# Mean squared error
errors_squared = [(300000-47)**2, (450000-47)**2, (200000-47)**2]
loss = sum(errors_squared) / 3      # a very large number
```

Loss enormous. Good. Model knows nothing yet. Optimization goal: find *w* and *b* values making this number as small as possible. That's whole game. Every optimizer, training loop, convergence curve chases smaller loss.

## The Foggy Landscape

Mental image that makes this click: loss as physical terrain. Every *w*, *b* combination is point on vast landscape. *Height* at that point is loss. High ground means bad predictions. Valleys mean good ones. Deepest valley is best model can do.

Now imagine standing on this landscape in thick fog. Can't see valleys. Can't see horizon. Can feel slope under boots — ground tilts left and slightly down. That's all you get.

So take step downhill. Feel slope again. Take another step. Keep going. Eventually reach valley. Not deepest valley on whole landscape, but valley. Loss drops. Model improves.

That's gradient descent. Whole idea. Keep this foggy landscape in mind, because terrain gets weird — saddle points, narrow ravines, flat plateaus. Core rule stays same: feel slope, step downhill.

## Feeling the Slope: The Gradient

Slope under your feet has technical name: **gradient**. Vector — one number per parameter — telling you steepest *uphill* direction. For house-price model with two parameters (*w* and *b*), gradient has two components: how loss changes when you nudge *w*, and how loss changes when you nudge *b*.

Those individual numbers are **partial derivatives**. Partial derivative of loss with respect to *w* answers one question: "If I increase *w* a tiny amount, does loss go up or down, and by how much?" If answer is "up by lot," decrease *w*. If "down by little," increase it gently.

Gradient bundles partial derivatives into one uphill arrow. We want *downhill*, so we move opposite way — *negative* gradient.

```python
# For our 2-parameter model:
# gradient = [∂L/∂w, ∂L/∂b]
#
# ∂L/∂w answers: "how does the loss change when I wiggle w?"
# ∂L/∂b answers: "how does the loss change when I wiggle b?"
#
# We step in the OPPOSITE direction:
# w_new = w - step_size * ∂L/∂w
# b_new = b - step_size * ∂L/∂b
```

Partial derivative notation looks scarier than concept. Concept simple: wiggle one knob, see what happens to loss. That's partial derivative.

## Taking a Step: The Update Rule

With gradient in hand, update is almost boring:

```text
θ = θ - α * ∇L(θ)

# θ = all parameters (w and b in our case)
# α = learning rate (how big a step)
# ∇L(θ) = gradient of loss with respect to θ (the slope)
```

That single line is gradient descent. Every optimizer — SGD, Adam, AdaGrad, all of them — is variation on this theme. They compute some version of "which direction is downhill" and take some version of "step that way." Difference is how they estimate direction and choose step size.

Watch it work on house-price model. Simplify to one parameter — weight *w* — and use toy loss where best value is *w* = 150.

```python
import numpy as np

# Toy: loss = (w - 150)^2, minimum at w = 150
def loss(w):
    return (w - 150) ** 2

def gradient(w):
    return 2 * (w - 150)

w = 0.0          # start with a terrible guess
alpha = 0.1      # learning rate

for step in range(8):
    grad = gradient(w)
    w = w - alpha * grad
    print(f"Step {step}: w = {w:.1f}, loss = {loss(w):.0f}")

# Step 0: w = 30.0,  loss = 14400
# Step 1: w = 54.0,  loss = 9216
# Step 2: w = 73.2,  loss = 5898
# Step 3: w = 88.6,  loss = 3775
# Step 4: w = 100.8, loss = 2416
# ...converging toward 150
```

Each step, loss drops. Gradient says "you're too low, go up," and we go up. Closer to 150, gradient gets smaller (slope flattens), so steps shrink naturally. Rolling into valley. Slowing down.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Gradient descent on loss (w minus 150) squared with learning rate 0.1. Starting at w 0, the steps go to 30, 54, 73.2, 88.6 and 100.8, getting shorter as the slope flattens near the minimum at w 150."><title>Gradient descent on loss (w minus 150) squared with learning rate 0.1. Starting at w 0, the steps go to 30, 54, 73.2, 88.6 and 100.8, getting shorter as the slope flattens near the minimum at w 150.</title><desc>Each step moves w downhill toward 150; steps get shorter on their own because the gradient shrinks.</desc>
<defs><marker id="b0406a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">loss = (w − 150)², α = 0.1</text>
<path class="ln" d="M50,40 V240 H460"/>
<text class="s m" x="44" y="56" text-anchor="end" transform="rotate(-90 44 56)">loss</text>
<path class="ln" d="M50,50 Q250,290 450,210"/>
<path class="la" d="M54.1,54.4 L104.6,108.9" marker-end="url(#b0406a)"/>
<path class="la" d="M114.5,118.7 L151.9,151.0" marker-end="url(#b0406a)"/>
<path class="la" d="M162.9,159.7 L189.8,178.3" marker-end="url(#b0406a)"/>
<path class="la" d="M201.7,185.7 L220.1,195.9" marker-end="url(#b0406a)"/>
<path class="la" d="M232.6,202.2 L244.4,207.4" marker-end="url(#b0406a)"/>
<circle class="fa" cx="50.0" cy="50.0" r="4.5"/>
<circle class="fa" cx="110.0" cy="114.8" r="4.5"/>
<circle class="fa" cx="158.0" cy="156.3" r="4.5"/>
<circle class="fa" cx="196.4" cy="182.8" r="4.5"/>
<circle class="fa" cx="227.1" cy="199.8" r="4.5"/>
<circle class="fa" cx="251.7" cy="210.7" r="4.5"/>
<circle class="fo" cx="350" cy="230" r="6"/>
<text class="s ok" x="350" y="216" text-anchor="middle">min</text>
<path class="ln" d="M50.0,240 V245"/>
<text class="s" x="50.0" y="258" text-anchor="middle">0</text>
<path class="ln" d="M110.0,240 V245"/>
<text class="s" x="110.0" y="274" text-anchor="middle">30</text>
<path class="ln" d="M158.0,240 V245"/>
<text class="s" x="158.0" y="258" text-anchor="middle">54</text>
<path class="ln" d="M196.4,240 V245"/>
<text class="s" x="196.4" y="274" text-anchor="middle">73.2</text>
<path class="ln" d="M227.1,240 V245"/>
<text class="s" x="227.1" y="258" text-anchor="middle">88.6</text>
<path class="ln" d="M251.7,240 V245"/>
<text class="s" x="251.7" y="274" text-anchor="middle">100.8</text>
<path class="ln" d="M350.0,240 V245"/>
<text class="s ok" x="350.0" y="258" text-anchor="middle">150</text>
<text class="s m" x="460" y="258" text-anchor="end">w</text>
<text class="s ac" x="260" y="110">steps shrink as</text>
<text class="s ac" x="260" y="128">the slope flattens</text>
</svg>
<figcaption>Each step moves w downhill toward 150; steps get shorter on their own because the gradient shrinks.</figcaption>
</figure>

## How Much Data Per Step? Batch, Stochastic, Mini-batch

Toy example had 3 houses. Gradient was cheap. Real datasets have millions of examples. Computing exact gradient over all of them for every step is like surveying whole mountainside before one step. Accurate. Painfully slow.

This tension — gradient accuracy vs compute cost per step — creates three gradient descent flavors.

**Batch gradient descent** uses every training example to compute one gradient, then takes one step. Gradient is as accurate as dataset allows. Path downhill is smooth and predictable. But with 10 million examples, one step costs 10 million calculations. Then repeat. Impractical for large datasets.

**Stochastic gradient descent** (SGD) goes opposite direction. Pick one random training example, compute gradient from that example, take step. Gradient estimate is terrible — one house barely represents whole market. Path downhill looks drunk. But you take N steps per pass through data instead of one.

Surprising part: **noise helps**. Single-sample gradient is inaccurate, yes, but inaccuracy acts like random jostling. It kicks optimizer out of shallow valleys and past saddle points where clean exact gradient might settle. Noise is feature, not bug. We'll revisit this with sharp and flat minima.

**Mini-batch gradient descent** is practical middle ground. Grab random batch of *B* examples (usually 32 to 512), compute gradient from that batch, take step. Estimate is much better than single sample, cost stays manageable, GPUs process batches efficiently. This is what people actually use. When paper or codebase says "SGD," it usually means mini-batch SGD with batch size 32 to 256.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Three paths to the lowest loss. Batch uses all N examples for 1 smooth step per pass. SGD uses 1 example, takes N noisy steps per pass. Mini-batch uses B examples, takes N over B fairly smooth steps per pass."><title>Three paths to the lowest loss. Batch uses all N examples for 1 smooth step per pass. SGD uses 1 example, takes N noisy steps per pass. Mini-batch uses B examples, takes N over B fairly smooth steps per pass.</title><desc>More examples per step give a cleaner path but fewer steps per pass; mini-batch sits in the middle.</desc>
<defs><marker id="b0406b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="85" y="28" text-anchor="middle">Batch</text>
<text class="h" x="240" y="28" text-anchor="middle">SGD</text>
<text class="h" x="395" y="28" text-anchor="middle">Mini-batch</text>
<ellipse class="gr" cx="85" cy="100" rx="60" ry="40"/><ellipse class="gr" cx="85" cy="100" rx="38" ry="25"/><ellipse class="gr" cx="85" cy="100" rx="16" ry="10"/>
<ellipse class="gr" cx="240" cy="100" rx="60" ry="40"/><ellipse class="gr" cx="240" cy="100" rx="38" ry="25"/><ellipse class="gr" cx="240" cy="100" rx="16" ry="10"/>
<ellipse class="gr" cx="395" cy="100" rx="60" ry="40"/><ellipse class="gr" cx="395" cy="100" rx="38" ry="25"/><ellipse class="gr" cx="395" cy="100" rx="16" ry="10"/>
<circle class="fo" cx="85" cy="100" r="4"/><circle class="fo" cx="240" cy="100" r="4"/><circle class="fo" cx="395" cy="100" r="4"/>
<path class="la" d="M35,78 Q62,84 78,97" marker-end="url(#b0406b)"/>
<path class="la" d="M190,78 L210,114 L206,82 L224,116 L222,88 L231,106" marker-end="url(#b0406b)"/>
<path class="la" d="M345,78 L360,92 L366,84 L378,98 L384,92 L390,98" marker-end="url(#b0406b)"/>
<text class="s" x="85" y="168" text-anchor="middle">uses all N</text>
<text class="s" x="240" y="168" text-anchor="middle">uses 1 example</text>
<text class="s" x="395" y="168" text-anchor="middle">uses B = 32–512</text>
<text class="s" x="85" y="188" text-anchor="middle">1 step / pass</text>
<text class="s" x="240" y="188" text-anchor="middle">N steps / pass</text>
<text class="s" x="395" y="188" text-anchor="middle">N/B steps / pass</text>
<text class="s wa" x="85" y="210" text-anchor="middle">smooth, slow</text>
<text class="s wa" x="240" y="210" text-anchor="middle">noisy, cheap</text>
<text class="s ok" x="395" y="210" text-anchor="middle">what people use</text>
<text class="s m" x="20" y="244">Rings: equal-loss lines. Center dot: lowest loss.</text>
</svg>
<figcaption>More examples per step give a cleaner path but fewer steps per pass; mini-batch sits in the middle.</figcaption>
</figure>

```python
# What "training" actually looks like
for epoch in range(num_epochs):
    for batch_X, batch_y in random_batches(X, y, batch_size=64):
        gradient = compute_gradient(batch_X, batch_y, θ)
        θ = θ - α * gradient
```

Batch size controls tradeoff. Larger batches give cleaner gradient estimates and better GPU efficiency. Smaller batches add more noise, which often improves generalization. Right answer depends, but 32 to 256 is sweet spot for most tasks.

## The Learning Rate: One Number to Rule Them All

If you tune one hyperparameter, tune learning rate. Nothing else close.

Learning rate α controls step size for each update. Most consequential number in training config. Get it wrong, nothing else matters.

Set it too high, overshoot valley. Loss stops decreasing — oscillates wildly or explodes to infinity. Terminal fills with `NaN`. Set it too low, crawl forward so slowly training takes days instead of hours, and never escape mediocre valley because you lack energy to cross ridge to better one.

```python
# Too high — the optimizer overshoots and diverges
w = 5.0
for step in range(5):
    w = w - 1.1 * (2 * w)  # α = 1.1
    print(f"Step {step}: w = {w:.1f}")
# w: 5.0 → -6.0 → 7.2 → -8.6 → 10.4   (exploding!)

# Too low — barely moves
w = 5.0
for step in range(5):
    w = w - 0.001 * (2 * w)  # α = 0.001
    print(f"Step {step}: w = {w:.4f}")
# w: 5.0 → 4.990 → 4.980 → 4.970 → 4.960  (glacial)

# Sweet spot
w = 5.0
for step in range(5):
    w = w - 0.3 * (2 * w)  # α = 0.3
    print(f"Step {step}: w = {w:.3f}")
# w: 5.0 → 2.0 → 0.8 → 0.32 → 0.128       (converging!)
```

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Three runs from w equals 5 on loss w squared. Learning rate 1.1 flips sign and grows: 5, minus 6, 7.2, minus 8.6, 10.4. Learning rate 0.001 barely moves: 5 to 4.96. Learning rate 0.3 shrinks toward 0: 5, 2, 0.8, 0.32, 0.128."><title>Three runs from w equals 5 on loss w squared. Learning rate 1.1 flips sign and grows: 5, minus 6, 7.2, minus 8.6, 10.4. Learning rate 0.001 barely moves: 5 to 4.96. Learning rate 0.3 shrinks toward 0: 5, 2, 0.8, 0.32, 0.128.</title><desc>Same start, three step sizes: too big flips past 0 and grows, too small barely moves, right size shrinks toward 0.</desc>
<text class="h" x="100" y="24" text-anchor="middle">α = 1.1</text>
<text class="h" x="250" y="24" text-anchor="middle">α = 0.001</text>
<text class="h" x="400" y="24" text-anchor="middle">α = 0.3</text>
<text class="s wa" x="100" y="44" text-anchor="middle">explodes</text>
<text class="s m" x="250" y="44" text-anchor="middle">crawls</text>
<text class="s ok" x="400" y="44" text-anchor="middle">converges</text>
<path class="gr" d="M40,130 H160 M190,130 H310 M340,130 H460"/>
<path class="ln" d="M40,60 V200 M190,60 V200 M340,60 V200"/>
<text class="s m" x="36" y="134" text-anchor="end">0</text>
<path class="lw" d="M44,100 L72,166 L100,86.8 L128,181.6 L156,67.6"/>
<circle class="fw" cx="44" cy="100" r="3.5"/><circle class="fw" cx="72" cy="166" r="3.5"/><circle class="fw" cx="100" cy="86.8" r="3.5"/><circle class="fw" cx="128" cy="181.6" r="3.5"/><circle class="fw" cx="156" cy="67.6" r="3.5"/>
<text class="s wa" x="156" y="60" text-anchor="end">10.4</text>
<text class="s wa" x="128" y="198" text-anchor="middle">−8.6</text>
<path class="ln" d="M194,100 L222,100.1 L250,100.1 L278,100.2 L306,100.2"/>
<circle class="fm" cx="194" cy="100" r="3.5"/><circle class="fm" cx="222" cy="100.1" r="3.5"/><circle class="fm" cx="250" cy="100.1" r="3.5"/><circle class="fm" cx="278" cy="100.2" r="3.5"/><circle class="fm" cx="306" cy="100.2" r="3.5"/>
<text class="s m" x="306" y="90" text-anchor="end">4.96</text>
<path class="lo" d="M344,100 L372,118 L400,125.2 L428,128.1 L456,129.2"/>
<circle class="fo" cx="344" cy="100" r="3.5"/><circle class="fo" cx="372" cy="118" r="3.5"/><circle class="fo" cx="400" cy="125.2" r="3.5"/><circle class="fo" cx="428" cy="128.1" r="3.5"/><circle class="fo" cx="456" cy="129.2" r="3.5"/>
<text class="s ok" x="456" y="148" text-anchor="end">0.128</text>
<text class="s m" x="44" y="96" text-anchor="start">5</text>
<text class="s m" x="100" y="222" text-anchor="middle">steps 0 → 4</text>
<text class="s m" x="250" y="222" text-anchor="middle">steps 0 → 4</text>
<text class="s m" x="400" y="222" text-anchor="middle">steps 0 → 4</text>
<text class="s" x="20" y="252">Value of w; the best w is 0 (faint line).</text>
</svg>
<figcaption>Same start, three step sizes: too big flips past 0 and grows, too small barely moves, right size shrinks toward 0.</figcaption>
</figure>

Useful deep learning folklore: Andrej Karpathy used `3e-4` (0.0003) as default Adam learning rate so often that community started calling it "Karpathy constant." Not magic — empirically strong starting point across surprising range of architectures. For SGD with momentum, common starting point is around `0.1`, then decay during training.

> **💡 The Learning Rate Finder**
>
> Practical trick: train one epoch while exponentially increasing learning rate from tiny (1e-7) to huge (10). Plot loss vs learning rate. Loss drops, hits minimum, then explodes. Pick learning rate at steepest descent — about one order of magnitude below explosion point. Takes minutes. Saves hours of guessing.

## Momentum: The Heavy Ball

Vanilla SGD has annoying habit. Loss landscape often looks like long valley — steep walls, gentle floor slope. SGD oscillates across steep walls while crawling along valley floor. Energy wasted bouncing sideways instead of rolling forward.

Picture heavy ball rolling downhill. In directions where gravity keeps pulling same way (valley floor), ball builds speed — it accelerates. In directions with back-and-forth pushes (valley walls), pushes cancel and oscillations dampen.

**Momentum** captures this idea. Instead of stepping only from today's gradient, keep running average — **velocity** — accumulating past gradients:

```python
v = 0            # velocity, same shape as parameters
β = 0.9          # momentum coefficient

for batch_X, batch_y in batches:
    g = compute_gradient(batch_X, batch_y, θ)
    v = β * v + g           # 90% old velocity + new gradient
    θ = θ - α * v           # step using velocity, not raw gradient
```

Coefficient β is usually 0.9, so velocity is roughly exponential moving average of last 10 gradients. Consistent gradients build speed. Oscillating gradients cancel. Same physics as low-pass filter — smooth noise, pass signal.

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="A long narrow valley seen from above. Plain SGD zigzags across the steep walls and moves slowly along the floor. SGD with momentum averages the gradients, so the side pushes cancel and it rolls along the floor to the minimum."><title>A long narrow valley seen from above. Plain SGD zigzags across the steep walls and moves slowly along the floor. SGD with momentum averages the gradients, so the side pushes cancel and it rolls along the floor to the minimum.</title><desc>Seen from above: momentum keeps the steady downhill part of the gradient and cancels the back-and-forth part.</desc>
<defs><marker id="b0406c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0406d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Plain SGD</text>
<ellipse class="gr" cx="260" cy="86" rx="220" ry="48"/><ellipse class="gr" cx="260" cy="86" rx="150" ry="32"/><ellipse class="gr" cx="260" cy="86" rx="80" ry="16"/>
<circle class="fo" cx="260" cy="86" r="5"/>
<path class="lw" d="M60,56 L80,116 L100,60 L120,110 L140,66 L160,104 L180,74" marker-end="url(#b0406c)"/>
<text class="s wa" x="20" y="156">bounces across the walls, crawls along the floor</text>
<text class="h" x="20" y="188">Momentum: v = β·v + g</text>
<ellipse class="gr" cx="260" cy="250" rx="220" ry="48"/><ellipse class="gr" cx="260" cy="250" rx="150" ry="32"/><ellipse class="gr" cx="260" cy="250" rx="80" ry="16"/>
<circle class="fo" cx="260" cy="250" r="5"/>
<path class="lo" d="M60,220 C100,268 150,254 252,251" marker-end="url(#b0406d)"/>
<text class="s ok" x="20" y="318">side pushes cancel, speed builds along the floor</text>
</svg>
<figcaption>Seen from above: momentum keeps the steady downhill part of the gradient and cancels the back-and-forth part.</figcaption>
</figure>

Heavy-ball analogy comes back. It connects momentum, Nesterov, eventually Adam — all variants of "what if ball were smarter?"

## Nesterov: Looking Before You Leap

Standard momentum computes gradient at current position, then applies velocity. **Nesterov accelerated gradient** flips order: first step in direction of accumulated velocity ("lookahead"), *then* compute gradient at future position.

```python
v = 0
β = 0.9

for batch_X, batch_y in batches:
    θ_lookahead = θ - α * β * v              # peek ahead
    g = compute_gradient(batch_X, batch_y, θ_lookahead)
    v = β * v + g
    θ = θ - α * v
```

Why this matters: if momentum carries heavy ball past valley floor and up other side, standard momentum notices only after ball is already climbing. Nesterov evaluates gradient where ball *is about to be*, so it sees uphill sooner and brakes earlier. Small tweak — one line — but convergence tightens, especially for well-behaved (convex) problems. Use it when framework offers it. Free.

## Adaptive Learning Rates: AdaGrad, RMSprop, Adam

Key insight: **different parameters need different learning rates**.

Think about word embeddings. Vector for "the" gets updated on nearly every batch — it appears in almost every sentence. Vector for "defenestrate" might get updated once in thousand batches. Same learning rate for both means either "the" updates too aggressively or "defenestrate" too conservatively. Better plan: turn learning rate down for frequently updated parameters and up for rare ones. Adaptive methods do this automatically.

**AdaGrad** (2011) tried first. It tracks sum of squared gradients for each parameter. Parameters receiving large gradients accumulate large sum, which divides learning rate down. Parameters with small, infrequent gradients keep higher effective learning rate.

```python
# AdaGrad
cache = 0       # sum of squared gradients, per parameter
ε = 1e-8        # tiny constant to avoid division by zero

for batch_X, batch_y in batches:
    g = compute_gradient(batch_X, batch_y, θ)
    cache = cache + g ** 2
    θ = θ - α * g / (sqrt(cache) + ε)
```

For sparse problems — NLP, recommender systems — AdaGrad is beautiful. Rare features get amplified. Fatal flaw: `cache` only grows. Never shrinks. After thousands of steps, accumulated sum gets so large that effective learning rate falls near zero and learning stops. AdaGrad dies on long runs.

**RMSprop** fixes this with one change: instead of accumulating *all* past squared gradients, use **exponential moving average** that gradually forgets old gradients. Learning rate adapts but never decays to zero.

```python
# RMSprop
cache = 0
β = 0.999       # decay rate

for batch_X, batch_y in batches:
    g = compute_gradient(batch_X, batch_y, θ)
    cache = β * cache + (1 - β) * g ** 2    # EMA, forgets old gradients
    θ = θ - α * g / (sqrt(cache) + ε)
```

RMSprop never got paper publication. Geoffrey Hinton introduced it in 2012 Coursera lecture. Most consequential slide deck in deep learning history. It worked. It became direct Adam ancestor.

**Adam** (Adaptive Moment Estimation, 2014) combines momentum and RMSprop. It keeps two running averages: **first moment** *m* (EMA of gradients, like momentum) and **second moment** *v* (EMA of squared gradients, like RMSprop). Together, they give smoothed gradient direction *and* per-parameter learning rate.

```python
# Adam — the full algorithm
m = 0          # first moment (momentum)
v = 0          # second moment (RMSprop)
β1 = 0.9       # decay rate for first moment
β2 = 0.999     # decay rate for second moment
ε = 1e-8
t = 0          # timestep

for batch_X, batch_y in batches:
    t += 1
    g = compute_gradient(batch_X, batch_y, θ)

    m = β1 * m + (1 - β1) * g          # momentum-style update
    v = β2 * v + (1 - β2) * g ** 2     # RMSprop-style update

    m_hat = m / (1 - β1 ** t)          # bias correction
    v_hat = v / (1 - β2 ** t)          # bias correction

    θ = θ - α * m_hat / (sqrt(v_hat) + ε)
```

Those bias correction terms (`m_hat`, `v_hat`) need one sentence. *m* and *v* start at zero, so early steps bias them toward zero. Dividing by `(1 - β^t)` scales them back to true size. Big correction early. Vanishes as *t* grows.

Favorite thing about Adam: beyond high-level explanations like this, nobody is completely sure why it works so well across such wide range of problems. Default hyperparameters (`β1=0.9`, `β2=0.999`, `ε=1e-8`, `lr=3e-4`) work from tiny classifiers to huge language models. Unusual in ML. Most things need tuning. Adam barely does.

## AdamW: The One You Should Actually Use

Subtle but important bug appears when Adam meets **weight decay**, regularization penalizing large parameter values to prevent overfitting. Standard Adam applies weight decay through gradient — add term pushing parameters toward zero. Problem: Adam's adaptive scaling distorts that push. Parameters with large historical gradients get less regularization. Parameters with small historical gradients get more. Regularization becomes inconsistent and unpredictable.

In 2019, Loshchilov and Hutter published "Decoupled Weight Decay Regularization." Fix is elegant: apply weight decay directly to parameters, *separate* from gradient update, so adaptive scaling never touches it.

```python
# AdamW — decoupled weight decay
# ... (same m, v, bias correction as Adam) ...

# The key difference: weight decay is DECOUPLED
θ = θ - α * m_hat / (sqrt(v_hat) + ε) - α * λ * θ
#                                        ^^^^^^^^^^^
#           applied directly to params, NOT through the gradient
```

Result: consistent, predictable regularization matching plain SGD weight decay. Empirically, AdamW generalizes better than Adam with L2 regularization across many tasks. Default optimizer in Hugging Face, default in most transformer recipes, and choice you should use unless you have specific reason not to. PyTorch ships it as `torch.optim.AdamW`.

<figure class="dg">
<svg viewBox="0 0 480 334" role="img" aria-label="Adam with L2 adds lambda theta to the gradient before the adaptive scaling, so the decay is divided by the square root of v hat too. AdamW applies the adaptive scaling to the gradient only, then subtracts the weight decay directly."><title>Adam with L2 adds lambda theta to the gradient before the adaptive scaling, so the decay is divided by the square root of v hat too. AdamW applies the adaptive scaling to the gradient only, then subtracts the weight decay directly.</title><desc>In Adam + L2 the decay passes through the adaptive scaling; in AdamW it skips it and hits every parameter evenly.</desc>
<defs><marker id="b0406e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0406f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0406g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Adam + L2: decay inside the gradient</text>
<rect class="bx" x="20" y="47" width="44" height="26" rx="4"/><text x="42" y="65" text-anchor="middle">g</text>
<path class="ln" d="M64,60 H86" marker-end="url(#b0406e)"/>
<circle class="bx" cx="98" cy="60" r="10"/><text x="98" y="65" text-anchor="middle">+</text>
<rect class="bxw" x="76" y="96" width="44" height="26" rx="4"/><text x="98" y="114" text-anchor="middle">λθ</text>
<path class="lw" d="M98,96 V74" marker-end="url(#b0406f)"/>
<path class="ln" d="M108,60 H128" marker-end="url(#b0406e)"/>
<rect class="bxa" x="130" y="38" width="180" height="44" rx="5"/><text x="220" y="56" text-anchor="middle">adaptive scale</text><text class="s" x="220" y="74" text-anchor="middle">÷ (√v̂ + ε)</text>
<path class="ln" d="M310,60 H338" marker-end="url(#b0406e)"/>
<rect class="bx" x="340" y="38" width="120" height="44" rx="5"/><text x="400" y="65" text-anchor="middle">update θ</text>
<text class="s wa" x="140" y="108">λθ is divided by √v̂ too:</text>
<text class="s wa" x="140" y="126">uneven decay per parameter</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="h" x="20" y="196">AdamW: decay decoupled</text>
<rect class="bx" x="20" y="225" width="44" height="26" rx="4"/><text x="42" y="243" text-anchor="middle">g</text>
<path class="ln" d="M64,238 H98" marker-end="url(#b0406e)"/>
<rect class="bxa" x="100" y="216" width="170" height="44" rx="5"/><text x="185" y="234" text-anchor="middle">adaptive scale</text><text class="s" x="185" y="252" text-anchor="middle">÷ (√v̂ + ε)</text>
<path class="ln" d="M270,238 H296" marker-end="url(#b0406e)"/>
<circle class="bx" cx="308" cy="238" r="10"/><text x="308" y="243" text-anchor="middle">−</text>
<path class="ln" d="M318,238 H338" marker-end="url(#b0406e)"/>
<rect class="bx" x="340" y="216" width="120" height="44" rx="5"/><text x="400" y="243" text-anchor="middle">update θ</text>
<rect class="bxo" x="272" y="276" width="72" height="26" rx="4"/><text x="308" y="294" text-anchor="middle">α·λ·θ</text>
<path class="lo" d="M308,276 V250" marker-end="url(#b0406g)"/>
<text class="s ok" x="352" y="294">applied as is</text>
<text class="mono s" x="240" y="326" text-anchor="middle">θ ← θ − α·m̂/(√v̂+ε) − α·λ·θ</text>
</svg>
<figcaption>In Adam + L2 the decay passes through the adaptive scaling; in AdamW it skips it and hits every parameter evenly.</figcaption>
</figure>

> **⚠️ SGD vs. Adam: The Debate That Won't Die**
>
> Adam converges faster and needs less tuning. SGD with carefully crafted learning rate schedule sometimes generalizes slightly better on vision tasks (ResNets, for example). In NLP and transformer land, AdamW dominates. Field still lacks clean unified answer. Practical advice: start with AdamW. If you are chasing last 0.3% accuracy on image classification benchmark and have compute budget for schedule tuning, try SGD + momentum + cosine annealing.

## Learning Rate Schedules

Fixed learning rate is almost never optimal. Foggy-landscape intuition maps directly: early in training, far from any valley, so you need big steps to explore. Late in training, near valley floor, so you need small careful steps to settle without overshooting. Schedule that starts high and decays matches this.

**Step decay** is oldest approach: multiply learning rate by factor (usually 0.1) at fixed epochs. "Divide LR by 10 at epochs 30, 60, 90" was standard recipe in older vision papers. Works. Requires manual drop points.

**Cosine annealing** smoothly decays learning rate along cosine curve from initial value to near zero. No abrupt jumps. No hand-designed schedule. Default in many modern training recipes because it works well and asks little.

**Warmup** fixes start-of-training problem. Freshly initialized parameters are basically random, so gradients are unreliable. Large steps on unreliable gradients are reckless. Warmup starts with tiny learning rate and linearly increases it over first few hundred or thousand steps, letting model stabilize before full throttle. Mechanism still debated. Empirically essential for transformer training.

Modern recipe: linear warmup for 5–10% of total steps, then cosine decay for rest.

```python
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

# Warmup for 1000 steps, then cosine decay for 9000 steps
warmup = LinearLR(optimizer, start_factor=0.01, total_iters=1000)
cosine = CosineAnnealingLR(optimizer, T_max=9000, eta_min=1e-6)
scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[1000])
```

**One-cycle policy**, from Leslie Smith, takes different route: ramp learning rate *up* to high value, then anneal it below starting value, all inside one training run. Sounds backwards — why *increase* learning rate mid-training? Empirically, it matches or beats carefully tuned step schedules and removes manual scheduling choices. PyTorch ships it as `OneCycleLR`.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Learning rate over 10,000 steps: linear warmup from 0.01 times 3e-4 up to 3e-4 over the first 1000 steps, then cosine decay over 9000 steps down to 1e-6."><title>Learning rate over 10,000 steps: linear warmup from 0.01 times 3e-4 up to 3e-4 over the first 1000 steps, then cosine decay over 9000 steps down to 1e-6.</title><desc>The rate climbs in a straight line for 1000 steps, then follows a cosine down to 1e-6 by step 10000.</desc>
<text class="h" x="20" y="24">Warmup + cosine (code above)</text>
<path class="ln" d="M70,50 V210 H460"/>
<text class="s m" x="64" y="64" text-anchor="end">3e-4</text>
<text class="s m" x="64" y="214" text-anchor="end">0</text>
<path class="ln dash" d="M70,60 H109.0"/>
<path class="lw" d="M70.0,208.5 L109.0,60.0"/>
<path class="la" d="M109.0,60.0 L118.8,60.3 L128.5,61.1 L138.2,62.5 L148.0,64.5 L157.8,67.0 L167.5,70.0 L177.2,73.5 L187.0,77.5 L196.8,81.9 L206.5,86.7 L216.2,91.9 L226.0,97.4 L235.8,103.2 L245.5,109.2 L255.2,115.4 L265.0,121.8 L274.8,128.2 L284.5,134.8 L294.2,141.3 L304.0,147.7 L313.8,154.1 L323.5,160.3 L333.2,166.3 L343.0,172.1 L352.8,177.6 L362.5,182.8 L372.2,187.6 L382.0,192.0 L391.8,196.0 L401.5,199.5 L411.2,202.5 L421.0,205.0 L430.8,207.0 L440.5,208.4 L450.2,209.2 L460.0,209.5"/>
<path class="gr" d="M109.0,60 V210"/>
<path class="ln" d="M109.0,210 V216 M460.0,210 V216"/>
<text class="s m" x="70" y="230" text-anchor="middle">0</text>
<text class="s m" x="109.0" y="230" text-anchor="middle">1000</text>
<text class="s m" x="460.0" y="230" text-anchor="end">10000</text>
<text class="s m" x="265" y="230" text-anchor="middle">step</text>
<text class="s wa" x="116" y="160">warmup</text>
<text class="s wa" x="116" y="176">1000 steps</text>
<text class="s wa" x="116" y="192">from 3e-6</text>
<text class="s ac" x="250" y="86">cosine decay, 9000 steps</text>
<text class="s ac" x="460.0" y="168" text-anchor="end">ends at 1e-6</text>
<text class="s" x="20" y="256">Big steps early (after warmup), small steps at the end.</text>
</svg>
<figcaption>The rate climbs in a straight line for 1000 steps, then follows a cosine down to 1e-6 by step 10000.</figcaption>
</figure>

## The Terrain Gets Weird: Saddle Points and Flat Valleys

Back to foggy landscape. Terrain is stranger than it first looked.

For years, people worried gradient descent would get trapped in bad **local minima** — valleys that are not deepest, but have zero gradient so optimizer has no reason to leave. In high dimensions, this fear is mostly misplaced.

Reason: for critical point (gradient zero) to be true local minimum, loss must curve *upward* in every direction. In model with million parameters, million directions must all curve up at once. Chance of that happening randomly is tiny. Almost every critical point in high-dimensional loss landscape is **saddle point** — minimum in some directions, maximum in others, like horse saddle or Pringles chip.

Saddle points *do* slow training, because gradient near saddle is close to zero, so steps get tiny. But SGD noise gives enough random perturbation to nudge optimizer off saddle and back onto descending path. Another reason to value stochastic-gradient noise — it rescues you from saddle points.

### Sharp vs. Flat Minima

Not all valleys are equal. **Sharp minimum** sits at bottom of narrow, steep-walled crevice. **Flat minimum** sits in broad, gently sloped basin. Both can achieve low training loss. They behave very differently on new data.

Sharp minimum is fragile. Tiny parameter changes cause large loss changes. When training data and real-world data differ even slightly — and they always do — model in sharp minimum collapses. Flat minimum is robust. Small perturbations barely change loss, so predictions stay reliable on unseen data.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two loss curves, each with a test curve shifted a little to the side. At a sharp minimum the shift makes test loss jump high. At a flat minimum the same shift barely changes the loss."><title>Two loss curves, each with a test curve shifted a little to the side. At a sharp minimum the shift makes test loss jump high. At a flat minimum the same shift barely changes the loss.</title><desc>New data shifts the loss curve a little; in a narrow valley that shift costs a lot, in a wide basin it costs almost nothing.</desc>
<text class="h" x="30" y="24">Sharp minimum</text><text class="h" x="260" y="24">Flat minimum</text>
<path class="ln" d="M30,40 V200 H220"/>
<path class="la" d="M30.0,55.0 L33.2,55.0 L36.3,55.0 L39.5,55.0 L42.7,55.0 L45.8,55.0 L49.0,55.0 L52.2,55.0 L55.3,55.0 L58.5,55.0 L61.7,55.0 L64.8,55.0 L68.0,55.0 L71.2,55.0 L74.3,55.0 L77.5,55.0 L80.7,55.1 L83.8,55.2 L87.0,55.5 L90.2,56.1 L93.3,57.6 L96.5,60.4 L99.7,65.6 L102.8,74.1 L106.0,86.7 L109.2,103.8 L112.3,124.5 L115.5,146.4 L118.7,166.1 L121.8,180.0 L125.0,185.0 L128.2,180.0 L131.3,166.1 L134.5,146.4 L137.7,124.5 L140.8,103.8 L144.0,86.7 L147.2,74.1 L150.3,65.6 L153.5,60.4 L156.7,57.6 L159.8,56.1 L163.0,55.5 L166.2,55.2 L169.3,55.1 L172.5,55.0 L175.7,55.0 L178.8,55.0 L182.0,55.0 L185.2,55.0 L188.3,55.0 L191.5,55.0 L194.7,55.0 L197.8,55.0 L201.0,55.0 L204.2,55.0 L207.3,55.0 L210.5,55.0 L213.7,55.0 L216.8,55.0 L220.0,55.0"/>
<path class="ln dash" d="M30.0,55.0 L33.2,55.0 L36.3,55.0 L39.5,55.0 L42.7,55.0 L45.8,55.0 L49.0,55.0 L52.2,55.0 L55.3,55.0 L58.5,55.0 L61.7,55.0 L64.8,55.0 L68.0,55.0 L71.2,55.0 L74.3,55.0 L77.5,55.0 L80.7,55.0 L83.8,55.0 L87.0,55.0 L90.2,55.0 L93.3,55.0 L96.5,55.1 L99.7,55.3 L102.8,55.8 L106.0,56.8 L109.2,59.0 L112.3,63.1 L115.5,70.0 L118.7,80.9 L121.8,96.1 L125.0,115.5 L128.2,137.2 L131.3,158.3 L134.5,175.1 L137.7,184.1 L140.8,183.3 L144.0,172.9 L147.2,155.2 L150.3,133.7 L153.5,112.2 L156.7,93.4 L159.8,78.9 L163.0,68.7 L166.2,62.3 L169.3,58.6 L172.5,56.6 L175.7,55.7 L178.8,55.3 L182.0,55.1 L185.2,55.0 L188.3,55.0 L191.5,55.0 L194.7,55.0 L197.8,55.0 L201.0,55.0 L204.2,55.0 L207.3,55.0 L210.5,55.0 L213.7,55.0 L216.8,55.0 L220.0,55.0"/>
<circle class="fa" cx="125" cy="185.0" r="4"/>
<path class="lw" d="M125,180.0 V115.5"/>
<path class="gr" d="M111,115.5 H139"/>
<path class="ln" d="M260,40 V200 H450"/>
<path class="la" d="M260.0,65.6 L263.2,67.5 L266.3,69.6 L269.5,72.1 L272.7,74.8 L275.8,77.8 L279.0,81.1 L282.2,84.8 L285.3,88.8 L288.5,93.1 L291.7,97.7 L294.8,102.6 L298.0,107.7 L301.2,113.1 L304.3,118.7 L307.5,124.5 L310.7,130.3 L313.8,136.2 L317.0,142.0 L320.2,147.8 L323.3,153.4 L326.5,158.7 L329.7,163.8 L332.8,168.4 L336.0,172.6 L339.2,176.3 L342.3,179.3 L345.5,181.8 L348.7,183.6 L351.8,184.6 L355.0,185.0 L358.2,184.6 L361.3,183.6 L364.5,181.8 L367.7,179.3 L370.8,176.3 L374.0,172.6 L377.2,168.4 L380.3,163.8 L383.5,158.7 L386.7,153.4 L389.8,147.8 L393.0,142.0 L396.2,136.2 L399.3,130.3 L402.5,124.5 L405.7,118.7 L408.8,113.1 L412.0,107.7 L415.2,102.6 L418.3,97.7 L421.5,93.1 L424.7,88.8 L427.8,84.8 L431.0,81.1 L434.2,77.8 L437.3,74.8 L440.5,72.1 L443.7,69.6 L446.8,67.5 L450.0,65.6"/>
<path class="ln dash" d="M260.0,59.8 L263.2,60.8 L266.3,62.0 L269.5,63.3 L272.7,64.9 L275.8,66.7 L279.0,68.7 L282.2,71.0 L285.3,73.6 L288.5,76.5 L291.7,79.7 L294.8,83.2 L298.0,87.0 L301.2,91.2 L304.3,95.7 L307.5,100.5 L310.7,105.5 L313.8,110.8 L317.0,116.3 L320.2,122.0 L323.3,127.8 L326.5,133.7 L329.7,139.6 L332.8,145.4 L336.0,151.1 L339.2,156.5 L342.3,161.7 L345.5,166.5 L348.7,170.9 L351.8,174.8 L355.0,178.1 L358.2,180.8 L361.3,182.9 L364.5,184.3 L367.7,184.9 L370.8,184.9 L374.0,184.1 L377.2,182.6 L380.3,180.4 L383.5,177.6 L386.7,174.2 L389.8,170.2 L393.0,165.8 L396.2,160.9 L399.3,155.7 L402.5,150.2 L405.7,144.5 L408.8,138.7 L412.0,132.8 L415.2,126.9 L418.3,121.1 L421.5,115.5 L424.7,110.0 L427.8,104.7 L431.0,99.7 L434.2,95.0 L437.3,90.5 L440.5,86.4 L443.7,82.6 L446.8,79.2 L450.0,76.0"/>
<circle class="fa" cx="355" cy="185.0" r="4"/>
<path class="lo" d="M355,180.0 V178.1"/>
<path class="gr" d="M341,178.1 H369"/>
<text class="s wa" x="125" y="220" text-anchor="middle">test loss jumps</text>
<text class="s ok" x="355" y="220" text-anchor="middle">test loss stays low</text>
<path class="la" d="M120,252 H150"/><text class="s" x="156" y="256">train loss</text>
<path class="ln dash" d="M260,252 H290"/><text class="s" x="296" y="256">test loss (shifted)</text>
</svg>
<figcaption>New data shifts the loss curve a little; in a narrow valley that shift costs a lot, in a wide basin it costs almost nothing.</figcaption>
</figure>

This explains practical observation: larger batch sizes tend to find sharp minima (worse generalization), smaller batches tend to find flat ones (better generalization). Noise from small batches acts like constant jostling that keeps optimizer out of narrow crevices — it can rest only in wide basins where noise does not bounce it out. Cranking batch size for speed can *hurt* final model, even with more accurate gradient estimate.

This area is still active research. **Sharpness-Aware Minimization** (SAM), introduced in 2021, explicitly seeks flat minima by optimizing not lowest loss at one point, but lowest loss in *worst-case neighborhood* around that point. It shows consistent gains, but roughly doubles compute per step. Theory connecting sharpness to generalization is compelling, not settled — some researchers argue connection is more nuanced than clean story above.

## Gradient Clipping: Insurance Against Catastrophe

Sometimes, despite best effort, gradient explodes. One bad batch produces gradient norm of 10,000 when usual norm is around 1. One update with that gradient destroys what model learned. Especially common in recurrent neural networks and early transformer training, where long sequences create multiplicative chains amplifying gradients.

Fix is simple: if gradient's total magnitude exceeds threshold, scale whole gradient down proportionally. Direction stays same. Magnitude gets capped.

```python
# Gradient clipping in PyTorch — one line
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# Under the hood:
# 1. Compute total_norm = sqrt(sum(p.grad.norm()**2 for all params))
# 2. If total_norm > max_norm:
#        scale = max_norm / total_norm
#        multiply every gradient by scale
```

Clip value of 1.0 is safe default. Used in almost every serious training codebase — GPT, BERT, LLaMA, all of them. Think of it as insurance: most steps have fine gradients and clipping does nothing, but rogue gradient triggers it and catastrophe stops. Cost is one norm computation per step. Basically free.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Before clipping, one bad batch gives a gradient with norm 10,000, far past the max norm circle of 1. After clipping, the gradient is scaled by 1 over 10,000: same direction, norm 1."><title>Before clipping, one bad batch gives a gradient with norm 10,000, far past the max norm circle of 1. After clipping, the gradient is scaled by 1 over 10,000: same direction, norm 1.</title><desc>Clipping shrinks a huge gradient back to the max-norm circle without turning it; normal gradients inside the circle pass untouched.</desc>
<defs><marker id="b0406h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0406i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="28">One bad batch</text>
<text class="h" x="270" y="28">After clipping</text>
<path class="ln dash" d="M100,200 A60,60 0 0 0 40,140"/>
<path class="ln dash" d="M330,200 A60,60 0 0 0 270,140"/>
<circle class="fm" cx="40" cy="200" r="3"/><circle class="fm" cx="270" cy="200" r="3"/>
<path class="lw" d="M40,200 L194,92" marker-end="url(#b0406h)"/>
<path class="ln" d="M126,124 L140,144 M132,120 L146,140"/>
<text class="s wa" x="196" y="80" text-anchor="end">‖g‖ = 10,000</text>
<path class="lo" d="M270,200 L317,167" marker-end="url(#b0406i)"/>
<text class="s ok" x="326" y="164">‖g‖ = 1.0</text>
<text class="s m" x="40" y="222">max_norm = 1</text>
<text class="s m" x="270" y="222">max_norm = 1</text>
<text class="s" x="20" y="250">scale = max_norm / total_norm = 1/10,000</text>
<text class="s m" x="20" y="270">Same direction. Size capped. Not drawn to scale.</text>
</svg>
<figcaption>Clipping shrinks a huge gradient back to the max-norm circle without turning it; normal gradients inside the circle pass untouched.</figcaption>
</figure>

## Backpropagation Is Not Gradient Descent

These two get confused constantly. Draw bright line.

**Gradient descent** answers: "Given gradient of loss with respect to every parameter, how do I update parameters?" It is *optimization algorithm* — stepping-downhill part.

**Backpropagation** answers: "How do I *compute* that gradient efficiently for neural network?" It is *calculus trick* — chain-rule application propagating error signals backward through layers.

Without backpropagation, you could still do gradient descent. You would compute gradients by **finite differences**: nudge each parameter by tiny amount ε, measure loss change, divide. For model with 100 million parameters, that means 100 million forward passes per gradient step. Backpropagation computes exact same gradient in *one* backward pass. That is transformation — O(n) forward passes to O(1). It makes neural network training feasible.

We'll go deep on backpropagation mechanics in deep learning chapters. For now, remember division of labor: gradient descent decides *what to do* with gradients, backpropagation decides *how to compute* them.

## Second-Order Methods (Brief Detour)

Everything so far was **first-order** — we used only gradient, first derivative. **Second-order methods** also use **curvature**, encoded in matrix called **Hessian**. Hessian tells you not only downhill direction, but how slope itself changes — cliff, gentle valley, or flat plateau.

Back on foggy landscape: first-order methods feel tilt under feet. Second-order methods also feel ground curvature — whether next step will steepen or flatten. More information. Better steps.

**Newton's method** uses full Hessian to take "perfect" curvature-aware steps. Near minimum, it converges quadratically — much faster than first-order methods. Problem is Hessian. For model with *n* parameters, it is *n × n* matrix. Model with 10 million parameters gives Hessian with 100 trillion entries. Not happening.

**L-BFGS** (Limited-memory BFGS) approximates Hessian using last *k* gradient updates without materializing full matrix. It works brilliantly for small-to-medium models and is default solver for scikit-learn logistic regression. For deep learning, L-BFGS is impractical because it handles mini-batch gradient noise poorly.

Practical bottom line: for models under ~100K parameters with full-batch gradients, L-BFGS probably converges faster than Adam. For anything larger or mini-batch-based, stick with first-order methods. Most people never need second-order optimization, but knowing it exists and *why* it exists closes conceptual gap.

## The Full Recipe

Everything built so far — gradient, learning rate, momentum, adaptive rates, schedules, clipping — comes together in training loop that fits on one screen. This is what modern deep learning training looks like:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

model = YourModel()

# AdamW: the default for almost everything
optimizer = optim.AdamW(
    model.parameters(),
    lr=3e-4,             # the "Karpathy constant"
    weight_decay=0.01,   # mild, decoupled regularization
    betas=(0.9, 0.999)   # momentum + RMSprop decay rates
)

# Schedule: warmup + cosine decay
total_steps = len(train_loader) * num_epochs
warmup_steps = int(0.05 * total_steps)  # 5% warmup
warmup = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])

# Training loop
for epoch in range(num_epochs):
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(batch_X), batch_y)
        loss.backward()                                        # backprop: compute gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # clip: insurance
        optimizer.step()                                       # gradient descent: update params
        scheduler.step()                                       # schedule: adjust learning rate
```

That's whole optimization stack. AdamW + warmup + cosine decay + gradient clipping. GPT uses it. BERT uses it. Vision Transformers use it. Understand each piece — and now you do — and you can read any training codebase and know exactly what is happening.

## Recall
1. What does the update rule θ = θ − α · ∇L(θ) mean in plain words?
2. What happens when the learning rate is too high, and when it is too low?
3. What bug does AdamW fix in Adam?
4. What is the difference between gradient descent and backpropagation?

<details><summary>Answers</summary>

1. Compute the slope of the loss (the gradient), then move all parameters a small step (size α, the learning rate) in the opposite, downhill direction.
2. Too high: the optimizer overshoots the valley, loss oscillates or explodes to NaN. Too low: training crawls, takes days, and may never escape a mediocre valley.
3. Adam applied weight decay through the gradient, so its adaptive scaling distorted the decay and made regularization inconsistent. AdamW applies weight decay directly to the parameters, separate from the gradient update.
4. Gradient descent is the optimization algorithm that decides what to do with gradients (the step). Backpropagation is the chain-rule method that computes those gradients efficiently in one backward pass.

</details>

## Related on BackpropBytes
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
