# ML Optimization

## Idea
Training is walking downhill on a loss landscape in fog. This section builds the core of the optimizer: loss, gradient, mini-batches, learning rate, clipping and second-order methods. The step-by-step tour from momentum to AdamW and schedules lives in Optimization Algorithms & Schedules.

## Picture
```mermaid
flowchart LR
  L["Loss function"] --> G["Gradient via backpropagation"]
  G --> GD["Gradient descent step"]
  GD --> MB["Mini-batch SGD"]
  MB --> LR["Learning rate"]
  LR --> C["Gradient clipping"]
  C --> SO["Second-order methods"]
  MB -.-> OPT["Momentum, Adam, AdamW, schedules<br/>full toolkit in Optimization Algorithms & Schedules"]
```

**TL;DR:** Optimization makes model learn — loss defines what "wrong" means, gradient descent finds parameter values that minimize it. Learning rate matters most. SGD noisy, but noise helps. Gradient clipping and second-order methods round out the picture; the full optimizer stack (momentum, Adam, AdamW, schedules) is covered in Optimization Algorithms & Schedules. Backpropagation powers all of it by making gradient computation feasible.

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
<svg viewBox="0 0 480 290" role="img" aria-label="Gradient descent on loss (w minus 150) squared with learning rate 0.1. Starting at w 0, the steps go to 30, 54, 73.2, 88.6 and 100.8, getting shorter as the slope flattens near the minimum at w 150.">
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
<svg viewBox="0 0 480 256" role="img" aria-label="Three paths to the lowest loss. Batch uses all N examples for 1 smooth step per pass. SGD uses 1 example, takes N noisy steps per pass. Mini-batch uses B examples, takes N over B fairly smooth steps per pass.">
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
<svg viewBox="0 0 480 262" role="img" aria-label="Three runs from w equals 5 on loss w squared. Learning rate 1.1 flips sign and grows: 5, minus 6, 7.2, minus 8.6, 10.4. Learning rate 0.001 barely moves: 5 to 4.96. Learning rate 0.3 shrinks toward 0: 5, 2, 0.8, 0.32, 0.128.">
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

## The Optimizer Toolkit (Recap)

Everything after plain SGD is a refinement of the same update. **Momentum** keeps a velocity vector that averages past gradients, so it accelerates along a valley floor and cancels the bounce across its walls; **Nesterov** computes the gradient at the look-ahead point instead. **AdaGrad, RMSprop and Adam** scale a separate learning rate per parameter from a running average of squared gradients, and Adam adds momentum plus bias correction for its zero-initialized averages. **AdamW** applies weight decay directly to the parameters rather than through the gradient, so adaptive scaling no longer distorts the regularization. A **schedule** then changes the step size over time: short warmup while the model is fragile, cosine (or step, or one-cycle) decay afterwards.

Each of those has its full derivation, code and diagrams in [Optimization Algorithms & Schedules](../notes/optimization-algorithms-schedules.html). That read is the reference; this section stays with the ideas around the optimizer choice - the loss, the gradient, batch size, the learning rate, clipping and second-order methods.

## The Terrain Gets Weird: Saddle Points and Flat Valleys

Back to foggy landscape. Terrain is stranger than it first looked.

For years, people worried gradient descent would get trapped in bad **local minima** — valleys that are not deepest, but have zero gradient so optimizer has no reason to leave. In high dimensions, this fear is mostly misplaced.

Reason: for critical point (gradient zero) to be true local minimum, loss must curve *upward* in every direction. In model with million parameters, million directions must all curve up at once. Chance of that happening randomly is tiny. Almost every critical point in high-dimensional loss landscape is **saddle point** — minimum in some directions, maximum in others, like horse saddle or Pringles chip.

Saddle points *do* slow training, because gradient near saddle is close to zero, so steps get tiny. But SGD noise gives enough random perturbation to nudge optimizer off saddle and back onto descending path. Another reason to value stochastic-gradient noise — it rescues you from saddle points.

### Sharp vs. Flat Minima

Not all valleys are equal. **Sharp minimum** sits at bottom of narrow, steep-walled crevice. **Flat minimum** sits in broad, gently sloped basin. Both can achieve low training loss. They behave very differently on new data.

Sharp minimum is fragile. Tiny parameter changes cause large loss changes. When training data and real-world data differ even slightly — and they always do — model in sharp minimum collapses. Flat minimum is robust. Small perturbations barely change loss, so predictions stay reliable on unseen data.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Two loss curves, each with a test curve shifted a little to the side. At a sharp minimum the shift makes test loss jump high. At a flat minimum the same shift barely changes the loss.">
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
<svg viewBox="0 0 480 280" role="img" aria-label="Before clipping, one bad batch gives a gradient with norm 10,000, far past the max norm circle of 1. After clipping, the gradient is scaled by 1 over 10,000: same direction, norm 1.">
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

## Recall
1. What does the update rule θ = θ − α · ∇L(θ) mean in plain words?
2. What happens when the learning rate is too high, and when it is too low?
3. Why can a noisy mini-batch gradient help more than an exact full-batch one?
4. What is the difference between gradient descent and backpropagation?

<details><summary>Answers</summary>

1. Compute the slope of the loss (the gradient), then move all parameters a small step (size α, the learning rate) in the opposite, downhill direction.
2. Too high: the optimizer overshoots the valley, loss oscillates or explodes to NaN. Too low: training crawls, takes days, and may never escape a mediocre valley.
3. The noise jostles the optimizer out of shallow valleys and saddle points, and it tends to keep training in flat minima, which generalize better than sharp ones.
4. Gradient descent is the optimization algorithm that decides what to do with gradients (the step). Backpropagation is the chain-rule method that computes those gradients efficiently in one backward pass.

</details>

## Related on BackpropBytes
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
