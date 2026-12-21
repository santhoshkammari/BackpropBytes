# Calculus

## Idea

Calculus tells each parameter which way to move and how much. The chain rule, applied from the loss back to every weight, is backpropagation, and reverse-mode autodiff makes it cheap.

## Picture

```mermaid
flowchart LR
    accTitle: Calculus
    accDescr: Flowchart: Nudge test derivative; Rules power, product; Chain rule multiply local slopes; Gradient vector of partials; Jacobian and Hessian; Taylor expansion; ...
  A["Nudge test<br/>derivative"] --> B["Rules<br/>power, product"]
  B --> C["Chain rule<br/>multiply local slopes"]
  C --> D["Gradient<br/>vector of partials"]
  D --> E["Jacobian and Hessian"]
  D --> F["Taylor expansion"]
  F --> G["Gradient descent<br/>w - α∇L"]
  C --> H["Backpropagation"]
  H --> I["Reverse-mode autodiff<br/>loss.backward()"]
  H --> J["Vanishing and exploding gradients"]
```

**TL;DR:** Neural network learns by nudging parameters toward smaller loss. Direction comes from derivatives. Chain rule sends that signal backward through whole network — backpropagation. Gradients point uphill on loss surface; we walk downhill. Taylor expansions justify gradient descent: trust local linear loss approximation. Reverse-mode automatic differentiation makes this tractable, so PyTorch can differentiate through millions of parameters in one backward pass. Section builds all that from one tiny example.

`loss.backward()` felt like magic spell for long time — type it, gradients appear. Section breaks spell: what derivatives do, why backpropagation works.

Calculus studies rates of change (derivatives) and accumulation (integrals). Newton and Leibniz developed it independently in late 1600s. In ML, calculus drives learning — tells each parameter which way to move, and how much.

## The Nudge Test: What Is a Derivative?

Imagine house-price model from square footage. One weight, w. Prediction is: predicted\_price = w × square\_footage. Start with w = 100; prediction is way off. Loss — gap between prediction and reality — might be 5,000.

Now nudge w. Increase from 100 to 100.001. Run prediction again. Loss changes to 4,998. Nudge of 0.001 in w caused change of −2 in loss. Ratio of those changes — output wobble per unit input wobble — is **derivative**. Formally, if loss is function L(w), derivative is L'(w) = lim(h→0) [L(w+h) − L(w)] / h. Geometrically: slope of tangent line at current position.

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="Loss curve L(w) with the tangent at w = 100. Nudging w by 0.001 changes the loss by minus 2, so the slope, the derivative, is minus 2000."><title>Loss curve L(w) with the tangent at w = 100. Nudging w by 0.001 changes the loss by minus 2, so the slope, the derivative, is minus 2000.</title><desc>The derivative is the slope of the tangent: a tiny nudge of w, divided into the change in loss it causes.</desc>
<path class="ln" d="M40,30 V250 H430"/>
<text class="s m" x="46" y="40">L(w)</text>
<text class="s m" x="428" y="268" text-anchor="end">w</text>
<polyline class="la" fill="none" points="40.0,50.0 49.6,64.9 59.2,79.2 68.8,92.9 78.4,105.9 88.0,118.4 97.6,130.3 107.2,141.5 116.8,152.1 126.4,162.2 136.0,171.6 145.6,180.4 155.2,188.6 164.8,196.2 174.4,203.2 184.0,209.6 193.6,215.4 203.2,220.5 212.8,225.1 222.4,229.1 232.0,232.4 241.6,235.1 251.2,237.3 260.8,238.8 270.4,239.7 280.0,240.0 289.6,239.7 299.2,238.8 308.8,237.3 318.4,235.1 328.0,232.4 337.6,229.1 347.2,225.1 356.8,220.5 366.4,215.4 376.0,209.6 385.6,203.2 395.2,196.2 404.8,188.6 414.4,180.4 424.0,171.6"/>
<path class="lw dash" d="M86.0,124.1 L216.0,247.6"/>
<circle class="fa" cx="136.0" cy="171.6" r="4"/>
<path class="ln" d="M136.0,171.6 H186.0 V219.1"/>
<text class="s m" x="161" y="165.6" text-anchor="middle">Δw</text>
<text class="s m" x="192" y="200.348">ΔL</text>
<text class="s ac" x="130" y="193.6" text-anchor="end">w = 100</text>
<text class="s" x="240" y="50">nudge w: 100 → 100.001</text>
<text class="s" x="240" y="68">loss: 5000 → 4998</text>
<text class="s mono wa" x="240" y="92">slope = −2 / 0.001</text>
<text class="s mono wa" x="240" y="110">      = −2000</text>
<text class="s m" x="240" y="134">negative: turn w up</text>
<text class="s m" x="250" y="268" text-anchor="end">triangle: zoomed in</text>
</svg>
<figcaption>The derivative is the slope of the tangent: a tiny nudge of w, divided into the change in loss it causes.</figcaption>
</figure>

Call this nudge test. Poke one knob, watch output. Derivative measures output sensitivity to poke. Large positive derivative means "turn knob up, loss shoots up — turn it down." Negative derivative means opposite. Derivative near zero means loss barely notices this knob right now.

Nudge test is why ML learns. Training means minimizing loss function that depends on millions of parameters. Derivative of loss with respect to each parameter tells exact adjustment direction. Without derivatives, training is blind — random knob flailing, hoping loss goes down.

Problem: model has one weight. Real network has millions. Nudge test, one parameter at time, takes forever. Need faster tools.

## Differentiation Rules That Actually Matter

No need to return to limit definition every time. Handful of rules covers almost everything. **Power rule** says: if f(x) = x^n, then f'(x) = n × x^(n−1). Derivative of x³ is 3x². Derivative of x (x¹) is 1. Derivative of constant is zero — constants do not move when you nudge input. Back to house-price model: if loss is L(w) = (w − 150)², power rule (plus chain rule, coming next) gives L'(w) = 2(w − 150). At w = 100, that is −100 — strong signal to increase w.

**Product rule** handles multiplication of two functions: if f(x) = g(x) × h(x), then f'(x) = g'(x)×h(x) + g(x)×h'(x). Differentiate one factor at time and add results. **Quotient rule** handles division, but in practice you can rewrite quotient as product with negative exponent and use product rule instead. These rules are vocabulary of differentiation — small, learnable, enough to break apart nearly any ML function.

But these rules alone handle single-layer functions. House-price model is one multiplication. Neural network is dozens of nested functions, layer after layer. To differentiate through nesting, need something stronger.

## The Chain Rule — The Single Most Important Idea

For long time, backpropagation looked like separate clever algorithm. It is chain rule. Same chain rule from introductory calculus. Realizing that changes everything.

Build toward it. Extend house model to two steps. First compute raw score: z = w × square\_footage. Then squash through activation function for final output: a = sigmoid(z). Loss depends on a, which depends on z, which depends on w. Functions nested inside functions — composition.

**Chain rule** tells how to differentiate composition. If y = f(g(x)), then dy/dx = f'(g(x)) × g'(x). Differentiate outer function evaluated at inner function, then multiply by derivative of inner function. In Leibniz notation: dy/dx = (dy/du) × (du/dx), where u = g(x). Ask: "how sensitive is final output to my knob?" Break question into hops. How sensitive is output to intermediate value? How sensitive is intermediate value to knob? Multiply sensitivities together.

For two-step model: dL/dw = dL/da × da/dz × dz/dw. Three factors. Each is local derivative, easy to compute. dL/da tells how loss reacts to activation output. da/dz tells how activation reacts to input. dz/dw tells how raw score reacts to weight. Chain rule multiplies local sensitivities into global sensitivity — how loss at very end reacts to weight at very beginning.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Forward: w goes to z = w times x, then a = sigmoid(z), then loss L. Backward: the local slopes dL/da, da/dz and dz/dw flow back and multiply to give dL/dw."><title>Forward: w goes to z = w times x, then a = sigmoid(z), then loss L. Backward: the local slopes dL/da, da/dz and dz/dw flow back and multiply to give dL/dw.</title><desc>Values flow forward; local slopes flow back and multiply into dL/dw.</desc>
<defs><marker id="b0203ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0203bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="20" y="22">forward: compute values</text>
<rect class="bxa" x="20" y="40" width="84" height="44" rx="5"/>
<text class="mono" x="62" y="66.9" text-anchor="middle">w</text>
<path class="la" d="M104,62 H138" marker-end="url(#b0203ba)"/>
<rect class="bx" x="140" y="40" width="84" height="44" rx="5"/>
<text class="mono" x="182" y="66.9" text-anchor="middle">z = w·x</text>
<path class="la" d="M224,62 H258" marker-end="url(#b0203ba)"/>
<rect class="bx" x="260" y="40" width="84" height="44" rx="5"/>
<text class="mono" x="302" y="66.9" text-anchor="middle">a = σ(z)</text>
<path class="la" d="M344,62 H378" marker-end="url(#b0203ba)"/>
<rect class="bxo" x="380" y="40" width="84" height="44" rx="5"/>
<text class="mono" x="422" y="66.9" text-anchor="middle">L</text>
<path class="lo" d="M172,84 V114 H72 V88" marker-end="url(#b0203bo)"/>
<text class="s ok" x="122" y="134" text-anchor="middle">dz/dw = x</text>
<path class="lo" d="M292,84 V114 H192 V88" marker-end="url(#b0203bo)"/>
<text class="s ok" x="242" y="134" text-anchor="middle">da/dz = σ'(z)</text>
<path class="lo" d="M412,84 V114 H312 V88" marker-end="url(#b0203bo)"/>
<text class="s ok" x="362" y="134" text-anchor="middle">dL/da</text>
<text class="s ok" x="20" y="166">backward: multiply local slopes</text>
<rect class="bxo" x="20" y="180" width="440" height="34" rx="5"/>
<text class="mono" x="240" y="201.9" text-anchor="middle">dL/dw = dL/da × da/dz × dz/dw</text>
<text class="s m" x="20" y="238">x = square footage (fixed input)</text>
</svg>
<figcaption>Values flow forward; local slopes flow back and multiply into dL/dw.</figcaption>
</figure>

Now scale up. Neural network with 50 layers is 50 nested functions, with loss function on top. Chain rule lets you peel them apart one layer at time, multiplying local derivatives as you go. That multiplication — from output back to each parameter — is backpropagation. Nothing more. Nothing less. Chain rule, applied systematically from end back to beginning. Formal details come later; essence is here.

Limitation is subtle but important. Chain rule gives exact derivatives, but says nothing about behavior when you multiply dozens together. Question is: what happens when you chain 50 or 100 local derivatives? That causes some of deep learning's worst headaches. We get there soon.

## Partial Derivatives and the Gradient Vector

House-price model has limped along with one weight. Time for second feature: number of bedrooms. Now prediction is predicted\_price = w₁ × square\_footage + w₂ × bedrooms. Two knobs to tune. Loss depends on both: L(w₁, w₂).

**Partial derivative** is nudge test applied to one knob while all others stay fixed. ∂L/∂w₁ means: nudge w₁ a tiny amount, freeze w₂, measure loss change. Compute it like ordinary derivative, treating other variable as constant. If L(w₁, w₂) = (w₁×1200 + w₂×3 − 350000)², then ∂L/∂w₁ = 2×1200×(w₁×1200 + w₂×3 − 350000). Partial derivative for w₂ is similar, but with 3 instead of 1200. Notice w₁'s partial derivative is much larger — loss is far more sensitive to square-footage weight than bedroom weight. That fits intuition.

Now stack partial derivatives into vector: ∇L = [∂L/∂w₁, ∂L/∂w₂]. That vector is **gradient**. It points in direction of steepest ascent of loss function — direction that increases loss fastest. Its magnitude tells how steep slope is.

Key insight for optimization: to minimize loss, walk opposite gradient. If gradient points northeast, step southwest. That is gradient descent in one sentence. **Directional derivative** tells rate of change in any direction — dot product of gradient with chosen direction vector. Gradient direction gives maximum directional derivative. It is steepest way uphill, so negative gradient is steepest way downhill.

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="Loss contours around the minimum. At a point the gradient arrow points uphill, at right angles to the contour. Steps along minus the gradient walk down to the minimum."><title>Loss contours around the minimum. At a point the gradient arrow points uphill, at right angles to the contour. Steps along minus the gradient walk down to the minimum.</title><desc>The gradient points straight uphill across the contours; gradient descent steps the other way, again and again.</desc>
<defs><marker id="b0203cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<ellipse class="ln" cx="210" cy="150" rx="60.0" ry="30.0"/>
<ellipse class="ln" cx="210" cy="150" rx="110.0" ry="55.0"/>
<ellipse class="ln" cx="210" cy="150" rx="160.0" ry="80.0"/>
<circle class="fo" cx="210" cy="150" r="4"/>
<text class="s ok" x="218" y="168">min</text>
<circle class="fa" cx="87.4" cy="98.6" r="4"/>
<path class="lw" d="M87.4,98.6 L64.9,60.8" marker-end="url(#b0203cw)"/>
<text class="s wa" x="72.9098" y="64.7787">∇L uphill</text>
<path class="lo" d="M87.4,98.6 L113.2,141.8 L133.5,148.7 L149.6,149.8 L162.3,150.0 L172.3,150.0 L180.2,150.0 L186.5,150.0 L191.4,150.0 L195.3,150.0 L198.4,150.0 L200.8,150.0 L202.8,150.0 L204.3,150.0 L205.5,150.0 L206.4,150.0 L207.2,150.0 L207.8,150.0 L208.2,150.0 L208.6,150.0 L208.9,150.0"/>
<circle class="fo" cx="113.2" cy="141.8" r="2.5"/>
<circle class="fo" cx="133.5" cy="148.7" r="2.5"/>
<circle class="fo" cx="149.6" cy="149.8" r="2.5"/>
<circle class="fo" cx="162.3" cy="150.0" r="2.5"/>
<circle class="fo" cx="172.3" cy="150.0" r="2.5"/>
<text class="s ok" x="110" y="182">−∇L steps</text>
<text class="s m" x="20" y="266">w₁, w₂: two knobs; rings: equal loss</text>
</svg>
<figcaption>The gradient points straight uphill across the contours; gradient descent steps the other way, again and again.</figcaption>
</figure>

Think hiking in fog. You cannot see valley floor, but you can feel slope under your feet. Gradient is that slope. Step downhill, feel new slope, step again. Eventually you reach bottom. Analogy returns later — loss terrain is more interesting than simple valley.

But gradient here has two components. Real network has millions. Computing gradient means computing millions of partial derivatives. Brutally expensive if done separately. Chain rule rescues us, but first we need case where output is not one number.

## Jacobians and Hessians: When One Number Isn't Enough

So far, loss has been one number — scalar. Gradient is vector of partial derivatives, one per parameter. But what about layer that takes vector in and produces vector out? Softmax layer, for example, takes vector of raw scores and produces vector of probabilities. Every output depends on every input. One number cannot capture that. Need matrix.

**Jacobian matrix** is that matrix. If function f maps n inputs to m outputs, Jacobian is m×n matrix where entry (i,j) is ∂f\_i/∂x\_j — how much output i changes when you nudge input j. Each row is gradient of one output component. During backpropagation, when gradients must move backward through vector-valued layer, you multiply by Jacobian (more precisely, its transpose). In practice, frameworks never build full Jacobian explicitly — they compute **vector-Jacobian products** (VJPs), giving exact row you need without materializing whole matrix. That engineering choice makes deep learning at scale possible.

**Hessian matrix** captures something else: curvature. Entry (i,j) is ∂²L/(∂w\_i ∂w\_j) — second-order partial derivative. Gradient tells slope of terrain; Hessian tells how slope itself changes. Is ground curving into bowl (local minimum)? Ridge (saddle point)? Dome (local maximum)? Eigenvalues of Hessian answer this: all positive means bowl, all negative means dome, mix means saddle point.

Hessians are intimidating for good reason. They are n×n for n parameters, so model with 100 million parameters has Hessian with 10¹⁶ entries. You cannot store it, much less invert it. That is why deep learning mostly uses first-order methods — gradient is O(n), and that is all you can afford. Second-order information (curvature) is better in theory, giving direction and suitable step size. But computational cost makes it luxury. Approximations like L-BFGS and Kronecker-factored methods capture some curvature cheaply and work well for smaller models. For modern deep networks, gradient alone must be enough.

## The Functions You'll Meet Everywhere

Before backpropagation through real network, know derivatives of functions networks are built from. Only handful matter. Each has story.

### Sigmoid

**Sigmoid function**, σ(z) = 1/(1 + exp(−z)), squashes any real number into range (0, 1). For years it was default activation function — output looks like probability. Its derivative has elegant property: σ'(z) = σ(z) × (1 − σ(z)). Derivative is expressed entirely in terms of function value already computed during forward pass. Computationally convenient — backward pass is nearly free.

But numbers hurt. Maximum value of σ(z) × (1 − σ(z)) is 0.25, at z = 0. For any other input, derivative is smaller. Now stack 20 sigmoid layers. Gradient flowing backward is product of 20 numbers, each at most 0.25. That product is 0.25²⁰ ≈ 10⁻¹². Gradient effectively disappears. This is **vanishing gradient problem**, and reason sigmoid fell out of favor for hidden layers. It still appears at output layer for binary classification, where probability output is exactly what you want.

### ReLU

**ReLU** (Rectified Linear Unit) is f(z) = max(0, z). Its derivative is 1 when z > 0 and 0 when z < 0. (At z = 0 exactly, derivative is technically undefined, but implementations pick 0 or 1 — it does not matter because hitting exactly zero has probability zero for continuous inputs.) ReLU was fix for vanishing gradients. When neuron is active (z > 0), gradient passes through unattenuated — multiplied by 1. No shrinkage.

Tradeoff: if neuron's input stays negative, gradient is always zero and neuron stops learning. Dead neuron. This is **dying ReLU** problem. Variants like **Leaky ReLU** (small positive slope, say 0.01, for negative inputs) keep small gradient flowing even for inactive neurons, keeping them alive. In hiking analogy, ReLU makes trail either flat or sloped — never gradual leveling-off that sigmoid creates.

### Tanh

**Tanh** maps inputs to (−1, 1), centered at zero. Its derivative is tanh'(z) = 1 − tanh(z)². Like sigmoid, it saturates at extreme values and causes vanishing gradients. But because output is zero-centered — negative inputs give negative outputs, positive inputs give positive outputs — it helps gradient flow compared to sigmoid, whose output is always positive. Tanh was go-to activation before ReLU took over. You still find it inside LSTM and GRU gates, where range (−1, 1) serves specific purpose.

### Softmax

**Softmax function** converts vector of raw scores (**logits**) into probability distribution. For vector z of length K: softmax(z)\_i = exp(z\_i) / Σ\_j exp(z\_j). Every output is positive, and outputs sum to one. Jacobian of softmax is dense K×K matrix: ∂softmax\_i/∂z\_j = softmax\_i × (δ\_ij − softmax\_j), where δ\_ij is 1 when i = j and 0 otherwise. In practice, you almost never compute this Jacobian directly, because softmax is usually paired with cross-entropy loss, and combined gradient collapses into something beautifully simple. We derive that later — one of most satisfying results in ML calculus.

One practical hazard: computing exp(z\_i) for large z\_i causes overflow. **Log-sum-exp trick** fixes this by subtracting max before exponentiating: log(Σ exp(z\_i)) = max(z) + log(Σ exp(z\_i − max(z))). After subtraction, largest exponent is zero, so nothing overflows. Every production framework does this internally.

## Integrals: The Other Half of Calculus

Derivatives tell rates of change. **Integrals** tell accumulation — adding infinitely many infinitely small pieces. Definite integral ∫[a,b] f(x) dx computes area under curve f(x) between a and b. If derivatives are speedometer, integrals are odometer.

ML uses integrals constantly, even when not written out. Every **probability density function** (PDF) must integrate to 1 over entire domain — that makes it valid distribution. Probability that random variable lands in some range is integral of PDF over that range. **Expected value** of function g(X) under distribution p(x) is E[g(X)] = ∫ g(x) p(x) dx. Loss functions in probabilistic models are expectations. Marginal distributions require integrating out variables. Bayesian inference requires integrating over entire parameter space to compute evidence.

**Fundamental Theorem of Calculus** connects both halves: differentiation and integration are inverse operations. If you can find function whose derivative equals integrand, you can compute integral exactly by evaluating function at endpoints.

When closed-form antiderivative exists, integration is straightforward. When it does not — and in ML, often does not — use **Monte Carlo approximation**: replace integral with average over random samples. This is workhorse behind variational inference, reinforcement learning policy gradients, and much of probabilistic ML.

In higher dimensions, **multiple integrals** compute volumes and probabilities over joint distributions. To get marginal p(x) from joint p(x, y), integrate out y: p(x) = ∫ p(x, y) dy. In Bayesian inference, computing posterior means integrating over parameter space that may have millions of dimensions. Cost grows exponentially with dimension — curse of dimensionality. That challenge drives variational inference and Markov Chain Monte Carlo methods. Derivatives dominate day-to-day neural-network training, while integrals dominate theory of probabilistic models. Both halves matter, for different reasons.

## Taylor Series → Gradient Descent: Calculus Produces an Algorithm

All pieces come together here. Calculus hands us algorithm.

**Taylor series** approximates function as sum of polynomial terms built from derivatives at point: f(x) ≈ f(a) + f'(a)(x−a) + f''(a)(x−a)²/2! + ... More terms give better approximation near a. Here we need only first term — linear approximation.

Take loss function L(w). Stand at current weights w and ask where to step next. First-order Taylor expansion says: L(w + δ) ≈ L(w) + ∇L(w) · δ. Loss at nearby point is approximately current loss plus dot product of gradient with step. We want δ that makes L(w + δ) as small as possible. Dot product ∇L(w) · δ is most negative when δ points opposite gradient. So set δ = −α × ∇L(w), where α is small positive number called **learning rate**.

Update rule becomes: w\_new = w − α × ∇L(w). That is gradient descent. Derived directly from linear approximation of loss.

Learning rate α controls how far we trust linear approximation. Too large, and step goes beyond valid region — loss may increase, training may oscillate or diverge. Too small, and progress crawls, wasting thousands of iterations. Think of Taylor expansion as tangent plane touching loss surface at one point. Plane guides few nearby steps, but wander too far and real surface curves away. Learning rate keeps you inside zone where approximation holds.

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="At the current w the tangent line points downhill. A small step lands where the curve still matches the tangent and loss drops. A big step goes past the bottom, where the real curve is higher than at the start."><title>At the current w the tangent line points downhill. A small step lands where the curve still matches the tangent and loss drops. A big step goes past the bottom, where the real curve is higher than at the start.</title><desc>The tangent is only trusted near the current point: a small step lowers the loss, a big step overshoots and raises it.</desc>
<defs><marker id="b0203eo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0203ew" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,24 V260 H440"/>
<text class="s m" x="46" y="36">L(w)</text>
<text class="s m" x="438" y="278" text-anchor="end">w</text>
<polyline class="la" fill="none" points="59.0,51.2 66.6,67.8 74.2,83.6 81.8,98.7 89.4,113.1 97.0,126.8 104.6,139.8 112.2,152.0 119.8,163.5 127.4,174.3 135.0,184.4 142.6,193.8 150.2,202.4 157.8,210.3 165.4,217.5 173.0,224.0 180.6,229.8 188.2,234.8 195.8,239.1 203.4,242.7 211.0,245.6 218.6,247.8 226.2,249.2 233.8,249.9 241.4,249.9 249.0,249.2 256.6,247.8 264.2,245.6 271.8,242.7 279.4,239.1 287.0,234.8 294.6,229.8 302.2,224.0 309.8,217.5 317.4,210.3 325.0,202.4 332.6,193.8 340.2,184.4 347.8,174.3 355.4,163.5 363.0,152.0 370.6,139.8 378.2,126.8 385.8,113.1 393.4,98.7 401.0,83.6 408.6,67.8 416.2,51.2"/>
<path class="ln dash" d="M70.8,82.2 L160.8,235.7"/>
<circle class="fa" cx="100.8" cy="133.4" r="5"/>
<text class="s ac" x="90.8" y="149.36" text-anchor="end">now</text>
<circle class="fo" cx="138.8" cy="189.2" r="5"/>
<path class="lo" d="M100.8,139.4 Q119.8,163.4 134.8,186.2" marker-end="url(#b0203eo)"/>
<text class="s ok" x="148.8" y="207.16">small α: loss down</text>
<circle class="fw" cx="397.2" cy="91.2" r="5"/>
<path class="lw dash" d="M104.8,129.4 Q249.0,63.4 393.2,87.2" marker-end="url(#b0203ew)"/>
<text class="s wa" x="370" y="118" text-anchor="end">big α: past the</text>
<text class="s wa" x="370" y="134" text-anchor="end">bottom, loss up</text>
<text class="s m" x="200" y="150">dashed: tangent</text>
<text class="s m" x="200" y="166">(1st-order Taylor)</text>
</svg>
<figcaption>The tangent is only trusted near the current point: a small step lowers the loss, a big step overshoots and raises it.</figcaption>
</figure>

```python
import numpy as np

def gradient_descent(grad_f, x0, lr=0.01, steps=100):
    x = x0.copy()
    for _ in range(steps):
        x = x - lr * grad_f(x)
    return x

# Our house price model: L(w1, w2) = (w1*1200 + w2*3 - 350000)^2
def grad_L(w):
    residual = w[0]*1200 + w[1]*3 - 350000
    return np.array([2*1200*residual, 2*3*residual])

w_start = np.array([0.0, 0.0])
w_final = gradient_descent(grad_L, w_start, lr=1e-10, steps=5000)
print(f"Learned weights: w1={w_final[0]:.1f}, w2={w_final[1]:.1f}")
# w1 dominates because the loss is far more sensitive to the square footage weight
```

Second-order Taylor expansion adds curvature term: L(w + δ) ≈ L(w) + ∇L · δ + ½ δᵀHδ, where H is Hessian. Setting gradient of this quadratic to zero gives **Newton's method**: δ = −H⁻¹ × ∇L. Newton's method accounts for curvature and converges much faster — quadratically near optimum, versus gradient descent's linear convergence. But inverting Hessian costs O(n³) for n parameters. For network with 100 million parameters, that is 10²⁴ operations. Unthinkable. That is why deep learning stops at first-order methods. Gradient is O(n) — all you can afford at scale. Quasi-Newton methods like L-BFGS approximate Hessian cheaply and work beautifully for smaller models, like logistic regression or small neural networks.

### Convex Functions: The Easy Case

Function is **convex** if line segment connecting any two points on graph lies above graph. Picture bowl. Convex functions make optimization almost trivial: every local minimum is global minimum. Only one bowl, and gradient descent will find bottom. Linear regression's squared loss is convex. Logistic regression's loss is convex. That is why these models train reliably — no traps.

Neural-network losses are not convex. Loss landscape has countless saddle points, flat regions, and local minima. Yet gradient descent still finds good solutions. Convexity explains why classical ML problems are easier: they are convex. Neural networks work despite non-convexity, and reasons why — wide minima, high-dimensional geometry, stochastic noise — remain active research. Large networks still find good solutions reliably. No complete answer yet.

### Constrained Optimization

**Lagrange multipliers** handle optimization with constraints. When you want to minimize f(x) subject to g(x) = 0, introduce new variable λ and find points where ∇f = λ × ∇g. Geometric picture: at optimum, gradient of objective is parallel to gradient of constraint. If not parallel, you could slide along constraint and still improve objective. In ML, Lagrange multipliers are backbone of support vector machine derivation — whole SVM dual formulation falls out of this framework. Extension to inequality constraints gives **Karush-Kuhn-Tucker (KKT) conditions**, adding rule: either constraint is active and multiplier is positive, or constraint is slack and multiplier is zero.

## Backpropagation: The Chain Rule, Industrialized

### Chain Rule Through Layers

**Backpropagation** is algorithm for computing gradient of loss with respect to every parameter in neural network. Despite mystique, it is chain rule applied systematically — nothing more. Consider network with L layers. Forward pass computes chain: z₁ = W₁x + b₁, a₁ = activation(z₁), z₂ = W₂a₁ + b₂, a₂ = activation(z₂), and so on up to loss. Each layer is function whose output feeds next.

Backward pass starts at loss and works in reverse. At each layer, compute two things: local gradient with respect to layer's parameters (store for update step), and local gradient with respect to layer's input (pass backward to previous layer). Incoming gradient from above gets multiplied by each local gradient — chain rule doing its job. When you reach bottom, every parameter has gradient.

Remarkable part is cost. One forward pass computes loss, one backward pass computes all gradients. Backward pass costs roughly twice forward pass — regardless of parameter count. For network with 100 million parameters, that gives 100 million gradients in one shot. Compare with nudge test, which would require 100 million separate forward passes.

### Computational Graphs

Modern frameworks do not think of networks only as layer sequences. They treat forward pass as **computational graph**: directed acyclic graph where each node is elementary operation (add, multiply, exp, matrix multiply) and edges carry tensors. During forward pass, framework records every operation in this graph. During backward pass, it traverses graph in reverse, applying chain rule at each node.

Original TensorFlow built graph once and reused it — **static graph**. You had to define entire computation upfront, which made debugging painful. PyTorch took different approach: **dynamic graphs**, rebuilt from scratch on every forward pass. That means you can use normal Python if-statements and for-loops, and graph adapts. You can print intermediate values. You can set breakpoints. Dynamic graphs made prototyping much easier, so they became standard — even TensorFlow later added eager execution mode. Flexibility of dynamic graphs is one reason PyTorch dominates research.

## When Gradients Go Wrong: Vanishing and Exploding

Remember hiking analogy — follow slope downhill to find valley. Now make terrain strange. In some directions, slope gets flatter and flatter as you walk, until you can barely feel it under your feet. You get stuck on almost-flat plateau, unable to tell which way is downhill. That is **vanishing gradient problem**.

When network has many layers, gradient at each layer is product of local derivatives from every layer above it. If each local derivative is less than 1, product shrinks exponentially. Sigmoid activations are worst offender — maximum derivative is 0.25. Twenty sigmoid layers give gradient multiplied by 0.25²⁰ ≈ 10⁻¹². Early layers receive signal so faint they cannot learn. Loss flatlining after many epochs often traces back to vanishing gradients.

<figure class="dg">
<svg viewBox="0 0 460 290" role="img" aria-label="Log-scale chart: gradient size after k sigmoid layers is at most 0.25 to the power k, falling to about 10 to the minus 12 at 20 layers. Active ReLU layers keep it at 1."><title>Log-scale chart: gradient size after k sigmoid layers is at most 0.25 to the power k, falling to about 10 to the minus 12 at 20 layers. Active ReLU layers keep it at 1.</title><desc>Each sigmoid layer multiplies the gradient by at most 0.25, so after 20 layers almost nothing is left.</desc>
<path class="ln" d="M70,30 V230 H430"/>
<path class="gr" d="M70,40.0 H420"/>
<text class="s m" x="64" y="44" text-anchor="end">10⁰</text>
<path class="gr" d="M70,103.3 H420"/>
<text class="s m" x="64" y="107.333" text-anchor="end">10⁻⁴</text>
<path class="gr" d="M70,166.7 H420"/>
<text class="s m" x="64" y="170.667" text-anchor="end">10⁻⁸</text>
<path class="gr" d="M70,230.0 H420"/>
<text class="s m" x="64" y="234" text-anchor="end">10⁻¹²</text>
<text class="s m" x="70" y="248" text-anchor="middle">0</text>
<text class="s m" x="157.5" y="248" text-anchor="middle">5</text>
<text class="s m" x="245" y="248" text-anchor="middle">10</text>
<text class="s m" x="332.5" y="248" text-anchor="middle">15</text>
<text class="s m" x="420" y="248" text-anchor="middle">20</text>
<text class="s m" x="245" y="270" text-anchor="middle">sigmoid layers the gradient passes back</text>
<path class="lo" d="M70.0,38.0 H420.0"/>
<text class="s ok" x="420" y="32" text-anchor="end">ReLU active: × 1</text>
<polyline class="lw" fill="none" points="70.0,40.0 87.5,49.5 105.0,59.1 122.5,68.6 140.0,78.1 157.5,87.7 175.0,97.2 192.5,106.7 210.0,116.3 227.5,125.8 245.0,135.3 262.5,144.9 280.0,154.4 297.5,163.9 315.0,173.5 332.5,183.0 350.0,192.5 367.5,202.1 385.0,211.6 402.5,221.1 420.0,230.7"/>
<circle class="fw" cx="70.0" cy="40.0" r="3"/>
<circle class="fw" cx="157.5" cy="87.7" r="3"/>
<circle class="fw" cx="245.0" cy="135.3" r="3"/>
<circle class="fw" cx="332.5" cy="183.0" r="3"/>
<circle class="fw" cx="420.0" cy="230.7" r="3"/>
<text class="s wa" x="80" y="220">20 layers: 0.25²⁰ ≈ 10⁻¹²</text>
<text class="s wa" x="175" y="78">× 0.25 per layer</text>
<text class="s m" x="20" y="22">gradient size</text>
</svg>
<figcaption>Each sigmoid layer multiplies the gradient by at most 0.25, so after 20 layers almost nothing is left.</figcaption>
</figure>

Fixes are well-established. **ReLU activations** pass gradients through at full strength (multiplied by 1) when active. **Residual connections** add shortcut that lets gradients skip layers entirely — highway for gradient signal. **Careful initialization** (He initialization for ReLU, Xavier for tanh) sets initial weights so activation variance stays roughly constant across layers, preventing gradients from shrinking or growing from start.

Mirror-image problem is **exploding gradients**: if local derivatives exceed 1, product grows exponentially. Weights get enormous updates, loss spikes, training collapses. Standard fix is **gradient clipping**: if gradient norm exceeds threshold, scale it down proportionally before update. This matters especially in recurrent neural networks, where **backpropagation through time (BPTT)** unrolls network across every timestep. Sequence of length 100 means gradient passes through 100 copies of same weight matrix — 100 matrix multiplications. If largest eigenvalue of that weight matrix exceeds 1, gradient explodes. If it is less than 1, gradient vanishes. That razor-thin balance is why vanilla RNNs struggle with long sequences, and why LSTMs and GRUs were invented — their gating mechanisms explicitly control gradient flow, opening and closing gates to let information and gradients through selectively.

## Automatic Differentiation: How the Machine Actually Does It

For years, PyTorch looked like symbolic math under hood — rewrite loss formula, differentiate on paper. Wrong. Truth is more clever.

Computer can compute derivatives three ways. **Symbolic differentiation** manipulates expressions using rules (power rule, chain rule) to produce new derivative expression. SymPy and Mathematica do this. Result is exact, but expressions can explode in size — derivative may be far more complex than original function. Approach breaks down for functions defined by programs with loops and conditionals.

**Numerical differentiation** uses finite differences: f'(x) ≈ [f(x+h) − f(x−h)] / (2h). Dead simple. Works for any function you can evaluate. Needs no special implementation. But for n parameters, you need 2n function evaluations — two per parameter. For model with million parameters, that is two million forward passes. Unacceptable for training. Excellent for testing, though: numerical gradients can verify analytical gradients, a technique called **gradient checking**.

```python
import numpy as np

def gradient_check(f, analytical_grad, x, h=1e-5):
    """Verify analytical gradients against numerical approximation."""
    numerical = np.zeros_like(x)
    for i in range(len(x)):
        x_plus, x_minus = x.copy(), x.copy()
        x_plus[i] += h; x_minus[i] -= h
        numerical[i] = (f(x_plus) - f(x_minus)) / (2 * h)

    analytical = analytical_grad(x)
    diff = np.linalg.norm(numerical - analytical) / (np.linalg.norm(numerical) + np.linalg.norm(analytical) + 1e-8)
    print(f"Relative difference: {diff:.2e}")  # Should be < 1e-5
    return diff

# Verify: f(x,y) = x^2 + 3xy. Gradient: [2x+3y, 3x]
f = lambda x: x[0]**2 + 3*x[0]*x[1]
grad_f = lambda x: np.array([2*x[0] + 3*x[1], 3*x[0]])
gradient_check(f, grad_f, np.array([1.0, 2.0]))
```

### Forward-Mode vs Reverse-Mode

**Automatic differentiation** (AD) is third approach, and one that powers deep learning. It does not manipulate expressions and does not use finite differences. Instead, it decomposes function into sequence of elementary operations — add, multiply, exp, log — each with known derivative. Then it applies chain rule through sequence. Result is exact (up to floating-point precision) and efficient.

**Forward-mode AD** propagates derivatives from inputs to outputs. For each input, you track value and derivative through every operation. To get derivative with respect to all n inputs, you need n forward passes. Efficient when you have few inputs and many outputs.

**Reverse-mode AD** propagates derivatives backward from outputs to inputs. One backward pass gives derivative of output with respect to every input — all of them, in one shot. If you have many inputs and one output — exactly ML situation, with millions of parameters and one scalar loss — reverse mode is spectacularly efficient.

This asymmetry is why deep learning works at current scale. One forward pass computes loss. One backward pass computes every gradient. Backward pass costs roughly 2–4× forward pass, regardless of parameter count. Network with billion parameters gets full gradient in one backward pass. This is reverse-mode AD. This is what `loss.backward()` does in PyTorch. And this is why backpropagation is identical to reverse-mode AD applied to computational graph.

```python
import torch

x = torch.tensor([1.0, 2.0], requires_grad=True)

# Forward pass — PyTorch silently builds the computational graph
loss = x[0]**2 + 3*x[0]*x[1]

# Backward pass — reverse-mode AD through the recorded graph
loss.backward()

print(f"Gradient: {x.grad}")  # tensor([8., 3.]) — both gradients in one pass
# Analytical: ∂L/∂x₁ = 2(1) + 3(2) = 8, ∂L/∂x₂ = 3(1) = 3

import torch
import torch.nn as nn

# Back to our running example, now as a proper neural network
model = nn.Sequential(
    nn.Linear(2, 8),    # 2 features → 8 hidden units
    nn.ReLU(),
    nn.Linear(8, 1)     # 8 hidden → 1 output (price)
)

# Fake batch: 4 houses, 2 features each (sq_ft normalized, bedrooms)
x = torch.randn(4, 2)
y = torch.randn(4, 1)

pred = model(x)
loss = ((pred - y)**2).mean()
loss.backward()

# Every parameter now has a .grad — computed via reverse-mode AD
for name, param in model.named_parameters():
    print(f"{name}: shape={param.shape}, grad_norm={param.grad.norm():.4f}")
```

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Graph for L = x0 squared + 3 x0 x1 at x0 = 1, x1 = 2. Forward values: x0 squared = 1, x0 x1 = 2, times 3 = 6, L = 7. Backward: x0 gets 2 from the square path and 6 from the product path, total 8; x1 gets 3."><title>Graph for L = x0 squared + 3 x0 x1 at x0 = 1, x1 = 2. Forward values: x0 squared = 1, x0 x1 = 2, times 3 = 6, L = 7. Backward: x0 gets 2 from the square path and 6 from the product path, total 8; x1 gets 3.</title><desc>One backward pass sends a slope down every edge; x₀ adds its two paths (2 + 6 = 8), matching x.grad = [8, 3].</desc>
<defs><marker id="b0203fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="54" width="80" height="44" rx="5"/>
<text class="mono" x="60" y="71.9" text-anchor="middle">x₀</text>
<text class="mono" x="60" y="89.9" text-anchor="middle">= 1</text>
<rect class="bxa" x="20" y="204" width="80" height="44" rx="5"/>
<text class="mono" x="60" y="221.9" text-anchor="middle">x₁</text>
<text class="mono" x="60" y="239.9" text-anchor="middle">= 2</text>
<rect class="bx" x="150" y="24" width="100" height="44" rx="5"/>
<text class="mono" x="200" y="41.9" text-anchor="middle">x₀²</text>
<text class="mono" x="200" y="59.9" text-anchor="middle">= 1</text>
<rect class="bx" x="150" y="184" width="100" height="44" rx="5"/>
<text class="mono" x="200" y="201.9" text-anchor="middle">x₀·x₁</text>
<text class="mono" x="200" y="219.9" text-anchor="middle">= 2</text>
<rect class="bx" x="290" y="184" width="80" height="44" rx="5"/>
<text class="mono" x="330" y="201.9" text-anchor="middle">× 3</text>
<text class="mono" x="330" y="219.9" text-anchor="middle">= 6</text>
<rect class="bxo" x="390" y="104" width="80" height="44" rx="5"/>
<text class="mono" x="430" y="121.9" text-anchor="middle">+</text>
<text class="mono" x="430" y="139.9" text-anchor="middle">L = 7</text>
<path class="la" d="M100,70 L148,48" marker-end="url(#b0203fa)"/>
<path class="la" d="M100,84 L148,194" marker-end="url(#b0203fa)"/>
<path class="la" d="M100,226 H148" marker-end="url(#b0203fa)"/>
<path class="la" d="M250,46 L388,118" marker-end="url(#b0203fa)"/>
<path class="la" d="M250,206 H288" marker-end="url(#b0203fa)"/>
<path class="la" d="M340,184 L404,150" marker-end="url(#b0203fa)"/>
<text class="s ok" x="124" y="48" text-anchor="middle">2</text>
<text class="s ok" x="110" y="140" text-anchor="middle">6</text>
<text class="s ok" x="124" y="218" text-anchor="middle">3</text>
<text class="s ok" x="320" y="74" text-anchor="middle">1</text>
<text class="s ok" x="269" y="198" text-anchor="middle">3</text>
<text class="s ok" x="378" y="158" text-anchor="middle">1</text>
<text class="s ok" x="20" y="16">∂L/∂x₀ = 2 + 6 = 8</text>
<text class="s ok" x="20" y="266">∂L/∂x₁ = 3</text>
<line class="gr" x1="20" y1="280" x2="460" y2="280"/>
<text class="s ac" x="20" y="300">boxes: forward values</text>
<text class="s ok" x="260" y="300">green: backward slopes</text>
</svg>
<figcaption>One backward pass sends a slope down every edge; x₀ adds its two paths (2 + 6 = 8), matching x.grad = [8, 3].</figcaption>
</figure>

## The Softmax + Cross-Entropy Miracle

This derivation is central to classification, so it gets its own section. Ending is one of best in ML.

Take network that outputs raw logits z. Softmax converts them to predicted probabilities: ŷ\_i = exp(z\_i) / Σ\_j exp(z\_j). True label is one-hot vector y — all zeros except 1 at correct class k. **Cross-entropy loss** is L = −Σ\_i y\_i × log(ŷ\_i). Since y is one-hot, this collapses to L = −log(ŷ\_k): negative log-probability assigned to correct class. If model is confident and correct, ŷ\_k is close to 1 and loss is close to 0. If model puts low probability on correct class, loss is large.

Now gradient ∂L/∂z\_i. You need derivatives through log and softmax. This involves softmax Jacobian, dense K×K matrix — sounds messy. But something beautiful happens. For correct class: ∂L/∂z\_k = ŷ\_k − 1. For every other class: ∂L/∂z\_i = ŷ\_i. Combine with one-hot vector: ∇\_z L = ŷ − y.

Gradient of cross-entropy loss with respect to logits is predicted probability minus true label. That is it. Jacobian, logarithm, summation — everything cancels into ŷ − y.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Example with 3 classes: predicted probabilities 0.7, 0.2, 0.1; true class is class 1, one-hot 0, 1, 0. The gradient y-hat minus y is 0.7, minus 0.8, 0.1."><title>Example with 3 classes: predicted probabilities 0.7, 0.2, 0.1; true class is class 1, one-hot 0, 1, 0. The gradient y-hat minus y is 0.7, minus 0.8, 0.1.</title><desc>The gradient on the logits is just ŷ − y: push the true class up (−0.8 means raise it) and the others down.</desc>
<text class="s m" x="20" y="22">example: 3 classes, true class = 1</text>
<text class="s mono" x="86" y="46" text-anchor="middle">ŷ softmax</text>
<path class="ln" d="M20,150 H152"/>
<rect class="bxa" x="30" y="94" width="28" height="56"/>
<text class="s" x="44" y="88" text-anchor="middle">0.7</text>
<text class="s m" x="44" y="170" text-anchor="middle">0</text>
<rect class="bxa" x="72" y="134" width="28" height="16"/>
<text class="s" x="86" y="128" text-anchor="middle">0.2</text>
<text class="s m" x="86" y="170" text-anchor="middle">1</text>
<rect class="bxa" x="114" y="142" width="28" height="8"/>
<text class="s" x="128" y="136" text-anchor="middle">0.1</text>
<text class="s m" x="128" y="170" text-anchor="middle">2</text>
<text class="s m" x="86" y="192" text-anchor="middle">class</text>
<text class="s mono" x="241" y="46" text-anchor="middle">y one-hot</text>
<path class="ln" d="M175,150 H307"/>
<text class="s" x="199" y="144" text-anchor="middle">0</text>
<text class="s m" x="199" y="170" text-anchor="middle">0</text>
<rect class="bxo" x="227" y="70" width="28" height="80"/>
<text class="s" x="241" y="64" text-anchor="middle">1</text>
<text class="s m" x="241" y="170" text-anchor="middle">1</text>
<text class="s" x="283" y="144" text-anchor="middle">0</text>
<text class="s m" x="283" y="170" text-anchor="middle">2</text>
<text class="s m" x="241" y="192" text-anchor="middle">class</text>
<text class="s mono" x="396" y="46" text-anchor="middle">ŷ − y grad</text>
<path class="ln" d="M330,160 H462"/>
<rect class="bx" x="340" y="104" width="28" height="56"/>
<text class="s" x="354" y="98" text-anchor="middle">0.7</text>
<text class="s m" x="354" y="262" text-anchor="middle">0</text>
<rect class="bxw" x="382" y="160" width="28" height="64"/>
<text class="s" x="396" y="240" text-anchor="middle">−0.8</text>
<text class="s m" x="396" y="262" text-anchor="middle">1</text>
<rect class="bx" x="424" y="152" width="28" height="8"/>
<text class="s" x="438" y="146" text-anchor="middle">0.1</text>
<text class="s m" x="438" y="262" text-anchor="middle">2</text>
<text class="s m" x="396" y="282" text-anchor="middle">class</text>
<text class="s" x="20" y="226">step = −grad:</text>
<text class="s ok" x="20" y="244">true class up,</text>
<text class="s m" x="20" y="262">others down</text>
</svg>
<figcaption>The gradient on the logits is just ŷ − y: push the true class up (−0.8 means raise it) and the others down.</figcaption>
</figure>

This elegance is not accident — cross-entropy loss was designed to pair with softmax. And beauty is not only point; numerical stability is. Computing log(softmax(z)) naively is catastrophically unstable — softmax can produce values near zero, and log of near-zero is negative infinity. Frameworks provide combined `log_softmax` or `cross_entropy` that uses log-sum-exp trick internally for stability. Always pass raw logits to loss function. Never compute softmax yourself and then take log. Combined implementation gives elegant ŷ − y gradient and numerical stability in one package.

## Advanced Territory

### L2 Regularization as Weight Decay

**L2 regularization** adds penalty (λ/2) × ||w||² to loss. Take derivative: gradient of regularized loss is ∇L(w) + λw. Update rule becomes w\_new = w − α(∇L(w) + λw) = (1 − αλ)w − α∇L(w). Factor (1 − αλ) shrinks every weight slightly before each update — hence **weight decay**. It discourages any single weight from growing too large, acting as soft constraint toward simpler models. For standard SGD, L2 regularization and weight decay are mathematically identical. For adaptive optimizers like Adam, they differ — reason **AdamW** was introduced to decouple them.

### OLS Closed-Form Solution

House-price model, in simplest linear form, has exact solution. Ordinary least squares loss is ||Xw − y||². Take gradient: ∇L = 2XᵀXw − 2Xᵀy. Set to zero: XᵀXw = Xᵀy. If XᵀX is invertible, solution is w = (XᵀX)⁻¹Xᵀy — **normal equation**. No gradient descent needed; one matrix inversion gives answer. But inverting XᵀX costs O(d³) for d features. When d is large, gradient descent with O(nd) per-step cost is more practical. Closed-form solutions are elegant; iterative methods scale.

### Neural ODEs

Residual networks compute h\_{t+1} = h\_t + f(h\_t), which is Euler step for ordinary differential equation dh/dt = f(h). **Neural ODEs** take this literally — parameterize continuous transformation and solve it with numerical ODE solver. Backward pass uses **adjoint method**, solving another ODE in reverse to compute gradients with constant memory cost regardless of depth. Neural ODEs enable continuous-depth networks, continuous normalizing flows, and time-series models with irregular sampling intervals.

### Variational Calculus

**Variational calculus** extends optimization from finding optimal numbers to finding optimal functions. In ML, it appears in **variational inference**: approximate intractable posterior p(z|x) with simpler distribution q(z) by minimizing KL divergence, or equivalently maximizing evidence lower bound (ELBO). Variational autoencoders (VAEs) use this, optimizing encoder and decoder jointly with **reparameterization trick** to backpropagate through random sampling.

### Information Geometry

**Information geometry** treats probability distributions as points on curved surface (manifold), with Fisher information matrix as metric. **Natural gradient descent** uses this metric to take steps that respect geometry of distribution space instead of flat Euclidean space, making optimization invariant to model parameterization. Theoretically beautiful, but computationally expensive — Fisher matrix is as big as Hessian.

## Recall

1. What does the derivative of the loss with respect to a weight tell you?
2. How does the chain rule give backpropagation?
3. Why does a stack of 20 sigmoid layers cause vanishing gradients?
4. Why is reverse-mode AD the right choice for neural networks?
5. What is the gradient of softmax plus cross-entropy with respect to the logits?

<details><summary>Answers</summary>

1. How much the loss changes per unit nudge of that weight: the direction and strength of the adjustment. It is the slope of the tangent line.
2. For nested functions, dL/dw is the product of local derivatives (for example dL/da × da/dz × dz/dw). Backpropagation multiplies these local derivatives from the loss back to each parameter.
3. The sigmoid derivative is at most 0.25, so the gradient is a product of 20 numbers each at most 0.25: 0.25²⁰ ≈ 10⁻¹². Early layers get almost no signal.
4. ML has millions of inputs (parameters) and one scalar output (loss). One reverse pass gives the derivative with respect to every input, at roughly 2–4× the cost of the forward pass.
5. ∇_z L = ŷ − y: predicted probability minus the true one-hot label.

</details>

## Related on BackpropBytes

- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [124 — Training loop stability](../topics/124-training-loop-stability.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
