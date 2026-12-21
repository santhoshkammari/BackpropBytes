# Optimization

## Idea

Optimization finds the best answer, such as the lowest loss. This section covers the theory: convex versus non-convex landscapes, constraints with Lagrangians and KKT, duality, and second-order methods.

## Picture

```mermaid
flowchart LR
    accTitle: Optimization
    accDescr: Flowchart: Objective f(x) blindfolded hiker; Convex one valley, local = global; Non-convex deep learning landscape; Constrained optimization; Lagrangian multipliers; KKT ...
  A["Objective f(x)<br/>blindfolded hiker"] --> B["Convex<br/>one valley, local = global"]
  A --> C["Non-convex<br/>deep learning landscape"]
  A --> D["Constrained optimization"]
  D --> E["Lagrangian<br/>multipliers"]
  E --> F["KKT conditions<br/>complementary slackness"]
  F --> G["Duality<br/>SVM kernel trick"]
  A --> H["Second-order methods"]
  H --> I["Newton, L-BFGS, K-FAC"]
```

**TL;DR:** This section covers optimization theory. Convex problems have one valley; any downhill path reaches global minimum. Reason linear regression, logistic regression, SVMs stay reliable. Non-convex problems = deep learning wilderness. Constrained optimization adds guardrails with Lagrangians and KKT conditions; duality makes SVMs and kernel methods work. Second-order methods use curvature information (**Hessian**) for faster convergence, but cost kills them at scale. For practical ML optimization algorithms — gradient descent, SGD, momentum, Adam, learning rate schedules — see Chapter 4: ML Optimization.

Optimization asks for best answer — lowest loss, tightest fit, widest margin. Every ML model does optimization under hood. Linear regression minimizes squared error. SVMs maximize margin. Neural networks minimize loss over millions of parameters. Math changes; question stays same: where bottom of landscape?

This section covers mathematical foundations: optimization landscape shape (convex vs. non-convex), constrained optimization with Lagrangians and KKT conditions, duality theory, second-order methods. These tools support everything from SVMs to variational inference.

## What Optimization Is

Imagine blindfolded hiker on huge landscape. Goal: find lowest point — deepest valley. Hiker cannot see terrain, only feel slope under feet. Ground tilts left, step left. Ground drops hard ahead, take bigger step. That is optimization. Move through unseen landscape using local downhill signal.

In math language, we have function f(x) and want input x\* that makes f as small as possible. Function f is **objective function** (in ML, usually loss function). Input x is **parameter vector** — in neural network, millions of weights and biases. Landscape is surface from plotting loss against all parameter values. Point lowest among nearby points is **local minimum**. Point lowest everywhere is **global minimum**. Blindfolded hiker wants global minimum, but often ends at good local one.

Fundamental tool is **gradient**, written ∇f(x). It is vector pointing in direction of steepest ascent, and its magnitude tells steepness. To go downhill, walk opposite gradient. That is core intuition behind gradient-based optimization. Most of what follows makes that move smarter.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="A loss curve with a local minimum and a lower global minimum. At the hiker's point the gradient points uphill to the left, so the step minus gradient goes right, downhill."><title>A loss curve with a local minimum and a lower global minimum. At the hiker's point the gradient points uphill to the left, so the step minus gradient goes right, downhill.</title><desc>The gradient points uphill, so the hiker steps the other way; the walk can stop in a local minimum that is not the global one.</desc>
<defs><marker id="b0205a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0205a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">loss f(x): the hiker's landscape</text>
<path class="ln" d="M40,60 C80,60 110,150 150,150 C190,150 210,90 250,90 C290,90 310,190 350,190 C400,190 430,90 460,50"/>
<circle class="fw" cx="150" cy="150" r="5"/><text class="s wa" x="150" y="174" text-anchor="middle">local min</text>
<circle class="fo" cx="350" cy="190" r="5"/><text class="s ok" x="350" y="212" text-anchor="middle">global min</text>
<circle class="fa" cx="300" cy="140" r="6"/><text class="s ac" x="290" y="160" text-anchor="end">hiker</text>
<line class="ln dash" x1="300" y1="146" x2="300" y2="222"/>
<line class="ln" x1="30" y1="222" x2="470" y2="222"/><text class="s m" x="466" y="214" text-anchor="end">x</text>
<path class="lw" d="M296,236 H238" marker-end="url(#b0205a2)"/><text class="s wa" x="294" y="256" text-anchor="end">∇f: uphill</text>
<path class="la" d="M304,236 H362" marker-end="url(#b0205a1)"/><text class="s ac" x="306" y="256">−∇f: the step</text>
</svg>
<figcaption>The gradient points uphill, so the hiker steps the other way; the walk can stop in a local minimum that is not the global one.</figcaption>
</figure>

#### 📍 Cross-Reference

Practical ML optimization toolkit — gradient descent, learning rate tuning, momentum, SGD, Adam, AdamW, learning rate schedules, saddle point navigation — lives in Chapter 4: ML Optimization. This section covers math theory: convexity, constrained optimization, duality, second-order methods.

## Convex vs. Non-Convex

Now terrain matters. Same gradient descent algorithm behaves very differently depending on landscape shape.

**Convex function** curves upward everywhere — think bowl. More precisely, draw straight line between any two points on graph; line stays above or on graph. No dips. No bumps. One smooth valley. Canonical example: f(x) = x², parabola. Mathematically, f is convex if for any two points x, y and any t ∈ [0, 1]:

```text
f(t·x + (1-t)·y) ≤ t·f(x) + (1-t)·f(y)
```

Inequality says: function value at blend of two inputs is at most blend of two function values. If this holds for your function, hard optimization part mostly done.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="The bowl f of x equals x squared. The straight chord between the points at x and y lies above the curve. At t equals one half, the chord value is above the curve value."><title>The bowl f of x equals x squared. The straight chord between the points at x and y lies above the curve. At t equals one half, the chord value is above the curve value.</title><desc>Pick any two points on a convex curve: the straight line between them never dips below the curve.</desc>
<text class="h" x="30" y="24">convex: the chord stays above the bowl</text>
<path class="la" d="M60,40 Q240,360 420,40"/>
<line class="lo" x1="110" y1="116.5" x2="390" y2="88.9"/>
<circle class="fo" cx="110" cy="116.5" r="5"/><circle class="fo" cx="390" cy="88.9" r="5"/>
<text class="s ok" x="102" y="112" text-anchor="end">f(x)</text><text class="s ok" x="398" y="84">f(y)</text>
<circle class="fo" cx="250" cy="102.7" r="4"/><text class="s ok" x="250" y="84" text-anchor="middle">t·f(x) + (1−t)·f(y)</text>
<line class="ln dash" x1="250" y1="108" x2="250" y2="194"/>
<circle class="fa" cx="250" cy="199.5" r="4"/><text class="s ac" x="250" y="222" text-anchor="middle">f(t·x + (1−t)·y)</text>
<line class="ln" x1="40" y1="234" x2="440" y2="234"/>
<line class="gr dash" x1="110" y1="122" x2="110" y2="234"/><line class="gr dash" x1="390" y1="94" x2="390" y2="234"/>
<text class="s" x="110" y="252" text-anchor="middle">x</text><text class="s" x="390" y="252" text-anchor="middle">y</text>
<text class="s m" x="250" y="252" text-anchor="middle">blend, t = ½</text>
</svg>
<figcaption>Pick any two points on a convex curve: the straight line between them never dips below the curve.</figcaption>
</figure>

Why? For convex functions, **every local minimum is global minimum**. No deceptive valleys. If blindfolded hiker finds flat spot at bottom of bowl, that spot is *bottom*. Gradient descent converges to this unique optimum (with small enough learning rate). No tricks. No restarts. No prayers.

**Convex set** is geometric cousin: region where line segment between any two interior points stays inside region. Filled circle is convex. Crescent moon is not. This matters because many optimization problems restrict x to feasible region. If region is convex and objective is convex, problem stays tractable.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Left: a filled circle; the segment between two inside points stays inside, so it is convex. Right: a crescent; the segment between its two tips leaves the shape, so it is not convex."><title>Left: a filled circle; the segment between two inside points stays inside, so it is convex. Right: a crescent; the segment between its two tips leaves the shape, so it is not convex.</title><desc>A set is convex when the segment between any two of its points stays inside; the crescent fails this test.</desc>
<text class="h" x="120" y="24" text-anchor="middle">convex set</text>
<circle class="bxo" cx="120" cy="104" r="62"/>
<line class="lo" x1="86" y1="78" x2="152" y2="132"/>
<circle class="fo" cx="86" cy="78" r="5"/><circle class="fo" cx="152" cy="132" r="5"/>
<text class="s ok" x="120" y="196" text-anchor="middle">segment stays inside</text>
<line class="gr" x1="240" y1="34" x2="240" y2="200"/>
<text class="h" x="360" y="24" text-anchor="middle">not convex</text>
<path class="bxw" d="M360,44 A60,60 0 0,0 360,164 A30,60 0 0,1 360,44 Z"/>
<line class="lw dash" x1="332" y1="59" x2="332" y2="149"/>
<circle class="fw" cx="332" cy="59" r="5"/><circle class="fw" cx="332" cy="149" r="5"/>
<text class="s wa" x="344" y="108">leaves</text>
<text class="s wa" x="360" y="196" text-anchor="middle">segment leaves the shape</text>
</svg>
<figcaption>A set is convex when the segment between any two of its points stays inside; the crescent fails this test.</figcaption>
</figure>

Classical ML lives mostly in convex territory. **Linear regression** with squared error gives paraboloid — one bottom, guaranteed. **Logistic regression** with log-loss is convex. **SVMs** minimize convex quadratic under linear constraints. Ridge and Lasso add convex penalties. For these models, gradient descent (or specialized solver) finds global optimum, not approximation. Strong guarantee. Big reason these models stay trustworthy.

Bad news: **non-convex function** has many valleys, ridges, plateaus, saddle points. Hiker landscape is no longer one bowl — it is mountain range. Deep learning loss functions are strongly non-convex. Layer interactions, nonlinear activations, huge dimensionality — all create landscape with enormous number of critical points. Gradient descent may find local minimum, but no guarantee of global one.

Remarkable empirical fact: this usually does not matter much. Reason involves saddle points, strange high-dimensional landscape structure, noise in SGD. But theory split matters: convex means relax; non-convex means use tools that handle uncertainty.

Related result: **Jensen's inequality**. For convex function f and random variable X, f(E[X]) ≤ E[f(X)]. Function of average is at most average of function. This supports Evidence Lower Bound (ELBO) in variational inference and explains why many ML bounds stay tight for convex objectives and loose for non-convex ones.

#### Key Insight

If you can prove loss function is convex, hard part is mostly solved. Optimizer becomes detail — almost any reasonable algorithm finds answer. Real ML difficulty: most interesting models make non-convex landscapes. Know terrain first. Then pick tools.

## Constrained Optimization

Everything so far was *unconstrained*: minimize f(x) with x free to roam anywhere. Real problems are stricter. Probabilities must sum to one. Budgets cannot be exceeded. Physical quantities cannot go negative. Resource allocations have upper bounds. **Constrained optimization** means minimize objective while keeping solution inside feasible region defined by constraints.

Constraints come in two flavors: **equality constraints** (g(x) = 0, solution lies exactly on surface) and **inequality constraints** (h(x) ≤ 0, solution stays on one side of boundary). Standard form:

```text
minimize f(x)
subject to  g_i(x) = 0  for i = 1, ..., m      (equality constraints)
            h_j(x) ≤ 0  for j = 1, ..., p      (inequality constraints)
```

### The Lagrangian Method

Core idea: turn constrained problem into unconstrained one by folding constraints into objective. For problem with equality constraints, **Lagrangian** is:

```text
L(x, λ) = f(x) + Σ λ_i · g_i(x)
```

Each constraint gets its own **Lagrange multiplier** λ\_i — new variable optimizer finds alongside x. At optimum, gradient of f must be proportional to gradient of each active constraint. Multipliers capture how strongly each constraint pulls solution.

Concrete example. Minimize f(x, y) = x² + y² (point closest to origin) subject to constraint x + y = 4 (point must lie on line x + y = 4). Without constraint, answer is (0, 0). With constraint, find point on line x + y = 4 closest to origin.

Lagrangian is L(x, y, λ) = x² + y² + λ(x + y − 4). Take partial derivatives. Set them to zero:

```text
∂L/∂x = 2x + λ = 0  →  x = -λ/2
∂L/∂y = 2y + λ = 0  →  y = -λ/2
∂L/∂λ = x + y - 4 = 0
```

From first two equations, x = y. Plug into constraint: 2x = 4, so x = y = 2 and λ = −4. Optimal point is (2, 2), closest point on line to origin. Multiplier λ = −4 gives sensitivity: if we relax constraint from x + y = 4 to x + y = 4 + ε, optimal objective decreases by about 4ε. Multiplier is constraint "price."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Contours of x squared plus y squared are circles around the origin. The line x plus y equals 4 touches the circle of radius root 8 at the point 2, 2. There the gradient of f is parallel to the gradient of the constraint, and grad f equals 4 times grad g."><title>Contours of x squared plus y squared are circles around the origin. The line x plus y equals 4 touches the circle of radius root 8 at the point 2, 2. There the gradient of f is parallel to the gradient of the constraint, and grad f equals 4 times grad g.</title><desc>The answer sits where a contour circle just touches the constraint line; there the two gradients point the same way.</desc>
<defs><marker id="b0205d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0205d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0205d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M90,250 H276" marker-end="url(#b0205d3)"/><text class="s m" x="276" y="268" text-anchor="middle">x</text>
<path class="ln" d="M90,250 V56" marker-end="url(#b0205d3)"/><text class="s m" x="78" y="62" text-anchor="middle">y</text>
<text class="s m" x="80" y="266" text-anchor="middle">0</text>
<path class="gr dash" d="M150,250 A60,60 0 0,0 90,190"/>
<path class="la" d="M203,250 A113,113 0 0,0 90,137"/>
<path class="gr dash" d="M250,250 A160,160 0 0,0 90,90"/>
<line class="lw" x1="80" y1="80" x2="260" y2="260"/><text class="s wa" x="100" y="76">x + y = 4</text>
<path class="la" d="M170,170 L218,122" marker-end="url(#b0205d1)"/>
<path class="lo" d="M170,170 L186,154" marker-end="url(#b0205d2)"/>
<text class="s ac" x="224" y="118">∇f = 4·∇g</text>
<circle class="fa" cx="170" cy="170" r="5"/><text class="s ac" x="160" y="176" text-anchor="end">(2, 2): f = 8</text>
<text class="h" x="296" y="40">minimize x² + y²</text>
<text class="s" x="296" y="62">on the line x + y = 4</text>
<text class="s m" x="296" y="92">circles: contours of f</text>
<text class="s m" x="296" y="112">best circle just touches</text>
<text class="s m" x="296" y="130">the line, at (2, 2)</text>
<text class="s" x="296" y="160">there ∇f ∥ ∇g</text>
<text class="s ok" x="296" y="184">answer (2, 2), λ = −4</text>
</svg>
<figcaption>The answer sits where a contour circle just touches the constraint line; there the two gradients point the same way.</figcaption>
</figure>

### KKT Conditions

Equality constraints are tidy. Inequality constraints add complexity. **Karush-Kuhn-Tucker (KKT) conditions** extend Lagrange multipliers to handle both types. For constrained optimization problem to have optimal solution, these four conditions must hold:

**1. Stationarity:** Gradient of Lagrangian with respect to x is zero. Same "gradient equals zero" rule, but now Lagrangian includes objective and constraint terms.

**2. Primal feasibility:** All constraints are satisfied. Solution must actually lie in feasible region — cannot minimize cost by spending money you do not have.

**3. Dual feasibility:** Multipliers for inequality constraints are non-negative (μ\_j ≥ 0). This makes inequality constraints act as penalties, not rewards. Negative multiplier would make constraint "help" objective instead of constrain it.

**4. Complementary slackness:** For each inequality constraint, either constraint is tight (h\_j(x) = 0, constraint is *active*) or its multiplier is zero (μ\_j = 0). Cannot have loose constraint and nonzero multiplier together. Optimizer only "pays attention" to constraints that are actually binding.

Complementary slackness is deepest rule. At optimum, inactive constraints do not matter — their multipliers are zero, so they add nothing to Lagrangian. Only *active* constraints shape solution. Same idea drives Support Vector Machines: only data points where margin constraint is tight (**support vectors**) determine decision boundary. Remove other training points. Solution stays same.

<figure class="dg">
<svg viewBox="0 0 480 316" role="img" aria-label="Two cases for the constraint x at most b. Top: the free minimum of f is inside the allowed region, the constraint is loose and its multiplier is zero. Bottom: the free minimum is outside, the answer sits on the boundary x equals b, the constraint is tight and its multiplier is positive."><title>Two cases for the constraint x at most b. Top: the free minimum of f is inside the allowed region, the constraint is loose and its multiplier is zero. Bottom: the free minimum is outside, the answer sits on the boundary x equals b, the constraint is tight and its multiplier is positive.</title><desc>Either the constraint is loose and its multiplier is zero, or the answer sits on the boundary and the multiplier is positive.</desc>
<text class="h" x="30" y="22">case 1: free min is allowed</text>
<rect class="bxo" x="30" y="34" width="230" height="110"/>
<text class="s ok" x="38" y="52">allowed: x ≤ b</text>
<line class="lw dash" x1="260" y1="34" x2="260" y2="144"/>
<path class="ln" d="M40,60 Q160,200 280,60"/>
<circle class="fa" cx="160" cy="130" r="5"/><text class="s ac" x="172" y="126">answer</text>
<text class="s" x="300" y="70">h(x) &lt; 0: loose</text>
<text class="s ok" x="300" y="92">so μ = 0</text>
<text class="s m" x="300" y="114">constraint does</text>
<text class="s m" x="300" y="132">not matter</text>
<line class="gr" x1="20" y1="160" x2="460" y2="160"/>
<text class="h" x="30" y="184">case 2: free min is not allowed</text>
<rect class="bxo" x="30" y="196" width="230" height="110"/>
<line class="lw dash" x1="260" y1="196" x2="260" y2="306"/>
<path class="ln" d="M220,200 Q340,348 460,200"/>
<circle class="fa" cx="260" cy="234" r="5"/><text class="s ac" x="236" y="222" text-anchor="end">answer at b</text>
<circle class="fb" cx="340" cy="274" r="5"/><circle class="ln" cx="340" cy="274" r="5"/>
<text class="s wa" x="352" y="298">free min</text>
<text class="s" x="40" y="258">h(x) = 0: tight</text>
<text class="s wa" x="40" y="280">so μ &gt; 0</text>
<text class="s m" x="266" y="300">b</text><text class="s m" x="266" y="138">b</text>
</svg>
<figcaption>Either the constraint is loose and its multiplier is zero, or the answer sits on the boundary and the multiplier is positive.</figcaption>
</figure>

### Duality

Every constrained optimization problem has twin: **dual problem**. Original is **primal**. Primal minimizes over x with constraints; dual maximizes over Lagrange multipliers. Dual comes from Lagrangian:

```text
Primal: minimize_x  f(x)  subject to constraints
Dual:   maximize_λ  min_x L(x, λ)  subject to λ ≥ 0
```

**Weak duality** always holds: dual optimum is lower bound on primal optimum. Dual cannot beat primal. **Strong duality** says they are equal — gap is zero — and holds when primal problem is convex and satisfies mild regularity conditions (Slater's condition, roughly meaning feasible region has interior point). When strong duality holds, solving dual equals solving primal, and dual is sometimes easier.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="On a number line the dual value rises from the left as it is maximized and the primal value falls from the right as it is minimized. With weak duality the best dual value d star is at most the best primal value p star, leaving a gap. With strong duality the gap is zero."><title>On a number line the dual value rises from the left as it is maximized and the primal value falls from the right as it is minimized. With weak duality the best dual value d star is at most the best primal value p star, leaving a gap. With strong duality the gap is zero.</title><desc>The dual climbs toward the primal from below; for convex problems that meet Slater's condition the two meet.</desc>
<defs><marker id="b0205f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0205f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">weak duality: always d* ≤ p*</text>
<line class="ln" x1="40" y1="70" x2="440" y2="70"/>
<path class="la" d="M50,58 H212" marker-end="url(#b0205f1)"/><text class="s ac" x="50" y="50">dual: max over λ</text>
<path class="lo" d="M430,58 H308" marker-end="url(#b0205f2)"/><text class="s ok" x="430" y="50" text-anchor="end">primal: min over x</text>
<circle class="fa" cx="220" cy="70" r="5"/><circle class="fo" cx="300" cy="70" r="5"/>
<text class="s ac" x="220" y="90" text-anchor="middle">d*</text><text class="s ok" x="300" y="90" text-anchor="middle">p*</text>
<path class="lw" d="M224,98 v6 h72 v-6"/><text class="s wa" x="260" y="120" text-anchor="middle">gap</text>
<text class="h" x="30" y="150">strong duality: gap = 0</text>
<line class="ln" x1="40" y1="176" x2="440" y2="176"/>
<path class="la" d="M50,176 H250" marker-end="url(#b0205f1)"/>
<path class="lo" d="M430,176 H270" marker-end="url(#b0205f2)"/>
<circle class="fa" cx="260" cy="176" r="6"/><text class="s" x="260" y="164" text-anchor="middle">d* = p*</text>
<text class="s m" x="440" y="150" text-anchor="end">convex + Slater</text>
</svg>
<figcaption>The dual climbs toward the primal from below; for convex problems that meet Slater's condition the two meet.</figcaption>
</figure>

SVMs are textbook example. Primal SVM is quadratic program over weight vector w. Dual is quadratic program over Lagrange multipliers α\_i, one per training point. Strong duality holds, so both give same solution. Dual has crucial advantage: it depends on training data only through dot products x\_i · x\_j. That makes **kernel trick** possible — replace dot product with kernel function K(x\_i, x\_j) that implicitly computes dot products in high-dimensional feature space, without building coordinates. Dual formulation does not only make SVMs solvable — it makes them powerful.

### LP and QP

Constrained optimization problems come in standard forms, each with specialized solvers. **Linear Programming (LP)** uses linear objective and linear constraints — supply chain routing, resource allocation, diet problems. **Quadratic Programming (QP)** adds quadratic objective with linear constraints — exact SVM formulation. **Semidefinite Programming (SDP)** constrains matrix to be positive semidefinite; this appears in kernel learning and relaxations of combinatorial problems.

**Interior point methods** are modern workhorse. Unlike simplex method (which walks along edges of feasible polytope), interior point methods move through interior, using barrier functions to stay away from constraint boundaries. They have polynomial-time complexity and scale well to large problems.

```python
import numpy as np
from scipy.optimize import linprog, minimize

# Linear Programming: diet problem
# Minimize cost: 2*bread + 3.5*milk + 8*cheese
# Subject to:
#   6*bread + 2*milk + 1*cheese >= 10  (protein)
#   1*bread + 8*milk + 7*cheese >= 15  (calcium)
#   all quantities >= 0

c = [2, 3.5, 8]
A_ub = [[-6, -2, -1], [-1, -8, -7]]  # negate for >= to <=
b_ub = [-10, -15]
bounds = [(0, None), (0, None), (0, None)]

result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
print(f"Bread={result.x[0]:.2f}, Milk={result.x[1]:.2f}, "
      f"Cheese={result.x[2]:.2f}")
print(f"Minimum cost: ${result.fun:.2f}")

# Constrained nonlinear: minimize x^2 + y^2 subject to x + y = 4
# Using Lagrangian approach via scipy
def objective(xy):
    return xy[0]**2 + xy[1]**2

constraint = {'type': 'eq', 'fun': lambda xy: xy[0] + xy[1] - 4}
result = minimize(objective, [0, 0], constraints=constraint)
print(f"\nClosest point on x+y=4 to origin: ({result.x[0]:.2f}, {result.x[1]:.2f})")
print(f"Distance squared: {result.fun:.2f}")  # 8.0
```

#### Watch Out

When converting "≥" constraints for solvers that expect "≤", negate both sides. Most common source of sign errors in constrained optimization. Always plug solution back into original constraints. Correct solution to wrong problem is worse than useless.

## Second-Order Methods

Hessian intuition is hard. Theory is clear, equations are clear, but "curvature matrix" for network with 100 million parameters is hard to picture. So here is practical view: what these methods do, why they exist, why people rarely use them.

Gradient descent uses **gradient** — first-order information. It knows downhill direction, but not how slope *changes*. **Second-order methods** use **Hessian** — matrix of second partial derivatives — which tells *curvature* of landscape. Hessian shows whether slope gets steeper or flatter, and in which directions.

Canonical second-order method is **Newton's method**. Instead of step proportional to gradient, Newton's method takes step proportional to inverse Hessian times gradient:

```text
x_new = x_old - H⁻¹ · ∇f(x_old)
```

Why? Hessian tells shape of local bowl. If bowl is wide (gentle curvature), Hessian says "take bigger step." If narrow (steep curvature), it says "take smaller step." Newton's method adjusts step size and direction to match local geometry, so it can converge in far fewer steps — often one step for quadratic functions, because quadratic approximation is exact.

For pure quadratic like f(x) = (1/2)xᵀAx − bᵀx, Newton's method finds exact minimum in one step, regardless of how badly conditioned A is. Gradient descent on same problem may need thousands of steps if A has wide spread of eigenvalues. That is appeal of second-order methods: they resist ill-conditioning that hurts first-order methods.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Contours of a long narrow bowl. Gradient descent zigzags across the narrow valley in many steps. Newton's method jumps straight to the minimum in one step."><title>Contours of a long narrow bowl. Gradient descent zigzags across the narrow valley in many steps. Newton's method jumps straight to the minimum in one step.</title><desc>On a narrow bowl the gradient points across the valley, so gradient descent zigzags; Newton uses curvature and lands in one step.</desc>
<defs><marker id="b0205g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0205g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<ellipse class="gr" cx="240" cy="110" rx="210" ry="80"/>
<ellipse class="gr" cx="240" cy="110" rx="140" ry="54"/>
<ellipse class="gr" cx="240" cy="110" rx="70" ry="27"/>
<circle class="fo" cx="240" cy="110" r="5"/>
<polyline class="lw" points="70,80 100,144 134,82 166,136 192,92 212,126 226,102 233,113"/>
<path class="la" d="M70,80 L233,109" marker-end="url(#b0205g1)"/>
<circle class="fa" cx="70" cy="80" r="5"/><text class="s" x="62" y="70" text-anchor="end">start</text>
<text class="s ok" x="252" y="104">min</text>
<line class="lw" x1="40" y1="212" x2="70" y2="212"/><text class="s wa" x="80" y="216">gradient descent: zigzag, many steps</text>
<line class="la" x1="40" y1="236" x2="70" y2="236"/><text class="s ac" x="80" y="240">Newton: one step (quadratic)</text>
</svg>
<figcaption>On a narrow bowl the gradient points across the valley, so gradient descent zigzags; Newton uses curvature and lands in one step.</figcaption>
</figure>

Problem is cost. Hessian for model with n parameters is n × n matrix. For network with 10 million parameters, that is 10^14 entries — roughly 400 terabytes in single precision. Cannot compute it. Cannot store it. Cannot invert it. Even approximate methods struggle at this scale.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="Log-scale bars of numbers to store for n equals ten million parameters: the gradient has ten to the 7, L-BFGS with m equals 10 has ten to the 8, the full Hessian has ten to the 14."><title>Log-scale bars of numbers to store for n equals ten million parameters: the gradient has ten to the 7, L-BFGS with m equals 10 has ten to the 8, the full Hessian has ten to the 14.</title><desc>The Hessian needs n² numbers, ten million times more than the gradient; L-BFGS keeps only m gradient-sized vectors.</desc>
<text class="h" x="30" y="24">numbers to store, n = 10⁷ params</text>
<text class="s m" x="30" y="44">log scale: one tick = ×10</text>
<text class="s" x="122" y="78" text-anchor="end">gradient n</text>
<rect class="bxo" x="130" y="62" width="140" height="24"/><text class="s ok" x="278" y="78">10⁷</text>
<text class="s" x="122" y="116" text-anchor="end">L-BFGS m·n</text>
<rect class="bxa" x="130" y="100" width="160" height="24"/><text class="s ac" x="298" y="116">10⁸ (m = 10)</text>
<text class="s" x="122" y="154" text-anchor="end">Hessian n²</text>
<rect class="bxw" x="130" y="138" width="280" height="24"/><text class="s wa" x="418" y="154">10¹⁴</text>
<line class="ln" x1="130" y1="174" x2="410" y2="174"/>
<path class="ln" d="M130,174 v5 M150,174 v5 M170,174 v5 M190,174 v5 M210,174 v5 M230,174 v5 M250,174 v5 M270,174 v5 M290,174 v5 M310,174 v5 M330,174 v5 M350,174 v5 M370,174 v5 M390,174 v5 M410,174 v5"/>
<text class="s m" x="130" y="192" text-anchor="middle">1</text><text class="s m" x="270" y="192" text-anchor="middle">10⁷</text><text class="s m" x="410" y="192" text-anchor="middle">10¹⁴</text>
</svg>
<figcaption>The Hessian needs n² numbers, ten million times more than the gradient; L-BFGS keeps only m gradient-sized vectors.</figcaption>
</figure>

**L-BFGS** (Limited-memory Broyden-Fletcher-Goldfarb-Shanno) is most practical second-order-ish method. It does not compute Hessian. Instead, it approximates inverse Hessian using last m gradient evaluations (typically m = 5-20). Memory cost is O(mn) instead of O(n²), which is manageable. L-BFGS works well when parameter count is moderate (thousands to low millions) and function is smooth. It is default optimizer in scipy's `minimize` function and works very well for logistic regression, CRFs, other classical models. But for deep learning with hundreds of millions of parameters and noisy mini-batch gradients, L-BFGS does not shine.

**K-FAC** (Kronecker-Factored Approximate Curvature, Martens and Grosse, 2015) is designed for neural networks. It approximates Fisher information matrix (closely related to Hessian for neural networks) using Kronecker products of smaller matrices, one per layer. This cuts n² cost to something tractable. K-FAC has shown speedups over SGD on some benchmarks, but adds significant implementation complexity and memory overhead. It is active research area, not mainstream tool.

Bottom line: first-order methods dominate deep learning because Hessian is too expensive to compute, and noise in mini-batch gradients weakens second-order approximations anyway. Adam is, in one sense, cheap second-order approximation — its second-moment estimate v tracks diagonal of Hessian (roughly: curvature in each parameter direction independently). It captures most important curvature information at negligible cost. Practical second-order deep learning optimization is still open problem.

We started with simplest picture: blindfolded hiker feeling slope, stepping downhill. Convex landscapes are friendly — one valley, guaranteed convergence. Non-convex landscapes hide deceptive structure. Jensen's inequality links convexity to probabilistic bounds across ML.

Constrained optimization gave us Lagrangians, KKT conditions, duality, kernel trick that makes SVMs work. Second-order methods showed what is missing (curvature information) and why cost is too high (Hessian is too big).

For practical optimization algorithms that power ML training — gradient descent, momentum, Adam, learning rate schedules, strategies for navigating saddle points — continue to Chapter 4: ML Optimization.

## Recall

1. Why is a convex loss easy to optimize?
2. In the example 'minimize x² + y² subject to x + y = 4', what is the answer and what does λ mean?
3. What does complementary slackness say, and how does it relate to SVMs?
4. Why does the SVM dual make the kernel trick possible?
5. Why are second-order methods rarely used in deep learning?

<details><summary>Answers</summary>

1. For convex functions every local minimum is the global minimum, so gradient descent (with a small enough learning rate) reaches the unique optimum.
2. The optimum is (2, 2) with λ = −4. The multiplier is the constraint's price: relaxing the constraint to 4 + ε changes the optimal objective by about 4ε.
3. For each inequality constraint, either it is tight or its multiplier is zero. Only active constraints shape the solution. In SVMs only the support vectors (tight margin constraints) set the decision boundary.
4. The dual depends on training data only through dot products x_i · x_j, so you can replace them with a kernel function K(x_i, x_j).
5. The Hessian is n × n. For 10 million parameters that is 10^14 entries, too big to compute, store or invert, and mini-batch noise weakens the approximation anyway.

</details>

## Related on BackpropBytes

- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [SciPy](../learn/29-scipy.html)
- [03 Mathematical Foundations](../parts/03-mathematical-foundations.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
