# Support Vector Machines

*Margins · Kernels · The Dual · Interview Depth*

## Idea
An SVM draws the widest possible road between two classes. Only the points on the road edge (support vectors) decide it. Soft margins handle messy data, and kernels give curved boundaries without building the high-dimensional features.

## Picture
```mermaid
flowchart LR
    accTitle: Support Vector Machines
    accDescr: Flowchart: Labeled points; Find widest margin; Support vectors fix the boundary; Soft margin: slack plus C; Hinge loss plus L2 penalty; Dual form: data only as dot products; ...
  A["Labeled points"] --> B["Find widest margin"]
  B --> C["Support vectors fix the boundary"]
  B --> D["Soft margin: slack plus C"]
  D --> E["Hinge loss plus L2 penalty"]
  B --> F["Dual form: data only as dot products"]
  F --> G["Kernel trick: K replaces dot product"]
  G --> H["RBF kernel with gamma"]
  E --> I["Grid search C and gamma, scaled pipeline"]
  H --> I
```

Support Vector Machines look intimidating — "Lagrangian dual" and "Mercer's theorem" do that. Core idea: geometric, intuitive. Concepts like margin maximization, kernel trick, and structural risk minimization show up across modern ML. Dive starts here.

Support Vector Machines came from Vladimir Vapnik and Corinna Cortes in 1995 paper "Support-Vector Networks." Late 1990s through early 2010s, they dominated machine learning — text classification, handwriting recognition, bioinformatics. Deep learning took crown. SVMs stayed. Right tool in some settings, and ideas behind them — margin maximization, kernel trick, structural risk minimization — show up across modern ML.

## The Line-Drawing Problem

Imagine email spam classifier. Two features per email — frequency of word "free" and frequency of exclamation marks. Plot six emails on flat surface: three spam (red dots), three legitimate (blue dots). They separate cleanly — red dots in one region, blue dots in another.

Now draw line between them. One side: spam. Other side: not spam.

Problem: infinitely many lines work. Tilt left. Shift up. Make angle steeper. All classify these six emails perfectly. Which line do you pick?

Naive approach says "any line that works is fine." Bad idea. New email arrives. If line hugs red dots, slightly unusual email can land on wrong side. Need breathing room. Need line that gives best chance on unseen emails.

That instinct — wanting breathing room — is SVM foundation.

## Margin and Support Vectors

Picture separating line as road between two neighborhoods. One side: spam emails. Other side: legitimate emails. **Margin** is road width — distance between decision boundary and nearest data points from each class.

SVMs pick widest road possible. Whole idea.

Data points on road edge — closest to boundary from each side — are **support vectors**. Key insight: only those edge points determine boundary. Other data points do not matter. Delete them, move them, add thousands more — if support vectors stay same, decision boundary stays same.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Spam squares and legit circles. The boundary w·x + b = 0 runs between two dashed margin lines w·x + b = +1 and −1. Three points sit on the margin lines and are ringed: the support vectors. The road width is 2 over the length of w."><title>Spam squares and legit circles. The boundary w·x + b = 0 runs between two dashed margin lines w·x + b = +1 and −1. Three points sit on the margin lines and are ringed: the support vectors. The road width is 2 over the length of w.</title><desc>Only the ringed points on the road edges (support vectors) fix the boundary; the road width is 2/‖w‖.</desc>
<defs><marker id="b0505bo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="30" width="260" height="260" rx="0"/>
<polygon class="bxa" points="30,134 186,290 290,290 290,264 56,30 30,30"/>
<line class="ln dash" x1="30" y1="134" x2="186" y2="290"/>
<line class="ln dash" x1="290" y1="264" x2="56" y2="30"/>
<line class="la" x1="30" y1="69" x2="251" y2="290"/>
<circle class="fm" cx="108" cy="212" r="5"/>
<circle class="fm" cx="69" cy="238" r="5"/>
<circle class="fm" cx="95" cy="264" r="5"/>
<circle class="fm" cx="56" cy="186" r="5"/>
<circle class="fm" cx="121" cy="269.2" r="5"/>
<rect class="bxw" x="155" y="129" width="10" height="10" rx="1"/>
<rect class="bxw" x="181" y="155" width="10" height="10" rx="1"/>
<rect class="bxw" x="220" y="103" width="10" height="10" rx="1"/>
<rect class="bxw" x="233" y="64" width="10" height="10" rx="1"/>
<rect class="bxw" x="194" y="77" width="10" height="10" rx="1"/>
<circle class="lo" cx="160.0" cy="134.0" r="10"/>
<circle class="lo" cx="186.0" cy="160.0" r="10"/>
<circle class="lo" cx="108.0" cy="212.0" r="10"/>
<path class="lo" d="M108.0,212.0 L171.0,149.0" marker-end="url(#b0505bo)"/>
<text class="s" x="306" y="54">w·x + b = +1</text>
<text class="s m" x="306" y="70">(spam edge)</text>
<text class="s ac" x="306" y="110">w·x + b = 0</text>
<text class="s m" x="306" y="126">(boundary)</text>
<text class="s" x="306" y="166">w·x + b = −1</text>
<text class="s m" x="306" y="182">(legit edge)</text>
<text class="s ok" x="306" y="226">road width</text>
<text class="s ok" x="306" y="242">= 2 / ‖w‖</text>
<text class="s ok" x="306" y="278">○ = support vector</text>
<rect class="bxw" x="30" y="300" width="10" height="10" rx="1"/>
<text class="s" x="46" y="310">spam</text>
<circle class="fm" cx="110" cy="305" r="5"/>
<text class="s" x="120" y="310">legit</text>
</svg>
<figcaption>Only the ringed points on the road edges (support vectors) fix the boundary; the road width is 2/‖w‖.</figcaption>
</figure>

First hearing this feels wrong. How can handful of points determine boundary that generalizes? Geometry explains it. Widest road between two groups is determined by points that constrain road width. Interior points sit too far away to matter.

In two dimensions, boundary is line. In three dimensions, flat plane. In higher dimensions, **hyperplane** — an (n−1)-dimensional flat surface cutting through n-dimensional space. Word sounds scary. Intuition stays same: find widest road between classes.

## The Math Behind the Widest Road

Now see what optimizer does. Hyperplane is defined by weight vector **w** and bias term **b**. For any point **x**, decision function is w·x + b. One side gives positive value, other side negative value, points on hyperplane give zero.

Distance from any point x\_i to hyperplane is |w·x\_i + b| / ‖w‖. Denominator — ‖w‖, length of weight vector — matters. Same hyperplane can use many different (w, b) pairs. Scale both w and b by same constant, hyperplane stays same but raw scores change. That is difference between **functional margin** (raw score y\_i(w·x\_i + b), scale-dependent) and **geometric margin** (actual distance y\_i(w·x\_i + b) / ‖w‖, scale-independent).

To remove scale ambiguity, use convention: scale w and b so support vectors — closest points — have functional margin exactly 1. That is, y\_i(w·x\_i + b) = 1 for support vectors. With this convention, geometric margin — actual road width — becomes 2/‖w‖.

Maximizing 2/‖w‖ is same as minimizing ‖w‖, which is same as minimizing ½‖w‖². So SVM optimization problem in **primal form** is: minimize ½‖w‖² subject to y\_i(w·x\_i + b) ≥ 1 for every training point. Simple rule. Minimize weight-vector length while keeping every point on correct side of margin.

The ½ makes derivative cleaner. Nothing deeper.

## When the Road Gets Messy — Soft Margin and C

Widest-road story assumed clean separation. Real email data looks messier. Some legitimate emails contain word "free." Some spam emails use professional restraint. Red and blue dots overlap. No line separates them perfectly.

**Hard margin SVM** allows zero violations — every point must stay on correct side of margin. If data is not linearly separable, optimization has no solution. Even when data is separable, one noisy point — one spam email that looks suspiciously professional — can squeeze road almost to nothing and make model fragile.

Fix: **soft margin SVM**. Introduce **slack variables** (ξ\_i) so some points can violate margin or even land on wrong side. Optimization becomes: minimize ½‖w‖² + C × Σξ\_i, subject to y\_i(w·x\_i + b) ≥ 1 − ξ\_i and ξ\_i ≥ 0.

**C parameter** controls this trade-off. Think of C as strictness dial.

Crank C high, optimizer pays heavily for every violation. It will chase correct training classifications even if that means narrow road bending around outliers. High C means low bias, high variance — model memorizes training data. Push C toward zero, optimizer cares more about road width than correctness. It tolerates misclassifications to get wider, smoother road. Low C means high bias, low variance — model generalizes but can miss patterns.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two panels with one spam outlier near the legit side. Low C: a wide road; the outlier sits on the wrong side with slack xi. High C: the road tilts and narrows to get the outlier right."><title>Two panels with one spam outlier near the legit side. Low C: a wide road; the outlier sits on the wrong side with slack xi. High C: the road tilts and narrows to get the outlier right.</title><desc>Low C buys a wide road and pays slack ξ for a few violations; high C squeezes the road to fit every point.</desc>
<rect class="bx" x="20" y="50" width="200" height="200" rx="0"/>
<text class="h" x="120" y="22" text-anchor="middle">Low C</text>
<text class="s m" x="120" y="40" text-anchor="middle">wide road, some slack</text>
<line class="ln dash" x1="20" y1="130" x2="140" y2="250"/>
<line class="la" x1="20" y1="80" x2="190" y2="250"/>
<line class="ln dash" x1="40" y1="50" x2="220" y2="230"/>
<circle class="fm" cx="80" cy="190" r="5"/>
<circle class="fm" cx="50" cy="210" r="5"/>
<circle class="fm" cx="70" cy="230" r="5"/>
<circle class="fm" cx="40" cy="170" r="5"/>
<circle class="fm" cx="90" cy="234" r="5"/>
<rect class="bxw" x="115" y="125" width="10" height="10" rx="1"/>
<rect class="bxw" x="135" y="145" width="10" height="10" rx="1"/>
<rect class="bxw" x="165" y="105" width="10" height="10" rx="1"/>
<rect class="bxw" x="175" y="75" width="10" height="10" rx="1"/>
<rect class="bxw" x="145" y="85" width="10" height="10" rx="1"/>
<rect class="bxw" x="87" y="157" width="10" height="10" rx="1"/>
<path class="lw" d="M92.0,162.0 L122.0,132.0"/>
<text class="wa" x="101" y="143" text-anchor="end">ξ</text>
<rect class="bx" x="260" y="50" width="200" height="200" rx="0"/>
<text class="h" x="360" y="22" text-anchor="middle">High C</text>
<text class="s m" x="360" y="40" text-anchor="middle">narrow road, no errors</text>
<line class="ln dash" x1="260" y1="159" x2="460" y2="209"/>
<line class="la" x1="260" y1="153" x2="460" y2="203"/>
<line class="ln dash" x1="260" y1="147" x2="460" y2="197"/>
<circle class="fm" cx="320" cy="190" r="5"/>
<circle class="fm" cx="290" cy="210" r="5"/>
<circle class="fm" cx="310" cy="230" r="5"/>
<circle class="fm" cx="280" cy="170" r="5"/>
<circle class="fm" cx="330" cy="234" r="5"/>
<rect class="bxw" x="355" y="125" width="10" height="10" rx="1"/>
<rect class="bxw" x="375" y="145" width="10" height="10" rx="1"/>
<rect class="bxw" x="405" y="105" width="10" height="10" rx="1"/>
<rect class="bxw" x="415" y="75" width="10" height="10" rx="1"/>
<rect class="bxw" x="385" y="85" width="10" height="10" rx="1"/>
<rect class="bxw" x="327" y="157" width="10" height="10" rx="1"/>
<text class="s" x="240" y="276" text-anchor="middle">C sets the price of each violation.</text>
<text class="s m" x="240" y="294" text-anchor="middle">High C: low bias, high variance. Low C: the reverse.</text>
</svg>
<figcaption>Low C buys a wide road and pays slack ξ for a few violations; high C squeezes the road to fit every point.</figcaption>
</figure>

C is *inverted* relative to regularization strength λ in ridge or lasso regression. In ridge, high λ means more regularization (simpler model). In SVMs, high C means *less* regularization (more complex model). Same concept — balancing fit versus simplicity — but knob turns opposite way.

## Hinge Loss — The Loss Function Hiding Inside SVMs

Another view of soft margin SVM connects it to rest of machine learning. Rewrite optimization as: minimize ½‖w‖² + C × Σ max(0, 1 − y\_i(w·x\_i + b)).

That max(0, 1 − y\_i f(x\_i)) term is **hinge loss**. It is zero when point is classified correctly with margin ≥ 1. It grows linearly as point drifts into margin or crosses wrong side. Name "hinge" comes from shape — flat at zero, then straight ramp, with sharp bend where they meet.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Loss against the margin y times f of x. Zero-one loss is a step at 0. Hinge loss is 1 minus the margin until the margin reaches 1, then exactly 0. Log-loss decays smoothly and never reaches 0."><title>Loss against the margin y times f of x. Zero-one loss is a step at 0. Hinge loss is 1 minus the margin until the margin reaches 1, then exactly 0. Log-loss decays smoothly and never reaches 0.</title><desc>Hinge loss is exactly 0 once a point is past the margin, so only points near the road shape the SVM.</desc>
<defs><marker id="b0505en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M60,210 H450" marker-end="url(#b0505en)"/>
<path class="ln" d="M60,210 V20" marker-end="url(#b0505en)"/>
<text class="s m" x="56" y="14">loss</text>
<line class="gr dash" x1="212" y1="210" x2="212" y2="30"/>
<line class="gr dash" x1="288" y1="210" x2="288" y2="30"/>
<path class="ln" d="M60,150 L212,150 L212,210 L440,210"/>
<path class="lo" d="M60,82.4 L64.8,85.7 L69.5,88.9 L74.2,92.2 L79,95.4 L83.8,98.6 L88.5,101.7 L93.2,104.8 L98,107.9 L102.8,111 L107.5,114 L112.2,116.9 L117,119.9 L121.8,122.8 L126.5,125.6 L131.2,128.4 L136,131.2 L140.8,133.9 L145.5,136.6 L150.2,139.2 L155,141.8 L159.8,144.3 L164.5,146.8 L169.2,149.2 L174,151.6 L178.8,153.9 L183.5,156.1 L188.2,158.3 L193,160.4 L197.8,162.5 L202.5,164.5 L207.2,166.5 L212,168.4 L216.8,170.3 L221.5,172 L226.2,173.8 L231,175.4 L235.8,177.1 L240.5,178.6 L245.2,180.1 L250,181.6 L254.7,182.9 L259.5,184.3 L264.2,185.6 L269,186.8 L273.8,188 L278.5,189.1 L283.2,190.2 L288,191.2 L292.8,192.2 L297.5,193.1 L302.2,194 L307,194.9 L311.8,195.7 L316.5,196.5 L321.2,197.2 L326,197.9 L330.8,198.6 L335.5,199.2 L340.2,199.8 L345,200.4 L349.8,200.9 L354.5,201.4 L359.2,201.9 L364,202.4 L368.8,202.8 L373.5,203.2 L378.2,203.6 L383,204 L387.8,204.3 L392.5,204.7 L397.2,205 L402,205.3 L406.8,205.5 L411.5,205.8 L416.2,206 L421,206.3 L425.8,206.5 L430.5,206.7 L435.2,206.9 L440,207.1"/>
<path class="la" d="M60,30 L288,210 L440,210"/>
<text class="s m" x="67.6" y="142">0-1</text>
<text class="s ac" x="136" y="84">hinge</text>
<text class="s ok" x="341.2" y="191.2">log-loss</text>
<text class="s m" x="60" y="228" text-anchor="middle">−2</text>
<text class="s m" x="212" y="228" text-anchor="middle">0</text>
<text class="s m" x="288" y="228" text-anchor="middle">1</text>
<text class="s m" x="440" y="228" text-anchor="middle">3</text>
<text class="s m" x="250" y="250" text-anchor="middle">margin y·f(x): wrong side ← → right side</text>
<text class="s" x="364" y="228" text-anchor="middle"></text>
<text class="s m" x="54" y="214" text-anchor="end">0</text>
<text class="s m" x="54" y="154" text-anchor="end">1</text>
<text class="s m" x="54" y="94" text-anchor="end">2</text>
<text class="s m" x="54" y="34" text-anchor="end">3</text>
</svg>
<figcaption>Hinge loss is exactly 0 once a point is past the margin, so only points near the road shape the SVM.</figcaption>
</figure>

Viewed this way, soft margin SVM does familiar thing: minimize loss function (hinge loss) plus regularization term (½‖w‖², L2 regularization). Same structure as logistic regression with L2 regularization — only loss function changes. Logistic regression uses log-loss, which decays smoothly. Hinge loss cuts off at zero: once point is far enough on correct side, SVM stops caring. That is why SVMs produce sparse solutions — most points contribute zero loss, and only support vectors matter.

Internalize this connection. SVMs are not alien formulation. They are linear model with particular loss function and L2 regularization. Magic is not in loss — magic is in kernel trick, coming next.

## When Lines Aren't Enough — The Kernel Trick

Back to email classifier. Suppose spam pattern is not high frequency of "free" or high count of exclamation marks alone. Suppose it is specific *combination* — emails where both features fall in particular range. On 2D plot, spam emails form cluster in middle, surrounded by legitimate emails. No line separates them. No hyperplane in original feature space works.

Classic response: project data into higher-dimensional space where it *does* become linearly separable. Add third feature — say, z = x² + y² — and concentric clusters in 2D lift apart in 3D, where flat plane can separate them. Math guarantee helps: given enough dimensions, any finite dataset becomes linearly separable. This is Cover's theorem.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Left: spam points form a cluster in the middle, legit points a ring around it; no line separates them. Right: the same points plotted with x across and z equal x squared plus y squared up; the cluster sits low, the ring high, and a flat line separates them."><title>Left: spam points form a cluster in the middle, legit points a ring around it; no line separates them. Right: the same points plotted with x across and z equal x squared plus y squared up; the cluster sits low, the ring high, and a flat line separates them.</title><desc>Adding z = x² + y² lifts the outer ring above the inner cluster, so a flat cut separates them.</desc>
<defs><marker id="b0505fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="50" width="190" height="190" rx="0"/>
<text class="s" x="125" y="24" text-anchor="middle">original 2D</text>
<text class="s wa" x="125" y="40" text-anchor="middle">no line works</text>
<circle class="fm" cx="196.9" cy="130.4" r="5"/>
<circle class="fm" cx="174.6" cy="90.9" r="5"/>
<circle class="fm" cx="133.4" cy="72.1" r="5"/>
<circle class="fm" cx="88.9" cy="81.1" r="5"/>
<circle class="fm" cx="58.2" cy="114.5" r="5"/>
<circle class="fm" cx="53.1" cy="159.6" r="5"/>
<circle class="fm" cx="75.4" cy="199.1" r="5"/>
<circle class="fm" cx="116.6" cy="217.9" r="5"/>
<circle class="fm" cx="161.1" cy="208.9" r="5"/>
<circle class="fm" cx="191.8" cy="175.5" r="5"/>
<rect class="bxw" x="140.6" y="133.6" width="10" height="10" rx="1"/>
<rect class="bxw" x="121.5" y="118.5" width="10" height="10" rx="1"/>
<rect class="bxw" x="104.1" y="125.4" width="10" height="10" rx="1"/>
<rect class="bxw" x="100.6" y="149.6" width="10" height="10" rx="1"/>
<rect class="bxw" x="117.6" y="161.5" width="10" height="10" rx="1"/>
<rect class="bxw" x="135.3" y="155.2" width="10" height="10" rx="1"/>
<rect class="bxw" x="124.3" y="144.3" width="10" height="10" rx="1"/>
<path class="la" d="M226,145 H250" marker-end="url(#b0505fa)"/>
<rect class="bx" x="270" y="50" width="190" height="190" rx="0"/>
<text class="s" x="365" y="24" text-anchor="middle">add z = x² + y²</text>
<text class="s ok" x="365" y="40" text-anchor="middle">flat cut works</text>
<circle class="fm" cx="436.9" cy="87.5" r="5"/>
<circle class="fm" cx="414.6" cy="87.5" r="5"/>
<circle class="fm" cx="373.4" cy="87.5" r="5"/>
<circle class="fm" cx="328.9" cy="87.5" r="5"/>
<circle class="fm" cx="298.2" cy="87.5" r="5"/>
<circle class="fm" cx="293.1" cy="87.5" r="5"/>
<circle class="fm" cx="315.4" cy="87.5" r="5"/>
<circle class="fm" cx="356.6" cy="87.5" r="5"/>
<circle class="fm" cx="401.1" cy="87.5" r="5"/>
<circle class="fm" cx="431.8" cy="87.5" r="5"/>
<rect class="bxw" x="380.6" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="361.5" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="344.1" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="340.6" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="357.6" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="375.3" y="221.8" width="10" height="10" rx="1"/>
<rect class="bxw" x="364.3" y="233.9" width="10" height="10" rx="1"/>
<line class="lo" x1="270" y1="166.1" x2="460" y2="166.1"/>
<text class="s ok" x="456" y="160.1" text-anchor="end">z = 0.35</text>
<text class="s m" x="365" y="258" text-anchor="middle">side view: x across, z up</text>
<rect class="bxw" x="30" y="270" width="10" height="10" rx="1"/>
<text class="s" x="46" y="280">spam</text>
<circle class="fm" cx="110" cy="275" r="5"/>
<text class="s" x="120" y="280">legit</text>
</svg>
<figcaption>Adding z = x² + y² lifts the outer ring above the inner cluster, so a flat cut separates them.</figcaption>
</figure>

Problem with this approach: cost. Mapping function φ can send 2-dimensional data into space with hundreds, thousands, or millions of dimensions. Computing φ(x) for every data point, storing those vectors, and computing dot products between them becomes brutally expensive.

Here comes trick. Look closely at SVM optimization problem, and one fact jumps out: *data points appear only as dot products with each other*. Optimizer never needs actual coordinates in high-dimensional space. It only needs dot product φ(x\_i) · φ(x\_j) for pairs of points.

**Kernel function** K(x\_i, x\_j) computes that high-dimensional dot product directly from original low-dimensional coordinates, without performing mapping φ. You get result of high-dimensional work without paying full cost of going there.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Worked example with x equal (1, 2) and y equal (3, 1). Long way: map both to three numbers, phi of x is (1, 2.83, 4) and phi of y is (9, 4.24, 1), then dot product 9 plus 12 plus 4 equals 25. Short way: kernel (x·y) squared equals 5 squared equals 25. Same answer."><title>Worked example with x equal (1, 2) and y equal (3, 1). Long way: map both to three numbers, phi of x is (1, 2.83, 4) and phi of y is (9, 4.24, 1), then dot product 9 plus 12 plus 4 equals 25. Short way: kernel (x·y) squared equals 5 squared equals 25. Same answer.</title><desc>The kernel gets the high-dimensional dot product (25) straight from the original 2D points, without building φ(x).</desc>
<defs><marker id="b0505go" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0505gw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="110" width="96" height="56" rx="5"/>
<text class="s" x="68" y="134.2" text-anchor="middle">x = (1, 2)</text>
<text class="s" x="68" y="150.2" text-anchor="middle">y = (3, 1)</text>
<text class="s wa" x="150" y="26">long way: build φ, then dot</text>
<path class="lw" d="M116,126 C130,80 130,56 148,56" marker-end="url(#b0505gw)"/>
<rect class="bxw" x="152" y="36" width="150" height="40" rx="5"/>
<text class="s" x="227" y="52.2" text-anchor="middle">φ(x) = (1, 2.83, 4)</text>
<text class="s" x="227" y="68.2" text-anchor="middle">φ(y) = (9, 4.24, 1)</text>
<path class="lw" d="M302,56 H318" marker-end="url(#b0505gw)"/>
<rect class="bxw" x="322" y="36" width="138" height="40" rx="5"/>
<text class="s" x="391" y="52.2" text-anchor="middle">9 + 12 + 4</text>
<text class="s" x="391" y="68.2" text-anchor="middle">= 25</text>
<text class="s m" x="152" y="96">φ(v) = (v₁², √2·v₁v₂, v₂²)</text>
<text class="s ok" x="150" y="186">short way: kernel on the 2D points</text>
<path class="lo" d="M116,150 C130,196 130,222 148,222" marker-end="url(#b0505go)"/>
<rect class="bxo" x="152" y="202" width="150" height="40" rx="5"/>
<text class="s" x="227" y="218.2" text-anchor="middle">K = (x·y)²</text>
<text class="s" x="227" y="234.2" text-anchor="middle">= (3 + 2)²</text>
<path class="lo" d="M302,222 H318" marker-end="url(#b0505go)"/>
<rect class="bxo" x="322" y="202" width="138" height="40" rx="5"/>
<text class="s" x="391" y="226.2" text-anchor="middle">= 25</text>
<text class="s" x="240" y="270" text-anchor="middle">Same number; the short way never builds φ.</text>
</svg>
<figcaption>The kernel gets the high-dimensional dot product (25) straight from the original 2D points, without building φ(x).</figcaption>
</figure>

Think of it like this. Want distance between two cities. Expensive approach: drive to each city, record GPS coordinates in global reference frame, then compute Euclidean distance. Kernel trick approach: look up driving distance directly, without computing absolute coordinates. Answer comes from relationship between two points, not their positions in absolute space.

This analogy comes back in dual form.

## The RBF Kernel and Infinite Dimensions

Most common kernel is **RBF (Radial Basis Function)**, also called Gaussian kernel: K(x, y) = exp(−γ‖x − y‖²). It computes similarity score between two points using only distance between them — close points score near 1, distant points score near 0.

RBF gets wild because of feature space it implicitly maps to. Expand exponential as Taylor series, and each term in infinite series matches one dimension in feature space. RBF kernel's implied feature space is *literally infinite-dimensional*. You do linear classification in space with infinitely many features, while computation still takes O(d) time, where d is original number of features.

Favorite thing about RBF kernel: even with high-level explanations, no one has fully satisfying intuition for *why* it works so well across so many problems. It is universal kernel — it can approximate any continuous function — and in practice it is strong first choice when you do not know data structure.

Math guarantee behind this is **Mercer's theorem**. It says any continuous, symmetric, positive semi-definite function can be decomposed as inner product in some feature space. If kernel satisfies Mercer's condition, it corresponds to legitimate feature space, even if you cannot write that space explicitly.

Other common kernels are **linear kernel** (K(x, y) = x·y, no mapping at all — useful for sparse, high-dimensional data like TF-IDF text features) and **polynomial kernel** (K(x, y) = (γ·x·y + r)^d, which maps to polynomial interaction terms up to degree d). In practice, use RBF most times, linear for text, polynomial rarely.

## Gamma — The Spotlight Knob

γ parameter in RBF kernel controls how far each training point's influence reaches. Think of every support vector as lamp on decision landscape. Gamma decides whether lamp is narrow spotlight or broad floodlight.

High gamma means narrow spotlight. Each support vector affects only nearby points. Decision boundary can twist around individual points and create complex, fragmented regions. Path to overfitting.

Low gamma means broad floodlight. Each support vector influences large area. Boundary becomes smooth and sweeping — it cannot capture fine details. Path to underfitting.

Mathematically, γ = 1/(2σ²), where σ is Gaussian bandwidth. High gamma means tight Gaussian — influence drops fast. Low gamma means wide Gaussian — influence reaches large radius. Default in scikit-learn (`gamma='scale'`) sets γ = 1/(n\_features × Var(X)), which is reasonable starting point that adapts to data spread.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="RBF kernel value exp of minus gamma times distance squared, against distance. With gamma 10 it drops to near 0 within about 0.7: a spotlight. With gamma 1 it fades by about 2. With gamma 0.1 it still gives about 0.4 at distance 3: a floodlight."><title>RBF kernel value exp of minus gamma times distance squared, against distance. With gamma 10 it drops to near 0 within about 0.7: a spotlight. With gamma 1 it fades by about 2. With gamma 0.1 it still gives about 0.4 at distance 3: a floodlight.</title><desc>High γ is a narrow spotlight (influence dies fast); low γ is a broad floodlight (influence reaches far).</desc>
<defs><marker id="b0505hn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M54,214 H444" marker-end="url(#b0505hn)"/>
<path class="ln" d="M54,214 V24" marker-end="url(#b0505hn)"/>
<text class="s m" x="50" y="18">K(x, y)</text>
<path class="lw" d="M54,42.6 L57.2,44.5 L60.3,50 L63.5,58.9 L66.7,70.5 L69.8,84.1 L73,99.1 L76.2,114.5 L79.3,129.8 L82.5,144.3 L85.7,157.6 L88.8,169.3 L92,179.4 L95.2,187.8 L98.3,194.6 L101.5,199.9 L104.7,204 L107.8,207.1 L111,209.3 L114.2,210.9 L117.3,212 L120.5,212.7 L123.7,213.2 L126.8,213.5 L130,213.7 L133.2,213.8 L136.3,213.9 L139.5,213.9 L142.7,214 L145.8,214 L149,214 L152.2,214 L155.3,214 L158.5,214 L161.7,214 L164.8,214 L168,214 L171.2,214 L174.3,214 L177.5,214 L180.7,214 L183.8,214 L187,214 L190.2,214 L193.3,214 L196.5,214 L199.7,214 L202.8,214 L206,214 L209.2,214 L212.3,214 L215.5,214 L218.7,214 L221.8,214 L225,214 L228.2,214 L231.3,214 L234.5,214 L237.7,214 L240.8,214 L244,214 L247.2,214 L250.3,214 L253.5,214 L256.7,214 L259.8,214 L263,214 L266.2,214 L269.3,214 L272.5,214 L275.7,214 L278.8,214 L282,214 L285.2,214 L288.3,214 L291.5,214 L294.7,214 L297.8,214 L301,214 L304.2,214 L307.3,214 L310.5,214 L313.7,214 L316.8,214 L320,214 L323.2,214 L326.3,214 L329.5,214 L332.7,214 L335.8,214 L339,214 L342.2,214 L345.3,214 L348.5,214 L351.7,214 L354.8,214 L358,214 L361.2,214 L364.3,214 L367.5,214 L370.7,214 L373.8,214 L377,214 L380.2,214 L383.3,214 L386.5,214 L389.7,214 L392.8,214 L396,214 L399.2,214 L402.3,214 L405.5,214 L408.7,214 L411.8,214 L415,214 L418.2,214 L421.3,214 L424.5,214 L427.7,214 L430.8,214 L434,214"/>
<path class="la" d="M54,42.6 L57.2,42.8 L60.3,43.3 L63.5,44.3 L66.7,45.6 L69.8,47.3 L73,49.3 L76.2,51.7 L79.3,54.3 L82.5,57.3 L85.7,60.6 L88.8,64.1 L92,67.9 L95.2,71.9 L98.3,76.1 L101.5,80.5 L104.7,85 L107.8,89.7 L111,94.4 L114.2,99.2 L117.3,104.1 L120.5,109 L123.7,113.9 L126.8,118.8 L130,123.6 L133.2,128.4 L136.3,133.1 L139.5,137.7 L142.7,142.3 L145.8,146.7 L149,150.9 L152.2,155.1 L155.3,159.1 L158.5,162.9 L161.7,166.5 L164.8,170 L168,173.4 L171.2,176.5 L174.3,179.5 L177.5,182.4 L180.7,185 L183.8,187.5 L187,189.9 L190.2,192 L193.3,194.1 L196.5,195.9 L199.7,197.7 L202.8,199.3 L206,200.7 L209.2,202.1 L212.3,203.3 L215.5,204.5 L218.7,205.5 L221.8,206.4 L225,207.3 L228.2,208.1 L231.3,208.7 L234.5,209.4 L237.7,209.9 L240.8,210.4 L244,210.9 L247.2,211.3 L250.3,211.6 L253.5,211.9 L256.7,212.2 L259.8,212.4 L263,212.6 L266.2,212.8 L269.3,213 L272.5,213.1 L275.7,213.3 L278.8,213.4 L282,213.5 L285.2,213.5 L288.3,213.6 L291.5,213.7 L294.7,213.7 L297.8,213.8 L301,213.8 L304.2,213.8 L307.3,213.9 L310.5,213.9 L313.7,213.9 L316.8,213.9 L320,213.9 L323.2,213.9 L326.3,214 L329.5,214 L332.7,214 L335.8,214 L339,214 L342.2,214 L345.3,214 L348.5,214 L351.7,214 L354.8,214 L358,214 L361.2,214 L364.3,214 L367.5,214 L370.7,214 L373.8,214 L377,214 L380.2,214 L383.3,214 L386.5,214 L389.7,214 L392.8,214 L396,214 L399.2,214 L402.3,214 L405.5,214 L408.7,214 L411.8,214 L415,214 L418.2,214 L421.3,214 L424.5,214 L427.7,214 L430.8,214 L434,214"/>
<path class="lo" d="M54,42.6 L57.2,42.6 L60.3,42.6 L63.5,42.7 L66.7,42.9 L69.8,43 L73,43.3 L76.2,43.5 L79.3,43.8 L82.5,44.1 L85.7,44.5 L88.8,44.9 L92,45.3 L95.2,45.8 L98.3,46.3 L101.5,46.8 L104.7,47.4 L107.8,48 L111,48.6 L114.2,49.3 L117.3,50 L120.5,50.8 L123.7,51.5 L126.8,52.4 L130,53.2 L133.2,54.1 L136.3,55 L139.5,55.9 L142.7,56.9 L145.8,57.9 L149,58.9 L152.2,59.9 L155.3,61 L158.5,62.1 L161.7,63.2 L164.8,64.4 L168,65.6 L171.2,66.8 L174.3,68 L177.5,69.2 L180.7,70.5 L183.8,71.8 L187,73.1 L190.2,74.4 L193.3,75.8 L196.5,77.1 L199.7,78.5 L202.8,79.9 L206,81.3 L209.2,82.7 L212.3,84.1 L215.5,85.6 L218.7,87.1 L221.8,88.5 L225,90 L228.2,91.5 L231.3,93 L234.5,94.5 L237.7,96 L240.8,97.6 L244,99.1 L247.2,100.6 L250.3,102.2 L253.5,103.7 L256.7,105.2 L259.8,106.8 L263,108.3 L266.2,109.9 L269.3,111.4 L272.5,113 L275.7,114.5 L278.8,116.1 L282,117.6 L285.2,119.2 L288.3,120.7 L291.5,122.2 L294.7,123.8 L297.8,125.3 L301,126.8 L304.2,128.3 L307.3,129.8 L310.5,131.3 L313.7,132.8 L316.8,134.3 L320,135.7 L323.2,137.2 L326.3,138.6 L329.5,140.1 L332.7,141.5 L335.8,142.9 L339,144.3 L342.2,145.7 L345.3,147.1 L348.5,148.4 L351.7,149.8 L354.8,151.1 L358,152.4 L361.2,153.7 L364.3,155 L367.5,156.3 L370.7,157.6 L373.8,158.8 L377,160 L380.2,161.3 L383.3,162.5 L386.5,163.6 L389.7,164.8 L392.8,166 L396,167.1 L399.2,168.2 L402.3,169.3 L405.5,170.4 L408.7,171.5 L411.8,172.5 L415,173.5 L418.2,174.6 L421.3,175.6 L424.5,176.5 L427.7,177.5 L430.8,178.5 L434,179.4"/>
<text class="s m" x="54" y="232" text-anchor="middle">0</text>
<text class="s m" x="149" y="232" text-anchor="middle">1</text>
<text class="s m" x="244" y="232" text-anchor="middle">2</text>
<text class="s m" x="339" y="232" text-anchor="middle">3</text>
<text class="s m" x="434" y="232" text-anchor="middle">4</text>
<text class="s m" x="434" y="206" text-anchor="end">distance ‖x − y‖</text>
<text class="s m" x="48" y="46.6" text-anchor="end">1</text>
<text class="s m" x="48" y="218" text-anchor="end">0</text>
<line class="lw" x1="20" y1="258" x2="42" y2="258"/>
<text class="s wa" x="48" y="262">γ = 10: spotlight</text>
<line class="la" x1="200" y1="258" x2="222" y2="258"/>
<text class="s ac" x="228" y="262">γ = 1</text>
<line class="lo" x1="290" y1="258" x2="312" y2="258"/>
<text class="s ok" x="318" y="262">γ = 0.1: floodlight</text>
</svg>
<figcaption>High γ is a narrow spotlight (influence dies fast); low γ is a broad floodlight (influence reaches far).</figcaption>
</figure>

## C and Gamma Together

C and gamma are two knobs for RBF kernel. They interact in ways that trip people up.

High C + high gamma: model insists on classifying every training point correctly and uses boundary that can twist around individual points. Overfitting territory — model memorizes training set, including noise.

Low C + low gamma: model tolerates errors and uses smooth, sweeping boundary. This can underfit — model is too gentle to capture real pattern.

Sweet spot sits between extremes. Reliable way to find it: **grid search** over both parameters with cross-validation. Use logarithmic scales — optimal values can differ by orders of magnitude.

```python
C_range = [0.01, 0.1, 1, 10, 100, 1000]
gamma_range = [0.0001, 0.001, 0.01, 0.1, 1, 10]
# 36 combinations. With 5-fold CV, that's 180 fits.
# Scikit-learn handles this in seconds for moderate datasets.
```

Do not tune these by hand. Interaction is non-linear and non-intuitive. Trust grid search.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A 6 by 6 grid: C from 0.01 to 1000 down the side, gamma from 0.0001 to 10 across. The corner with high C and high gamma is overfitting; the corner with low C and low gamma is underfitting. Cross-validation scores every cell: 36 combinations times 5 folds is 180 fits."><title>A 6 by 6 grid: C from 0.01 to 1000 down the side, gamma from 0.0001 to 10 across. The corner with high C and high gamma is overfitting; the corner with low C and low gamma is underfitting. Cross-validation scores every cell: 36 combinations times 5 folds is 180 fits.</title><desc>Grid search scores all 36 (C, γ) pairs on log scales; the extremes overfit or underfit, the best cell lies between.</desc>
<text class="s m" x="246" y="22" text-anchor="middle">γ (log scale) →</text>
<text class="s" x="116" y="40" text-anchor="middle">1e-4</text>
<text class="s" x="168" y="40" text-anchor="middle">1e-3</text>
<text class="s" x="220" y="40" text-anchor="middle">0.01</text>
<text class="s" x="272" y="40" text-anchor="middle">0.1</text>
<text class="s" x="324" y="40" text-anchor="middle">1</text>
<text class="s" x="376" y="40" text-anchor="middle">10</text>
<text class="s" x="82" y="249" text-anchor="end">0.01</text>
<rect class="bxa" x="92" y="228" width="48" height="32" rx="3"/>
<rect class="bxa" x="144" y="228" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="228" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="228" width="48" height="32" rx="3"/>
<rect class="bx" x="300" y="228" width="48" height="32" rx="3"/>
<rect class="bx" x="352" y="228" width="48" height="32" rx="3"/>
<text class="s" x="82" y="213" text-anchor="end">0.1</text>
<rect class="bxa" x="92" y="192" width="48" height="32" rx="3"/>
<rect class="bxa" x="144" y="192" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="192" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="192" width="48" height="32" rx="3"/>
<rect class="bx" x="300" y="192" width="48" height="32" rx="3"/>
<rect class="bx" x="352" y="192" width="48" height="32" rx="3"/>
<text class="s" x="82" y="177" text-anchor="end">1</text>
<rect class="bx" x="92" y="156" width="48" height="32" rx="3"/>
<rect class="bx" x="144" y="156" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="156" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="156" width="48" height="32" rx="3"/>
<rect class="bx" x="300" y="156" width="48" height="32" rx="3"/>
<rect class="bx" x="352" y="156" width="48" height="32" rx="3"/>
<text class="s" x="82" y="141" text-anchor="end">10</text>
<rect class="bx" x="92" y="120" width="48" height="32" rx="3"/>
<rect class="bx" x="144" y="120" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="120" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="120" width="48" height="32" rx="3"/>
<rect class="bx" x="300" y="120" width="48" height="32" rx="3"/>
<rect class="bx" x="352" y="120" width="48" height="32" rx="3"/>
<text class="s" x="82" y="105" text-anchor="end">100</text>
<rect class="bx" x="92" y="84" width="48" height="32" rx="3"/>
<rect class="bx" x="144" y="84" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="84" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="84" width="48" height="32" rx="3"/>
<rect class="bxw" x="300" y="84" width="48" height="32" rx="3"/>
<rect class="bxw" x="352" y="84" width="48" height="32" rx="3"/>
<text class="s" x="82" y="69" text-anchor="end">1000</text>
<rect class="bx" x="92" y="48" width="48" height="32" rx="3"/>
<rect class="bx" x="144" y="48" width="48" height="32" rx="3"/>
<rect class="bx" x="196" y="48" width="48" height="32" rx="3"/>
<rect class="bx" x="248" y="48" width="48" height="32" rx="3"/>
<rect class="bxw" x="300" y="48" width="48" height="32" rx="3"/>
<rect class="bxw" x="352" y="48" width="48" height="32" rx="3"/>
<text class="s m" x="82" y="40" text-anchor="end">C</text>
<text class="s wa" x="324" y="69" text-anchor="middle">over</text>
<text class="s wa" x="376" y="69" text-anchor="middle">fit</text>
<text class="s ac" x="116" y="249" text-anchor="middle">under</text>
<text class="s ac" x="168" y="249" text-anchor="middle">fit</text>
<text class="s wa" x="20" y="284">high C + high γ: twists around every point</text>
<text class="s" x="20" y="304">low C + low γ: too smooth. 6 × 6 × 5 folds = 180 fits</text>
</svg>
<figcaption>Grid search scores all 36 (C, γ) pairs on log scales; the extremes overfit or underfit, the best cell lies between.</figcaption>
</figure>

## Why the Dual Form Matters

Dual formulation matters because it makes kernel trick possible. To understand *why* data appears only as dot products, you need dual.

Primal form says: minimize ½‖w‖² subject to constraints involving w, b, and data. To solve this constrained optimization problem, introduce **Lagrange multipliers** — one α\_i for each training point — and construct Lagrangian. Take derivatives with respect to w and b, set them to zero, and get two key relationships: w = Σ α\_i y\_i x\_i (weight vector is linear combination of training points) and Σ α\_i y\_i = 0 (multipliers balance across classes).

Substitute these back and you get **dual form**: maximize Σα\_i − ½ΣΣ α\_i α\_j y\_i y\_j (x\_i · x\_j), subject to α\_i ≥ 0 and Σ α\_i y\_i = 0.

Look at where data appears: only in dot product x\_i · x\_j. That is why kernel trick works. Replace every x\_i · x\_j with K(x\_i, x\_j), and optimizer keeps going as if nothing changed. It still solves same kind of quadratic program, but dot products now correspond to implicit mapping that can be infinite-dimensional.

Full Lagrangian derivation is easy to forget. Punchline matters: dual form makes data appear only as dot products, and that lets us swap in kernels. That is insight worth remembering.

Dual tells us one more thing. **KKT (Karush-Kuhn-Tucker) complementary slackness condition** says: α\_i × [y\_i(w·x\_i + b) − 1] = 0. So either α\_i = 0 (point is beyond margin and does not influence boundary) or y\_i(w·x\_i + b) = 1 (point sits on margin and *is* support vector). Math confirms earlier claim: only support vectors matter.

## Practical Matters — Scaling, Multi-Class, Probabilities

**Feature scaling is mandatory.** SVMs compute distances and dot products. If one feature ranges from 0 to 1 and another from 0 to 1,000,000, second feature dominates dot product. Model effectively ignores first feature. Always standardize (zero mean, unit variance) or min-max scale before fitting SVM. Do it inside pipeline so test-set statistics do not leak into training.

**Multi-class classification.** SVMs are inherently binary classifiers. To handle multiple classes, scikit-learn's SVC uses **one-vs-one (OvO)** by default: for k classes, it trains k(k−1)/2 binary classifiers, one for each pair, and predicts by majority vote. Alternative is **one-vs-rest (OvR)**: k classifiers, each separating one class from all others. OvO trains more models but each on less data; OvR trains fewer models but each faces class imbalance. For most problems, OvO works well — that is scikit-learn default.

**Probability estimates.** SVMs do not natively output probabilities. When you set `probability=True` in scikit-learn, it uses **Platt scaling** — post-hoc calibration that fits sigmoid to SVM decision scores using internal cross-validation. Output is P(y=1|f) = 1/(1 + exp(Af + B)), where A and B are fit on held-out data. It works, but it is slower (extra CV loop), and probabilities are less reliable than from natively probabilistic model like logistic regression. Use it when you need probabilities, but know trade-off.

## SVMs for Regression

SVMs can do regression too. **Support Vector Regression (SVR)** uses **epsilon-insensitive loss**: errors smaller than ε contribute zero loss. Model fits tube of width 2ε around data, and only points outside tube — support vectors — shape regression function. Points inside tube are "close enough" and ignored.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Support vector regression: a fitted line with a tube of width 2 epsilon around it. Points inside the tube add zero loss; points outside it are support vectors and shape the fit."><title>Support vector regression: a fitted line with a tube of width 2 epsilon around it. Points inside the tube add zero loss; points outside it are support vectors and shape the fit.</title><desc>Errors smaller than ε cost nothing; only points outside the tube (support vectors) shape the line.</desc>
<defs><marker id="b0505kn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M50,210 H440" marker-end="url(#b0505kn)"/>
<path class="ln" d="M50,210 V20" marker-end="url(#b0505kn)"/>
<text class="s m" x="46" y="14">y</text>
<polygon class="bxa" points="50,156 430,48 430,84 50,192"/>
<path class="la" d="M50,174 L430,66"/>
<circle class="fm" cx="80.4" cy="163.2" r="4"/>
<circle class="fm" cx="118.4" cy="150.6" r="4"/>
<circle class="fm" cx="164" cy="145.2" r="4"/>
<circle class="fm" cx="209.6" cy="121.8" r="4"/>
<circle class="fm" cx="243.8" cy="123.6" r="4"/>
<circle class="fm" cx="289.4" cy="102" r="4"/>
<circle class="fm" cx="331.2" cy="100.2" r="4"/>
<circle class="fm" cx="376.8" cy="71.4" r="4"/>
<circle class="fm" cx="407.2" cy="78.6" r="4"/>
<circle class="fo" cx="141.2" cy="116.4" r="4"/>
<circle class="lo" cx="141.2" cy="116.4" r="9"/>
<line class="lw" x1="141.2" y1="116.4" x2="141.2" y2="130.1"/>
<circle class="fo" cx="270.4" cy="156" r="4"/>
<circle class="lo" cx="270.4" cy="156.0" r="9"/>
<line class="lw" x1="270.4" y1="156" x2="270.4" y2="129.4"/>
<circle class="fo" cx="354" cy="48" r="4"/>
<circle class="lo" cx="354.0" cy="48.0" r="9"/>
<line class="lw" x1="354" y1="48" x2="354" y2="69.6"/>
<path class="ln" d="M414.8,70.3 V54.3" marker-end="url(#b0505kn)"/>
<text class="s" x="408.8" y="65.3" text-anchor="end">ε</text>
<text class="s m" x="240" y="232" text-anchor="middle">x</text>
<text class="s ok" x="57.6" y="252">ringed: outside the tube = support vectors</text>
</svg>
<figcaption>Errors smaller than ε cost nothing; only points outside the tube (support vectors) shape the line.</figcaption>
</figure>

Same kernel trick applies, so SVR can fit non-linear functions. In practice, gradient boosted trees handle most regression tasks faster and with less tuning. You will see SVR more in textbooks and interview questions than in production code.

## When SVMs Still Win Today

SVMs ruled machine learning for over decade. That ended when deep learning showed end-to-end feature learning from raw data beats hand-crafted features plus SVM. SVMs did not disappear. They moved into niches where their strengths are hard to match.

**Text classification.** Linear SVM on TF-IDF features remains one of best approaches for document classification when you lack data or GPU budget for transformers. Data is naturally sparse and high-dimensional — exactly where SVMs excel. In many benchmarks, linear SVM matches or beats more complex approaches on small to medium text corpora.

**High-dimensional, low-sample data.** Genomics, spectroscopy, medical imaging features — domains with thousands of features but only hundreds of samples. Margin-maximization objective provides strong implicit regularization and helps prevent overfitting even when features vastly outnumber samples.

**Small datasets with clear structure.** With hundreds to low thousands of labeled examples, SVMs can beat tree ensembles because geometric margin gives better inductive bias for clean, structured data. No bootstrap aggregation needed — margin does regularization work.

**Embedded systems and latency-sensitive applications.** Trained SVM stores only support vectors. Inference is handful of kernel evaluations — fast, deterministic, lightweight. No GPU required.

For anything above about 50,000 samples, training time gets painful (SVM training is O(n²) to O(n³), with SMO under hood). For tabular data at scale, use LightGBM or XGBoost. For images, text, or audio, deep learning dominates. But in those niches — small data, high dimensions, no GPU — SVMs stay serious contender.

## SVM in Code

Pattern that matters: scaler inside pipeline, grid search over C and gamma on log scales, cross-validation to select best combination.

```python
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

# The scaler MUST be inside the pipeline.
# Scaling outside leaks test set statistics into training.
svm_pipe = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf")
)

param_grid = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.1, 1],
}

search = GridSearchCV(svm_pipe, param_grid, cv=5, scoring="accuracy",
                      n_jobs=-1)
search.fit(X_train, y_train)

print(f"Best params: {search.best_params_}")
print(f"Test accuracy: {search.score(X_test, y_test):.4f}")
```

`"scale"` in gamma grid is scikit-learn default: γ = 1/(n\_features × Var(X)). It adapts to data spread and gives good anchor point. Numeric values in grid explore outward from there.

For text classification, swap RBF for linear and use `LinearSVC` (faster for high-dimensional sparse data). For probability outputs, add `probability=True` to `SVC`, but know it slows training because of internal cross-validation for Platt scaling.

## Recall
1. With the support-vector convention y(w·x + b) = 1, what is the margin width, and what does the SVM minimize?
2. What does a high C do, and how does it compare with λ in ridge regression?
3. Why does the dual form make the kernel trick possible?
4. What happens with a very high gamma in the RBF kernel?
5. Name the settings where SVMs still win today.

<details><summary>Answers</summary>

1. The geometric margin is 2/‖w‖. Maximizing it is the same as minimizing ½‖w‖² subject to yᵢ(w·xᵢ + b) ≥ 1.
2. High C punishes every violation heavily: narrow road, low bias, high variance. It is inverted relative to λ: high λ means more regularization, high C means less.
3. In the dual, data appears only as dot products xᵢ · xⱼ. Each dot product can be replaced with K(xᵢ, xⱼ), which computes the high-dimensional dot product without the mapping φ.
4. Each support vector acts as a narrow spotlight, so the boundary twists around individual points: a path to overfitting.
5. Text classification (linear SVM on TF-IDF), high-dimensional low-sample data, small datasets with clear structure, and embedded or latency-sensitive systems.

</details>

## Related on BackpropBytes
- [047 — prereq: 03 Math › Linear Algebra](../topics/047-linear-algebra-prereq.html)
- [143 — prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
- [060 — Sparse Matrices — When Your Data is Mostly Nothing](../topics/060-sparse-matrices-when-your-data-is-mostly-nothing.html)
- [04 Classical Machine Learning](../parts/04-classical-machine-learning.html)
