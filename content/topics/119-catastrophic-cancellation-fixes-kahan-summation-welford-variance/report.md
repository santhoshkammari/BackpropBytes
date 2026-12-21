# 119 — Catastrophic cancellation; fixes: Kahan summation, Welford variance

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The stable implementations. Kahan (compensated) summation: `sum = 0, c = 0; y = x − c; t = sum + y; c = (t − sum) − y; sum = t;` — the correction term c recovers the low-order bits lost in each addition, making the error independent of the number of terms at the cost of four operations per addition. Watch out: `-ffast-math` may simplify c to zero and silently remove the correction. Pairwise/blocking: add in a tree, or sum blocks and then sum the block totals; error grows with the logarithm of the count instead of linearly and vectorises well. Welford's online algorithm (1962): M_k = M_{k−1} + (x_k − M_{k−1})/k and S_k = S_{k−1} + (x_k − M_{k−1})(x_k − M_k), σ² = S_k/k, s² = S_k/(k−1); the deviations stay small so the subtraction stays safe, m2 can never become negative, and the same idea extends to covariance and chunk-merging. Welford is better than the naive mean because the running mean stays at input magnitude instead of growing without bound. The naive alternative overflows DBL_MAX and loses mantissa bits. Kahan is the mean's complement — apply it to the sum, use Welford for the variance. Non-associativity: (a+b)+c ≠ a+(b+c), so thread counts change results and parallel reductions must be fixed. Conclusion: never trust the textbook formulas; use the compensated or incremental implementations.

<figure class="dg">
<svg viewBox="0 0 460 244" role="img" aria-label="Kahan summation in a 6-digit decimal toy: adding 3.14159 and 2.71828 to 10000.0. Step 1 gives t 10003.1 and c minus 0.04159. Step 2 uses y 2.75987, t 10005.9, c 0.04013. Naive gives 10005.8, Kahan 10005.9, exact 10005.85987."><title>Kahan summation in a 6-digit decimal toy: adding 3.14159 and 2.71828 to 10000.0. Step 1 gives t 10003.1 and c minus 0.04159. Step 2 uses y 2.75987, t 10005.9, c 0.04013. Naive gives 10005.8, Kahan 10005.9, exact 10005.85987.</title><desc>The correction c catches what each rounded add lost and feeds it into the next add, so the Kahan sum lands on the correctly rounded answer.</desc>
<text class="h" x="20" y="22">Kahan sum, 6-digit decimal toy</text>
<text class="s m" x="20" y="42">sum = 10000.0, then add 3.14159 and 2.71828</text>
<text class="s m" x="20" y="70">step</text><text class="s m" x="70" y="70">y = x − c</text><text class="s m" x="190" y="70">t = sum + y</text><text class="s m" x="310" y="70">c = (t−sum)−y</text>
<line class="gr" x1="20" y1="78" x2="440" y2="78"/>
<text class="s mono" x="20" y="100">1</text><text class="s mono" x="70" y="100">3.14159</text><text class="s mono" x="190" y="100">10003.1</text>
<rect class="bxa" x="304" y="86" width="90" height="20" rx="3"/><text class="s mono ac" x="310" y="100">−0.04159</text>
<text class="s mono" x="20" y="128">2</text><text class="s mono" x="70" y="128">2.75987</text><text class="s mono" x="190" y="128">10005.9</text>
<rect class="bxa" x="304" y="114" width="90" height="20" rx="3"/><text class="s mono ac" x="310" y="128">0.04013</text>
<text class="s m" x="20" y="156">step 2: y = 2.71828 − (−0.04159) = 2.75987</text>
<rect class="bxw" x="20" y="170" width="130" height="30" rx="5"/><text class="s wa" x="85" y="190" text-anchor="middle">naive 10005.8</text>
<rect class="bxo" x="160" y="170" width="130" height="30" rx="5"/><text class="s ok" x="225" y="190" text-anchor="middle">Kahan 10005.9</text>
<rect class="bx" x="300" y="170" width="140" height="30" rx="5"/><text class="s" x="370" y="190" text-anchor="middle">exact 10005.85987</text>
<text class="s m" x="20" y="228">c keeps the −0.04159 that step 1 rounded away</text>
</svg>
<figcaption>The correction c catches what each rounded add lost and feeds it into the next add, so the Kahan sum lands on the correctly rounded answer.</figcaption>
</figure>

## Deep reads

### Source 1: Geodesic — Kahan code, Welford code, pairwise/blocking, non-associativity
**URL:** https://geodesicpartners.co.uk/qd-numerical-stability
**Author:** Dylan (Geodesic, Quant Developer HFT course)
- "Kahan (compensated) summation keeps a running correction for the bits lost at each step: double sum = 0, c = 0; c accumulates the lost low-order bits; for double x : xs { double y = x − c; double t = sum + y; c = (t − sum) − y; sum = t; }"
- "The error becomes independent of the number of terms, at the cost of four operations per addition instead of one."
- "Note that -ffast-math may algebraically simplify c to zero and silently remove the correction."
- "Pairwise or blocked summation: add in a tree, or sum blocks and then sum the block totals. Error grows with the logarithm of the count instead of linearly, and it vectorises well."
- "Welford's method updates the mean and the sum of squared deviations from the current mean, one observation at a time: struct RunningStats { int64_t n = 0; double mean = 0, m2 = 0; void add(double x) { ++n; double d = x - mean; mean += d / n; m2 += d * (x - mean); } double variance() const { return n > 1 ? m2 / (n - 1) : 0.0; } }"
- "Every subtraction is between numbers close to each other only when the deviation is small, so the result keeps its precision. m2 can never become negative. The same idea extends to covariance, and to combining statistics computed on separate chunks or threads."
- "Floating-point addition is not associative: (a + b) + c and a + (b + c) can differ. A parallel or vectorised sum gives slightly different results from a sequential one, and different thread counts give different results."

<figure class="dg">
<svg viewBox="0 0 460 320" role="img" aria-label="Sequential sum of 8 numbers is a chain of 7 adds, so error grows like n. Pairwise sum is a tree of depth 3, log2 of 8, so error grows like log n."><title>Sequential sum of 8 numbers is a chain of 7 adds, so error grows like n. Pairwise sum is a tree of depth 3, log2 of 8, so error grows like log n.</title><desc>Adding in a chain pushes every number through up to 7 roundings; a pairwise tree needs only 3 levels for 8 numbers.</desc>
<defs><marker id="d128a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Sequential: one long chain</text>
<rect class="bx" x="30" y="36" width="40" height="24" rx="4"/><text class="s" x="50" y="53" text-anchor="middle">x₁</text>
<rect class="bx" x="82" y="36" width="40" height="24" rx="4"/><text class="s" x="102" y="53" text-anchor="middle">x₂</text>
<rect class="bx" x="134" y="36" width="40" height="24" rx="4"/><text class="s" x="154" y="53" text-anchor="middle">x₃</text>
<rect class="bx" x="186" y="36" width="40" height="24" rx="4"/><text class="s" x="206" y="53" text-anchor="middle">x₄</text>
<rect class="bx" x="238" y="36" width="40" height="24" rx="4"/><text class="s" x="258" y="53" text-anchor="middle">x₅</text>
<rect class="bx" x="290" y="36" width="40" height="24" rx="4"/><text class="s" x="310" y="53" text-anchor="middle">x₆</text>
<rect class="bx" x="342" y="36" width="40" height="24" rx="4"/><text class="s" x="362" y="53" text-anchor="middle">x₇</text>
<rect class="bx" x="394" y="36" width="40" height="24" rx="4"/><text class="s" x="414" y="53" text-anchor="middle">x₈</text>
<path class="ln" d="M50,60 L93,87 M102,60 V82 M154,60 V82 M206,60 V82 M258,60 V82 M310,60 V82 M362,60 V82 M414,60 V82"/>
<circle class="bxw" cx="102" cy="92" r="10"/><circle class="bxw" cx="154" cy="92" r="10"/><circle class="bxw" cx="206" cy="92" r="10"/><circle class="bxw" cx="258" cy="92" r="10"/><circle class="bxw" cx="310" cy="92" r="10"/><circle class="bxw" cx="362" cy="92" r="10"/><circle class="bxw" cx="414" cy="92" r="10"/>
<path class="lw" d="M112,92 H142" marker-end="url(#d128a)"/><path class="lw" d="M164,92 H194" marker-end="url(#d128a)"/><path class="lw" d="M216,92 H246" marker-end="url(#d128a)"/><path class="lw" d="M268,92 H298" marker-end="url(#d128a)"/><path class="lw" d="M320,92 H350" marker-end="url(#d128a)"/><path class="lw" d="M372,92 H402" marker-end="url(#d128a)"/>
<text class="s wa" x="20" y="128">7 adds deep: error grows like n</text>
<line class="gr" x1="20" y1="144" x2="440" y2="144"/>
<text class="h" x="20" y="168">Pairwise: a tree</text>
<rect class="bx" x="30" y="180" width="40" height="24" rx="4"/><text class="s" x="50" y="197" text-anchor="middle">x₁</text>
<rect class="bx" x="82" y="180" width="40" height="24" rx="4"/><text class="s" x="102" y="197" text-anchor="middle">x₂</text>
<rect class="bx" x="134" y="180" width="40" height="24" rx="4"/><text class="s" x="154" y="197" text-anchor="middle">x₃</text>
<rect class="bx" x="186" y="180" width="40" height="24" rx="4"/><text class="s" x="206" y="197" text-anchor="middle">x₄</text>
<rect class="bx" x="238" y="180" width="40" height="24" rx="4"/><text class="s" x="258" y="197" text-anchor="middle">x₅</text>
<rect class="bx" x="290" y="180" width="40" height="24" rx="4"/><text class="s" x="310" y="197" text-anchor="middle">x₆</text>
<rect class="bx" x="342" y="180" width="40" height="24" rx="4"/><text class="s" x="362" y="197" text-anchor="middle">x₇</text>
<rect class="bx" x="394" y="180" width="40" height="24" rx="4"/><text class="s" x="414" y="197" text-anchor="middle">x₈</text>
<path class="lo" d="M50,204 L71,220 M102,204 L81,220 M154,204 L175,220 M206,204 L185,220 M258,204 L279,220 M310,204 L289,220 M362,204 L383,220 M414,204 L393,220"/>
<circle class="bxo" cx="76" cy="226" r="9"/><circle class="bxo" cx="180" cy="226" r="9"/><circle class="bxo" cx="284" cy="226" r="9"/><circle class="bxo" cx="388" cy="226" r="9"/>
<path class="lo" d="M76,235 L122,252 M180,235 L134,252 M284,235 L330,252 M388,235 L342,252"/>
<circle class="bxo" cx="128" cy="258" r="9"/><circle class="bxo" cx="336" cy="258" r="9"/>
<path class="lo" d="M128,267 L225,284 M336,267 L239,284"/>
<circle class="bxo" cx="232" cy="290" r="9"/>
<text class="s ok" x="252" y="294">depth 3 = log₂ 8</text>
<text class="s ok" x="20" y="312">error grows like log n</text>
</svg>
<figcaption>Adding in a chain pushes every number through up to 7 roundings; a pairwise tree needs only 3 levels for 8 numbers.</figcaption>
</figure>

### Source 2: Wikipedia — Welford's online algorithm, M2, two-pass, Chan pairwise
**URL:** https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
**Author:** Wikipedia editors
- "Welford's online algorithm: class WelfordVariance { def __init__(self): self.mean = 0.0; self.count = 0; self.M2 = 0.0; def add_variable(self, x): self.count += 1; old_mean = self.mean; self.mean += (x - self.mean) / self.count; self.M2 += (x - old_mean) * (x - self.mean); def get_variance(self): return self.M2 / self.count; def get_sample_variance(self): return self.M2 / (self.count - 1) }."
- "A better quantity for updating is the sum of squares of differences from the current mean, here denoted M2,n: M2,n = M2,n−1 + (x_n − x̄_{n−1})(x_n − x̄_n). σ²_n = M2,n / n; s²_n = M2,n / (n−1)."
- "This algorithm is much less prone to loss of precision due to catastrophic cancellation, but might not be as efficient because of the division operation inside the loop."
- "For a particularly robust two-pass algorithm for computing the variance, one can first compute and subtract an estimate of the mean, and then use this algorithm on the residuals."
- "Chan et al. generalized them into a 'pairwise algorithm' which computes the variance of a set by partitioning it into two subsets, computing their second order statistics recursively, and then combining them with an updating rule."

<figure class="dg">
<svg viewBox="0 0 460 226" role="img" aria-label="Welford trace on 4000, 4001, 4002. Step 1: d 4000, mean 4000, m2 0. Step 2: d 1, mean 4000.5, m2 0.5. Step 3: d 1.5, mean 4001, m2 2.0. Sample variance 1.0, population variance 0.667."><title>Welford trace on 4000, 4001, 4002. Step 1: d 4000, mean 4000, m2 0. Step 2: d 1, mean 4000.5, m2 0.5. Step 3: d 1.5, mean 4001, m2 2.0. Sample variance 1.0, population variance 0.667.</title><desc>Each step subtracts the running mean first, so the numbers that get multiplied stay small and m2 only grows by small, non-negative amounts.</desc>
<text class="h" x="20" y="22">Welford on 4000, 4001, 4002</text>
<text class="s m mono" x="20" y="44">d = x − old mean;  m2 += d·(x − new mean)</text>
<text class="s m" x="20" y="72">n</text><text class="s m" x="50" y="72">x</text><text class="s m" x="110" y="72">d</text><text class="s m" x="180" y="72">mean</text><text class="s m" x="270" y="72">added to m2</text><text class="s m" x="390" y="72">m2</text>
<line class="gr" x1="20" y1="80" x2="440" y2="80"/>
<text class="s mono" x="20" y="102">1</text><text class="s mono" x="50" y="102">4000</text><text class="s mono" x="110" y="102">4000</text><text class="s mono" x="180" y="102">4000</text><text class="s mono" x="270" y="102">4000·0 = 0</text><text class="s mono" x="390" y="102">0</text>
<rect class="bxo" x="104" y="114" width="44" height="20" rx="3"/>
<text class="s mono" x="20" y="128">2</text><text class="s mono" x="50" y="128">4001</text><text class="s mono ok" x="110" y="128">1</text><text class="s mono" x="180" y="128">4000.5</text><text class="s mono" x="270" y="128">1·0.5 = 0.5</text><text class="s mono" x="390" y="128">0.5</text>
<rect class="bxo" x="104" y="140" width="44" height="20" rx="3"/>
<text class="s mono" x="20" y="154">3</text><text class="s mono" x="50" y="154">4002</text><text class="s mono ok" x="110" y="154">1.5</text><text class="s mono" x="180" y="154">4001</text><text class="s mono" x="270" y="154">1.5·1 = 1.5</text><text class="s mono" x="390" y="154">2.0</text>
<rect class="bxo" x="20" y="172" width="420" height="30" rx="5"/>
<text class="s mono ok" x="125" y="192" text-anchor="middle">s² = m2/(n−1) = 1.0</text><text class="s mono ok" x="335" y="192" text-anchor="middle">σ² = m2/n = 0.667</text>
<text class="s m" x="20" y="220">d stays the size of the spread, never near 4000²</text>
</svg>
<figcaption>Each step subtracts the running mean first, so the numbers that get multiplied stay small and m2 only grows by small, non-negative amounts.</figcaption>
</figure>

### Source 3: nullbuffer — why Welford is stable, overflow, Kahan as complement
**URL:** https://nullbuffer.com/articles/welford_algorithm.html
**Author:** nullbuffer
- "The proposed way of computing the running average is more numerically stable. In this case numerical stability refers to a potential loss of precision: in the second method, the intermediate result (sum) will tend to grow without bound, which means we will eventually lose low-end precision."
- "In the first method since we are looking at the relative values, the intermediate result should stay of a roughly similar magnitude from the input data meaning that it will retain precision better."
- "Overflow: sum += x; navg = sum / i; in the above code suppose we have large numbers, then the value of their sum may exceed DBL_MAX causing overflow which is not the case in the other approach."
- "NOTE: In this discussion we are not considering the potential loss of precision introduced by adding two numbers that differ in magnitude by the significant digits available (e.g. 1 + 1e-12), in these cases Kahan summation algorithm can be used to compensate for these errors."
- "As the numbers grow larger, the exponent ... begins to increase, which means that the significant digits begin to move away from the binary-point."

## The single fact

The fixes: Kahan's correction term c recovers lost bits (error independent of term count); Welford's M₂ recursion keeps deviations small (m₂ can never go negative); and non-associativity makes thread counts change results, so fixed reduction orders are mandatory.

## Source list

1. `geodesic-fixes.md` — Kahan loop, -ffast-math caveat, Welford code, pairing/blocking, non-associativity
2. `wiki-welford.md` — M₂ recurrence, σ², s², two-pass alternative, Chan pairwise
3. `nullbuffer.md` — why Welford stays stable (means stay near input magnitude), overflow of naive, Kahan as complement
