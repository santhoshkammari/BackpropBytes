# Numerical Computing

## Idea

Computers store approximations of numbers, not exact values. This section shows the traps (floating point, cancellation, overflow, ill-conditioned matrices) and the fixes that keep training from going NaN.

## Picture

```mermaid
flowchart LR
    accTitle: Numerical Computing
    accDescr: Flowchart: IEEE 754 floats sign, exponent, mantissa; Machine epsilon holes in number line; Catastrophic cancellation Welford, log1p, Kahan; Log-sum-exp trick subtract the max; ...
  A["IEEE 754 floats<br/>sign, exponent, mantissa"] --> B["Machine epsilon<br/>holes in number line"]
  B --> C["Catastrophic cancellation<br/>Welford, log1p, Kahan"]
  C --> D["Log-sum-exp trick<br/>subtract the max"]
  D --> E["Solve, do not invert<br/>LU, Cholesky"]
  E --> F["Big sparse matrices<br/>iterative methods"]
  F --> G["GPU memory hierarchy<br/>bytes moved"]
  G --> H["Mixed precision<br/>fp16, bf16, fp32 master"]
```

**TL;DR:** Computers lie about numbers. Store approximations, not exact values. Naive math on approximations makes silent garbage — NaN losses, zero gradients, training runs drifting into nonsense. This section builds instinct for traps: IEEE 754 floating point, catastrophic cancellation, log-sum-exp trick, why you never invert matrix, how GPUs move data, mixed-precision regime now default for serious training. Not academic footnotes. Difference between model that converges and one that silently fails at 3 AM.

Kept getting `NaN` in training runs. I kept lowering learning rate until two-day debug found unprotected `log(0)`. Enough to make numbers deserve real look.

Numerical computing studies math on machines that cannot do math perfectly. Field goes back to 1950s, when scientists saw computers add error every time they store number. In ML, errors compound across millions of operations per training step. Result: subtle accuracy drift to spectacular NaN explosions.

## Computers Lie About Numbers

Start with most famous lie in computing.

```python
a = 0.1 + 0.2
print(a == 0.3)        # False
print(f"{a:.20f}")     # 0.30000000000000004441
```

First time I saw this, thought Python was broken. Not broken. Problem goes deeper than any programming language. Computers use binary — base 2 — and in base 2, 0.1 has no exact representation. Same reason 1/3 has no exact decimal representation: 0.33333... goes on forever. In binary, 0.1 also goes forever. Computer stores closest binary fraction it can fit. Tiny error appears. Not bug. Law of universe, like friction.

**IEEE 754 standard**, set in 1985 and used by almost every computer, defines these approximations. Every floating-point number stores three pieces: **sign bit** (positive or negative), **exponent** (sets magnitude), and **mantissa** (also called **significand**, carries precision digits). Think scientific notation. Number -2.998 × 10⁸ has sign (negative), significand (2.998), and exponent (8). IEEE 754 does same thing in base 2: value is (-1)^sign × 1.mantissa × 2^(exponent - bias).

Good mental model: ruler with uneven tick marks. Near zero, ticks pack tight — very small numbers stay distinguishable. At larger magnitudes, ticks spread apart. Between 1.0 and 2.0, float32 has millions of representable values. Between 10,000,000 and 10,000,001, maybe none. Ruler covers huge range, but pays by getting coarser as numbers grow.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="A toy float with 2 mantissa bits has 4 values in each range from one power of two to the next. Ticks are packed near zero, 0.25 apart between 1 and 2, and 1 apart between 4 and 8. The gap doubles at each power of two."><title>A toy float with 2 mantissa bits has 4 values in each range from one power of two to the next. Ticks are packed near zero, 0.25 apart between 1 and 2, and 1 apart between 4 and 8. The gap doubles at each power of two.</title><desc>Floats are dense near zero and sparse for big numbers: the gap between neighbours doubles at every power of two.</desc>
<text class="h" x="30" y="24">toy float: 2 mantissa bits</text>
<text class="s m" x="30" y="44">4 values between each power of 2</text>
<line class="ln" x1="40" y1="114" x2="440" y2="114"/>
<path class="la" d="M40.00,96 v18 M43.12,96 v18 M46.25,96 v18 M49.38,96 v18 M52.50,96 v18 M55.62,96 v18 M58.75,96 v18 M61.88,96 v18 M65.00,96 v18 M71.25,96 v18 M77.50,96 v18 M83.75,96 v18 M90.00,96 v18 M102.50,96 v18 M115.00,96 v18 M127.50,96 v18 M140.00,96 v18 M165.00,96 v18 M190.00,96 v18 M215.00,96 v18 M240.00,96 v18 M290.00,96 v18 M340.00,96 v18 M390.00,96 v18 M440.00,96 v18"/>
<text class="s" x="40" y="134" text-anchor="middle">0</text><text class="s" x="90" y="134" text-anchor="middle">1</text><text class="s" x="140" y="134" text-anchor="middle">2</text><text class="s" x="240" y="134" text-anchor="middle">4</text><text class="s" x="440" y="134" text-anchor="middle">8</text>
<text class="s ok" x="58" y="84" text-anchor="middle">dense</text>
<path class="ln" d="M90,148 v6 h12.5 v-6"/><text class="s" x="96" y="172" text-anchor="middle">gap ¼</text>
<path class="ln" d="M140,148 v6 h25 v-6"/><text class="s" x="152" y="172" text-anchor="middle">gap ½</text>
<path class="lw" d="M390,148 v6 h50 v-6"/><text class="s wa" x="415" y="172" text-anchor="middle">gap 1</text>
<text class="s wa" x="340" y="84" text-anchor="middle">sparse: big holes</text>
<text class="s m" x="30" y="206">float32 does the same with 23 bits:</text>
<text class="s m" x="30" y="224">gap just above 1.0 is ε ≈ 1.19 × 10⁻⁷</text>
</svg>
<figcaption>Floats are dense near zero and sparse for big numbers: the gap between neighbours doubles at every power of two.</figcaption>
</figure>

Formats you'll see in practice: **float64** (double precision: 1 sign + 11 exponent + 52 mantissa bits, about 15-16 decimal digits of precision), **float32** (single precision: 1 sign + 8 exponent + 23 mantissa bits, about 7 decimal digits), **float16** (half precision: 1 sign + 5 exponent + 10 mantissa bits, about 3.3 decimal digits), and **bfloat16** (brain float: 1 sign + 8 exponent + 7 mantissa bits, about 2.4 decimal digits but same range as float32). NumPy defaults to float64. PyTorch defaults to float32. Gap matters a lot. We come back to it.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Bit layouts drawn to scale. float64: 1 sign, 11 exponent, 52 mantissa bits. float32: 1, 8, 23. float16: 1, 5, 10. bfloat16: 1, 8, 7, the same exponent as float32 so the same range."><title>Bit layouts drawn to scale. float64: 1 sign, 11 exponent, 52 mantissa bits. float32: 1, 8, 23. float16: 1, 5, 10. bfloat16: 1, 8, 7, the same exponent as float32 so the same range.</title><desc>Exponent bits set how big or small a number can be; mantissa bits set how many digits it keeps.</desc>
<rect class="bxw" x="20" y="16" width="12" height="12"/><text class="s" x="38" y="27">sign</text>
<rect class="bxa" x="90" y="16" width="12" height="12"/><text class="s" x="108" y="27">exponent: range</text>
<rect class="bxo" x="250" y="16" width="12" height="12"/><text class="s" x="268" y="27">mantissa: precision</text>
<text class="s" x="82" y="77" text-anchor="end">float64</text>
<rect class="bxw" x="90" y="60" width="6" height="24"/>
<rect class="bxa" x="96" y="60" width="66" height="24"/><text class="s" x="129" y="77" text-anchor="middle">11</text>
<rect class="bxo" x="162" y="60" width="312" height="24"/><text class="s" x="318" y="77" text-anchor="middle">52</text>
<text class="s m" x="90" y="100">≈ 15–16 digits</text>
<text class="s" x="82" y="133" text-anchor="end">float32</text>
<rect class="bxw" x="90" y="116" width="6" height="24"/>
<rect class="bxa" x="96" y="116" width="48" height="24"/><text class="s" x="120" y="133" text-anchor="middle">8</text>
<rect class="bxo" x="144" y="116" width="138" height="24"/><text class="s" x="213" y="133" text-anchor="middle">23</text>
<text class="s m" x="90" y="156">≈ 7 digits</text>
<text class="s" x="82" y="189" text-anchor="end">float16</text>
<rect class="bxw" x="90" y="172" width="6" height="24"/>
<rect class="bxa" x="96" y="172" width="30" height="24"/><text class="s" x="111" y="189" text-anchor="middle">5</text>
<rect class="bxo" x="126" y="172" width="60" height="24"/><text class="s" x="156" y="189" text-anchor="middle">10</text>
<text class="s m" x="90" y="212">≈ 3.3 digits, small range</text>
<text class="s" x="82" y="245" text-anchor="end">bfloat16</text>
<rect class="bxw" x="90" y="228" width="6" height="24"/>
<rect class="bxa" x="96" y="228" width="48" height="24"/><text class="s" x="120" y="245" text-anchor="middle">8</text>
<rect class="bxo" x="144" y="228" width="42" height="24"/><text class="s" x="165" y="245" text-anchor="middle">7</text>
<text class="s m" x="90" y="268">≈ 2.4 digits, fp32 range</text>
</svg>
<figcaption>Exponent bits set how big or small a number can be; mantissa bits set how many digits it keeps.</figcaption>
</figure>

## The Number Line Has Holes

Number called **machine epsilon**, often written ε, tells you fundamental resolution of your floating-point format. Smallest number you can add to 1.0 and get something different from 1.0. For float32, machine epsilon is about 1.19 × 10⁻⁷. For float64, about 2.22 × 10⁻¹⁶. Anything smaller than that, relative to number you add it to, gets swallowed. Vanishes. Like it never existed.

```python
import numpy as np

print(np.finfo(np.float32).eps)   # 1.1920929e-07
print(np.finfo(np.float64).eps)   # 2.220446049250313e-16

# When adding small to large, the small disappears
big = np.float32(1e8)
small = np.float32(1.0)
print(big + small == big)          # True — the 1.0 is gone entirely
```

Feel weight of last line. Add 1.0 to hundred million, get hundred million. 1.0 got absorbed. In float32, hundred million and hundred million plus one are same number. Tick marks on ruler sit too far apart to tell them apart.

Now think about gradient accumulation. It adds many small gradient updates to large running sum, thousands of times. If accumulated loss is in thousands and gradient update is 0.00001, update can be smaller than machine epsilon relative to sum. It disappears. Model looks like it trains, loss prints every epoch, weights have not budged. Seen this in production. Quietest bug you will meet.

There are special values too. When exponent bits are all ones and mantissa is zero, you get **infinity** — overflow result, like computing e^1000. When exponent bits are all ones but mantissa is non-zero, you get **NaN** (Not a Number), from 0/0 or infinity minus infinity. NaN is contagious: any operation involving NaN produces NaN. Strangest part — NaN is only floating-point value not equal to itself. That is how you detect it: `x != x` is true only when x is NaN.

At other extreme, when all exponent bits are zero, you get **denormalized numbers** (also called subnormals). These are tiny numbers between zero and smallest normal float, filling what would otherwise be abrupt gap. They matter because gradients near zero sometimes live in this range. Catch: some hardware processes denormals 10-100x slower than normal floats, which can cause mysterious training slowdowns.

#### Watch Out

Never compare floating-point numbers with `==`. Use `np.isclose(a, b)` or `np.allclose(a, b)` with appropriate tolerances. Applies to loss values, metrics, convergence checks — everywhere. Also: `np.isnan(x)` is friend. Sprinkle it when debugging training.

## When Small Errors Become Catastrophes

Floating-point errors are usually tiny — 10⁻⁷ relative error in float32, 10⁻¹⁶ in float64. Real danger comes when algorithm amplifies tiny errors into disasters. That is **numerical instability**. ML is full of chances for it.

Most common villain is **catastrophic cancellation**. It happens when you subtract two numbers that are nearly equal. Suppose a = 1.00000005 and b = 1.00000004 in float32. True difference is 10⁻⁸, but float32 can represent only about 7 decimal digits. Both numbers store same way. Difference becomes exactly zero. All significant digits, gone.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="a equals 1.00000005 and b equals 1.00000004. float32 keeps about 7 digits, so both are stored as 1.0000000. The true difference is 10 to the minus 8, but the stored difference is exactly 0."><title>a equals 1.00000005 and b equals 1.00000004. float32 keeps about 7 digits, so both are stored as 1.0000000. The true difference is 10 to the minus 8, but the stored difference is exactly 0.</title><desc>Both numbers round to the same float32, so their tiny true difference becomes exactly zero.</desc>
<defs><marker id="b0207c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="40" y="24">true value</text><text class="h" x="300" y="24">float32 stores</text>
<rect class="bx" x="40" y="40" width="150" height="34" rx="5"/><text class="mono" x="115" y="62" text-anchor="middle">1.00000005</text>
<rect class="bx" x="40" y="88" width="150" height="34" rx="5"/><text class="mono" x="115" y="110" text-anchor="middle">1.00000004</text>
<path class="ln" d="M190,57 H298" marker-end="url(#b0207c1)"/><path class="ln" d="M190,105 H298" marker-end="url(#b0207c1)"/>
<text class="s m" x="244" y="50" text-anchor="middle">round</text>
<rect class="bxw" x="300" y="40" width="150" height="34" rx="5"/><text class="mono" x="375" y="62" text-anchor="middle">1.0000000</text>
<rect class="bxw" x="300" y="88" width="150" height="34" rx="5"/><text class="mono" x="375" y="110" text-anchor="middle">1.0000000</text>
<text class="s m" x="40" y="144">a − b</text>
<rect class="bxo" x="40" y="152" width="150" height="34" rx="5"/><text class="mono" x="115" y="174" text-anchor="middle">1 × 10⁻⁸</text>
<rect class="bxw" x="300" y="152" width="150" height="34" rx="5"/><text class="mono" x="375" y="174" text-anchor="middle">0</text>
<text class="s m" x="40" y="212">about 7 digits fit; the difference lives</text>
<text class="s m" x="40" y="228">in the 8th digit, so all of it is lost</text>
</svg>
<figcaption>Both numbers round to the same float32, so their tiny true difference becomes exactly zero.</figcaption>
</figure>

Where does this ambush us in practice? Variance. Textbook one-pass formula says Var(X) = E[X²] - E[X]². Both terms can be huge when mean is large, but their difference — actual variance — might be tiny. In float32, this formula can return zero for data with small spread around large mean. Worse, it can return *negative* number, which makes no sense for variance. Batch normalization computes variance of activations on every forward pass. If activations have large mean and small variance, textbook formula silently poisons normalization layer.

Fix is **Welford's algorithm**, online method that accumulates variance without subtracting two large numbers. It keeps running mean and running sum of squared deviations from that mean, updating both as each data point arrives. Single pass through data. Numerically stable. Every serious library uses this under hood.

```python
import numpy as np

# The textbook formula self-destructs for large means with small variance
data = np.float32([10000000.0, 10000001.0, 10000002.0])
naive_var = np.mean(data**2) - np.mean(data)**2
print(f"Naive variance:   {naive_var}")    # 0.0 — completely wrong
print(f"Correct variance: {np.var(data)}") # 0.6667 — np.var uses stable algorithm

# Welford's algorithm — stable single-pass variance
def welford_var(data):
    n = 0
    mean = 0.0
    M2 = 0.0
    for x in data:
        n += 1
        delta = x - mean
        mean += delta / n
        delta2 = x - mean
        M2 += delta * delta2
    return M2 / n

print(f"Welford variance: {welford_var(data.astype(np.float64)):.4f}")  # 0.6667
```

**Catastrophic cancellation** also lurks in `log(1 + x)` when x is tiny. If x = 10⁻¹⁵, then 1 + x rounds to 1.0 in float64, and `log(1.0)` is exactly 0. True answer, about 10⁻¹⁵, is gone. Python and NumPy provide `np.log1p(x)`, which computes log(1 + x) directly without adding 1 first, keeping full precision. Similarly, `np.expm1(x)` computes e^x - 1 for small x without cancellation. These show up constantly in log-likelihood computations and loss functions.

Another subtle trap: **Kahan summation**. When you add millions of small numbers (say, per-sample losses across dataset), running sum grows large while each new term stays small. Small terms start getting swallowed by machine epsilon. Kahan's algorithm keeps separate "compensation" variable that tracks accumulated rounding error and feeds it back into next addition. It turns O(n·ε) drift into O(ε) drift. Some frameworks use it internally for gradient accumulation, but naive Python `sum()` does not.

## The Log-Sum-Exp Trick

If you learn one numerical trick for ML, make it this one. It shows up in softmax, log-likelihood computations, attention scores, variational inference, everywhere. Single idea does huge amount of work.

Problem starts innocently. You have vector of numbers — say logits from neural network — and need to compute log(e^a₁ + e^a₂ + ... + e^aₙ). Maybe you compute softmax, log-partition function, or log-marginal likelihood. In exact math, straightforward. On computer, minefield.

Walk through concrete example. Suppose logits are [1000, 1001, 1002]. We need e^1000. How big? Number with 434 digits. Float64 maxes out around 10³⁰⁸. So e^1000 overflows to infinity, and whole computation returns `inf`. Now suppose logits are [-1000, -1001, -1002]. Every e^aᵢ underflows to 0.0, and we take log(0), which gives negative infinity. Both are garbage.

Trick looks simple. Factor out maximum value:

log(Σ e^aᵢ) = max(a) + log(Σ e^(aᵢ - max(a)))

Why does this work? Because Σ e^aᵢ = e^max(a) · Σ e^(aᵢ - max(a)), and taking log separates it into max(a) + log(Σ e^(aᵢ - max(a))). Now largest exponent in sum is e^(max(a) - max(a)) = e⁰ = 1. Nothing overflows. And at least one term in sum is 1, so argument to log is always at least 1, so we never take log of zero. Answer is mathematically identical to original expression. Numerics are completely different.

<figure class="dg">
<svg viewBox="0 0 480 338" role="img" aria-label="Worked example for logits 1000, 1001, 1002. Naive: e to the 1000 overflows to inf. Stable: subtract the max 1002 to get minus 2, minus 1, 0; exponentials 0.135, 0.368, 1; sum 1.503; log 0.408; add back 1002 to get 1002.408. Dividing by the sum gives softmax 0.090, 0.245, 0.665."><title>Worked example for logits 1000, 1001, 1002. Naive: e to the 1000 overflows to inf. Stable: subtract the max 1002 to get minus 2, minus 1, 0; exponentials 0.135, 0.368, 1; sum 1.503; log 0.408; add back 1002 to get 1002.408. Dividing by the sum gives softmax 0.090, 0.245, 0.665.</title><desc>Subtract the max first: every exponent is at most 0, the sum is at least 1, and the answer is the same.</desc>
<defs><marker id="b0207d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0207d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0207d3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="140" y="10" width="200" height="32" rx="5"/><text class="mono" x="240" y="31" text-anchor="middle">a = [1000, 1001, 1002]</text>
<path class="lw" d="M150,42 L86,68" marker-end="url(#b0207d2)"/>
<rect class="bxw" x="10" y="70" width="150" height="50" rx="5"/><text class="s" x="85" y="90" text-anchor="middle">naive: e^1000</text><text class="s wa" x="85" y="110" text-anchor="middle">overflow → inf</text>
<path class="la" d="M290,42 L330,68" marker-end="url(#b0207d1)"/>
<rect class="bxa" x="220" y="70" width="250" height="32" rx="5"/><text class="s" x="345" y="91" text-anchor="middle">a − max(a) = [−2, −1, 0]</text>
<path class="la" d="M345,102 V118" marker-end="url(#b0207d1)"/>
<rect class="bxa" x="220" y="120" width="250" height="32" rx="5"/><text class="s" x="345" y="141" text-anchor="middle">exp: [0.135, 0.368, 1]</text>
<path class="la" d="M345,152 V168" marker-end="url(#b0207d1)"/>
<rect class="bxa" x="220" y="170" width="250" height="32" rx="5"/><text class="s" x="345" y="191" text-anchor="middle">sum = 1.503 (always ≥ 1)</text>
<path class="la" d="M345,202 V218" marker-end="url(#b0207d1)"/>
<rect class="bxa" x="220" y="220" width="250" height="32" rx="5"/><text class="s" x="345" y="241" text-anchor="middle">log(1.503) = 0.408</text>
<path class="la" d="M345,252 V268" marker-end="url(#b0207d1)"/>
<rect class="bxo" x="220" y="270" width="250" height="32" rx="5"/><text class="s" x="345" y="291" text-anchor="middle">+ max: 1002.408</text>
<path class="ln" d="M220,186 H150 V222" marker-end="url(#b0207d3)"/>
<rect class="bxo" x="10" y="224" width="190" height="50" rx="5"/><text class="s" x="105" y="244" text-anchor="middle">÷ sum = softmax</text><text class="s" x="105" y="264" text-anchor="middle">[0.090, 0.245, 0.665]</text>
<text class="s m" x="240" y="328" text-anchor="middle">largest term is e⁰ = 1: no overflow, no log(0)</text>
</svg>
<figcaption>Subtract the max first: every exponent is at most 0, the sum is at least 1, and the answer is the same.</figcaption>
</figure>

```python
import numpy as np

def naive_logsumexp(x):
    return np.log(np.sum(np.exp(x)))

def stable_logsumexp(x):
    c = np.max(x)
    return c + np.log(np.sum(np.exp(x - c)))

big = np.array([1000.0, 1001.0, 1002.0])
print(naive_logsumexp(big))    # inf — overflow
print(stable_logsumexp(big))   # 1002.408 — correct

small = np.array([-1000.0, -1001.0, -1002.0])
print(naive_logsumexp(small))  # -inf — underflow
print(stable_logsumexp(small)) # -999.592 — correct

# scipy has it built in, and so does PyTorch
from scipy.special import logsumexp
print(logsumexp(big))          # 1002.408
```

**Softmax** uses same insight. Naively computing e^xᵢ / Σe^xⱼ overflows when any xᵢ is large. Fix: subtract max(x) from every element before exponentiating. Because constant appears in both numerator and denominator, it cancels perfectly — output is mathematically identical, but every exponent is now ≤ 0, so nothing overflows.

```python
def stable_softmax(x):
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)

logits = np.array([1000.0, 1001.0, 1002.0])
print(stable_softmax(logits))  # [0.0900, 0.2447, 0.6652] — correct
```

This is why we work with **log-probabilities** throughout ML instead of raw probabilities. Probability 10⁻³⁰⁰ underflows to zero in any floating-point format. But its log, -690.7, is ordinary number that fits comfortably in float32. Multiplying probabilities becomes adding log-probabilities. Division becomes subtraction. Everything stays in numerically comfortable range.

This is exactly why PyTorch's `CrossEntropyLoss` expects raw logits, not probabilities. Internally, it computes `log_softmax` — combining log and softmax into one numerically stable operation — and then applies negative log-likelihood. If you apply softmax yourself first and then pass result to `NLLLoss`, you break stability guarantee. Seen this mistake in production code. Model trains, sort of, but loss landscape gets noisy because of floating-point gremlins in separate softmax-then-log pipeline.

#### Key Insight

Every time you see `np.exp()` in your code, pause. Can input be large positive? Can it be very negative? If so, you probably need subtract-the-max pattern. Every time you see `np.log()`, ask: can argument be zero or negative? If so, you need `log1p` or log-sum-exp formulation. Build this reflex. It saves you from 90% of numerical bugs.

## Solving Systems Without Inverting Matrices

I still reach for matrix inversion. Notation x = A⁻¹b looks clean on paper, so it feels natural to compute. Wrong move. Computing matrix inverse is roughly three times more expensive than solving system directly, and numerical errors are worse. Mathematically elegant approach and computationally smart approach are different here.

Given Ax = b, use `np.linalg.solve(A, b)`. Under hood, this performs **LU decomposition** — it factors A into lower-triangular matrix L and upper-triangular matrix U, then solves two easy triangular systems by back-substitution. Same answer. Less work. Fewer rounding errors.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="LU decomposition: A equals L times U, with L lower-triangular and U upper-triangular. Then solve L y equals b by forward substitution from the top row, and U x equals y by back substitution from the bottom row. Computing the inverse is about three times more work."><title>LU decomposition: A equals L times U, with L lower-triangular and U upper-triangular. Then solve L y equals b by forward substitution from the top row, and U x equals y by back substitution from the bottom row. Computing the inverse is about three times more work.</title><desc>solve() factors A into two triangles, then reads off x row by row; it never builds A⁻¹.</desc>
<defs><marker id="b0207e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="24">1. factor once: A = L · U</text>
<rect class="bxa" x="40" y="40" width="18" height="18"/>
<rect class="bxa" x="58" y="40" width="18" height="18"/>
<rect class="bxa" x="76" y="40" width="18" height="18"/>
<rect class="bxa" x="94" y="40" width="18" height="18"/>
<rect class="bxa" x="40" y="58" width="18" height="18"/>
<rect class="bxa" x="58" y="58" width="18" height="18"/>
<rect class="bxa" x="76" y="58" width="18" height="18"/>
<rect class="bxa" x="94" y="58" width="18" height="18"/>
<rect class="bxa" x="40" y="76" width="18" height="18"/>
<rect class="bxa" x="58" y="76" width="18" height="18"/>
<rect class="bxa" x="76" y="76" width="18" height="18"/>
<rect class="bxa" x="94" y="76" width="18" height="18"/>
<rect class="bxa" x="40" y="94" width="18" height="18"/>
<rect class="bxa" x="58" y="94" width="18" height="18"/>
<rect class="bxa" x="76" y="94" width="18" height="18"/>
<rect class="bxa" x="94" y="94" width="18" height="18"/>
<text class="l" x="132" y="82" text-anchor="middle">=</text>
<rect class="bxa" x="160" y="40" width="18" height="18"/>
<rect class="bx" x="178" y="40" width="18" height="18"/>
<rect class="bx" x="196" y="40" width="18" height="18"/>
<rect class="bx" x="214" y="40" width="18" height="18"/>
<rect class="bxa" x="160" y="58" width="18" height="18"/>
<rect class="bxa" x="178" y="58" width="18" height="18"/>
<rect class="bx" x="196" y="58" width="18" height="18"/>
<rect class="bx" x="214" y="58" width="18" height="18"/>
<rect class="bxa" x="160" y="76" width="18" height="18"/>
<rect class="bxa" x="178" y="76" width="18" height="18"/>
<rect class="bxa" x="196" y="76" width="18" height="18"/>
<rect class="bx" x="214" y="76" width="18" height="18"/>
<rect class="bxa" x="160" y="94" width="18" height="18"/>
<rect class="bxa" x="178" y="94" width="18" height="18"/>
<rect class="bxa" x="196" y="94" width="18" height="18"/>
<rect class="bxa" x="214" y="94" width="18" height="18"/>
<text class="l" x="252" y="82" text-anchor="middle">·</text>
<rect class="bxa" x="280" y="40" width="18" height="18"/>
<rect class="bxa" x="298" y="40" width="18" height="18"/>
<rect class="bxa" x="316" y="40" width="18" height="18"/>
<rect class="bxa" x="334" y="40" width="18" height="18"/>
<rect class="bx" x="280" y="58" width="18" height="18"/>
<rect class="bxa" x="298" y="58" width="18" height="18"/>
<rect class="bxa" x="316" y="58" width="18" height="18"/>
<rect class="bxa" x="334" y="58" width="18" height="18"/>
<rect class="bx" x="280" y="76" width="18" height="18"/>
<rect class="bx" x="298" y="76" width="18" height="18"/>
<rect class="bxa" x="316" y="76" width="18" height="18"/>
<rect class="bxa" x="334" y="76" width="18" height="18"/>
<rect class="bx" x="280" y="94" width="18" height="18"/>
<rect class="bx" x="298" y="94" width="18" height="18"/>
<rect class="bx" x="316" y="94" width="18" height="18"/>
<rect class="bxa" x="334" y="94" width="18" height="18"/>
<text class="s" x="76" y="128" text-anchor="middle">A</text><text class="s" x="196" y="128" text-anchor="middle">L: lower</text><text class="s" x="316" y="128" text-anchor="middle">U: upper</text>
<text class="h" x="30" y="162">2. two easy triangle solves</text>
<rect class="bxa" x="30" y="176" width="200" height="56" rx="6"/><text class="mono" x="130" y="198" text-anchor="middle">L y = b</text><text class="s m" x="130" y="220" text-anchor="middle">top row first</text>
<path class="la" d="M230,204 H248" marker-end="url(#b0207e1)"/>
<rect class="bxa" x="250" y="176" width="200" height="56" rx="6"/><text class="mono" x="350" y="198" text-anchor="middle">U x = y</text><text class="s m" x="350" y="220" text-anchor="middle">bottom row first</text>
<text class="s ok" x="30" y="256">solve(A, b): same answer, less work</text>
<text class="s wa" x="30" y="276">inv(A) @ b: about 3× the work, more error</text>
</svg>
<figcaption>solve() factors A into two triangles, then reads off x row by row; it never builds A⁻¹.</figcaption>
</figure>

If your matrix A is symmetric and positive definite — common in ML, think covariance matrices, kernel matrices, Gram matrix XᵀX — you can do better. **Cholesky decomposition** factors A = LLᵀ where L is lower-triangular. It is about twice as fast as general LU, and more numerically stable because it exploits matrix structure. Use `np.linalg.cholesky()` followed by `scipy.linalg.cho_solve()`.

But how do you know if system is trustworthy? **Condition number** of matrix, written κ(A), measures how much input errors get amplified in output. If κ(A) = 10ᵏ, you lose roughly k digits of precision in solution. Condition number of 10¹⁶ means your float64 answer has essentially zero reliable digits — you have been rearranging noise. Practical rule is simple: check it with `np.linalg.cond(A)`, and if number is bigger than about 10¹⁰, treat solution with deep suspicion.

```python
import numpy as np

A = np.array([[4.0, 1.0], [1.0, 3.0]])
b = np.array([1.0, 2.0])

# Don't do this:
x_bad = np.linalg.inv(A) @ b

# Do this:
x_good = np.linalg.solve(A, b)

print(f"Condition number: {np.linalg.cond(A):.2f}")  # 2.62 — healthy

# Ill-conditioned example
X = np.random.randn(100, 50)
XtX = X.T @ X
lam = 1.0
print(f"Unregularized cond: {np.linalg.cond(XtX):.0f}")
print(f"Regularized cond:   {np.linalg.cond(XtX + lam * np.eye(50)):.0f}")
```

That last example connects to something deep. In **ridge regression**, normal equations give (XᵀX)β = Xᵀy. If features are correlated, XᵀX becomes ill-conditioned — smallest eigenvalues sit near zero, condition number explodes, and solution oscillates wildly with tiny changes in data. Adding regularization term λI to get (XᵀX + λI)β = Xᵀy inflates those tiny eigenvalues and pulls condition number back to something sane. Regularization is not only about preventing overfitting. It also makes linear algebra solvable on machine with finite precision. Two problems, one fix.

## When Matrices Get Too Big

LU and Cholesky are **direct solvers** — they give answer (up to floating-point rounding) in fixed number of steps. But they scale as O(n³). When n is a million — large graph Laplacian, kernel matrix for big dataset — you cannot even store full matrix in memory, let alone factor it.

**Iterative methods** approach solution gradually, producing better approximation with each step. Workhorse for symmetric positive definite systems is **conjugate gradient method**. It only needs matrix-vector products Av, never full matrix itself. That means it works beautifully with **sparse matrices** — matrices mostly full of zeros, stored in compact formats that record only non-zero entries.

Sparse matrices are everywhere in ML. Document-term matrix with 100,000 documents and 50,000 words has 5 billion entries, but single document uses maybe 500 unique words. That is 99.999% zeros. Storing full dense matrix is absurd. Two standard sparse formats are **CSR (Compressed Sparse Row)** and **CSC (Compressed Sparse Column)**. CSR stores three arrays — non-zero values, their column indices, and pointers to where each row starts — making row slicing and matrix-vector products fast. CSC is column-oriented analog. In Python, `scipy.sparse` handles both. Rule of thumb: above about 90% zeros, sparse wins on memory and speed.

<figure class="dg">
<svg viewBox="0 0 480 374" role="img" aria-label="A 4 by 5 matrix with six non-zeros stored in CSR form: values 5, 2, 3, 1, 4, 6; column indices 0, 3, 1, 0, 2, 4; row pointers 0, 2, 3, 3, 6. Row i is the slice from pointer i to pointer i plus 1."><title>A 4 by 5 matrix with six non-zeros stored in CSR form: values 5, 2, 3, 1, 4, 6; column indices 0, 3, 1, 0, 2, 4; row pointers 0, 2, 3, 3, 6. Row i is the slice from pointer i to pointer i plus 1.</title><desc>CSR keeps only the non-zero values, their column numbers, and where each row starts.</desc>
<text class="s m" x="60" y="20">column</text>
<text class="s m" x="50" y="66" text-anchor="end">row 0</text>
<rect class="bxa" x="60" y="44" width="34" height="34"/>
<text class="mono" x="77" y="66" text-anchor="middle">5</text>
<rect class="bx" x="94" y="44" width="34" height="34"/>
<text class="m" x="111" y="66" text-anchor="middle">·</text>
<rect class="bx" x="128" y="44" width="34" height="34"/>
<text class="m" x="145" y="66" text-anchor="middle">·</text>
<rect class="bxa" x="162" y="44" width="34" height="34"/>
<text class="mono" x="179" y="66" text-anchor="middle">2</text>
<rect class="bx" x="196" y="44" width="34" height="34"/>
<text class="m" x="213" y="66" text-anchor="middle">·</text>
<text class="s m" x="50" y="100" text-anchor="end">row 1</text>
<rect class="bx" x="60" y="78" width="34" height="34"/>
<text class="m" x="77" y="100" text-anchor="middle">·</text>
<rect class="bxa" x="94" y="78" width="34" height="34"/>
<text class="mono" x="111" y="100" text-anchor="middle">3</text>
<rect class="bx" x="128" y="78" width="34" height="34"/>
<text class="m" x="145" y="100" text-anchor="middle">·</text>
<rect class="bx" x="162" y="78" width="34" height="34"/>
<text class="m" x="179" y="100" text-anchor="middle">·</text>
<rect class="bx" x="196" y="78" width="34" height="34"/>
<text class="m" x="213" y="100" text-anchor="middle">·</text>
<text class="s m" x="50" y="134" text-anchor="end">row 2</text>
<rect class="bx" x="60" y="112" width="34" height="34"/>
<text class="m" x="77" y="134" text-anchor="middle">·</text>
<rect class="bx" x="94" y="112" width="34" height="34"/>
<text class="m" x="111" y="134" text-anchor="middle">·</text>
<rect class="bx" x="128" y="112" width="34" height="34"/>
<text class="m" x="145" y="134" text-anchor="middle">·</text>
<rect class="bx" x="162" y="112" width="34" height="34"/>
<text class="m" x="179" y="134" text-anchor="middle">·</text>
<rect class="bx" x="196" y="112" width="34" height="34"/>
<text class="m" x="213" y="134" text-anchor="middle">·</text>
<text class="s m" x="50" y="168" text-anchor="end">row 3</text>
<rect class="bxa" x="60" y="146" width="34" height="34"/>
<text class="mono" x="77" y="168" text-anchor="middle">1</text>
<rect class="bx" x="94" y="146" width="34" height="34"/>
<text class="m" x="111" y="168" text-anchor="middle">·</text>
<rect class="bxa" x="128" y="146" width="34" height="34"/>
<text class="mono" x="145" y="168" text-anchor="middle">4</text>
<rect class="bx" x="162" y="146" width="34" height="34"/>
<text class="m" x="179" y="168" text-anchor="middle">·</text>
<rect class="bxa" x="196" y="146" width="34" height="34"/>
<text class="mono" x="213" y="168" text-anchor="middle">6</text>
<text class="s m" x="77" y="36" text-anchor="middle">0</text>
<text class="s m" x="111" y="36" text-anchor="middle">1</text>
<text class="s m" x="145" y="36" text-anchor="middle">2</text>
<text class="s m" x="179" y="36" text-anchor="middle">3</text>
<text class="s m" x="213" y="36" text-anchor="middle">4</text>
<text class="s m" x="250" y="80">6 of 20 cells</text><text class="s m" x="250" y="98">are non-zero</text>
<text class="h" x="30" y="214">CSR: three arrays</text>
<text class="s" x="132" y="246" text-anchor="end">values</text>
<rect class="bxa" x="140" y="226" width="34" height="30"/><text class="mono" x="157" y="246" text-anchor="middle">5</text>
<rect class="bxa" x="174" y="226" width="34" height="30"/><text class="mono" x="191" y="246" text-anchor="middle">2</text>
<rect class="bxa" x="208" y="226" width="34" height="30"/><text class="mono" x="225" y="246" text-anchor="middle">3</text>
<rect class="bxa" x="242" y="226" width="34" height="30"/><text class="mono" x="259" y="246" text-anchor="middle">1</text>
<rect class="bxa" x="276" y="226" width="34" height="30"/><text class="mono" x="293" y="246" text-anchor="middle">4</text>
<rect class="bxa" x="310" y="226" width="34" height="30"/><text class="mono" x="327" y="246" text-anchor="middle">6</text>
<text class="s" x="132" y="282" text-anchor="end">col index</text>
<rect class="bx" x="140" y="262" width="34" height="30"/><text class="mono" x="157" y="282" text-anchor="middle">0</text>
<rect class="bx" x="174" y="262" width="34" height="30"/><text class="mono" x="191" y="282" text-anchor="middle">3</text>
<rect class="bx" x="208" y="262" width="34" height="30"/><text class="mono" x="225" y="282" text-anchor="middle">1</text>
<rect class="bx" x="242" y="262" width="34" height="30"/><text class="mono" x="259" y="282" text-anchor="middle">0</text>
<rect class="bx" x="276" y="262" width="34" height="30"/><text class="mono" x="293" y="282" text-anchor="middle">2</text>
<rect class="bx" x="310" y="262" width="34" height="30"/><text class="mono" x="327" y="282" text-anchor="middle">4</text>
<text class="s" x="132" y="318" text-anchor="end">row ptr</text>
<rect class="bxo" x="140" y="298" width="34" height="30"/><text class="mono" x="157" y="318" text-anchor="middle">0</text>
<rect class="bxo" x="174" y="298" width="34" height="30"/><text class="mono" x="191" y="318" text-anchor="middle">2</text>
<rect class="bxo" x="208" y="298" width="34" height="30"/><text class="mono" x="225" y="318" text-anchor="middle">3</text>
<rect class="bxo" x="242" y="298" width="34" height="30"/><text class="mono" x="259" y="318" text-anchor="middle">3</text>
<rect class="bxo" x="276" y="298" width="34" height="30"/><text class="mono" x="293" y="318" text-anchor="middle">6</text>
<text class="s m" x="360" y="241">the numbers</text>
<text class="s m" x="360" y="277">their columns</text>
<text class="s m" x="322" y="313">row starts</text>
<text class="s m" x="30" y="348">row i = values[ptr i : ptr i+1]</text><text class="s m" x="30" y="366">row 2 is empty: ptr 3 to 3</text>
</svg>
<figcaption>CSR keeps only the non-zero values, their column numbers, and where each row starts.</figcaption>
</figure>

For finding eigenvalues of large sparse matrices — top principal components, smallest eigenvectors of graph Laplacian for spectral clustering — tools change again. **Power iteration** is simplest: multiply by A, normalize, repeat. It converges to largest eigenvector. Google's original PageRank was basically power iteration on web's link matrix. For more eigenvectors at once, **Lanczos algorithm** (SciPy's `scipy.sparse.linalg.eigsh()`) is standard. For truly massive matrices where even Lanczos is slow, **randomized SVD** — project into random low-dimensional subspace, then compute exact SVD there — works surprisingly well. Scikit-learn's PCA uses it by default.

## The GPU: A Factory Floor, Not an Office

CPU is like small team of brilliant engineers. Maybe 16 of them, each good at complex reasoning, branching logic, and varied work. GPU is like factory floor with thousands of workers, each doing one simple repetitive task in lockstep. CPU wins when work is varied and sequential. GPU wins when work is uniform and parallel. Matrix multiplication — heartbeat of neural networks — is exactly kind of uniform, embarrassingly parallel work factory floor devours.

GPU **memory hierarchy** is where most performance stories live. **Global memory** — VRAM on spec sheets, 24GB on an RTX 4090, 80GB on an A100 — is large but slow. **Shared memory** is small, fast scratchpad (tens of KB) shared within thread block, sitting on chip itself. **Registers** are fastest, private to each thread. Counterintuitive reality: **memory bandwidth**, not compute, is usually bottleneck. Moving data from global memory to compute cores takes far longer than arithmetic itself. Modern GPU can perform trillions of operations per second, but if every operation fetches from global memory, it sits idle waiting for data most of time.

This is why algorithms like **FlashAttention** matter. Standard attention computes and stores full N×N attention matrix in global memory. FlashAttention tiles computation so each block fits in shared memory, processes it entirely on-chip, and writes only final output back to global memory. FLOPs are same or slightly higher. But memory traffic drops dramatically, so it runs much faster. Lesson generalizes: in GPU computing, question is rarely "how many operations?" and almost always "how many bytes moved?"

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="GPU memory: registers are fastest and private to each thread, shared memory is a small on-chip scratchpad of tens of KB, global memory is large but slow, 24 GB on an RTX 4090 and 80 GB on an A100. Standard attention writes the N by N score matrix to global memory and reads it back. FlashAttention keeps tiles in shared memory and writes only the output."><title>GPU memory: registers are fastest and private to each thread, shared memory is a small on-chip scratchpad of tens of KB, global memory is large but slow, 24 GB on an RTX 4090 and 80 GB on an A100. Standard attention writes the N by N score matrix to global memory and reads it back. FlashAttention keeps tiles in shared memory and writes only the output.</title><desc>Global memory is big but slow; FlashAttention keeps the N×N scores on chip and writes only the output.</desc>
<defs><marker id="b0207g1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0207g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="30" y="22">GPU memory hierarchy</text>
<rect class="bxo" x="180" y="34" width="120" height="30" rx="4"/><text class="s" x="240" y="54" text-anchor="middle">registers</text>
<rect class="bxa" x="120" y="70" width="240" height="30" rx="4"/><text class="s" x="240" y="90" text-anchor="middle">shared memory: tens of KB</text>
<rect class="bxw" x="40" y="106" width="400" height="30" rx="4"/><text class="s" x="240" y="126" text-anchor="middle">global memory: 24 GB (4090), 80 GB (A100)</text>
<text class="s ok" x="310" y="54">fastest, per thread</text>
<text class="s m" x="40" y="54">on chip ↑ fast</text>
<text class="s wa" x="40" y="154">large but slow: the bottleneck</text>
<line class="gr" x1="20" y1="168" x2="460" y2="168"/>
<text class="h" x="30" y="192">attention: bytes moved to global memory</text>
<text class="s" x="30" y="218">standard</text>
<rect class="bx" x="30" y="226" width="130" height="44" rx="5"/><text class="s" x="95" y="252" text-anchor="middle">compute</text>
<rect class="bxw" x="320" y="226" width="130" height="44" rx="5"/><text class="s" x="385" y="252" text-anchor="middle">global mem</text>
<path class="lw" d="M160,238 H318" marker-end="url(#b0207g1)"/><text class="s wa" x="240" y="232" text-anchor="middle">write N×N scores</text>
<path class="lw" d="M318,262 H162" marker-end="url(#b0207g1)"/><text class="s wa" x="240" y="282" text-anchor="middle">read them back</text>
<text class="s" x="30" y="304">FlashAttention</text>
<rect class="bxa" x="30" y="312" width="130" height="40" rx="5"/><text class="s" x="95" y="336" text-anchor="middle">tiles on chip</text>
<rect class="bx" x="320" y="312" width="130" height="40" rx="5"/><text class="s" x="385" y="336" text-anchor="middle">global mem</text>
<path class="lo" d="M160,332 H318" marker-end="url(#b0207g2)"/><text class="s ok" x="240" y="326" text-anchor="middle">output only</text>
</svg>
<figcaption>Global memory is big but slow; FlashAttention keeps the N×N scores on chip and writes only the output.</figcaption>
</figure>

Modern GPUs also include **Tensor Cores**, specialized hardware units that perform small matrix multiplies (4×4 or 8×8 blocks) in reduced precision at extraordinary speed. Tensor Core can multiply in float16 while accumulating result in float32, getting roughly 2-8x throughput of standard CUDA cores. This hardware makes next section practical.

## Mixed Precision — Training with Half the Bits

Training in full float32 is safe but wasteful. That is idea behind **mixed-precision training**: most neural network operations — forward pass matrix multiplies, convolutions, attention — do not need 32 bits of precision. They work fine in 16-bit. So run forward and backward passes in half precision (float16 or bfloat16), which uses half memory and runs faster on Tensor Cores. Keep **master copy** of weights in float32, and do weight update step in float32. Whole scheme.

Danger with **float16** is limited range. Smallest positive normal float16 is about 6×10⁻⁵. Gradient values smaller than this underflow to zero, and model silently stops learning. **Loss scaling** handles this: before backward pass, multiply loss by large constant (say 1024). This scales all gradients up into float16's representable range. After backward pass, divide by same constant before updating weights. PyTorch's `GradScaler` does this automatically, increasing scale when training is stable and decreasing it when it detects overflow.

```python
import torch
from torch.cuda.amp import autocast, GradScaler
model = MyModel().cuda()
optimizer = torch.optim.Adam(model.parameters())
scaler = GradScaler()

for inputs, targets in dataloader:
    optimizer.zero_grad()
    with autocast():                          # forward in fp16
        outputs = model(inputs.cuda())
        loss = loss_fn(outputs, targets.cuda())
    scaler.scale(loss).backward()             # backward in fp16 with scaled loss
    scaler.step(optimizer)                    # unscale gradients, update in fp32
    scaler.update()                           # adjust scale factor
```

<figure class="dg">
<svg viewBox="0 0 480 372" role="img" aria-label="One mixed-precision step. The float32 master weights are cast to fp16. Forward runs in fp16. The loss is multiplied by a scale such as 1024. Backward gives fp16 gradients. The gradients are divided by the scale, and the update is applied to the float32 master weights. Then the loop repeats."><title>One mixed-precision step. The float32 master weights are cast to fp16. Forward runs in fp16. The loss is multiplied by a scale such as 1024. Backward gives fp16 gradients. The gradients are divided by the scale, and the update is applied to the float32 master weights. Then the loop repeats.</title><desc>Only the forward and backward passes use fp16; the scale keeps small gradients from underflowing, and the update stays in fp32.</desc>
<defs><marker id="b0207h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="110" y="12" width="260" height="38" rx="6"/><text class="s" x="240" y="36" text-anchor="middle">master weights, fp32</text>
<path class="ln" d="M240,50 V64" marker-end="url(#b0207h1)"/>
<rect class="bxa" x="110" y="66" width="260" height="38" rx="6"/><text class="s" x="240" y="90" text-anchor="middle">cast to fp16 copy</text>
<path class="ln" d="M240,104 V118" marker-end="url(#b0207h1)"/>
<rect class="bxa" x="110" y="120" width="260" height="38" rx="6"/><text class="s" x="240" y="144" text-anchor="middle">forward pass, fp16 → loss</text>
<path class="ln" d="M240,158 V172" marker-end="url(#b0207h1)"/>
<rect class="bxw" x="110" y="174" width="260" height="38" rx="6"/><text class="s" x="240" y="198" text-anchor="middle">loss × scale (say 1024)</text>
<path class="ln" d="M240,212 V226" marker-end="url(#b0207h1)"/>
<rect class="bxa" x="110" y="228" width="260" height="38" rx="6"/><text class="s" x="240" y="252" text-anchor="middle">backward, fp16 grads</text>
<path class="ln" d="M240,266 V280" marker-end="url(#b0207h1)"/>
<rect class="bxw" x="110" y="282" width="260" height="38" rx="6"/><text class="s" x="240" y="306" text-anchor="middle">grads ÷ scale</text>
<path class="ln" d="M240,320 V334" marker-end="url(#b0207h1)"/>
<rect class="bxo" x="110" y="336" width="260" height="34" rx="6"/><text class="s" x="240" y="358" text-anchor="middle">update master, fp32</text>
<path class="ln dash" d="M370,353 H440 V31 H372" marker-end="url(#b0207h1)"/><text class="s m" x="432" y="196" text-anchor="end">next</text>
<text class="s wa" x="104" y="190" text-anchor="end">lifts tiny</text><text class="s wa" x="104" y="206" text-anchor="end">grads</text>
<text class="s ok" x="104" y="350" text-anchor="end">never fp16</text>
</svg>
<figcaption>Only the forward and backward passes use fp16; the scale keeps small gradients from underflowing, and the update stays in fp32.</figcaption>
</figure>

Choice between **float16** and **bfloat16** is tradeoff between precision and range. Float16 gives 5 exponent bits and 10 mantissa bits — decent precision, but narrow range that requires loss scaling. Bfloat16 gives 8 exponent bits (same as float32!) but only 7 mantissa bits — coarser precision, but same range as float32. In practice, bfloat16 almost never overflows or underflows, which means you can often skip loss scaling entirely. This is why Google designed it for TPUs, and why NVIDIA's A100 and H100 both support it natively. If hardware supports bfloat16, use it. Less fussy option.

There is also **FP8**, which emerged in 2023-2024 on NVIDIA's Hopper architecture (H100). It comes in two flavors: E4M3 (4 exponent, 3 mantissa bits) for forward passes and E5M2 (5 exponent, 2 mantissa bits) for backward passes. H100's Tensor Cores operate natively on FP8, offering up to 4x throughput over float16. Safe-use intuition for FP8 is still developing, but trajectory is clear — each hardware generation pushes viable precision lower.

Practical impact of mixed precision is enormous: it roughly halves memory usage (which means you can double batch size or fit larger model), and runs 1.5-3x faster on Tensor Core-enabled hardware. In 2024, there is no good reason to train in full float32 unless you are actively debugging numerical issue. Mixed precision is not optimization. It is default.

#### Danger

Never reduce precision for weight update itself. Accumulating tiny gradient updates into float16 weights destroys training through rounding errors — updates are smaller than float16's epsilon relative to weights, so they vanish. Pattern is sacred: forward in fp16, backward in fp16, accumulate and update in fp32. Always keep float32 master copy of your weights.

## Recall

1. Why does `0.1 + 0.2 == 0.3` return False?
2. What is catastrophic cancellation, and how does Welford's algorithm help?
3. How does the log-sum-exp trick avoid overflow and log(0)?
4. Why does mixed-precision training keep a float32 master copy of the weights?
5. Why can bfloat16 often skip loss scaling while float16 needs it?

<details><summary>Answers</summary>

1. 0.1 has no exact representation in binary, like 1/3 in decimal. The computer stores the closest binary fraction, so a tiny error appears.
2. Subtracting two nearly equal numbers loses all significant digits. The textbook variance formula E[X²] − E[X]² can return zero or a negative number. Welford keeps a running mean and running sum of squared deviations, so it never subtracts two large numbers.
3. It factors out the maximum: log(Σ e^aᵢ) = max(a) + log(Σ e^(aᵢ − max(a))). The largest exponent becomes e⁰ = 1, so nothing overflows, and the sum is at least 1, so the log is never of zero.
4. Tiny updates are smaller than float16's epsilon relative to the weights, so they would vanish in float16. Forward and backward run in fp16, but the update is accumulated in fp32.
5. bfloat16 has 8 exponent bits, the same range as float32, so it almost never overflows or underflows. float16 has only 5 exponent bits and a narrow range.

</details>

## Related on BackpropBytes

- [Floating point and stability](../learn/26-floating-point-and-stability.html)
- [117 — The Number Line Has Holes](../topics/117-the-number-line-has-holes.html)
- [119 — Catastrophic cancellation; fixes: Kahan summation, Welford variance](../topics/119-catastrophic-cancellation-fixes-kahan-summation-welford-variance.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [054 — Solving Systems Without Inverting Matrices](../topics/054-solving-systems-without-inverting-matrices.html)
- [Lineage: training precision formats](../learn/27-lineage-training-precision-formats.html)
