# 178 — Regression losses

**Part:** 05 Deep Learning > Loss Functions — What You Optimize > Regression losses
**Status:** done
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Regression predicts a real number, and a regression loss turns the gap between prediction `ŷ` and target `y` into one number the optimizer can push down. This item covers the three classic choices: **mean squared error (MSE, L2)**, **mean absolute error (MAE, L1)** and **Huber loss** (a smooth L1 / L2 hybrid). The same model, data and optimizer trained with a different loss becomes a different model, because the loss decides which mistakes are worth fixing and what "best constant prediction" even means.

The starting point in this repo is the long read **Loss Functions** (`content/book/ch07/02-loss-functions.md`), which introduces all three with the three-house example. The primary source for Huber is Peter J. Huber, "Robust Estimation of a Location Parameter", *Annals of Mathematical Statistics* 35(1):73–101, 1964 (https://doi.org/10.1214/aoms/1177703732). The general background is Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* (2nd ed., 2009), ch. 2 and 7; Goodfellow, Bengio and Courville, *Deep Learning* (2016), ch. 5; and the Wikipedia articles on [mean squared error](https://en.wikipedia.org/wiki/Mean_squared_error), [mean absolute error](https://en.wikipedia.org/wiki/Mean_absolute_error), [Huber loss](https://en.wikipedia.org/wiki/Huber_loss) and [least absolute deviations](https://en.wikipedia.org/wiki/Least_absolute_deviations).

## The running example: three houses

Three predictions of house prices, in thousands of dollars (from the long read):

| House | true `y` | predicted `ŷ` | error `r = ŷ − y` |
|---|---:|---:|---:|
| A | 200 | 210 | +10 |
| B | 350 | 340 | −10 |
| C | 180 | 400 | +220 |

House C is either a real disaster or a corrupted label. How each loss treats it is the whole story.

```text
MSE  = (10² + 10² + 220²) / 3 = (100 + 100 + 48,400) / 3 = 16,200
MAE  = (|10| + |10| + |220|) / 3 = 240 / 3             = 80
Huber (δ = 15):
  A, B: |10| ≤ 15  → 0.5 × 10²                = 50 each
  C:    |220| > 15 → 15 × (220 − 0.5 × 15)     = 3,187.5
  mean = (50 + 50 + 3,187.5) / 3               = 1,095.83
```

```text
share of the total loss that comes from House C
  MSE:   48,400 / 48,600 = 99.6%
  MAE:      220 / 240   = 91.7%
  Huber:  3,187.5 / 3,287.5 = 97.0%
```

```text
error ratio:  220 / 10 = 22×
MSE penalty:  220² / 10² = 484×   ← the squaring amplifies it
```

The arithmetic is the point: under MSE one of three examples owns almost the whole gradient. It is also why the book's D2L chapter shows a single corrupted label (out of 20) pulling a least-squares slope from 2.00 to 22.88 while an absolute-error fit stays at 2.00 (https://d2l.ai/chapter_linear-regression/linear-regression.html).

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Share of the total loss that comes from House C: 99.6 percent under MSE, 97.0 percent under Huber with delta 15, and 91.7 percent under MAE. Houses A and B each have an error of 10, House C is off by 220.">
<text class="h" x="16" y="20">One outlier, three verdicts</text>
<text class="s mono m" x="16" y="42">errors: A +10 · B −10 · C +220</text>
<text x="16" y="86">MSE</text>
<rect class="bxa" x="86" y="66" width="1.4" height="30"/>
<rect class="bxw" x="87.4" y="66" width="338.6" height="30"/>
<text class="s" x="256" y="86" text-anchor="middle">C 99.6%</text>
<text class="s mono m" x="86" y="112">mean 16,200</text>
<text x="16" y="156">MAE</text>
<rect class="bxa" x="86" y="136" width="28.3" height="30"/>
<rect class="bxw" x="114.3" y="136" width="311.7" height="30"/>
<text class="s" x="270" y="156" text-anchor="middle">C 91.7%</text>
<text class="s mono m" x="86" y="182">mean 80</text>
<text x="16" y="226">Huber</text>
<rect class="bxa" x="86" y="206" width="10.3" height="30"/>
<rect class="bxw" x="96.3" y="206" width="329.7" height="30"/>
<text class="s" x="261" y="226" text-anchor="middle">C 97.0%</text>
<text class="s mono m" x="86" y="252">mean 1,095.8</text>
<text class="s m" x="440" y="42" text-anchor="end">thin = A + B</text>
</svg>
<figcaption>The outlier is 22 times the other errors, but it fills 99.6% of MSE; MAE and Huber keep it below the whole story.</figcaption>
</figure>

## Mean Squared Error — The Judge Who Hates Big Mistakes

```text
MSE = (1/n) Σ (ŷᵢ − yᵢ)²        ∂MSE/∂ŷᵢ = (2/n)(ŷᵢ − yᵢ)        ∂²MSE/∂ŷᵢ² = 2/n
```

The penalty is the square of the error, so its gradient grows linearly with the error and its curvature is constant. A 10× bigger miss gives a 100× bigger loss and a 10× bigger pull. That is exactly what you want when big errors are real mistakes: the model spends its capacity where it is most wrong, and near the optimum the quadratic bowl gives a gradient that shrinks to zero, so a fixed learning rate can settle.

**It is Gaussian maximum likelihood in disguise.** Assume `y = f(x) + ε` with `ε ~ N(0, σ²)`. The negative log-likelihood of one point is

```text
−log p(y | ŷ) = (y − ŷ)² / (2σ²) + log(σ√(2π))
```

which is minimized by minimizing the squared error (the `1/2` and `σ²` are constants with respect to the prediction). The long read derives the same result; D2L does it too (https://d2l.ai/chapter_linear-regression/linear-regression.html). So MSE says: "I believe the noise is symmetric, light-tailed and homoscedastic." When that is true, MSE is the efficient choice.

**What it targets:** the conditional **mean** `E[y | x]`. For a constant prediction `c`, minimizing `Σ(yᵢ − c)²` gives `c = ȳ`; minimizing `E[(Y − c)²]` gives `c = E[Y]`. The mean is the point that minimizes average squared distance.

**Where it hurts:**
- Outliers own the gradient. A single bad label can dominate the update (the 99.6% above; the 22.88 vs 2.00 slope in D2L).
- It assumes Gaussian noise. With heavy tails or label corruption, the model contorts to fit points it should ignore.
- The loss is in squared units, so its raw value is hard to interpret (RMSE fixes the units, not the sensitivity).
- Large errors produce large gradients, which can mean exploding updates in deep nets or RL. Gradient clipping is often needed on top of MSE.

## Mean Absolute Error — The Stoic Judge

```text
MAE = (1/n) Σ |ŷᵢ − yᵢ|        ∂MAE/∂ŷᵢ = (1/n) sign(ŷᵢ − yᵢ)        ∂²MAE/∂ŷᵢ² = 0 (a.e.)
```

Every error counts in proportion to its size: 220 is exactly 22 times worse than 10, never 484 times. The gradient has magnitude `1/n` everywhere it exists, independent of how far off you are, and it is undefined at zero (the subgradient is any value in `[−1/n, 1/n]`; implementations pick 0 or a sign).

**It is Laplace maximum likelihood.** With `ε ~ Laplace(0, b)`, `p(ε) = (1/2b) exp(−|ε|/b)`, so

```text
−log p(y | ŷ) = |y − ŷ| / b + log(2b)
```

which is minimized by minimizing absolute error. The Laplace has a sharp peak and heavy exponential tails, so it treats large errors as much less surprising than a Gaussian does. This is the MLE view of LAD (least absolute deviations) regression: "The LAD estimate also arises as the maximum likelihood estimate if the errors have a Laplace distribution" (https://en.wikipedia.org/wiki/Least_absolute_deviations).

**What it targets:** the conditional **median**. For a constant prediction, the median minimizes the sum of absolute deviations: "m is a median of X if and only if m is a minimizer of the mean absolute error" (https://en.wikipedia.org/wiki/Mean_absolute_error). The median barely moves when the largest points move, which is the whole robustness story.

**Where it hurts:**
- The kink at zero. It is not differentiable there, and the second derivative is zero almost everywhere, so second-order methods get little curvature information.
- Constant gradient magnitude. Far from the optimum and close to it, the pull is the same size, so a fixed learning rate overshoots the floor and oscillates; decay or an adaptive optimizer helps. "MAE ... provides a constant gradient magnitude. This can lead to slower convergence near the optimum" (https://xbe.at/machine-learning/choosing-appropriate-error-functions-in-machine-learning).
- LAD regression has no closed form in general (it is a linear program) and can have multiple minimizers: "the least absolute deviations line will always pass through at least two of the data points" and "if there is more than one solution, there are infinitely many solutions" (https://en.wikipedia.org/wiki/Least_absolute_deviations). Training a neural net with MAE can similarly wobble between equally good fits.
- It is scale-dependent: MAE of 80 on house prices in thousands is not comparable to MAE of 80 on a different target (https://en.wikipedia.org/wiki/Mean_absolute_error).

## Huber Loss — The Diplomat

```text
Huberδ(r) = 0.5 r²                     if |r| ≤ δ
            δ (|r| − 0.5 δ)           if |r| > δ

∂Huber/∂r = r        if |r| ≤ δ          →  clip(r, −δ, +δ)
            δ sign(r) if |r| > δ
∂²Huber/∂r² = 1 inside, 0 outside
```

It is quadratic near zero like MSE and linear far away like MAE, with equal values and slopes at `|r| = δ`. That makes it **C¹ everywhere** (the gradient is continuous) and convex, so the optimizer sees a smooth bowl in the region that matters and a bounded, constant pull in the tail. Huber introduced it in 1964 as a robust estimator of location (the template for what are now called M-estimators): it is the loss whose influence function is bounded but still linear in the middle.

**It is the negative log of a Gaussian-core, Laplace-tail density.** `exp(−Huber(r))` is Gaussian inside `|r| ≤ δ` and exponential outside. That distribution is exactly Huber's *least favourable distribution*: "a compound distribution with gaussian behaviour in the interval (−k, k) and double exponential tails" (https://search.r-project.org/CRAN/refmans/marg/html/Huber.html). In other words Huber is the MLE if you believe the noise is normal in the middle but can be much wilder than normal in the tails.

**Choosing δ.** δ is a threshold in the *units of the target*, so it only makes sense next to a scale:
- Standardize targets to unit variance (or divide residuals by a robust scale estimate) and `δ = 1` is a sensible default. PyTorch's `nn.HuberLoss(delta=1.0)` is exactly this, and at `delta=1` it equals `nn.SmoothL1Loss(beta=1)` (https://docs.pytorch.org/docs/2.16/generated/torch.nn.HuberLoss.html).
- For 95% asymptotic efficiency under Gaussian noise, the classical tuning constant is `δ = 1.345 σ`: "for the Huber ψ function we get a tuning constant of c = 1.345" (ETH Zurich robust statistics notes, https://ethz.ch/content/dam/ethz/special-interest/math/statistics/sfs/Education/Advanced_Studies/course-material-1921/Robust/robstat20E.pdf). Estimate σ robustly with `1.4826 × MAD` if outliers are the reason you are using Huber.
- Limits: `δ → ∞` gives MSE (up to the 0.5 factor), `δ → 0` gives MAE (up to the δ factor). Too small and you paid for a hyperparameter to get MAE; too large and you get MSE.
- Tune it on validation data against the metric you actually care about, not against the training loss.

**Where it is used.** Fast R-CNN's bounding-box regression uses smooth L1 with the breakpoint at 1: `smoothL1(x) = 0.5x² if |x| < 1, |x| − 0.5 otherwise` (Girshick, Fast R-CNN, ICCV 2015, https://arxiv.org/abs/1504.08083). DQN uses the Huber loss (clipped TD error between −1 and 1) because TD targets are noisy and a single bad target should not dominate an update (Mnih et al., Nature 2015, https://doi.org/10.1038/nature14236). Robust regression and M-estimation are the statistical home (Huber 1964).

**Where it hurts:**
- You must choose δ, and it depends on scale.
- In the linear region it behaves like MAE: gradient magnitude is capped, so a huge error gets no more pull than a `δ` error. For a genuinely bad outlier that is the point; for a real extreme value you have chosen to under-weight it.
- It is not invariant to target scaling: same data, different units, different effective δ.
- PyTorch's Huber and SmoothL1 differ by a factor of δ in general (they agree at 1), so do not mix them up when comparing loss values.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Loss against error for MSE, MAE and Huber with delta 1. MSE is a steep parabola, MAE a V, Huber a parabola near zero that becomes straight lines outside delta.">
<text class="h" x="16" y="20">Same error, three penalties</text>
<line class="gr" x1="50" y1="190" x2="430" y2="190"/>
<line class="gr" x1="50" y1="190" x2="50" y2="30"/>
<text class="s m" x="88" y="208" text-anchor="middle">−2</text>
<text class="s m" x="164" y="208" text-anchor="middle">−1</text>
<text class="s m" x="240" y="208" text-anchor="middle">0</text>
<text class="s m" x="316" y="208" text-anchor="middle">1</text>
<text class="s m" x="392" y="208" text-anchor="middle">2</text>
<text class="s m" x="34" y="36" text-anchor="middle">loss</text>
<text class="s m" x="430" y="232" text-anchor="end">error r = ŷ − y</text>
<path class="lw" d="M50.0,30.0 L52.4,34.0 L54.8,37.9 L57.1,41.8 L59.5,45.6 L61.9,49.4 L64.2,53.1 L66.6,56.8 L69.0,60.4 L71.4,64.0 L73.8,67.5 L76.1,71.0 L78.5,74.4 L80.9,77.8 L83.2,81.1 L85.6,84.4 L88.0,87.6 L90.4,90.8 L92.8,93.9 L95.1,97.0 L97.5,100.0 L99.9,103.0 L102.2,105.9 L104.6,108.8 L107.0,111.6 L109.4,114.4 L111.8,117.1 L114.1,119.8 L116.5,122.4 L118.9,125.0 L121.2,127.5 L123.6,130.0 L126.0,132.4 L128.4,134.8 L130.8,137.1 L133.1,139.4 L135.5,141.6 L137.9,143.8 L140.2,145.9 L142.6,148.0 L145.0,150.0 L147.4,152.0 L149.8,153.9 L152.1,155.8 L154.5,157.6 L156.9,159.4 L159.2,161.1 L161.6,162.8 L164.0,164.4 L166.4,166.0 L168.8,167.5 L171.1,169.0 L173.5,170.4 L175.9,171.8 L178.2,173.1 L180.6,174.4 L183.0,175.6 L185.4,176.8 L187.8,177.9 L190.1,179.0 L192.5,180.0 L194.9,181.0 L197.2,181.9 L199.6,182.8 L202.0,183.6 L204.4,184.4 L206.8,185.1 L209.1,185.8 L211.5,186.4 L213.9,187.0 L216.2,187.5 L218.6,188.0 L221.0,188.4 L223.4,188.8 L225.8,189.1 L228.1,189.4 L230.5,189.6 L232.9,189.8 L235.2,189.9 L237.6,190.0 L240.0,190.0 L242.4,190.0 L244.7,189.9 L247.1,189.8 L249.5,189.6 L251.9,189.4 L254.2,189.1 L256.6,188.8 L259.0,188.4 L261.4,188.0 L263.8,187.5 L266.1,187.0 L268.5,186.4 L270.9,185.8 L273.2,185.1 L275.6,184.4 L278.0,183.6 L280.4,182.8 L282.8,181.9 L285.1,181.0 L287.5,180.0 L289.9,179.0 L292.2,177.9 L294.6,176.8 L297.0,175.6 L299.4,174.4 L301.8,173.1 L304.1,171.8 L306.5,170.4 L308.9,169.0 L311.2,167.5 L313.6,166.0 L316.0,164.4 L318.4,162.8 L320.8,161.1 L323.1,159.4 L325.5,157.6 L327.9,155.8 L330.2,153.9 L332.6,152.0 L335.0,150.0 L337.4,148.0 L339.8,145.9 L342.1,143.8 L344.5,141.6 L346.9,139.4 L349.2,137.1 L351.6,134.8 L354.0,132.4 L356.4,130.0 L358.8,127.5 L361.1,125.0 L363.5,122.4 L365.9,119.8 L368.2,117.1 L370.6,114.4 L373.0,111.6 L375.4,108.8 L377.8,105.9 L380.1,103.0 L382.5,100.0 L384.9,97.0 L387.2,93.9 L389.6,90.8 L392.0,87.6 L394.4,84.4 L396.8,81.1 L399.1,77.8 L401.5,74.4 L403.9,71.0 L406.2,67.5 L408.6,64.0 L411.0,60.4 L413.4,56.8 L415.8,53.1 L418.1,49.4 L420.5,45.6 L422.9,41.8 L425.2,37.9 L427.6,34.0 L430.0,30.0"/>
<path class="la" d="M50.0,126.0 L52.4,126.8 L54.8,127.6 L57.1,128.4 L59.5,129.2 L61.9,130.0 L64.2,130.8 L66.6,131.6 L69.0,132.4 L71.4,133.2 L73.8,134.0 L76.1,134.8 L78.5,135.6 L80.9,136.4 L83.2,137.2 L85.6,138.0 L88.0,138.8 L90.4,139.6 L92.8,140.4 L95.1,141.2 L97.5,142.0 L99.9,142.8 L102.2,143.6 L104.6,144.4 L107.0,145.2 L109.4,146.0 L111.8,146.8 L114.1,147.6 L116.5,148.4 L118.9,149.2 L121.2,150.0 L123.6,150.8 L126.0,151.6 L128.4,152.4 L130.8,153.2 L133.1,154.0 L135.5,154.8 L137.9,155.6 L140.2,156.4 L142.6,157.2 L145.0,158.0 L147.4,158.8 L149.8,159.6 L152.1,160.4 L154.5,161.2 L156.9,162.0 L159.2,162.8 L161.6,163.6 L164.0,164.4 L166.4,165.2 L168.8,166.0 L171.1,166.8 L173.5,167.6 L175.9,168.4 L178.2,169.2 L180.6,170.0 L183.0,170.8 L185.4,171.6 L187.8,172.4 L190.1,173.2 L192.5,174.0 L194.9,174.8 L197.2,175.6 L199.6,176.4 L202.0,177.2 L204.4,178.0 L206.8,178.8 L209.1,179.6 L211.5,180.4 L213.9,181.2 L216.2,182.0 L218.6,182.8 L221.0,183.6 L223.4,184.4 L225.8,185.2 L228.1,186.0 L230.5,186.8 L232.9,187.6 L235.2,188.4 L237.6,189.2 L240.0,190.0 L242.4,189.2 L244.7,188.4 L247.1,187.6 L249.5,186.8 L251.9,186.0 L254.2,185.2 L256.6,184.4 L259.0,183.6 L261.4,182.8 L263.8,182.0 L266.1,181.2 L268.5,180.4 L270.9,179.6 L273.2,178.8 L275.6,178.0 L278.0,177.2 L280.4,176.4 L282.8,175.6 L285.1,174.8 L287.5,174.0 L289.9,173.2 L292.2,172.4 L294.6,171.6 L297.0,170.8 L299.4,170.0 L301.8,169.2 L304.1,168.4 L306.5,167.6 L308.9,166.8 L311.2,166.0 L313.6,165.2 L316.0,164.4 L318.4,163.6 L320.8,162.8 L323.1,162.0 L325.5,161.2 L327.9,160.4 L330.2,159.6 L332.6,158.8 L335.0,158.0 L337.4,157.2 L339.8,156.4 L342.1,155.6 L344.5,154.8 L346.9,154.0 L349.2,153.2 L351.6,152.4 L354.0,151.6 L356.4,150.8 L358.8,150.0 L361.1,149.2 L363.5,148.4 L365.9,147.6 L368.2,146.8 L370.6,146.0 L373.0,145.2 L375.4,144.4 L377.8,143.6 L380.1,142.8 L382.5,142.0 L384.9,141.2 L387.2,140.4 L389.6,139.6 L392.0,138.8 L394.4,138.0 L396.8,137.2 L399.1,136.4 L401.5,135.6 L403.9,134.8 L406.2,134.0 L408.6,133.2 L411.0,132.4 L413.4,131.6 L415.8,130.8 L418.1,130.0 L420.5,129.2 L422.9,128.4 L425.2,127.6 L427.6,126.8 L430.0,126.0"/>
<path class="lo" d="M50.0,138.8 L52.4,139.6 L54.8,140.4 L57.1,141.2 L59.5,142.0 L61.9,142.8 L64.2,143.6 L66.6,144.4 L69.0,145.2 L71.4,146.0 L73.8,146.8 L76.1,147.6 L78.5,148.4 L80.9,149.2 L83.2,150.0 L85.6,150.8 L88.0,151.6 L90.4,152.4 L92.8,153.2 L95.1,154.0 L97.5,154.8 L99.9,155.6 L102.2,156.4 L104.6,157.2 L107.0,158.0 L109.4,158.8 L111.8,159.6 L114.1,160.4 L116.5,161.2 L118.9,162.0 L121.2,162.8 L123.6,163.6 L126.0,164.4 L128.4,165.2 L130.8,166.0 L133.1,166.8 L135.5,167.6 L137.9,168.4 L140.2,169.2 L142.6,170.0 L145.0,170.8 L147.4,171.6 L149.8,172.4 L152.1,173.2 L154.5,174.0 L156.9,174.8 L159.2,175.6 L161.6,176.4 L164.0,177.2 L166.4,178.0 L168.8,178.8 L171.1,179.5 L173.5,180.2 L175.9,180.9 L178.2,181.6 L180.6,182.2 L183.0,182.8 L185.4,183.4 L187.8,183.9 L190.1,184.5 L192.5,185.0 L194.9,185.5 L197.2,185.9 L199.6,186.4 L202.0,186.8 L204.4,187.2 L206.8,187.6 L209.1,187.9 L211.5,188.2 L213.9,188.5 L216.2,188.8 L218.6,189.0 L221.0,189.2 L223.4,189.4 L225.8,189.6 L228.1,189.7 L230.5,189.8 L232.9,189.9 L235.2,189.9 L237.6,190.0 L240.0,190.0 L242.4,190.0 L244.7,189.9 L247.1,189.9 L249.5,189.8 L251.9,189.7 L254.2,189.6 L256.6,189.4 L259.0,189.2 L261.4,189.0 L263.8,188.8 L266.1,188.5 L268.5,188.2 L270.9,187.9 L273.2,187.6 L275.6,187.2 L278.0,186.8 L280.4,186.4 L282.8,185.9 L285.1,185.5 L287.5,185.0 L289.9,184.5 L292.2,183.9 L294.6,183.4 L297.0,182.8 L299.4,182.2 L301.8,181.6 L304.1,180.9 L306.5,180.2 L308.9,179.5 L311.2,178.8 L313.6,178.0 L316.0,177.2 L318.4,176.4 L320.8,175.6 L323.1,174.8 L325.5,174.0 L327.9,173.2 L330.2,172.4 L332.6,171.6 L335.0,170.8 L337.4,170.0 L339.8,169.2 L342.1,168.4 L344.5,167.6 L346.9,166.8 L349.2,166.0 L351.6,165.2 L354.0,164.4 L356.4,163.6 L358.8,162.8 L361.1,162.0 L363.5,161.2 L365.9,160.4 L368.2,159.6 L370.6,158.8 L373.0,158.0 L375.4,157.2 L377.8,156.4 L380.1,155.6 L382.5,154.8 L384.9,154.0 L387.2,153.2 L389.6,152.4 L392.0,151.6 L394.4,150.8 L396.8,150.0 L399.1,149.2 L401.5,148.4 L403.9,147.6 L406.2,146.8 L408.6,146.0 L411.0,145.2 L413.4,144.4 L415.8,143.6 L418.1,142.8 L420.5,142.0 L422.9,141.2 L425.2,140.4 L427.6,139.6 L430.0,138.8"/>
<text class="s wa" x="50" y="232">MSE</text>
<text class="s ac" x="102" y="232">MAE</text>
<text class="s ok" x="154" y="232">Huber δ=1</text>
</svg>
<figcaption>MSE grows with the square of the error, MAE linearly, and Huber quadratically only within δ then linearly.</figcaption>
</figure>

## Loss is a noise model

All three are negative log-likelihoods. That is the cleanest way to remember their personalities:

| Loss | Assumed noise | Best constant prediction | Gradient w.r.t. `ŷ` | Influence of a huge error |
|---|---|---|---|---|
| MSE | Gaussian `N(0, σ²)` | mean | `2(ŷ − y)/n` | unbounded, grows with error |
| MAE | Laplace `(0, b)` | median | `sign(ŷ − y)/n` | bounded, constant |
| Huber | Gaussian core, Laplace tails | compromise (mean-like near 0, median-like far) | `clip(ŷ − y, ±δ)/n` | bounded, grows then flat |

The scikit-learn user guide makes the same point in decision-theory language: squared error is a strictly consistent scoring function for the mean, absolute error for the median, and pinball loss for a quantile (https://scikit-learn.org/stable/modules/model_evaluation.html). Consistency means the loss's minimizer is the target functional you think you are predicting. Choose the loss whose target you actually want.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Error densities scaled to the same peak. Gaussian is a smooth bell, Laplace has a sharp peak and straight exponential tails, Huber is Gaussian in the middle and exponential in the tails.">
<text class="h" x="16" y="20">The noise each loss believes in</text>
<line class="gr" x1="40" y1="190" x2="440" y2="190"/>
<line class="gr" x1="240" y1="190" x2="240" y2="40"/>
<text class="s m" x="90" y="208" text-anchor="middle">−3</text>
<text class="s m" x="240" y="208" text-anchor="middle">0</text>
<text class="s m" x="390" y="208" text-anchor="middle">3</text>
<path class="ln dash" d="M40.0,189.9 L42.5,189.9 L45.0,189.9 L47.5,189.9 L50.0,189.9 L52.5,189.9 L55.0,189.8 L57.5,189.8 L60.0,189.8 L62.5,189.7 L65.0,189.7 L67.5,189.6 L70.0,189.5 L72.5,189.5 L75.0,189.4 L77.5,189.2 L80.0,189.1 L82.5,188.9 L85.0,188.8 L87.5,188.6 L90.0,188.3 L92.5,188.1 L95.0,187.8 L97.5,187.4 L100.0,187.0 L102.5,186.6 L105.0,186.1 L107.5,185.5 L110.0,184.9 L112.5,184.2 L115.0,183.4 L117.5,182.5 L120.0,181.6 L122.5,180.5 L125.0,179.3 L127.5,178.1 L130.0,176.7 L132.5,175.1 L135.0,173.5 L137.5,171.7 L140.0,169.7 L142.5,167.6 L145.0,165.3 L147.5,162.9 L150.0,160.3 L152.5,157.6 L155.0,154.6 L157.5,151.5 L160.0,148.3 L162.5,144.9 L165.0,141.3 L167.5,137.6 L170.0,133.7 L172.5,129.7 L175.0,125.6 L177.5,121.3 L180.0,117.0 L182.5,112.6 L185.0,108.1 L187.5,103.6 L190.0,99.0 L192.5,94.5 L195.0,90.0 L197.5,85.5 L200.0,81.1 L202.5,76.8 L205.0,72.6 L207.5,68.6 L210.0,64.7 L212.5,61.1 L215.0,57.6 L217.5,54.4 L220.0,51.5 L222.5,48.9 L225.0,46.6 L227.5,44.6 L230.0,43.0 L232.5,41.7 L235.0,40.7 L237.5,40.2 L240.0,40.0 L242.5,40.2 L245.0,40.7 L247.5,41.7 L250.0,43.0 L252.5,44.6 L255.0,46.6 L257.5,48.9 L260.0,51.5 L262.5,54.4 L265.0,57.6 L267.5,61.1 L270.0,64.7 L272.5,68.6 L275.0,72.6 L277.5,76.8 L280.0,81.1 L282.5,85.5 L285.0,90.0 L287.5,94.5 L290.0,99.0 L292.5,103.6 L295.0,108.1 L297.5,112.6 L300.0,117.0 L302.5,121.3 L305.0,125.6 L307.5,129.7 L310.0,133.7 L312.5,137.6 L315.0,141.3 L317.5,144.9 L320.0,148.3 L322.5,151.5 L325.0,154.6 L327.5,157.6 L330.0,160.3 L332.5,162.9 L335.0,165.3 L337.5,167.6 L340.0,169.7 L342.5,171.7 L345.0,173.5 L347.5,175.1 L350.0,176.7 L352.5,178.1 L355.0,179.3 L357.5,180.5 L360.0,181.6 L362.5,182.5 L365.0,183.4 L367.5,184.2 L370.0,184.9 L372.5,185.5 L375.0,186.1 L377.5,186.6 L380.0,187.0 L382.5,187.4 L385.0,187.8 L387.5,188.1 L390.0,188.3 L392.5,188.6 L395.0,188.8 L397.5,188.9 L400.0,189.1 L402.5,189.2 L405.0,189.4 L407.5,189.5 L410.0,189.5 L412.5,189.6 L415.0,189.7 L417.5,189.7 L420.0,189.8 L422.5,189.8 L425.0,189.8 L427.5,189.9 L430.0,189.9 L432.5,189.9 L435.0,189.9 L437.5,189.9 L440.0,189.9"/>
<path class="la" d="M40.0,187.3 L42.5,187.1 L45.0,187.0 L47.5,186.8 L50.0,186.6 L52.5,186.5 L55.0,186.3 L57.5,186.1 L60.0,185.9 L62.5,185.7 L65.0,185.5 L67.5,185.2 L70.0,185.0 L72.5,184.7 L75.0,184.5 L77.5,184.2 L80.0,183.9 L82.5,183.6 L85.0,183.2 L87.5,182.9 L90.0,182.5 L92.5,182.1 L95.0,181.7 L97.5,181.3 L100.0,180.9 L102.5,180.4 L105.0,179.9 L107.5,179.4 L110.0,178.9 L112.5,178.3 L115.0,177.7 L117.5,177.1 L120.0,176.4 L122.5,175.7 L125.0,175.0 L127.5,174.2 L130.0,173.4 L132.5,172.5 L135.0,171.6 L137.5,170.7 L140.0,169.7 L142.5,168.7 L145.0,167.6 L147.5,166.4 L150.0,165.2 L152.5,163.9 L155.0,162.6 L157.5,161.2 L160.0,159.7 L162.5,158.2 L165.0,156.5 L167.5,154.8 L170.0,153.0 L172.5,151.1 L175.0,149.1 L177.5,147.0 L180.0,144.8 L182.5,142.5 L185.0,140.1 L187.5,137.5 L190.0,134.8 L192.5,132.0 L195.0,129.0 L197.5,125.9 L200.0,122.6 L202.5,119.1 L205.0,115.5 L207.5,111.7 L210.0,107.7 L212.5,103.5 L215.0,99.0 L217.5,94.4 L220.0,89.5 L222.5,84.3 L225.0,78.9 L227.5,73.2 L230.0,67.2 L232.5,60.9 L235.0,54.3 L237.5,47.3 L240.0,40.0 L242.5,47.3 L245.0,54.3 L247.5,60.9 L250.0,67.2 L252.5,73.2 L255.0,78.9 L257.5,84.3 L260.0,89.5 L262.5,94.4 L265.0,99.0 L267.5,103.5 L270.0,107.7 L272.5,111.7 L275.0,115.5 L277.5,119.1 L280.0,122.6 L282.5,125.9 L285.0,129.0 L287.5,132.0 L290.0,134.8 L292.5,137.5 L295.0,140.1 L297.5,142.5 L300.0,144.8 L302.5,147.0 L305.0,149.1 L307.5,151.1 L310.0,153.0 L312.5,154.8 L315.0,156.5 L317.5,158.2 L320.0,159.7 L322.5,161.2 L325.0,162.6 L327.5,163.9 L330.0,165.2 L332.5,166.4 L335.0,167.6 L337.5,168.7 L340.0,169.7 L342.5,170.7 L345.0,171.6 L347.5,172.5 L350.0,173.4 L352.5,174.2 L355.0,175.0 L357.5,175.7 L360.0,176.4 L362.5,177.1 L365.0,177.7 L367.5,178.3 L370.0,178.9 L372.5,179.4 L375.0,179.9 L377.5,180.4 L380.0,180.9 L382.5,181.3 L385.0,181.7 L387.5,182.1 L390.0,182.5 L392.5,182.9 L395.0,183.2 L397.5,183.6 L400.0,183.9 L402.5,184.2 L405.0,184.5 L407.5,184.7 L410.0,185.0 L412.5,185.2 L415.0,185.5 L417.5,185.7 L420.0,185.9 L422.5,186.1 L425.0,186.3 L427.5,186.5 L430.0,186.6 L432.5,186.8 L435.0,187.0 L437.5,187.1 L440.0,187.3"/>
<path class="lo" d="M40.0,185.5 L41.0,185.4 L42.0,185.3 L43.0,185.2 L44.0,185.1 L45.0,185.0 L46.0,184.9 L47.0,184.8 L48.0,184.7 L49.0,184.6 L50.0,184.5 L51.0,184.4 L52.0,184.2 L53.0,184.1 L54.0,184.0 L55.0,183.9 L56.0,183.8 L57.0,183.6 L58.0,183.5 L59.0,183.4 L60.0,183.2 L61.0,183.1 L62.0,183.0 L63.0,182.8 L64.0,182.7 L65.0,182.5 L66.0,182.4 L67.0,182.2 L68.0,182.1 L69.0,181.9 L70.0,181.7 L71.0,181.6 L72.0,181.4 L73.0,181.2 L74.0,181.1 L75.0,180.9 L76.0,180.7 L77.0,180.5 L78.0,180.3 L79.0,180.1 L80.0,179.9 L81.0,179.7 L82.0,179.5 L83.0,179.3 L84.0,179.1 L85.0,178.9 L86.0,178.6 L87.0,178.4 L88.0,178.2 L89.0,177.9 L90.0,177.7 L91.0,177.4 L92.0,177.2 L93.0,176.9 L94.0,176.7 L95.0,176.4 L96.0,176.1 L97.0,175.8 L98.0,175.6 L99.0,175.3 L100.0,175.0 L101.0,174.7 L102.0,174.3 L103.0,174.0 L104.0,173.7 L105.0,173.4 L106.0,173.0 L107.0,172.7 L108.0,172.4 L109.0,172.0 L110.0,171.6 L111.0,171.3 L112.0,170.9 L113.0,170.5 L114.0,170.1 L115.0,169.7 L116.0,169.3 L117.0,168.9 L118.0,168.4 L119.0,168.0 L120.0,167.6 L121.0,167.1 L122.0,166.6 L123.0,166.2 L124.0,165.7 L125.0,165.2 L126.0,164.7 L127.0,164.2 L128.0,163.7 L129.0,163.1 L130.0,162.6 L131.0,162.0 L132.0,161.5 L133.0,160.9 L134.0,160.3 L135.0,159.7 L136.0,159.1 L137.0,158.5 L138.0,157.8 L139.0,157.2 L140.0,156.5 L141.0,155.9 L142.0,155.2 L143.0,154.5 L144.0,153.7 L145.0,153.0 L146.0,152.3 L147.0,151.5 L148.0,150.7 L149.0,149.9 L150.0,149.1 L151.0,148.3 L152.0,147.5 L153.0,146.6 L154.0,145.7 L155.0,144.8 L156.0,143.9 L157.0,143.0 L158.0,142.0 L159.0,141.1 L160.0,140.1 L161.0,139.1 L162.0,138.0 L163.0,137.0 L164.0,135.9 L165.0,134.8 L166.0,133.7 L167.0,132.6 L168.0,131.4 L169.0,130.2 L170.0,129.0 L171.0,127.8 L172.0,126.5 L173.0,125.2 L174.0,123.9 L175.0,122.6 L176.0,121.2 L177.0,119.9 L178.0,118.4 L179.0,117.0 L180.0,115.5 L181.0,114.0 L182.0,112.5 L183.0,110.9 L184.0,109.3 L185.0,107.7 L186.0,106.0 L187.0,104.3 L188.0,102.6 L189.0,100.8 L190.0,99.0 L191.0,97.2 L192.0,95.4 L193.0,93.6 L194.0,91.8 L195.0,90.0 L196.0,88.2 L197.0,86.4 L198.0,84.6 L199.0,82.8 L200.0,81.1 L201.0,79.3 L202.0,77.6 L203.0,75.9 L204.0,74.2 L205.0,72.6 L206.0,71.0 L207.0,69.4 L208.0,67.8 L209.0,66.2 L210.0,64.7 L211.0,63.2 L212.0,61.8 L213.0,60.4 L214.0,59.0 L215.0,57.6 L216.0,56.3 L217.0,55.1 L218.0,53.8 L219.0,52.7 L220.0,51.5 L221.0,50.4 L222.0,49.4 L223.0,48.4 L224.0,47.5 L225.0,46.6 L226.0,45.8 L227.0,45.0 L228.0,44.3 L229.0,43.6 L230.0,43.0 L231.0,42.4 L232.0,41.9 L233.0,41.5 L234.0,41.1 L235.0,40.7 L236.0,40.5 L237.0,40.3 L238.0,40.1 L239.0,40.0 L240.0,40.0 L241.0,40.0 L242.0,40.1 L243.0,40.3 L244.0,40.5 L245.0,40.7 L246.0,41.1 L247.0,41.5 L248.0,41.9 L249.0,42.4 L250.0,43.0 L251.0,43.6 L252.0,44.3 L253.0,45.0 L254.0,45.8 L255.0,46.6 L256.0,47.5 L257.0,48.4 L258.0,49.4 L259.0,50.4 L260.0,51.5 L261.0,52.7 L262.0,53.8 L263.0,55.1 L264.0,56.3 L265.0,57.6 L266.0,59.0 L267.0,60.4 L268.0,61.8 L269.0,63.2 L270.0,64.7 L271.0,66.2 L272.0,67.8 L273.0,69.4 L274.0,71.0 L275.0,72.6 L276.0,74.2 L277.0,75.9 L278.0,77.6 L279.0,79.3 L280.0,81.1 L281.0,82.8 L282.0,84.6 L283.0,86.4 L284.0,88.2 L285.0,90.0 L286.0,91.8 L287.0,93.6 L288.0,95.4 L289.0,97.2 L290.0,99.0 L291.0,100.8 L292.0,102.6 L293.0,104.3 L294.0,106.0 L295.0,107.7 L296.0,109.3 L297.0,110.9 L298.0,112.5 L299.0,114.0 L300.0,115.5 L301.0,117.0 L302.0,118.4 L303.0,119.9 L304.0,121.2 L305.0,122.6 L306.0,123.9 L307.0,125.2 L308.0,126.5 L309.0,127.8 L310.0,129.0 L311.0,130.2 L312.0,131.4 L313.0,132.6 L314.0,133.7 L315.0,134.8 L316.0,135.9 L317.0,137.0 L318.0,138.0 L319.0,139.1 L320.0,140.1 L321.0,141.1 L322.0,142.0 L323.0,143.0 L324.0,143.9 L325.0,144.8 L326.0,145.7 L327.0,146.6 L328.0,147.5 L329.0,148.3 L330.0,149.1 L331.0,149.9 L332.0,150.7 L333.0,151.5 L334.0,152.3 L335.0,153.0 L336.0,153.7 L337.0,154.5 L338.0,155.2 L339.0,155.9 L340.0,156.5 L341.0,157.2 L342.0,157.8 L343.0,158.5 L344.0,159.1 L345.0,159.7 L346.0,160.3 L347.0,160.9 L348.0,161.5 L349.0,162.0 L350.0,162.6 L351.0,163.1 L352.0,163.7 L353.0,164.2 L354.0,164.7 L355.0,165.2 L356.0,165.7 L357.0,166.2 L358.0,166.6 L359.0,167.1 L360.0,167.6 L361.0,168.0 L362.0,168.4 L363.0,168.9 L364.0,169.3 L365.0,169.7 L366.0,170.1 L367.0,170.5 L368.0,170.9 L369.0,171.3 L370.0,171.6 L371.0,172.0 L372.0,172.4 L373.0,172.7 L374.0,173.0 L375.0,173.4 L376.0,173.7 L377.0,174.0 L378.0,174.3 L379.0,174.7 L380.0,175.0 L381.0,175.3 L382.0,175.6 L383.0,175.8 L384.0,176.1 L385.0,176.4 L386.0,176.7 L387.0,176.9 L388.0,177.2 L389.0,177.4 L390.0,177.7 L391.0,177.9 L392.0,178.2 L393.0,178.4 L394.0,178.6 L395.0,178.9 L396.0,179.1 L397.0,179.3 L398.0,179.5 L399.0,179.7 L400.0,179.9 L401.0,180.1 L402.0,180.3 L403.0,180.5 L404.0,180.7 L405.0,180.9 L406.0,181.1 L407.0,181.2 L408.0,181.4 L409.0,181.6 L410.0,181.7 L411.0,181.9 L412.0,182.1 L413.0,182.2 L414.0,182.4 L415.0,182.5 L416.0,182.7 L417.0,182.8 L418.0,183.0 L419.0,183.1 L420.0,183.2 L421.0,183.4 L422.0,183.5 L423.0,183.6 L424.0,183.8 L425.0,183.9 L426.0,184.0 L427.0,184.1 L428.0,184.2 L429.0,184.4 L430.0,184.5 L431.0,184.6 L432.0,184.7 L433.0,184.8 L434.0,184.9 L435.0,185.0 L436.0,185.1 L437.0,185.2 L438.0,185.3 L439.0,185.4 L440.0,185.5"/>
<text class="s m" x="48" y="44">Gaussian → MSE</text>
<text class="s ac" x="48" y="60">Laplace → MAE</text>
<text class="s ok" x="48" y="76">Huber → Huber loss</text>
<text class="s m" x="440" y="228" text-anchor="end">shapes scaled to the same peak</text>
</svg>
<figcaption>Heavy tails make big errors less surprising: Laplace tolerates them, the Huber density does so only beyond δ, Gaussian punishes them hardest.</figcaption>
</figure>

## What each loss targets

For a constant predictor the three losses disagree in a very concrete way. Take the five targets 1, 2, 3, 4, 20:

```text
mean   = 6     SSE at 6 = 250     (MSE's best)
median = 3     SSE at 3 = 295
median = 3     SAE at 3 = 21      (MAE's best)
mean   = 6     SAE at 6 = 28
```

The 20 drags the mean up; the median ignores it. That is the difference between fitting the average and fitting the typical value, and it is why MSE is the right loss when you want to predict an expectation (e.g. expected revenue) while MAE is right when you want a typical value (e.g. a delivery time).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Five data points 1, 2, 3, 4 and 20 on a number line. The median marker sits at 3 and the mean marker at 6, pulled right by the 20.">
<text class="h" x="16" y="20">One number per loss</text>
<line class="gr" x1="40" y1="120" x2="440" y2="120"/>
<text class="s m" x="40" y="142" text-anchor="middle">0</text>
<text class="s m" x="135" y="142" text-anchor="middle">5</text>
<text class="s m" x="231" y="142" text-anchor="middle">10</text>
<text class="s m" x="326" y="142" text-anchor="middle">15</text>
<text class="s m" x="421" y="142" text-anchor="middle">20</text>
<circle class="fa" cx="59" cy="120" r="5"/>
<circle class="fa" cx="78" cy="120" r="5"/>
<circle class="fa" cx="97" cy="120" r="5"/>
<circle class="fa" cx="116" cy="120" r="5"/>
<circle class="fa" cx="421" cy="120" r="5"/>
<path class="lo" d="M97,112 V64"/>
<path class="la" d="M154,112 V88"/>
<text class="s ok" x="97" y="54" text-anchor="middle">median 3</text>
<text class="s ok" x="97" y="38" text-anchor="middle">MAE's best</text>
<text class="s ac" x="154" y="82" text-anchor="middle">mean 6</text>
<text class="s ac" x="154" y="66" text-anchor="middle">MSE's best</text>
</svg>
<figcaption>The outlier pulls the mean to 6 but leaves the median at 3: squared error chases the average, absolute error the typical value.</figcaption>
</figure>

## Gradients: the personality shows up in the pull

```text
MSE:    dL/dŷ = 2(ŷ − y)      grows without bound
MAE:    dL/dŷ = sign(ŷ − y)   constant ±1
Huber:  dL/dŷ = clip(ŷ − y, −δ, δ)   grows, then capped at δ
```

- **MSE** is the only one whose pull vanishes near the optimum (linear in the error), which gives clean convergence but lets one outlier dominate.
- **MAE** has constant pull: robust, but it keeps charging at full speed near the floor, so it oscillates unless the learning rate decays.
- **Huber** is the compromise: linear pull inside δ (fine convergence), capped outside (bounded influence). The cap is *gradient clipping* built into the loss, which is why DQN and object detectors like it.

The second derivative tells the same story: MSE has constant curvature 2, MAE has zero curvature almost everywhere, Huber has curvature 1 inside δ and 0 outside. Curvature is what lets a method know it is near a minimum.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Gradient against error. MSE is a straight line with slope 2, MAE is a step at plus or minus 1, Huber follows the line inside plus or minus delta and then stays flat at plus or minus 1, matching MAE outside delta.">
<text class="h" x="16" y="20">How hard each loss pulls</text>
<line class="gr" x1="50" y1="110" x2="430" y2="110"/>
<line class="gr" x1="240" y1="190" x2="240" y2="30"/>
<line class="gr" x1="50" y1="190" x2="430" y2="190"/>
<text class="s m" x="88" y="208" text-anchor="middle">−2</text>
<text class="s m" x="164" y="208" text-anchor="middle">−1</text>
<text class="s m" x="240" y="208" text-anchor="middle">0</text>
<text class="s m" x="316" y="208" text-anchor="middle">1</text>
<text class="s m" x="392" y="208" text-anchor="middle">2</text>
<text class="s m" x="36" y="98" text-anchor="middle">+1</text>
<text class="s m" x="36" y="130" text-anchor="middle">−1</text>
<path class="lw" d="M50.0,190.0 L52.4,189.0 L54.8,188.0 L57.1,187.0 L59.5,186.0 L61.9,185.0 L64.2,184.0 L66.6,183.0 L69.0,182.0 L71.4,181.0 L73.8,180.0 L76.1,179.0 L78.5,178.0 L80.9,177.0 L83.2,176.0 L85.6,175.0 L88.0,174.0 L90.4,173.0 L92.8,172.0 L95.1,171.0 L97.5,170.0 L99.9,169.0 L102.2,168.0 L104.6,167.0 L107.0,166.0 L109.4,165.0 L111.8,164.0 L114.1,163.0 L116.5,162.0 L118.9,161.0 L121.2,160.0 L123.6,159.0 L126.0,158.0 L128.4,157.0 L130.8,156.0 L133.1,155.0 L135.5,154.0 L137.9,153.0 L140.2,152.0 L142.6,151.0 L145.0,150.0 L147.4,149.0 L149.8,148.0 L152.1,147.0 L154.5,146.0 L156.9,145.0 L159.2,144.0 L161.6,143.0 L164.0,142.0 L166.4,141.0 L168.8,140.0 L171.1,139.0 L173.5,138.0 L175.9,137.0 L178.2,136.0 L180.6,135.0 L183.0,134.0 L185.4,133.0 L187.8,132.0 L190.1,131.0 L192.5,130.0 L194.9,129.0 L197.2,128.0 L199.6,127.0 L202.0,126.0 L204.4,125.0 L206.8,124.0 L209.1,123.0 L211.5,122.0 L213.9,121.0 L216.2,120.0 L218.6,119.0 L221.0,118.0 L223.4,117.0 L225.8,116.0 L228.1,115.0 L230.5,114.0 L232.9,113.0 L235.2,112.0 L237.6,111.0 L240.0,110.0 L242.4,109.0 L244.7,108.0 L247.1,107.0 L249.5,106.0 L251.9,105.0 L254.2,104.0 L256.6,103.0 L259.0,102.0 L261.4,101.0 L263.8,100.0 L266.1,99.0 L268.5,98.0 L270.9,97.0 L273.2,96.0 L275.6,95.0 L278.0,94.0 L280.4,93.0 L282.8,92.0 L285.1,91.0 L287.5,90.0 L289.9,89.0 L292.2,88.0 L294.6,87.0 L297.0,86.0 L299.4,85.0 L301.8,84.0 L304.1,83.0 L306.5,82.0 L308.9,81.0 L311.2,80.0 L313.6,79.0 L316.0,78.0 L318.4,77.0 L320.8,76.0 L323.1,75.0 L325.5,74.0 L327.9,73.0 L330.2,72.0 L332.6,71.0 L335.0,70.0 L337.4,69.0 L339.8,68.0 L342.1,67.0 L344.5,66.0 L346.9,65.0 L349.2,64.0 L351.6,63.0 L354.0,62.0 L356.4,61.0 L358.8,60.0 L361.1,59.0 L363.5,58.0 L365.9,57.0 L368.2,56.0 L370.6,55.0 L373.0,54.0 L375.4,53.0 L377.8,52.0 L380.1,51.0 L382.5,50.0 L384.9,49.0 L387.2,48.0 L389.6,47.0 L392.0,46.0 L394.4,45.0 L396.8,44.0 L399.1,43.0 L401.5,42.0 L403.9,41.0 L406.2,40.0 L408.6,39.0 L411.0,38.0 L413.4,37.0 L415.8,36.0 L418.1,35.0 L420.5,34.0 L422.9,33.0 L425.2,32.0 L427.6,31.0 L430.0,30.0"/>
<path class="ln dash" d="M50.0,126.0 L52.4,126.0 L54.8,126.0 L57.1,126.0 L59.5,126.0 L61.9,126.0 L64.2,126.0 L66.6,126.0 L69.0,126.0 L71.4,126.0 L73.8,126.0 L76.1,126.0 L78.5,126.0 L80.9,126.0 L83.2,126.0 L85.6,126.0 L88.0,126.0 L90.4,126.0 L92.8,126.0 L95.1,126.0 L97.5,126.0 L99.9,126.0 L102.2,126.0 L104.6,126.0 L107.0,126.0 L109.4,126.0 L111.8,126.0 L114.1,126.0 L116.5,126.0 L118.9,126.0 L121.2,126.0 L123.6,126.0 L126.0,126.0 L128.4,126.0 L130.8,126.0 L133.1,126.0 L135.5,126.0 L137.9,126.0 L140.2,126.0 L142.6,126.0 L145.0,126.0 L147.4,126.0 L149.8,126.0 L152.1,126.0 L154.5,126.0 L156.9,126.0 L159.2,126.0 L161.6,126.0 L164.0,126.0 L166.4,126.0 L168.8,126.0 L171.1,126.0 L173.5,126.0 L175.9,126.0 L178.2,126.0 L180.6,126.0 L183.0,126.0 L185.4,126.0 L187.8,126.0 L190.1,126.0 L192.5,126.0 L194.9,126.0 L197.2,126.0 L199.6,126.0 L202.0,126.0 L204.4,126.0 L206.8,126.0 L209.1,126.0 L211.5,126.0 L213.9,126.0 L216.2,126.0 L218.6,126.0 L221.0,126.0 L223.4,126.0 L225.8,126.0 L228.1,126.0 L230.5,126.0 L232.9,126.0 L235.2,126.0 L237.6,126.0 L240.0,126.0 L242.4,94.0 L244.7,94.0 L247.1,94.0 L249.5,94.0 L251.9,94.0 L254.2,94.0 L256.6,94.0 L259.0,94.0 L261.4,94.0 L263.8,94.0 L266.1,94.0 L268.5,94.0 L270.9,94.0 L273.2,94.0 L275.6,94.0 L278.0,94.0 L280.4,94.0 L282.8,94.0 L285.1,94.0 L287.5,94.0 L289.9,94.0 L292.2,94.0 L294.6,94.0 L297.0,94.0 L299.4,94.0 L301.8,94.0 L304.1,94.0 L306.5,94.0 L308.9,94.0 L311.2,94.0 L313.6,94.0 L316.0,94.0 L318.4,94.0 L320.8,94.0 L323.1,94.0 L325.5,94.0 L327.9,94.0 L330.2,94.0 L332.6,94.0 L335.0,94.0 L337.4,94.0 L339.8,94.0 L342.1,94.0 L344.5,94.0 L346.9,94.0 L349.2,94.0 L351.6,94.0 L354.0,94.0 L356.4,94.0 L358.8,94.0 L361.1,94.0 L363.5,94.0 L365.9,94.0 L368.2,94.0 L370.6,94.0 L373.0,94.0 L375.4,94.0 L377.8,94.0 L380.1,94.0 L382.5,94.0 L384.9,94.0 L387.2,94.0 L389.6,94.0 L392.0,94.0 L394.4,94.0 L396.8,94.0 L399.1,94.0 L401.5,94.0 L403.9,94.0 L406.2,94.0 L408.6,94.0 L411.0,94.0 L413.4,94.0 L415.8,94.0 L418.1,94.0 L420.5,94.0 L422.9,94.0 L425.2,94.0 L427.6,94.0 L430.0,94.0"/>
<path class="lo" d="M50.0,126.0 L51.0,126.0 L51.9,126.0 L52.9,126.0 L53.8,126.0 L54.8,126.0 L55.7,126.0 L56.6,126.0 L57.6,126.0 L58.5,126.0 L59.5,126.0 L60.5,126.0 L61.4,126.0 L62.4,126.0 L63.3,126.0 L64.2,126.0 L65.2,126.0 L66.1,126.0 L67.1,126.0 L68.0,126.0 L69.0,126.0 L70.0,126.0 L70.9,126.0 L71.9,126.0 L72.8,126.0 L73.8,126.0 L74.7,126.0 L75.6,126.0 L76.6,126.0 L77.5,126.0 L78.5,126.0 L79.5,126.0 L80.4,126.0 L81.4,126.0 L82.3,126.0 L83.2,126.0 L84.2,126.0 L85.1,126.0 L86.1,126.0 L87.0,126.0 L88.0,126.0 L88.9,126.0 L89.9,126.0 L90.8,126.0 L91.8,126.0 L92.8,126.0 L93.7,126.0 L94.6,126.0 L95.6,126.0 L96.6,126.0 L97.5,126.0 L98.5,126.0 L99.4,126.0 L100.3,126.0 L101.3,126.0 L102.2,126.0 L103.2,126.0 L104.2,126.0 L105.1,126.0 L106.1,126.0 L107.0,126.0 L107.9,126.0 L108.9,126.0 L109.9,126.0 L110.8,126.0 L111.8,126.0 L112.7,126.0 L113.6,126.0 L114.6,126.0 L115.6,126.0 L116.5,126.0 L117.5,126.0 L118.4,126.0 L119.4,126.0 L120.3,126.0 L121.2,126.0 L122.2,126.0 L123.1,126.0 L124.1,126.0 L125.0,126.0 L126.0,126.0 L126.9,126.0 L127.9,126.0 L128.9,126.0 L129.8,126.0 L130.8,126.0 L131.7,126.0 L132.6,126.0 L133.6,126.0 L134.6,126.0 L135.5,126.0 L136.4,126.0 L137.4,126.0 L138.4,126.0 L139.3,126.0 L140.2,126.0 L141.2,126.0 L142.1,126.0 L143.1,126.0 L144.1,126.0 L145.0,126.0 L145.9,126.0 L146.9,126.0 L147.9,126.0 L148.8,126.0 L149.8,126.0 L150.7,126.0 L151.6,126.0 L152.6,126.0 L153.6,126.0 L154.5,126.0 L155.4,126.0 L156.4,126.0 L157.4,126.0 L158.3,126.0 L159.2,126.0 L160.2,126.0 L161.1,126.0 L162.1,126.0 L163.1,126.0 L164.0,126.0 L164.9,125.8 L165.9,125.6 L166.8,125.4 L167.8,125.2 L168.8,125.0 L169.7,124.8 L170.7,124.6 L171.6,124.4 L172.6,124.2 L173.5,124.0 L174.4,123.8 L175.4,123.6 L176.4,123.4 L177.3,123.2 L178.2,123.0 L179.2,122.8 L180.1,122.6 L181.1,122.4 L182.1,122.2 L183.0,122.0 L183.9,121.8 L184.9,121.6 L185.9,121.4 L186.8,121.2 L187.8,121.0 L188.7,120.8 L189.7,120.6 L190.6,120.4 L191.6,120.2 L192.5,120.0 L193.4,119.8 L194.4,119.6 L195.3,119.4 L196.3,119.2 L197.2,119.0 L198.2,118.8 L199.1,118.6 L200.1,118.4 L201.1,118.2 L202.0,118.0 L203.0,117.8 L203.9,117.6 L204.9,117.4 L205.8,117.2 L206.8,117.0 L207.7,116.8 L208.7,116.6 L209.6,116.4 L210.5,116.2 L211.5,116.0 L212.5,115.8 L213.4,115.6 L214.3,115.4 L215.3,115.2 L216.2,115.0 L217.2,114.8 L218.2,114.6 L219.1,114.4 L220.0,114.2 L221.0,114.0 L222.0,113.8 L222.9,113.6 L223.8,113.4 L224.8,113.2 L225.8,113.0 L226.7,112.8 L227.6,112.6 L228.6,112.4 L229.5,112.2 L230.5,112.0 L231.5,111.8 L232.4,111.6 L233.4,111.4 L234.3,111.2 L235.2,111.0 L236.2,110.8 L237.2,110.6 L238.1,110.4 L239.0,110.2 L240.0,110.0 L241.0,109.8 L241.9,109.6 L242.9,109.4 L243.8,109.2 L244.7,109.0 L245.7,108.8 L246.6,108.6 L247.6,108.4 L248.5,108.2 L249.5,108.0 L250.5,107.8 L251.4,107.6 L252.3,107.4 L253.3,107.2 L254.2,107.0 L255.2,106.8 L256.1,106.6 L257.1,106.4 L258.0,106.2 L259.0,106.0 L259.9,105.8 L260.9,105.6 L261.9,105.4 L262.8,105.2 L263.8,105.0 L264.7,104.8 L265.6,104.6 L266.6,104.4 L267.6,104.2 L268.5,104.0 L269.5,103.8 L270.4,103.6 L271.4,103.4 L272.3,103.2 L273.2,103.0 L274.2,102.8 L275.1,102.6 L276.1,102.4 L277.0,102.2 L278.0,102.0 L279.0,101.8 L279.9,101.6 L280.9,101.4 L281.8,101.2 L282.8,101.0 L283.7,100.8 L284.6,100.6 L285.6,100.4 L286.5,100.2 L287.5,100.0 L288.5,99.8 L289.4,99.6 L290.4,99.4 L291.3,99.2 L292.2,99.0 L293.2,98.8 L294.1,98.6 L295.1,98.4 L296.0,98.2 L297.0,98.0 L298.0,97.8 L298.9,97.6 L299.9,97.4 L300.8,97.2 L301.8,97.0 L302.7,96.8 L303.6,96.6 L304.6,96.4 L305.5,96.2 L306.5,96.0 L307.4,95.8 L308.4,95.6 L309.4,95.4 L310.3,95.2 L311.2,95.0 L312.2,94.8 L313.1,94.6 L314.1,94.4 L315.1,94.2 L316.0,94.0 L316.9,94.0 L317.9,94.0 L318.9,94.0 L319.8,94.0 L320.8,94.0 L321.7,94.0 L322.7,94.0 L323.6,94.0 L324.5,94.0 L325.5,94.0 L326.4,94.0 L327.4,94.0 L328.4,94.0 L329.3,94.0 L330.2,94.0 L331.2,94.0 L332.1,94.0 L333.1,94.0 L334.0,94.0 L335.0,94.0 L336.0,94.0 L336.9,94.0 L337.9,94.0 L338.8,94.0 L339.8,94.0 L340.7,94.0 L341.6,94.0 L342.6,94.0 L343.6,94.0 L344.5,94.0 L345.5,94.0 L346.4,94.0 L347.3,94.0 L348.3,94.0 L349.2,94.0 L350.2,94.0 L351.1,94.0 L352.1,94.0 L353.1,94.0 L354.0,94.0 L354.9,94.0 L355.9,94.0 L356.8,94.0 L357.8,94.0 L358.8,94.0 L359.7,94.0 L360.7,94.0 L361.6,94.0 L362.6,94.0 L363.5,94.0 L364.4,94.0 L365.4,94.0 L366.3,94.0 L367.3,94.0 L368.2,94.0 L369.2,94.0 L370.2,94.0 L371.1,94.0 L372.0,94.0 L373.0,94.0 L373.9,94.0 L374.9,94.0 L375.8,94.0 L376.8,94.0 L377.8,94.0 L378.7,94.0 L379.7,94.0 L380.6,94.0 L381.5,94.0 L382.5,94.0 L383.5,94.0 L384.4,94.0 L385.3,94.0 L386.3,94.0 L387.2,94.0 L388.2,94.0 L389.2,94.0 L390.1,94.0 L391.1,94.0 L392.0,94.0 L393.0,94.0 L393.9,94.0 L394.8,94.0 L395.8,94.0 L396.8,94.0 L397.7,94.0 L398.7,94.0 L399.6,94.0 L400.6,94.0 L401.5,94.0 L402.4,94.0 L403.4,94.0 L404.3,94.0 L405.3,94.0 L406.2,94.0 L407.2,94.0 L408.2,94.0 L409.1,94.0 L410.1,94.0 L411.0,94.0 L411.9,94.0 L412.9,94.0 L413.8,94.0 L414.8,94.0 L415.8,94.0 L416.7,94.0 L417.7,94.0 L418.6,94.0 L419.5,94.0 L420.5,94.0 L421.4,94.0 L422.4,94.0 L423.3,94.0 L424.3,94.0 L425.2,94.0 L426.2,94.0 L427.2,94.0 L428.1,94.0 L429.0,94.0 L430.0,94.0"/>
<text class="s wa" x="64" y="44">MSE: 2r</text>
<text class="s" x="64" y="60">MAE: ±1 (dashed)</text>
<text class="s ok" x="64" y="76">Huber: capped at ±δ</text>
</svg>
<figcaption>Outside δ the Huber gradient is exactly the MAE gradient: the dashed step and the green line coincide.</figcaption>
</figure>

## Variants worth knowing

- **Pseudo-Huber**: `δ²(√(1 + (r/δ)²) − 1)`. Smooth everywhere (no second-derivative jump at δ), behaves like `r²/2` near 0 and `δ|r| − δ²` far away. The gradient is `r / √(1 + (r/δ)²)`, bounded by δ. SciPy exposes it as `scipy.special.pseudo_huber` (https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.pseudo_huber.html).
- **Log-cosh**: `log(cosh r)`. Gradient `tanh r`, second derivative `sech² r`, twice differentiable everywhere; for large `|r|` it is `|r| − log 2`, so it is also L1-like in the tails but smoother than Huber (https://arxiv.org/abs/2208.04564).
- **Quantile / pinball loss**: `ρ_τ(r) = τ r if r ≥ 0 else (τ − 1) r`, with `τ ∈ (0,1)`. It targets the conditional τ-quantile; `τ = 0.5` is half the MAE. This is how you get prediction intervals instead of a point (scikit-learn: https://scikit-learn.org/stable/modules/model_evaluation.html).
- **Charbonnier / smooth L1 variants**: `√(r² + ε²)` style approximations used in vision when you want L1 behaviour with a finite gradient at 0.

## Code

PyTorch, the three losses side by side, plus the manual formulas so nothing is a black box:

```python
import torch
from torch import nn

pred, target = torch.randn(4, 1), torch.randn(4, 1)
mse = nn.MSELoss()(pred, target)                  # (r**2).mean()
mae = nn.L1Loss()(pred, target)                   # r.abs().mean()
hub = nn.HuberLoss(delta=1.0)(pred, target)       # SmoothL1Loss(beta=1)
r = pred - target
delta = 1.0
hub_manual = torch.where(r.abs() <= delta,
                         0.5 * r**2,
                         delta * (r.abs() - 0.5 * delta)).mean()
print(mse, mae, hub, hub_manual)
```

## Recall

1. Which loss is the maximum-likelihood estimator under Gaussian noise, and which under Laplace noise? What do they predict for a constant model?
2. Why does squaring make MSE so sensitive to one bad label? Give the ratio for errors 10 and 220.
3. What are the gradient and second derivative of Huber inside and outside δ? What does that buy you over MSE and MAE?
4. What happens to Huber as δ → ∞ and as δ → 0?
5. Why is MAE's constant gradient a problem near a minimum?

<details><summary>Answers</summary>

1. MSE is Gaussian MLE and targets the mean; MAE is Laplace MLE and targets the median.
2. The penalty is the square, so 220 vs 10 is 22× the error but 484× the loss. In the three-house example C is 99.6% of MSE.
3. Inside: gradient `r`, second derivative 1. Outside: gradient `δ sign(r)`, second derivative 0. It keeps MSE's fine convergence near zero while bounding the influence of outliers.
4. δ → ∞ is MSE (quadratic everywhere); δ → 0 is MAE (linear everywhere, scaled by δ).
5. The pull has the same size however close you are, so a fixed learning rate overshoots the minimum and oscillates; decay or an adaptive optimizer is needed.

</details>

## Key facts

- MSE = squared error = Gaussian MLE → conditional mean; MAE = absolute error = Laplace MLE → conditional median.
- Squaring turns a 22× error into a 484× penalty; in the three-house example the outlier is 99.6% of MSE, 97.0% of Huber(δ=15) and 91.7% of MAE.
- Gradients: MSE `2r`, MAE `sign(r)`, Huber `clip(r, ±δ)`. Huber's cap is gradient clipping built into the loss.
- Huber is quadratic within δ and linear outside; `δ=1` equals PyTorch `SmoothL1Loss(beta=1)`, and `δ=1.345σ` gives 95% efficiency under Gaussian noise.
- MAE is non-differentiable at 0 and has zero curvature; Huber is C¹ and convex; MSE is C∞ and strongly convex.
- Always set δ in the target's units (standardize first), and pick the loss whose target functional (mean, median, quantile) is what you want to report.

## What is still missing

- An empirical comparison on one real dataset (same MLP, three losses, report MSE/MAE/Huber on held-out data) is lab work, not done here.
- Robust scale estimates and the full M-estimator theory (influence function, breakdown point) are only sketched; the Huber 1964 paper and the ETH notes are the next read.
- The next topic (179) covers classification and probabilistic losses, where the same negative-log-likelihood logic continues with cross-entropy.

## Sources

- BackpropBytes long read, *Loss Functions*: `content/book/ch07/02-loss-functions.md`.
- Huber, P. J. (1964). Robust Estimation of a Location Parameter. *Ann. Math. Statist.* 35(1):73–101. https://doi.org/10.1214/aoms/1177703732
- Hastie, Tibshirani, Friedman (2009). *The Elements of Statistical Learning*, 2nd ed. https://hastie.su.domains/ElemStatLearn/
- Goodfellow, Bengio, Courville (2016). *Deep Learning*. https://www.deeplearningbook.org/
- Wikipedia: https://en.wikipedia.org/wiki/Mean_squared_error · https://en.wikipedia.org/wiki/Mean_absolute_error · https://en.wikipedia.org/wiki/Huber_loss · https://en.wikipedia.org/wiki/Least_absolute_deviations
- PyTorch HuberLoss: https://docs.pytorch.org/docs/2.16/generated/torch.nn.HuberLoss.html
- scikit-learn metrics guide: https://scikit-learn.org/stable/modules/model_evaluation.html
- Dive into Deep Learning, linear regression: https://d2l.ai/chapter_linear-regression/linear-regression.html
- ETH Zurich robust statistics notes: https://ethz.ch/content/dam/ethz/special-interest/math/statistics/sfs/Education/Advanced_Studies/course-material-1921/Robust/robstat20E.pdf
- Fast R-CNN (Girshick, ICCV 2015): https://arxiv.org/abs/1504.08083
- DQN (Mnih et al., Nature 2015): https://doi.org/10.1038/nature14236
- Log-cosh properties: https://arxiv.org/abs/2208.04564
