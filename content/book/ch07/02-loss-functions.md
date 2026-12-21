# Loss Functions

## Idea

Loss function turns "how wrong?" into one number, and optimizer only makes that number smaller. The loss you pick is a statement about your data's noise — change loss, change model.

## Picture

```mermaid
flowchart TD
    accTitle: Loss Functions
    accDescr: Flowchart: What is the task?; Regression; Classification; Embeddings and similarity; MSE: Gaussian noise, fits mean; Huber or MAE: Laplace noise, fits median; ...
  T["What is the task?"] --> R["Regression"]
  T --> C["Classification"]
  T --> E["Embeddings and similarity"]
  R -->|"clean data"| MSE["MSE: Gaussian noise, fits mean"]
  R -->|"outliers likely"| HUB["Huber or MAE: Laplace noise, fits median"]
  R -->|"need intervals"| Q["Quantile (pinball) loss"]
  C -->|"two classes"| BCE["BCE with logits"]
  C -->|"many classes"| CE["Cross-entropy with logits"]
  C -->|"flood of easy negatives"| FL["Focal loss"]
  E --> CON["Contrastive, triplet, InfoNCE"]
```

## The Confession

Used same loss function for everything way too long. Regression? MSE. Classification? Cross-entropy. No thought about why. Copied tutorial, loss went down, moved on. Like cooking with only salt — seasoning exists, spice rack missing.

Then came dataset with handful of corrupted labels — sensor readings entered in wrong units. Predictions went wild. Loss huge, model bent itself into knots to fit five garbage points out of ten thousand. Realization hit: loss function not detail. It defines what model tries to become. **Change loss, change model.** Here dive.

A **loss function** takes prediction and ground truth, outputs one number: how wrong? Optimizer has one job: make number smaller. Training loop. Hidden part: loss encodes philosophy of "wrong." Same architecture, same data, same optimizer. Train one with squared error, one with absolute error. Get different models. Not randomness. Different weighting of mistakes.

## The Landscape Metaphor

Picture loss function as landscape — mountains, valleys, ridges. Every parameter setting marks one location. Altitude at location = loss value. Training = optimizer hiking downhill toward lowest valley.

Key point: **loss function not only measures terrain. It creates terrain.** Swap MSE for MAE, geography changes. Smooth bowl becomes sharp creases. One deep valley may split into ridge with two paths. Same optimizer, different world. Choice of loss sculpts mountains.

Keep this landscape metaphor throughout. "Smooth gradients near optimum" means valley floor slopes gently, hiker takes small precise steps to exact bottom. "Constant regardless of error size" means terrain keeps same steepness everywhere, hiker charges full speed near floor too, overshoots, oscillates.

## A Tiny Prediction Problem

Need running example. Imagine tiniest house price predictor. Three houses, three predictions. Model looked at each house and guessed price:

```text
House A:  true price = $200k,  predicted = $210k,  error = +$10k
House B:  true price = $350k,  predicted = $340k,  error = -$10k
House C:  true price = $180k,  predicted = $400k,  error = +$220k
```

Houses A and B have reasonable errors — off by $10k in opposite directions. House C is disaster. Maybe model confused cottage with mansion, maybe label is wrong — someone entered $180k instead of $380k. Either way, $220k error sits there. How loss handles it decides what kind of model we get.

Every loss function below hits same three houses. Watch response to outlier in House C. Personality shows.

## Mean Squared Error — The Judge Who Hates Big Mistakes

MSE usually comes first. Square each error. Average results.

```text
MSE = (1/n) × Σ(yᵢ - ŷᵢ)²
```

Apply it to three houses.

```text
House A:  (10)²   =    100
House B:  (-10)²  =    100
House C:  (220)²  = 48,400

MSE = (100 + 100 + 48,400) / 3 = 16,200
```

Look at result. Houses A and B contribute 200 total. House C contributes 48,400. One sample out of three drives 99.6% of loss. If optimizer can reduce one error, it pours effort into House C, even if A and B get worse. Squaring causes this. Error 220 is not 22 times worse than error 10 — it is **484 times worse**. MSE shouts: fix biggest mistakes first.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Squared error drawn as area. Houses A and B have errors of 10, squares of area 100. House C has error 220, a square of area 48,400, which is 99.6 percent of the loss."><title>Squared error drawn as area. Houses A and B have errors of 10, squares of area 100. House C has error 220, a square of area 48,400, which is 99.6 percent of the loss.</title><desc>Squaring turns an error 22 times bigger into a loss 484 times bigger, so House C fills almost all of the MSE.</desc>
<text class="h" x="10" y="22">squared error = area</text>
<rect class="bxa" x="14" y="196" width="9" height="9" rx="1"/>
<text class="s" x="32" y="205">A: 10² = 100</text>
<rect class="bxa" x="14" y="224" width="9" height="9" rx="1"/>
<text class="s" x="32" y="233">B: (−10)² = 100</text>
<rect class="bxw" x="262" y="30" width="198" height="198" rx="1"/>
<text x="361" y="122" text-anchor="middle">C: 220² = 48,400</text>
<text class="s wa" x="361" y="144" text-anchor="middle">99.6% of the loss</text>
<text class="s m" x="361" y="248" text-anchor="middle">side = 220</text>
<text class="s" x="10" y="66">error 220 = 22 × error 10</text>
<text class="s wa" x="10" y="88">loss 48,400 = 484 × 100</text>
<text class="s mono" x="10" y="140">MSE = 48,600/3 = 16,200</text>
</svg>
<figcaption>Squaring turns an error 22 times bigger into a loss 484 times bigger, so House C fills almost all of the MSE.</figcaption>
</figure>

When data is clean and errors are roughly symmetric — many small near zero, few large — this is good. Model attacks worst predictions and converges fast.

Gradient tells same story. Partial derivative of squared error with respect to prediction is 2(ŷ - y) — linear in error. Bigger errors give bigger gradients, then bigger parameter updates. Great when big errors are real mistakes. Catastrophic when big errors come from corrupted data model should ignore.

### The Gaussian Secret Hiding Inside MSE

Most tutorials bury this, but it changes everything. Minimizing MSE is mathematically identical to **maximum likelihood estimation under assumption that errors follow Gaussian (normal) distribution.**

Setup: assume true relationship is y = f(x) + ε, where ε is random noise from Gaussian distribution N(0, σ²). Probability of observing target y given model prediction ŷ is:

```text
P(y | ŷ) = (1 / √(2πσ²)) × exp(-(y - ŷ)² / (2σ²))
```

For all data points, assume independence. Total probability — likelihood — is product of individual probabilities. We want predictions that make observed data most probable. Take logarithm because products become sums and maximization gets easier:

```text
log P(data | model) = -1/(2σ²) × Σ(yᵢ - ŷᵢ)² + constant
```

Maximizing this equals minimizing Σ(yᵢ - ŷᵢ)². That is MSE.

So every time you use MSE, model hears: "Noise in data is Gaussian — symmetric, near zero, light tails." If belief is roughly true, MSE is statistically optimal. If wrong — heavy tails or corrupted labels — you optimize fantasy, and model contorts itself to fit fantasy.

Used MSE for years without seeing this link. Once it clicked, view changed. Loss not measuring tool. Loss is statistical assumption.

## Mean Absolute Error — The Stoic Judge

MAE takes different stance. Instead of squaring errors, take absolute value.

```text
MAE = (1/n) × Σ|yᵢ - ŷᵢ|
```

Same three houses.

```text
House A:  |10|   =  10
House B:  |-10|  =  10
House C:  |220|  = 220

MAE = (10 + 10 + 220) / 3 = 80
```

House C still dominates, but less. It contributes 220 of 240 — about 92% of loss. MSE gave 99.6%. MAE cares less about outlier. Error 220 is 22 times worse than error 10 — exactly 22 times, no amplification. Outlier cannot hijack whole gradient signal.

Statistical link mirrors MSE. Minimizing MAE equals maximum likelihood under **Laplace distribution** — like Gaussian with heavier tails and sharper peak. Gaussian makes large errors very unlikely. Laplace allows them more easily. If data has wild errors — sensor glitches, labeling mistakes, fat-tailed noise — Laplace fits reality better, and MAE becomes optimal.

Useful insight: MSE fits conditional **mean** of y|x. MAE fits conditional **median**. For symmetric distributions, same point. For skewed or heavy-tailed ones, median is more robust — extreme values drag it less. MAE gives that robustness automatically.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Gaussian N(0,1) and Laplace(0,1) noise densities. Laplace has a sharper peak and heavier tails, so large errors are less rare. MSE assumes Gaussian noise and fits the mean; MAE assumes Laplace noise and fits the median."><title>Gaussian N(0,1) and Laplace(0,1) noise densities. Laplace has a sharper peak and heavier tails, so large errors are less rare. MSE assumes Gaussian noise and fits the mean; MAE assumes Laplace noise and fits the median.</title><desc>Laplace noise has a sharp peak and fat tails; that belief is what MAE builds in, and why it shrugs at outliers.</desc>
<defs><marker id="b0702d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="30" y1="190" x2="450" y2="190"/>
<path class="ln" d="M40.0,190.0 L42.5,190.0 L45.0,189.9 L47.5,189.9 L50.0,189.9 L52.5,189.9 L55.0,189.9 L57.5,189.9 L60.0,189.8 L62.5,189.8 L65.0,189.8 L67.5,189.7 L70.0,189.7 L72.5,189.6 L75.0,189.5 L77.5,189.4 L80.0,189.3 L82.5,189.2 L85.0,189.1 L87.5,188.9 L90.0,188.8 L92.5,188.6 L95.0,188.3 L97.5,188.1 L100.0,187.8 L102.5,187.5 L105.0,187.1 L107.5,186.7 L110.0,186.2 L112.5,185.7 L115.0,185.1 L117.5,184.4 L120.0,183.7 L122.5,182.9 L125.0,182.1 L127.5,181.1 L130.0,180.1 L132.5,178.9 L135.0,177.7 L137.5,176.3 L140.0,174.9 L142.5,173.3 L145.0,171.6 L147.5,169.8 L150.0,167.9 L152.5,165.8 L155.0,163.7 L157.5,161.4 L160.0,158.9 L162.5,156.4 L165.0,153.7 L167.5,151.0 L170.0,148.1 L172.5,145.1 L175.0,142.0 L177.5,138.9 L180.0,135.6 L182.5,132.3 L185.0,129.0 L187.5,125.6 L190.0,122.2 L192.5,118.9 L195.0,115.5 L197.5,112.2 L200.0,108.9 L202.5,105.7 L205.0,102.6 L207.5,99.6 L210.0,96.7 L212.5,94.0 L215.0,91.4 L217.5,89.1 L220.0,86.9 L222.5,84.9 L225.0,83.2 L227.5,81.7 L230.0,80.5 L232.5,79.5 L235.0,78.9 L237.5,78.4 L240.0,78.3 L242.5,78.4 L245.0,78.9 L247.5,79.5 L250.0,80.5 L252.5,81.7 L255.0,83.2 L257.5,84.9 L260.0,86.9 L262.5,89.1 L265.0,91.4 L267.5,94.0 L270.0,96.7 L272.5,99.6 L275.0,102.6 L277.5,105.7 L280.0,108.9 L282.5,112.2 L285.0,115.5 L287.5,118.9 L290.0,122.2 L292.5,125.6 L295.0,129.0 L297.5,132.3 L300.0,135.6 L302.5,138.9 L305.0,142.0 L307.5,145.1 L310.0,148.1 L312.5,151.0 L315.0,153.7 L317.5,156.4 L320.0,158.9 L322.5,161.4 L325.0,163.7 L327.5,165.8 L330.0,167.9 L332.5,169.8 L335.0,171.6 L337.5,173.3 L340.0,174.9 L342.5,176.3 L345.0,177.7 L347.5,178.9 L350.0,180.1 L352.5,181.1 L355.0,182.1 L357.5,182.9 L360.0,183.7 L362.5,184.4 L365.0,185.1 L367.5,185.7 L370.0,186.2 L372.5,186.7 L375.0,187.1 L377.5,187.5 L380.0,187.8 L382.5,188.1 L385.0,188.3 L387.5,188.6 L390.0,188.8 L392.5,188.9 L395.0,189.1 L397.5,189.2 L400.0,189.3 L402.5,189.4 L405.0,189.5 L407.5,189.6 L410.0,189.7 L412.5,189.7 L415.0,189.8 L417.5,189.8 L420.0,189.8 L422.5,189.9 L425.0,189.9 L427.5,189.9 L430.0,189.9 L432.5,189.9 L435.0,189.9 L437.5,190.0 L440.0,190.0"/>
<path class="la" d="M40.0,187.4 L42.5,187.3 L45.0,187.2 L47.5,187.0 L50.0,186.9 L52.5,186.7 L55.0,186.5 L57.5,186.4 L60.0,186.2 L62.5,186.0 L65.0,185.8 L67.5,185.6 L70.0,185.3 L72.5,185.1 L75.0,184.8 L77.5,184.6 L80.0,184.3 L82.5,184.0 L85.0,183.7 L87.5,183.4 L90.0,183.0 L92.5,182.7 L95.0,182.3 L97.5,181.9 L100.0,181.5 L102.5,181.1 L105.0,180.6 L107.5,180.1 L110.0,179.6 L112.5,179.1 L115.0,178.5 L117.5,177.9 L120.0,177.3 L122.5,176.6 L125.0,176.0 L127.5,175.2 L130.0,174.5 L132.5,173.7 L135.0,172.9 L137.5,172.0 L140.0,171.1 L142.5,170.1 L145.0,169.1 L147.5,168.0 L150.0,166.9 L152.5,165.7 L155.0,164.4 L157.5,163.1 L160.0,161.7 L162.5,160.3 L165.0,158.8 L167.5,157.2 L170.0,155.5 L172.5,153.7 L175.0,151.8 L177.5,149.9 L180.0,147.8 L182.5,145.7 L185.0,143.4 L187.5,141.0 L190.0,138.5 L192.5,135.9 L195.0,133.1 L197.5,130.2 L200.0,127.1 L202.5,123.9 L205.0,120.5 L207.5,116.9 L210.0,113.2 L212.5,109.2 L215.0,105.1 L217.5,100.7 L220.0,96.2 L222.5,91.3 L225.0,86.3 L227.5,81.0 L230.0,75.4 L232.5,69.5 L235.0,63.3 L237.5,56.8 L240.0,50.0 L242.5,56.8 L245.0,63.3 L247.5,69.5 L250.0,75.4 L252.5,81.0 L255.0,86.3 L257.5,91.3 L260.0,96.2 L262.5,100.7 L265.0,105.1 L267.5,109.2 L270.0,113.2 L272.5,116.9 L275.0,120.5 L277.5,123.9 L280.0,127.1 L282.5,130.2 L285.0,133.1 L287.5,135.9 L290.0,138.5 L292.5,141.0 L295.0,143.4 L297.5,145.7 L300.0,147.8 L302.5,149.9 L305.0,151.8 L307.5,153.7 L310.0,155.5 L312.5,157.2 L315.0,158.8 L317.5,160.3 L320.0,161.7 L322.5,163.1 L325.0,164.4 L327.5,165.7 L330.0,166.9 L332.5,168.0 L335.0,169.1 L337.5,170.1 L340.0,171.1 L342.5,172.0 L345.0,172.9 L347.5,173.7 L350.0,174.5 L352.5,175.2 L355.0,176.0 L357.5,176.6 L360.0,177.3 L362.5,177.9 L365.0,178.5 L367.5,179.1 L370.0,179.6 L372.5,180.1 L375.0,180.6 L377.5,181.1 L380.0,181.5 L382.5,181.9 L385.0,182.3 L387.5,182.7 L390.0,183.0 L392.5,183.4 L395.0,183.7 L397.5,184.0 L400.0,184.3 L402.5,184.6 L405.0,184.8 L407.5,185.1 L410.0,185.3 L412.5,185.6 L415.0,185.8 L417.5,186.0 L420.0,186.2 L422.5,186.4 L425.0,186.5 L427.5,186.7 L430.0,186.9 L432.5,187.0 L435.0,187.2 L437.5,187.3 L440.0,187.4"/>
<text class="s m" x="90" y="206" text-anchor="middle">−3</text>
<text class="s m" x="240" y="206" text-anchor="middle">0</text>
<text class="s m" x="390" y="206" text-anchor="middle">3</text>
<path class="ln" d="M30,26 H56"/>
<text class="s" x="64" y="31">Gaussian → MSE</text>
<path class="la" d="M30,48 H56"/>
<text class="s ac" x="64" y="53">Laplace → MAE</text>
<text class="s ac" x="300" y="50">sharper peak</text>
<path class="la" d="M296,46 L250,52" marker-end="url(#b0702d1)"/>
<text class="s ac" x="340" y="100">heavier tail:</text>
<text class="s ac" x="340" y="118">big errors</text>
<text class="s ac" x="340" y="136">less rare</text>
<path class="la" d="M376,142 L392,178" marker-end="url(#b0702d1)"/>
<text class="s m" x="240" y="232" text-anchor="middle">MSE fits the mean, MAE fits the median</text>
</svg>
<figcaption>Laplace noise has a sharp peak and fat tails; that belief is what MAE builds in, and why it shrugs at outliers.</figcaption>
</figure>

Tradeoff lives in gradients. Derivative of |x| is step function: +1 when x is positive, -1 when x is negative, undefined at zero. Gradient ignores distance from right answer. Off by $100k or $0.001, same magnitude. In landscape terms, slope stays constant everywhere. Hiker charges downhill, overshoots floor, turns back, overshoots again. Convergence near optimum gets noisy and imprecise. Adam smooths some of this, but MSE stays friendlier near bottom.

## Huber Loss — The Diplomat

Once MSE-MAE tradeoff is clear, next question appears: can we get both? Smooth precise convergence near optimum like MSE, plus outlier resistance like MAE?

Peter Huber asked this in 1964. Answer carries his name. Huber loss is quadratic for small errors and linear for large ones, with parameter δ setting crossover point:

```text
Huber(y, ŷ) =
  0.5 × (y - ŷ)²             if |y - ŷ| ≤ δ
  δ × (|y - ŷ| - 0.5 × δ)    if |y - ŷ| > δ
```

With δ = 15 (in thousands), same three houses:

```text
House A:  |10| ≤ 15  → 0.5 × 10²  = 50       (quadratic zone)
House B:  |10| ≤ 15  → 0.5 × 10²  = 50       (quadratic zone)
House C:  |220| > 15 → 15 × (220 - 7.5) = 3,187.5  (linear zone)
```

Compare with MSE: House C alone was 48,400. Here outlier contribution drops 93%. But Houses A and B still get smooth quadratic treatment, so convergence near optimum stays precise.

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Share of the total loss that comes from House C: 99.6 percent under MSE, about 97 percent under Huber with delta 15, 92 percent under MAE."><title>Share of the total loss that comes from House C: 99.6 percent under MSE, about 97 percent under Huber with delta 15, 92 percent under MAE.</title><desc>Huber keeps the outlier from swamping the loss almost as well as MAE, while small errors stay quadratic.</desc>
<text class="h" x="10" y="20">share of loss from House C</text>
<text x="10" y="56">MSE</text>
<rect class="bx" x="110" y="36" width="1.39918" height="30" rx="0"/>
<rect class="bxw" x="111.399" y="36" width="338.601" height="30" rx="0"/>
<text x="280.7" y="56" text-anchor="middle">C 99.6%</text>
<text class="s mono m" x="110" y="82">A 100 + B 100 + C 48,400</text>
<text x="10" y="120">Huber</text>
<rect class="bx" x="110" y="100" width="10.3422" height="30" rx="0"/>
<rect class="bxw" x="120.342" y="100" width="329.658" height="30" rx="0"/>
<text x="285.171" y="120" text-anchor="middle">C 97%</text>
<text class="s mono m" x="110" y="146">50 + 50 + 3,187.5</text>
<text x="10" y="184">MAE</text>
<rect class="bx" x="110" y="164" width="28.3333" height="30" rx="0"/>
<rect class="bxw" x="138.333" y="164" width="311.667" height="30" rx="0"/>
<text x="294.167" y="184" text-anchor="middle">C 92%</text>
<text class="s mono m" x="110" y="210">10 + 10 + 220</text>
</svg>
<figcaption>Huber keeps the outlier from swamping the loss almost as well as MAE, while small errors stay quadratic.</figcaption>
</figure>

Landscape view: Huber makes smooth bowl near valley floor like MSE, then flattens into gentle constant-slope planes far from center like MAE. Hiker gets precise footing where it matters and does not get dragged away by distant distortions.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="Top: loss against error for MSE (e squared), MAE (absolute value) and Huber with delta 1. Bottom: their gradients. MSE gradient 2e keeps growing, MAE gradient is plus or minus 1 even near zero, Huber gradient is e inside delta and capped at plus or minus 1 outside."><title>Top: loss against error for MSE (e squared), MAE (absolute value) and Huber with delta 1. Bottom: their gradients. MSE gradient 2e keeps growing, MAE gradient is plus or minus 1 even near zero, Huber gradient is e inside delta and capped at plus or minus 1 outside.</title><desc>MSE pushes harder the bigger the error, MAE pushes the same everywhere, Huber is smooth near zero and capped far away.</desc>
<text class="h" x="10" y="22">loss</text>
<line class="gr" x1="50" y1="140" x2="430" y2="140"/>
<line class="gr" x1="240" y1="146" x2="240" y2="32"/>
<path class="lw" d="M120.0,40.0 L123.0,44.9 L126.0,49.8 L129.0,54.4 L132.0,59.0 L135.0,63.4 L138.0,67.8 L141.0,71.9 L144.0,76.0 L147.0,79.9 L150.0,83.8 L153.0,87.4 L156.0,91.0 L159.0,94.4 L162.0,97.8 L165.0,100.9 L168.0,104.0 L171.0,106.9 L174.0,109.8 L177.0,112.4 L180.0,115.0 L183.0,117.4 L186.0,119.8 L189.0,121.9 L192.0,124.0 L195.0,125.9 L198.0,127.8 L201.0,129.4 L204.0,131.0 L207.0,132.4 L210.0,133.8 L213.0,134.9 L216.0,136.0 L219.0,136.9 L222.0,137.8 L225.0,138.4 L228.0,139.0 L231.0,139.4 L234.0,139.8 L237.0,139.9 L240.0,140.0 L243.0,139.9 L246.0,139.8 L249.0,139.4 L252.0,139.0 L255.0,138.4 L258.0,137.8 L261.0,136.9 L264.0,136.0 L267.0,134.9 L270.0,133.8 L273.0,132.4 L276.0,131.0 L279.0,129.4 L282.0,127.8 L285.0,125.9 L288.0,124.0 L291.0,121.9 L294.0,119.8 L297.0,117.4 L300.0,115.0 L303.0,112.4 L306.0,109.8 L309.0,106.9 L312.0,104.0 L315.0,100.9 L318.0,97.8 L321.0,94.4 L324.0,91.0 L327.0,87.4 L330.0,83.8 L333.0,79.9 L336.0,76.0 L339.0,71.9 L342.0,67.8 L345.0,63.4 L348.0,59.0 L351.0,54.4 L354.0,49.8 L357.0,44.9 L360.0,40.0"/>
<path class="ln dash" d="M60.0,65.0 L240.0,140.0 L420.0,65.0"/>
<path class="la" d="M60.0,77.5 L63.0,78.8 L66.0,80.0 L69.0,81.2 L72.0,82.5 L75.0,83.8 L78.0,85.0 L81.0,86.2 L84.0,87.5 L87.0,88.8 L90.0,90.0 L93.0,91.2 L96.0,92.5 L99.0,93.8 L102.0,95.0 L105.0,96.2 L108.0,97.5 L111.0,98.8 L114.0,100.0 L117.0,101.2 L120.0,102.5 L123.0,103.8 L126.0,105.0 L129.0,106.2 L132.0,107.5 L135.0,108.8 L138.0,110.0 L141.0,111.2 L144.0,112.5 L147.0,113.8 L150.0,115.0 L153.0,116.2 L156.0,117.5 L159.0,118.8 L162.0,120.0 L165.0,121.2 L168.0,122.5 L171.0,123.8 L174.0,125.0 L177.0,126.2 L180.0,127.5 L183.0,128.7 L186.0,129.9 L189.0,131.0 L192.0,132.0 L195.0,133.0 L198.0,133.9 L201.0,134.7 L204.0,135.5 L207.0,136.2 L210.0,136.9 L213.0,137.5 L216.0,138.0 L219.0,138.5 L222.0,138.9 L225.0,139.2 L228.0,139.5 L231.0,139.7 L234.0,139.9 L237.0,140.0 L240.0,140.0 L243.0,140.0 L246.0,139.9 L249.0,139.7 L252.0,139.5 L255.0,139.2 L258.0,138.9 L261.0,138.5 L264.0,138.0 L267.0,137.5 L270.0,136.9 L273.0,136.2 L276.0,135.5 L279.0,134.7 L282.0,133.9 L285.0,133.0 L288.0,132.0 L291.0,131.0 L294.0,129.9 L297.0,128.7 L300.0,127.5 L303.0,126.2 L306.0,125.0 L309.0,123.8 L312.0,122.5 L315.0,121.2 L318.0,120.0 L321.0,118.8 L324.0,117.5 L327.0,116.2 L330.0,115.0 L333.0,113.8 L336.0,112.5 L339.0,111.2 L342.0,110.0 L345.0,108.8 L348.0,107.5 L351.0,106.2 L354.0,105.0 L357.0,103.8 L360.0,102.5 L363.0,101.2 L366.0,100.0 L369.0,98.8 L372.0,97.5 L375.0,96.2 L378.0,95.0 L381.0,93.8 L384.0,92.5 L387.0,91.2 L390.0,90.0 L393.0,88.8 L396.0,87.5 L399.0,86.2 L402.0,85.0 L405.0,83.8 L408.0,82.5 L411.0,81.2 L414.0,80.0 L417.0,78.8 L420.0,77.5"/>
<text class="s wa" x="368" y="45">MSE</text>
<text class="s" x="428" y="64">MAE</text>
<text class="s ac" x="428" y="92">Huber</text>
<text class="s m" x="180" y="156" text-anchor="middle">−δ</text>
<text class="s m" x="300" y="156" text-anchor="middle">δ</text>
<text class="s m" x="440" y="156" text-anchor="end">error</text>
<text class="h" x="10" y="182">gradient</text>
<line class="gr" x1="50" y1="252" x2="430" y2="252"/>
<line class="gr" x1="240" y1="196" x2="240" y2="306"/>
<path class="lw" d="M168.0,304.8 L312.0,199.2"/>
<path class="ln dash" d="M60.0,274.0 L240.0,274.0"/>
<path class="ln dash" d="M240.0,230.0 L420.0,230.0"/>
<path class="la" d="M60.0,277.0 L180.0,277.0 L300.0,227.0 L420.0,227.0"/>
<text class="s" x="62" y="212">MAE: ±1, even near 0</text>
<text class="s ac" x="62" y="230">Huber: e, capped at ±δ</text>
<text class="s wa" x="252" y="296">MSE: 2e, keeps growing</text>
</svg>
<figcaption>MSE pushes harder the bigger the error, MAE pushes the same everywhere, Huber is smooth near zero and capped far away.</figcaption>
</figure>

δ encodes definition of outlier. Too small, everything becomes outlier — MAE with extra steps. Too large, nothing becomes outlier — MSE with wasted hyperparameter. Practical start: set δ to median absolute deviation of residuals, then tune. PyTorch's `nn.HuberLoss(delta=1.0)` works well when targets are standardized to unit variance. In reinforcement learning, especially DQN, Huber loss — also called **smooth L1 loss** — is default because TD-error targets are noisy.

Reach for Huber when data may contain few bad labels but MSE-style convergence still matters. Diplomat of regression losses — balanced, practical, rarely bad choice.

## Crossing into Probability — Binary Cross-Entropy

Need new running example. House price predictor outputs number. Classifier outputs probability. Different world, different loss.

Imagine spam model. It looks at email and predicts probability of spam. Three emails:

```text
Email 1:  actually spam,    model says 95% spam   → confident and correct
Email 2:  actually not spam, model says 10% spam   → confident and correct
Email 3:  actually spam,    model says 3% spam     → confident and WRONG
```

How score this? MSE on probabilities fails — it would not punish Email 3 enough. Model said "3% chance this is spam" and email *was* spam. Small mistake? No. Catastrophic confidence failure.

Think like betting. Before answer appears, model places bet on each email. For Email 1, it bet 95% on spam, and spam was correct — it assigned 0.95 to reality. For Email 3, it bet 3% on spam, and spam was correct — it assigned only 0.03 to reality. Need loss that rewards high bets on truth and crushes confident wrong bets.

Define pₜ as probability model assigned to what actually happened:

```text
Email 1:  pₜ = 0.95   (assigned 95% to the correct outcome: spam)
Email 2:  pₜ = 0.90   (assigned 90% to the correct outcome: not spam)
Email 3:  pₜ = 0.03   (assigned 3% to the correct outcome: spam)
```

Good model makes pₜ large for every sample. We want to maximize it. But products of probabilities get tiny fast, so maximize becomes numerically ugly. Take negative logarithm and minimize instead:

```text
Email 1:  -log(0.95) = 0.05    barely any loss
Email 2:  -log(0.90) = 0.11    small loss
Email 3:  -log(0.03) = 3.51    enormous loss
```

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Curve of loss = minus log p, where p is the probability given to the true answer. Email 1 at p 0.95 costs 0.05, Email 2 at 0.90 costs 0.11, Email 3 at 0.03 costs 3.51. The loss goes to infinity as p goes to 0."><title>Curve of loss = minus log p, where p is the probability given to the true answer. Email 1 at p 0.95 costs 0.05, Email 2 at 0.90 costs 0.11, Email 3 at 0.03 costs 3.51. The loss goes to infinity as p goes to 0.</title><desc>The penalty stays small for confident right answers and shoots up for confident wrong ones.</desc>
<line class="gr" x1="60" y1="200" x2="450" y2="200"/>
<line class="gr" x1="60" y1="206" x2="60" y2="26"/>
<path class="la" d="M63.8,34.2 L65.7,48.8 L67.6,59.2 L69.5,67.2 L71.4,73.8 L73.3,79.3 L75.2,84.1 L77.1,88.4 L79.0,92.2 L80.9,95.6 L82.8,98.7 L84.7,101.6 L86.6,104.3 L88.5,106.8 L90.4,109.1 L92.3,111.3 L94.2,113.3 L96.1,115.3 L98.0,117.1 L99.9,118.9 L101.8,120.5 L103.7,122.1 L105.6,123.7 L107.5,125.1 L109.4,126.6 L111.3,127.9 L113.2,129.2 L115.1,130.5 L117.0,131.7 L118.9,132.9 L120.8,134.0 L122.7,135.1 L124.6,136.2 L126.5,137.3 L128.4,138.3 L130.3,139.3 L132.2,140.2 L134.1,141.1 L136.0,142.1 L137.9,142.9 L139.8,143.8 L141.7,144.7 L143.6,145.5 L145.5,146.3 L147.4,147.1 L149.3,147.9 L151.2,148.6 L153.1,149.4 L155.0,150.1 L156.9,150.8 L158.8,151.5 L160.7,152.2 L162.6,152.9 L164.5,153.5 L166.4,154.2 L168.3,154.8 L170.2,155.4 L172.1,156.1 L174.0,156.7 L175.9,157.3 L177.8,157.8 L179.7,158.4 L181.6,159.0 L183.5,159.5 L185.4,160.1 L187.3,160.6 L189.2,161.2 L191.1,161.7 L193.0,162.2 L194.9,162.7 L196.8,163.2 L198.7,163.7 L200.6,164.2 L202.5,164.7 L204.4,165.2 L206.3,165.6 L208.2,166.1 L210.1,166.6 L212.0,167.0 L213.9,167.5 L215.8,167.9 L217.7,168.3 L219.6,168.8 L221.5,169.2 L223.4,169.6 L225.3,170.0 L227.2,170.4 L229.1,170.9 L231.0,171.3 L232.9,171.7 L234.8,172.0 L236.7,172.4 L238.6,172.8 L240.5,173.2 L242.4,173.6 L244.3,174.0 L246.2,174.3 L248.1,174.7 L250.0,175.0 L251.9,175.4 L253.8,175.8 L255.7,176.1 L257.6,176.5 L259.5,176.8 L261.4,177.1 L263.3,177.5 L265.2,177.8 L267.1,178.1 L269.0,178.5 L270.9,178.8 L272.8,179.1 L274.7,179.4 L276.6,179.8 L278.5,180.1 L280.4,180.4 L282.3,180.7 L284.2,181.0 L286.1,181.3 L288.0,181.6 L289.9,181.9 L291.8,182.2 L293.7,182.5 L295.6,182.8 L297.5,183.1 L299.4,183.4 L301.3,183.7 L303.2,183.9 L305.1,184.2 L307.0,184.5 L308.9,184.8 L310.8,185.0 L312.7,185.3 L314.6,185.6 L316.5,185.9 L318.4,186.1 L320.3,186.4 L322.2,186.6 L324.1,186.9 L326.0,187.2 L327.9,187.4 L329.8,187.7 L331.7,187.9 L333.6,188.2 L335.5,188.4 L337.4,188.7 L339.3,188.9 L341.2,189.2 L343.1,189.4 L345.0,189.6 L346.9,189.9 L348.8,190.1 L350.7,190.4 L352.6,190.6 L354.5,190.8 L356.4,191.1 L358.3,191.3 L360.2,191.5 L362.1,191.7 L364.0,192.0 L365.9,192.2 L367.8,192.4 L369.7,192.6 L371.6,192.9 L373.5,193.1 L375.4,193.3 L377.3,193.5 L379.2,193.7 L381.1,193.9 L383.0,194.1 L384.9,194.4 L386.8,194.6 L388.7,194.8 L390.6,195.0 L392.5,195.2 L394.4,195.4 L396.3,195.6 L398.2,195.8 L400.1,196.0 L402.0,196.2 L403.9,196.4 L405.8,196.6 L407.7,196.8 L409.6,197.0 L411.5,197.2 L413.4,197.4 L415.3,197.6 L417.2,197.8 L419.1,198.0 L421.0,198.2 L422.9,198.3 L424.8,198.5 L426.7,198.7 L428.6,198.9 L430.5,199.1 L432.4,199.3 L434.3,199.5 L436.2,199.6 L438.1,199.8 L440.0,200.0"/>
<circle class="fo" cx="421" cy="198.153" r="4.5"/>
<text class="s" x="421" y="186.153" text-anchor="middle">1</text>
<circle class="fo" cx="402" cy="196.207" r="4.5"/>
<text class="s" x="402" y="184.207" text-anchor="middle">2</text>
<circle class="fw" cx="71.4" cy="73.7639" r="4.5"/>
<text class="s" x="83.4" y="77.7639">3</text>
<text class="s m" x="60" y="216" text-anchor="middle">0</text>
<text class="s m" x="250" y="216" text-anchor="middle">0.5</text>
<text class="s m" x="440" y="216" text-anchor="middle">1</text>
<text class="s m" x="450" y="232" text-anchor="end">p given to the truth</text>
<text class="s m" x="68" y="24">loss = −log p</text>
<text class="s m" x="92" y="50">grows to ∞ as p → 0</text>
<text class="s mono ok" x="240" y="64">1  p = 0.95 → 0.05</text>
<text class="s mono ok" x="240" y="86">2  p = 0.90 → 0.11</text>
<text class="s mono wa" x="240" y="108">3  p = 0.03 → 3.51</text>
<text class="s wa" x="240" y="130">confident and wrong</text>
</svg>
<figcaption>The penalty stays small for confident right answers and shoots up for confident wrong ones.</figcaption>
</figure>

Email 3 loss is 70 times Email 1 loss. Not because model was merely wrong — 50% and wrong would be smaller problem — but because model was confident and wrong. It said "almost certainly not spam" about spam. Log gives exact penalty structure we need.

Standard form, where y ∈ {0, 1} and p is predicted probability of class 1:

```text
BCE = -[y · log(p) + (1-y) · log(1-p)]
```

When y = 1, first term activates: -log(p). When y = 0, second term activates: -log(1-p). Either way, computation is -log(pₜ) — negative log of probability assigned to truth. That is binary cross-entropy.

## Why Logarithm? The Information Surprise

Log in cross-entropy confused me long time. Looked like arbitrary math convenience. Not so. Logarithm does something deep.

In information theory, -log(p) measures **surprise** — how shocked you should be when event with probability p happens. High-probability event? Little surprise: -log(0.99) ≈ 0.01. Coin flip? Medium surprise: -log(0.5) ≈ 0.69. Nearly impossible event? Huge surprise: -log(0.01) ≈ 4.6.

Surprise function has two critical properties. First, zero when you are perfectly certain and correct (p = 1 → -log(1) = 0). Second, it goes to infinity as confidence in wrong answer goes to infinity (p → 0 → -log(p) → ∞). No upper bound on punishment for confident wrong predictions.

Asymmetry matters. Improve from p = 0.95 to p = 0.99, loss drops from 0.05 to 0.01 — only 0.04. Improve from p = 0.01 to p = 0.05, loss drops from 4.6 to 3.0 — 1.6. Model gets 40 times more reward for rescuing terrible prediction than polishing good one. Correct behavior. Classifier saying "98% class A" when answer is B deserves far more punishment than one saying "55% class A."

Log also gives clean math: it turns product of probabilities (likelihood) into sum (log-likelihood). Products of many small numbers underflow to zero in floating-point arithmetic. Sums of logs stay manageable. That is why batches with thousands of samples do not collapse into numerical noise.

### The Likelihood Connection

Cross-entropy and maximum likelihood are same thing wearing different hats. If model predicts P(y=1|x) = p for each sample, likelihood of all observed labels is:

```text
L = Π pᵢ^yᵢ × (1-pᵢ)^(1-yᵢ)
```

Take negative log:

```text
-log L = -Σ [yᵢ · log(pᵢ) + (1-yᵢ) · log(1-pᵢ)]
```

That is sum of binary cross-entropies across samples. Minimizing BCE *is* maximum likelihood estimation. Not analogy. Not inspiration. Identity. Every time you train classifier with cross-entropy, you fit Bernoulli distribution to each data point and find parameters that make observed labels most probable. Once you see loss through likelihood lens, whole machinery of statistical inference connects to it — confidence intervals, hypothesis tests, model comparison.

## Categorical Cross-Entropy and KL Divergence

Binary cross-entropy handles two classes. For K classes, same principle scales. True label becomes one-hot vector. Model outputs probability distribution over K classes via softmax. Loss is:

```text
CE = -Σₖ yₖ · log(pₖ)
```

Because y is one-hot, all terms vanish except true class term. Loss collapses to -log(p_correct) — negative log of probability model gave right answer. Spam classifier becomes ten-class email categorizer: if model gives 0.9 to correct category, loss is 0.105. If it gives 0.01, loss is 4.605.

Deeper result connects cross-entropy to core idea from information theory. Cross-entropy between true distribution P and model distribution Q decomposes as:

```text
H(P, Q) = H(P) + D_KL(P ‖ Q)
```

H(P) is entropy of true distribution — for hard one-hot labels, zero. D_KL(P ‖ Q) is **Kullback-Leibler divergence**, measuring how different Q is from P in information-theoretic terms. Because H(P) stays constant with respect to model parameters, minimizing cross-entropy equals minimizing KL divergence. Model distribution moves as close as possible to true distribution under information theory's natural distance.

This equality chain matters: **minimizing cross-entropy = maximizing likelihood = minimizing KL divergence**. Three frameworks, one operation. Lens changes, gradients do not. Optimum does not. Multiple views help explain why methods work.

### Sparse vs Dense Labels

Same math, different input format. Dense cross-entropy expects one-hot labels: `[0, 0, 1, 0, 0]`. Sparse expects integer index: `2`. Computation is identical — both look up -log(p_correct). Use sparse when class count is large. ImageNet has 1,000 classes — storing 999 zeros per sample wastes memory. PyTorch's `nn.CrossEntropyLoss` takes integer labels by default. TensorFlow names split explicitly: `CategoricalCrossentropy` vs `SparseCategoricalCrossentropy`.

## The Numerical Landmine and the Logits Trick

Practical trap hits almost every deep learning practitioner once. Log in cross-entropy means log(0) = -∞. If model predicts exactly p = 0 or p = 1 — sigmoid or softmax can reach this through floating-point rounding — loss becomes infinite and training blows up into NaN.

Naive fix: clamp predictions away from 0 and 1:

```python
eps = 1e-7
pred = torch.clamp(pred, eps, 1 - eps)
loss = -(y * torch.log(pred) + (1 - y) * torch.log(1 - pred))
```

This works, but cost exists. Gradients near boundaries get distorted, and sigmoid plus log still run as separate floating-point operations, losing precision at extremes.

Proper fix: never compute activation and log separately. PyTorch's `F.binary_cross_entropy_with_logits` takes **raw logits** — values before sigmoid — and fuses sigmoid + log into one numerically stable operation using identity:

```text
-log(sigmoid(z)) = log(1 + e⁻ᶻ) = softplus(-z)
```

This never computes sigmoid explicitly, so it never creates 0.0 or 1.0 that would explode log. Same idea holds for multi-class: `nn.CrossEntropyLoss` takes raw logits and computes softmax + log internally with log-sum-exp trick.

```python
# CORRECT: always pass raw logits
loss_bce = F.binary_cross_entropy_with_logits(logits, labels)
loss_ce  = F.cross_entropy(logits, integer_labels)

# DANGEROUS: separate activation then loss
probs = torch.sigmoid(logits)
loss = F.binary_cross_entropy(probs, labels)  # can produce NaN
```

#### The Rule

If you ever write `torch.sigmoid()` or `F.softmax()` and then separate loss computation, stop. Refactor. `_with_logits` variants and `CrossEntropyLoss` exist because fused computation is mandatory, not optional. Only safe way to handle extreme logits without numerical catastrophe. Input logit 100 makes sigmoid(100) ≈ 1.0 in float32, then log(1 - 1.0) = log(0) = -∞. Fused version handles this cleanly.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Separate path: logit 100 goes through sigmoid, float32 rounds it to 1.0, then log of 1 minus 1.0 is minus infinity and the loss is NaN. Fused path: binary_cross_entropy_with_logits computes softplus of the logit directly and returns 100.0."><title>Separate path: logit 100 goes through sigmoid, float32 rounds it to 1.0, then log of 1 minus 1.0 is minus infinity and the loss is NaN. Fused path: binary_cross_entropy_with_logits computes softplus of the logit directly and returns 100.0.</title><desc>Computing sigmoid first rounds to exactly 1.0 and breaks the log; the fused version never makes that 1.0.</desc>
<defs><marker id="b0702f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0702f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0702f3" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">separate: sigmoid, then log</text>
<rect class="bx" x="10" y="36" width="90" height="40" rx="5"/>
<text x="55" y="59.9" text-anchor="middle">z = 100</text>
<rect class="bx" x="126" y="36" width="110" height="40" rx="5"/>
<text x="181" y="51.4" text-anchor="middle">sigmoid</text>
<text class="s wa" x="181" y="68.9" text-anchor="middle">= 1.0</text>
<rect class="bxw" x="262" y="36" width="100" height="40" rx="5"/>
<text class="s" x="312" y="59.4" text-anchor="middle">log(1 − 1.0)</text>
<rect class="bxw" x="388" y="36" width="82" height="40" rx="5"/>
<text x="429" y="59.9" text-anchor="middle">−∞, NaN</text>
<path class="ln" d="M100,56 H124" marker-end="url(#b0702f1)"/>
<path class="lw" d="M236,56 H260" marker-end="url(#b0702f2)"/>
<path class="lw" d="M362,56 H386" marker-end="url(#b0702f2)"/>
<text class="s m" x="10" y="100">float32 rounds sigmoid(100) to exactly 1.0</text>
<line class="gr" x1="10" y1="118" x2="470" y2="118"/>
<text class="h" x="10" y="144">fused: _with_logits</text>
<rect class="bx" x="10" y="158" width="90" height="40" rx="5"/>
<text x="55" y="181.9" text-anchor="middle">z = 100</text>
<rect class="bxa" x="126" y="158" width="220" height="40" rx="5"/>
<text x="236" y="181.9" text-anchor="middle">softplus, no sigmoid</text>
<rect class="bxo" x="372" y="158" width="98" height="40" rx="5"/>
<text x="421" y="181.9" text-anchor="middle">100.0</text>
<path class="la" d="M100,178 H124" marker-end="url(#b0702f3)"/>
<path class="la" d="M346,178 H370" marker-end="url(#b0702f3)"/>
<text class="s m" x="10" y="222">label 0: loss = log(1 + eᶻ), no 0 or 1 made</text>
</svg>
<figcaption>Computing sigmoid first rounds to exactly 1.0 and breaks the log; the fused version never makes that 1.0.</figcaption>
</figure>

## Focal Loss — When Easy Examples Drown the Signal

Standard cross-entropy treats every sample equally. Fine for balanced datasets. Problem appears in object detection. Each image has thousands of candidate regions. Maybe 10 contain object. Other 9,990 are background. Each background region is easy negative — model quickly says "no object here" with 99.9% confidence. But easy negatives still add to total loss. Thousands of tiny contributions combine into giant signal that drowns few hard positives model actually needs.

Model spends gradient budget polishing already-correct predictions instead of fighting hard cases. Like student rereading chapters already understood because it feels productive.

Focal loss, introduced in RetinaNet paper (Lin et al., 2017), fixes this with modulating factor that downweights easy examples:

```text
FL(pₜ) = -αₜ × (1 - pₜ)ᵞ × log(pₜ)
```

Factor (1 - pₜ)^γ does heavy lifting. When pₜ is near 1, model is confident and correct, so (1 - pₜ) is near 0 and power γ makes it even smaller. Easy example contributes almost nothing. When pₜ is near 0, model is wrong, factor stays near 1, and loss is basically standard cross-entropy.

Numbers with γ = 2, value from original paper:

```text
Easy example:  pₜ = 0.95 → (1 - 0.95)² × (-log 0.95) = 0.0025 × 0.05 = 0.000125
Hard example:  pₜ = 0.10 → (1 - 0.10)² × (-log 0.10) = 0.81 × 2.30   = 1.863
```

Easy example shrinks by factor 400 versus standard cross-entropy. Hard example barely changes. Gradient signal now comes mostly from samples model still needs.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Loss against p_t for plain cross-entropy and focal loss with gamma 2. Hard example at p_t 0.10: 2.30 becomes about 1.86. Easy example at p_t 0.95: 0.05 becomes 0.000125, about 400 times smaller."><title>Loss against p_t for plain cross-entropy and focal loss with gamma 2. Hard example at p_t 0.10: 2.30 becomes about 1.86. Easy example at p_t 0.95: 0.05 becomes 0.000125, about 400 times smaller.</title><desc>Focal loss barely touches hard examples but flattens easy ones to almost zero.</desc>
<line class="gr" x1="60" y1="200" x2="450" y2="200"/>
<line class="gr" x1="60" y1="206" x2="60" y2="28"/>
<line class="gr dash" x1="98" y1="200" x2="98" y2="52"/>
<line class="gr dash" x1="421" y1="200" x2="421" y2="52"/>
<path class="ln dash" d="M79.0,50.2 L82.8,59.3 L86.6,67.0 L90.4,73.7 L94.2,79.6 L98.0,84.9 L101.8,89.6 L105.6,94.0 L109.4,98.0 L113.2,101.7 L117.0,105.1 L120.8,108.4 L124.6,111.4 L128.4,114.3 L132.2,117.0 L136.0,119.5 L139.8,122.0 L143.6,124.3 L147.4,126.5 L151.2,128.6 L155.0,130.7 L158.8,132.6 L162.6,134.5 L166.4,136.4 L170.2,138.1 L174.0,139.8 L177.8,141.4 L181.6,143.0 L185.4,144.6 L189.2,146.1 L193.0,147.5 L196.8,148.9 L200.6,150.3 L204.4,151.6 L208.2,152.9 L212.0,154.2 L215.8,155.4 L219.6,156.6 L223.4,157.8 L227.2,159.0 L231.0,160.1 L234.8,161.2 L238.6,162.2 L242.4,163.3 L246.2,164.3 L250.0,165.3 L253.8,166.3 L257.6,167.3 L261.4,168.3 L265.2,169.2 L269.0,170.1 L272.8,171.0 L276.6,171.9 L280.4,172.8 L284.2,173.6 L288.0,174.5 L291.8,175.3 L295.6,176.1 L299.4,176.9 L303.2,177.7 L307.0,178.5 L310.8,179.2 L314.6,180.0 L318.4,180.7 L322.2,181.4 L326.0,182.2 L329.8,182.9 L333.6,183.6 L337.4,184.3 L341.2,184.9 L345.0,185.6 L348.8,186.3 L352.6,186.9 L356.4,187.6 L360.2,188.2 L364.0,188.8 L367.8,189.5 L371.6,190.1 L375.4,190.7 L379.2,191.3 L383.0,191.9 L386.8,192.5 L390.6,193.0 L394.4,193.6 L398.2,194.2 L402.0,194.7 L405.8,195.3 L409.6,195.8 L413.4,196.4 L417.2,196.9 L421.0,197.4 L424.8,198.0 L428.6,198.5 L432.4,199.0 L436.2,199.5 L440.0,200.0"/>
<path class="la" d="M79.0,64.8 L82.8,75.7 L86.6,85.0 L90.4,93.1 L94.2,100.3 L98.0,106.7 L101.8,112.6 L105.6,117.9 L109.4,122.8 L113.2,127.3 L117.0,131.5 L120.8,135.3 L124.6,139.0 L128.4,142.3 L132.2,145.5 L136.0,148.5 L139.8,151.3 L143.6,153.9 L147.4,156.4 L151.2,158.8 L155.0,161.0 L158.8,163.1 L162.6,165.1 L166.4,167.0 L170.2,168.8 L174.0,170.5 L177.8,172.1 L181.6,173.7 L185.4,175.1 L189.2,176.5 L193.0,177.8 L196.8,179.1 L200.6,180.3 L204.4,181.4 L208.2,182.5 L212.0,183.5 L215.8,184.5 L219.6,185.4 L223.4,186.3 L227.2,187.1 L231.0,187.9 L234.8,188.7 L238.6,189.4 L242.4,190.1 L246.2,190.7 L250.0,191.3 L253.8,191.9 L257.6,192.5 L261.4,193.0 L265.2,193.5 L269.0,193.9 L272.8,194.4 L276.6,194.8 L280.4,195.2 L284.2,195.6 L288.0,195.9 L291.8,196.2 L295.6,196.5 L299.4,196.8 L303.2,197.1 L307.0,197.4 L310.8,197.6 L314.6,197.8 L318.4,198.0 L322.2,198.2 L326.0,198.4 L329.8,198.6 L333.6,198.7 L337.4,198.9 L341.2,199.0 L345.0,199.1 L348.8,199.2 L352.6,199.3 L356.4,199.4 L360.2,199.5 L364.0,199.6 L367.8,199.6 L371.6,199.7 L375.4,199.7 L379.2,199.8 L383.0,199.8 L386.8,199.9 L390.6,199.9 L394.4,199.9 L398.2,199.9 L402.0,199.9 L405.8,200.0 L409.6,200.0 L413.4,200.0 L417.2,200.0 L421.0,200.0 L424.8,200.0 L428.6,200.0 L432.4,200.0 L436.2,200.0 L440.0,200.0"/>
<circle class="fm" cx="98" cy="84.8707" r="4"/>
<circle class="fa" cx="98" cy="106.745" r="4"/>
<circle class="fm" cx="421" cy="197.435" r="4"/>
<circle class="fa" cx="421" cy="199.994" r="4"/>
<text class="s m" x="60" y="216" text-anchor="middle">0</text>
<text class="s m" x="250" y="216" text-anchor="middle">0.5</text>
<text class="s m" x="440" y="216" text-anchor="middle">1</text>
<text class="s ac" x="98" y="234" text-anchor="middle">hard</text>
<text class="s ok" x="421" y="234" text-anchor="middle">easy</text>
<text class="s m" x="472" y="205" text-anchor="end">pₜ</text>
<text class="s m" x="68" y="24">loss</text>
<text class="s mono" x="200" y="62">hard pₜ=0.10: 2.30 → 1.86</text>
<text class="s mono" x="200" y="84">easy pₜ=0.95: 0.05 → 0.000125</text>
<text class="s ok" x="200" y="106">easy shrinks about 400×</text>
<path class="ln dash" d="M20,254 H46"/>
<text class="s" x="54" y="258">cross-entropy (γ = 0)</text>
<path class="la" d="M260,254 H286"/>
<text class="s ac" x="294" y="258">focal, γ = 2</text>
</svg>
<figcaption>Focal loss barely touches hard examples but flattens easy ones to almost zero.</figcaption>
</figure>

Parameter αₜ handles class frequency — per-class weight, like weighted cross-entropy. Parameter γ handles prediction difficulty — feature that makes focal loss different. Weighted CE adjusts for how often class appears. Focal loss adjusts for how confidently model handles each sample. Different problems. Use focal loss when issue is flood of easy negatives, not raw class counts.

Choice of γ still needs tuning for each application. Original paper found γ = 2 best for object detection. At γ = 0, focal loss collapses to standard cross-entropy. At very high γ, even moderately difficult examples get suppressed, which hurts when dataset has gradual difficulty spectrum instead of clean easy/hard split.

RetinaNet result was striking. Single-stage detector — architecturally simpler than competing two-stage models — beat existing architectures. Bottleneck was not model. Bottleneck was loss function. Model had capacity; loss blocked learning.

## Beyond the Basics — Contrastive, Triplet, and Quantile Losses

Everything so far compares model output to ground-truth label. Contrastive and triplet losses break that pattern. Instead of asking "how close is prediction to right answer?" they ask "are similar things close together and dissimilar things far apart in model's internal representation?"

### Contrastive Loss

**Contrastive loss** works on pairs. Given two inputs, it pulls embeddings together if same class, pushes apart if different. **Margin** parameter m sets minimum distance we want between dissimilar pairs:

```text
L = (1-y) × ½D² + y × ½max(0, m - D)²
```

When pair is similar (y = 0), loss penalizes any distance — it wants D = 0. When pair is dissimilar (y = 1), loss activates only if D < m. If pair is already far enough apart, nothing left to optimize. Margin m is fence. Once dissimilar pair sits on opposite sides, loss stops caring. This idea powered Siamese networks in face verification — same person, pull together; different person, push apart.

### Triplet Loss

**Triplet loss** uses groups of three: anchor, positive (same class as anchor), negative (different class). Loss forces anchor-positive distance to be smaller than anchor-negative distance by at least margin m:

```text
L = max(0, D(anchor, positive) - D(anchor, negative) + m)
```

If negative is already far enough away, loss is zero — no gradient, no update. Efficient when it works, but catch exists: with random sampling, most triplets are easy. Negative is already well separated, so batch gets zero gradient most of time. **Hard negative mining** — deliberately choosing negatives close to anchor — becomes essential. FaceNet, Google's landmark face recognition system, trained on triplet loss with careful hard negative mining. Without it, training stalled.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Triplet loss before and after training. Before: the negative N sits inside the ring of radius D(A,P) plus margin m, so loss is above zero; the positive is pulled in and the negative pushed out. After: N is outside the ring and loss is zero."><title>Triplet loss before and after training. Before: the negative N sits inside the ring of radius D(A,P) plus margin m, so loss is above zero; the positive is pulled in and the negative pushed out. After: N is outside the ring and loss is zero.</title><desc>The loss is zero only once the negative sits outside the ring of D(A,P) + m around the anchor.</desc>
<defs><marker id="b0702h1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0702h2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="22">before: loss &gt; 0</text>
<text class="h" x="250" y="22">after: loss = 0</text>
<circle class="ln dash" cx="120" cy="134" r="92"/>
<path class="lo" d="M120,134 L185,152"/>
<path class="lw" d="M120,134 L72,96"/>
<path class="lo" d="M172,165 L150,159" marker-end="url(#b0702h1)"/>
<path class="lw" d="M62,88 L42,72" marker-end="url(#b0702h2)"/>
<circle class="bxa" cx="120" cy="134" r="12"/>
<text class="s" x="120" y="139" text-anchor="middle">A</text>
<circle class="bxo" cx="185" cy="152" r="12"/>
<text class="s" x="185" y="157" text-anchor="middle">P</text>
<circle class="bxw" cx="72" cy="96" r="12"/>
<text class="s" x="72" y="101" text-anchor="middle">N</text>
<circle class="ln dash" cx="360" cy="134" r="61"/>
<path class="lo" d="M360,134 L394,146"/>
<path class="lo" d="M360,134 L292,70"/>
<circle class="bxa" cx="360" cy="134" r="12"/>
<text class="s" x="360" y="139" text-anchor="middle">A</text>
<circle class="bxo" cx="394" cy="146" r="12"/>
<text class="s" x="394" y="151" text-anchor="middle">P</text>
<circle class="bxo" cx="292" cy="70" r="12"/>
<text class="s" x="292" y="75" text-anchor="middle">N</text>
<text class="s m" x="10" y="240">dashed ring: radius D(A,P) + m</text>
<text class="s mono" x="10" y="260">L = max(0, D(A,P) − D(A,N) + m)</text>
</svg>
<figcaption>The loss is zero only once the negative sits outside the ring of D(A,P) + m around the anchor.</figcaption>
</figure>

### InfoNCE and Modern Contrastive Learning

Self-supervised learning revolution — SimCLR, MoCo, CLIP — runs on **InfoNCE loss**, which extends contrastive loss to many negatives at once:

```text
L = -log(exp(sim(z, z⁺)/τ) / Σᵢ exp(sim(z, zᵢ⁻)/τ))
```

It is softmax over similarities: numerator is similarity to positive, denominator is sum of similarities to all negatives. Temperature τ controls how sharply distribution concentrates on most similar items. Lower τ makes loss pickier — clearer separation required. Higher τ is more forgiving. This loss lets CLIP match images to text and SimCLR learn visual features with no labels.

### Quantile (Pinball) Loss

Back to regression, but with twist. MSE and MAE are symmetric — overpredict by 10 and underpredict by 10 cost same. **Quantile loss** (pinball loss) breaks symmetry on purpose. For target quantile q:

```text
L_q(y, ŷ) = q × (y - ŷ)      if y > ŷ   (underprediction)
           = (1-q) × (ŷ - y)  if y ≤ ŷ   (overprediction)
```

At q = 0.5, this is MAE — symmetric penalty. At q = 0.9, underprediction costs 9 times more than overprediction, so model learns 90th percentile. Train separate models at q = 0.1 and q = 0.9, and you get prediction intervals: 80% confidence band around forecast. Modern demand forecasting, energy prediction, and financial risk models use this to produce uncertainty estimates instead of single point predictions.

### A Few More Worth Knowing

**Hinge loss** — max(0, 1 - y · f(x)) — drives Support Vector Machines. It ignores correct predictions that are already confident; loss is zero when y · f(x) ≥ 1. All attention goes to margin boundary. Result: max-margin classifier.

**Label smoothing** replaces hard one-hot targets [0, 0, 1, 0] with softened targets [0.025, 0.025, 0.925, 0.025]. Regularization trick. It stops model from becoming pathologically confident. Cross-entropy with hard labels pushes logits toward ±∞ — label smoothing caps that push and improves calibration.

**Knowledge distillation loss** combines standard cross-entropy (student vs true labels) with KL divergence (student vs teacher's soft predictions). Teacher's softened outputs carry "dark knowledge" — relationships between classes that hard labels throw away. Teacher giving 30% dog, 25% wolf, 45% cat says something about dog-wolf similarity that hard label "cat" cannot.

## The Decision Rule

After all that, practical truth: 95% of problems need one of five losses. Decision takes ten seconds:

```text
Regression, clean data         → MSE
Regression, outliers likely    → Huber (or MAE)
Binary classification          → BCE with logits
Multi-class classification     → Cross-entropy with logits
Extreme class imbalance        → Focal loss
```

Embeddings and similarity learning use contrastive or triplet loss, or InfoNCE for self-supervised pretraining. Use quantile loss when prediction intervals matter. Use hinge loss when building SVM.

If you reach for something exotic, exhaust basics first. Loss function is rarely bottleneck — data quality, model capacity, and regularization matter more in most pipelines. But when loss *is* wrong, nothing else compensates. Model optimizing wrong objective gets better and better at thing you do not care about.

## PyTorch Patterns That Keep You Safe

```python
import torch
import torch.nn.functional as F

# ── Our house prices: same three houses ──────────────────
y_true = torch.tensor([200.0, 350.0, 180.0])
y_pred = torch.tensor([210.0, 340.0, 400.0])

mse   = F.mse_loss(y_pred, y_true)                    # 16,200.0 — outlier dominates
mae   = F.l1_loss(y_pred, y_true)                      #     80.0 — outlier tamed
huber = F.huber_loss(y_pred, y_true, delta=15.0)       #  1,095.8 — compromise

# ── Binary classification: ALWAYS pass raw logits ────────
labels = torch.tensor([1.0, 0.0, 1.0])
logits = torch.tensor([3.0, -2.5, -3.5])  # raw scores BEFORE sigmoid

loss_bce = F.binary_cross_entropy_with_logits(logits, labels)

# ── Multi-class: CrossEntropyLoss expects raw logits + integer labels ──
logits_mc  = torch.randn(4, 10)
targets_mc = torch.tensor([3, 7, 0, 2])

loss_ce = F.cross_entropy(logits_mc, targets_mc)

# ── Extreme logit: this is why fused operations matter ───
z = torch.tensor([100.0])
safe = F.binary_cross_entropy_with_logits(z, torch.tensor([0.0]))
# Returns 100.0 — correct, no NaN
```

Code above captures three key patterns. Regression losses hit same data and show how each reacts to outlier. Binary and multi-class classification always get raw logits, never post-activation probabilities. Extreme logit test proves fused operation handles what separate computation cannot.

## Recall

1. For the three houses (errors +10, −10, +220), what share of the MSE comes from House C, and why so much?
2. Which noise distribution does MSE assume, and which does MAE assume? What statistic does each fit?
3. How does Huber loss combine MSE and MAE, and what does δ mean?
4. Why pass raw logits to F.binary_cross_entropy_with_logits instead of sigmoid then BCE?
5. Minimizing cross-entropy is the same as which two other operations?
6. What does the factor (1 − pₜ)^γ in focal loss do to easy and hard examples?

<details><summary>Answers</summary>

1. About 99.6% (48,400 of 48,600). Squaring makes an error of 220 not 22 but 484 times worse than an error of 10, so MSE shouts "fix the biggest mistakes first".
2. MSE = maximum likelihood under Gaussian noise; it fits the conditional mean. MAE = maximum likelihood under a Laplace distribution (heavier tails); it fits the conditional median.
3. Quadratic (0.5·error²) when |error| ≤ δ, linear (δ·(|error| − 0.5δ)) when |error| > δ. δ is your definition of an outlier: too small → MAE with extra steps, too large → MSE.
4. The fused version computes −log(sigmoid(z)) = softplus(−z) and never makes a 0.0 or 1.0 probability, so log(0) = −∞ and NaN cannot appear. Example: sigmoid(100) ≈ 1.0 in float32, then log(1 − 1.0) = −∞.
5. Maximizing likelihood and minimizing KL divergence (H(P, Q) = H(P) + D_KL(P ‖ Q), and H(P) is constant).
6. When pₜ is near 1 (easy, confident and correct) the factor is near 0, so the example adds almost nothing (with γ = 2, pₜ = 0.95 shrinks by about 400×). When pₜ is near 0 (hard) the factor stays near 1, so it is plain cross-entropy.

</details>

## Related on BackpropBytes

- [038 — Loss functions, callbacks, transforms, data pipelines](../topics/038-loss-functions-callbacks-transforms-data-pipelines.html)
- [050 — The Log-Sum-Exp Trick](../topics/050-the-log-sum-exp-trick.html)
- [121 — Softmax overflow problem, stabilizing softmax and log-space probabilities](../topics/121-softmax-overflow-problem-stabilizing.html)
- [143 — ↪ *prereq: 03 Math › Optimization, Probability & Statistics*](../topics/143-prereq-optimization-probability-statistics.html)
- [Floating point and stability](../learn/26-floating-point-and-stability.html)
