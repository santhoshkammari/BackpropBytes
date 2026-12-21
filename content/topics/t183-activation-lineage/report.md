# 183 — Activation lineage: sigmoid/tanh → ReLU → GELU/SiLU → SwiGLU

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Every layer computes `Wx + b` and then one activation. Without the activation a stack of layers collapses into a single matrix, so the activation is what buys depth its power. Its derivative is also the factor that backprop carries through that layer, and that is the tension the whole lineage is about: a nonlinearity strong enough to bend the function, but with a slope that does not kill the gradient.

Four answers, in order: **squash** (sigmoid, tanh), **rectify** (ReLU and its leaky relatives), **smooth** (GELU, SiLU), **gate** (GLU → SwiGLU). Softmax stayed at the output the whole time.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Vertical timeline of activations: 1986 to 1990 sigmoid hidden layers and softmax output, 1991 to 1994 vanishing gradient, 1998 tanh, 2010 to 2012 ReLU, 2013 to 2016 Leaky ReLU, PReLU, ELU and GELU, 2017 to 2018 Swish and SiLU, 2020 SwiGLU, 2022 onward SwiGLU in most LLM feed-forward blocks.">
<line class="gr" x1="100" y1="20" x2="100" y2="250"/>
<circle class="fa" cx="100" cy="30" r="4"/>
<text class="s m" x="90" y="34" text-anchor="end">1986–90</text>
<text class="s" x="112" y="34">sigmoid hidden layers, softmax output</text>
<circle class="fa" cx="100" cy="60" r="4"/>
<text class="s m" x="90" y="64" text-anchor="end">1991–94</text>
<text class="s" x="112" y="64">vanishing gradient proven</text>
<circle class="fa" cx="100" cy="90" r="4"/>
<text class="s m" x="90" y="94" text-anchor="end">1998</text>
<text class="s" x="112" y="94">tanh preferred over sigmoid</text>
<circle class="fa" cx="100" cy="120" r="4"/>
<text class="s m" x="90" y="124" text-anchor="end">2010–12</text>
<text class="s" x="112" y="124">ReLU: RBM, deep nets, AlexNet</text>
<circle class="fa" cx="100" cy="150" r="4"/>
<text class="s m" x="90" y="154" text-anchor="end">2013–16</text>
<text class="s" x="112" y="154">Leaky ReLU, PReLU, ELU, GELU</text>
<circle class="fa" cx="100" cy="180" r="4"/>
<text class="s m" x="90" y="184" text-anchor="end">2017–18</text>
<text class="s" x="112" y="184">Swish / SiLU</text>
<circle class="fa" cx="100" cy="210" r="4"/>
<text class="s m" x="90" y="214" text-anchor="end">2020</text>
<text class="s" x="112" y="214">SwiGLU</text>
<circle class="fa" cx="100" cy="240" r="4"/>
<text class="s m" x="90" y="244" text-anchor="end">2022–</text>
<text class="s" x="112" y="244">SwiGLU FFN in most LLMs</text>
</svg>
<figcaption>The lineage at a glance: each step keeps the previous idea and removes its worst failure mode.</figcaption>
</figure>

## 1. Sigmoid, tanh, softmax: the squashing era

### Sigmoid

σ(x) = 1 / (1 + e⁻ˣ), range (0, 1), derivative σ′(x) = σ(x)(1 − σ(x)), maximum **0.25 at x = 0**. Two properties made it the default for decades:

- It is a smooth, differentiable step, so backprop applies (the perceptron's hard step is not).
- Its output reads as a probability, which pairs with cross-entropy and a Bernoulli likelihood.

Two properties hurt it:

- **Saturation.** At x = 6, σ = 0.9975 and σ′ = 0.0025. Far from zero the curve is flat, so the gradient is nearly zero and the weights barely move. This is the "saturated unit" problem.
- **Not zero-centered.** Every output is positive, so all weight updates into a layer share the sign of the incoming error; the weights can only zig-zag toward the solution (LeCun et al. 1998, "Efficient BackProp").

### Vanishing gradients

The chain rule through L layers multiplies L Jacobians. If each has norm below 1, the product decays exponentially with depth (or with sequence length in an RNN). Hochreiter's 1991 diploma thesis analyzed it; Bengio, Simard and Frasconi (1994) made the trade-off explicit: gradient descent either cannot latch information over long spans, or it can but learns slowly.

For sigmoid the per-layer ceiling is 0.25:

- 0.25¹⁰ ≈ 9.5×10⁻⁷
- 0.25²⁰ ≈ 9.1×10⁻¹³
- 0.25⁵⁰ ≈ 7.9×10⁻³¹

Ten layers already lose six orders of magnitude. That is the reason deep nets did not train until init, normalization, residuals and better activations arrived.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A chain of layer gradients, each multiplied by at most 0.25. Ten layers give about 9.5e-7, fifty layers about 7.9e-31, while an active ReLU keeps a factor of 1.">
<defs><marker id="r183a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one slope per layer, multiplied</text>
<rect class="bx" x="20" y="40" width="80" height="40" rx="6"/>
<text class="mono s" x="60" y="65" text-anchor="middle">∂L/∂a₁₀</text>
<rect class="bx" x="140" y="40" width="80" height="40" rx="6"/>
<text class="mono s" x="180" y="65" text-anchor="middle">∂L/∂a₉</text>
<rect class="bx" x="260" y="40" width="80" height="40" rx="6"/>
<text class="mono s" x="300" y="65" text-anchor="middle">…</text>
<rect class="bx" x="380" y="40" width="80" height="40" rx="6"/>
<text class="mono s" x="420" y="65" text-anchor="middle">∂L/∂a₁</text>
<path class="ln" d="M100,60 H140" marker-end="url(#r183a)"/>
<path class="ln" d="M220,60 H260" marker-end="url(#r183a)"/>
<path class="ln" d="M340,60 H380" marker-end="url(#r183a)"/>
<text class="s wa" x="120" y="34" text-anchor="middle">×0.25</text>
<text class="s wa" x="240" y="34" text-anchor="middle">×0.25</text>
<text class="s wa" x="360" y="34" text-anchor="middle">×0.25</text>
<text class="s wa" x="20" y="120">10 sigmoid layers: 0.25¹⁰ ≈ 9.5×10⁻⁷</text>
<text class="s wa" x="20" y="145">50 sigmoid layers: 0.25⁵⁰ ≈ 7.9×10⁻³¹</text>
<text class="s ok" x="20" y="180">ReLU, unit active: slope 1, product stays 1</text>
</svg>
<figcaption>Each layer multiplies the gradient by its local slope; with sigmoid the product collapses with depth.</figcaption>
</figure>

### Tanh

tanh(x) = 2σ(2x) − 1, range (−1, 1), derivative 1 − tanh²(x), maximum **1 at x = 0**.

- Zero-centered output, which is exactly what LeCun et al. 1998 ask for: it keeps the updates from all sharing one sign.
- The derivative ceiling is 1 instead of 0.25, so the depth product is less brutal.
- It still saturates: tanh′(6) ≈ 2.5×10⁻⁵, so the extreme regions still kill the gradient.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two panels. Top: the sigmoid curve rising from 0 to 1, with its derivative drawn as a bell that peaks at 0.25. Bottom: tanh rising from minus 1 to 1, with its derivative peaking at 1.">
<text class="h" x="40" y="22">sigmoid</text>
<line class="gr" x1="40" y1="130" x2="440" y2="130"/>
<line class="gr" x1="240" y1="30" x2="240" y2="130"/>
<path class="la" d="M40.0,129.8 L44.4,129.7 L48.9,129.7 L53.3,129.6 L57.8,129.6 L62.2,129.5 L66.7,129.5 L71.1,129.4 L75.6,129.3 L80.0,129.2 L84.4,129.1 L88.9,128.9 L93.3,128.8 L97.8,128.6 L102.2,128.4 L106.7,128.2 L111.1,128.0 L115.6,127.7 L120.0,127.3 L124.4,127.0 L128.9,126.6 L133.3,126.1 L137.8,125.5 L142.2,124.9 L146.7,124.3 L151.1,123.5 L155.6,122.6 L160.0,121.7 L164.4,120.6 L168.9,119.4 L173.3,118.1 L177.8,116.6 L182.2,115.0 L186.7,113.2 L191.1,111.3 L195.6,109.1 L200.0,106.9 L204.4,104.4 L208.9,101.8 L213.3,99.0 L217.8,96.1 L222.2,93.0 L226.7,89.9 L231.1,86.6 L235.6,83.3 L240.0,80.0 L244.4,76.7 L248.9,73.4 L253.3,70.1 L257.8,67.0 L262.2,63.9 L266.7,61.0 L271.1,58.2 L275.6,55.6 L280.0,53.1 L284.4,50.9 L288.9,48.7 L293.3,46.8 L297.8,45.0 L302.2,43.4 L306.7,41.9 L311.1,40.6 L315.6,39.4 L320.0,38.3 L324.4,37.4 L328.9,36.5 L333.3,35.7 L337.8,35.1 L342.2,34.5 L346.7,33.9 L351.1,33.4 L355.6,33.0 L360.0,32.7 L364.4,32.3 L368.9,32.0 L373.3,31.8 L377.8,31.6 L382.2,31.4 L386.7,31.2 L391.1,31.1 L395.6,30.9 L400.0,30.8 L404.4,30.7 L408.9,30.6 L413.3,30.5 L417.8,30.5 L422.2,30.4 L426.7,30.4 L431.1,30.3 L435.6,30.3 L440.0,30.2"/>
<path class="lw" d="M40.0,129.0 L44.4,128.9 L48.9,128.7 L53.3,128.5 L57.8,128.3 L62.2,128.1 L66.7,127.8 L71.1,127.5 L75.6,127.2 L80.0,126.8 L84.4,126.3 L88.9,125.8 L93.3,125.2 L97.8,124.5 L102.2,123.8 L106.7,122.9 L111.1,122.0 L115.6,120.9 L120.0,119.6 L124.4,118.3 L128.9,116.7 L133.3,114.9 L137.8,113.0 L142.2,110.8 L146.7,108.4 L151.1,105.7 L155.6,102.7 L160.0,99.5 L164.4,96.0 L168.9,92.1 L173.3,88.0 L177.8,83.6 L182.2,79.0 L186.7,74.1 L191.1,69.1 L195.6,64.0 L200.0,58.8 L204.4,53.8 L208.9,49.0 L213.3,44.4 L217.8,40.3 L222.2,36.8 L226.7,33.9 L231.1,31.8 L235.6,30.4 L240.0,30.0 L244.4,30.4 L248.9,31.8 L253.3,33.9 L257.8,36.8 L262.2,40.3 L266.7,44.4 L271.1,49.0 L275.6,53.8 L280.0,58.8 L284.4,64.0 L288.9,69.1 L293.3,74.1 L297.8,79.0 L302.2,83.6 L306.7,88.0 L311.1,92.1 L315.6,96.0 L320.0,99.5 L324.4,102.7 L328.9,105.7 L333.3,108.4 L337.8,110.8 L342.2,113.0 L346.7,114.9 L351.1,116.7 L355.6,118.3 L360.0,119.6 L364.4,120.9 L368.9,122.0 L373.3,122.9 L377.8,123.8 L382.2,124.5 L386.7,125.2 L391.1,125.8 L395.6,126.3 L400.0,126.8 L404.4,127.2 L408.9,127.5 L413.3,127.8 L417.8,128.1 L422.2,128.3 L426.7,128.5 L431.1,128.7 L435.6,128.9 L440.0,129.0"/>
<circle class="fa" cx="240" cy="30" r="3"/>
<text class="s m" x="248" y="26">max 0.25</text>
<line class="la" x1="330" y1="18" x2="360" y2="18"/>
<text class="s" x="366" y="22">σ</text>
<line class="lw" x1="390" y1="18" x2="420" y2="18"/>
<text class="s" x="426" y="22">σ′</text>
<text class="s m" x="40" y="146">−6</text>
<text class="s m" x="240" y="146" text-anchor="middle">0</text>
<text class="s m" x="440" y="146" text-anchor="end">6</text>
<text class="h" x="40" y="182">tanh</text>
<line class="gr" x1="40" y1="290" x2="440" y2="290"/>
<line class="gr" x1="240" y1="190" x2="240" y2="290"/>
<path class="la" d="M40.0,290.0 L44.4,290.0 L48.9,290.0 L53.3,290.0 L57.8,290.0 L62.2,290.0 L66.7,290.0 L71.1,290.0 L75.6,290.0 L80.0,290.0 L84.4,290.0 L88.9,290.0 L93.3,290.0 L97.8,290.0 L102.2,290.0 L106.7,290.0 L111.1,290.0 L115.6,289.9 L120.0,289.9 L124.4,289.9 L128.9,289.9 L133.3,289.8 L137.8,289.8 L142.2,289.7 L146.7,289.6 L151.1,289.5 L155.6,289.4 L160.0,289.2 L164.4,288.9 L168.9,288.6 L173.3,288.2 L177.8,287.7 L182.2,287.0 L186.7,286.1 L191.1,284.9 L195.6,283.5 L200.0,281.7 L204.4,279.4 L208.9,276.6 L213.3,273.2 L217.8,269.1 L222.2,264.4 L226.7,259.0 L231.1,253.0 L235.6,246.6 L240.0,240.0 L244.4,233.4 L248.9,227.0 L253.3,221.0 L257.8,215.6 L262.2,210.9 L266.7,206.8 L271.1,203.4 L275.6,200.6 L280.0,198.3 L284.4,196.5 L288.9,195.1 L293.3,193.9 L297.8,193.0 L302.2,192.3 L306.7,191.8 L311.1,191.4 L315.6,191.1 L320.0,190.8 L324.4,190.6 L328.9,190.5 L333.3,190.4 L337.8,190.3 L342.2,190.2 L346.7,190.2 L351.1,190.1 L355.6,190.1 L360.0,190.1 L364.4,190.1 L368.9,190.0 L373.3,190.0 L377.8,190.0 L382.2,190.0 L386.7,190.0 L391.1,190.0 L395.6,190.0 L400.0,190.0 L404.4,190.0 L408.9,190.0 L413.3,190.0 L417.8,190.0 L422.2,190.0 L426.7,190.0 L431.1,190.0 L435.6,190.0 L440.0,190.0"/>
<path class="lo" d="M40.0,290.0 L44.4,290.0 L48.9,290.0 L53.3,290.0 L57.8,290.0 L62.2,290.0 L66.7,290.0 L71.1,290.0 L75.6,290.0 L80.0,290.0 L84.4,290.0 L88.9,290.0 L93.3,289.9 L97.8,289.9 L102.2,289.9 L106.7,289.9 L111.1,289.8 L115.6,289.8 L120.0,289.7 L124.4,289.6 L128.9,289.5 L133.3,289.3 L137.8,289.1 L142.2,288.9 L146.7,288.5 L151.1,288.1 L155.6,287.5 L160.0,286.8 L164.4,285.8 L168.9,284.5 L173.3,282.9 L177.8,280.9 L182.2,278.3 L186.7,274.9 L191.1,270.8 L195.6,265.7 L200.0,259.5 L204.4,252.1 L208.9,243.6 L213.3,234.1 L217.8,224.0 L222.2,213.8 L226.7,204.4 L231.1,196.8 L235.6,191.8 L240.0,190.0 L244.4,191.8 L248.9,196.8 L253.3,204.4 L257.8,213.8 L262.2,224.0 L266.7,234.1 L271.1,243.6 L275.6,252.1 L280.0,259.5 L284.4,265.7 L288.9,270.8 L293.3,274.9 L297.8,278.3 L302.2,280.9 L306.7,282.9 L311.1,284.5 L315.6,285.8 L320.0,286.8 L324.4,287.5 L328.9,288.1 L333.3,288.5 L337.8,288.9 L342.2,289.1 L346.7,289.3 L351.1,289.5 L355.6,289.6 L360.0,289.7 L364.4,289.8 L368.9,289.8 L373.3,289.9 L377.8,289.9 L382.2,289.9 L386.7,289.9 L391.1,290.0 L395.6,290.0 L400.0,290.0 L404.4,290.0 L408.9,290.0 L413.3,290.0 L417.8,290.0 L422.2,290.0 L426.7,290.0 L431.1,290.0 L435.6,290.0 L440.0,290.0"/>
<circle class="fo" cx="240" cy="190" r="3"/>
<text class="s m" x="248" y="186">max 1</text>
<line class="la" x1="330" y1="178" x2="360" y2="178"/>
<text class="s" x="366" y="182">tanh</text>
<line class="lo" x1="390" y1="178" x2="420" y2="178"/>
<text class="s" x="426" y="182">tanh′</text>
<text class="s m" x="40" y="306">−6</text>
<text class="s m" x="240" y="306" text-anchor="middle">0</text>
<text class="s m" x="440" y="306" text-anchor="end">6</text>
</svg>
<figcaption>Both squashing functions have a bell-shaped derivative: full slope at zero, nothing at the edges.</figcaption>
</figure>

### Softmax: the output that never left

For multiclass outputs, softmax turns logits z into a distribution: softmax(z)ᵢ = e^{zᵢ} / Σⱼ e^{zⱼ}. Bridle (1990) gave its probabilistic interpretation. Three facts worth keeping:

- **Shift invariant:** softmax(z + c) = softmax(z). That is why the stable implementation subtracts the max before exponentiating.
- **Paired with cross-entropy**, the gradient w.r.t. the logits is exactly `p − y` (prediction minus one-hot target), which is why the output layer stays softmax even after ReLU replaced everything else.
- Example: logits [2.0, 1.0, 0.1] → [0.659, 0.242, 0.099].

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Softmax of logits 2.0, 1.0 and 0.1: each is exponentiated, normalized, and drawn as bars of 0.659, 0.242 and 0.099. Subtracting the max first gives the same result without overflow.">
<defs><marker id="r183c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">softmax(z) = eᶻ / Σ eᶻ</text>
<rect class="bx" x="20" y="33" width="60" height="30" rx="4"/>
<text class="mono s" x="50" y="53" text-anchor="middle">2.0</text>
<path class="ln" d="M80,48 H110" marker-end="url(#r183c)"/>
<rect class="bxa" x="110" y="33" width="184.5" height="30" rx="4"/>
<text class="s m" x="302" y="53">0.659</text>
<rect class="bx" x="20" y="78" width="60" height="30" rx="4"/>
<text class="mono s" x="50" y="98" text-anchor="middle">1.0</text>
<path class="ln" d="M80,93 H110" marker-end="url(#r183c)"/>
<rect class="bxa" x="110" y="78" width="67.8" height="30" rx="4"/>
<text class="s m" x="186" y="98">0.242</text>
<rect class="bx" x="20" y="123" width="60" height="30" rx="4"/>
<text class="mono s" x="50" y="143" text-anchor="middle">0.1</text>
<path class="ln" d="M80,138 H110" marker-end="url(#r183c)"/>
<rect class="bxa" x="110" y="123" width="27.7" height="30" rx="4"/>
<text class="s m" x="146" y="143">0.099</text>
<text class="s m" x="20" y="182">subtract the max first: [0, −1, −1.9]</text>
<text class="s m" x="20" y="200">same three numbers, no overflow</text>
</svg>
<figcaption>Softmax normalizes the exponentiated logits; the bar lengths are the output probabilities.</figcaption>
</figure>

## 2. ReLU: the rectifier

ReLU(x) = max(0, x). Derivative 1 for x &gt; 0 and 0 for x &lt; 0 (undefined at 0; frameworks pick a side).

Nair and Hinton (2010) used rectified units in RBMs. Glorot, Bordes and Bengio (2011) is the paper that made them mainstream for deep supervised nets:

- The hard non-linearity creates **sparse representations with true zeros**, which suits naturally sparse data.
- Deep rectifier nets matched or beat tanh nets **without unsupervised pre-training**.
- Sparsity measured on real datasets: **83.4% zeros on MNIST** with an L1 penalty, **72.0% on CIFAR-10**, 68.0% on NISTP, 73.8% on NORB. After a uniform init, roughly half the units are already zero.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Fraction of zero activations in ReLU networks: about 50 percent after uniform initialization, 83.4 on MNIST with L1, 72.0 on CIFAR-10, 68.0 on NISTP, 73.8 on NORB.">
<rect class="bxa" x="160" y="20" width="140" height="24"/>
<text class="s" x="20" y="37">uniform init</text>
<text class="s m" x="306" y="37">50%</text>
<rect class="bxa" x="160" y="55" width="233.5" height="24"/>
<text class="s" x="20" y="72">MNIST + L1</text>
<text class="s m" x="399.5" y="72">83.4%</text>
<rect class="bxa" x="160" y="90" width="201.6" height="24"/>
<text class="s" x="20" y="107">CIFAR-10</text>
<text class="s m" x="367.6" y="107">72.0%</text>
<rect class="bxa" x="160" y="125" width="190.4" height="24"/>
<text class="s" x="20" y="142">NISTP</text>
<text class="s m" x="356.4" y="142">68.0%</text>
<rect class="bxa" x="160" y="160" width="206.6" height="24"/>
<text class="s" x="20" y="177">NORB</text>
<text class="s m" x="372.6" y="177">73.8%</text>
<text class="s m" x="160" y="205">0%</text>
<text class="s m" x="440" y="205" text-anchor="end">100% of units</text>
</svg>
<figcaption>Glorot et al. 2011: rectifier networks are genuinely sparse, and the fraction of dead-zero units is high.</figcaption>
</figure>

AlexNet (Krizhevsky, Sutskever and Hinton, 2012) used "non-saturating neurons" and reported reaching 25% training error about **six times faster** than with saturating tanh units. The reasons usually given: the positive half has slope exactly 1 (no shrinking factor), the computation is a compare, and the zeros are sparse and cheap.

### Dying ReLU

If a unit's pre-activation is negative for every input, its output is 0 and its gradient is 0, so its weights never move again. A large negative bias or one big gradient step can do it. Lu et al. (2018) showed the output activation probability is usually below 0.5 at convergence, decreases with depth, and that units can die regardless of initialization.

<figure class="dg">
<svg viewBox="0 0 480 140" role="img" aria-label="A dead ReLU: pre-activation always negative, output 0, gradient 0, and the weights never update. Leaky ReLU keeps a 0.01 slope and PReLU learns it.">
<defs><marker id="r183b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="20" y="20" width="130" height="36" rx="6"/>
<text class="mono s" x="85" y="43" text-anchor="middle">z &lt; 0 always</text>
<path class="ln" d="M150,38 H180" marker-end="url(#r183b)"/>
<rect class="bx" x="180" y="20" width="110" height="36" rx="6"/>
<text class="mono s" x="235" y="43" text-anchor="middle">a = 0</text>
<path class="ln" d="M290,38 H320" marker-end="url(#r183b)"/>
<rect class="bx" x="320" y="20" width="140" height="36" rx="6"/>
<text class="mono s" x="390" y="43" text-anchor="middle">∂L/∂w = 0</text>
<path class="ln dash" d="M390,56 V88 H85 V60" marker-end="url(#r183b)"/>
<text class="s wa" x="237" y="82" text-anchor="middle">w never updates</text>
<text class="s ok" x="20" y="122">Leaky ReLU keeps a 0.01 slope; PReLU learns the slope</text>
</svg>
<figcaption>The dead-unit loop: no output means no gradient, and no gradient means the unit stays dead.</figcaption>
</figure>

The fixes all give the negative side a slope:

- **Leaky ReLU** (Maas, Hannun and Ng, 2013): max(αx, x) with α = 0.01. Their acoustic model got a 2% absolute WER reduction over sigmoid units, and the leaky slope is more robust to noise.
- **PReLU** (He et al., 2015): the slope αᵢ is learned per channel, initialized at 0.25. Combined with a He-initialization and batch norm, the network passed human-level top-5 on ImageNet; on their smaller model PReLU gained +1.2% top-1 over ReLU.
- **ELU** (Clevert, Unterthiner and Hochreiter, 2016): x for x &gt; 0, α(eˣ − 1) for x ≤ 0 (α = 1 by default). The negative saturation pushes mean activations toward zero, which speeds learning like a cheap normalization. CIFAR-100 mean test error: 28.75% versus 31.56% for ReLU.

## 3. Smooth: GELU and SiLU

ReLU's corner is the last hard edge. Two smooth replacements became the default in transformers:

**GELU** (Hendrycks and Gimpel, 2016): GELU(x) = x·Φ(x), where Φ is the standard normal CDF. Instead of gating by sign, it weights the input by how likely a standard normal is to fall below it. It is the expected output of a stochastic regularizer that randomly applies the identity or zero map, which links it to dropout and zoneout. Properties:

- Non-monotonic, with a **minimum −0.170 at x ≈ −0.7518**.
- Derivative Φ(x) + xφ(x), ranging roughly from −0.1289 to 1.1289.
- Tanh approximation: 0.5x(1 + tanh[√(2/π)(x + 0.044715x³)]), max error ≈ 4.7×10⁻⁴; sigmoid approximation xσ(1.702x).
- Used in BERT, GPT-2, GPT-3 and ViT.

**SiLU / Swish** (Elfwing et al., 2018; Ramachandran et al., 2017): SiLU(x) = x·σ(x) = Swish with β = 1. Ramachandran et al. found it by searching over function space; Elfwing et al. proposed it for reinforcement learning. Properties:

- Non-monotonic, with a **minimum −0.278 at x ≈ −1.2785**.
- Self-gated: the same input decides how much of itself passes.
- As β → ∞, Swish becomes ReLU; as β → 0 it becomes x/2. It interpolates between a linear function and ReLU.
- Used in EfficientNet and YOLO, and as the gate inside SwiGLU.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="ReLU, Leaky ReLU, GELU and SiLU near zero. ReLU is a hard corner, Leaky ReLU keeps a small negative slope, GELU and SiLU are smooth and dip below zero.">
<line class="gr" x1="40" y1="220" x2="440" y2="220"/>
<line class="gr" x1="240" y1="30" x2="240" y2="250"/>
<path class="ln" d="M40,220 H240 L440,40"/>
<path class="ln dash" d="M40,238 L240,220 L440,40"/>
<path class="la" d="M40.0,220.2 L44.0,220.3 L48.0,220.3 L52.0,220.4 L56.0,220.5 L60.0,220.6 L64.0,220.7 L68.0,220.8 L72.0,220.9 L76.0,221.0 L80.0,221.2 L84.0,221.4 L88.0,221.5 L92.0,221.8 L96.0,222.0 L100.0,222.3 L104.0,222.5 L108.0,222.8 L112.0,223.2 L116.0,223.5 L120.0,223.9 L124.0,224.3 L128.0,224.7 L132.0,225.1 L136.0,225.6 L140.0,226.0 L144.0,226.5 L148.0,226.9 L152.0,227.4 L156.0,227.8 L160.0,228.3 L164.0,228.7 L168.0,229.1 L172.0,229.4 L176.0,229.7 L180.0,229.9 L184.0,230.1 L188.0,230.2 L192.0,230.2 L196.0,230.1 L200.0,229.9 L204.0,229.5 L208.0,229.1 L212.0,228.5 L216.0,227.8 L220.0,226.9 L224.0,225.8 L228.0,224.6 L232.0,223.3 L236.0,221.7 L240.0,220.0 L244.0,218.1 L248.0,216.1 L252.0,213.8 L256.0,211.4 L260.0,208.9 L264.0,206.2 L268.0,203.3 L272.0,200.3 L276.0,197.1 L280.0,193.9 L284.0,190.5 L288.0,187.0 L292.0,183.4 L296.0,179.7 L300.0,175.9 L304.0,172.1 L308.0,168.2 L312.0,164.3 L316.0,160.3 L320.0,156.3 L324.0,152.2 L328.0,148.2 L332.0,144.1 L336.0,140.1 L340.0,136.0 L344.0,132.0 L348.0,127.9 L352.0,123.9 L356.0,119.9 L360.0,115.9 L364.0,111.9 L368.0,108.0 L372.0,104.0 L376.0,100.1 L380.0,96.3 L384.0,92.4 L388.0,88.6 L392.0,84.7 L396.0,81.0 L400.0,77.2 L404.0,73.4 L408.0,69.7 L412.0,66.0 L416.0,62.3 L420.0,58.6 L424.0,54.9 L428.0,51.2 L432.0,47.5 L436.0,43.9 L440.0,40.2"/>
<path class="lo" d="M40.0,228.5 L44.0,228.9 L48.0,229.2 L52.0,229.5 L56.0,229.9 L60.0,230.2 L64.0,230.6 L68.0,230.9 L72.0,231.3 L76.0,231.6 L80.0,232.0 L84.0,232.3 L88.0,232.7 L92.0,233.0 L96.0,233.4 L100.0,233.7 L104.0,234.1 L108.0,234.4 L112.0,234.7 L116.0,235.0 L120.0,235.3 L124.0,235.6 L128.0,235.8 L132.0,236.1 L136.0,236.3 L140.0,236.4 L144.0,236.5 L148.0,236.6 L152.0,236.7 L156.0,236.7 L160.0,236.7 L164.0,236.6 L168.0,236.4 L172.0,236.2 L176.0,235.9 L180.0,235.6 L184.0,235.2 L188.0,234.7 L192.0,234.1 L196.0,233.5 L200.0,232.8 L204.0,231.9 L208.0,231.0 L212.0,230.0 L216.0,228.9 L220.0,227.7 L224.0,226.3 L228.0,224.9 L232.0,223.4 L236.0,221.7 L240.0,220.0 L244.0,218.1 L248.0,216.2 L252.0,214.1 L256.0,211.9 L260.0,209.7 L264.0,207.3 L268.0,204.8 L272.0,202.2 L276.0,199.5 L280.0,196.8 L284.0,193.9 L288.0,190.9 L292.0,187.9 L296.0,184.8 L300.0,181.6 L304.0,178.3 L308.0,175.0 L312.0,171.6 L316.0,168.2 L320.0,164.7 L324.0,161.1 L328.0,157.5 L332.0,153.8 L336.0,150.1 L340.0,146.4 L344.0,142.7 L348.0,138.9 L352.0,135.0 L356.0,131.2 L360.0,127.3 L364.0,123.4 L368.0,119.5 L372.0,115.6 L376.0,111.7 L380.0,107.7 L384.0,103.8 L388.0,99.8 L392.0,95.9 L396.0,91.9 L400.0,88.0 L404.0,84.0 L408.0,80.1 L412.0,76.1 L416.0,72.2 L420.0,68.2 L424.0,64.3 L428.0,60.3 L432.0,56.4 L436.0,52.5 L440.0,48.5"/>
<circle class="fa" cx="189.9" cy="230.2" r="3"/>
<circle class="fo" cx="154.8" cy="236.7" r="3"/>
<line class="la" x1="50" y1="30" x2="80" y2="30"/>
<text class="s" x="86" y="34">GELU</text>
<line class="lo" x1="50" y1="52" x2="80" y2="52"/>
<text class="s" x="86" y="56">SiLU</text>
<line class="ln" x1="50" y1="74" x2="80" y2="74"/>
<text class="s" x="86" y="78">ReLU</text>
<line class="ln dash" x1="50" y1="96" x2="80" y2="96"/>
<text class="s" x="86" y="100">Leaky ReLU, α = 0.1</text>
<text class="s m" x="40" y="236">−3</text>
<text class="s m" x="240" y="236" text-anchor="middle">0</text>
<text class="s m" x="440" y="236" text-anchor="end">3</text>
<text class="s m" x="232" y="44" text-anchor="end">3</text>
<text class="s m" x="232" y="160" text-anchor="end">1</text>
<text class="s m" x="232" y="224" text-anchor="end">0</text>
</svg>
<figcaption>Near zero: GELU and SiLU round off ReLU's corner and dip below zero before rising; the dots mark their minima.</figcaption>
</figure>

## 4. Gated: GLU → SwiGLU

The Gated Linear Unit (Dauphin et al., 2017) multiplies a linear projection by a sigmoid gate of another projection:

GLU(x, W, V, b, c) = σ(xW + b) ⊗ (xV + c)

The gate decides how much of each feature passes, which was motivated by controlling information flow and easing vanishing gradients in language models.

Shazeer (2020) swapped the sigmoid for other activations and got a family:

- ReGLU: max(0, xW) ⊗ xV
- GEGLU: GELU(xW) ⊗ xV
- **SwiGLU: Swish₁(xW) ⊗ xV**

On T5-base, with the hidden width reduced so every variant has the same parameter count, held-out log-perplexity at 524,288 steps:

| FFN | held-out log-perplexity |
|---|---|
| ReLU | 1.677 |
| GELU | 1.679 |
| Swish | 1.683 |
| GEGLU | 1.633 |
| **SwiGLU** | **1.636** |

The gated variants win clearly. The cost is one extra matrix, so implementations shrink the hidden width:

- Standard FFN: two matrices d×4d → 8d² parameters.
- SwiGLU: three matrices d×h → 3dh. Set 3dh = 8d² and h = 8d/3.
- PaLM kept h = 4d (more parameters, better quality); Llama used h = 8/3·d (Llama-7B: d = 4096, d_ff = 11008).

Today SwiGLU is the standard feed-forward in Llama, PaLM, Mistral, Qwen and DeepSeek, while GELU remains common in vision transformers and non-gated blocks.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="SwiGLU block: the input goes to two up-projections, the gate passes through SiLU, both are multiplied element-wise, then a down-projection returns to the model width.">
<defs><marker id="r183d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="180" y="12" width="120" height="28" rx="6"/>
<text class="mono s" x="240" y="31" text-anchor="middle">x (B,T,d)</text>
<path class="ln" d="M240,40 V54"/>
<path class="ln" d="M100,54 H380"/>
<path class="ln" d="M100,54 V62"/>
<path class="ln" d="M380,54 V62"/>
<rect class="bxa" x="40" y="62" width="120" height="32" rx="6"/>
<text class="mono s" x="100" y="83" text-anchor="middle">xW (B,T,h)</text>
<rect class="bx" x="320" y="62" width="120" height="32" rx="6"/>
<text class="mono s" x="380" y="83" text-anchor="middle">xV (B,T,h)</text>
<path class="ln" d="M100,94 V110" marker-end="url(#r183d)"/>
<rect class="bxo" x="40" y="110" width="120" height="30" rx="6"/>
<text class="mono s" x="100" y="130" text-anchor="middle">SiLU</text>
<path class="ln" d="M100,140 V160 H380 V94"/>
<path class="ln" d="M240,160 V169" marker-end="url(#r183d)"/>
<circle class="bx" cx="240" cy="185" r="16"/>
<text class="h" x="240" y="191" text-anchor="middle">×</text>
<path class="ln" d="M240,201 V215" marker-end="url(#r183d)"/>
<rect class="bx" x="180" y="215" width="120" height="30" rx="6"/>
<text class="mono s" x="240" y="235" text-anchor="middle">W₂ (h→d)</text>
<path class="ln" d="M240,245 V265" marker-end="url(#r183d)"/>
<rect class="bxa" x="180" y="265" width="120" height="28" rx="6"/>
<text class="mono s" x="240" y="284" text-anchor="middle">y (B,T,d)</text>
</svg>
<figcaption>The SwiGLU feed-forward: gate path through SiLU, value path untouched, element-wise product, down-projection.</figcaption>
</figure>

## Comparison table

| Activation | Formula | Range | Max slope | Negative side | Lives in |
|---|---|---|---|---|---|
| Sigmoid | 1/(1+e⁻ˣ) | (0, 1) | 0.25 | no | output layer, gates |
| Tanh | (eˣ − e⁻ˣ)/(eˣ + e⁻ˣ) | (−1, 1) | 1 | yes | old hidden layers, RNNs |
| Softmax | eᶻⁱ / Σⱼ eᶻʲ | (0, 1), sums to 1 | n/a | no | multiclass output |
| ReLU | max(0, x) | [0, ∞) | 1 | no (0) | CNNs, transformers |
| Leaky ReLU | max(αx, x), α = 0.01 | (−∞, ∞) | 1 | yes (α) | GANs, older conv nets |
| PReLU | max(αᵢx, x), αᵢ learned | (−∞, ∞) | 1 | yes | vision |
| ELU | x or α(eˣ − 1) | (−α, ∞) | 1 | yes | pre-norm conv nets |
| GELU | xΦ(x) | [−0.170, ∞) | 1.129 | yes | BERT, GPT-2/3, ViT |
| SiLU | xσ(x) | [−0.278, ∞) | 1.100 | yes | EfficientNet, SwiGLU gate |
| SwiGLU | SiLU(xW) ⊗ xV | n/a | n/a | yes | Llama, PaLM, Mistral, Qwen |

## Recall

1. Why not just stack linear layers?
2. What is the derivative ceiling of sigmoid, and what does it do to a 10-layer net?
3. Why did ReLU beat tanh in AlexNet?
4. What does the gate in SwiGLU add over a plain FFN?

<details><summary>Answers</summary>

1. A composition of linear maps is one linear map, so the network could only represent linear functions regardless of depth. The activation is what makes depth meaningful.
2. σ′ ≤ 0.25, so ten layers multiply the gradient by at most 0.25¹⁰ ≈ 9.5×10⁻⁷; the early layers get almost no signal and stop learning.
3. The positive half has slope exactly 1 instead of ≤ 1 and never saturates, and the zeros are sparse and cheap to compute. AlexNet reached 25% training error about six times faster than with tanh.
4. The element-wise gate lets each feature scale the value path multiplicatively (input-dependent, not a fixed curve), which raises quality at the same parameter budget: T5-base held-out log-perplexity 1.636 for SwiGLU versus 1.677 for ReLU.

</details>

## Sources

- Hochreiter, J. (1991). *Untersuchungen zu dynamischen neuronalen Netzen* (diploma thesis). https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf
- Bengio, Y., Simard, P., Frasconi, P. (1994). *Learning long-term dependencies with gradient descent is difficult*. IEEE Trans. Neural Networks 5(2). https://doi.org/10.1109/72.279181
- LeCun, Y., Bottou, L., Orr, G., Müller, K.-R. (1998). *Efficient BackProp*. https://doi.org/10.1007/3-540-49430-8_2
- Bridle, J. (1990). *Probabilistic interpretation of feedforward classification network outputs*. https://doi.org/10.1007/978-3-642-76153-9_28
- Nair, V., Hinton, G. (2010). *Rectified Linear Units Improve Restricted Boltzmann Machines*. https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf
- Glorot, X., Bordes, A., Bengio, Y. (2011). *Deep Sparse Rectifier Neural Networks*. http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
- Krizhevsky, A., Sutskever, I., Hinton, G. (2012). *ImageNet Classification with Deep Convolutional Neural Networks*. https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf
- Maas, A., Hannun, A., Ng, A. (2013). *Rectifier Nonlinearities Improve Neural Network Acoustic Models*. https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf
- He, K. et al. (2015). *Delving Deep into Rectifiers: PReLU*. https://arxiv.org/abs/1502.01852
- Clevert, D.-A., Unterthiner, T., Hochreiter, S. (2016). *ELU*. https://arxiv.org/abs/1511.07289
- Hendrycks, D., Gimpel, K. (2016). *Gaussian Error Linear Units (GELU)*. https://arxiv.org/abs/1606.08415
- Ramachandran, P., Zoph, B., Le, Q. (2017). *Searching for Activation Functions (Swish)*. https://arxiv.org/abs/1710.05941
- Elfwing, S., Uchibe, E., Doya, K. (2018). *Sigmoid-weighted linear units (SiLU)*. https://arxiv.org/abs/1702.03118
- Dauphin, Y. et al. (2017). *Language Modeling with Gated Convolutional Networks (GLU)*. https://arxiv.org/abs/1612.08083
- Shazeer, N. (2020). *GLU Variants Improve Transformer (SwiGLU)*. https://arxiv.org/abs/2002.05202
- Lu, L. et al. (2018). *Why ReLU Units Sometimes Die*. https://arxiv.org/abs/1812.05981
