# 089 — The Bigger Picture: Why ML Speaks Information Theory

**Part:** 03 Mathematical Foundations
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

This is the door into the Information Theory section. On the other side are entropy, cross-entropy, KL divergence, mutual information, the data processing inequality, the information bottleneck, source coding, channel capacity and error-correcting codes. Every one of those words already appears somewhere in an ML codebase: `CrossEntropyLoss`, a `kl_div` term in a VAE or an RLHF objective, `mutual_info_classif`, a perplexity number in a language-model log, a quantization step.

The claim of this note is that they are not a bag of separate tricks. They are one accounting system with one unit (bits, or nats), and the sentence that holds the system together is **learning is compression**: a model that fits the data well is a short code for it. Each quantity below is a different line of that bill.

## The one idea: learning is compression

A probability model `q` over outcomes is a code. The code length for an outcome `x` is `−log₂ q(x)` bits: likely outcomes get short codewords, unlikely ones get long ones. This is not a metaphor. Given `q`, arithmetic coding turns a stream of outcomes into a bitstream whose length is essentially `−Σ log₂ q(x)` (plus a constant), and given a compressor you can recover a predictor. That equivalence is the reason the rest of the section matters.

Average the code length over the data and you get **cross-entropy**. The best any code can do on data drawn from `P` is `H(P)`, the **entropy**. The gap between your code and the best code is **KL divergence**. So "train the model" and "shorten the code" are the same instruction.

**Minimum Description Length** (MDL) makes the trade-off explicit. To describe a dataset you must send the model *and* the data given the model:

`L(data) = L(model) + L(data | model)`

A one-parameter model is cheap to describe but leaves the data expensive; a million-parameter model can nail the data but you pay a million parameters first. The best model minimizes the sum, which is exactly the bias-variance trade-off written in bits. Regularization, pruning, dropout and weight decay are all ways of making `L(model)` smaller.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Sketch of the MDL trade-off. Model bits rise with complexity, data bits given the model fall, and the total is a U-curve whose minimum is the shortest description, marked best model.">
<defs><marker id="r89mdla" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Learning is compression</text>
<path class="ln" d="M70,270 H430" marker-end="url(#r89mdla)"/>
<path class="ln" d="M70,270 V60" marker-end="url(#r89mdla)"/>
<text class="s m" x="430" y="290" text-anchor="end">model complexity →</text>
<text class="s m" x="62" y="54" text-anchor="end">bits</text>
<polyline class="ln dash" points="70.0,250.0 79.0,247.0 88.0,244.0 97.0,241.0 106.0,238.0 115.0,235.0 124.0,232.0 133.0,229.0 142.0,226.0 151.0,223.0 160.0,220.0 169.0,217.0 178.0,214.0 187.0,211.0 196.0,208.0 205.0,205.0 214.0,202.0 223.0,199.0 232.0,196.0 241.0,193.0 250.0,190.0 259.0,187.0 268.0,184.0 277.0,181.0 286.0,178.0 295.0,175.0 304.0,172.0 313.0,169.0 322.0,166.0 331.0,163.0 340.0,160.0 349.0,157.0 358.0,154.0 367.0,151.0 376.0,148.0 385.0,145.0 394.0,142.0 403.0,139.0 412.0,136.0 421.0,133.0 430.0,130.0"/>
<polyline class="ln" points="70.0,120.0 79.0,127.5 88.0,134.6 97.0,141.3 106.0,147.6 115.0,153.7 124.0,159.4 133.0,164.7 142.0,169.8 151.0,174.7 160.0,179.2 169.0,183.5 178.0,187.6 187.0,191.5 196.0,195.2 205.0,198.6 214.0,201.9 223.0,205.0 232.0,208.0 241.0,210.8 250.0,213.4 259.0,215.9 268.0,218.3 277.0,220.5 286.0,222.6 295.0,224.6 304.0,226.5 313.0,228.3 322.0,230.0 331.0,231.6 340.0,233.1 349.0,234.6 358.0,235.9 367.0,237.2 376.0,238.4 385.0,239.6 394.0,240.7 403.0,241.7 412.0,242.7 421.0,243.6 430.0,244.5"/>
<polyline class="la" points="70.0,100.0 79.0,104.5 88.0,108.6 97.0,112.3 106.0,115.6 115.0,118.7 124.0,121.4 133.0,123.7 142.0,125.8 151.0,127.7 160.0,129.2 169.0,130.5 178.0,131.6 187.0,132.5 196.0,133.2 205.0,133.6 214.0,133.9 223.0,134.0 232.0,134.0 241.0,133.8 250.0,133.4 259.0,132.9 268.0,132.3 277.0,131.5 286.0,130.6 295.0,129.6 304.0,128.5 313.0,127.3 322.0,126.0 331.0,124.6 340.0,123.1 349.0,121.6 358.0,119.9 367.0,118.2 376.0,116.4 385.0,114.6 394.0,112.7 403.0,110.7 412.0,108.7 421.0,106.6 430.0,104.5"/>
<circle class="fa" cx="223" cy="134" r="4"/>
<text class="s ac" x="232" y="154">best model</text>
<text class="s m" x="420" y="180" text-anchor="end">model bits</text>
<text class="s m" x="350" y="226">data bits</text>
<text class="s ac" x="146" y="118">total</text>
</svg>
<figcaption>The total description is model plus data; too simple and the data is expensive, too complex and the model is. The minimum is the best model.</figcaption>
</figure>

The idealized version is Kolmogorov complexity: `K(x)` is the length of the shortest program that outputs `x`. It is the perfect compressor and it is uncomputable, so nobody uses it directly. MDL, a pretrained language model, and a gzip file are all practical approximations of the same idea.

One honesty check. A big language model can compress text extremely well, but the compressor itself is huge. Delétang et al. (2023) report Chinchilla 70B at 8.3% on enwik9 against gzip's 32.3% (raw rate, model size not counted). Counting the model bytes, the same table gives an adjusted rate of about 14,008% for the 70B model: it is a great predictor and a terrible *small-file* compressor. "Compression represents intelligence" is a useful lens, not a free lunch.

## Deep reads

### Source 1: Shannon (1948) — "A Mathematical Theory of Communication"
**URL:** https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf

- Defines entropy `H = −Σ p log p` as the uncertainty of a source, and proves the source coding theorem: `H` is the minimum average number of bits per symbol.
- Defines channel capacity `C = max I(X;Y)` and proves the noisy-channel theorem: reliable communication is possible below `C` and impossible above it.
- The log is chosen so that independent messages add: `log(ab) = log a + log b`.

### Source 2: Kullback & Leibler (1951) — "On Information and Sufficiency"
**URL:** https://doi.org/10.1214/aoms/1177729694

- Introduces the discrimination information `D(P‖Q) = Σ p log(p/q)` as a measure of how hard it is to tell `P` from `Q`.
- Proves non-negativity and equality only when `P = Q` (Gibbs' inequality), and connects the quantity to sufficient statistics.

### Source 3: MacKay (2003) — *Information Theory, Inference, and Learning Algorithms*
**URL:** https://www.inference.org.uk/itprnn/book.pdf

- Free textbook that refuses to separate the three subjects: source coding, channel coding, Bayesian inference, neural networks, and MDL are chapters of one book.
- The chapter on neural networks is an information-theoretic view of learning; the MDL chapter derives Occam's razor as a coding cost.
- Good source for the exact statement that a probability distribution is a code and vice versa.

### Source 4: Shannon (1951) — "Prediction and Entropy of Printed English"
**URL:** https://doi.org/10.1002/j.1538-7305.1951.tb01366.x

- Guessing-game experiment on printed English: estimates the entropy rate at 0.6–1.3 bits per character, with about 1 bit per character as the common summary.
- Shows a long-range model beats a simple one: 100-character context improves prediction over short context.

### Source 5: van den Oord, Li & Vinyals (2018) — "Representation Learning with Contrastive Predictive Coding"
**URL:** https://arxiv.org/abs/1807.03748

- Defines InfoNCE: classify the true future sample among `K` samples; the optimal critic is proportional to the density ratio `p(x|c)/p(x)`.
- Proves `I(x;c) ≥ log K − L_NCE`, so minimizing the contrastive loss maximizes a lower bound on mutual information.
- The template behind CPC, SimCLR and CLIP.

### Source 6: Belghazi et al. (2018) — "Mutual Information Neural Estimation" (MINE)
**URL:** https://arxiv.org/abs/1801.04062

- Uses the Donsker–Varadhan bound `I ≥ E_P[T] − log E_Q[e^T]` with a neural critic `T`.
- The gradient estimator is biased; a moving average of the critic stabilizes training.

### Source 7: Poole et al. (2019) — "On Variational Bounds of Mutual Information"
**URL:** https://arxiv.org/abs/1905.06922

- Puts MINE, InfoNCE, NWJ and other neural estimators on one spectrum of variational bounds.
- Shows the tightness–optimizability trade-off: a tighter bound is often a harder optimization problem.

### Source 8: McAllester & Stratos (2018) — "Formal Limitations on the Measurement of Mutual Information"
**URL:** https://arxiv.org/abs/1811.04251

- Any distribution-free, high-confidence lower bound on MI estimated from `N` samples is `O(ln N)`.
- The limit is statistical, not a failure of a particular estimator; high-dimensional MI is intrinsically expensive to measure.

### Source 9: Tishby, Pereira & Bialek (1999) — "The Information Bottleneck Method"
**URL:** https://arxiv.org/abs/physics/0004057

- Objective `min I(X;T) − β I(T;Y)`: compress the input, preserve what is relevant to the target.
- Derives self-consistent equations for the optimal `T` and shows `β` traces the trade-off curve.

### Source 10: Tishby & Zaslavsky (2015) — "Deep Learning and the Information Bottleneck Principle"
**URL:** https://arxiv.org/abs/1503.02406

- Argues that each layer of a deep net is a representation `T` and the whole net is a chain of IB problems.
- Introduces the information-plane picture `(I(T;X), I(T;Y))`.

### Source 11: Shwartz-Ziv & Tishby (2017) — "Opening the Black Box of Deep Neural Networks via Information"
**URL:** https://arxiv.org/abs/1703.00810

- Reports two phases in training: a fast fitting phase and a longer compression phase.
- Claims most epochs are spent compressing, and that converged layers sit near the IB bound.

### Source 12: Saxe et al. (2018) — "On the Information Bottleneck Theory of Deep Learning"
**URL:** https://openreview.net/forum?id=ry_WPG-A-

- Repeats the experiments with ReLU activations and finds no compression phase.
- Attributes the tanh result to saturation plus the binning MI estimator, not to a general principle of learning.

### Source 13: Goldfeld et al. (2019) — "Estimating Information Flow in Deep Neural Networks"
**URL:** https://arxiv.org/abs/1810.05728

- In a deterministic net, `I(X;T)` is provably constant for discrete `X` and infinite for continuous `X`; the plotted values are not the true MI.
- Builds a noisy-net framework where MI is meaningful, and still observes compression there, driven by class-wise clustering of representations.

### Source 14: Kingma & Welling (2014) — "Auto-Encoding Variational Bayes"
**URL:** https://arxiv.org/abs/1312.6114

- The identity `log p(x) = D(q(z|x)‖p(z|x)) + ELBO`, so maximizing the ELBO is minimizing a KL gap.
- `ELBO = E_q[log p(x|z)] − D(q(z|x)‖p(z))`: reconstruction minus a KL to the prior.

### Source 15: Rafailov et al. (2023) — "Direct Preference Optimization"
**URL:** https://arxiv.org/abs/2305.18290

- The KL-constrained reward objective has the closed-form optimum `π*(y|x) ∝ π_ref(y|x) exp(r(x,y)/β)`.
- Substituting it into the preference likelihood yields a simple classification loss on (chosen, rejected) pairs, with no RL loop.

### Source 16: Kirkpatrick et al. (2017) — "Overcoming Catastrophic Forgetting in Neural Networks" (EWC)
**URL:** https://arxiv.org/abs/1612.00796

- Penalty `L_B + (λ/2) Σ F_i (θ_i − θ*_i)²`, where `F_i` is the diagonal Fisher from task A.
- Parameters the old task depended on are expensive to move; the rest are free.

### Source 17: Martens (2014) — "New Insights and Perspectives on the Natural Gradient Method"
**URL:** https://arxiv.org/abs/1412.1193

- Natural gradient is `F⁻¹ ∇L`: steepest descent measured in distribution space rather than parameter space.
- Connects Fisher to the Hessian of KL and surveys K-FAC and other approximations.

### Source 18: Delétang et al. (2023) — "Language Modeling Is Compression"
**URL:** https://arxiv.org/abs/2309.10668

- Any predictor is a lossless compressor (arithmetic coding) and any compressor is a predictor.
- Chinchilla 70B: 8.3% on enwik9 versus gzip 32.3% raw; adjusted for model size, the rates in Table 1 are thousands of percent, which is the honest caveat.

### Source 19: Duda (2014) — "Asymmetric Numeral Systems"
**URL:** https://arxiv.org/abs/1311.2540

- ANS gets arithmetic-coding compression ratio at Huffman-like speed.
- tANS is the entropy coder inside Zstandard.

### Source 20: Hamming (1950) — "Error Detecting and Error Correcting Codes"
**URL:** https://doi.org/10.1002/j.1538-7305.1950.tb00463.x

- The (7,4) code: 4 data bits, 3 parity bits, minimum distance 3, corrects any single error.
- Founds the idea of redundancy added on purpose to fight a noisy channel.

## The section's map

Each of these is a full topic later; this is what the opener promises they will cover.

- **Entropy (topic 90).** Surprise `−log p` as a number, why the log (additivity for independent events), entropy as average surprise, binary entropy `H_b(p)`, joint and conditional entropy, the chain rule `H(X,Y) = H(X) + H(Y|X)`, maximum entropy (uniform for a finite set, Gaussian for a fixed variance), and information gain in decision trees.
- **Cross-entropy and KL (topic 91).** Cross-entropy as the classification loss, its identity with maximum likelihood, KL as the excess, the asymmetry, forward versus reverse KL, mode-covering versus mode-seeking, the f-divergence family, and Jensen-Shannon.
- **Mutual information (topic 92).** Uncertainty reduction `I = H(Y) − H(Y|X)`, the KL view `I = D(p(x,y) ‖ p(x)p(y))`, the decomposition `I = H(X) + H(Y) − H(X,Y)`, representation learning, contrastive learning, variational bounds (MINE, InfoNCE), the data processing inequality, and the information bottleneck.
- **Coding and channels (topic 93).** Huffman and arithmetic coding, the Shannon source coding theorem, ANS, channel capacity and the noisy-channel theorem, Hamming and LDPC codes.
- **Fisher information (topic 95, Estimation).** Not in this section, but it belongs to the same story: it is the curvature of KL divergence, and it is what makes "distance between distributions" a geometry.

## The ladder: surprise → entropy → cross-entropy → KL → MI

| quantity | formula (bits) | question it answers |
|---|---|---|
| surprise | `−log₂ q(x)` | how many bits to code this one outcome under Q? |
| entropy | `H(P) = E_P[−log₂ p(x)]` | how many bits does P need on its own? |
| cross-entropy | `H(P,Q) = E_P[−log₂ q(x)]` | how many bits does Q spend on P's data? |
| KL divergence | `D(P‖Q) = H(P,Q) − H(P)` | how many of those bits are pure waste? |
| mutual information | `I(X;Y) = H(Y) − H(Y|X)` | how much does X say about Y? |

Every row is an average of the row above it, with a different distribution doing the averaging. Surprise is per outcome. Entropy averages surprise under the true `P`. Cross-entropy averages the *model's* surprise under the true `P`. KL subtracts the best possible. Mutual information applies KL to a special pair: the joint distribution versus the product of the marginals.

Units are just a log base. Bits use base 2, nats use base `e`, and `1 nat = 1/ln 2 ≈ 1.4427 bits`. ML frameworks use nats because the derivatives are cleaner; compression people use bits because a bit is a physical coin flip.

## Cross-entropy is maximum likelihood

Take a dataset `{(x_i, y_i)}` and a model `q(y|x)`. The negative log-likelihood is

`NLL = −(1/N) Σ log q(y_i | x_i) = H(p̂, q)`

where `p̂` is the empirical distribution of labels. Then

`H(p̂, q) = H(p̂) + D(p̂ ‖ q)`

and `H(p̂)` does not depend on the model. So minimizing cross-entropy and minimizing `D(p̂‖q)` have the same minimizer, `q = p̂` (with enough capacity). Maximum likelihood, cross-entropy, and KL minimization are three names for one optimization problem.

The gradient is why it feels so good in code. With logits `z` and `q = softmax(z)`:

`∂/∂z_k [ −Σ_j y_j log q_j ] = q_k − y_k`

Prediction minus target. Everything else (the softmax Jacobian, the chain rule) cancels. That is the entire reason `CrossEntropyLoss` fuses softmax and log in one numerically stable op.

Two variations worth knowing:

- **Label smoothing** replaces the one-hot `y` with `(1−ε) y + ε/K`. It caps how confident the model can get, which improves calibration and often accuracy; Müller et al. (2019) show it hurts when the teacher is later distilled, because the student learns the smoothing, not the knowledge.
- **Perplexity** is `exp(cross-entropy in nats)` = `2^(cross-entropy in bits)`. It is "the model is as confused as a uniform choice over this many options". Uniform over a 50k vocabulary is 15.61 bits, perplexity 50,000. A model at 3 bits per token has perplexity 8.

## KL is a divergence, not a distance

`D(P‖Q) = Σ p log(p/q)` is non-negative (Gibbs' inequality), zero iff `P = Q`, but it is not symmetric and does not obey the triangle inequality. The direction is a design choice, not a detail.

- **Forward KL, `D(P‖Q)`**, averages under the target `P`. If `Q(x) = 0` where `P(x) > 0`, the cost is infinite, so `Q` is forced to put mass everywhere `P` does. Result: **mode-covering**. Maximum likelihood does this, because the empirical `P` is the average.
- **Reverse KL, `D(Q‖P)`**, averages under the approximation `Q`. It is cheap for `Q` to be zero where `P` is small, so `Q` can collapse onto one mode. Result: **mode-seeking**. Variational inference does this, because it minimizes `D(q‖p)` over the tractable `q`.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Top: a two-peaked target P and the single wide Gaussian Q that forward KL fits, covering both peaks and the gap. Bottom: the same target and the narrow Q that reverse KL fits on the right peak, ignoring the left one.">
<text class="h" x="20" y="20">forward KL(P‖Q): mode-covering</text>
<line class="ln" x1="40" y1="130" x2="440" y2="130"/>
<polyline class="ln" points="40.0,130.0 46.7,130.0 53.3,130.0 60.0,130.0 66.7,130.0 73.3,130.0 80.0,130.0 86.7,130.0 93.3,129.9 100.0,129.8 106.7,129.5 113.3,129.0 120.0,128.0 126.7,126.3 133.3,123.7 140.0,120.1 146.7,115.7 153.3,111.0 160.0,106.6 166.7,103.6 173.3,102.5 180.0,103.6 186.7,106.6 193.3,111.0 200.0,115.7 206.7,120.1 213.3,123.7 220.0,126.3 226.7,127.9 233.3,128.8 240.0,129.1 246.7,128.8 253.3,127.9 260.0,126.3 266.7,123.7 273.3,120.1 280.0,115.7 286.7,111.0 293.3,106.6 300.0,103.6 306.7,102.5 313.3,103.6 320.0,106.6 326.7,111.0 333.3,115.7 340.0,120.1 346.7,123.7 353.3,126.3 360.0,128.0 366.7,129.0 373.3,129.5 380.0,129.8 386.7,129.9 393.3,130.0 400.0,130.0 406.7,130.0 413.3,130.0 420.0,130.0 426.7,130.0 433.3,130.0 440.0,130.0"/>
<polyline class="la" points="40.0,129.7 46.7,129.6 53.3,129.4 60.0,129.3 66.7,129.1 73.3,128.9 80.0,128.6 86.7,128.3 93.3,127.9 100.0,127.5 106.7,126.9 113.3,126.4 120.0,125.7 126.7,125.0 133.3,124.2 140.0,123.3 146.7,122.4 153.3,121.4 160.0,120.4 166.7,119.4 173.3,118.4 180.0,117.3 186.7,116.3 193.3,115.4 200.0,114.5 206.7,113.7 213.3,113.1 220.0,112.5 226.7,112.2 233.3,111.9 240.0,111.8 246.7,111.9 253.3,112.2 260.0,112.5 266.7,113.1 273.3,113.7 280.0,114.5 286.7,115.4 293.3,116.3 300.0,117.3 306.7,118.4 313.3,119.4 320.0,120.4 326.7,121.4 333.3,122.4 340.0,123.3 346.7,124.2 353.3,125.0 360.0,125.7 366.7,126.4 373.3,126.9 380.0,127.5 386.7,127.9 393.3,128.3 400.0,128.6 406.7,128.9 413.3,129.1 420.0,129.3 426.7,129.4 433.3,129.6 440.0,129.7"/>
<text class="s m" x="173" y="94" text-anchor="middle">P</text>
<text class="s m" x="307" y="94" text-anchor="middle">P</text>
<text class="s ac" x="240" y="124" text-anchor="middle">Q</text>
<text class="s wa" x="240" y="146" text-anchor="middle">Q spreads into the empty gap</text>
<text class="h" x="20" y="184">reverse KL(Q‖P): mode-seeking</text>
<line class="ln" x1="40" y1="280" x2="440" y2="280"/>
<polyline class="ln" points="40.0,280.0 46.7,280.0 53.3,280.0 60.0,280.0 66.7,280.0 73.3,280.0 80.0,280.0 86.7,280.0 93.3,279.9 100.0,279.8 106.7,279.5 113.3,279.0 120.0,278.0 126.7,276.3 133.3,273.7 140.0,270.1 146.7,265.7 153.3,261.0 160.0,256.6 166.7,253.6 173.3,252.5 180.0,253.6 186.7,256.6 193.3,261.0 200.0,265.7 206.7,270.1 213.3,273.7 220.0,276.3 226.7,277.9 233.3,278.8 240.0,279.1 246.7,278.8 253.3,277.9 260.0,276.3 266.7,273.7 273.3,270.1 280.0,265.7 286.7,261.0 293.3,256.6 300.0,253.6 306.7,252.5 313.3,253.6 320.0,256.6 326.7,261.0 333.3,265.7 340.0,270.1 346.7,273.7 353.3,276.3 360.0,278.0 366.7,279.0 373.3,279.5 380.0,279.8 386.7,279.9 393.3,280.0 400.0,280.0 406.7,280.0 413.3,280.0 420.0,280.0 426.7,280.0 433.3,280.0 440.0,280.0"/>
<polyline class="lo" points="40.0,280.0 46.7,280.0 53.3,280.0 60.0,280.0 66.7,280.0 73.3,280.0 80.0,280.0 86.7,280.0 93.3,280.0 100.0,280.0 106.7,280.0 113.3,280.0 120.0,280.0 126.7,280.0 133.3,280.0 140.0,280.0 146.7,280.0 153.3,280.0 160.0,280.0 166.7,280.0 173.3,280.0 180.0,280.0 186.7,280.0 193.3,280.0 200.0,280.0 206.7,280.0 213.3,280.0 220.0,279.9 226.7,279.8 233.3,279.6 240.0,279.1 246.7,278.0 253.3,276.0 260.0,272.6 266.7,267.3 273.3,260.2 280.0,251.4 286.7,241.9 293.3,233.3 300.0,227.2 306.7,225.0 313.3,227.2 320.0,233.3 326.7,241.9 333.3,251.4 340.0,260.2 346.7,267.3 353.3,272.6 360.0,276.0 366.7,278.0 373.3,279.1 380.0,279.6 386.7,279.8 393.3,279.9 400.0,280.0 406.7,280.0 413.3,280.0 420.0,280.0 426.7,280.0 433.3,280.0 440.0,280.0"/>
<text class="s m" x="173" y="246" text-anchor="middle">P</text>
<text class="s ok" x="307" y="246" text-anchor="middle">Q</text>
<text class="s wa" x="173" y="232" text-anchor="middle">this mode ignored</text>
</svg>
<figcaption>The same two-peaked target P, fitted by one Gaussian: forward KL stretches Q over both peaks, reverse KL locks Q onto one.</figcaption>
</figure>

Neither direction is "correct". If missing a mode is worse than being diffuse, use forward. If being confidently wrong in a region is worse than ignoring a mode, use reverse. That is exactly the choice between likelihood fitting and variational inference.

The f-divergence family generalizes KL: `D_f(P‖Q) = Σ q(x) f(p(x)/q(x))`. KL is `f(t) = t log t`; total variation is `f(t) = |t−1|/2`; squared Hellinger is `f(t) = ½(√t − 1)²`; χ² is `f(t) = (t−1)²`. Jensen-Shannon symmetrizes KL through the midpoint `M = (P+Q)/2`:

`JSD(P‖Q) = ½ D(P‖M) + ½ D(Q‖M)`

It is symmetric, bounded in `[0, 1]` bit, and `√JSD` is a genuine metric. The original GAN objective, at its optimal discriminator, is a JSD between the data and the generator; Wasserstein GAN replaces it because JSD saturates when the two distributions have disjoint support, and a saturated loss gives no gradient.

## Mutual information: what two variables share

`I(X;Y)` is the reduction in uncertainty about `Y` after seeing `X`. Three equivalent forms, all worth knowing:

- `I(X;Y) = H(Y) − H(Y|X)` (uncertainty reduction)
- `I(X;Y) = H(X) + H(Y) − H(X,Y)` (Venn-diagram form)
- `I(X;Y) = D( p(x,y) ‖ p(x)p(y) )` (KL between the joint and the product of marginals)

Properties: symmetric, non-negative, `0` exactly when `X` and `Y` are independent, bounded by `min(H(X), H(Y))`, and invariant under invertible transformations of either variable. The KL form is why it inherits all of KL's geometry, and the chain rule `I(X; (Y,Z)) = I(X;Y) + I(X;Z|Y)` is why it behaves like an information budget.

The estimator is the hard part. Plug-in estimators are biased upward, and the bias grows with the number of bins. k-nearest-neighbor estimators (Kraskov et al.) do better in low dimensions. Neural estimators maximize a variational bound: MINE uses the Donsker-Varadhan bound `I ≥ E_P[T] − log E_Q[e^T]` with a critic network `T`; InfoNCE uses a `K`-way classification loss and gives `I ≥ log K − L_NCE`. That bound is the reason CPC, SimCLR and CLIP can be described as mutual-information maximization.

The catch is formal: McAllester and Stratos proved that any distribution-free, high-confidence lower bound on mutual information estimated from `N` samples is at most `O(ln N)`. With a batch of 512, `log₂ 512 = 9` bits is the absolute best the InfoNCE bound can certify, and only if the loss is zero. MI is a great objective and a humble measurement.

## Data processing inequality and the information bottleneck

If `X → Y → Z` is a Markov chain (Z depends on X only through Y), then

`I(X;Z) ≤ I(X;Y)`

Processing cannot create information about the original. The proof is one line of the chain rule: `I(X; (Y,Z)) = I(X;Y) + I(X;Z|Y)`, and `I(X;Z|Y) = 0` because `Z` is conditionally independent of `X` given `Y`.

Consequences for ML: feature engineering sets a ceiling for every downstream model; a lossy preprocessing step can never be undone; skip connections in ResNets make sense as an information bypass around destructive layers; and an SSL objective that throws away task-relevant information cannot be fixed later.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A pipeline X raw, Y features, Z prediction. Bars show information about X: I of X and Y is long, I of X and Z is shorter, and the missing part is lost forever.">
<defs><marker id="r89dpia" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="34" width="110" height="50" rx="6"/>
<text class="h" x="75" y="56" text-anchor="middle">X</text>
<text class="s" x="75" y="74" text-anchor="middle">raw input</text>
<rect class="bxa" x="185" y="34" width="110" height="50" rx="6"/>
<text class="h" x="240" y="56" text-anchor="middle">Y</text>
<text class="s" x="240" y="74" text-anchor="middle">features</text>
<rect class="bxa" x="350" y="34" width="110" height="50" rx="6"/>
<text class="h" x="405" y="56" text-anchor="middle">Z</text>
<text class="s" x="405" y="74" text-anchor="middle">prediction</text>
<path class="la" d="M130,59 H183" marker-end="url(#r89dpia)"/>
<path class="la" d="M295,59 H348" marker-end="url(#r89dpia)"/>
<text class="s m" x="240" y="108" text-anchor="middle">Z sees X only through Y</text>
<text class="s" x="120" y="146" text-anchor="end">I(X;Y)</text>
<rect class="bxo" x="130" y="130" width="280" height="24"/>
<text class="s" x="120" y="180" text-anchor="end">I(X;Z)</text>
<rect class="bxo" x="130" y="164" width="180" height="24"/>
<rect class="bxw dash" x="310" y="164" width="100" height="24"/>
<text class="s wa" x="360" y="180" text-anchor="middle">lost</text>
<text class="s" x="240" y="226" text-anchor="middle">each step keeps or loses, never creates</text>
<text class="s ok" x="240" y="252" text-anchor="middle">so early features are a ceiling, not a detail</text>
<text class="s m" x="240" y="282" text-anchor="middle">I(X;Z) ≤ I(X;Y) ≤ H(X)</text>
</svg>
<figcaption>Information about the raw input can only shrink along the pipeline; the lost part is gone for every later layer.</figcaption>
</figure>

The **information bottleneck** turns the inequality into an objective. Given input `X`, representation `T`, target `Y`, minimize

`I(X;T) − β · I(T;Y)`

The first term says "forget the input", the second says "keep what predicts". `β` slides between compression and prediction. Tishby and Zaslavsky proposed that a deep net's layers trace an information-plane path `(I(T;X), I(T;Y))`; Shwartz-Ziv and Tishby reported a fitting phase followed by a compression phase on tanh networks.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Information plane with two possible training paths: a tanh path that fits upward and then turns left in compression, and a ReLU path that keeps moving right without compressing. The axes are mutual information with the input and with the target.">
<defs><marker id="r89ipa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r89ipo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r89ipm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="60" y="22">information plane (one layer)</text>
<path class="ln" d="M60,230 H450" marker-end="url(#r89ipa)"/>
<path class="ln" d="M60,230 V44" marker-end="url(#r89ipa)"/>
<text class="s m" x="450" y="252" text-anchor="end">I(T;X): bits kept about the input →</text>
<text class="s m" x="72" y="38">I(T;Y): bits about the target</text>
<path class="la" d="M85,214 C150,200 260,150 350,90" marker-end="url(#r89ipa)"/>
<circle class="fa" cx="85" cy="214" r="4"/>
<text class="s m" x="95" y="226">start</text>
<path class="lo" d="M350,90 C310,74 260,68 214,66" marker-end="url(#r89ipo)"/>
<text class="s ac" x="220" y="178">1 fitting: I(T;Y) rises</text>
<text class="s ok" x="212" y="52">2 compression: I(T;X) falls</text>
<path class="ln dash" d="M85,214 C170,180 300,110 410,78" marker-end="url(#r89ipm)"/>
<text class="s m" x="410" y="66" text-anchor="end">ReLU: no left turn</text>
<text class="s m" x="60" y="282">estimated MI, not true MI</text>
<text class="s m" x="60" y="300">the turn depends on activation and estimator (Saxe et al. 2018)</text>
</svg>
<figcaption>Two readings of the same plane: with saturating activations a layer appears to fit then compress; with ReLU the compression turn is absent.</figcaption>
</figure>

The compression story is contested, and the contest is instructive. Saxe et al. (2018) reran the experiments with ReLU activations and saw no compression phase; they argued the turn comes from tanh saturation plus the binning estimator, not from a fundamental principle. Goldfeld et al. (2019) made the estimator critique sharp: in a deterministic network, `I(X;T)` is provably constant for discrete `X` and infinite for continuous `X`, so the plotted numbers cannot be the true mutual information. In *noisy* networks, where MI is well-defined, compression does appear, driven by the clustering of hidden representations by class.

What survives: the trade-off is real and useful (it is the VAE/β-VAE/VIB family), the information plane is a good diagnostic when you remember it is an estimate, and "compress while preserving the target" remains a good description of what a representation should do.

## Fisher information: KL's local curvature

All of the above is global. Fisher information is the local version. For a parametric family `p(x; θ)`:

`F(θ) = E[(∂_θ log p)²] = −E[∂²_θ log p]`

It is the expected squared score, and equivalently the curvature of the negative log-likelihood. Two facts make it the metric of the space:

- **Cramér–Rao:** any unbiased estimator has `Var(θ̂) ≥ 1/F(θ)`. More curvature, tighter floor.
- **Local KL:** `D(p_θ ‖ p_{θ+dθ}) ≈ ½ dθᵀ F(θ) dθ`. So Fisher is the Hessian of KL at zero displacement, and the square root of KL is locally a distance.

That is why natural gradient preconditions by `F⁻¹`: a step is measured by how much the *distribution* moves, not by how much the parameter vector moves. The same matrix is the diagonal penalty in Elastic Weight Consolidation (protect the parameters the old task was sensitive to) and the Laplace approximation's posterior covariance (inverse Hessian of the NLL).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two log-likelihood peaks at theta star: a sharp one for high Fisher information and a flat one for low Fisher information. The same drop covers a much wider theta range on the flat curve.">
<text class="h" x="20" y="24">Fisher information is the curvature at θ*</text>
<path class="ln" d="M60,210 H450"/>
<path class="ln" d="M240,210 V44"/>
<text class="s m" x="240" y="232" text-anchor="middle">θ*</text>
<text class="s m" x="452" y="210">θ</text>
<text class="s m" x="248" y="54">log-likelihood</text>
<polyline class="la" points="120.0,84.8 128.0,99.6 136.0,113.5 144.0,126.3 152.0,138.0 160.0,148.8 168.0,158.5 176.0,167.2 184.0,174.9 192.0,181.6 200.0,187.2 208.0,191.8 216.0,195.4 224.0,198.0 232.0,199.5 240.0,200.0 248.0,199.5 256.0,198.0 264.0,195.4 272.0,191.8 280.0,187.2 288.0,181.6 296.0,174.9 304.0,167.2 312.0,158.5 320.0,148.8 328.0,138.0 336.0,126.3 344.0,113.5 352.0,99.6 360.0,84.8"/>
<polyline class="ln dash" points="120.0,171.2 128.0,174.9 136.0,178.4 144.0,181.6 152.0,184.5 160.0,187.2 168.0,189.6 176.0,191.8 184.0,193.7 192.0,195.4 200.0,196.8 208.0,198.0 216.0,198.8 224.0,199.5 232.0,199.9 240.0,200.0 248.0,199.9 256.0,199.5 264.0,198.8 272.0,198.0 280.0,196.8 288.0,195.4 296.0,193.7 304.0,191.8 312.0,189.6 320.0,187.2 328.0,184.5 336.0,181.6 344.0,178.4 352.0,174.9 360.0,171.2"/>
<text class="s ac" x="146" y="140" text-anchor="end">high Fisher: sharp</text>
<text class="s m" x="430" y="204" text-anchor="end">low Fisher: flat</text>
<text class="s m" x="240" y="250" text-anchor="middle">Cramér–Rao: no unbiased estimator beats variance 1/F(θ)</text>
</svg>
<figcaption>The sharper peak pins θ down; the flat one leaves a wide range of θ almost equally plausible.</figcaption>
</figure>

## Coding and channels: where the theory came from

Shannon's original problem was a wire. Two theorems came out of it, and both are still the skeleton of the field.

**Source coding (compression).** For a source with entropy `H`, `n` i.i.d. symbols can be coded into about `nH` bits with vanishing error, and no scheme can do better on average. For a single symbol, any prefix code has expected length `L ≥ H`, and Huffman coding achieves `H ≤ L < H + 1`. Arithmetic coding gets rid of the +1 by coding a whole sequence as one fraction, so it reaches `nH + O(1)`. ANS (Duda 2014) gets arithmetic-coding rate at Huffman-like speed, which is why tANS sits inside Zstandard. This is the engineering proof of "the model is the compressor": better probability estimates mean shorter files.

**Channel coding (reliability).** For a channel, capacity is `C = max_{p(x)} I(X;Y)`. The noisy-channel theorem says: for any rate `R < C` there are codes with error probability going to zero, and above `C` there are not. A binary symmetric channel with error `ε` has `C = 1 − H_b(ε)`; at `ε = 0.1`, `C ≈ 0.531` bit per channel use. Hamming's (7,4) code (4 data bits, 3 parity bits, minimum distance 3, corrects one error) is the small concrete example; LDPC codes, with sparse parity-check matrices and belief propagation, approach capacity at block lengths that made them the standard in 5G and Wi-Fi.

The lossy version is rate-distortion theory: `R(D) = min I(X; X̂)` over `p(x̂|x)` with `E[d(X, X̂)] ≤ D`. This is the honest frame for quantization, pruning, and embedding compression: you are choosing a distortion budget and paying the rate for it.

## Worked numbers

All computed with the code below, in bits.

- `P = (.5, .25, .25)`, `Q = (.25, .5, .25)`: `H(P) = 1.5`, `H(P,Q) = 1.75`, `D(P‖Q) = 0.25`. Cross-entropy is entropy plus waste, exactly.
- Two fair coins independent: `I = 0`. `Y = X`: `I = 1` bit `= H(Y)`.
- Joint table `[[.45, .05], [.05, .45]]`: marginals are uniform, `I = 0.531` bits, versus `0` for `[[.25, .25], [.25, .25]]`.
- Perplexity: 3 bits per token → 8; uniform over 50k tokens → 15.61 bits → 50,000.
- English text: Shannon's 1951 guessing experiment put the entropy at 0.6–1.3 bits per character; a 2019 large-scale replication reports `1.22` bits per character. A byte per character is 8 bits, and even the 27-symbol alphabet (letters plus space) is at most `log₂ 27 ≈ 4.75` bits, so most of the text is predictable.
- InfoNCE with a batch of 512: the bound is at most `log₂ 512 = 9` bits.
- DPO with `β = 0.1`: a response 10 nats more likely under the policy than under the reference is worth `β · 10 = 1` reward unit.
- enwik9 compression: gzip 32.3%, Chinchilla 70B 8.3% raw; adjusted for the model's size, 14,008.3%.

```python
import numpy as np
p = np.array([.5, .25, .25]); q = np.array([.25, .5, .25])
H  = lambda d: -(d[d > 0] * np.log2(d[d > 0])).sum()
CE = -(p * np.log2(q)).sum()
KL = (p * np.log2(p / q)).sum()
J  = np.array([[.25, .25], [.25, .25]])   # independent
Jc = np.array([[.45, .05], [.05, .45]])   # correlated
MI = lambda j: (j * np.log2(j / (j.sum(1, keepdims=True) @ j.sum(0, keepdims=True)))).sum()
print(H(p), CE, KL)          # 1.5 1.75 0.25
print(MI(J), MI(Jc))         # 0.0 0.531
```

## Keypoints

1. **One system, many names.** Surprise → entropy → cross-entropy → KL → MI is a ladder of averages, not five unrelated formulas.
2. **CE = H + KL.** Since `H` is fixed by the data, every classifier and language model is training on KL divergence in disguise.
3. **The gradient is `p − y`.** Softmax plus cross-entropy is the one place where the calculus collapses to prediction minus target.
4. **Direction of KL is a design decision.** Forward is mode-covering (MLE); reverse is mode-seeking (VI). Neither is a distance.
5. **MI is shared uncertainty** and also a KL between joint and product. It is the right objective and a hard measurement: no distribution-free estimator beats `O(ln N)`.
6. **Processing cannot add information.** `X → Y → Z` implies `I(X;Z) ≤ I(X;Y)`. This is why early features are a ceiling and why the information bottleneck is a trade-off, not a free win.
7. **Fisher is the local KL.** `D(p_θ‖p_{θ+dθ}) ≈ ½ dθᵀF dθ`; it gives the Cramér–Rao floor, natural gradient, EWC and the Laplace posterior.
8. **Learning is compression, but count the compressor.** MDL says minimize model bits + data bits; a language model that compresses to 8.3% while being 140 GB is only a win when the file is large enough.

## What to verify next

- Run the page code and check `H + KL == CE` to machine precision.
- Compress a small text file with arithmetic coding driven by a simple n-gram model, then with gzip, and compare bytes. Does the better model always win at this size? (It should not, because of the model overhead.)
- Estimate MI on a 2-D nonlinear pair with `mutual_info_regression`, then add 18 noise dimensions, and watch the estimate degrade.
- Plot the information-plane path for a small tanh MLP and a ReLU MLP with the same data; check whether the compression phase is a property of the network or of the estimator.
- Compute the Fisher matrix numerically for a logistic regression and compare `D(p_θ‖p_{θ+dθ})` to `½ dθᵀF dθ` for small `dθ`.
