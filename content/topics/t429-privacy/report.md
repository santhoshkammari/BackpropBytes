# 429 — Privacy

**Part:** 11 Retrieval, Search & Generative Models > Trustworthy ML: Fairness, Privacy, Explainability
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A trained model is a function of its training data. That sentence is the whole problem: the weights, the gradients that produced them, and the outputs they generate are all channels through which a record can leak. Privacy in ML is the engineering of a promise that survives those channels, and the promise that has held up is **differential privacy (DP)**: the output of a computation should look essentially the same whether or not any one person's record was in the input. DP is a definition, not an algorithm; the Laplace and Gaussian mechanisms are the two standard ways to satisfy it; DP-SGD is how it is applied to neural training; and the privacy-utility tradeoff is what it costs.

Around DP sit two systems ideas. **Federated learning (FL)** keeps raw records on user devices and moves model updates instead. **Secure multi-party computation (SMPC)** lets several parties compute a joint function while each input stays hidden. Neither is automatically private, and both are expensive, which is why **communication efficiency** is part of the same story. The eight required pieces map onto three questions:

- *What is the promise?* Differential privacy foundations.
- *How do we keep it?* Laplace mechanism, Gaussian mechanism, DP-SGD, privacy-utility tradeoff.
- *Where does the data live?* Federated learning, communication efficiency, secure multi-party computation.

## The threat model, in one paragraph

The adversary is not a bug: it is anyone who can query the model, inspect gradients, or compare the model against a known record. Three attacks define the landscape. **Membership inference** asks whether a specific record was in the training set by exploiting the confidence gap between seen and unseen examples; Shokri et al. demonstrated it against commercial ML-as-a-service models, including a hospital discharge dataset whose membership is itself sensitive ([arXiv:1610.05820](https://arxiv.org/abs/1610.05820)). **Gradient inversion** reconstructs individual training images from shared gradients; Zhu et al. showed pixel-wise accurate recovery from a single update for both vision and NLP ([arXiv:1906.08935](https://arxiv.org/abs/1906.08935)). **Training-data extraction** pulls verbatim sequences out of a language model; Carlini et al. extracted hundreds of verbatim passages from GPT-2, including names, phone numbers, email addresses and 128-bit UUIDs, and found larger models more vulnerable ([arXiv:2012.07805](https://arxiv.org/abs/2012.07805)).

None of those attacks is stopped by removing names. A rare combination of age, zip code and diagnosis can fingerprint a person, and a model can memorize a unique string even if it appears in one document. The useful property of DP is that its guarantee is stated against *all* adversaries, all auxiliary knowledge, and all post-processing, so the defence does not have to enumerate the attacks.

## 1. Differential Privacy Foundations

### Definition

Two datasets `D` and `D′` are **neighboring** if they differ in one record. A randomized mechanism `M` is `(ε, δ)`-differentially private if for every neighboring pair and every set `S` of possible outputs:

```
P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S] + δ
```

That is the definition from Dwork, McSherry, Nissim and Smith, *Calibrating Noise to Sensitivity in Private Data Analysis* (TCC 2006; [Springer](https://link.springer.com/chapter/10.1007/11681878_14)). The full treatment is Dwork and Roth's book *The Algorithmic Foundations of Differential Privacy* ([PDF](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)).

The definition is about the *mechanism*, never the dataset: a dataset is not private or not private on its own, a computation on it is. Two knobs:

- **ε (epsilon)** bounds how much the output distribution may change when one record flips. `ε = 0` means the output is independent of the data; `ε = ∞` means no promise at all. `ε = 1` allows a likelihood ratio up to `e ≈ 2.72`; `ε = 0.1` allows `e^0.1 ≈ 1.105`, a 10% change.
- **δ (delta)** is the probability that the promise fails completely. It should be much smaller than `1/n` for `n` records, commonly `δ = 1/n²`; a `δ` near `1/n` can permit leaking one entire record.

DP is robust in three ways that make it usable as an engineering contract ([Wikipedia: Differential privacy](https://en.wikipedia.org/wiki/Differential_privacy), [Dwork–Roth](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)):

- **Post-processing is free.** If `M` is DP, then any function `F(M(D))` is DP with the same parameters. You cannot undo the guarantee by analysing the output harder.
- **Group privacy.** If `D` and `D′` differ in `c` records, the bound degrades to `e^{cε}`. Protect a whole household by spending `ε/c` per person.
- **Composition.** Running several DP mechanisms on the same data adds up their cost. This is the bookkeeping that decides whether a training run is feasible.

### Sensitivity: the bridge from a query to noise

A mechanism needs to know how much one record can move the answer. For `f: D -> R^k`:

- **L1 sensitivity** `Δ₁f = max over neighbors ||f(D) − f(D′)||₁`
- **L2 sensitivity** `Δ₂f = max over neighbors ||f(D) − f(D′)||₂`

For the average of `n` ages in `[0, 120]`, one record changes the average by at most `120/n`: sensitivity `40` years at `n = 3`, but `0.012` years at `n = 10,000`. That single number explains why DP is cheap on large datasets and brutal on small ones: the noise we add is proportional to sensitivity.

### Composition: from one query to a training run

- **Basic (sequential) composition:** `k` mechanisms each `(ε, δ)` give `(kε, kδ)`.
- **Parallel composition:** if the mechanisms run on *disjoint* subsets, the cost is the maximum `ε`, not the sum.
- **Advanced composition:** for any `δ′ > 0`, the `k`-fold composition is `(ε′, kδ + δ′)`-DP with `ε′ = ε√(2k ln(1/δ′)) + kε(e^ε − 1)` (Dwork–Roth, Theorem 3.20). The square root is the win, but the `kε(e^ε − 1)` term means it only pays off when `ε` is small.
- **Rényi DP (RDP):** Mironov defines DP in terms of the Rényi divergence of order `α`, which composes by simple addition, and converts back to `(ε, δ)` at the end ([arXiv:1702.07476](https://arxiv.org/abs/1702.07476)). For the Gaussian mechanism, `ε_RDP(α) = α·Δ²/(2σ²)`; the conversion is `ε = ε_RDP(α) + log(1/δ)/(α−1)` minimized over `α > 1`.
- **Moments accountant:** Abadi et al.'s tighter version of the same idea for DP-SGD: track the log moment-generating function of the privacy loss at every step, then convert to `(ε, δ)` ([arXiv:1607.00133](https://arxiv.org/abs/1607.00133)).

The intuition is that worst-case losses do not all stack at their worst value, and the tails of the privacy-loss distribution are much thinner than the worst case. That is what lets a DP training run take hundreds of steps and still report a usable `ε`.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Total epsilon after k queries at epsilon 0.01. Basic composition grows linearly to 10 at k equals 1000. Advanced composition, epsilon root 2k ln 1 over delta plus k epsilon (e to the epsilon minus 1), reaches only about 1.6 at k equals 1000.">
<text class="h" x="20" y="22">Total ε after k queries (each ε = 0.01)</text>
<line class="ln" x1="60" y1="40" x2="60" y2="250"/>
<line class="ln" x1="60" y1="250" x2="450" y2="250"/>
<line class="gr" x1="60" y1="40" x2="440" y2="40"/><text class="s m" x="54" y="44" text-anchor="end">10</text>
<line class="gr" x1="60" y1="145" x2="440" y2="145"/><text class="s m" x="54" y="149" text-anchor="end">5</text>
<text class="s m" x="54" y="254" text-anchor="end">0</text>
<path class="lw" d="M60,250 L440,40"/>
<path class="la" d="M60,250 L98,239.7 L155,233.5 L250,226.4 L345,220.8 L440,216"/>
<circle class="fw" cx="440" cy="40" r="4"/>
<circle class="fa" cx="440" cy="216" r="4"/>
<text class="s wa" x="432" y="32" text-anchor="end">basic: kε = 10</text>
<text class="s ac" x="432" y="208" text-anchor="end">advanced: ≈ 1.6</text>
<text class="mono s ac" x="160" y="186">ε√(2k ln(1/δ′)) + kε(e^ε − 1)</text>
<text class="s m" x="160" y="206">δ′ = 1e-5; DP-SGD's accountant is tighter still</text>
<text class="s m" x="60" y="272">0</text><text class="s m" x="440" y="272" text-anchor="middle">1000</text>
<text class="s m" x="250" y="292" text-anchor="middle">number of queries k</text>
</svg>
<figcaption>At ε = 0.01 per query, naive composition charges 10 after 1000 queries; advanced composition charges about 1.6 because the square-root term dominates.</figcaption>
</figure>

### Where the noise is added: three trust models

- **Central DP** assumes a trusted curator that sees raw data and adds noise before release.
- **Local DP** has no trusted curator: each user randomizes their own answer before sending it (randomized response is the classic). The utility price is steep: for real summation, local protocols have error `Ω(1/√n)`, while shuffle-model protocols can get `O(1/ε)` error with `O(log(n/δ))` messages per party ([Balle et al., arXiv:1906.09116](https://arxiv.org/abs/1906.09116)).
- **Shuffle DP** sits between them: a shuffler hides who sent which message, so the server sees an anonymous multiset rather than individual messages. It is the practical compromise when users do not trust the server but the server is not the attacker model of local DP.

Two other constructions are worth knowing. **PATE** (Private Aggregation of Teacher Ensembles) trains many teachers on disjoint data, then labels public queries by noisy majority vote and distils into a student; the abstract reports state-of-the-art privacy/utility trade-offs on MNIST and SVHN ([arXiv:1610.05755](https://arxiv.org/abs/1610.05755)). **SISA** attacks the *deletion* side of privacy: shard the data, train one model per shard, and at an unlearning request retrain only the affected shard, which reduced unlearning time by 4.63x on Purchase, 2.45x on SVHN and 1.36x on ImageNet versus retraining from scratch ([arXiv:1912.03817](https://arxiv.org/abs/1912.03817)).

Real deployments show the range: the US Census Bureau used DP for commuting patterns in 2008 and for the 2020 Census redistricting data; Google used RAPPOR for telemetry in 2014 and later Plume; Apple used DP in iOS 10 (2016); Microsoft used it for Windows telemetry (2017); LinkedIn for ad engagement statistics (2020) ([Wikipedia: Differential privacy](https://en.wikipedia.org/wiki/Differential_privacy), with the deployment list).

## 2. Laplace Mechanism

The Laplace mechanism handles numeric queries. Compute `f(D)`, then add independent Laplace noise with scale `b = Δ₁f / ε` to each coordinate:

```
M(D) = f(D) + (Y₁, …, Y_k),   Y_i ~ Laplace(0, b)
```

It satisfies **pure** `ε`-DP (`δ = 0`). The proof is one line of density ratios: the Laplace density is proportional to `exp(−|y|/b)`, so for neighboring datasets the likelihood ratio is at most `exp(||f(D) − f(D′)||₁ / b) ≤ exp(Δ₁f / b) = e^ε`.

Worked example. A hospital publishes average age over 10,000 patients, ages in `[0, 120]`, so `Δ₁f = 0.012`. With `ε = 1`, the noise scale is `b = 0.012` years, about four days: the published average is still useful. On three patients, `Δ₁f = 40`, so `b = 40` years: the answer is destroyed. Same mechanism, same ε, wildly different utility, because sensitivity absorbed the dataset size.

Practical notes:

- Laplace is the right default when you need a strict `δ = 0` guarantee, a single query, or an integer-valued output (discrete Laplace variants exist).
- The tails are exponential, so occasional large errors are more likely than with a Gaussian.
- For non-numeric queries (choosing a category, a median, a model from a finite set) the **exponential mechanism** is the general tool: sample an output with probability proportional to `exp(ε · score(D, output) / (2Δscore))`.
- Sensitivity must be worst case over all neighboring datasets, including the one where the record is an outlier. Clipping the contribution of each record before the query is often what makes a finite sensitivity true.

## 3. Gaussian Mechanism

The Gaussian mechanism adds `N(0, σ²)` noise and is calibrated to **L2** sensitivity:

```
σ = Δ₂f · √(2 ln(1.25/δ)) / ε
```

It satisfies `(ε, δ)`-DP rather than pure DP, classically for `ε ∈ (0, 1)` ([Dwork–Roth](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf), Theorem 3.22). The `δ` is the price of the unbounded Gaussian tail: with probability at most `δ`, the ratio of densities exceeds `e^ε`.

Why use it if it is weaker? **Composition.** Gaussian noise is exactly the kind of noise that RDP and the moments accountant analyse tightly: `ε_RDP(α) = α·Δ²/(2σ²)` adds across steps. For a training run with hundreds or thousands of steps, the Gaussian mechanism with a good accountant usually ends up needing less noise for the same final `(ε, δ)` than repeated Laplace. That is why DP-SGD uses Gaussian noise.

Comparing the two on one query: at `ε = 1`, `δ = 1e-5`, `Δ = 1`, Laplace uses scale `1`, while the Gaussian formula gives `σ = √(2 ln(1.25e5)) ≈ 4.8`. The Gaussian is much wider for the same nominal ε on a *single* query, and wins only when composition is taken into account. This is the kind of thing that looks wrong until you plot the whole training run.

## 4. DP-SGD Training

DP-SGD (Abadi et al., 2016) makes a minibatch gradient step DP with two changes to ordinary SGD:

1. **Clip each per-example gradient** to L2 norm `C`: `g_i ← g_i · min(1, C/||g_i||)`.
2. **Add Gaussian noise** to the sum (or average) before the update.

```
g_t = (1/B) [ Σ_{i ∈ batch} clip_C(∇ℓ(θ_t, x_i)) + N(0, σ²C²I) ]
θ_{t+1} = θ_t − η · g_t
```

`C` bounds how far one record can pull the update; `σ` (the *noise multiplier*, noise standard deviation divided by `C`) sets the privacy level. Because the batch is sampled with Poisson sampling at rate `q = B/N`, the per-step mechanism is a *sampled* Gaussian mechanism; sampling amplifies privacy and is part of the accountant, not an optional extra. The moments accountant then accumulates over `T` steps into one `(ε, δ)` pair.

The hyperparameters interact:

- **`C` too small** clips real signal and biases training; **too large** increases the noise that must be added for the same `σ`. Tune it, often on a small public or non-private run.
- **`σ`** is the direct privacy dial: larger `σ` means more noise and lower ε.
- **Batch size `B`** cuts both ways: the noise per unit of averaged gradient falls as `1/B`, but larger batches mean fewer steps per epoch and a different sampling rate. The standard recipe is to fix a target `ε`, then tune `B`, `σ`, learning rate and epochs against validation accuracy.
- **More steps** means more privacy spent; for a fixed `ε`, training longer forces a larger `σ`.

In practice you use a library rather than implementing per-example gradients yourself: **Opacus** for PyTorch computes batched per-sample gradients, supports many layer types, and provides the privacy accountant ([arXiv:2109.12298](https://arxiv.org/abs/2109.12298)); TensorFlow Privacy is the equivalent for TF/Keras.

DP-SGD composes naturally with federated learning into **DP-FedAvg**: clip each *user's* model update to `C`, add Gaussian noise at the server, and account over rounds, which gives **user-level** DP instead of example-level DP. McMahan et al. trained DP recurrent language models this way and found that at internet scale the cost was more computation, not lower utility ([arXiv:1710.06963](https://arxiv.org/abs/1710.06963)).

## 5. Privacy-Utility Tradeoff

There is no free privacy. The tradeoff is real, but it is not a single curve: it depends on data size, model, features, clipping and accountant.

What actually moves accuracy at a fixed `(ε, δ)`:

- **More data.** Noise is fixed per step while the true gradient signal averages up, so larger datasets tolerate more noise. McMahan et al. make this concrete: with enough users, DP training costs compute rather than accuracy ([arXiv:1710.06963](https://arxiv.org/abs/1710.06963)).
- **Better features or public pretraining.** On canonical vision tasks at moderate privacy budgets, linear models on handcrafted features beat end-to-end deep networks; closing the gap needs either much more private data or features learned on public data from a similar domain (Tramèr and Boneh, [arXiv:2011.11660](https://arxiv.org/abs/2011.11660)).
- **A better accountant.** RDP and the moments accountant reduce the noise needed for the same reported `ε`; this is "free" utility relative to naive composition.
- **A better algorithm.** PATE, DP-FedAvg with secure aggregation, and per-layer clipping all shift the curve.
- **Task difficulty.** A small medical dataset with a rare class may lose all useful signal at `ε = 1`, while a large language model may barely notice. Benchmark your own task before committing a budget.

Three cautions from practice:

1. **Never tune ε after seeing test results.** Choosing the budget by looking at the accuracy curve invalidates the guarantee: the choice itself depends on the data. Set the budget from the threat model and regulation first.
2. **Report the whole tuple.** `ε = 3` means nothing without `δ`, the accountant, the sampling rate, the number of steps and whether the guarantee is example-level or user-level. Two papers with the same `ε` can differ by orders of magnitude in actual protection.
3. **DP is a worst-case promise, and that is the point.** It can feel pessimistic on average-case data, but it is the only promise that survives an adversary who knows the dataset, the architecture and the auxiliary records.

## 6. Federated Learning

Federated learning inverts the usual pipeline: instead of bringing data to the model, bring the model to the data. The canonical algorithm is **FedAvg** (McMahan et al., [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)):

```
server: w_t
for each round:
    for each client k (weighted by n_k):
        w_k ← local SGD on client data, starting from w_t
    w_{t+1} ← Σ_k (n_k / n) · w_k
```

The server sends the current weights, each client runs a few epochs of SGD locally, and the server averages the returned weights weighted by each client's number of records. The original paper reported 10-100x fewer communication rounds than synchronized SGD because local computation does much more work per round ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="One FedAvg round. The server holds w_t and sends it to three hospitals with 5000, 3000 and 2000 records. Each trains locally and returns new weights. The server computes 0.5 times A plus 0.3 times B plus 0.2 times C.">
<defs><marker id="r429fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r429fo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="120" y="14" width="240" height="52" rx="6"/>
<text x="240" y="36" text-anchor="middle">server: global weights</text>
<text class="mono s" x="240" y="56" text-anchor="middle">w_t</text>
<path class="la" d="M62,68 V134" marker-end="url(#r429fa)"/>
<path class="lo" d="M92,134 V68" marker-end="url(#r429fo)"/>
<path class="la" d="M228,68 V134" marker-end="url(#r429fa)"/>
<path class="lo" d="M258,134 V68" marker-end="url(#r429fo)"/>
<path class="la" d="M390,68 V134" marker-end="url(#r429fa)"/>
<path class="lo" d="M420,134 V68" marker-end="url(#r429fo)"/>
<text class="mono s ac" x="58" y="104" text-anchor="end">w_t</text><text class="mono s ok" x="96" y="104">w_A</text>
<text class="mono s ac" x="224" y="104" text-anchor="end">w_t</text><text class="mono s ok" x="262" y="104">w_B</text>
<text class="mono s ac" x="386" y="104" text-anchor="end">w_t</text><text class="mono s ok" x="424" y="104">w_C</text>
<rect class="bx" x="15" y="140" width="130" height="62" rx="5"/><text x="80" y="162" text-anchor="middle">hospital A</text><text class="s m" x="80" y="182" text-anchor="middle">5,000 records</text><text class="s ac" x="80" y="196" text-anchor="middle">weight 0.5</text>
<rect class="bx" x="175" y="140" width="130" height="62" rx="5"/><text x="240" y="162" text-anchor="middle">hospital B</text><text class="s m" x="240" y="182" text-anchor="middle">3,000 records</text><text class="s ac" x="240" y="196" text-anchor="middle">weight 0.3</text>
<rect class="bx" x="335" y="140" width="130" height="62" rx="5"/><text x="400" y="162" text-anchor="middle">hospital C</text><text class="s m" x="400" y="182" text-anchor="middle">2,000 records</text><text class="s ac" x="400" y="196" text-anchor="middle">weight 0.2</text>
<rect class="bxo" x="90" y="230" width="300" height="40" rx="5"/>
<text class="mono s" x="240" y="255" text-anchor="middle">w_{t+1} = 0.5·w_A + 0.3·w_B + 0.2·w_C</text>
<text class="s m" x="240" y="292" text-anchor="middle">records stay inside each hospital; only weights move</text>
</svg>
<figcaption>One FedAvg round: weights travel out, local training happens inside each hospital, and the server averages by record count.</figcaption>
</figure>

The hard part is heterogeneity. Hospitals have different populations, so their local datasets are **non-IID**, while FedAvg's averaging implicitly assumes they are similar. When the local optima disagree, the average can land in a bad middle. **FedProx** adds a proximal term to each local objective, `F_k(w) + (μ/2)||w − w_t||²`, which acts like an elastic band to the global model. It has convergence guarantees under statistical heterogeneity, tolerates variable local work across devices, and in highly heterogeneous settings improved absolute test accuracy by 22% on average over FedAvg ([arXiv:1812.06127](https://arxiv.org/abs/1812.06127)).

Federated learning is **not** automatically private. The data stays on the device, but the update is a function of the data, and gradient inversion reconstructs records from updates ([arXiv:1906.08935](https://arxiv.org/abs/1906.08935)). The layered answer is: FL keeps raw data local; secure aggregation hides each client's update from the server; DP noise protects whatever is released. Cross-device FL (millions of phones, unreliable participation) and cross-silo FL (a few hospitals or banks, reliable but regulated) have very different trust and communication assumptions ([Kairouz et al., arXiv:1912.04977](https://arxiv.org/abs/1912.04977)).

## 7. Communication Efficiency

Federated learning's bottleneck is the uplink: every round, every client uploads a full model. For 100 million 32-bit parameters that is 400 MB per round per client, or 40 GB over 100 rounds. Three families of fixes:

- **More local computation, fewer rounds.** FedAvg's local epochs already do this; the original paper reports 10-100x fewer rounds than synchronized SGD ([arXiv:1602.05629](https://arxiv.org/abs/1602.05629)).
- **Structured updates.** Learn only a low-rank factor or a random mask of the update instead of all parameters (Konečný et al., [arXiv:1610.05492](https://arxiv.org/abs/1610.05492)).
- **Sketched / quantized updates.** Learn the full update, then compress it with quantization, random rotation and subsampling before sending. Konečný et al. report a two-orders-of-magnitude reduction in communication cost; QSGD gives a principled quantization scheme with convergence guarantees and trained ResNet-152 on ImageNet 1.8x faster to full accuracy on 16 GPUs ([arXiv:1610.02132](https://arxiv.org/abs/1610.02132)).

The tension with privacy is subtle. Compression happens *before* secure aggregation masking, so the server still only sees the sum; but compression also changes what DP noise should be calibrated against (the sensitivity of the compressed update), and aggressive top-k sparsification can concentrate information in a few coordinates, which interacts badly with naive clipping. In practice you tune compression and noise together, and you measure the final model, not the compression ratio.

## 8. Secure Multi-Party Computation

SMPC is the cryptographic answer to "compute on data without anyone seeing it". Several parties hold inputs `x₁, …, x_n`; they want `F(x₁, …, x_n)` while each learns nothing beyond the output and their own input. The formal yardstick is the **ideal/real paradigm**: a protocol is secure if whatever the adversary learns in the real protocol it could also learn from an ideal trusted party that just computes `F` ([Wikipedia: Secure multi-party computation](https://en.wikipedia.org/wiki/Secure_multi-party_computation)).

Two building blocks matter for ML:

- **Secret sharing.** A secret is split into shares such that any `t` shares reconstruct it and fewer reveal nothing. Shamir's scheme encodes the secret as the constant term of a random polynomial of degree `t−1` and gives each party a point on it ([Wikipedia: Secret sharing](https://en.wikipedia.org/wiki/Secret_sharing)). Additive sharing (shares sum to the secret) is the simplest and tolerates all but one corrupted party passively. Arithmetic on shares supports addition locally and multiplication with interaction (BGW-style protocols).
- **Oblivious transfer and garbled circuits.** Yao's millionaires' problem (1982) and the garbled-circuit protocol let two parties evaluate any Boolean circuit without revealing inputs. GMW extended this to multiple parties and to malicious security.

Two security models, with different costs: **semi-honest** (parties follow the protocol but try to learn from messages) and **malicious** (parties may deviate arbitrarily). Information-theoretic security with Shamir shares needs `t < n/2` against a passive adversary and `t < n/3` against an active one; computationally secure protocols (e.g. SPDZ with preprocessing and MACs) can tolerate a dishonest majority but pay in rounds and compute.

For federated learning, the most important special case is **secure aggregation**, which computes only a sum. Bonawitz et al.'s protocol gives each client a self-mask and pairwise masks shared via Diffie-Hellman:

```
y_u = x_u + b_u + Σ_{v>u} s_{uv} − Σ_{v<u} s_{vu}
server: Σ_u y_u = Σ_u x_u + Σ_u b_u + (pairwise masks cancel)
```

The server sees only the sum, and threshold secret sharing lets it reconstruct and subtract the masks of clients that dropped out. The 2016 protocol tolerates up to 1/3 of users failing and costs 1.73x communication expansion for 2^10 users with 2^20-dimensional 16-bit vectors, or 1.98x for 2^14 users and 2^24 dimensions ([arXiv:1611.04482](https://arxiv.org/abs/1611.04482)).

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Three clients send masked updates: x1 plus r1, x2 minus r1 plus r2, x3 minus r2. In the server's sum the masks cancel and only x1 plus x2 plus x3 remains.">
<defs><marker id="r429sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="26" width="130" height="58" rx="5"/><text class="s" x="80" y="50" text-anchor="middle">client 1</text><text class="mono s" x="80" y="70" text-anchor="middle">x₁ + r₁</text>
<rect class="bx" x="175" y="26" width="130" height="58" rx="5"/><text class="s" x="240" y="50" text-anchor="middle">client 2</text><text class="mono s" x="240" y="70" text-anchor="middle">x₂ − r₁ + r₂</text>
<rect class="bx" x="335" y="26" width="130" height="58" rx="5"/><text class="s" x="400" y="50" text-anchor="middle">client 3</text><text class="mono s" x="400" y="70" text-anchor="middle">x₃ − r₂</text>
<path class="la" d="M80,84 V128" marker-end="url(#r429sa)"/>
<path class="la" d="M240,84 V128" marker-end="url(#r429sa)"/>
<path class="la" d="M400,84 V128" marker-end="url(#r429sa)"/>
<rect class="bxa" x="130" y="132" width="220" height="46" rx="5"/>
<text class="s" x="240" y="153" text-anchor="middle">server sums the three messages</text>
<text class="mono s" x="240" y="171" text-anchor="middle">r₁ and r₂ cancel</text>
<path class="la" d="M240,178 V210" marker-end="url(#r429sa)"/>
<rect class="bxo" x="115" y="214" width="250" height="46" rx="5"/>
<text class="s" x="240" y="235" text-anchor="middle">server learns only the sum</text>
<text class="mono s" x="240" y="253" text-anchor="middle">x₁ + x₂ + x₃</text>
<text class="s m" x="240" y="282" text-anchor="middle">each message alone looks random; threshold sharing handles dropouts</text>
</svg>
<figcaption>Pairwise masks cancel in the sum, so the server learns the aggregate and never an individual update.</figcaption>
</figure>

SMPC is not a replacement for DP. MPC protects the *inputs to a computation* from the parties running it, but the output is exact, and an exact output can leak (e.g. a sum of two values where one is known). DP protects the *output* against any adversary, including one who sees the final model. The strong combination is MPC for aggregation plus DP noise on the aggregate, so no single party sees an update and the released result is DP. Homomorphic encryption is the other branch: a single data owner encrypts once, an untrusted server computes on ciphertexts, and the owner decrypts. It removes interaction but is computationally heavy and currently practical mainly for limited circuit depths ([Wikipedia: Homomorphic encryption](https://en.wikipedia.org/wiki/Homomorphic_encryption)).

## How the pieces fit

| Tool | What it protects | Trust assumption | Main cost |
|---|---|---|---|
| Differential privacy | The *output* (model, statistic) against any adversary | A curator (central) or local randomization | Utility loss from noise |
| DP-SGD | The training procedure | Central curator holds data | More compute; accuracy drop |
| Federated learning | Raw data location | Clients + server; server sees updates unless masked | Communication; non-IID instability |
| Secure aggregation / SMPC | Individual updates from the server or other parties | No single party sees an input; threshold of non-collusion | Crypto overhead; dropout handling |
| Homomorphic encryption | Data from the compute server | Data owner holds the key | Huge compute cost; limited depth |
| Compression / quantization | Bandwidth | Same as the base protocol | Tuning; interaction with privacy |

## Common failure modes

- **"We anonymized it."** Removing identifiers does not stop linkage, membership inference or memorization. Use DP if you need a promise.
- **"Federated learning is private."** Gradients leak; add secure aggregation and DP.
- **"ε = 10 is fine."** Without `δ`, the accountant and the unit of privacy, the number is not comparable. Report the full tuple.
- **Clipping bugs.** Per-example clipping is not the same as clipping the batch gradient; the latter has much larger sensitivity. Use a tested library.
- **Sampling assumptions.** The privacy amplification from Poisson sampling only applies if the batch really is Poisson-sampled; fixed-size batching needs a different analysis.
- **Secure aggregation without DP.** The server still sees the exact sum and can subtract a known client's contribution. MPC hides inputs, not outputs.
- **Non-IID data in FL.** FedAvg can diverge; use FedProx or personalization, and measure per-client accuracy, not only the average.

## Sources

- Dwork, McSherry, Nissim, Smith, *Calibrating Noise to Sensitivity in Private Data Analysis*, TCC 2006: https://link.springer.com/chapter/10.1007/11681878_14
- Dwork, Roth, *The Algorithmic Foundations of Differential Privacy*, 2014: https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf
- Wikipedia, *Differential privacy*: https://en.wikipedia.org/wiki/Differential_privacy
- Abadi et al., *Deep Learning with Differential Privacy*, CCS 2016: https://arxiv.org/abs/1607.00133
- Mironov, *Rényi Differential Privacy*, CSF 2017: https://arxiv.org/abs/1702.07476
- Papernot et al., *Semi-supervised Knowledge Transfer for Deep Learning from Private Training Data* (PATE), ICLR 2017: https://arxiv.org/abs/1610.05755
- McMahan et al., *Learning Differentially Private Recurrent Language Models*, ICLR 2018: https://arxiv.org/abs/1710.06963
- Yousefpour et al., *Opacus: User-Friendly Differential Privacy Library in PyTorch*, NeurIPS 2021 workshop: https://arxiv.org/abs/2109.12298
- Tramèr, Boneh, *Differentially Private Learning Needs Better Features (or Much More Data)*, ICLR 2021: https://arxiv.org/abs/2011.11660
- Bourtoule et al., *Machine Unlearning* (SISA), IEEE S&P 2021: https://arxiv.org/abs/1912.03817
- Shokri et al., *Membership Inference Attacks against Machine Learning Models*, IEEE S&P 2017: https://arxiv.org/abs/1610.05820
- Zhu et al., *Deep Leakage from Gradients*, NeurIPS 2019: https://arxiv.org/abs/1906.08935
- Carlini et al., *Extracting Training Data from Large Language Models*, USENIX Security 2021: https://arxiv.org/abs/2012.07805
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017: https://arxiv.org/abs/1602.05629
- Li et al., *Federated Optimization in Heterogeneous Networks* (FedProx), MLSys 2020: https://arxiv.org/abs/1812.06127
- Kairouz et al., *Advances and Open Problems in Federated Learning*, 2021: https://arxiv.org/abs/1912.04977
- Konečný et al., *Federated Learning: Strategies for Improving Communication Efficiency*, 2016: https://arxiv.org/abs/1610.05492
- Alistarh et al., *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding*, NeurIPS 2017: https://arxiv.org/abs/1610.02132
- Bonawitz et al., *Practical Secure Aggregation for Federated Learning on User-Held Data*, NIPS 2016 workshop: https://arxiv.org/abs/1611.04482
- Balle et al., *Differentially Private Summation with Multi-Message Shuffling*, 2019: https://arxiv.org/abs/1906.09116
- Wikipedia, *Secure multi-party computation*: https://en.wikipedia.org/wiki/Secure_multi-party_computation
- Wikipedia, *Secret sharing*: https://en.wikipedia.org/wiki/Secret_sharing
- Wikipedia, *Homomorphic encryption*: https://en.wikipedia.org/wiki/Homomorphic_encryption
