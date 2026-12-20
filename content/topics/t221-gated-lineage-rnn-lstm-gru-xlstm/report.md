# 221 — The gated lineage: RNN → LSTM → GRU → xLSTM

**Part:** 06 Sequence Models & Transformers > Recurrent Models: Memory Through Time
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Four generations of recurrent units, all answering one question: **how does a network keep a piece of information across many time steps?**

- **RNN** (1980s–90s): one hidden state, overwritten at every step through a weight matrix and a squashing function.
- **LSTM** (Hochreiter & Schmidhuber, 1997): a separate **cell state** updated mostly by *addition*, plus multiplicative gates that decide what to erase, write and read.
- **GRU** (Cho et al., 2014): the LSTM idea with the cell and hidden states merged and three gates cut to two.
- **xLSTM** (Beck et al., 2024): the LSTM skeleton with **exponential gates**, a normalizer, and two memory flavours, a scalar one (sLSTM) and a matrix one (mLSTM).

The through-line is the state update. Every step in the lineage makes the path that carries memory (and therefore gradient) shorter and more controllable.

## 1. The baseline: a vanilla RNN has no protected path

```text
hₜ = tanh(W_x · xₜ + W_h · hₜ₋₁ + b)
```

Backpropagation through time (BPTT) multiplies one Jacobian per step:

```text
∂hₜ/∂hₜ₋₁ = diag(1 − tanh²(...)) · W_h
```

so the gradient from step `k` to step `t` is a **product of `t − k` matrices and squashing derivatives**. If the effective per-step factor is below 1, the product collapses (0.9⁵⁰ ≈ 0.005); above 1 it explodes (1.1⁵⁰ ≈ 117). This is the vanishing/exploding gradient problem (Bengio, Simard & Frasconi, 1994, *Learning long-term dependencies with gradient descent is difficult*, IEEE TNN 5(2):157–166, https://doi.org/10.1109/72.279181).

The 1997 LSTM paper states it plainly: "error signals flowing backwards in time tend to either (1) blow up or (2) vanish: the temporal evolution of the backpropagated error exponentially depends on the size of the weights" (Hochreiter & Schmidhuber 1997, §1, https://www.bioinf.jku.at/publications/older/2604.pdf).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top: in an RNN the backward path crosses a weight matrix and a tanh derivative at every step. Bottom: in an LSTM the backward path through the cell state only multiplies by the forget gate, which can be close to one.">
<defs><marker id="r221a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r221a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The backward path through time</text>
<text class="s" x="20" y="52">RNN: hₜ = tanh(W_h·hₜ₋₁ + …)</text>
<text x="20" y="86">hₖ</text>
<path class="lw" d="M58,82 H 84" marker-end="url(#r221a1)"/>
<rect class="bxw" x="86" y="66" width="92" height="32" rx="5"/><text class="s" x="132" y="87" text-anchor="middle">× W_h, tanh′</text>
<path class="lw" d="M178,82 H 204" marker-end="url(#r221a1)"/>
<rect class="bx" x="206" y="66" width="44" height="32" rx="5"/><text x="228" y="87" text-anchor="middle">h₂</text>
<path class="lw" d="M250,82 H 276" marker-end="url(#r221a1)"/>
<rect class="bxw" x="278" y="66" width="92" height="32" rx="5"/><text class="s" x="324" y="87" text-anchor="middle">× W_h, tanh′</text>
<path class="lw" d="M370,82 H 396" marker-end="url(#r221a1)"/>
<rect class="bx" x="398" y="66" width="44" height="32" rx="5"/><text x="420" y="87" text-anchor="middle">h₁</text>
<text class="s wa" x="20" y="118">each step multiplies a matrix and a squashing derivative: it fades or explodes</text>
<line class="gr" x1="20" y1="134" x2="460" y2="134"/>
<text class="s" x="20" y="160">LSTM: cₜ = fₜ·cₜ₋₁ + iₜ·gₜ</text>
<text x="20" y="194">cₖ</text>
<path class="lo" d="M58,190 H 84" marker-end="url(#r221a2)"/>
<rect class="bxo" x="86" y="174" width="92" height="32" rx="5"/><text class="s" x="132" y="195" text-anchor="middle">× fₖ₊₁</text>
<path class="lo" d="M178,190 H 204" marker-end="url(#r221a2)"/>
<rect class="bx" x="206" y="174" width="44" height="32" rx="5"/><text x="228" y="195" text-anchor="middle">c₂</text>
<path class="lo" d="M250,190 H 276" marker-end="url(#r221a2)"/>
<rect class="bxo" x="278" y="174" width="92" height="32" rx="5"/><text class="s" x="324" y="195" text-anchor="middle">× f₂</text>
<path class="lo" d="M370,190 H 396" marker-end="url(#r221a2)"/>
<rect class="bx" x="398" y="174" width="44" height="32" rx="5"/><text x="420" y="195" text-anchor="middle">c₁</text>
<text class="s ok" x="20" y="226">the path is a product of gates: f ≈ 1 passes the gradient unchanged</text>
<text class="s m" x="20" y="244">no weight matrix and no tanh′ sit on this line</text>
</svg>
<figcaption>The RNN gradient crosses a matrix and a squashing derivative every step; the LSTM cell-state gradient only crosses the forget gate.</figcaption>
</figure>

## 2. LSTM (1997): a self-connected memory with gates

The 1997 paper's motivation is not only vanishing gradients but a **conflict** between storing and protecting information. With one set of input weights, the same weight must both write a value into a unit and ignore later irrelevant inputs ("input weight conflict"), and the same output weight must both expose the stored value and shield the rest of the net from it ("output weight conflict") (Hochreiter & Schmidhuber 1997, §3). Multiplicative gates resolve the conflict by giving the network separate control over write and read.

The design is a **constant error carousel** (CEC): a self-connected linear unit whose self-connection has fixed weight 1.0, so error can flow around it without decay. Two multiplicative units guard it: an input gate protecting the memory from irrelevant inputs, and an output gate protecting other units from irrelevant memory contents.

The exact 1997 cell (Hochreiter & Schmidhuber 1997, §4):

```text
s_cⱼ(t) = s_cⱼ(t−1) + y_inⱼ(t) · g(net_cⱼ(t))      internal state
y_cⱼ(t) = y_outⱼ(t) · h(s_cⱼ(t))                   cell output
```

where `g` squashes the cell input and `h` squashes the state on the way out. **There is no forget gate**: the state can only accumulate, never decay. The paper reports learning to "bridge minimal time lags in excess of 1000 discrete time steps by enforcing constant error flow through constant error carousels" (abstract).

## 3. The forget gate (Gers, Schmidhuber & Cummins, 2000)

The missing piece surfaced with *continual prediction*: when a sequence is really a stream of episodes, the network must be able to reset its memory at a boundary. Without a forget gate the cell state only grows, so old content permanently biases new episodes.

Gers, Schmidhuber & Cummins added it in *Learning to Forget: Continual Prediction with LSTM* (Neural Computation 12(10):2451–2471, 2000, https://doi.org/10.1162/089976600300015015):

```text
fₜ = σ(W_f · [hₜ₋₁, xₜ] + b_f)
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ
```

`fₜ` is a per-element dial from 0 (erase) to 1 (keep). A peephole variant lets each gate look at the cell state directly; Gers & Schmidhuber proposed it the same year for timing and counting tasks (*Recurrent Nets that Time and Count*, IJCNN 2000).

A practical detail with outsized effect: **initialise the forget-gate bias to 1.0**, not 0.0. At 0, σ(0) = 0.5 and the cell forgets half its memory at the first step; at 1, σ(1) ≈ 0.73 and the default is to remember. Jozefowicz et al. (2015, *An Empirical Exploration of Recurrent Network Architectures*, ICML, http://proceedings.mlr.press/v37/jozefowicz15.pdf) found this matters a lot in their architecture search.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Top: the 1997 cell state only accumulates, s t equals s t-1 plus i times g. Bottom: the 2000 cell adds a forget gate so s t equals f times s t-1 plus i times g, and f can reset the memory.">
<defs><marker id="r221b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r221b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">1997 vs 2000: what the forget gate changed</text>
<text class="s" x="20" y="48">1997: sₜ = sₜ₋₁ + iₜ·gₜ</text>
<rect class="bx" x="20" y="58" width="64" height="30" rx="4"/><text class="s mono" x="52" y="78" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M84,73 H 116" marker-end="url(#r221b1)"/>
<rect class="bxw" x="118" y="58" width="58" height="30" rx="4"/><text class="s mono" x="147" y="78" text-anchor="middle">× 1.0</text>
<path class="ln" d="M176,73 H 208" marker-end="url(#r221b1)"/>
<circle class="bxa" cx="224" cy="73" r="13"/><text x="224" y="78" text-anchor="middle">+</text>
<path class="la" d="M237,73 H 270" marker-end="url(#r221b2)"/>
<rect class="bxo" x="272" y="58" width="64" height="30" rx="4"/><text class="s mono" x="304" y="78" text-anchor="middle">sₜ</text>
<rect class="bx" x="192" y="106" width="64" height="28" rx="4"/><text class="s mono" x="224" y="125" text-anchor="middle">iₜ·gₜ</text>
<path class="ln" d="M224,106 V 88" marker-end="url(#r221b1)"/>
<text class="s m" x="352" y="78">fixed self-weight</text>
<line class="gr" x1="20" y1="146" x2="460" y2="146"/>
<text class="s" x="20" y="172">2000: sₜ = fₜ·sₜ₋₁ + iₜ·gₜ</text>
<rect class="bx" x="20" y="182" width="64" height="30" rx="4"/><text class="s mono" x="52" y="202" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M84,197 H 116" marker-end="url(#r221b1)"/>
<rect class="bxa" x="118" y="182" width="58" height="30" rx="4"/><text class="s mono" x="147" y="202" text-anchor="middle">× fₜ</text>
<path class="ln" d="M176,197 H 208" marker-end="url(#r221b1)"/>
<circle class="bxa" cx="224" cy="197" r="13"/><text x="224" y="202" text-anchor="middle">+</text>
<path class="la" d="M237,197 H 270" marker-end="url(#r221b2)"/>
<rect class="bxo" x="272" y="182" width="64" height="30" rx="4"/><text class="s mono" x="304" y="202" text-anchor="middle">sₜ</text>
<rect class="bx" x="192" y="230" width="64" height="28" rx="4"/><text class="s mono" x="224" y="249" text-anchor="middle">iₜ·gₜ</text>
<path class="ln" d="M224,230 V 212" marker-end="url(#r221b1)"/>
<text class="s ok" x="352" y="202">f can reset the belt</text>
</svg>
<figcaption>1997 had only an input and an output gate; the 2000 forget gate turned the accumulating carousel into a resettable belt.</figcaption>
</figure>

## 4. The input gate, the candidate, and THE key line

The input side has two parts: a **candidate** `gₜ = tanh(W_g·[hₜ₋₁, xₜ] + b_g)` proposing new content, and the **input gate** `iₜ = σ(W_i·[hₜ₋₁, xₜ] + b_i)` deciding how much of it to write.

The update itself:

```text
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ          ← the key line
```

Why this line matters, in calculus: the cell-state Jacobian is **diagonal**,

```text
∂cₜ/∂cₜ₋₁ = diag(fₜ)
```

No weight matrix, no tanh derivative. With `f ≈ 1` and `i ≈ 0` the update is the identity, so the gradient of the loss at step `t` reaches step `t−k` through a product of gates `∏ f` instead of a product of `W_h · tanh′`. The network can *learn* to open that path. The state is also unsquashed in the forward path, which is why the output needs a `tanh` before it is exposed.

Honest caveat: this does **not** make the gradient immortal. If every `f` is 0.9, the product is still 0.9⁵⁰. What changed is that the decay factor is a learned, per-element gate rather than the fixed spectral radius of `W_h`, and the shortest path is additive rather than a deep chain of nonlinearities.

## 5. The output gate and the full forward pass

```text
oₜ = σ(W_o · [hₜ₋₁, xₜ] + b_o)
hₜ = oₜ ⊙ tanh(cₜ)
```

The hidden state is a *read* of the memory, filtered by the output gate; the cell state is the memory itself.

Modern LSTM forward pass, all six lines:

```text
fₜ = σ(W_f·[hₜ₋₁, xₜ] + b_f)        # forget: what to erase
iₜ = σ(W_i·[hₜ₋₁, xₜ] + b_i)        # input: how much to write
gₜ = tanh(W_g·[hₜ₋₁, xₜ] + b_g)     # candidate: what to write
cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ            # cell update (the key line)
oₜ = σ(W_o·[hₜ₋₁, xₜ] + b_o)        # output: what to reveal
hₜ = oₜ ⊙ tanh(cₜ)                  # hidden state
```

**Library convention gotcha:** `torch.nn.LSTM` stores the four gate matrices in the order **i, f, g, o** (input, forget, cell, output) and computes `c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t`, `h_t = o_t ⊙ tanh(c_t)` (https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html). When you slice a fused weight matrix, that order is what you get.

## 6. Gradient flow: what the evidence says

- The cell path is the only path whose Jacobian is diagonal and gate-only. Gradients also flow through `h` and the gates, and those paths can still vanish.
- Exploding gradients remain possible, so gradient clipping is still standard for recurrent nets.
- Greff et al. (2015, *LSTM: A Search Space Odyssey*, arXiv:1503.04069, IEEE TNNLS 2017) ablated LSTM components and found the **forget gate** and the **output activation** the most critical; none of the eight variants was significantly better than vanilla LSTM. Later xLSTM authors cite this as "all components of the memory cell are crucial".
- Peepholes help timing-sensitive tasks but are usually omitted.

## 7. GRU (2014): one state, two gates

Cho et al., *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation* (EMNLP 2014, arXiv:1406.1078), keep the gating idea but merge the cell and hidden states and use two gates. The paper's own equations (5)–(8):

```text
rₜ = σ(W_r·xₜ + U_r·hₜ₋₁)              reset gate
zₜ = σ(W_z·xₜ + U_z·hₜ₋₁)              update gate
h̃ₜ = φ(W·xₜ + U·(rₜ ⊙ hₜ₋₁))          candidate
hₜ = zₜ ⊙ hₜ₋₁ + (1 − zₜ) ⊙ h̃ₜ        blend
```

Read it as an interpolation: `z ≈ 1` keeps the old state, `z ≈ 0` takes the candidate. The reset gate `r` decides how much of the old state the candidate is allowed to see. The GRU paper notes the LSTM "has a memory cell and four gating units ... compared to only two gating units in the proposed hidden unit".

**Convention gotcha:** the original paper puts `z` on the *old* state (`z·hₜ₋₁`). Many tutorials, including this site's ch10 long read, write `hₜ = (1 − z)·hₜ₋₁ + z·h̃ₜ`, which puts `z` on the *new* state. Both are the same model with the gate's polarity renamed; PyTorch's `torch.nn.GRU` follows the original (`h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}`, gate order r, z, n).

Trade-offs: 3 weight matrices instead of 4 (≈25% fewer parameters), one state instead of two, and keep/write are **coupled** (`z` and `1 − z` sum to 1), so the GRU cannot erase and write at the same time as independently as the LSTM can. Chung et al. (2014, arXiv:1412.3555) benchmarked them on polyphonic music and speech and "found GRU to be comparable to LSTM".

## 8. xLSTM (2024): exponential gating and two memories

Beck, Pöppel, Spanring, Auer, Prudnikova, Kopp, Klambauer, Brandstetter & Hochreiter, *xLSTM: Extended Long Short-Term Memory* (NeurIPS 2024, arXiv:2405.04517), name three limits of the classic LSTM:

1. **Cannot revise storage decisions.** Once written, a value can only be erased or overwritten through bounded gates.
2. **Limited storage capacity.** The memory is a scalar per cell, so a sequence summary must be compressed into `d` numbers.
3. **No parallelization.** The hidden-to-hidden recurrence forces one step after another.

The fix has two parts.

**Exponential gating, with normalization and stabilization.** Instead of `i = σ(·)`, use `i = exp(·)` (and `f = σ(·)` or `exp(·)`). Gates can now exceed 1, which lets a new input dominate and actually *revise* old content. Big gates overflow, so the sLSTM adds:

```text
nₜ = fₜ ⊙ nₜ₋₁ + iₜ                  normalizer state
hₜ = oₜ ⊙ (cₜ / nₜ)                 normalized read
mₜ = max(log fₜ + mₜ₋₁, log iₜ)      stabilizer state
i′ₜ = exp(log iₜ − mₜ),  f′ₜ = exp(log fₜ + mₜ₋₁ − mₜ)
```

**Two memory structures.**

- **sLSTM** keeps a scalar cell state `c ∈ R^d` like the LSTM and keeps **memory mixing**: recurrent matrices `R_z, R_i, R_f, R_o` let the hidden state of one cell influence the gates of the others. Multiple heads are possible, with mixing inside a head only.
- **mLSTM** promotes the memory to a **matrix** `C ∈ R^{d×d}` and drops memory mixing, which makes it fully parallelizable over time:

```text
Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ vₜ kₜᵀ       matrix cell state
nₜ = fₜ ⊙ nₜ₋₁ + iₜ ⊙ kₜ            normalizer (vector)
hₜ = oₜ ⊙ (Cₜ qₜ) / max(nₜᵀ qₜ, 1)  read by query q
```

This is a key-value associative memory: `vₜ kₜᵀ` writes a pair, `q` retrieves it, the forget gate is the decay rate and the input gate the learning rate. The covariance update rule goes back to Hebbian/BAM ideas (Sejnowski 1977; Dayan & Willshaw 1991; Fast Weight Programmers, Schmidhuber 1992), as the paper itself traces.

xLSTM blocks then wrap sLSTM or mLSTM in residual blocks with a gated MLP, and the paper reports favorable comparisons to Transformers and State Space Models of similar size on SlimPajama.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Left: sLSTM stores a vector of scalar cells, divided by a normalizer, with hidden state mixing across cells. Right: mLSTM stores a d by d matrix, written by value times key and read by a query.">
<defs><marker id="r221c1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r221c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two memories in xLSTM</text>
<text class="s ac" x="20" y="48">sLSTM: scalar memory, mixing</text>
<rect class="bxa" x="24" y="58" width="26" height="26"/><rect class="bxa" x="54" y="58" width="26" height="26"/><rect class="bxa" x="84" y="58" width="26" height="26"/><rect class="bxa" x="114" y="58" width="26" height="26"/><rect class="bxa" x="144" y="58" width="26" height="26"/><rect class="bxa" x="174" y="58" width="26" height="26"/>
<text class="s m" x="24" y="102">c ∈ Rᵈ, one cell per feature</text>
<text class="s mono" x="20" y="124">cₜ = fₜ·cₜ₋₁ + iₜ·gₜ</text>
<text class="s mono" x="20" y="144">hₜ = oₜ·(cₜ / nₜ)</text>
<text class="s" x="20" y="168">i, f can be exponential; nₜ and mₜ</text>
<text class="s" x="20" y="186">keep them from overflowing</text>
<text class="s" x="20" y="210">R matrices mix h across cells</text>
<line class="gr" x1="248" y1="36" x2="248" y2="224"/>
<text class="s ac" x="266" y="48">mLSTM: matrix memory, parallel</text>
<rect class="bx" x="266" y="58" width="18" height="18"/><rect class="bx" x="286" y="58" width="18" height="18"/><rect class="bx" x="306" y="58" width="18" height="18"/><rect class="bx" x="326" y="58" width="18" height="18"/><rect class="bx" x="346" y="58" width="18" height="18"/>
<rect class="bx" x="266" y="78" width="18" height="18"/><rect class="bx" x="286" y="78" width="18" height="18"/><rect class="bx" x="306" y="78" width="18" height="18"/><rect class="bx" x="326" y="78" width="18" height="18"/><rect class="bx" x="346" y="78" width="18" height="18"/>
<rect class="bx" x="266" y="98" width="18" height="18"/><rect class="bx" x="286" y="98" width="18" height="18"/><rect class="bx" x="306" y="98" width="18" height="18"/><rect class="bx" x="326" y="98" width="18" height="18"/><rect class="bx" x="346" y="98" width="18" height="18"/>
<rect class="bx" x="266" y="118" width="18" height="18"/><rect class="bx" x="286" y="118" width="18" height="18"/><rect class="bx" x="306" y="118" width="18" height="18"/><rect class="bx" x="326" y="118" width="18" height="18"/><rect class="bx" x="346" y="118" width="18" height="18"/>
<rect class="bx" x="266" y="138" width="18" height="18"/><rect class="bx" x="286" y="138" width="18" height="18"/><rect class="bx" x="306" y="138" width="18" height="18"/><rect class="bx" x="326" y="138" width="18" height="18"/><rect class="bx" x="346" y="138" width="18" height="18"/>
<text class="s m" x="266" y="176">C: d × d numbers</text>
<text class="s mono" x="266" y="198">Cₜ = fₜ·Cₜ₋₁ + iₜ·vₜ·kₜᵀ</text>
<text class="s mono" x="266" y="218">hₜ = Cₜ·qₜ / max(nₜᵀqₜ, 1)</text>
</svg>
<figcaption>sLSTM keeps the scalar cell but mixes hidden states across cells; mLSTM stores a matrix written by keys and values and read by a query, so it parallelizes over time.</figcaption>
</figure>

## The lineage in one table

| Model | Year | State | Gates | Update | Fixes | Leaves |
|---|---|---|---|---|---|---|
| RNN | 1980s–90s | `h` | none | `h = tanh(W_x x + W_h h)` | — | vanishing/exploding gradient |
| LSTM | 1997 (f: 2000) | `c`, `h` | `i`, `o` (+`f`) | `c = f·c + i·g` | constant error flow | sequential, scalar memory |
| GRU | 2014 | `h` | `z`, `r` | `h = z·h + (1−z)·h̃` | fewer parameters | keep/write coupled |
| xLSTM | 2024 | `c` (s) or `C` (m), `h` | exp `i`, `f`, `o` | normalized, stabilized | revise, capacity, parallel mLSTM | sLSTM still sequential |

## Relationship to the lane

This is the second item of **Recurrent Models: Memory Through Time** (220 = the vanilla RNN, 221 = this lineage, 222 = putting RNNs to work). It is also the bridge to the next section, *Seq2Seq and the Birth of Attention*: the sequential bottleneck that LSTM/GRU never solved is exactly what attention removes.

## The single fact

**The whole lineage turns on one line: `cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ`.** Because the cell state is updated by addition, `∂cₜ/∂cₜ₋₁ = diag(fₜ)` — a product of learned gates instead of a product of weight matrices and tanh derivatives. The 1997 LSTM built the carousel around that idea (input and output gates only); Gers et al. added the forget gate in 2000 so it could reset; the GRU got the same gradient shortcut with one state and two gates; and the xLSTM kept the LSTM skeleton but made the gates exponential (with a normalizer and stabilizer) and the memory a matrix, which also makes the mLSTM parallel over time.

## What is still missing

- A worked numeric trace of one LSTM and one GRU step on the weather example (hand arithmetic, not just equations). (Lab work.)
- The chunkwise parallel form of the mLSTM recurrence (Appendix A.3 of the xLSTM paper) is not derived here. (Next pass.)
- Concrete xLSTM perplexity numbers from the paper's tables. (Next pass.)
- GRU vs LSTM head-to-head at scale: the evidence is still mostly "comparable". (Open.)

## Next targets

- Item 222: Putting RNNs to work.
- Item 223: Encoder-decoder with RNNs (the path into attention).
