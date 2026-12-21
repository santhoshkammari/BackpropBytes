# State Space Models & Mamba

*Beyond O(n²) · Selective state spaces · The emerging challenger*

## Idea
State space models come from control theory. They act like a linear RNN that can also be trained as a fast convolution. Mamba makes the model choose, per token, what to remember, which gives linear cost in sequence length.

## Picture
```mermaid
flowchart LR
    accTitle: State Space Models & Mamba
    accDescr: Flowchart: Continuous SSM x' = Ax + Bu, y = Cx; Discrete recurrence = linear RNN; Training: kernel K + FFT; Inference: recurrence, O(1) per step; HiPPO A matrix: long memory; S4: ...
  A["Continuous SSM<br/>x' = Ax + Bu, y = Cx"] -->|"zero-order hold, step Δ"| B["Discrete recurrence = linear RNN"]
  B --> C["Training: kernel K + FFT"]
  B --> D["Inference: recurrence, O(1) per step"]
  E["HiPPO A matrix: long memory"] --> F["S4: fixed A, B, C"]
  C --> F
  F -->|"B, C, Δ depend on input"| G["Mamba: selective SSM"]
  G --> H["Hardware-aware parallel scan in SRAM"]
  G --> I["Mamba-2: SSM and attention duality"]
  I --> J["Hybrids such as Jamba"]
```

State space models (SSMs) challenge Transformer's quadratic attention cost. Borrowed from control theory (modeling dynamic systems since 1960s) — SSMs process sequences with *linear* complexity while capturing dependencies thousands of steps back. **S4** (Gu et al., 2022) proved concept; **Mamba** (Gu & Dao, 2023) made it competitive. This section builds both from first principles.

## A Thermostat That Learns

Imagine building smart thermostat. Not fixed-schedule kind — one that *understands* thermal dynamics of house. Monitors temperature every minute, predicts what happens next.

House at 68°F. Furnace blasting at some intensity. Outside 30°F and dropping. What will temperature be one minute from now?

Following earlier RNN sections, you might reach for recurrent network. Feed current temperature, maintain hidden state, predict next value. Works. But engineers designing actual thermostats solved this since 1960s with different tool: **state space equations**. Describe how system's internal state evolves over time, how inputs push it around, how we observe behavior.

Thermostat = running example through this section. Starts tiny — one room, one sensor, one input. Grows into something much more interesting by end.

## The State Space Equations

Core math. Continuous-time **state space model** described by two equations:

```text
# The state space equations (math, not code):
#
# x'(t) = A · x(t) + B · u(t)     ← how the hidden state evolves
# y(t)  = C · x(t) + D · u(t)     ← what we observe
```

Unpacking each symbol via thermostat. **x(t)** = *hidden state* — everything system "remembers" at time t. For thermostat: small vector [wall temperature, air temperature, residual heat in furnace]. Can't directly measure all, but they influence what happens next.

**u(t)** = input signal — furnace setting, maybe outside temperature reading. **y(t)** = output — temperature reading on thermostat display.

Matrices: **A** governs how state evolves on its own. In thermostat, captures physics: heat dissipates through walls at some rate, furnace core cools when off, air temperature drifts toward wall temperature. **B** maps input to state — how much cranking furnace changes internal heat. **C** maps state to observation — sensor reads air temperature, not wall temperature. **D** = direct skip connection from input to output, often dropped in practice.

First equation: *rate of change* of state (x'(t) = derivative) depends on current state position and arriving input. Second equation: output = linear readout of state.

<figure class="dg">
<svg viewBox="0 0 500 230" role="img" aria-label="Block diagram of the state space model: input u goes through B into a sum, is integrated into the state x, and C reads x out as y. A feeds the state back into the sum. D is an optional skip from u to y."><title>Block diagram of the state space model: input u goes through B into a sum, is integrated into the state x, and C reads x out as y. A feeds the state back into the sum. D is an optional skip from u to y.</title><desc>Input enters the state through B, A keeps changing the state, and C reads the state out; D is a skip that is often dropped.</desc>
<defs><marker id="b1005a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1005b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text x="12" y="95">u(t)</text>
<path class="la" d="M48,90 H66" marker-end="url(#b1005b)"/>
<rect class="bxa" x="68" y="72" width="44" height="36" rx="5"/><text x="90" y="95" text-anchor="middle">B</text>
<path class="la" d="M112,90 H138" marker-end="url(#b1005b)"/>
<circle class="bx" cx="152" cy="90" r="12"/><text x="152" y="95" text-anchor="middle">+</text>
<text class="s" x="175" y="66" text-anchor="middle">x'(t)</text>
<path class="la" d="M164,90 H186" marker-end="url(#b1005b)"/>
<rect class="bxa" x="188" y="72" width="88" height="36" rx="5"/><text x="232" y="95" text-anchor="middle">integrate</text>
<text class="s" x="303" y="82" text-anchor="middle">x(t)</text>
<path class="la" d="M276,90 H330" marker-end="url(#b1005b)"/>
<rect class="bxa" x="332" y="72" width="44" height="36" rx="5"/><text x="354" y="95" text-anchor="middle">C</text>
<path class="la" d="M376,90 H402" marker-end="url(#b1005b)"/>
<circle class="bx" cx="416" cy="90" r="12"/><text x="416" y="95" text-anchor="middle">+</text>
<path class="la" d="M428,90 H450" marker-end="url(#b1005b)"/>
<text x="454" y="95">y(t)</text>
<path class="ln" d="M304,90 V150 H262" marker-end="url(#b1005a)"/>
<rect class="bx" x="200" y="132" width="60" height="36" rx="5"/><text x="230" y="155" text-anchor="middle">A</text>
<path class="ln" d="M200,150 H152 V104" marker-end="url(#b1005a)"/>
<text class="s m" x="230" y="188" text-anchor="middle">state feeds back</text>
<path class="ln dash" d="M56,90 V40 H198" marker-end="url(#b1005a)"/>
<rect class="bx dash" x="200" y="22" width="60" height="36" rx="5"/><text x="230" y="45" text-anchor="middle">D</text>
<path class="ln dash" d="M260,40 H416 V76" marker-end="url(#b1005a)"/>
<text class="s m" x="338" y="32" text-anchor="middle">skip, often dropped</text>
<text class="s ac" x="250" y="216" text-anchor="middle">x(t) = summary of all past input</text>
</svg>
<figcaption>Input enters the state through B, A keeps changing the state, and C reads the state out; D is a skip that is often dropped.</figcaption>
</figure>

First reaction: "fancy linear system, how could it model language?" Key realization: **state x(t) = compressed summary of entire input history**. Every past input left fingerprint on x(t), decayed and mixed by A matrix. That's what makes SSMs relevant for sequence modeling.

## From Continuous to Discrete

Those equations describe system evolving in continuous time — temperature changing smoothly. But thermostat samples once per minute. Language model processes one token at a time. Need to convert continuous equations into discrete steps.

Process called **discretization**. Most common technique: **zero-order hold**. Idea: assume input u(t) stays constant between sample points. Furnace set to "high" at time k? Stays "high" until next sample at k+1.

Under that assumption, solve differential equation exactly → discrete versions of A and B:

```text
# Zero-order hold discretization:
#
# Ā = exp(A · Δ)                   ← matrix exponential
# B̄ = (Ā - I) · A⁻¹ · B           ← integrated input effect
#
# Now the recurrence is:
# x_k = Ā · x_{k-1} + B̄ · u_k     ← new state from old state + input
# y_k = C · x_k                    ← output readout
```

That recurrence: x\_k = Ā · x\_{k-1} + B̄ · u\_k. New state = linear combination of previous state + current input. Squint and it looks *exactly* like vanilla RNN — hidden state × weight matrix + input × another weight matrix.

Not coincidence. SSM *is* a linear RNN. Two crucial differences make it much more powerful than earlier RNNs. First: A matrix isn't random — comes from carefully designed continuous-time system. Second difference even more important — explored next.

About step size **Δ**: controls how much continuous dynamics happen between each discrete step. Large Δ = big jumps, system evolves lot between samples. Small Δ = tiny steps, system barely changes. Think of it as "playback speed" of underlying continuous process. This knob becomes very important in Mamba.

## The Convolution–Recurrence Trick

This is the part that made me sit up.

We have recurrence: x\_k = Ā · x\_{k-1} + B̄ · u\_k. Unroll from beginning, x\_0 = 0 (empty state). Step 1: state = B̄ · u\_1. Step 2: Ā · B̄ · u\_1 + B̄ · u\_2. Step 3: Ā² · B̄ · u\_1 + Ā · B̄ · u\_2 + B̄ · u\_3.

Output at step k, after applying C:

```text
# y_k = C · Ā^(k-1) · B̄ · u_1
#     + C · Ā^(k-2) · B̄ · u_2
#     + ...
#     + C · B̄ · u_k
#
# This is a weighted sum of all past inputs!
# The weights form a fixed kernel:
#
# K = [C·B̄,  C·Ā·B̄,  C·Ā²·B̄,  ...,  C·Ā^(L-1)·B̄]
#
# And y = K ∗ u    (where ∗ means convolution)
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Output at step 4 is a weighted sum of inputs u1 to u4. The weights are C times A-bar to a power times B-bar, larger for newer inputs. The same kernel K is used at every step, so y equals K convolved with u."><title>Output at step 4 is a weighted sum of inputs u1 to u4. The weights are C times A-bar to a power times B-bar, larger for newer inputs. The same kernel K is used at every step, so y equals K convolved with u.</title><desc>Each output mixes all past inputs with fixed weights from A, B, C; newer inputs get the larger weights here because old ones decay through Ā.</desc>
<defs><marker id="b1005c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Output at step k = 4</text>
<rect class="bxa" x="36" y="132" width="48" height="28"/><text class="s" x="60" y="124" text-anchor="middle">C·Ā³·B̄</text>
<rect class="bxa" x="116" y="114" width="48" height="46"/><text class="s" x="140" y="106" text-anchor="middle">C·Ā²·B̄</text>
<rect class="bxa" x="196" y="88" width="48" height="72"/><text class="s" x="220" y="80" text-anchor="middle">C·Ā·B̄</text>
<rect class="bxa" x="276" y="52" width="48" height="108"/><text class="s" x="300" y="44" text-anchor="middle">C·B̄</text>
<line class="gr" x1="20" y1="160" x2="330" y2="160"/>
<text x="60" y="180" text-anchor="middle">u₁</text><text x="140" y="180" text-anchor="middle">u₂</text><text x="220" y="180" text-anchor="middle">u₃</text><text x="300" y="180" text-anchor="middle">u₄</text>
<text class="s m" x="60" y="198" text-anchor="middle">oldest</text><text class="s m" x="300" y="198" text-anchor="middle">newest</text>
<path class="ln" d="M60,206 V234" marker-end="url(#b1005c)"/><path class="ln" d="M140,190 V234" marker-end="url(#b1005c)"/><path class="ln" d="M220,190 V234" marker-end="url(#b1005c)"/><path class="ln" d="M300,206 V234" marker-end="url(#b1005c)"/>
<rect class="bxo" x="30" y="236" width="300" height="34" rx="5"/><text x="180" y="258" text-anchor="middle">y₄ = sum of weight × input</text>
<line class="gr" x1="342" y1="40" x2="342" y2="220"/>
<text class="h" x="354" y="60">kernel K</text>
<text class="s" x="354" y="84">K₀ = C·B̄</text>
<text class="s" x="354" y="102">K₁ = C·Ā·B̄</text>
<text class="s" x="354" y="120">K₂ = C·Ā²·B̄ …</text>
<text class="s m" x="354" y="146">same K slides</text>
<text class="s m" x="354" y="164">over every step:</text>
<text class="ac" x="354" y="186">y = K ∗ u</text>
<text class="s ok" x="354" y="210">FFT: O(n log n)</text>
</svg>
<figcaption>Each output mixes all past inputs with fixed weights from A, B, C; newer inputs get the larger weights here because old ones decay through Ā.</figcaption>
</figure>

Key insight: output at every position = weighted combination of *all previous inputs*. Weights determined entirely by matrices A, B, C and step size Δ. Weights form fixed pattern — a **convolution kernel**. Convolutions computed in parallel via Fast Fourier Transform (FFT), O(n log n) time.

This is the magic: same model has **two faces**.

During **training**: entire sequence available → compute kernel K once, convolve with full input. FFT makes it parallel and fast — no sequential bottleneck, no vanishing gradients from unrolling through time.

During **inference**: tokens arrive one at a time → run recurrence. Previous state × Ā, add B̄ × new input, read out with C. Each step O(1) in time and memory. State = fixed size regardless of tokens processed.

Compare to earlier sequence models. RNNs = recurrences — O(1) per step at inference, but painfully sequential during training, vanishing gradients. Transformers = parallel during training (great!), but attention costs O(n²) for length n, KV cache grows linearly at inference.

SSMs get O(n log n) parallel training *and* O(1)-per-step inference. "There has to be a catch." There is. Not where expected.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Two faces of one SSM. Training: all inputs go through one FFT convolution with kernel K and all outputs come out at once, O(n log n). Inference: each new input updates a fixed-size state with x = A-bar x + B-bar u, then y = C x, O(1) per step. A table compares RNN, Transformer and SSM cost."><title>Two faces of one SSM. Training: all inputs go through one FFT convolution with kernel K and all outputs come out at once, O(n log n). Inference: each new input updates a fixed-size state with x = A-bar x + B-bar u, then y = C x, O(1) per step. A table compares RNN, Transformer and SSM cost.</title><desc>One set of weights, two ways to run it: a parallel convolution for training and a cheap recurrence for generation.</desc>
<defs><marker id="b1005d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1005e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Training</text>
<text class="s m" x="20" y="42">whole sequence known</text>
<rect class="bx" x="20" y="56" width="32" height="26"/><text x="36" y="74" text-anchor="middle">u₁</text>
<rect class="bx" x="56" y="56" width="32" height="26"/><text x="72" y="74" text-anchor="middle">u₂</text>
<rect class="bx" x="92" y="56" width="32" height="26"/><text x="108" y="74" text-anchor="middle">u₃</text>
<text class="m" x="144" y="74" text-anchor="middle">…</text>
<rect class="bx" x="164" y="56" width="32" height="26"/><text x="180" y="74" text-anchor="middle">u_L</text>
<path class="la" d="M108,84 V108" marker-end="url(#b1005d)"/>
<rect class="bxa" x="20" y="110" width="196" height="36" rx="5"/><text x="118" y="133" text-anchor="middle">K ∗ u with FFT</text>
<path class="la" d="M108,146 V170" marker-end="url(#b1005d)"/>
<rect class="bxo" x="20" y="172" width="32" height="26"/><text x="36" y="190" text-anchor="middle">y₁</text>
<rect class="bxo" x="56" y="172" width="32" height="26"/><text x="72" y="190" text-anchor="middle">y₂</text>
<rect class="bxo" x="92" y="172" width="32" height="26"/><text x="108" y="190" text-anchor="middle">y₃</text>
<text class="m" x="144" y="190" text-anchor="middle">…</text>
<rect class="bxo" x="164" y="172" width="32" height="26"/><text x="180" y="190" text-anchor="middle">y_L</text>
<text class="s" x="20" y="220">all outputs at once</text>
<text class="s ok" x="20" y="238">O(n log n), parallel</text>
<line class="gr" x1="240" y1="10" x2="240" y2="244"/>
<text class="h" x="260" y="24">Inference</text>
<text class="s m" x="260" y="42">one token at a time</text>
<rect class="bx" x="330" y="56" width="60" height="26"/><text x="360" y="74" text-anchor="middle">u_k</text>
<path class="la" d="M360,84 V108" marker-end="url(#b1005d)"/>
<text class="s m" x="380" y="102">x: fixed size</text>
<rect class="bxa" x="270" y="110" width="180" height="36" rx="5"/><text x="360" y="133" text-anchor="middle">x = Ā·x + B̄·u_k</text>
<path class="ln" d="M450,140 H470 V116 H453" marker-end="url(#b1005e)"/>
<path class="la" d="M360,146 V170" marker-end="url(#b1005d)"/>
<rect class="bxo" x="310" y="172" width="100" height="26"/><text x="360" y="190" text-anchor="middle">y_k = C·x</text>
<text class="s" x="260" y="220">fixed memory, any length</text>
<text class="s ok" x="260" y="238">O(1) per step</text>
<line class="gr" x1="20" y1="258" x2="460" y2="258"/>
<text class="s m" x="20" y="280">model</text><text class="s m" x="150" y="280">training</text><text class="s m" x="310" y="280">inference, per token</text>
<text x="20" y="304">RNN</text><text class="s wa" x="150" y="304">sequential</text><text class="s ok" x="310" y="304">O(1)</text>
<text x="20" y="326">Transformer</text><text class="s" x="150" y="326">parallel, O(n²)</text><text class="s wa" x="310" y="326">KV cache grows</text>
<text x="20" y="348">SSM (S4)</text><text class="s ok" x="150" y="348">O(n log n), parallel</text><text class="s ok" x="310" y="348">O(1), fixed state</text>
</svg>
<figcaption>One set of weights, two ways to run it: a parallel convolution for training and a cheap recurrence for generation.</figcaption>
</figure>

## HiPPO — Teaching the State to Remember

Catch = A matrix. Random A → recurrence either explodes (eigenvalues > 1 amplify states exponentially) or decays (eigenvalues &lt; 1 shrink old inputs to zero). Either way, model forgets distant past. Same vanishing/exploding gradient problem that plagued vanilla RNNs.

Back to thermostat. System needs to remember window opened 3 hours ago — room still hasn't recovered. Random A matrix loses that info within few time steps. Need A matrix specifically designed to preserve long-range history.

Enter **HiPPO** — **High-order Polynomial Projection Operator**. Name sounds intimidating, intuition isn't.

Think of it: watching stock price over course of day. At any moment, want to recall general shape of price curve over entire day so far — not every tick, but trend, bumps, overall trajectory. One way: fit polynomial to price history. Degree-0 = average. Degree-1 = average + slope. Degree-2 adds curvature. Higher degrees capture finer details.

HiPPO says: at every time step, maintain coefficients representing best polynomial fit to entire input history. Uses **Legendre polynomials** — family of orthogonal polynomials studied for centuries. Orthogonal = each coefficient captures independent information about history, no redundancy.

Beautiful part: specific matrix A (HiPPO matrix) exists such that running recurrence x\_k = Ā · x\_{k-1} + B̄ · u\_k with this particular A → state x\_k *automatically* encodes optimal polynomial approximation of everything seen so far. State is, provably, best possible fixed-size compression of input history.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A noisy input history over time with a smooth polynomial fit on top. The fit's coefficients c0 to c3, meaning average, slope, curve and finer detail, are the state x_k."><title>A noisy input history over time with a smooth polynomial fit on top. The fit's coefficients c0 to c3, meaning average, slope, curve and finer detail, are the state x_k.</title><desc>With the HiPPO matrix, the state holds the Legendre coefficients of a polynomial that fits everything seen so far.</desc>
<defs><marker id="b1005f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M30,170 H300 M30,170 V40"/>
<text class="s m" x="36" y="50">input so far</text>
<text class="s m" x="300" y="188" text-anchor="end">time →</text>
<line class="gr dash" x1="290" y1="40" x2="290" y2="170"/><text class="s ac" x="290" y="34" text-anchor="middle">now</text>
<path class="ln" d="M30,120 L45,100 L60,130 L75,90 L90,110 L105,70 L120,95 L135,85 L150,120 L165,105 L180,140 L195,115 L210,130 L225,95 L240,110 L255,80 L270,100 L285,90"/>
<path class="la dash" d="M30,112 C90,78 150,140 210,118 S270,86 290,92"/>
<path class="ln" d="M30,202 h20"/><text class="s" x="56" y="206">raw input</text>
<path class="la dash" d="M150,202 h20"/><text class="s" x="176" y="206">polynomial fit</text>
<path class="la" d="M300,105 H336" marker-end="url(#b1005f)"/>
<text class="h" x="340" y="40">state x_k</text>
<rect class="bxa" x="340" y="52" width="130" height="28" rx="4"/><text x="350" y="71">c₀ average</text>
<rect class="bxa" x="340" y="84" width="130" height="28" rx="4"/><text x="350" y="103">c₁ slope</text>
<rect class="bxa" x="340" y="116" width="130" height="28" rx="4"/><text x="350" y="135">c₂ curve</text>
<rect class="bxa" x="340" y="148" width="130" height="28" rx="4"/><text x="350" y="167">c₃ finer</text>
<text class="s m" x="30" y="230">HiPPO A: state = best fit of the whole history</text>
</svg>
<figcaption>With the HiPPO matrix, the state holds the Legendre coefficients of a polynomial that fits everything seen so far.</figcaption>
</figure>

Still developing intuition for *why* this particular matrix has this property — derivation involves measure theory and function approximation. Practical takeaway: models initialized with HiPPO capture dependencies thousands of steps back, where vanilla RNNs and even LSTMs fail completely.

HiPPO's A matrix isn't learned weight in usual sense. More like architectural choice — carefully designed inductive bias giving model head start on remembering. Difference between memorizing phone number by staring (random A) vs. using mnemonic system (HiPPO). Same brain, radically different retention.

## S4 — Making It Practical

HiPPO gave right A matrix. Convolution–recurrence duality gave two compute modes. Engineering problem remained: computing kernel K = [C·B̄, C·Ā·B̄, C·Ā²·B̄, ...] requires repeated matrix powers of Ā — expensive for large state dimensions and long sequences.

**S4** — Structured State Spaces for Sequence Modeling (Gu et al., 2022) — solved this by exploiting HiPPO matrix structure. HiPPO A has low-rank-plus-diagonal structure. S4 decomposes kernel computation using **Cauchy kernels** from numerical linear algebra, reducing cost dramatically. Details dense, but effect practical: compute SSM kernel for thousands of tokens in reasonable time on GPU.

S4 = proof SSMs could compete with transformers on real benchmarks. **Long Range Arena** — suite of tasks testing long-range dependency modeling — became proving ground. Tasks: classifying document by full content (1K–4K length), determining if two points connected by path in image (1K–16K), matching patterns in long byte-level sequences. Transformers struggled on several. S4 crushed them, often by wide margins, fraction of compute.

But S4 had fundamental limitation. Time to confront it.

Matrices A, B, C in S4 are **fixed**. Don't change based on what model sees. Every token processed with exact same dynamics. "the" and "emergency" pass through identical state transitions. Model has no ability to *selectively* pay more attention to some inputs and less to others.

For thermostat: processing "window opened" with same weight as "furnace humming at steady state." One demands immediate state changes. Other = background noise. Fixed-parameter SSM can't tell difference.

## Mamba — The Selective Revolution

**Mamba** (Gu & Dao, December 2023) makes one change to SSM framework. One change. Transforms entire field.

In S4: B, C, Δ learned once during training, applied identically to every token. In Mamba: **B, C, and Δ become functions of current input**.

```text
# S4 (fixed parameters):
# x_k = Ā · x_{k-1} + B̄ · u_k        ← same Ā, B̄ for every token

# Mamba (selective parameters):
# B_k = Linear(u_k)                    ← B depends on this token
# C_k = Linear(u_k)                    ← C depends on this token
# Δ_k = softplus(Linear(u_k))          ← step size depends on this token
# Ā_k, B̄_k = discretize(A, B_k, Δ_k)  ← discretize with token-specific params
# x_k = Ā_k · x_{k-1} + B̄_k · u_k    ← dynamics change per token!
```

Connecting back to thermostat. S4: every temperature reading processed with same dynamics — 68°F during normal operation updates state same way as sudden spike to 95°F indicating fire. Mamba: system *looks at incoming reading* and adjusts behavior on fly. Boring expected reading? Small Δ — barely update state. Alarming anomaly? Large Δ — write strongly into memory.

Step size Δ = crucial lever. Large Δ → discretized Ā\_k shrinks toward zero (exp(A · Δ) decays faster) → model *forgets* more old state, writes new input forcefully. Small Δ → model *preserves* existing state, barely notices new input.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Mamba selection. The token u_k goes through Linear layers to make B_k and C_k, and through softplus of Linear to make delta_k. A fixed A is discretized with B_k and delta_k, the recurrence updates the state, and C_k reads out y_k. Small delta keeps the old state; large delta writes the new input."><title>Mamba selection. The token u_k goes through Linear layers to make B_k and C_k, and through softplus of Linear to make delta_k. A fixed A is discretized with B_k and delta_k, the recurrence updates the state, and C_k reads out y_k. Small delta keeps the old state; large delta writes the new input.</title><desc>B, C and Δ are computed from each token, so the token itself decides how much of the old state to keep and how much new input to write.</desc>
<defs><marker id="b1005g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="190" y="12" width="100" height="32" rx="5"/><text x="240" y="33" text-anchor="middle">token u_k</text>
<path class="la" d="M220,44 L96,72" marker-end="url(#b1005g)"/>
<path class="la" d="M240,44 V72" marker-end="url(#b1005g)"/>
<path class="la" d="M260,44 L384,72" marker-end="url(#b1005g)"/>
<rect class="bx" x="30" y="74" width="120" height="34" rx="5"/><text class="s" x="90" y="95" text-anchor="middle">Linear → B_k</text>
<rect class="bx" x="180" y="74" width="120" height="34" rx="5"/><text class="s" x="240" y="95" text-anchor="middle">softplus → Δ_k</text>
<rect class="bx" x="330" y="74" width="120" height="34" rx="5"/><text class="s" x="390" y="95" text-anchor="middle">Linear → C_k</text>
<path class="la" d="M90,108 V138" marker-end="url(#b1005g)"/>
<path class="la" d="M240,108 V138" marker-end="url(#b1005g)"/>
<rect class="bxa" x="30" y="140" width="270" height="34" rx="5"/><text class="s" x="165" y="161" text-anchor="middle">discretize(A, B_k, Δ_k)</text>
<text class="s m" x="310" y="161">A fixed</text>
<path class="la" d="M165,174 V202" marker-end="url(#b1005g)"/>
<text class="s m" x="173" y="192">Ā_k, B̄_k</text>
<rect class="bxa" x="30" y="204" width="270" height="34" rx="5"/><text class="s" x="165" y="225" text-anchor="middle">x_k = Ā_k·x_{k-1} + B̄_k·u_k</text>
<path class="la" d="M300,221 H328" marker-end="url(#b1005g)"/>
<path class="la" d="M390,108 V202" marker-end="url(#b1005g)"/>
<rect class="bxo" x="330" y="204" width="120" height="34" rx="5"/><text class="s" x="390" y="225" text-anchor="middle">y_k = C_k·x_k</text>
<line class="gr" x1="20" y1="256" x2="460" y2="256"/>
<text x="20" y="284">small Δ</text>
<rect class="bxo" x="100" y="268" width="220" height="24"/><text class="s" x="210" y="284" text-anchor="middle">old state kept</text>
<rect class="bxa" x="320" y="268" width="24" height="24"/>
<text class="s m" x="356" y="284">filler token</text>
<text x="20" y="322">large Δ</text>
<rect class="bxo" x="100" y="306" width="30" height="24"/>
<rect class="bxa" x="130" y="306" width="214" height="24"/><text class="s" x="237" y="322" text-anchor="middle">new input written</text>
<text class="s m" x="356" y="322">key token</text>
</svg>
<figcaption>B, C and Δ are computed from each token, so the token itself decides how much of the old state to keep and how much new input to write.</figcaption>
</figure>

Confusing at first. Expected "selective" to mean attention scores — model explicitly comparing token pairs. Not that. More subtle. Selection happens at *write* step: model decides, per token, how strongly to imprint onto running state. Important tokens written with large Δ. Irrelevant tokens pass through with almost no effect. Content-based filtering — O(n) complexity instead of O(n²).

Mamba block also includes short convolution (kernel size 3–4) before selective scan. Handles very local patterns — adjacent-token interactions — cheaply. Tiny preprocessing step: convolution captures "the cat" as local bigram, SSM captures "the cat mentioned three paragraphs ago." Full Mamba block has gated architecture. Input split into two paths: one through convolution + selective SSM, other held as gate. Multiplied together at end, similar to gated linear units. Gives model way to modulate SSM output with direct signal from input.

## The Hardware Story

Where things get interesting — Mamba becomes *systems* paper, not just math paper.

Remember convolution–recurrence duality from S4? Relied on kernel being **fixed** — same for every token. Once B, C, Δ depend on input, kernel changes at every position. Can't precompute single kernel and use FFT. Convolution mode gone.

Without convolution shortcut, stuck with recurrence: x\_k = Ā\_k · x\_{k-1} + B̄\_k · u\_k. Recurrences are sequential — step k depends on step k-1. Same problem that made RNN training slow.

Mamba's solution: **hardware-aware parallel scan**. Parallel scan (parallel prefix sum) = well-known algorithm from 1980s — computes cumulative operations like running sums in O(log n) parallel steps instead of O(n) sequential. Mamba adapts this to SSM recurrence.

But knowing algorithm isn't enough. Modern GPUs have memory hierarchy — registers (fastest, tiniest), SRAM on each streaming multiprocessor (fast, small, ~20MB total on A100), and HBM/high-bandwidth memory (large, 40–80GB, much slower). Naive parallel scan bounces data between HBM and SRAM repeatedly, wasting time on memory transfers instead of computation.

Tri Dao (co-author of both FlashAttention and Mamba — not coincidence) designed selective scan kernel to keep state in SRAM. Sequence split into chunks fitting in SRAM. Within each chunk, scan runs entirely in fast on-chip memory. Between chunks, only boundary states move to HBM. Computation **fused** — discretization, scan, gating, output projection all happen in one kernel call, minimizing memory round-trips.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="GPU memory during the Mamba scan. The sequence sits in large slow HBM split into chunks. One chunk at a time is loaded into fast SRAM, where discretize, scan, gate and output run in one fused kernel. Only the boundary state goes back to HBM for the next chunk."><title>GPU memory during the Mamba scan. The sequence sits in large slow HBM split into chunks. One chunk at a time is loaded into fast SRAM, where discretize, scan, gate and output run in one fused kernel. Only the boundary state goes back to HBM for the next chunk.</title><desc>Each chunk is worked on fully inside fast SRAM in one fused kernel; only the small boundary state travels back to slow HBM.</desc>
<defs><marker id="b1005h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1005i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="40" y="14" width="400" height="104" rx="8"/>
<text class="s" x="52" y="34">SRAM (on chip): fast, small, ~20 MB</text>
<rect class="bxa" x="52" y="52" width="88" height="32" rx="4"/><text class="s" x="96" y="72" text-anchor="middle">discretize</text>
<rect class="bxa" x="160" y="52" width="64" height="32" rx="4"/><text class="s" x="192" y="72" text-anchor="middle">scan</text>
<rect class="bxa" x="244" y="52" width="64" height="32" rx="4"/><text class="s" x="276" y="72" text-anchor="middle">gate</text>
<rect class="bxa" x="328" y="52" width="100" height="32" rx="4"/><text class="s" x="378" y="72" text-anchor="middle">output</text>
<path class="la" d="M140,68 H158" marker-end="url(#b1005h)"/><path class="la" d="M224,68 H242" marker-end="url(#b1005h)"/><path class="la" d="M308,68 H326" marker-end="url(#b1005h)"/>
<text class="s ac" x="240" y="106" text-anchor="middle">one fused kernel</text>
<rect class="bx" x="40" y="180" width="400" height="106" rx="8"/>
<path class="la" d="M100,220 V120" marker-end="url(#b1005h)"/>
<text class="s" x="108" y="156">load chunk</text>
<path class="ln dash" d="M320,118 V150 H200 V220" marker-end="url(#b1005i)"/>
<text class="s m" x="328" y="154">only boundary state</text>
<text class="s" x="428" y="200" text-anchor="end">HBM: large (40–80 GB), slow</text>
<rect class="bxa" x="60" y="222" width="80" height="32" rx="4"/><text x="100" y="243" text-anchor="middle">chunk 1</text>
<rect class="bx" x="160" y="222" width="80" height="32" rx="4"/><text x="200" y="243" text-anchor="middle">chunk 2</text>
<rect class="bx" x="260" y="222" width="80" height="32" rx="4"/><text x="300" y="243" text-anchor="middle">chunk 3</text>
<rect class="bx" x="360" y="222" width="64" height="32" rx="4"/><text x="392" y="243" text-anchor="middle">…</text>
<text class="s m" x="240" y="274" text-anchor="middle">sequence split into chunks</text>
</svg>
<figcaption>Each chunk is worked on fully inside fast SRAM in one fused kernel; only the small boundary state travels back to slow HBM.</figcaption>
</figure>

Mental model for memory hierarchy: doing long math problem. Scratch paper fits on desk (SRAM) → work fast. Keep walking to filing cabinet across room (HBM) for intermediate results → crawl. Mamba keeps scratch paper on desk.

Result: Mamba's selective scan runs ~3× throughput of equivalent transformer at sequence length 2K. Gap widens with longer sequences. At 64K tokens, advantage closer to 5×.

## Mamba vs. Transformer

Side-by-side comparison. Not declaring winner — honest answer is "depends" — but understanding trade-offs.

**Training cost.** Transformer self-attention computes n × n score matrix. O(n²) in time and memory. 512 tokens: manageable. 100K tokens (full codebase or novel): brutal. Mamba's selective scan = O(n). Double sequence, double cost.

**Inference cost.** Generating one token at a time, transformer must consult KV cache — every previously generated key and value. Cache grows linearly with context. Generating 50,000th token requires reading 50,000 key-value pairs. Mamba maintains fixed-size state vector regardless of tokens processed. 50,000th token costs same as 5th.

<figure class="dg">
<svg viewBox="0 0 480 264" role="img" aria-label="Left plot: training cost grows as n squared for attention but as n for Mamba. Right plot: memory per new token grows with tokens so far for the Transformer KV cache, but stays flat for Mamba's fixed state."><title>Left plot: training cost grows as n squared for attention but as n for Mamba. Right plot: memory per new token grows with tokens so far for the Transformer KV cache, but stays flat for Mamba's fixed state.</title><desc>Attention cost grows as n² in training and its cache grows with every token; Mamba grows as n and keeps a fixed-size state.</desc>
<text class="h" x="20" y="22">Training cost</text>
<path class="ln" d="M30,190 H220 M30,190 V40"/>
<text class="s m" x="36" y="52">cost</text>
<text class="s m" x="125" y="208" text-anchor="middle">sequence length n</text>
<path class="lw" d="M30,190 Q150,185 210,50"/>
<text class="s wa" x="36" y="80">attention O(n²)</text>
<path class="la" d="M30,190 L210,140"/>
<text class="s ac" x="120" y="182">Mamba O(n)</text>
<line class="gr" x1="240" y1="10" x2="240" y2="214"/>
<text class="h" x="260" y="22">Memory per new token</text>
<path class="ln" d="M270,190 H460 M270,190 V40"/>
<text class="s m" x="276" y="52">memory</text>
<text class="s m" x="365" y="208" text-anchor="middle">tokens so far</text>
<path class="lw" d="M270,180 L450,60"/>
<text class="s wa" x="300" y="96">KV cache</text><text class="s wa" x="300" y="112">grows</text>
<path class="la" d="M270,160 H450"/>
<text class="s ac" x="300" y="180">Mamba: fixed state</text>
<text class="s m" x="240" y="236" text-anchor="middle">Token 50,000: Transformer reads 50,000 K/V pairs;</text><text class="s m" x="240" y="254" text-anchor="middle">Mamba costs the same as token 5.</text>
</svg>
<figcaption>Attention cost grows as n² in training and its cache grows with every token; Mamba grows as n and keeps a fixed-size state.</figcaption>
</figure>

**Long-range retrieval.** Where transformers shine. Attention gives every token direct path to every other token. Answer buried in token 47 of 10,000-token document? Attention looks right at it. Mamba must have compressed info from token 47 into fixed-size state — whether compression preserved right details depends on learned dynamics. Practice: Mamba does well on most long-range benchmarks, but "needle in a haystack" retrieval gives attention an edge.

**In-context learning.** Transformers remarkably good at learning patterns from prompt examples. Ability seems connected to attention's explicit retrieval and comparison. Mamba can do in-context learning too, but results less studied, sometimes less robust. Active research area.

**Ecosystem.** Transformers have years of accumulated engineering wisdom. HuggingFace, vLLM, TensorRT, quantization tools, RLHF pipelines, distributed training recipes — all built around attention. Mamba's ecosystem growing but young. Shipping to production tomorrow? Transformer ecosystem = significant practical advantage.

**Proven scale.** GPT-4, Claude, Gemini, LLaMA 3 — every frontier model = transformer. Mamba validated convincingly up to ~3B parameters, some results at larger scales. Scaling laws encouraging but not proven at 100B+ where transformers show emergent capabilities.

Neither architecture dominates every axis. Transformers better at precise retrieval; Mamba better at long-sequence efficiency. Transformers have battle-tested ecosystem; Mamba has more favorable scaling trajectory. Exactly the situation that leads to hybrids — which is what happened.

## Mamba-2 and the Duality Theorem

Six months after Mamba, Gu and Dao dropped another paper changing how we think about SSM–attention relationship. **Mamba-2** introduces **Structured State Space Duality** (SSD): mathematical proof that selective SSMs and certain attention form are, under specific parameterizations, computing same thing.

Intuition: attention computes weighted sum of values, weights from comparing queries and keys. SSM recurrence computes weighted sum of past inputs, weights from state transition matrices. Mamba-2 shows both computations fit common framework — dual views of same operation.

Why matters: lets you pick best *implementation* per setting. Short sequences → attention-like view (materialized matrix product) faster on GPUs. Long sequences → SSM recurrence more efficient. Mamba-2 dynamically chooses based on hardware and sequence length.

Practical result: Mamba-2 is 2–8× faster than Mamba-1 on typical workloads, same or better quality. Implementation cleaner — connection to attention makes it easier to use existing transformer infrastructure (optimizers, parallelism, quantization) with SSM models.

Full SSD proof involves structured matrices and semi-separable forms — still working through it. High-level takeaway is profound: **attention and state spaces are not rival paradigms. They're different views of same underlying computation.** Debate isn't "which is better?" but "which implementation faster for this setting?"

## Hybrid Architectures

If SSMs and attention are two views of same thing, obvious question: why not use both?

**Jamba** (AI21 Labs, 2024) = clearest answer. 52B parameter model interleaving Mamba layers with transformer layers, wrapped in Mixture of Experts (MoE). ~12B parameters active per token. 256K-token context window.

Architecture: ~1 attention layer for every 7 Mamba layers. Mamba layers handle bulk of sequence processing — compressing information, maintaining running state, heavy lifting of "reading" input. Occasional attention layer = precision instrument — when model needs specific fact buried in context, attention's direct token-to-token path handles retrieval.

Back to thermostat one last time. Monitoring building with 1,000 sensors over full year. Most readings follow predictable patterns — SSM layers handle this efficiently, compressing months of routine data. But occasionally need specific answer: "Temperature in room 307 at 2:47 PM on March 15th?" Attention layer reaches back and pulls exact data point.

Jamba isn't only hybrid. Google DeepMind's **Griffin** and **Hawk** use recurrence-based layers competing with transformers on standard benchmarks. **RWKV** takes related approach with linear attention, scaling to 14B+. Trend clear: future isn't "transformers vs. SSMs." Future = architectures using each mechanism where strongest.

```python
# Conceptual hybrid: Jamba-style interleaving
class HybridModel:
    def __init__(self, d_model, n_layers, attn_every=8):
        self.layers = []
        for i in range(n_layers):
            if (i + 1) % attn_every == 0:
                # Sparse attention layers for precise retrieval
                self.layers.append(AttentionLayer(d_model))
            else:
                # Mamba layers for efficient sequence compression
                self.layers.append(MambaLayer(d_model))

    def forward(self, tokens):
        x = embed(tokens)
        for layer in self.layers:
            x = layer(x)     # Each layer: either fast SSM or precise attention
        return x

# The ratio matters — Jamba found ~1:7 (attention:mamba)
# captures most of attention's retrieval ability
# at a fraction of the compute
```

<figure class="dg">
<svg viewBox="0 0 480 336" role="img" aria-label="Layer stack of the HybridModel with attn_every equal to 8: layers 1 to 7 are Mamba layers, layer 8 is attention, and the pattern repeats. Jamba has 52B parameters, about 12B active, and a 256K context."><title>Layer stack of the HybridModel with attn_every equal to 8: layers 1 to 7 are Mamba layers, layer 8 is attention, and the pattern repeats. Jamba has 52B parameters, about 12B active, and a 256K context.</title><desc>With attn_every = 8, every eighth layer is attention and the other seven are Mamba, the 1:7 ratio Jamba uses.</desc>
<defs><marker id="b1005j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="130" y="28" text-anchor="middle">x = embed(tokens)</text>
<path class="ln" d="M24,40 V274" marker-end="url(#b1005j)"/>
<rect class="bx" x="40" y="40" width="180" height="26" rx="4"/><text class="s" x="130" y="58" text-anchor="middle">1  Mamba</text>
<rect class="bx" x="40" y="70" width="180" height="26" rx="4"/><text class="s" x="130" y="88" text-anchor="middle">2  Mamba</text>
<rect class="bx" x="40" y="100" width="180" height="26" rx="4"/><text class="s" x="130" y="118" text-anchor="middle">3  Mamba</text>
<rect class="bx" x="40" y="130" width="180" height="26" rx="4"/><text class="s" x="130" y="148" text-anchor="middle">4  Mamba</text>
<rect class="bx" x="40" y="160" width="180" height="26" rx="4"/><text class="s" x="130" y="178" text-anchor="middle">5  Mamba</text>
<rect class="bx" x="40" y="190" width="180" height="26" rx="4"/><text class="s" x="130" y="208" text-anchor="middle">6  Mamba</text>
<rect class="bx" x="40" y="220" width="180" height="26" rx="4"/><text class="s" x="130" y="238" text-anchor="middle">7  Mamba</text>
<rect class="bxa" x="40" y="250" width="180" height="26" rx="4"/><text class="s" x="130" y="268" text-anchor="middle">8  Attention</text>
<path class="ln" d="M228,42 H236 V244 H228"/>
<text class="s" x="246" y="132">7 Mamba layers:</text>
<text class="s m" x="246" y="150">compress the sequence,</text>
<text class="s m" x="246" y="168">keep a running state</text>
<path class="la" d="M228,252 H236 V274 H228"/>
<text class="s ac" x="246" y="260">1 attention layer:</text>
<text class="s ac" x="246" y="278">precise retrieval</text>
<text class="s m" x="130" y="298" text-anchor="middle">pattern repeats</text>
<text class="s m" x="20" y="326">Jamba: 52B params, ~12B active (MoE), 256K context</text>
</svg>
<figcaption>With attn_every = 8, every eighth layer is attention and the other seven are Mamba, the 1:7 ratio Jamba uses.</figcaption>
</figure>

## Why This Matters

If transformers work well enough, why care?

Because sequences getting longer. Codebases = hundreds of thousands of tokens. Genomic sequences (DNA with regulatory elements) = millions of base pairs. Audio at 16kHz = 960,000 samples per minute. Full day of sensor data (1/second) = 86,400 time steps.

At O(n²), attention on million-token sequence ≈ *trillion* operations per layer. At O(n), SSM handles it with a million. Not optimization — difference between possible and impossible.

Domains where SSMs already make more practical sense than transformers: long-document processing, high-frequency time-series forecasting, genomics and protein modeling, continuous audio processing, and any application needing inference with constant memory — like running language model on edge device where KV cache can't grow unbounded.

Started with thermostat and control theory equations describing system evolution over time. Discretized equations → look like linear RNN — but with mathematical backbone giving two faces: convolution for fast parallel training, recurrence for efficient streaming inference. HiPPO provides principled initialization letting state remember distant past. S4 made it computable. Mamba added ability to *select* — decide, based on content, what's worth remembering vs. noise. Field converging toward hybrid architectures using best tool per layer.

Next time you see paper comparing "linear complexity" sequence models to transformers, or someone mentions Mamba re: LLM efficiency — you'll have clear mental model of what's happening under hood. From state equations all way up to hardware-aware scan.

### Resources

- Mamba: Linear-Time Sequence Modeling with Selective State Spaces — the O.G. Mamba paper by Gu & Dao. Dense but essential reading.

- Efficiently Modeling Long Sequences with Structured State Spaces (S4) — the paper that started it all for deep learning SSMs. Wildly influential.

- Transformers are SSMs (Mamba-2) — the duality paper that unifies SSMs and attention. Changes how you think about both.

- The Annotated S4 by Sasha Rush — an unforgettable walkthrough with code. If you want to implement an SSM from scratch, start here.

- Jamba: A Hybrid Transformer-Mamba Language Model — AI21's production hybrid. Proof that SSMs and attention can live together.

- A Visual Guide to Mamba and State Space Models by Maarten Grootendorst — insightful visual explanations if the math feels heavy.

## Recall
1. What are the 'two faces' of an SSM like S4?
2. What problem does the HiPPO matrix solve?
3. What single change does Mamba make, and what does Δ control?
4. Why can Mamba not use the FFT convolution, and how does it stay fast?
5. What is the main trade-off between Mamba and the Transformer?

<details><summary>Answers</summary>

1. In training, the whole sequence is known, so it computes the kernel K once and convolves with FFT in parallel (O(n log n)). In inference, it runs the recurrence with O(1) cost per step and a fixed-size state.
2. A random A matrix makes the state explode or decay, so the model forgets the distant past. HiPPO's A makes the state hold an optimal polynomial (Legendre) approximation of the whole input history.
3. B, C and Δ become functions of the current input. Large Δ forgets more old state and writes the new input strongly; small Δ keeps the existing state and barely notices the input.
4. The kernel changes at every position, so no single kernel exists. Mamba uses a hardware-aware parallel scan that keeps the state in fast SRAM and fuses all steps into one kernel.
5. Transformers are better at precise retrieval (needle in a haystack) and have a mature ecosystem. Mamba has O(n) cost and a fixed-size state at inference. This is why hybrids like Jamba mix both.

</details>

## Related on BackpropBytes
- [Big-O, Big-Theta, Big-Omega notation](../learn/37-big-o-big-theta-big-omega-notation.html)
- [Linear algebra at scale](../learn/28-linear-algebra-at-scale.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
