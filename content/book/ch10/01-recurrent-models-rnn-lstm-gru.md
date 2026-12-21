# Recurrent Models: RNN, LSTM, GRU

*Memory through time · Gates · The gradient problem*

## Idea
An RNN reads a sequence one step at a time and keeps a hidden state as its memory. This section shows why a plain RNN forgets, how LSTM and GRU gates fix that, and why the step-by-step loop is still slow. This is the reason attention was invented.

## Picture
```mermaid
flowchart LR
    accTitle: Recurrent Models: RNN, LSTM, GRU
    accDescr: Flowchart: Sequence: x1, x2, x3; Vanilla RNN h = tanh(Wx x + Wh h + b); Unroll in time, train with BPTT; Product of many terms: gradient vanishes or explodes; LSTM: additive cell ...
  A["Sequence: x1, x2, x3"] --> B["Vanilla RNN<br/>h = tanh(Wx x + Wh h + b)"]
  B --> C["Unroll in time, train with BPTT"]
  C --> D["Product of many terms:<br/>gradient vanishes or explodes"]
  D --> E["LSTM: additive cell state<br/>forget, input, output gates"]
  D --> F["GRU: one state<br/>update and reset gates"]
  E --> G["Still one step after another:<br/>no parallel training"]
  F --> G
  G --> H["Next: attention"]
```

Can't understand why attention was needed without understanding what came before — recurrent loop. Loop-arrow diagrams, hidden state feeding back into itself, powered machine translation, speech recognition, language modeling for two decades. Key question: how does network carry information through sequence, and why does that mechanism break?

RNNs dominated sequence modeling from early 1990s through 2017. Vanilla RNN formalized late 1980s. Long Short-Term Memory (LSTM) arrived 1997, Hochreiter & Schmidhuber. Gated Recurrent Unit (GRU) followed 2014, Cho et al. Together powered MT, speech, language modeling for two decades before transformers swept field.

## Why Order Matters

Building tiny weather predictor. Three days of observations: **hot**, **hot**, **cold**. Job: predict tomorrow. Shuffle to **cold**, **hot**, **hot** — prediction should change. Trend reversed. Order carries meaning.

Language works same way. "Dog bites man" vs "Man bites dog" — identical words, swap order, meaning flips. Audio too — same frequencies in different sequence = different word. Stock prices, DNA, sensor readings — all sequential. Each element's identity depends on position relative to neighbors.

Standard feedforward network takes one fixed-size vector, produces one output. No notion of "before" or "after." *Could* flatten sequence into single long vector — concatenate all three days — but locks you into fixed length. Four days? Hundred? Also throws away temporal structure that makes data meaningful.

Need network that reads inputs one at a time, in order, and *remembers* what it's seen. That's recurrence.

## The Sticky Note — Hidden State as Memory

Weather observations arrive one day at a time. You have sticky note. Each morning: read new temperature, glance at yesterday's sticky note, write new summary combining both. Hand updated note to tomorrow-self. That sticky note = **hidden state**.

More precisely: hidden state = vector (list of numbers) encoding compressed summary of everything seen so far. Updated every time step. Network's sole mechanism for carrying past information into future.

Entire vanilla RNN captured by single equation:

```text
hₜ = tanh(W_x · xₜ + W_h · hₜ₋₁ + b)
```

`xₜ` = input at time step `t` (today's observation). `hₜ₋₁` = hidden state from previous step (yesterday's sticky note). `W_x` = weight matrix transforming input, `W_h` = weight matrix transforming previous hidden state, `b` = bias. **tanh** squashes result into [-1, 1].

<figure class="dg">
<svg viewBox="0 0 500 250" role="img" aria-label="Vanilla RNN cell: the old hidden state times W_h and the input times W_x are added with a bias, squashed by tanh, and give the new hidden state, which loops back for the next step."><title>Vanilla RNN cell: the old hidden state times W_h and the input times W_x are added with a bias, squashed by tanh, and give the new hidden state, which loops back for the next step.</title><desc>One RNN step: mix the old hidden state and the new input, add a bias, squash with tanh, and pass the result on.</desc>
<defs><marker id="b1001aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1001ab" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln dash" d="M474,100 V30 H65 V48" marker-end="url(#b1001aa)"/>
<text class="s m" x="270" y="22" text-anchor="middle">hₜ becomes the next step's hₜ₋₁</text>
<rect class="bx" x="20" y="50" width="90" height="36" rx="5"/><text x="65" y="73" text-anchor="middle">hₜ₋₁</text>
<text class="s m" x="65" y="106" text-anchor="middle">old note</text>
<rect class="bxa" x="20" y="150" width="90" height="36" rx="5"/><text x="65" y="173" text-anchor="middle">xₜ</text>
<text class="s m" x="65" y="206" text-anchor="middle">today's input</text>
<rect class="bx" x="150" y="50" width="90" height="36" rx="5"/><text x="195" y="73" text-anchor="middle">× W_h</text>
<rect class="bxa" x="150" y="150" width="90" height="36" rx="5"/><text x="195" y="173" text-anchor="middle">× W_x</text>
<text class="s m" x="195" y="114" text-anchor="middle">same weights</text>
<text class="s m" x="195" y="130" text-anchor="middle">every step</text>
<path class="ln" d="M110,68 H148" marker-end="url(#b1001aa)"/>
<path class="la" d="M110,168 H148" marker-end="url(#b1001ab)"/>
<path class="ln" d="M240,68 H310 V98" marker-end="url(#b1001aa)"/>
<path class="la" d="M240,168 H310 V138" marker-end="url(#b1001ab)"/>
<rect class="bxa" x="270" y="100" width="80" height="36" rx="5"/><text x="310" y="123" text-anchor="middle">+ b</text>
<path class="la" d="M350,118 H368" marker-end="url(#b1001ab)"/>
<rect class="bxa" x="370" y="100" width="60" height="36" rx="5"/><text x="400" y="123" text-anchor="middle">tanh</text>
<path class="la" d="M430,118 H452" marker-end="url(#b1001ab)"/>
<rect class="bxo" x="454" y="100" width="40" height="36" rx="5"/><text x="474" y="123" text-anchor="middle">hₜ</text>
<text class="s m" x="400" y="160" text-anchor="middle">squash to [-1, 1]</text>
<text class="mono s" x="250" y="236" text-anchor="middle">hₜ = tanh(W_x·xₜ + W_h·hₜ₋₁ + b)</text>
</svg>
<figcaption>One RNN step: mix the old hidden state and the new input, add a bias, squash with tanh, and pass the result on.</figcaption>
</figure>

Critical detail: `W_x` and `W_h` are *same* matrices at every time step. Network reuses same parameters for day 1 or day 100. This **weight sharing** allows RNNs to handle any-length sequences with fixed parameter count.

## Walking Through a Vanilla RNN by Hand

Concrete example, smallest possible. Weather station encodes temperatures as numbers: hot = 1.0, mild = 0.5, cold = 0.0. Hidden state = single number (one-dimensional, traceable by hand). Start with `h₀ = 0` — blank sticky note.

Suppose trained weights: `W_x = 0.5`, `W_h = 0.8`, `b = 0`. Feed sequence **[hot, hot, cold]** = **[1.0, 1.0, 0.0]**.

**Day 1** (hot, x₁ = 1.0): Combine new input with blank sticky note.

```text
h₁ = tanh(0.5 × 1.0 + 0.8 × 0.0) = tanh(0.5) ≈ 0.46
```

Sticky note now reads 0.46 — network registered one hot day.

**Day 2** (hot, x₂ = 1.0): Another hot day. Previous state carries forward.

```text
h₂ = tanh(0.5 × 1.0 + 0.8 × 0.46) = tanh(0.5 + 0.37) = tanh(0.87) ≈ 0.70
```

Sticky note now 0.70 — higher. Two consecutive hot days pushed hidden state up. Network encoding "hot streak."

**Day 3** (cold, x₃ = 0.0): Temperature drops to zero.

```text
h₃ = tanh(0.5 × 0.0 + 0.8 × 0.70) = tanh(0.56) ≈ 0.51
```

Hidden state dropped but didn't reset to zero. Memory of hot days still there, fading but present — 0.8 multiplier on previous state kept old information alive. Final hidden state 0.51 feeds into output layer for tomorrow's prediction.

That's entire forward pass of vanilla RNN. One equation, applied repeatedly.

## Unrolling Through Time

Drawing RNN as box with arrow looping back looks compact but hides actual computation. **Unrolling** = copy box once per time step, lay copies left to right, making information flow explicit.

For three-day weather sequence, unrolled view:

```text
  x₁(hot)      x₂(hot)      x₃(cold)
    ↓             ↓             ↓
 [RNN Cell] → [RNN Cell] → [RNN Cell] → h₃ → prediction
  h₀=0  →  h₁=0.46  →  h₂=0.70  →  h₃=0.51
```

Every box = same cell with same weights. Arrows between = hidden state passed forward (sticky note traveling through time). Unrolled picture is what we compute in forward pass and backpropagate through during training.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Folded RNN: one cell with a loop. Unrolled RNN: three copies of the same cell for hot, hot, cold, passing h from 0 to 0.46 to 0.70 to 0.51."><title>Folded RNN: one cell with a loop. Unrolled RNN: three copies of the same cell for hot, hot, cold, passing h from 0 to 0.46 to 0.70 to 0.51.</title><desc>Unrolling copies the same cell once per day; the hidden state carries 0.46, then 0.70, then 0.51 forward.</desc>
<defs><marker id="b1001ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1001bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Folded: one cell, one loop</text>
<rect class="bxa" x="60" y="48" width="100" height="40" rx="6"/><text x="110" y="73" text-anchor="middle">RNN cell</text>
<path class="ln" d="M160,68 H196 V36 H110 V46" marker-end="url(#b1001ba)"/>
<text class="s m" x="206" y="72">h loops back</text>
<path class="ln" d="M110,116 V90" marker-end="url(#b1001ba)"/>
<text x="110" y="132" text-anchor="middle">xₜ</text>
<line class="gr" x1="20" y1="146" x2="460" y2="146"/>
<text class="h" x="20" y="170">Unrolled: one copy per step</text>
<text class="s m" x="20" y="188">same W_x, W_h in every copy</text>
<text class="s" x="180" y="208" text-anchor="middle">h₁=0.46</text>
<text class="s" x="310" y="208" text-anchor="middle">h₂=0.70</text>
<text class="s ok" x="445" y="208" text-anchor="middle">h₃=0.51</text>
<text class="s" x="40" y="208" text-anchor="middle">h₀=0</text>
<path class="la" d="M40,226 H68" marker-end="url(#b1001bb)"/>
<rect class="bxa" x="70" y="214" width="90" height="40" rx="6"/><text x="115" y="239" text-anchor="middle">cell</text>
<path class="la" d="M160,234 H198" marker-end="url(#b1001bb)"/>
<rect class="bxa" x="200" y="214" width="90" height="40" rx="6"/><text x="245" y="239" text-anchor="middle">cell</text>
<path class="la" d="M290,234 H328" marker-end="url(#b1001bb)"/>
<rect class="bxa" x="330" y="214" width="90" height="40" rx="6"/><text x="375" y="239" text-anchor="middle">cell</text>
<path class="la" d="M420,234 H468" marker-end="url(#b1001bb)"/>
<text class="s" x="115" y="290" text-anchor="middle">x₁=1.0 hot</text>
<text class="s" x="245" y="290" text-anchor="middle">x₂=1.0 hot</text>
<text class="s" x="375" y="290" text-anchor="middle">x₃=0.0 cold</text>
<path class="ln" d="M115,276 V256" marker-end="url(#b1001ba)"/>
<path class="ln" d="M245,276 V256" marker-end="url(#b1001ba)"/>
<path class="ln" d="M375,276 V256" marker-end="url(#b1001ba)"/>
</svg>
<figcaption>Unrolling copies the same cell once per day; the hidden state carries 0.46, then 0.70, then 0.51 forward.</figcaption>
</figure>

In code, unrolling = literally a `for` loop:

```python
import torch, torch.nn as nn

class VanillaRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.W_x = nn.Linear(input_dim, hidden_dim, bias=False)
        self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b   = nn.Parameter(torch.zeros(hidden_dim))
        self.fc  = nn.Linear(hidden_dim, output_dim)
        self.hidden_dim = hidden_dim

    def forward(self, x):                          # x: (batch, seq_len, input_dim)
        batch, seq_len, _ = x.size()
        h = torch.zeros(batch, self.hidden_dim, device=x.device)
        for t in range(seq_len):                   # the unrolling
            h = torch.tanh(self.W_x(x[:, t]) + self.W_h(h) + self.b)
        return self.fc(h)                          # predict from final hidden state
```

That `for` loop *is* the unrolling. Each iteration applies same weights to new input and carried-forward hidden state. Clean, elegant — and deeply flawed.

## Backpropagation Through Time

Training RNN = computing gradients w.r.t. shared weights to update them. Computation graph is unrolled chain of cells, so backpropagation flows backward through each time step. Called **Backpropagation Through Time** (BPTT).

Key quantity: how does change in hidden state at early step affect loss at end? Chain rule. Gradient of loss w.r.t. hidden state at step `k` passes through every intermediate step between `k` and final step `T`:

```text
∂L/∂hₖ = ∂L/∂hₜ · ∂hₜ/∂hₜ₋₁ · ∂hₜ₋₁/∂hₜ₋₂ · ... · ∂hₖ₊₁/∂hₖ
```

Each intermediate derivative `∂hⱼ/∂hⱼ₋₁` involves multiplying by weight matrix `W_h` and derivative of tanh. Full gradient = *product* of many such terms — one per time step between `k` and `T`.

Here's where trouble starts.

## The Vanishing Gradient Catastrophe

Vanishing gradient clicked for me when I stopped reading about eigenvalues and did arithmetic on paper.

Derivative of tanh maxes at 1.0, in practice usually 0.1–0.5. Say effective per-step multiplier = 0.9. Sounds close to 1. But multiply repeatedly:

```text
After  5 steps: 0.9⁵  = 0.59
After 10 steps: 0.9¹⁰ = 0.35
After 25 steps: 0.9²⁵ = 0.072
After 50 steps: 0.9⁵⁰ = 0.0052
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Curve of 0.9 to the power n: 0.59 after 5 steps, 0.35 after 10, 0.072 after 25 and 0.0052 after 50 steps."><title>Curve of 0.9 to the power n: 0.59 after 5 steps, 0.35 after 10, 0.072 after 25 and 0.0052 after 50 steps.</title><desc>Multiply 0.9 once per step and the learning signal is almost gone after 50 steps.</desc>
<text class="h" x="20" y="22">Gradient after n steps back: 0.9ⁿ</text>
<line class="ln" x1="60" y1="44" x2="60" y2="220"/>
<line class="ln" x1="60" y1="220" x2="450" y2="220"/>
<line class="gr dash" x1="60" y1="50" x2="450" y2="50"/>
<text class="s m" x="54" y="54" text-anchor="end">1.0</text>
<text class="s m" x="54" y="224" text-anchor="end">0</text>
<polyline class="lw" points="60.0,50.0 67.6,67.0 75.2,82.3 82.8,96.1 90.4,108.5 98.0,119.6 105.6,129.7 113.2,138.7 120.8,146.8 128.4,154.1 136.0,160.7 143.6,166.7 151.2,172.0 158.8,176.8 166.4,181.1 174.0,185.0 181.6,188.5 189.2,191.6 196.8,194.5 204.4,197.0 212.0,199.3 219.6,201.4 227.2,203.3 234.8,204.9 242.4,206.4 250.0,207.8 257.6,209.0 265.2,210.1 272.8,211.1 280.4,212.0 288.0,212.8 295.6,213.5 303.2,214.2 310.8,214.7 318.4,215.3 326.0,215.7 333.6,216.2 341.2,216.6 348.8,216.9 356.4,217.2 364.0,217.5 371.6,217.7 379.2,218.0 386.8,218.2 394.4,218.4 402.0,218.5 409.6,218.7 417.2,218.8 424.8,218.9 432.4,219.0 440.0,219.1"/>
<circle class="fw" cx="98" cy="119.7" r="4"/><text class="s" x="106" y="114">0.59</text>
<circle class="fw" cx="136" cy="160.5" r="4"/><text class="s" x="144" y="156">0.35</text>
<circle class="fw" cx="250" cy="207.8" r="4"/><text class="s" x="250" y="196" text-anchor="middle">0.072</text>
<circle class="fw" cx="440" cy="219.1" r="4"/><text class="s" x="440" y="206" text-anchor="end">0.0052</text>
<text class="s m" x="98" y="238" text-anchor="middle">5</text>
<text class="s m" x="136" y="238" text-anchor="middle">10</text>
<text class="s m" x="250" y="238" text-anchor="middle">25</text>
<text class="s m" x="440" y="238" text-anchor="middle">50</text>
<text class="s m" x="250" y="256" text-anchor="middle">steps between early state and loss</text>
<text class="s" x="450" y="84" text-anchor="end">vanilla RNN learns only</text>
<text class="s" x="450" y="100" text-anchor="end">about 10–20 steps back</text>
<text class="s wa" x="250" y="280" text-anchor="middle">factor 1.1 instead: 1.1⁵⁰ ≈ 117, it explodes</text>
</svg>
<figcaption>Multiply 0.9 once per step and the learning signal is almost gone after 50 steps.</figcaption>
</figure>

After 50 steps, gradient shrunk to half a percent. Gone. Network cannot learn that something 50 steps ago matters now. Information might still be in hidden state faintly — but gradient signal needed to *learn* that relationship has evaporated.

This = **vanishing gradient problem**. Gradient of loss w.r.t. early hidden states decays exponentially through time.

Flip side: per-step multiplier > 1 (say 1.1) → `1.1⁵⁰ ≈ 117`. Gradient explodes, loss = NaN, training collapses. This = **exploding gradient problem**, fixable with **gradient clipping**: if gradient norm exceeds threshold, scale it down. Clipping handles explosions but does nothing for vanishing. Can't clip gradient back into existence.

Like game of telephone. One person whispers to next, who whispers to next. After 50 people, original message unrecognizable. Vanilla RNN = playing telephone with gradient signal across time. Longer sequence = worse distortion.

In practice, vanilla RNNs learn dependencies spanning ~10–20 steps. Beyond that = effective amnesia. Not optimizer or learning rate problem — architectural. Multiplicative hidden state update guarantees gradients either vanish or explode. No stable middle ground.

Field lived with this limitation for years. Everyone knew it was a problem. Question: how to fix it.

## LSTM — The Conveyor Belt

LSTM equations intimidated me for years. Four lines of sigmas, tanh, element-wise products. What finally clicked: physical metaphor.

Picture conveyor belt in factory. Items ride along belt end to end. At each station, workers can: remove items (forget), place new items on belt (input), inspect belt to make report (output). Belt moves forward steadily. Items stay unless worker actively removes them.

That conveyor belt = LSTM's **cell state**. Separate vector running alongside hidden state through time. Critical insight: cell state updated using **addition**, not multiplication. Items placed on or removed from belt, but belt doesn't get squeezed through bottleneck. This lets information (and gradients) travel long distances without decay.

**Long Short-Term Memory** (Hochreiter & Schmidhuber, 1997) controls conveyor belt with three gates. Building up one at a time, using weather station.

## The Forget Gate

Back at weather station: cell state tracking "warm spell." Cold front arrives. Network needs way to say: "warm spell info? Let go. No longer relevant." That's forget gate.

```text
fₜ = σ(W_f · [hₜ₋₁, xₜ] + b_f)
```

Forget gate looks at previous hidden state (`hₜ₋₁`) and current input (`xₜ`), concatenates, multiplies by learned weight matrix `W_f`, adds bias, passes through **sigmoid** (σ). Sigmoid outputs 0–1 per element. 1 = "keep entirely." 0 = "erase completely." Between = partial forgetting.

Gate produces vector same size as cell state. Multiplied element-wise with previous cell state — conveyor belt workers deciding, per item, keep or toss.

Practical detail: forget gate bias typically initialized to 1.0, not 0.0. Jozefowicz et al. (2015) showed this matters enormously. Bias at zero → `σ(0) = 0.5`, network forgets half its memory from first step. Initialized to 1 → `σ(1) ≈ 0.73`, network defaults to remembering. Learns to forget later. This one trick = difference between LSTM that works and one that struggles with long-range patterns.

## The Input Gate

Network needs to decide what new information to write onto conveyor belt. Two parts.

First, network generates **candidate memory** — proposal for new information:

```text
C̃ₜ = tanh(W_c · [hₜ₋₁, xₜ] + b_c)
```

Uses tanh, producing values [-1, 1]. Network composing new sticky note: "today cold after two hot days — temperature drop."

Second, **input gate** decides how much candidate to actually write:

```text
iₜ = σ(W_i · [hₜ₋₁, xₜ] + b_i)
```

Again sigmoid, again 0–1. Input gate = conveyor belt worker deciding: "put this new item on belt? How much?" Routine input → gate stays low. Novel, important input (sudden temperature drop) → gate opens wide.

## The Key Line — Additive Cell State

Now comes single most important equation in this chapter. Cell state update:

```text
Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ
```

⊙ = element-wise multiplication. Read left to right: take old cell state (`Cₜ₋₁`), multiply element-wise by forget gate (`fₜ`) — erases stuff we decided to forget. Then *add* new candidate (`C̃ₜ`) scaled by input gate (`iₜ`) — places new items on belt.

That plus sign is everything. Compare to vanilla RNN: hidden state update was `tanh(W_h · h + W_x · x)` — completely multiplicative. Here, cell state update is additive. When forget gate ≈ 1 and input gate ≈ 0, equation becomes `Cₜ≈ Cₜ₋₁`. Cell state passes unchanged. Because it passes unchanged, gradients during backprop also pass unchanged — no exponential decay, no vanishing.

Think of it: vanilla RNN forces every piece of information through narrow doorway (matrix multiplication + tanh) at every step. LSTM provides express lane — cell state — that bypasses doorway. Information on express lane travels far without being squeezed. Gates = on-ramps and off-ramps controlling what enters/exits express lane.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Top: a vanilla RNN pushes the state through times W_h and tanh at every step, so the gradient shrinks. Bottom: the LSTM cell state runs along an express lane where forget near 1 and add near 0 keep it unchanged."><title>Top: a vanilla RNN pushes the state through times W_h and tanh at every step, so the gradient shrinks. Bottom: the LSTM cell state runs along an express lane where forget near 1 and add near 0 keep it unchanged.</title><desc>The RNN squeezes its state through a matrix and tanh at every step; the LSTM cell state can ride through with only a gate multiply and an add.</desc>
<defs><marker id="b1001da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1001db" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Vanilla RNN: doorway every step</text>
<rect class="bx" x="20" y="40" width="50" height="34" rx="5"/><text x="45" y="62" text-anchor="middle">h₁</text>
<path class="lw" d="M70,57 H80" />
<rect class="bxw" x="82" y="40" width="84" height="34" rx="5"/><text class="s" x="124" y="61" text-anchor="middle">×W_h, tanh</text>
<path class="lw" d="M166,57 H176" marker-end="url(#b1001da)"/>
<rect class="bx" x="178" y="40" width="50" height="34" rx="5"/><text x="203" y="62" text-anchor="middle">h₂</text>
<path class="lw" d="M228,57 H238" />
<rect class="bxw" x="240" y="40" width="84" height="34" rx="5"/><text class="s" x="282" y="61" text-anchor="middle">×W_h, tanh</text>
<path class="lw" d="M324,57 H334" marker-end="url(#b1001da)"/>
<rect class="bx" x="336" y="40" width="50" height="34" rx="5"/><text x="361" y="62" text-anchor="middle">h₃</text>
<text class="m" x="410" y="62">…</text>
<text class="s wa" x="20" y="100">gradient is multiplied (≈0.9) at each step: it fades</text>
<line class="gr" x1="20" y1="118" x2="460" y2="118"/>
<text class="h" x="20" y="144">LSTM: express lane for the cell state</text>
<path class="lo" d="M70,190 H176" marker-end="url(#b1001db)"/><path class="lo" d="M228,190 H334" marker-end="url(#b1001db)"/><path class="lo" d="M386,190 H458" marker-end="url(#b1001db)"/>
<rect class="bxo" x="20" y="173" width="50" height="34" rx="5"/><text x="45" y="195" text-anchor="middle">C₁</text>
<rect class="bxo" x="178" y="173" width="50" height="34" rx="5"/><text x="203" y="195" text-anchor="middle">C₂</text>
<rect class="bxo" x="336" y="173" width="50" height="34" rx="5"/><text x="361" y="195" text-anchor="middle">C₃</text>
<text class="s ac" x="124" y="168" text-anchor="middle">× f≈1, + i≈0</text>
<text class="s ac" x="282" y="168" text-anchor="middle">× f≈1, + i≈0</text>
<text class="s ok" x="20" y="236">Cₜ ≈ Cₜ₋₁: the gradient passes almost unchanged</text>
</svg>
<figcaption>The RNN squeezes its state through a matrix and tanh at every step; the LSTM cell state can ride through with only a gate multiply and an add.</figcaption>
</figure>

## The Output Gate

Cell state carries long-term memory, but we don't always want to expose all of it. **Output gate** controls what portion becomes visible as hidden state — passed to next layer or used for prediction.

```text
oₜ = σ(W_o · [hₜ₋₁, xₜ] + b_o)
hₜ = oₜ ⊙ tanh(Cₜ)
```

Cell state passed through tanh (normalize to [-1, 1]) then filtered by output gate. Weather station example: cell state might remember both temperature trend and season. For today's prediction, maybe trend matters more. Output gate selectively reveals only relevant parts.

All four equations together:

```text
fₜ = σ(W_f · [hₜ₋₁, xₜ] + b_f)        # forget gate: what to erase
iₜ = σ(W_i · [hₜ₋₁, xₜ] + b_i)        # input gate: how much new info to write
C̃ₜ = tanh(W_c · [hₜ₋₁, xₜ] + b_c)     # candidate: the new info itself
Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ              # cell state update (THE KEY LINE)
oₜ = σ(W_o · [hₜ₋₁, xₜ] + b_o)        # output gate: what to reveal
hₜ = oₜ ⊙ tanh(Cₜ)                     # hidden state: the visible output
```

<figure class="dg">
<svg viewBox="0 0 500 330" role="img" aria-label="LSTM cell: the cell state runs along the top. The forget gate multiplies it, the input gate times the candidate is added, and tanh of the cell state times the output gate gives the hidden state. All gates read the concatenation of h t-1 and x t."><title>LSTM cell: the cell state runs along the top. The forget gate multiplies it, the input gate times the candidate is added, and tanh of the cell state times the output gate gives the hidden state. All gates read the concatenation of h t-1 and x t.</title><desc>The cell state runs along the top: the forget gate scales it, the input gate adds new content, and the output gate picks what becomes hₜ.</desc>
<defs><marker id="b1001ea" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1001eb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1001ec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="150" y="40" text-anchor="middle">forget</text>
<text class="s ac" x="265" y="40" text-anchor="middle">add: the key line</text>
<text x="20" y="69">Cₜ₋₁</text>
<path class="la" d="M58,64 H456" marker-end="url(#b1001eb)"/>
<text x="462" y="69">Cₜ</text>
<circle class="bx" cx="150" cy="64" r="14"/><text x="150" y="69" text-anchor="middle">×</text>
<circle class="bxa" cx="265" cy="64" r="14"/><text x="265" y="69" text-anchor="middle">+</text>
<path class="ln" d="M420,64 V94" marker-end="url(#b1001ea)"/>
<rect class="bx" x="392" y="96" width="56" height="28" rx="5"/><text x="420" y="115" text-anchor="middle">tanh</text>
<path class="ln" d="M420,124 V154" marker-end="url(#b1001ea)"/>
<circle class="bx" cx="420" cy="170" r="14"/><text x="420" y="175" text-anchor="middle">×</text>
<path class="lo" d="M434,170 H460" marker-end="url(#b1001ec)"/>
<text class="ok" x="466" y="175">hₜ</text>
<circle class="bx" cx="265" cy="140" r="14"/><text x="265" y="145" text-anchor="middle">×</text>
<path class="la" d="M265,126 V80" marker-end="url(#b1001eb)"/>
<path class="ln" d="M150,198 V80" marker-end="url(#b1001ea)"/>
<text class="s m" x="158" y="134">erase</text>
<path class="ln" d="M226,198 V140 H249" marker-end="url(#b1001ea)"/>
<path class="ln" d="M305,198 V140 H281" marker-end="url(#b1001ea)"/>
<text class="s m" x="283" y="122">write</text>
<path class="ln" d="M390,198 V170 H404" marker-end="url(#b1001ea)"/>
<rect class="bx" x="120" y="200" width="60" height="36" rx="5"/><text x="150" y="223" text-anchor="middle">f: σ</text>
<rect class="bx" x="196" y="200" width="60" height="36" rx="5"/><text x="226" y="223" text-anchor="middle">i: σ</text>
<rect class="bx" x="267" y="200" width="76" height="36" rx="5"/><text x="305" y="223" text-anchor="middle">C̃: tanh</text>
<rect class="bx" x="360" y="200" width="60" height="36" rx="5"/><text x="390" y="223" text-anchor="middle">o: σ</text>
<path class="ln" d="M150,280 V238" marker-end="url(#b1001ea)"/>
<path class="ln" d="M226,280 V238" marker-end="url(#b1001ea)"/>
<path class="ln" d="M305,280 V238" marker-end="url(#b1001ea)"/>
<path class="ln" d="M390,280 V238" marker-end="url(#b1001ea)"/>
<rect class="bxa" x="110" y="280" width="310" height="34" rx="5"/><text x="265" y="302" text-anchor="middle">[hₜ₋₁, xₜ]</text>
<text class="s m" x="20" y="302">hₜ₋₁, xₜ</text>
<path class="ln" d="M80,297 H108" marker-end="url(#b1001ea)"/>
</svg>
<figcaption>The cell state runs along the top: the forget gate scales it, the input gate adds new content, and the output gate picks what becomes hₜ.</figcaption>
</figure>

Notice pattern. Every gate has same structure: concatenate previous hidden state + current input, multiply by learned weight matrix, add bias, pass through sigmoid. Differ only in learned weights — each gate independently learns what to care about. Candidate memory = same structure but tanh instead of sigmoid (producing content, not filter).

## Peephole Connections and Practical Tips

Standard LSTM: gates base decisions on previous hidden state + current input. Gers, Schmidhuber, Cummins (2000) pointed out: shouldn't gates peek at cell state too? Cell state = where long-term memory lives. Hidden state = filtered view. Gates making decisions based on secondhand summary.

**Peephole connections** add cell state as additional input to each gate. Empirically improve tasks requiring precise timing or counting — like producing signal after exactly N steps.

In practice, standard LSTMs without peepholes = default. Peepholes = niche optimization. Interview answer: "They let gates look at cell state directly, helps timing-sensitive tasks, rarely used because improvement marginal for most applications."

More practical notes:

**Gradient clipping** — non-negotiable for recurrent networks. Even with LSTMs, gradients can spike. Max gradient norm 1.0 or 5.0 = standard.

**Orthogonal initialization** for hidden-to-hidden weight matrix (`W_h`) maintains gradient norms during backprop. Orthogonal matrix has eigenvalues with magnitude 1 — neither amplifies nor shrinks. Exactly what we want for long-range gradient flow.

**Truncated BPTT** — compromise for very long sequences. Instead of backpropagating through entire sequence, chop into windows (say 100 steps), backprop within each. Lose ability to learn dependencies longer than window, but save memory and computation. Most real-world LSTM training uses some truncation.

## GRU — Same Idea, Fewer Moving Parts

LSTM works. Solved vanishing gradient problem, dominated field for nearly two decades. But lots of machinery — three gates, separate cell state, four weight matrices. In 2014, Cho et al. asked: can we get same benefit with less complexity?

**Gated Recurrent Unit** merges cell state and hidden state into single vector, reduces three gates to two.

**Update gate** decides how much old state to keep vs how much new info to write. Combined role of LSTM's forget + input gates:

```text
zₜ = σ(W_z · [hₜ₋₁, xₜ] + b_z)
```

**Reset gate** controls how much previous hidden state to use when computing candidate. When reset ≈ 0, candidate computed almost entirely from current input — network starting fresh:

```text
rₜ = σ(W_r · [hₜ₋₁, xₜ] + b_r)
```

**Candidate state** uses reset gate to optionally suppress previous hidden state:

```text
h̃ₜ = tanh(W · [rₜ ⊙ hₜ₋₁, xₜ] + b)
```

Final state = **interpolation** between old and new:

```text
hₜ = (1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ
```

Look at last line. `zₜ` ≈ 0 → keep old hidden state (LSTM equivalent: forget=1, input=0). `zₜ` ≈ 1 → replace with candidate (forget everything, write new). `(1 - z)` and `z` coupled — constrained to sum to 1 — so GRU can't independently control forgetting and updating. LSTM can: forget and input gates independent, so it can simultaneously erase old + write new, or keep old + write new. GRU forces trade-off.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="GRU blends the old state and the candidate with weights 1 minus z and z. Compared with LSTM: one state instead of two, two gates instead of three, coupled keep and write, three weight matrices instead of four."><title>GRU blends the old state and the candidate with weights 1 minus z and z. Compared with LSTM: one state instead of two, two gates instead of three, coupled keep and write, three weight matrices instead of four.</title><desc>The GRU update is a single dial: z near 0 keeps the old state, z near 1 takes the new one, so keeping and writing are tied together.</desc>
<text class="h" x="20" y="24">GRU: one dial z blends old and new</text>
<rect class="bx" x="20" y="44" width="70" height="36" rx="5"/><text x="55" y="67" text-anchor="middle">hₜ₋₁</text>
<rect class="bxa" x="390" y="44" width="70" height="36" rx="5"/><text x="425" y="67" text-anchor="middle">h̃ₜ</text>
<line class="ln" x1="110" y1="62" x2="370" y2="62"/>
<line class="ln" x1="110" y1="54" x2="110" y2="70"/>
<line class="ln" x1="370" y1="54" x2="370" y2="70"/>
<circle class="fa" cx="188" cy="62" r="7"/>
<text class="s m" x="110" y="96">z=0: keep old</text>
<text class="s m" x="370" y="96" text-anchor="end">z=1: take new</text>
<text class="mono s" x="240" y="140" text-anchor="middle">hₜ = (1 − z)·hₜ₋₁ + z·h̃ₜ</text>
<rect class="bx" x="20" y="158" width="210" height="140" rx="6"/>
<rect class="bxa" x="250" y="158" width="210" height="140" rx="6"/>
<text class="h" x="125" y="182" text-anchor="middle">LSTM</text>
<text class="h" x="355" y="182" text-anchor="middle">GRU</text>
<line class="la" x1="36" y1="200" x2="110" y2="200"/><text class="s" x="118" y="204">C</text>
<line class="ln" x1="36" y1="214" x2="110" y2="214"/><text class="s" x="118" y="218">h</text>
<text class="s m" x="138" y="211">2 states</text>
<line class="la" x1="266" y1="207" x2="340" y2="207"/><text class="s" x="348" y="211">h</text>
<text class="s m" x="368" y="211">1 state</text>
<text class="s" x="32" y="242">gates f, i, o</text>
<text class="s" x="32" y="260">f and i separate</text>
<text class="s" x="32" y="278">4 weight matrices</text>
<text class="s" x="262" y="242">gates z, r</text>
<text class="s" x="262" y="260">keep 1−z, write z</text>
<text class="s ok" x="262" y="278">3 matrices: ~25% less</text>
</svg>
<figcaption>The GRU update is a single dial: z near 0 keeps the old state, z near 1 takes the new one, so keeping and writing are tied together.</figcaption>
</figure>

Is coupling a problem? Empirically, most benchmarks: GRUs match LSTMs. Small datasets: GRUs sometimes better (~25% fewer params, less overfitting). Very long-range dependencies + plenty of data: LSTMs occasionally edge ahead. Difference rarely decisive. Start with GRU for speed. Switch to LSTM if gap appears.

Conveyor belt analogy: GRU = factory that merged belt and inspection station into one thing. Instead of separate belt (long-term) and output (short-term), one state serves both purposes. More compact, handles most workloads, costs some flexibility.

## Bidirectional RNNs

So far, weather predictor reads left to right — past to future. Makes sense for prediction: can't use tomorrow's data. But for other tasks, constraint is artificial.

Consider classifying *sentiment* of weather report: "The forecast was grim, but then the sun broke through." Reading only left to right — by "grim" you don't know about "but" that reverses everything. Reading right to left too — "grim" gets context from both directions: gloom before *and* reversal after.

**Bidirectional RNN** runs two separate RNNs over same sequence: one forward (left→right), one backward (right→left). At each step, two hidden states concatenated → richer representation capturing context from both past and future.

```text
Forward:    h₁→  h₂→  h₃→  h₄→
Backward:   ←h₁  ←h₂  ←h₃  ←h₄
Combined:  [h₁→;←h₁]  [h₂→;←h₂]  [h₃→;←h₃]  [h₄→;←h₄]
```

Combined hidden state at each position = twice the dimension. If each direction has hidden size 256, concatenated output = 512. Two RNNs have separate weights — learn different things. Forward learns patterns from what came before. Backward learns from what comes after. Together = full-context representation per position.

Bidirectional RNNs = workhorses for tasks where entire sequence available upfront: sentiment analysis, NER, POS tagging, encoder half of seq2seq. *Cannot* use for real-time generation — can't peek at future tokens while generating one at a time.

```python
encoder = nn.LSTM(
    input_size=128,
    hidden_size=256,
    num_layers=2,           # stacked: 2 layers deep
    bidirectional=True,     # forward + backward
    batch_first=True,
    dropout=0.3,            # dropout between layers
)
# Output hidden dim per step: 256 × 2 = 512
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Bidirectional RNN: a forward RNN reads x1 to x4 left to right, a backward RNN reads right to left, and at each position the two 256-number states are joined into 512 numbers."><title>Bidirectional RNN: a forward RNN reads x1 to x4 left to right, a backward RNN reads right to left, and at each position the two 256-number states are joined into 512 numbers.</title><desc>The forward and backward RNNs keep separate weights; their states at the same position are joined, so each output sees both past and future.</desc>
<defs><marker id="b1001ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1001gb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two RNNs read the same tokens</text>
<rect class="bxa" x="40" y="44" width="60" height="34" rx="5"/><text x="70" y="66" text-anchor="middle">h₁→</text>
<rect class="bx" x="40" y="204" width="60" height="34" rx="5"/><text x="70" y="226" text-anchor="middle">←h₁</text>
<rect class="bx" x="50" y="126" width="40" height="32" rx="5"/><text x="70" y="147" text-anchor="middle">x₁</text><path class="ln" d="M70,126 V80" marker-end="url(#b1001ga)"/><path class="ln" d="M70,158 V202" marker-end="url(#b1001ga)"/>
<rect class="bxa" x="140" y="44" width="60" height="34" rx="5"/><text x="170" y="66" text-anchor="middle">h₂→</text>
<rect class="bx" x="140" y="204" width="60" height="34" rx="5"/><text x="170" y="226" text-anchor="middle">←h₂</text>
<rect class="bx" x="150" y="126" width="40" height="32" rx="5"/><text x="170" y="147" text-anchor="middle">x₂</text><path class="ln" d="M170,126 V80" marker-end="url(#b1001ga)"/><path class="ln" d="M170,158 V202" marker-end="url(#b1001ga)"/>
<rect class="bxa" x="240" y="44" width="60" height="34" rx="5"/><text x="270" y="66" text-anchor="middle">h₃→</text>
<rect class="bx" x="240" y="204" width="60" height="34" rx="5"/><text x="270" y="226" text-anchor="middle">←h₃</text>
<rect class="bx" x="250" y="126" width="40" height="32" rx="5"/><text x="270" y="147" text-anchor="middle">x₃</text><path class="ln" d="M270,126 V80" marker-end="url(#b1001ga)"/><path class="ln" d="M270,158 V202" marker-end="url(#b1001ga)"/>
<rect class="bxa" x="340" y="44" width="60" height="34" rx="5"/><text x="370" y="66" text-anchor="middle">h₄→</text>
<rect class="bx" x="340" y="204" width="60" height="34" rx="5"/><text x="370" y="226" text-anchor="middle">←h₄</text>
<rect class="bx" x="350" y="126" width="40" height="32" rx="5"/><text x="370" y="147" text-anchor="middle">x₄</text><path class="ln" d="M370,126 V80" marker-end="url(#b1001ga)"/><path class="ln" d="M370,158 V202" marker-end="url(#b1001ga)"/>
<path class="la" d="M100,61 H138" marker-end="url(#b1001gb)"/><path class="ln" d="M140,221 H102" marker-end="url(#b1001ga)"/>
<path class="la" d="M200,61 H238" marker-end="url(#b1001gb)"/><path class="ln" d="M240,221 H202" marker-end="url(#b1001ga)"/>
<path class="la" d="M300,61 H338" marker-end="url(#b1001gb)"/><path class="ln" d="M340,221 H302" marker-end="url(#b1001ga)"/>
<text class="s ac" x="412" y="66">forward</text>
<text class="s" x="412" y="226">backward</text>
<rect class="lo dash" x="130" y="36" width="80" height="210" rx="6"/>
<text class="s ok" x="170" y="268" text-anchor="middle">[h₂→ ; ←h₂]</text>
<text class="s m" x="240" y="290" text-anchor="middle">256 + 256 = 512 numbers at each position</text>
</svg>
<figcaption>The forward and backward RNNs keep separate weights; their states at the same position are joined, so each output sees both past and future.</figcaption>
</figure>

Stacking layers — putting one RNN on top of another — other common extension. Hidden state of layer *l* at time *t* becomes input to layer *l+1* at same step. Lower layers capture local patterns (today's temp), higher layers capture abstract patterns (seasonal trends). Google's NMT system (2016) = 8-layer stacked LSTM. Residual connections beyond 2–3 layers help gradient flow — same principle as deep feedforward nets.

## The Sequential Bottleneck

LSTM and GRU solved vanishing gradient problem. Enormous achievement. But left another problem untouched: **sequential bottleneck**.

Look at unrolled RNN. Computing `h₂` requires `h₁`. Computing `h₃` requires `h₂`. Every step depends on previous. Cannot parallelize. Sequence length 500 = 500 sequential ops. On GPU that does thousands of ops simultaneously — heartbreaking. Using fraction of available power.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="On a time axis, an RNN computes h1, h2, h3 up to h500 one after another, while attention handles all 500 positions in the same step."><title>On a time axis, an RNN computes h1, h2, h3 up to h500 one after another, while attention handles all 500 positions in the same step.</title><desc>The RNN must compute its states one by one; attention links every position directly, so the work runs side by side.</desc>
<defs><marker id="b1001ha" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1001hb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Work laid out on a time axis</text>
<text class="s" x="20" y="48">RNN: each step waits for the one before</text>
<rect class="bxw" x="20" y="60" width="44" height="30" rx="4"/><text class="s" x="42" y="80" text-anchor="middle">h₁</text>
<path class="lw" d="M64,75 H76" marker-end="url(#b1001hb)"/>
<rect class="bxw" x="78" y="60" width="44" height="30" rx="4"/><text class="s" x="100" y="80" text-anchor="middle">h₂</text>
<path class="lw" d="M122,75 H134" marker-end="url(#b1001hb)"/>
<rect class="bxw" x="136" y="60" width="44" height="30" rx="4"/><text class="s" x="158" y="80" text-anchor="middle">h₃</text>
<path class="lw dash" d="M180,75 H390" marker-end="url(#b1001hb)"/>
<text class="m" x="285" y="70" text-anchor="middle">…</text>
<rect class="bxw" x="392" y="60" width="60" height="30" rx="4"/><text class="s" x="422" y="80" text-anchor="middle">h₅₀₀</text>
<text class="s wa" x="20" y="114">500 steps in a row: most of the GPU sits idle</text>
<line class="gr" x1="20" y1="130" x2="460" y2="130"/>
<text class="s" x="20" y="152">Attention: every position at once</text>
<rect class="bxo" x="20" y="162" width="70" height="20" rx="3"/><text class="s" x="55" y="177" text-anchor="middle">pos 1</text>
<rect class="bxo" x="20" y="185" width="70" height="20" rx="3"/><text class="s" x="55" y="200" text-anchor="middle">pos 2</text>
<text class="m" x="55" y="219" text-anchor="middle">⋮</text>
<rect class="bxo" x="20" y="224" width="70" height="20" rx="3"/><text class="s" x="55" y="239" text-anchor="middle">pos 500</text>
<text class="s ok" x="104" y="200">one parallel step, no chain</text>
<path class="ln" d="M20,254 H470" marker-end="url(#b1001ha)"/>
<text class="s m" x="452" y="246" text-anchor="end">time</text>
</svg>
<figcaption>The RNN must compute its states one by one; attention links every position directly, so the work runs side by side.</figcaption>
</figure>

Gets worse. In seq2seq for translation, encoder compresses entire input into single fixed-length vector (final hidden state). Everything decoder needs about 50-word sentence must fit in one vector. Bottleneck → information lost. Next section: attention alleviates this by letting decoder look at every encoder hidden state, not just final one. Section after: transformer eliminates sequential dependency entirely.

Recurrent models dominated sequence processing late 1990s through 2017. Then Vaswani et al. published "Attention Is All You Need" — era of recurrence began closing. Sequential bottleneck (inability to parallelize) = main reason. Attention connects every position to every other directly, no sequential chain, training becomes massively parallel.

Knowing why recurrence was abandoned makes motivation for attention click instantly. That's why this chapter exists.

## Recall
1. Why can a plain feedforward network not handle a sequence well?
2. Why does the gradient vanish in a vanilla RNN?
3. What is the key line of the LSTM, and why does it help?
4. How is a GRU different from an LSTM?
5. What problem do LSTM and GRU leave unsolved?

<details><summary>Answers</summary>

1. It takes one fixed-size vector and has no idea of before or after. Flattening the sequence locks you to one length and throws away the order.
2. BPTT multiplies one term per time step (W_h and the tanh derivative). With a per-step multiplier of 0.9, after 50 steps the gradient is 0.9⁵⁰ ≈ 0.0052, so early steps get almost no learning signal.
3. Cₜ = fₜ ⊙ Cₜ₋₁ + iₜ ⊙ C̃ₜ. The cell state is updated by addition. When the forget gate is near 1 and the input gate near 0, the cell state and its gradient pass through unchanged.
4. It merges cell state and hidden state into one vector and uses two gates (update and reset). Because z and 1 − z are coupled, it cannot forget and write independently. It has about 25% fewer parameters.
5. The sequential bottleneck: each hidden state needs the previous one, so the steps cannot run in parallel on a GPU.

</details>

## Related on BackpropBytes
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [06 Sequence Models & Transformers · Full syllabus](../syllabus/06-sequence-models-transformers.html)
