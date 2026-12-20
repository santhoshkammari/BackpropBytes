# 359 — Mechanistic Interpretability and Sparse Autoencoders

**Part:** Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** read the primary papers, cross-check the numbers, draw each idea once

## What we are looking at

Mechanistic interpretability (mech interp) asks a narrow question: **what computation is the model actually doing?** Not "which input pixels mattered" (that is attribution), and not "does this layer correlate with syntax" (that is probing). It wants the algorithm: which components read which representations, how they are wired, and what they write back.

The field has three connected halves:

1. **Features** — what is represented at a point in the residual stream? (superposition, sparse autoencoders)
2. **Circuits** — which features, heads and MLPs read and write those representations to produce a behavior? (induction heads, IOI, patching, attribution graphs)
3. **Control** — if we change a representation, does the behavior change in the predicted way? (steering, clamping, ablation)

A useful slogan: features are the *nouns*, circuits are the *verbs*, and steering is the *test* that the noun is real.

## 1. The substrate: residual stream, heads, MLPs

A transformer block is attention plus an MLP. Both read from and write to the **residual stream**, a shared bus that every component adds into. Two consequences matter for interpretability:

- Every component's output is a vector that can be projected onto the logit direction. That gives **direct logit attribution**: how much did head 9.6 push " Mary" up?
- Because the stream is additive, paths through components can be traced. The output of a head can be decomposed into a **QK circuit** (where it attends: query · key) and an **OV circuit** (what it writes: value → output).

MLPs look like key-value memories: they read a direction and write a direction. Causal tracing in ROME localized factual recall to mid-layer MLPs at subject-token positions, which is why editing those weights can change a fact.

Two styles of work:

- **Bottom-up:** start from small components, reverse-engineer them, then compose. Induction heads and IOI are this style.
- **Top-down:** start from a behavior, localize it with causal interventions, then explain the pieces. Attribution graphs are this style.

Modern papers mix both: find a circuit with patching, then label its features with SAEs, then validate with steering.

## 2. Features, and the linear hypothesis

A **feature** is a property of the input that the model represents and uses. The working hypothesis is that features are **directions** in activation space, not individual neurons. Park, Choe and Veitch (2023) formalize this as the linear representation hypothesis and show how probes and steering vectors both fall out of it.

A **neuron** is just a coordinate axis. It is not a feature. **Polysemanticity** means one neuron fires for several unrelated features, and it is the norm, not an exception:

- A neuron in an early layer may respond to "Python code", "the color blue" and "text near the top of a document".
- Its activation is one number, so it cannot separately report three features. The information is superposed.

Why believe features are directions?

- **Probes:** a linear classifier on frozen activations can decode a property. This shows the property is linearly present, not that the model uses it.
- **Steering:** adding the difference between positive and negative activations changes behavior (section 6). That is causal evidence.
- **SAEs:** a sparse overcomplete dictionary recovers directions that are more interpretable than neurons (section 4).

Caveat: "feature" is a modeling choice. An SAE feature is a direction that was useful under one dictionary, at one width, on one layer. It is not automatically *the* unit the model uses.

## 3. Superposition: why neurons are polysemantic

The capacity argument is simple. A layer has `d` numbers. The world has many more features. If features were dense, the model could keep at most `d` of them. But language features are **sparse**: in any one token, only a few are active. So the model can store more than `d` features as non-orthogonal directions and pay interference only when two active features collide.

Elhage et al. (2022) made this precise with a toy model:

- input `x ∈ R^n` with sparse features,
- hidden `h = Wx`, where `W` maps down to `d < n` dimensions,
- reconstruction `x' = ReLU(Wᵀh + b)`,
- loss `L = Σ_x Σ_i I_i (x_i − x'_i)²`, a weighted MSE that lets some features matter more.

<figure class="dg">
<svg viewBox="0 0 440 300" role="img" aria-label="Two neuron axes hold five feature directions drawn as a pentagon. Each feature is a direction, not an axis, so one neuron overlaps several features.">
<defs><marker id="p359a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">2 dimensions, 5 features</text>
<line class="gr" x1="40" y1="150" x2="400" y2="150"/>
<line class="gr" x1="220" y1="40" x2="220" y2="260"/>
<path class="la" d="M220,150 L220,50" marker-end="url(#p359a)"/>
<path class="la" d="M220,150 L315,119" marker-end="url(#p359a)"/>
<path class="la" d="M220,150 L279,231" marker-end="url(#p359a)"/>
<path class="la" d="M220,150 L161,231" marker-end="url(#p359a)"/>
<path class="la" d="M220,150 L125,119" marker-end="url(#p359a)"/>
<text class="s" x="220" y="42" text-anchor="middle">royalty</text>
<text class="s" x="326" y="112">purple</text>
<text class="s" x="290" y="248">top of doc</text>
<text class="s" x="150" y="248" text-anchor="end">cat</text>
<text class="s" x="114" y="112" text-anchor="end">legal</text>
<text class="s m" x="396" y="170" text-anchor="end">neuron 1</text>
<text class="s m" x="232" y="36">neuron 2</text>
<text class="s wa" x="220" y="284" text-anchor="middle">one neuron fires for many features</text>
</svg>
<figcaption>Features are directions, neurons are axes: five features share two dimensions, and each neuron overlaps several of them.</figcaption>
</figure>

What the toy models showed:

- **Sparsity is necessary.** With dense inputs the model behaves like PCA: keep the most important directions, drop the rest.
- **Superposition is a phase change.** As sparsity rises, the optimal `W` discontinuously switches from "few orthogonal features" to "many packed features".
- **Geometry appears.** Features first pair up as antipodal pairs (one direction serves two features, `w` and `−w`), then organize into triangles, pentagons, tetrahedra and other polytopes.
- **Nonlinearity helps.** The ReLU at the output filters small interference; without it, packed features would add noise to every reconstruction.

Superposition is a hypothesis about real models, not a theorem. The evidence is indirect: polysemantic neurons, SAE dictionaries that keep finding new features as width grows, and steering directions that work.

## 4. Sparse autoencoders

An SAE is dictionary learning on activations. Collect `x ∈ R^D` at one layer and token position, then learn an overcomplete dictionary with `F ≫ D` latents.

The classic form:

```
f = ReLU(W_e x + b_e)          # features, sparse and non-negative
x̂ = W_d f + b_d               # reconstruction
L = ‖x − x̂‖² + λ‖f‖₁          # reconstruction + sparsity
```

<figure class="dg">
<svg viewBox="0 0 460 340" role="img" aria-label="An activation of 512 numbers goes through an encoder to 4096 feature activations, only a few of which are on, then through a decoder back to a 512-number reconstruction. The loss is reconstruction error plus a sparsity penalty.">
<defs><marker id="p359b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">sparse autoencoder (dictionary learning)</text>
<rect class="bxa" x="30" y="80" width="54" height="150"/>
<text class="mono s" x="57" y="68" text-anchor="middle">x</text>
<text class="mono s m" x="57" y="246" text-anchor="middle">512</text>
<path class="ln" d="M84,155 H158" marker-end="url(#p359b)"/>
<text class="mono s" x="121" y="145" text-anchor="middle">W_e</text>
<text class="mono s" x="215" y="40" text-anchor="middle">f (4096)</text>
<rect class="bx" x="160" y="48" width="110" height="14"/>
<rect class="bxo" x="160" y="66" width="110" height="14"/>
<text class="s ok" x="278" y="77">bridge</text>
<rect class="bx" x="160" y="84" width="110" height="14"/>
<rect class="bx" x="160" y="102" width="110" height="14"/>
<rect class="bx" x="160" y="120" width="110" height="14"/>
<rect class="bxo" x="160" y="138" width="110" height="14"/>
<text class="s ok" x="278" y="149">python</text>
<rect class="bx" x="160" y="156" width="110" height="14"/>
<rect class="bx" x="160" y="174" width="110" height="14"/>
<rect class="bx" x="160" y="192" width="110" height="14"/>
<rect class="bxo" x="160" y="210" width="110" height="14"/>
<text class="s ok" x="278" y="221">cat</text>
<rect class="bx" x="160" y="228" width="110" height="14"/>
<rect class="bx" x="160" y="246" width="110" height="14"/>
<path class="ln" d="M270,155 H344" marker-end="url(#p359b)"/>
<text class="mono s" x="307" y="145" text-anchor="middle">W_d</text>
<rect class="bxo" x="346" y="80" width="54" height="150"/>
<text class="mono s" x="373" y="68" text-anchor="middle">x̂</text>
<text class="mono s m" x="373" y="246" text-anchor="middle">512</text>
<text class="s ok" x="215" y="278" text-anchor="middle">few on</text>
<text class="mono s" x="230" y="306" text-anchor="middle">x̂ = b_d + Σ f_i · W_d[:, i]</text>
<text class="mono s m" x="230" y="326" text-anchor="middle">loss = ‖x − x̂‖² + λ‖f‖₁</text>
</svg>
<figcaption>The encoder widens 512 numbers into 4096 candidate features, sparsity keeps only a few on, and the decoder rebuilds the activation from them.</figcaption>
</figure>

Why it works: if the model's true features are sparse, the L1 pressure makes the dictionary align its latents with them. The decoder columns become the feature directions, and `f_i` is how strongly feature `i` is present.

The tension is the whole game: more sparsity gives cleaner features but worse reconstruction. `λ` picks a point on that frontier.

### The variants

| Variant | Activation / penalty | What it fixes | What it costs |
|---|---|---|---|
| ReLU + L1 | `ReLU(W_e x + b_e)`, `λ‖f‖₁` | simplest | L1 **shrinks** active values, so magnitudes are biased low |
| TopK (Gao et al., 2024) | keep the `k` largest, no L1 | fixed `L0 = k`, no shrinkage | needs dead-latent handling; `k` is global |
| Gated (Rajamanoharan et al., 2024) | separate gate and magnitude, L1 only on the gate | shrinkage; half as many firing features for the same reconstruction | more parameters |
| JumpReLU (Rajamanoharan et al., 2024) | per-feature threshold `θ`, straight-through estimator | directly optimizes L0, SOTA reconstruction at matched sparsity | discontinuous activation, needs an STE |

Practical training details that matter:

- **Normalize activations.** Anthropic scaled activations so their average squared L2 norm equals the residual dimension `D`.
- **Initialize well.** TopK SAEs initialize the encoder to the transpose of the decoder.
- **Handle dead latents.** A latent that never fires gets no gradient. The TopK fix is an auxiliary loss that reconstructs the error with the top `k_aux` dead latents.
- **Use enough data.** Hundreds of millions to billions of activation vectors, from a fixed model on a fixed distribution.

### How to evaluate an SAE

- **Reconstruction:** MSE, or variance explained.
- **Sparsity:** L0, the average number of active features per token.
- **Loss recovered:** replace the model's activations with the SAE reconstruction and measure how much of the LM loss reduction survives. This is the metric that matters for "did we keep the model's computation?".
- **Downstream KL / cross-entropy:** the same idea on predictions.
- **Auto-interp:** an LLM labels features from activating examples; measure whether the label predicts held-out activations.
- **Causal tests:** ablate or clamp a feature and see if the behavior moves.

### The numbers worth remembering

| Result | Number | Source |
|---|---|---|
| One-layer transformer MLP width | 512 neurons | Towards Monosemanticity |
| SAE width sweep | 1× to 256× (512 to 131,072 features) | Towards Monosemanticity |
| Main 4,096-feature run (8×) | recovers 79% of the MLP's loss reduction | Towards Monosemanticity |
| 131,072-feature run, L1 = 0.004 | recovers 94.5% of loss | Towards Monosemanticity |
| Dead + ultra-low-density in the 4,096 run | 168 dead, 292 ultra-low | Towards Monosemanticity |
| Claude 3 Sonnet SAE widths | 1M, 4M, 34M features | Scaling Monosemanticity |
| Active features per token | under 300 | Scaling Monosemanticity |
| Variance explained | at least 65% | Scaling Monosemanticity |
| Dead features | 2% (1M), 35% (4M), 65% (34M) | Scaling Monosemanticity |
| GPT-4 TopK SAE | 16M latents, 40B tokens, 7% dead | Scaling and evaluating SAEs |

The Golden Gate Bridge feature (`34M/31164353`) is the famous one: clamping it to 10× its maximum activation made Claude identify itself as the bridge. Feature steering is the causal test that the dictionary learned something the model actually uses.

### What is wrong with SAEs

SAEs are a lens, not ground truth. The known problems:

- **Feature splitting.** A wider dictionary splits one feature into finer children ("math" becomes "algebra", "geometry", "calculus"). There is no canonical granularity, so the feature list depends on the width you chose.
- **Feature absorption.** In a hierarchy, the parent silently stops firing when its child fires. The concept is still represented, but under the child's name. Chanin et al. (2024) show this is caused by the sparsity objective and is not fixed by changing width or sparsity.
- **Non-identifiability.** Many dictionaries reconstruct the activation equally well. An SAE basis is one of many; there is no guarantee it is the model's basis. This is the "canonical units" critique.
- **Weak downstream usefulness.** Kantamneni et al. (2025) tested SAEs on sparse probing under data scarcity, class imbalance, label noise and covariate shift. SAEs sometimes helped on one dataset, but ensembles using SAEs did not consistently beat ensembles using simple baselines.
- **Dense and dead latents.** A feature that fires on almost every token is not useful. A latent that never fires is wasted. Both are common at large widths.
- **Cost.** A full dictionary set for a frontier model can cost more than pretraining. Anthropic called full coverage compute-prohibitive.

<figure class="dg">
<svg viewBox="0 0 440 280" role="img" aria-label="A parent feature math splits into three child features algebra, geometry and calculus as the dictionary grows. A token that should fire math fires only algebra, because the parent is absorbed into its child.">
<defs><marker id="p359c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="p359cw" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">the dictionary is a lens, not a fact</text>
<rect class="bxa" x="170" y="48" width="100" height="34" rx="4"/>
<text class="mono" x="220" y="70" text-anchor="middle">math</text>
<text class="s m" x="284" y="69">parent</text>
<path class="ln" d="M220,82 V105 M90,105 H350 M90,105 V130 M220,105 V130 M350,105 V130"/>
<rect class="bx" x="40" y="130" width="100" height="30" rx="4"/>
<text class="mono" x="90" y="150" text-anchor="middle">algebra</text>
<rect class="bx" x="170" y="130" width="100" height="30" rx="4"/>
<text class="mono" x="220" y="150" text-anchor="middle">geometry</text>
<rect class="bx" x="300" y="130" width="100" height="30" rx="4"/>
<text class="mono" x="350" y="150" text-anchor="middle">calculus</text>
<text class="s m" x="284" y="127">children</text>
<rect class="bxo" x="30" y="200" width="150" height="34" rx="4"/>
<text class="mono s" x="105" y="221" text-anchor="middle">token: quadratic formula</text>
<path class="lo" d="M180,217 L88,162" marker-end="url(#p359c)"/>
<text class="s ok" x="120" y="188">fires</text>
<path class="lw dash" d="M180,223 Q220,160 220,84" marker-end="url(#p359cw)"/>
<text class="s wa" x="246" y="200">should fire</text>
<text class="s m" x="20" y="264">more width gives finer features, not a unique answer</text>
</svg>
<figcaption>A wider dictionary splits a parent into children; absorption then hides the parent, so the same concept gets different names at different widths.</figcaption>
</figure>

## 5. Circuits

A **circuit** is a subgraph of components and connections that implements a behavior. The IOI paper's three validation criteria are a good standard:

- **Faithfulness:** the circuit's behavior matches the full model.
- **Completeness:** it contains the important parts.
- **Minimality:** it does not contain unnecessary parts.

### Induction heads

The cleanest discovered algorithm (Olsson et al., 2022):

- A **previous-token head** copies the token before position `i` into position `i`.
- An **induction head** then matches the current token `A` against earlier occurrences and attends to the token that followed the earlier `A`.
- So the sequence `[A][B] … [A]` makes `[B]` more likely.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Token row Harry met Sally at the park, then Harry met blank. The previous-token head links the second met to the earlier met. The induction head attends from that met to Sally, and Sally is copied to the blank.">
<defs><marker id="p359d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p359d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">induction head: copy what followed last time</text>
<rect class="bx" x="52" y="100" width="44" height="30" rx="4"/>
<text class="s" x="74" y="120" text-anchor="middle">Harry</text>
<rect class="bx" x="100" y="100" width="32" height="30" rx="4"/>
<text class="s" x="116" y="120" text-anchor="middle">met</text>
<rect class="bxo" x="136" y="100" width="44" height="30" rx="4"/>
<text class="s" x="158" y="120" text-anchor="middle">Sally</text>
<rect class="bx" x="184" y="100" width="24" height="30" rx="4"/>
<text class="s" x="196" y="120" text-anchor="middle">at</text>
<rect class="bx" x="212" y="100" width="28" height="30" rx="4"/>
<text class="s" x="226" y="120" text-anchor="middle">the</text>
<rect class="bx" x="244" y="100" width="36" height="30" rx="4"/>
<text class="s" x="262" y="120" text-anchor="middle">park</text>
<rect class="bx" x="284" y="100" width="20" height="30" rx="4"/>
<text class="s" x="294" y="120" text-anchor="middle">…</text>
<rect class="bx" x="308" y="100" width="44" height="30" rx="4"/>
<text class="s" x="330" y="120" text-anchor="middle">Harry</text>
<rect class="bxa" x="356" y="100" width="32" height="30" rx="4"/>
<text class="s" x="372" y="120" text-anchor="middle">met</text>
<rect class="bxw" x="392" y="100" width="36" height="30" rx="4"/>
<text class="s" x="410" y="120" text-anchor="middle">___</text>
<path class="la" d="M370,98 Q349,66 330,98" marker-end="url(#p359d1)"/>
<text class="s ac" x="350" y="60" text-anchor="middle">head 1: previous token</text>
<path class="lo" d="M370,132 Q264,206 160,132" marker-end="url(#p359d2)"/>
<text class="s ok" x="264" y="214" text-anchor="middle">head 2: find the earlier 'met'</text>
<path class="lo dash" d="M158,98 Q284,30 408,98" marker-end="url(#p359d2)"/>
<text class="s ok" x="284" y="44" text-anchor="middle">copy Sally to the output</text>
<text class="s ok" x="410" y="160" text-anchor="middle">predict Sally</text>
<text class="mono s m" x="20" y="240">[A][B] … [A] → [B]</text>
</svg>
<figcaption>The previous-token head marks "met" with what came before it; the induction head then finds the earlier "met" and copies what followed it, Sally.</figcaption>
</figure>

Why induction heads matter: they appear in a **phase change** early in training, and that phase change coincides with a sudden jump in in-context learning. Ablating them reduces in-context learning. They are the best evidence that a transformer learns a real algorithm, not just a lookup table.

### IOI: a circuit for a real task

Wang et al. (2022) explained how GPT-2 small answers indirect-object questions like:

> When Mary and John went to the store, John gave a drink to ___

The answer is Mary (the indirect object), not John (the subject who gave the drink). Their circuit has **26 attention heads in 7 classes**, found with ablation and path patching. The story in three steps:

- **Duplicate-token heads** notice that "John" appears twice and mark the duplicate's position.
- **S-inhibition heads** use that mark to remove the duplicate name from the attention of the name-mover heads.
- **Name-mover heads** copy the remaining name ("Mary") to the output.
- **Backup name-movers** take over when the main ones are ablated, which is why the circuit is redundant.

This is the largest end-to-end reverse-engineering of a natural behavior in a real LM, and it is still just GPT-2 small and one task.

### The intervention toolkit

<figure class="dg">
<svg viewBox="0 0 460 260" role="img" aria-label="Three columns: clean run, corrupted run, patched run. Each has a prompt, a head activation and an answer. Copying the clean head activation into the corrupted run restores the answer Mary, shown by a bar that goes from high to low to restored.">
<defs><marker id="p359e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="p359en" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">activation patching: swap one piece between runs</text>
<text class="s m" x="100" y="48" text-anchor="middle">clean</text>
<text class="s m" x="250" y="48" text-anchor="middle">corrupted</text>
<text class="s m" x="400" y="48" text-anchor="middle">patched</text>
<rect class="bx" x="50" y="58" width="100" height="28" rx="4"/>
<text class="s" x="100" y="77" text-anchor="middle">the prompt</text>
<rect class="bx" x="200" y="58" width="100" height="28" rx="4"/>
<text class="s" x="250" y="77" text-anchor="middle">the prompt</text>
<rect class="bx" x="350" y="58" width="100" height="28" rx="4"/>
<text class="s" x="400" y="77" text-anchor="middle">the prompt</text>
<rect class="bx" x="50" y="100" width="100" height="28" rx="4"/>
<text class="s" x="100" y="119" text-anchor="middle">head 9.6</text>
<rect class="bx" x="200" y="100" width="100" height="28" rx="4"/>
<text class="s" x="250" y="119" text-anchor="middle">head 9.6</text>
<rect class="bxa" x="350" y="100" width="100" height="28" rx="4"/>
<text class="s" x="400" y="119" text-anchor="middle">head 9.6</text>
<rect class="bxo" x="50" y="142" width="100" height="28" rx="4"/>
<text class="s" x="100" y="161" text-anchor="middle">Mary</text>
<rect class="bxw" x="200" y="142" width="100" height="28" rx="4"/>
<text class="s" x="250" y="161" text-anchor="middle">John</text>
<rect class="bxo" x="350" y="142" width="100" height="28" rx="4"/>
<text class="s" x="400" y="161" text-anchor="middle">Mary</text>
<rect class="bxo" x="50" y="186" width="100" height="10"/>
<rect class="bxw" x="200" y="186" width="24" height="10"/>
<rect class="bxa" x="350" y="186" width="80" height="10"/>
<text class="s m" x="100" y="212" text-anchor="middle">high</text>
<text class="s m" x="250" y="212" text-anchor="middle">low</text>
<text class="s m" x="400" y="212" text-anchor="middle">restored</text>
<path class="ln" d="M100,86 V100 M250,86 V100 M400,86 V100 M100,128 V142 M250,128 V142 M400,128 V142" marker-end="url(#p359en)"/>
<path class="lw dash" d="M150,114 Q250,142 350,114" marker-end="url(#p359e)"/>
<text class="s wa" x="250" y="92" text-anchor="middle">patch this activation</text>
</svg>
<figcaption>Patching swaps one activation from a clean run into a corrupted run; if the metric comes back, that activation carries the information.</figcaption>
</figure>

- **Ablation:** zero, mean or resample a component. Cheap, but a big ablation can push the model off-distribution.
- **Activation patching / causal tracing:** run clean, run corrupted, restore one activation, measure how much of the metric returns. ROME used it to localize factual recall to mid-layer MLPs.
- **Path patching:** restore only a specific path (for example, head 9.6 → head 10.7), not the whole activation.
- **Attribution patching:** a first-order gradient approximation of patching, cheap enough to score thousands of components.
- **Sparse feature circuits:** the same interventions on SAE features instead of heads (Marks et al., 2024), which gives more interpretable units and enables editing.
- **Attribution graphs:** replace the MLPs with cross-layer transcoders (CLTs), then build a graph of feature-to-feature linear attributions for one prompt (Ameisen et al., 2025). Nodes are active features; edges are local linear effects; "error nodes" absorb the MLP output the CLT does not explain. Applied to Claude 3.5 Haiku.

What attribution graphs found in Claude 3.5 Haiku:

- Two-hop reasoning: "the capital of the state containing Dallas" lights up a Texas feature and then an Austin feature.
- Planning in poems: before writing a line, the model represents candidate rhyming words for the end of the line.
- Addition: lookup-table-like features for digit pairs, reused in very different contexts.
- Hallucination: circuits that decide whether an entity is familiar enough to answer or to profess ignorance.
- Refusal: a circuit around the refusal direction.

That is impressive, but it is a case-study method: one prompt at a time, on a replacement model, with error nodes that admit what is missing.

## 6. Steering

Steering is the causal test of an interpretation. If a direction really represents a feature, adding it should change behavior, and subtracting it should change it the other way.

<figure class="dg">
<svg viewBox="0 0 460 280" role="img" aria-label="Positive and negative prompts give activations a plus and a minus. Their mean difference is a steering vector v. Adding alpha times v to the residual stream at layer L tilts the output.">
<defs><marker id="p359f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p359fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">steering: add one direction at inference</text>
<rect class="bxo" x="30" y="48" width="130" height="32" rx="4"/>
<text class="s" x="95" y="68" text-anchor="middle">I love this</text>
<rect class="bxw" x="30" y="100" width="130" height="32" rx="4"/>
<text class="s" x="95" y="120" text-anchor="middle">I hate this</text>
<rect class="bx" x="190" y="48" width="60" height="32" rx="4"/>
<text class="mono s" x="220" y="68" text-anchor="middle">a+</text>
<rect class="bx" x="190" y="100" width="60" height="32" rx="4"/>
<text class="mono s" x="220" y="120" text-anchor="middle">a−</text>
<path class="ln" d="M160,64 H188 M160,116 H188"/>
<path class="ln" d="M250,64 L288,80 M250,116 L288,100"/>
<rect class="bxa" x="290" y="66" width="140" height="48" rx="4"/>
<text class="mono s" x="360" y="86" text-anchor="middle">v = mean(a+)</text>
<text class="mono s" x="360" y="104" text-anchor="middle">− mean(a−)</text>
<rect class="bx" x="30" y="180" width="150" height="40" rx="4"/>
<text class="s" x="105" y="204" text-anchor="middle">residual at layer L</text>
<circle class="bxa" cx="230" cy="200" r="16"/>
<text x="230" y="205" text-anchor="middle">+</text>
<rect class="bxo" x="280" y="180" width="150" height="40" rx="4"/>
<text class="s" x="355" y="204" text-anchor="middle">output tilts positive</text>
<path class="ln" d="M180,200 H212" marker-end="url(#p359f)"/>
<path class="la" d="M246,200 H278" marker-end="url(#p359fa)"/>
<path class="la" d="M360,114 V200 H248" marker-end="url(#p359fa)"/>
<text class="s ac" x="304" y="192">α·v</text>
<text class="s m" x="20" y="252">α &gt; 0 pushes one way, α &lt; 0 the other, α = 0 is the model</text>
</svg>
<figcaption>A steering vector is the average activation difference between positive and negative examples; adding a multiple of it at inference pushes the output.</figcaption>
</figure>

The main methods:

- **ActAdd** (Turner et al., 2023): contrast a prompt pair ("Love" vs "Hate"), take the activation difference, add it during the forward pass. Works with one pair.
- **Contrastive activation addition (CAA)** (Panickssery et al., 2024): average `a+ − a−` over many contrast pairs, then add at all token positions after the prompt with coefficient `α`. On Llama 2 Chat it steers sentiment, sycophancy and other behaviors while minimally reducing capabilities.
- **Refusal direction** (Arditi et al., 2024): a single direction across 13 open chat models up to 72B. Erasing it makes the model comply with harmful requests; adding it makes it refuse harmless ones. This is the strongest evidence that one direction can be behavioral.
- **SAE feature clamping:** set `f_i` to a multiple of its maximum activation. Golden Gate at 10×; a scam-email feature at a high value overcame harmlessness training and produced a scam email.

Caveats:

- The effect depends on layer, coefficient and prompt. Too large an `α` degrades fluency.
- A direction can be entangled with several behaviors. "Refusal" is one direction, but it is not the only thing in it.
- Steering success does not prove the feature is the model's only representation. It proves the direction is causally upstream of the behavior.
- Most steering papers test many-choice or short generations, not long agentic behavior.

## 7. What is solid, what is open

Solid:

- Superposition is real in toy models and is the best current explanation for polysemantic neurons.
- SAEs recover interpretable, causally relevant directions at scale, and feature clamping changes behavior.
- Induction heads are a real circuit tied to in-context learning.
- Activation patching reliably localizes information for many small behaviors.
- A single refusal direction mediates refusal in many open chat models.

Open or contested:

- Whether SAE latents are canonical features or just one useful basis.
- Whether circuits found with CLTs are faithful, and whether the method scales to long, agentic behaviors.
- Whether interpretability actually delivers safety: monitoring, auditing, and early warning.
- How to evaluate interpretability itself. Auto-interp scores and downstream usefulness correlate weakly.
- Cost. Full SAE coverage of a frontier model may exceed the pretraining compute.
- The gap between "we found a circuit for this prompt" and "we understand the model".

## 8. Code

A minimal TopK SAE. The sparsity is in the `topk`, so there is no L1 term and no shrinkage.

```python
import torch, torch.nn.functional as F

class TopKSAE(torch.nn.Module):
    def __init__(self, d_model, n_feat, k=32):
        super().__init__()
        self.enc = torch.nn.Linear(d_model, n_feat)
        self.dec = torch.nn.Linear(n_feat, d_model, bias=False)
        self.k = k
    def forward(self, x):                  # x: (B, T, d_model)
        f = self.enc(x)
        v, i = f.topk(self.k, dim=-1)       # exactly k features stay on
        f = torch.zeros_like(f).scatter(-1, i, F.relu(v))
        return self.dec(f), f             # x_hat: (B, T, d_model)

sae = TopKSAE(512, 4096, k=32)
x_hat, f = sae(x)
loss = F.mse_loss(x_hat, x)                # sparsity comes from TopK
```

Training is a normal loop:

```python
opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
for x in loader:                          # x: (B, T, D) activations
    x_hat, f = sae(x)
    loss = F.mse_loss(x_hat, x)
    opt.zero_grad(); loss.backward(); opt.step()
```

Steering is a hook that adds the feature direction:

```python
def steer(module, inputs, output, vec, alpha):
    return output + alpha * vec           # vec: (D,), broadcast over (B, T)

v = sae.dec.weight[feature_id]             # the direction of one feature
h = model.layers[12].register_forward_hook(
    lambda m, i, o: steer(m, i, o, v, alpha=4.0))
# ... run the model, then h.remove()
```

## 9. Recall

1. Why can a model store more features than it has dimensions?
2. What does an SAE reconstruct, and what are the two terms of its loss?
3. What is the difference between activation patching and steering?
4. What two heads make an induction head, and what does the pair compute?

<details><summary>Answers</summary>

1. Features are sparse: only a few are active at once. The model stores them as overlapping directions and pays interference only when active features collide, so sparsity buys capacity.
2. It reconstructs a layer's activation vector `x` from an overcomplete sparse dictionary. The loss is reconstruction error `‖x − x̂‖²` plus a sparsity penalty `λ‖f‖₁` (or a TopK/threshold constraint).
3. Patching copies an activation from one run into another to test whether that activation carries the information for a metric. Steering adds a direction to the activations to push behavior, without a second run.
4. A previous-token head and an induction head. The first marks each token with what came before it; the second finds an earlier occurrence of the current token and attends to the token that followed it, copying it forward. `[A][B] … [A] → [B]`.

</details>

## Sources

- Elhage et al., *Toy Models of Superposition*, Transformer Circuits, 2022. https://transformer-circuits.pub/2022/toy_model/index.html
- Olsson et al., *In-context Learning and Induction Heads*, Transformer Circuits, 2022. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
- Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*, Transformer Circuits, 2023. https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Templeton et al., *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*, Transformer Circuits, 2024. https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Gao et al., *Scaling and evaluating sparse autoencoders*, arXiv:2406.04093, 2024. https://arxiv.org/abs/2406.04093
- Rajamanoharan et al., *Improving Dictionary Learning with Gated Sparse Autoencoders*, arXiv:2404.16014, 2024. https://arxiv.org/abs/2404.16014
- Rajamanoharan et al., *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*, arXiv:2407.14435, 2024. https://arxiv.org/abs/2407.14435
- Cunningham et al., *Sparse Autoencoders Find Highly Interpretable Features in Language Models*, arXiv:2309.08600, 2023. https://arxiv.org/abs/2309.08600
- Chanin et al., *A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders*, arXiv:2409.14507, 2024. https://arxiv.org/abs/2409.14507
- Kantamneni et al., *Are Sparse Autoencoders Useful? A Case Study in Sparse Probing*, arXiv:2502.16681, 2025. https://arxiv.org/abs/2502.16681
- Wang et al., *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*, arXiv:2211.00593, 2022. https://arxiv.org/abs/2211.00593
- Meng et al., *Locating and Editing Factual Associations in GPT*, arXiv:2202.05262, 2022. https://arxiv.org/abs/2202.05262
- Marks et al., *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models*, arXiv:2403.19647, 2024. https://arxiv.org/abs/2403.19647
- Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models*, Transformer Circuits, 2025. https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Lindsey et al., *On the Biology of a Large Language Model*, Transformer Circuits, 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- Park, Choe and Veitch, *The Linear Representation Hypothesis and the Geometry of Large Language Models*, arXiv:2311.03658, 2023. https://arxiv.org/abs/2311.03658
- Turner et al., *Steering Language Models With Activation Engineering*, arXiv:2308.10248, 2023. https://arxiv.org/abs/2308.10248
- Panickssery et al., *Steering Llama 2 via Contrastive Activation Addition*, arXiv:2312.06681, 2023. https://arxiv.org/abs/2312.06681
- Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717, 2024. https://arxiv.org/abs/2406.11717
