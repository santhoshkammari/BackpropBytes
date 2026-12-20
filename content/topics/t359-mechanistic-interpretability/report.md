# 359 — Mechanistic interpretability

**Part:** 09 Large Language Models
**Status:** done
**Started:** 2026-12-20
**Method:** primary sources first (papers from Anthropic's Transformer Circuits thread, Redwood, and DeepMind), then the 2024 review for the map, then Nanda's glossary for precise definitions.

## What we are looking at

Mechanistic interpretability (MI) is the project of reverse-engineering a trained neural network into human-understandable mechanisms: which features it represents, which components compute what, and how those components compose into circuits that implement a behavior. The 2024 review defines it as reverse engineering "the computational mechanisms and representations learned by neural networks into human-understandable algorithms and concepts to provide a granular, causal understanding".

It differs from broader interpretability in two ways:

- **It looks inside**, not only at input-output behavior. Saliency maps and probes are adjacent; MI wants the actual algorithm.
- **It demands causal evidence.** An explanation is only accepted if ablating, patching or perturbing the claimed components changes the behavior in the predicted way. Correlation between attention and output is a hint, not a result.

The field's central problem is that the parts we can name (neurons, heads) do not line up with the concepts the model uses (features). A single neuron can respond to unrelated things; a single feature can be spread over many neurons. So MI runs in two directions at once:

- **Top-down:** take a behavior (IOI, induction, rhyme), trace which components causally matter, and describe the circuit.
- **Bottom-up:** find the features first (dictionary learning), then discover how they wire together.

The 2021 framework paper supplied the vocabulary, the 2022 superposition paper explained why neurons are a bad unit, the 2022-2023 circuit papers showed real algorithms in GPT-2 small, and the 2023-2025 sparse autoencoder and attribution-graph work pushed the same program onto frontier models.

## The object of study: components on a residual stream

The framework paper's move is to treat the transformer as a set of largely independent components all reading from and writing to one shared vector, the **residual stream**.

- The residual stream is the sum of the embedding and every previous layer's output. It does no processing itself.
- It is **linear and additive**, with no privileged basis. There is no reason for a concept to align with a single coordinate.
- Every layer reads a subspace (a linear projection) and writes its output back by addition. Virtual weights connect any two layers by multiplying their read and write matrices.
- Each attention head is an independent operation with two circuits:
  - **QK circuit** `W_Q W_Kᵀ`: where the head attends.
  - **OV circuit** `W_V W_O`: what it copies from the attended token to the output.
- Heads compose in three ways: **Q-composition**, **K-composition**, **V-composition**. Composition is how multi-layer algorithms are built.
- MLPs are key-value memories: rows of `W_in` are keys, columns of `W_out` are values; the nonlinearity is what gives MLP neurons a privileged basis.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One residual stream runs left to right from the token embedding to the unembedding. In each layer an attention block above the stream reads from it and writes back, and an MLP block below it reads and writes too. The blocks are independent adders; the stream carries the state between them.">
<defs><marker id="p359d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One stream, many independent readers and writers</text>
<text class="s m" x="155" y="132" text-anchor="middle">layer 1</text>
<text class="s m" x="325" y="132" text-anchor="middle">layer 2</text>
<rect class="bxa" x="18" y="110" width="54" height="40" rx="4"/>
<text class="s mono" x="45" y="134" text-anchor="middle">embed</text>
<rect class="bxa" x="408" y="110" width="54" height="40" rx="4"/>
<text class="s mono" x="435" y="134" text-anchor="middle">unembed</text>
<path class="ln" d="M72,130 H408"/>
<text class="s m" x="240" y="150" text-anchor="middle">residual stream (d_model)</text>
<rect class="bx" x="100" y="36" width="110" height="34" rx="4"/>
<text class="s mono" x="155" y="58" text-anchor="middle">attention heads</text>
<rect class="bx" x="100" y="180" width="110" height="34" rx="4"/>
<text class="s mono" x="155" y="202" text-anchor="middle">MLP</text>
<rect class="bx" x="270" y="36" width="110" height="34" rx="4"/>
<text class="s mono" x="325" y="58" text-anchor="middle">attention heads</text>
<rect class="bx" x="270" y="180" width="110" height="34" rx="4"/>
<text class="s mono" x="325" y="202" text-anchor="middle">MLP</text>
<path class="ln" d="M130,130 V70" marker-end="url(#p359d1a)"/>
<path class="ln" d="M180,70 V130" marker-end="url(#p359d1a)"/>
<path class="ln" d="M130,130 V180" marker-end="url(#p359d1a)"/>
<path class="ln" d="M180,180 V130" marker-end="url(#p359d1a)"/>
<path class="ln" d="M300,130 V70" marker-end="url(#p359d1a)"/>
<path class="ln" d="M350,70 V130" marker-end="url(#p359d1a)"/>
<path class="ln" d="M300,130 V180" marker-end="url(#p359d1a)"/>
<path class="ln" d="M350,180 V130" marker-end="url(#p359d1a)"/>
<text class="s m" x="240" y="238" text-anchor="middle">each block reads a subspace and adds its output back</text>
</svg>
<figcaption>Attention and MLP blocks are adders around one linear bus; composition between them creates circuits.</figcaption>
</figure>

This picture is why MI talks about **paths**. A logit can be decomposed into a direct path from the embedding plus paths that go through any sequence of heads and MLPs. The framework paper's "path expansion" is the accounting trick that makes circuit claims precise.

## Superposition: why neurons are not features

The representation hypothesis the field works with is:

- **Decomposability:** activations can be described by independently understandable features.
- **Linearity:** each feature is a direction, and the activation is a weighted sum of feature directions.

Under those assumptions a naive counting argument says a `d`-dimensional layer can hold `d` features. But a model can do better if features are **sparse**: at any token only a few features are active, so the model can pack many directions into the same space and tolerate some **interference** between them, with nonlinearities (ReLU) filtering the noise. This is **superposition**, and it is why a neuron can be polysemantic.

The toy model that demonstrated it: 5 features embedded in 2 dimensions, with varying sparsity and importance.

- With **dense** features, the model learns an orthogonal basis for the 2 most important features (roughly PCA); the rest are not represented.
- With **sparse** features, all 5 get directions, at the cost of interference.

The geometry is unexpectedly precise. Features organize into uniform polytopes, and each feature's "dimensionality" is its share of a dimension:

| Arrangement | Features per dimension |
|---|---|
| dedicated dimension | 1 |
| antipodal pair | 1/2 |
| triangle | 2/3 |
| tetrahedron | 3/4 |
| pentagon | 2/5 |
| square antiprism | 3/8 |

Which regime the model lands in is governed by a **phase change**, not a smooth trade-off. As sparsity or relative feature importance crosses a threshold, the optimal configuration discontinuously jumps between geometries (for example a pentagon collapsing into two digons). The paper confirms it is a first-order phase change both empirically and analytically in a simplified model. The phase diagram has sparsity on one axis and feature importance on the other.

Two consequences matter for everything after:

- "One neuron = one feature" is not a safe assumption, especially in wide MLPs and the residual stream.
- If features are sparse and linear, the problem of recovering them is **dictionary learning** (or compressed sensing): find an overcomplete basis in which each activation is sparse. That is exactly the step the sparse autoencoder papers take.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: in two dense dimensions only two features get orthogonal directions. Right: with sparse features five directions share the same two dimensions, arranged as a regular pentagon 72 degrees apart, so each direction interferes a little with the others. Bottom line lists features per dimension for a pair, triangle, tetrahedron and pentagon.">
<defs><marker id="p359d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Five features, two dimensions</text>
<circle class="gr" cx="120" cy="130" r="60"/>
<path class="gr" d="M60,130 H180"/>
<path class="gr" d="M120,70 V190"/>
<path class="la" d="M120,130 H180" marker-end="url(#p359d2a)"/>
<path class="la" d="M120,130 V70" marker-end="url(#p359d2a)"/>
<text class="s mono" x="186" y="134">f1</text>
<text class="s mono" x="124" y="64">f2</text>
<text class="s m" x="120" y="212" text-anchor="middle">dense: 2 features</text>
<text class="s m" x="120" y="232" text-anchor="middle">the other 3 are not learned</text>
<circle class="gr" cx="340" cy="130" r="70"/>
<path class="la" d="M340,130 L340,60" marker-end="url(#p359d2a)"/>
<path class="la" d="M340,130 L406.6,108.4" marker-end="url(#p359d2a)"/>
<path class="la" d="M340,130 L381.1,186.6" marker-end="url(#p359d2a)"/>
<path class="la" d="M340,130 L298.9,186.6" marker-end="url(#p359d2a)"/>
<path class="la" d="M340,130 L273.4,108.4" marker-end="url(#p359d2a)"/>
<text class="s mono" x="340" y="50" text-anchor="middle">f1</text>
<text class="s mono" x="414" y="112">f2</text>
<text class="s mono" x="388" y="200">f3</text>
<text class="s mono" x="292" y="200" text-anchor="end">f4</text>
<text class="s mono" x="266" y="112" text-anchor="end">f5</text>
<text class="s m" x="340" y="212" text-anchor="middle">sparse: all 5, 72° apart</text>
<text class="s m" x="340" y="232" text-anchor="middle">small interference, filtered by ReLU</text>
<text class="s mono m" x="20" y="262">features per dimension: pair ½ · triangle ⅔ · tetrahedron ¾ · pentagon ⅖</text>
</svg>
<figcaption>Left: dense features compete for dimensions. Right: sparse features share them, arranged as a pentagon.</figcaption>
</figure>

## Sparse autoencoders: dictionary learning on activations

If activations are sparse linear combinations of features, then a sparse autoencoder (SAE) can recover an approximate feature dictionary:

- **Encoder:** `f = ReLU(W_enc x + b_enc)`, a wide layer (expansion factor = `n_features / d_model`).
- **Decoder:** `x̂ = W_dec f + b_dec`, reconstructing the activation.
- **Loss:** `‖x − x̂‖² + λ‖f‖₁`. The L1 penalty is a convex relaxation of the L0 count, pushing most features to exactly zero.

Each decoder column is a feature direction; each encoder row detects it. An activation is "explained" by a short list of active features.

### Towards Monosemanticity (2023)

- Model: a one-layer transformer with a 512-neuron MLP.
- SAEs trained on MLP activations from **8 billion** data points, expansion 1x (512 features) to 256x (**131,072 features**).
- The detailed analysis focuses on run **A/1: 4,096 features**.
- Of those, **168 are dead** (active on none of 100 million examples) and 292 are ultra-low density.
- A/1 recovers **79%** of the log-likelihood loss reduction provided by the MLP layer: the extra loss from substituting the SAE reconstruction is 21% of what zero-ablating the MLP would cost.
- Features are **universal** across seeds and models, and bigger dictionaries **split** features into finer ones (feature splitting). Interpretations are validated causally by ablation and by clamping (steering).

This is the proof of concept: 512 neurons really do carry tens of thousands of features, and a dictionary can pull them apart.

### Scaling Monosemanticity (2024)

- Model: **Claude 3.0 Sonnet**, a production model.
- Three SAEs: **1,048,576 / 4,194,304 / 33,554,432** features, L1 coefficient 5.
- Fewer than **300** features active per token on average; reconstruction explained at least **65%** of activation variance.
- Dead features: roughly **2% / 35% / 65%** for 1M / 4M / 34M. The largest run wastes most of its dictionary, a real limitation.
- Features are abstract: multilingual (same concept across languages), multimodal (text and images), concrete and abstract versions of the same idea (a code bug and a discussion of bugs). Examples include famous people, countries, code type signatures, and a Golden Gate Bridge feature that, when clamped, makes the model identify as the bridge.

The arc is the same method at a different scale; what changes is that the features become semantically deep rather than token-level.

### Variants and limits

- **JumpReLU SAEs** (2024) replace the L1 proxy with an L0-like gate, improving reconstruction at a given sparsity; **TopK** and **gated** SAEs are the other common designs.
- **Gemma Scope** (2024) released open SAEs for every layer of Gemma 2, making the method reproducible outside a lab.
- Known problems: dead features, feature splitting (the dictionary depends on its size), feature absorption (a specific feature gets folded into a broader one), imperfect reconstruction, and no gold-standard metric. The SAE dictionary is a hypothesis about features, not ground truth.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A sparse autoencoder. A 512-dimensional activation enters an encoder that maps it to 4096 features. The feature vector has only a few nonzero entries because of the L1 penalty, shown as a row of squares with three highlighted. A decoder maps the features back to a 512-dimensional reconstruction. The loss combines reconstruction error and the L1 penalty.">
<defs><marker id="p359d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Sparse autoencoder: widen, then sparsify</text>
<rect class="bxa" x="140" y="36" width="200" height="30" rx="4"/>
<text class="s mono" x="240" y="56" text-anchor="middle">x (512) MLP activation</text>
<path class="ln" d="M240,66 V84" marker-end="url(#p359d3a)"/>
<rect class="bx" x="120" y="86" width="240" height="30" rx="4"/>
<text class="s mono" x="240" y="106" text-anchor="middle">W_enc: 512 → 4096</text>
<path class="ln" d="M240,116 V134" marker-end="url(#p359d3a)"/>
<rect class="bx" x="112" y="140" width="14" height="20"/>
<rect class="bx" x="128" y="140" width="14" height="20"/>
<rect class="fo" x="144" y="140" width="14" height="20"/>
<rect class="bx" x="160" y="140" width="14" height="20"/>
<rect class="bx" x="176" y="140" width="14" height="20"/>
<rect class="bx" x="192" y="140" width="14" height="20"/>
<rect class="bx" x="208" y="140" width="14" height="20"/>
<rect class="fo" x="224" y="140" width="14" height="20"/>
<rect class="bx" x="240" y="140" width="14" height="20"/>
<rect class="bx" x="256" y="140" width="14" height="20"/>
<rect class="bx" x="272" y="140" width="14" height="20"/>
<rect class="bx" x="288" y="140" width="14" height="20"/>
<rect class="fo" x="304" y="140" width="14" height="20"/>
<rect class="bx" x="320" y="140" width="14" height="20"/>
<rect class="bx" x="336" y="140" width="14" height="20"/>
<rect class="bx" x="352" y="140" width="14" height="20"/>
<text class="s mono m" x="240" y="180" text-anchor="middle">f (4096), mostly zero</text>
<path class="lw" d="M368,150 H392" marker-end="url(#p359d3a)"/>
<text class="s wa" x="396" y="154">L1</text>
<path class="ln" d="M240,190 V206" marker-end="url(#p359d3a)"/>
<rect class="bx" x="120" y="208" width="240" height="30" rx="4"/>
<text class="s mono" x="240" y="228" text-anchor="middle">W_dec: 4096 → 512</text>
<path class="ln" d="M240,238 V254" marker-end="url(#p359d3a)"/>
<rect class="bxo" x="140" y="256" width="200" height="30" rx="4"/>
<text class="s mono" x="240" y="276" text-anchor="middle">x̂ (512)</text>
<text class="s mono m" x="240" y="300" text-anchor="middle">loss = ‖x − x̂‖² + λ‖f‖₁</text>
</svg>
<figcaption>The L1 penalty keeps most features at zero; the decoder turns the few active ones back into the activation.</figcaption>
</figure>

## Circuits: three case studies

A **circuit** is a subgraph of the computational graph that implements an algorithm. The three canonical examples each teach a different lesson.

### Induction heads: a circuit that explains in-context learning

The behavior: given `[A][B] … [A]`, predict `[B]`. This is literal pattern completion, and it is the engine behind a lot of in-context learning.

The mechanism is two heads in two layers:

1. A **previous-token head** at position `B` attends to `A` and copies `A` into `B`'s residual stream.
2. An **induction head** at the second `A` uses K-composition: its key at position `B` contains `A`, so when the query is `A`, it attends back to `B`. Its OV circuit then copies `B` to the output.

The evidence (34 transformers over training, more than 50,000 head ablations, six complementary arguments):

- **Co-occurrence:** a phase change early in training, visible as a bump in the loss, during which induction heads form and the in-context learning score jumps (loss at token 500 minus loss at token 50).
- **Co-perturbation:** change the architecture so the bump moves, and the formation of induction heads and the rise in in-context learning move with it.
- **Ablation:** knock out induction heads at test time and in-context learning drops.
- **Generality:** the same heads handle fuzzy and abstract matches (translation, for example), not only literal copies.
- **Mechanistic plausibility:** in 2-layer attention-only models the mechanism can be proved exactly from the weights.
- **Continuity:** the same behaviors interpolate smoothly from small to large models.

The important epistemic point: this is a *circumstantial* case built from converging evidence, not a proof in a large model. The paper says so explicitly, and it established the norm of reporting indirect evidence honestly.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Token sequence A, B, ..., A, then a prediction. A previous-token head copies A from the first position into the position after it, where B sits. An induction head at the second A matches that stored A and attends back to B, then writes B as the next-token prediction.">
<defs><marker id="p359d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p359d4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Induction head: [A][B] … [A] → [B]</text>
<rect class="bx" x="40" y="76" width="48" height="32"/>
<text class="mono" x="64" y="97" text-anchor="middle">A</text>
<rect class="bx" x="104" y="76" width="48" height="32"/>
<text class="mono" x="128" y="97" text-anchor="middle">B</text>
<text class="m" x="168" y="97" text-anchor="middle">…</text>
<rect class="bx" x="200" y="76" width="48" height="32"/>
<text class="mono" x="224" y="97" text-anchor="middle">A</text>
<rect class="bxo" x="280" y="76" width="56" height="32"/>
<text class="mono" x="308" y="97" text-anchor="middle">B</text>
<path class="la" d="M224,76 C224,44 128,44 128,76" marker-end="url(#p359d4a)"/>
<text class="s ac" x="176" y="38" text-anchor="middle">induction head attends</text>
<path class="la" d="M64,108 C64,140 128,140 128,108" marker-end="url(#p359d4a)"/>
<text class="s ac" x="96" y="156" text-anchor="middle">prev-token head</text>
<path class="ln" d="M248,92 H280" marker-end="url(#p359d4b)"/>
<text class="s m" x="176" y="190" text-anchor="middle">prev-token head writes A into B's position</text>
<text class="s m" x="176" y="210" text-anchor="middle">induction head queries with the current A,</text>
<text class="s m" x="176" y="230" text-anchor="middle">matches the stored A, copies B</text>
</svg>
<figcaption>Two heads compose: one stores "this token followed A", the other matches the next A and copies the stored completion.</figcaption>
</figure>

### Indirect object identification: a circuit for a real task

The task: "When Mary and John went to the store, John gave a drink to" → predict **Mary**, the indirect object (IO), not John, the subject (S).

The 2022 paper found a circuit of **26 attention heads in 7 classes**, which is **1.1%** of all (head, token position) pairs. The classes:

- **Duplicate token heads:** at the second John, attend to the first John and signal that the token is duplicated.
- **Induction heads + previous-token heads:** the same mechanism as above, giving another pointer to the earlier John.
- **S-inhibition heads:** at the END position, attend to the second John and write a token signal and a position signal into the **queries** of the name-mover heads, suppressing attention to both John occurrences.
- **Name mover heads:** at END, attend to the remaining name (Mary, average attention 0.59) and copy it to the logits. Copy score above 95% versus under 20% for an average head.
- **Negative name mover heads:** copy in the opposite direction, lowering the confidence of the attended name.
- **Backup name mover heads:** eight heads that do not normally do the job but take over when the main name movers are ablated (self-repair).

The validation is what makes it a template for later work. Three criteria:

- **Faithfulness:** the circuit achieves **87%** of the full model's logit difference (3.56 total, gap 0.46).
- **Completeness:** knock out subsets of the circuit and compare the model's remaining performance with the circuit's. Random and class-based subsets looked complete; greedily optimized subsets reached an incompleteness of 3.09 (87% of the logit difference), so the circuit is *not* fully complete.
- **Minimality:** every node contributes at least 1% of the logit difference when appropriately knocked out, but some heads are individually small.

The honest summary of the paper: the explanation is a large, real step, and it still has gaps. Backup heads, negative heads and self-repair all mean that ablation-based importance is not the whole story.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="IOI circuit flow. Mary is S1, John is S2, and END is the last token. Duplicate and induction heads detect that John repeats and pass S2 information to the S-inhibition heads, which also read from END. The S-inhibition heads block S1 and S2 in the queries of the name mover heads, so the name movers copy Mary and raise her logit. Negative name mover heads lower John's logit.">
<defs><marker id="p359d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p359d5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">IOI: Mary and John … John … to</text>
<rect class="bx" x="20" y="44" width="90" height="32"/>
<text class="s mono" x="65" y="64" text-anchor="middle">S1 Mary</text>
<rect class="bx" x="20" y="112" width="90" height="32"/>
<text class="s mono" x="65" y="132" text-anchor="middle">S2 John</text>
<rect class="bx" x="20" y="180" width="90" height="32"/>
<text class="s mono" x="65" y="200" text-anchor="middle">END</text>
<rect class="bx" x="150" y="112" width="130" height="36"/>
<text class="s" x="215" y="134" text-anchor="middle">duplicate + induction</text>
<rect class="bx" x="150" y="188" width="130" height="36"/>
<text class="s" x="215" y="210" text-anchor="middle">S-inhibition</text>
<rect class="bxa" x="320" y="96" width="140" height="36"/>
<text class="s" x="390" y="118" text-anchor="middle">name movers</text>
<rect class="bxw" x="320" y="220" width="140" height="36"/>
<text class="s" x="390" y="242" text-anchor="middle">negative movers</text>
<path class="ln" d="M110,128 H150" marker-end="url(#p359d5a)"/>
<path class="ln" d="M215,148 V188" marker-end="url(#p359d5a)"/>
<path class="ln" d="M110,196 H150" marker-end="url(#p359d5a)"/>
<path class="la" d="M280,206 C305,206 300,132 320,120" marker-end="url(#p359d5a)"/>
<text class="s ac" x="310" y="177" text-anchor="middle">block S1/S2</text>
<text class="s ok" x="390" y="86" text-anchor="middle">Mary ↑</text>
<path class="lo" d="M390,96 V90"/>
<text class="s wa" x="390" y="276" text-anchor="middle">John ↓</text>
<path class="lw" d="M390,256 V266" marker-end="url(#p359d5b)"/>
</svg>
<figcaption>Duplicate and induction heads tell S-inhibition where the repeated name is; name movers then copy the remaining candidate.</figcaption>
</figure>

### Copy suppression: what a negative head is for

L10H7 in GPT-2 small is a "negative" head. The 2023 paper shows its main role across the whole training distribution:

1. **Prior copying:** earlier components predict a token that already appeared in context (e.g. "All's fair in love and" → " love").
2. **Attention:** the head detects that predicted token and attends to its earlier occurrence.
3. **Suppression:** it writes to the output to *decrease* the logit of that token.

Why this helps: it stops the model from blindly repeating a token just because it appeared before, and it improves calibration. The evidence is weights-based:

- **OV circuit:** for **84.70%** of the vocabulary the diagonal (the token suppressing itself) is among the top 10 most negative entries in its column; 98.86% are in the bottom 5%. On real prompts, 78.24% of strongly attended (source, destination) pairs had the source among the 10 most suppressed tokens.
- **QK circuit:** the diagonal is the largest entry in its row for **95.72%** of the vocabulary, meaning the head attends exactly to the token currently being predicted, not merely to a similar token.
- **CSPA ablation** (keep only the copy-suppression parts): preserves **76.9%** of the head's effect on the loss/KL divergence.

Copy suppression also explains **39%** of self-repair in a narrow IOI setting: if the overconfident copier is ablated, there is nothing to suppress, and downstream heads compensate.

The lesson from all three circuits: a behavior is usually implemented by several interacting components, some of which do negative or backup work. An interpretability method that only looks for positive contributors will produce an unfaithful explanation.

## From circuits to attribution graphs (2025)

Hand-tracing circuits in a frontier model does not scale. The 2025 "circuit tracing" work replaces the MLPs with **cross-layer transcoders (CLTs)**:

- A CLT is a set of sparse features. Each feature reads the residual stream at one layer and writes to the MLP outputs of all *later* layers, so one feature can have effects across depth.
- Swapping CLTs in for the MLPs gives a **replacement model** that approximates the original. On the largest 18-layer CLT, its next-token completion matches the original model on **50%** of a diverse prompt set. That is a big approximation, and it is why the method needs error correction.
- For a given prompt, a **local replacement model** adds error-correction terms so that its activations and logits exactly match the original model. The remaining approximation is that the *mechanisms* may differ.
- The **attribution graph** of that prompt has four node types: feature nodes, embedding nodes, error nodes, and logit nodes. Edges are linear effects, and the graph is pruned to the subgraph that actually contributes to the output token.
- CLT scale: 300K to 10M features for the 18-layer model, 300K to 30M for Claude 3.5 Haiku.
- Validation is by perturbation: push a feature's direction and check that the downstream changes match the graph.

The companion biology paper is the payoff. On Claude 3.5 Haiku it reports, among other things:

- Two-hop reasoning in the head: "the capital of the state containing Dallas" passes through a Texas representation before Austin.
- Planning in poetry: before writing a line, the model often picks a rhyming word for the end and shapes the line to fit it (found in about half the poems they inspected).
- Hallucination: a circuit that checks whether an entity is familiar can misfire, making the model answer confidently about an entity it does not know.
- Chain-of-thought faithfulness: graphs can distinguish genuine reasoning from backward justification, where the model decides an answer and then writes plausible steps.

These are case studies, not a complete model of the model. But they are the first demonstration that the same circuit vocabulary (features, paths, negative and backup effects) works on a frontier production model.

## What is solid, what is open

Solid:

- Features are directions, not neurons. Superposition is real and has geometric structure.
- Attention heads have separable QK and OV circuits; composition builds multi-layer algorithms.
- Induction heads are a real mechanism, causally tied to in-context learning in small models and strongly correlated with its training-time emergence.
- IOI is a real circuit with validated positive components, and it also has backup and negative components.
- SAEs can extract interpretable, causally effective features from both small and production models.
- Nothing about an explanation is trustworthy without causal validation.

Open:

- **Is the SAE dictionary the right dictionary?** Feature splitting, absorption, dead features and imperfect reconstruction mean the answer depends on the dictionary size and penalty. There is no accepted ground truth.
- **Do circuits generalize?** A circuit found on one prompt distribution may not be the mechanism on another. IOI's own completeness test found gaps.
- **Is the replacement model faithful?** Attribution graphs inherit the CLT's approximation; matching 50% of completions is useful but not a guarantee.
- **Scale.** A frontier model has trillions of parameters and millions of features; graph exploration is still partly manual.
- **Safety payoff.** Interpretability can audit and monitor, but it is not yet a proof that a model is safe. The field's honest position is that it gives evidence, not certainty.
- **Evaluation.** Automated interpretation and circuit benchmarks are still weak compared with the claims people want to make.

## Recall

1. Why can a model store more features than it has dimensions?
2. What are the two circuits inside one attention head, and what does each compute?
3. What two heads make an induction head, and how do they compose?
4. What does an SAE reconstruct, and what does the L1 penalty do?
5. In IOI, what do the S-inhibition heads do, and to which part of the name-mover heads do they write?
6. Why is a "negative head" useful?

<details><summary>Answers</summary>

1. Superposition: features are sparse, so many directions can share a space if the model tolerates small interference and filters it with a nonlinearity.
2. The QK circuit (`W_Q W_Kᵀ`) decides where the head attends; the OV circuit (`W_V W_O`) decides what it copies to the output.
3. A previous-token head copies the previous token into the next position; an induction head queries with the current token, matches that stored token by K-composition, attends back, and copies the following token.
4. It reconstructs a model activation from a wide, sparse feature layer; the L1 penalty keeps most feature activations at zero so that only a few explain each input.
5. They read the repeated name at S2 and write a token-plus-position signal into the name-mover heads' queries, suppressing attention to S1 and S2.
6. It lowers the logit of a token the model was about to repeat from context, which avoids naive copying and improves calibration.

</details>

## Sources

Primary papers:

- Elhage et al., *A Mathematical Framework for Transformer Circuits*, Transformer Circuits Thread, 2021. https://transformer-circuits.pub/2021/framework/index.html
- Elhage et al., *Toy Models of Superposition*, 2022. https://transformer-circuits.pub/2022/toy_model/index.html ; arXiv:2209.10652
- Olsson et al., *In-context Learning and Induction Heads*, 2022. https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html ; arXiv:2209.11895
- Wang, Variengien, Conmy, Shlegeris, Steinhardt, *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*, 2022. https://arxiv.org/abs/2211.00593
- McDougall, Conmy, Rushing, McGrath, Nanda, *Copy Suppression: Comprehensively Understanding an Attention Head*, 2023. https://arxiv.org/abs/2310.04625
- Bricken et al., *Towards Monosemanticity: Decomposing Language Models With Dictionary Learning*, Transformer Circuits Thread, 2023. https://transformer-circuits.pub/2023/monosemantic-features/index.html
- Templeton et al., *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*, Transformer Circuits Thread, 2024. https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- Rajamanoharan et al., *Jumping Ahead: Improving Reconstruction Fidelity with JumpReLU Sparse Autoencoders*, 2024. https://arxiv.org/abs/2407.14435
- Lieberum et al., *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2*, 2024. https://arxiv.org/abs/2408.05147
- Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models*, Transformer Circuits Thread, 2025. https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Lindsey et al., *On the Biology of a Large Language Model*, Transformer Circuits Thread, 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html

Reviews and explainers:

- Bereska & Gavves, *Mechanistic Interpretability for AI Safety — A Review*, 2024. https://arxiv.org/abs/2404.14082
- Nanda, *A Comprehensive Mechanistic Interpretability Explainer & Glossary*. https://www.neelnanda.io/mechanistic-interpretability/glossary
