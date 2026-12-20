# 224 — The attention lineage: Bahdanau → Luong → self-attention

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Attention is one mechanism reused three ways. Bahdanau, Cho and Bengio (2014, ICLR 2015) let a decoder look at every encoder state instead of one fixed vector, scoring each state with a small neural network. Luong, Pham and Manning (2015, EMNLP) kept the same recipe but replaced the network with a dot product, moved the attention step after the decoder RNN, and added local attention and input feeding. Vaswani et al. (2017) then asked what happens when the query, keys and values all come from the same sequence: self-attention. The scoring rule survives every move: compare a query with keys, softmax the scores into weights, blend the values with those weights.

The single fact: **attention is score → softmax → weighted sum over values; the lineage only changes where Q, K and V come from and how the score is computed.**

## The bottleneck attention was built to fix

Seq2seq arrived in 2014 with two independent papers: Sutskever, Vinyals and Le's LSTM encoder-decoder (arXiv:1409.3215) and Cho et al.'s RNN Encoder–Decoder (arXiv:1406.1078). The encoder reads the source sentence and returns one final hidden state; the decoder starts from that vector and generates the target one token at a time. The vector is the entire message between the two networks.

That design has a structural flaw, not a data flaw. The context vector has a fixed size (256, 512 or 1024 numbers) whether the input is three words or two hundred. Bahdanau's paper names the consequence: "a neural network needs to be able to compress all the necessary information of a source sentence into a fixed-length vector. This may make it difficult for the neural network to cope with long sentences." Cho et al. had already shown encoder-decoder BLEU deteriorating as input length grew. The decoder also has no way to re-read the source: once the vector is consumed, the input is gone.

The fix is to keep the encoder's per-position states and let the decoder search them at every step. Attention is that search, made differentiable.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Top row: four input tokens go through an encoder into one context vector, then a decoder. Bottom row: the encoder keeps one state per token, and a decoder state queries all of them through an attention block that produces a fresh context vector at every step.">
<defs><marker id="r224d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r224d1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Fixed vector: one summary for the whole input</text>
<rect class="bx" x="20" y="36" width="40" height="26" rx="4"/><text class="s" x="40" y="53" text-anchor="middle">x₁</text>
<rect class="bx" x="66" y="36" width="40" height="26" rx="4"/><text class="s" x="86" y="53" text-anchor="middle">x₂</text>
<rect class="bx" x="112" y="36" width="40" height="26" rx="4"/><text class="s" x="132" y="53" text-anchor="middle">x₃</text>
<rect class="bx" x="158" y="36" width="40" height="26" rx="4"/><text class="s" x="178" y="53" text-anchor="middle">x₄</text>
<path class="ln" d="M198,49 H218" marker-end="url(#r224d1a)"/>
<rect class="bxa" x="220" y="36" width="70" height="26" rx="4"/><text class="s" x="255" y="53" text-anchor="middle">encoder</text>
<path class="ln" d="M290,49 H310" marker-end="url(#r224d1a)"/>
<rect class="bxw" x="312" y="36" width="54" height="26" rx="4"/><text class="s" x="339" y="53" text-anchor="middle">c</text>
<path class="ln" d="M366,49 H386" marker-end="url(#r224d1a)"/>
<rect class="bx" x="388" y="36" width="72" height="26" rx="4"/><text class="s" x="424" y="53" text-anchor="middle">decoder</text>
<text class="s wa" x="339" y="80" text-anchor="middle">same size for 4 or 400 tokens</text>
<line class="gr" x1="20" y1="96" x2="460" y2="96"/>
<text class="h" x="20" y="120">Attention: the decoder looks at every encoder state</text>
<rect class="bx" x="20" y="136" width="44" height="26" rx="4"/><text class="s" x="42" y="153" text-anchor="middle">h₁</text>
<rect class="bx" x="70" y="136" width="44" height="26" rx="4"/><text class="s" x="92" y="153" text-anchor="middle">h₂</text>
<rect class="bx" x="120" y="136" width="44" height="26" rx="4"/><text class="s" x="142" y="153" text-anchor="middle">h₃</text>
<rect class="bx" x="170" y="136" width="44" height="26" rx="4"/><text class="s" x="192" y="153" text-anchor="middle">h₄</text>
<text class="s m" x="20" y="180">one state per input token</text>
<rect class="bxa" x="240" y="136" width="80" height="26" rx="4"/><text class="s" x="280" y="153" text-anchor="middle">attention</text>
<path class="la" d="M214,149 H238" marker-end="url(#r224d1b)"/>
<path class="la" d="M320,149 H338" marker-end="url(#r224d1b)"/>
<rect class="bxa" x="340" y="136" width="50" height="26" rx="4"/><text class="s" x="365" y="153" text-anchor="middle">cₜ</text>
<path class="ln" d="M390,149 H404" marker-end="url(#r224d1a)"/>
<rect class="bx" x="406" y="136" width="54" height="26" rx="4"/><text class="s" x="433" y="153" text-anchor="middle">decoder</text>
<rect class="bxa" x="240" y="196" width="80" height="26" rx="4"/><text class="s" x="280" y="213" text-anchor="middle">sₜ₋₁</text>
<path class="la" d="M280,196 V164" marker-end="url(#r224d1b)"/>
<text class="s ac" x="368" y="196" text-anchor="middle">new cₜ every step</text>
<text class="s m" x="20" y="240">query = decoder state; keys and values = encoder states</text>
</svg>
<figcaption>Top: everything is compressed into one context vector. Bottom: every encoder state stays available, and attention builds a fresh context vector for each decoder step.</figcaption>
</figure>

## Letting the Decoder Peek: Bahdanau Attention

Bahdanau's model, called RNNsearch, changes three things in the encoder-decoder.

First, the encoder is bidirectional. A forward RNN reads left to right and a backward RNN reads right to left; the annotation for position j is the concatenation `hⱼ = [h→ⱼ; h←ⱼ]`. Each annotation therefore summarizes the word itself plus everything on both sides of it. The paper uses 1000 gated hidden units per direction.

Second, the decoder gets a different context vector for every output word. Instead of `p(yᵢ | y₁…yᵢ₋₁, c)` the model defines `p(yᵢ | y₁…yᵢ₋₁, x) = g(yᵢ₋₁, sᵢ, cᵢ)`, and the decoder state is `sᵢ = f(sᵢ₋₁, yᵢ₋₁, cᵢ)`. The vector `cᵢ` is recomputed at step i from the whole set of annotations:

```text
eᵢⱼ = a(sᵢ₋₁, hⱼ)                       score
αᵢⱼ = exp(eᵢⱼ) / Σₖ exp(eᵢₖ)            softmax
cᵢ  = Σⱼ αᵢⱼ hⱼ                          weighted sum
```

Third, the alignment model `a` is a small feed-forward network trained jointly with everything else. Crucially, the alignment is not a latent variable: the weights are computed directly, so the translation loss backpropagates through `α` into the alignment model. Bahdanau calls this a soft alignment and interprets `cᵢ` as the expected annotation under the distribution `αᵢⱼ` over alignments.

The ordering matters. Attention runs *before* the decoder RNN step and sees `sᵢ₋₁`, the previous state. Its context vector is then fed into the RNN together with the previous output token, so attention shapes the new state rather than reading it.

The gain was large and, importantly, grew with sentence length. On WMT'14 English→French, RNNsearch-50 scored 26.75 BLEU against 17.82 for the plain RNNencdec-50 (34.16 vs 26.71 when unknown words were excluded), and RNNsearch-30 even beat RNNencdec-50. By 50 words the baseline was collapsing while RNNsearch-50 had flattened out. Bahdanau's conclusion: the model "does not attempt to encode a whole input sentence into a single fixed-length vector. Instead, it encodes the input sentence into a sequence of vectors and chooses a subset of these vectors adaptively while decoding."

## Additive attention

The scoring network is the detail that gives Bahdanau attention its modern name. In the appendix the alignment model is written as

```text
a(sᵢ₋₁, hⱼ) = vₐᵀ tanh(Wₐ sᵢ₋₁ + Uₐ hⱼ)
```

The decoder state is projected by `Wₐ`, each encoder annotation by `Uₐ`, the two are added, `tanh` squashes the sum, and `vₐ` collapses the attention-sized vector to one scalar per source position. It is called **additive attention** because the two sides meet by addition, in contrast with the multiplicative dot product Luong later used. Vaswani's paper uses exactly this name: "additive attention computes the compatibility function using a feed-forward network with a single hidden layer."

Shapes make the broadcast clear. With a decoder state of size H, encoder annotations of size 2H (bidirectional), and an attention width A:

```text
sᵢ₋₁ (B, H)     → Wₐ → (B, 1, A)
hⱼ   (B, T, 2H) → Uₐ → (B, T, A)
add + tanh           → (B, T, A)     the 1 broadcasts over T
vₐᵀ                  → (B, T)        one score per source word
softmax              → (B, T)        α, rows sum to 1
Σⱼ αⱼ hⱼ             → (B, 2H)       cᵢ
```

The cost is the reason Luong exists. The model needs an alignment score for every source-target pair: Tₓ × T_y evaluations per sentence, each a forward pass through a small MLP. Bahdanau notes this limitation himself, saying it "may limit the applicability of the proposed scheme to other tasks."

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Additive scoring flow. Decoder state s t-1 goes through W a to shape batch, 1, A. Encoder states h j go through U a to shape batch, T, A. They are added with broadcasting, passed through tanh and v a to one score per position, then softmax to weights, which blend the encoder states into the context.">
<defs><marker id="r224d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r224d2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Additive score: project, combine, squash</text>
<rect class="bxa" x="20" y="38" width="150" height="30" rx="5"/><text class="s" x="95" y="57" text-anchor="middle">sₜ₋₁ (B, H)</text>
<path class="la" d="M95,68 V86" marker-end="url(#r224d2b)"/>
<rect class="bxa" x="20" y="88" width="150" height="30" rx="5"/><text class="s" x="95" y="107" text-anchor="middle">Wₐ s → (B, 1, A)</text>
<rect class="bx" x="310" y="38" width="150" height="30" rx="5"/><text class="s" x="385" y="57" text-anchor="middle">hⱼ (B, T, 2H)</text>
<path class="ln" d="M385,68 V86" marker-end="url(#r224d2a)"/>
<rect class="bx" x="310" y="88" width="150" height="30" rx="5"/><text class="s" x="385" y="107" text-anchor="middle">Uₐ h → (B, T, A)</text>
<path class="la" d="M170,103 H240 V124" marker-end="url(#r224d2b)"/>
<path class="ln" d="M310,103 H240 V124"/>
<circle class="bxa" cx="240" cy="140" r="14"/><text x="240" y="145" text-anchor="middle">+</text>
<text class="s m" x="258" y="132">broadcast over T</text>
<path class="la" d="M240,154 V170" marker-end="url(#r224d2b)"/>
<rect class="bxa" x="170" y="172" width="140" height="30" rx="5"/><text class="s" x="240" y="191" text-anchor="middle">tanh → (B, T, A)</text>
<path class="la" d="M240,202 V218" marker-end="url(#r224d2b)"/>
<rect class="bxa" x="170" y="220" width="140" height="30" rx="5"/><text class="s" x="240" y="239" text-anchor="middle">vₐᵀ → (B, T)</text>
<path class="la" d="M240,250 V266" marker-end="url(#r224d2b)"/>
<rect class="bxa" x="170" y="268" width="140" height="30" rx="5"/><text class="s" x="240" y="287" text-anchor="middle">softmax → α (B, T)</text>
<text class="s m" x="20" y="312">then cₜ = Σⱼ αⱼ hⱼ, a weighted sum of the same encoder states</text>
</svg>
<figcaption>Both sides are projected into the same attention space, added with broadcasting, squashed by tanh, and scored by one learned vector.</figcaption>
</figure>

## A Faster Way to Score: Luong Attention

Luong, Pham and Manning asked whether the scoring network is necessary. Their paper, "Effective Approaches to Attention-based Neural Machine Translation" (arXiv:1508.04025, EMNLP 2015), keeps Bahdanau's three-step recipe and varies the score.

Three content-based scores were compared:

```text
dot      score(hₜ, h̄ₛ) = hₜᵀ h̄ₛ
general  score(hₜ, h̄ₛ) = hₜᵀ Wₐ h̄ₛ
concat   score(hₜ, h̄ₛ) = vₐᵀ tanh(Wₐ [hₜ; h̄ₛ])
```

The **dot** variant has no extra parameters and reduces to a matrix multiply, but it only works when encoder and decoder hidden sizes match. **General** adds one weight matrix, so the sizes may differ. **Concat** is Bahdanau's network rewritten with concatenation, and Luong's experiments found it the weakest of the three. There is also a **location** variant that ignores content entirely: `aₜ = softmax(Wₐ hₜ)`, weights from the target position alone.

The second change is ordering. Luong's decoder runs the RNN first, gets `hₜ`, then attends:

```text
Luong:    hₜ₋₁ → RNN → hₜ → attend → cₜ → h̃ₜ → predict
Bahdanau: hₜ₋₁ → attend → cₜ → RNN → hₜ → predict
```

Luong's paper states the difference explicitly: "at any time t, [Bahdanau] build from the previous hidden state hₜ₋₁ → aₜ → cₜ → hₜ ... On the other hand, our computation path is simpler; we go from hₜ → aₜ → cₜ → h̃ₜ then make a prediction." The context and the state are then combined into an attentional vector `h̃ₜ = tanh(W_c [cₜ; hₜ])`, and the output distribution is `softmax(W_s h̃ₜ)`.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Two rows of boxes. Bahdanau: s t-1, attend, context c t, RNN, s t, predict. Luong: s t-1, RNN, s t, attend, context c t, predict.">
<defs><marker id="r224d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Bahdanau: attend, then run the RNN</text>
<rect class="bx" x="20" y="34" width="62" height="32" rx="5"/><text class="s" x="51" y="55" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M82,50 H96" marker-end="url(#r224d3a)"/>
<rect class="bxa" x="98" y="34" width="62" height="32" rx="5"/><text class="s" x="129" y="55" text-anchor="middle">attend</text>
<path class="ln" d="M160,50 H174" marker-end="url(#r224d3a)"/>
<rect class="bxa" x="176" y="34" width="62" height="32" rx="5"/><text class="s" x="207" y="55" text-anchor="middle">cₜ</text>
<path class="ln" d="M238,50 H252" marker-end="url(#r224d3a)"/>
<rect class="bx" x="254" y="34" width="62" height="32" rx="5"/><text class="s" x="285" y="55" text-anchor="middle">RNN</text>
<path class="ln" d="M316,50 H330" marker-end="url(#r224d3a)"/>
<rect class="bx" x="332" y="34" width="62" height="32" rx="5"/><text class="s" x="363" y="55" text-anchor="middle">sₜ</text>
<path class="ln" d="M394,50 H408" marker-end="url(#r224d3a)"/>
<rect class="bxo" x="410" y="34" width="62" height="32" rx="5"/><text class="s" x="441" y="55" text-anchor="middle">predict</text>
<text class="s m" x="20" y="88">the score sees the old state sₜ₋₁</text>
<line class="gr" x1="20" y1="106" x2="460" y2="106"/>
<text class="h" x="20" y="130">Luong: run the RNN, then attend</text>
<rect class="bx" x="20" y="142" width="62" height="32" rx="5"/><text class="s" x="51" y="163" text-anchor="middle">sₜ₋₁</text>
<path class="ln" d="M82,158 H96" marker-end="url(#r224d3a)"/>
<rect class="bx" x="98" y="142" width="62" height="32" rx="5"/><text class="s" x="129" y="163" text-anchor="middle">RNN</text>
<path class="ln" d="M160,158 H174" marker-end="url(#r224d3a)"/>
<rect class="bx" x="176" y="142" width="62" height="32" rx="5"/><text class="s" x="207" y="163" text-anchor="middle">sₜ</text>
<path class="ln" d="M238,158 H252" marker-end="url(#r224d3a)"/>
<rect class="bxa" x="254" y="142" width="62" height="32" rx="5"/><text class="s" x="285" y="163" text-anchor="middle">attend</text>
<path class="ln" d="M316,158 H330" marker-end="url(#r224d3a)"/>
<rect class="bxa" x="332" y="142" width="62" height="32" rx="5"/><text class="s" x="363" y="163" text-anchor="middle">cₜ</text>
<path class="ln" d="M394,158 H408" marker-end="url(#r224d3a)"/>
<rect class="bxo" x="410" y="142" width="62" height="32" rx="5"/><text class="s" x="441" y="163" text-anchor="middle">predict</text>
<text class="s m" x="20" y="196">the score sees the fresh state sₜ</text>
</svg>
<figcaption>Same four ingredients in a different order: Bahdanau attends before the recurrent update, Luong after it.</figcaption>
</figure>

Two more Luong ideas matter later.

**Local attention** avoids attending to every source word for long inputs. The model first predicts a single aligned position `pₜ = S · sigmoid(vₚᵀ tanh(Wₚ hₜ))` (S is the source length), then attends only inside a window `[pₜ − D, pₜ + D]`, with a Gaussian `exp(−(s − pₜ)² / 2σ²)` and `σ = D/2`; D was 10. A monotonic variant simply sets `pₜ = t`. This is a differentiable cousin of hard attention: cheap like hard attention, trainable like soft.

**Input feeding** concatenates the previous attentional vector `h̃ₜ` with the next decoder input, so the decoder knows what it attended to at the previous step. Luong describes it as a coverage mechanism and as making a "very deep network spanning both horizontally and vertically."

Experimentally, attention was not a small tweak. On WMT'14 English→German, the non-attentional baseline with source reversal and dropout scored 14.0 BLEU; adding global attention gave +2.8, input feeding another +1.3, and local-p attention another +0.9, for a total +5.0 BLEU. An 8-model ensemble reached 25.9 BLEU on WMT'15 English→German. The alignment quality was also measured: attention models reached alignment error rates of 0.34–0.39 against 0.32 for the Berkeley aligner.

## The Three-Step Pattern You'll See Everywhere

Strip the names and every variant in this report does the same thing:

1. **Score** the query against each key: `eⱼ = score(q, kⱼ)`.
2. **Normalize** the scores with softmax: `αⱼ = exp(eⱼ) / Σₖ exp(eₖ)`.
3. **Blend** the values with the weights: `out = Σⱼ αⱼ vⱼ`.

Bahdanau's query is the decoder state and his keys and values are the same encoder annotations. Luong's query is the decoder state after the RNN step. The Transformer adds learned projections so keys and values are no longer the same object, but the three operations are untouched. Vaswani's definition is the canonical wording: "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key."

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Generic attention pipeline. A query and keys go into a score block, producing one score per key. Softmax normalizes them into weights that sum to one. The weights multiply the values and sum into one output vector.">
<defs><marker id="r224d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r224d4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One pattern, any attention</text>
<rect class="bxa" x="20" y="40" width="110" height="28" rx="5"/><text class="s" x="75" y="59" text-anchor="middle">query q (B, d)</text>
<rect class="bx" x="300" y="40" width="160" height="28" rx="5"/><text class="s" x="380" y="59" text-anchor="middle">keys K (B, T, d)</text>
<path class="la" d="M75,68 V90 H148" marker-end="url(#r224d4b)"/>
<path class="ln" d="M380,68 V90 H272" marker-end="url(#r224d4a)"/>
<rect class="bxa" x="150" y="76" width="120" height="28" rx="5"/><text class="s" x="210" y="95" text-anchor="middle">score(q, K)</text>
<text class="s ac" x="20" y="95">1 score</text>
<text class="s m" x="286" y="95">scores (B, T)</text>
<path class="la" d="M210,104 V120" marker-end="url(#r224d4b)"/>
<rect class="bxa" x="150" y="122" width="120" height="28" rx="5"/><text class="s" x="210" y="141" text-anchor="middle">softmax</text>
<text class="s ac" x="20" y="141">2 normalize</text>
<text class="s m" x="286" y="141">α (B, T), sums to 1</text>
<path class="la" d="M210,150 V166" marker-end="url(#r224d4b)"/>
<rect class="bxa" x="150" y="168" width="120" height="28" rx="5"/><text class="s" x="210" y="187" text-anchor="middle">Σⱼ αⱼ vⱼ</text>
<text class="s ac" x="20" y="187">3 blend</text>
<rect class="bx" x="300" y="168" width="160" height="28" rx="5"/><text class="s" x="380" y="187" text-anchor="middle">values V (B, T, d)</text>
<path class="ln" d="M300,182 H272" marker-end="url(#r224d4a)"/>
<path class="la" d="M210,196 V212" marker-end="url(#r224d4b)"/>
<rect class="bxo" x="150" y="214" width="120" height="28" rx="5"/><text class="s" x="210" y="233" text-anchor="middle">out (B, d)</text>
<text class="s m" x="20" y="270">the design space is only: where q, k, v come from, and how score is computed</text>
</svg>
<figcaption>Every attention variant in this report is this pipeline with different sources for q, k and v and a different score function.</figcaption>
</figure>

## Reading the Alignment Map

The attention weights are a matrix: one row per output token, one column per input token, each row summing to 1. Bahdanau plotted exactly this for sample translations, and the picture doubles as a debugging tool.

In his Figure 3, alignment is largely monotonic for English→French, with a strong diagonal. But it is not simply diagonal: when the phrase "European Economic Area" becomes "zone économique européen", the model aligns "zone" with "Area" and then walks one word back at a time, because French reverses the adjective order. The model also handles "the man" → "l'homme" by looking at both source words when choosing the article, something a hard alignment cannot represent without a NULL token.

The quantitative version came with Luong: alignment error rate (AER) on 508 English-German Europarl sentences. Global attention with location scoring got 0.39, local-m with general scoring 0.34, local-p 0.36, the ensemble 0.34, and the Berkeley aligner 0.32. Attention was almost as good as a dedicated aligner, and the paper notes the well-known fact that alignment quality and translation quality are not well correlated.

The practical heuristics:

- **Sharp, near-diagonal:** the model learned an alignment. Healthy.
- **Flat rows:** attention collapsed toward uniform. The model gave up on looking anywhere in particular.
- **One bright column across many rows:** the decoder is stuck on one source position, a classic repetition loop.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three three-by-three attention grids. The first has bright cells on the diagonal. The second has every cell equally faint. The third has one bright column in every row.">
<text class="h" x="40" y="24">learned</text>
<text class="h" x="195" y="24">uniform</text>
<text class="h" x="350" y="24">one column</text>
<rect class="fa" x="40" y="40" width="28" height="28" opacity="0.55"/><rect class="gr" x="40" y="40" width="28" height="28"/>
<rect class="fa" x="68" y="40" width="28" height="28" opacity="0.06"/><rect class="gr" x="68" y="40" width="28" height="28"/>
<rect class="fa" x="96" y="40" width="28" height="28" opacity="0.06"/><rect class="gr" x="96" y="40" width="28" height="28"/>
<rect class="fa" x="40" y="68" width="28" height="28" opacity="0.07"/><rect class="gr" x="40" y="68" width="28" height="28"/>
<rect class="fa" x="68" y="68" width="28" height="28" opacity="0.52"/><rect class="gr" x="68" y="68" width="28" height="28"/>
<rect class="fa" x="96" y="68" width="28" height="28" opacity="0.07"/><rect class="gr" x="96" y="68" width="28" height="28"/>
<rect class="fa" x="40" y="96" width="28" height="28" opacity="0.05"/><rect class="gr" x="40" y="96" width="28" height="28"/>
<rect class="fa" x="68" y="96" width="28" height="28" opacity="0.07"/><rect class="gr" x="68" y="96" width="28" height="28"/>
<rect class="fa" x="96" y="96" width="28" height="28" opacity="0.54"/><rect class="gr" x="96" y="96" width="28" height="28"/>
<rect class="fa" x="195" y="40" width="28" height="28" opacity="0.16"/><rect class="gr" x="195" y="40" width="28" height="28"/>
<rect class="fa" x="223" y="40" width="28" height="28" opacity="0.16"/><rect class="gr" x="223" y="40" width="28" height="28"/>
<rect class="fa" x="251" y="40" width="28" height="28" opacity="0.16"/><rect class="gr" x="251" y="40" width="28" height="28"/>
<rect class="fa" x="195" y="68" width="28" height="28" opacity="0.16"/><rect class="gr" x="195" y="68" width="28" height="28"/>
<rect class="fa" x="223" y="68" width="28" height="28" opacity="0.16"/><rect class="gr" x="223" y="68" width="28" height="28"/>
<rect class="fa" x="251" y="68" width="28" height="28" opacity="0.16"/><rect class="gr" x="251" y="68" width="28" height="28"/>
<rect class="fa" x="195" y="96" width="28" height="28" opacity="0.16"/><rect class="gr" x="195" y="96" width="28" height="28"/>
<rect class="fa" x="223" y="96" width="28" height="28" opacity="0.16"/><rect class="gr" x="223" y="96" width="28" height="28"/>
<rect class="fa" x="251" y="96" width="28" height="28" opacity="0.16"/><rect class="gr" x="251" y="96" width="28" height="28"/>
<rect class="fa" x="350" y="40" width="28" height="28" opacity="0.06"/><rect class="gr" x="350" y="40" width="28" height="28"/>
<rect class="fa" x="378" y="40" width="28" height="28" opacity="0.55"/><rect class="gr" x="378" y="40" width="28" height="28"/>
<rect class="fa" x="406" y="40" width="28" height="28" opacity="0.07"/><rect class="gr" x="406" y="40" width="28" height="28"/>
<rect class="fa" x="350" y="68" width="28" height="28" opacity="0.06"/><rect class="gr" x="350" y="68" width="28" height="28"/>
<rect class="fa" x="378" y="68" width="28" height="28" opacity="0.56"/><rect class="gr" x="378" y="68" width="28" height="28"/>
<rect class="fa" x="406" y="68" width="28" height="28" opacity="0.06"/><rect class="gr" x="406" y="68" width="28" height="28"/>
<rect class="fa" x="350" y="96" width="28" height="28" opacity="0.05"/><rect class="gr" x="350" y="96" width="28" height="28"/>
<rect class="fa" x="378" y="96" width="28" height="28" opacity="0.57"/><rect class="gr" x="378" y="96" width="28" height="28"/>
<rect class="fa" x="406" y="96" width="28" height="28" opacity="0.06"/><rect class="gr" x="406" y="96" width="28" height="28"/>
<text class="s m" x="82" y="150" text-anchor="middle">sharp diagonal</text>
<text class="s ok" x="82" y="168" text-anchor="middle">alignment learned</text>
<text class="s m" x="237" y="150" text-anchor="middle">every cell equal</text>
<text class="s wa" x="237" y="168" text-anchor="middle">the model gave up</text>
<text class="s m" x="392" y="150" text-anchor="middle">one bright column</text>
<text class="s wa" x="392" y="168" text-anchor="middle">repetition loop</text>
<text class="s m" x="240" y="210" text-anchor="middle">rows: output tokens · columns: input tokens · shade: attention weight</text>
</svg>
<figcaption>Each row is where one output token looked. A sharp diagonal is healthy; flat rows or a single bright column usually mean the decoder is failing.</figcaption>
</figure>

## The Full Picture: Seq2Seq with Attention

Putting it together for Bahdanau-style translation:

```text
source x₁…x_T  →  BiRNN  →  annotations h₁…h_T         (B, T, 2H)
decoder state sₜ₋₁                                   (B, H)
  eₜ = vₐᵀ tanh(Wₐ sₜ₋₁ + Uₐ h)                       (B, T)
  αₜ = softmax(eₜ)                                     (B, T)
  cₜ = Σⱼ αₜⱼ hⱼ                                       (B, 2H)
  sₜ = RNN([yₜ₋₁ ; cₜ], sₜ₋₁)                          (B, H)
  p(yₜ) = softmax(W_out [sₜ ; cₜ])                     (B, V)
```

The only structural difference from vanilla seq2seq is inside the decoder loop: one attention call per output token. Everything else (embedding, recurrent cell, output projection, teacher forcing) stays. This is why the idea spread so fast: it is a plug-in, not a new architecture.

```python
class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W = nn.Linear(dec_dim, attn_dim, bias=False)
        self.U = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, s_prev, h):            # (B,H), (B,T,2H)
        e = self.v(torch.tanh(self.W(s_prev).unsqueeze(1) + self.U(h)))  # (B,T,1)
        a = F.softmax(e.squeeze(-1), dim=-1)                             # (B,T)
        return torch.bmm(a.unsqueeze(1), h).squeeze(1), a                # (B,2H), (B,T)
```

Luong's dot version drops the three linear layers:

```python
def luong_dot(h_t, h_s):                  # (B,H), (B,T,H)
    scores = torch.bmm(h_s, h_t.unsqueeze(2)).squeeze(2)   # (B,T)
    a = F.softmax(scores, dim=-1)
    return torch.bmm(a.unsqueeze(1), h_s).squeeze(1), a
```

## From Cross-Attention to Self-Attention

In both papers so far, the query comes from the decoder and the keys and values come from the encoder. That is **cross-attention**: two different sequences. Nothing in score → softmax → blend requires it. Set query, keys and values all to the same sequence and you get **self-attention**.

The motivating example is pronominal reference. In "The chef seasoned the steak before it was served", resolving "it" means looking back at "steak", not "chef". A recurrent network has to carry that information through every intermediate state. Self-attention connects the two positions directly, regardless of distance.

Self-attention did not start with the Transformer. Precedents the Transformer itself cites:

- Cheng, Dong and Lapata (2016), "Long Short-Term Memory-Networks for Machine Reading" (arXiv:1601.06733), use attention over the same input sequence inside an LSTM; this is the "intra-attention" usage.
- Parikh et al. (2016), "A Decomposable Attention Model for Natural Language Inference" (arXiv:1606.01933), use attention to decompose NLI into parallel subproblems and add intra-sentence attention.
- Lin et al. (2017), "A Structured Self-attentive Sentence Embedding" (arXiv:1703.03130), build a sentence embedding whose rows each attend to different parts of the same sentence.

Vaswani et al. (2017) made it the whole architecture. Their definition: "Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence." The Transformer's encoder is six layers of multi-head self-attention plus a feed-forward network; the decoder adds masked self-attention and a cross-attention sublayer over the encoder output.

The score becomes the scaled dot product:

```text
Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V
```

The scaling is the one genuinely new numerical detail. If query and key components are independent with mean 0 and variance 1, their dot product has variance dₖ. Large scores push softmax into saturation, where gradients are tiny. Dividing by √dₖ keeps the variance around 1. The paper notes additive attention and dot-product attention have similar theoretical complexity, but dot-product is faster and more space-efficient in practice because it is matrix multiplication.

Multi-head attention runs h copies of this in parallel with learned projections, then concatenates and projects: with h = 8, d_model = 512 and dₖ = d_v = 64 per head, the cost is roughly that of one full-width head while each head can specialize.

Three attention uses appear in the model, and the lineage is visible in them:

- **Encoder self-attention:** Q, K, V all from the previous encoder layer.
- **Decoder masked self-attention:** Q, K, V all from the decoder, with future positions set to −∞ so the model stays autoregressive.
- **Encoder-decoder cross-attention:** Q from the decoder, K and V from the encoder. Vaswani says this "mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [GNMT, Bahdanau, ConvS2S]".

So the Transformer did not discard Bahdanau's idea; it made it one sublayer among three and generalized the other two to the same sequence. What it did discard is recurrence, which changes the cost profile: per-layer cost O(n²·d) for self-attention versus O(n·d²) for a recurrent layer, but O(1) sequential operations versus O(n), and a maximum path length between any two positions of O(1) versus O(n). Parallelism and shortcut paths, not a better score function, are the reason the Transformer replaced RNNs.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Vertical timeline. 2014 seq2seq with two RNNs and one fixed vector. 2014 to 2015 Bahdanau additive cross-attention. 2015 Luong dot and general scores, local attention, input feeding. 2016 to 2017 self-attention. 2017 Transformer with scaled dot product and eight heads.">
<line class="gr" x1="60" y1="30" x2="60" y2="312"/>
<circle class="bxa" cx="60" cy="48" r="6"/>
<text class="h" x="80" y="46">2014</text>
<text class="s m" x="80" y="64">seq2seq: two RNNs, one fixed context vector</text>
<circle class="bxa" cx="60" cy="110" r="6"/>
<text class="h" x="80" y="108">2014–15</text>
<text class="s m" x="80" y="126">Bahdanau: additive score, cross-attention</text>
<text class="s m" x="80" y="142">computed before the RNN step</text>
<circle class="bxa" cx="60" cy="172" r="6"/>
<text class="h" x="80" y="170">2015</text>
<text class="s m" x="80" y="188">Luong: dot and general scores after the RNN step,</text>
<text class="s m" x="80" y="204">local attention, input feeding</text>
<circle class="bxa" cx="60" cy="234" r="6"/>
<text class="h" x="80" y="232">2016–17</text>
<text class="s m" x="80" y="248">self-attention: Q, K, V all from one sequence</text>
<circle class="bxa" cx="60" cy="296" r="6"/>
<text class="h" x="80" y="294">2017</text>
<text class="s m" x="80" y="310">Transformer: scaled dot product, 8 heads, no recurrence</text>
</svg>
<figcaption>Each step keeps the three-step attention core and changes one thing: where the vectors come from, how they are scored, or what is parallelizable.</figcaption>
</figure>

## The single fact

**Attention is score → softmax → weighted sum over values. Bahdanau scores with a small additive network over encoder states, using the previous decoder state (cross-attention); Luong scores with a dot product or a bilinear form, using the current decoder state, and adds local windows and input feeding; self-attention sets Q, K and V to the same sequence, scales the dot product by √dₖ, and repeats it in parallel heads.**

## What is still missing

- The Transformer block itself: residuals, layer norm, feed-forward, positional encoding (topic 228 and the next section).
- Multi-head mechanics in code, and masking details.
- Local attention descendants and pointer networks.
- The parallel line of work on differentiable memory (topic 225).
- Why the softmax alignment is interpretable, and when it is not (attention rollout, probing).

## Next targets

- Item 225: "Side road: differentiable memory"
- Item 228: "Self-attention from first principles"

## Sources

- Sutskever, Vinyals, Le. *Sequence to Sequence Learning with Neural Networks.* NeurIPS 2014. https://arxiv.org/abs/1409.3215
- Cho et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP 2014. https://arxiv.org/abs/1406.1078
- Bahdanau, Cho, Bengio. *Neural Machine Translation by Jointly Learning to Align and Translate.* ICLR 2015. https://arxiv.org/abs/1409.0473
- Luong, Pham, Manning. *Effective Approaches to Attention-based Neural Machine Translation.* EMNLP 2015. https://arxiv.org/abs/1508.04025
- Cheng, Dong, Lapata. *Long Short-Term Memory-Networks for Machine Reading.* EMNLP 2016. https://arxiv.org/abs/1601.06733
- Parikh et al. *A Decomposable Attention Model for Natural Language Inference.* EMNLP 2016. https://arxiv.org/abs/1606.01933
- Lin et al. *A Structured Self-attentive Sentence Embedding.* ICLR 2017. https://arxiv.org/abs/1703.03130
- Vaswani et al. *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Olah, Carter. *Attention and Augmented Recurrent Neural Networks.* Distill, 2016. https://distill.pub/2016/augmented-rnns/
- Weng, L. *Attention? Attention!* 2018. https://lilianweng.github.io/posts/2018-06-24-attention/
- Alammar, J. *Visualizing A Neural Machine Translation Model.* 2018. https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/
- Neubig, G. *Neural Machine Translation and Sequence-to-sequence Models: A Tutorial.* 2017. https://arxiv.org/abs/1703.01619
- Wikipedia. *Attention (machine learning).* https://en.wikipedia.org/wiki/Attention_(machine_learning)
