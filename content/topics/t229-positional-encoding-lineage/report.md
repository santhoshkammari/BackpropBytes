# 229 — Positional encoding lineage (2017–2025) — sinusoidal → learned → relative → RoPE / ALiBi → partial NoPE

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Self-attention has no notion of order. If `P` is a permutation matrix and `X` the stack of token vectors, then

`softmax(PXWq (PXWk)ᵀ/√d) · PXWv = P · softmax(XWq (XWk)ᵀ/√d) · XWv`

Shuffling the input shuffles the output and changes nothing else, so "dog bites man" and "man bites dog" are the same object to an unmasked attention layer. The positional encoding is the one part of the transformer that breaks this symmetry, and the whole lineage is a study of *where* to break it: add a vector once at the input (absolute), add a bias to every attention logit (relative, ALiBi), rotate q and k by the position angle (RoPE), or inject nothing at all and let the causal mask leak the position implicitly (NoPE). The choices differ in parameters, memory, cache behaviour and length extrapolation, and the 2025 answer is usually a mixture: RoPE in most layers and NoPE in every fourth or so.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="The three token vectors dog, bites, man in one order, and man, bites, dog in another, pass through the same attention box and produce the same three output vectors o1, o2, o3, only reordered.">
<defs><marker id="d229a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Attention is a bag, not a sequence</text>
<text class="s m" x="20" y="48">dog bites man</text>
<rect class="bx" x="20" y="56" width="54" height="28"/>
<text class="s" x="47" y="75" text-anchor="middle">dog</text>
<rect class="bx" x="78" y="56" width="54" height="28"/>
<text class="s" x="105" y="75" text-anchor="middle">bites</text>
<rect class="bx" x="136" y="56" width="54" height="28"/>
<text class="s" x="163" y="75" text-anchor="middle">man</text>
<path class="ln" d="M194,70 H222" marker-end="url(#d229a)"/>
<rect class="bxa" x="226" y="56" width="88" height="28" rx="4"/>
<text class="s" x="270" y="75" text-anchor="middle">attention</text>
<path class="ln" d="M318,70 H346" marker-end="url(#d229a)"/>
<rect class="bxo" x="350" y="56" width="36" height="28"/>
<text class="s" x="368" y="75" text-anchor="middle">o1</text>
<rect class="bxo" x="390" y="56" width="36" height="28"/>
<text class="s" x="408" y="75" text-anchor="middle">o2</text>
<rect class="bxo" x="430" y="56" width="36" height="28"/>
<text class="s" x="448" y="75" text-anchor="middle">o3</text>
<text class="s m" x="20" y="108">man bites dog</text>
<rect class="bx" x="20" y="116" width="54" height="28"/>
<text class="s" x="47" y="135" text-anchor="middle">man</text>
<rect class="bx" x="78" y="116" width="54" height="28"/>
<text class="s" x="105" y="135" text-anchor="middle">bites</text>
<rect class="bx" x="136" y="116" width="54" height="28"/>
<text class="s" x="163" y="135" text-anchor="middle">dog</text>
<path class="ln" d="M194,130 H222" marker-end="url(#d229a)"/>
<rect class="bxa" x="226" y="116" width="88" height="28" rx="4"/>
<text class="s" x="270" y="135" text-anchor="middle">attention</text>
<path class="ln" d="M318,130 H346" marker-end="url(#d229a)"/>
<rect class="bxo" x="350" y="116" width="36" height="28"/>
<text class="s" x="368" y="135" text-anchor="middle">o3</text>
<rect class="bxo" x="390" y="116" width="36" height="28"/>
<text class="s" x="408" y="135" text-anchor="middle">o2</text>
<rect class="bxo" x="430" y="116" width="36" height="28"/>
<text class="s" x="448" y="135" text-anchor="middle">o1</text>
<text class="s m" x="20" y="180">Same vectors, same weights, permuted output:</text>
<text class="mono" x="20" y="200">attn(P X) = P attn(X)</text>
</svg>
<figcaption>Without a position signal, reordering the input only reorders the output. The model cannot tell the two sentences apart.</figcaption>
</figure>

**Why the mask is not enough for everyone.** In a decoder-only model the causal mask already breaks the symmetry: the token at position `i` sees exactly `i+1` keys, so the *shape* of the visible set encodes position. That is why NoPE works at all (Haviv et al., 2022). In a bidirectional encoder there is no mask, the equivariance is exact, and a model with no position signal truly cannot order its input.

## The lineage at a glance

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A grid with seven positional schemes as rows and four places where position can enter as columns: the input, the query-key or key-value operands, the attention logits, and the mask alone. Sinusoidal and learned act at the input, Shaw relative on the operands, T5 and ALiBi on the logits, RoPE on query and key, and NoPE only relies on the mask.">
<text class="h" x="20" y="22">Where each scheme injects position</text>
<text class="s m" x="200" y="48" text-anchor="middle">input add</text>
<text class="s m" x="280" y="48" text-anchor="middle">q,k or k,v</text>
<text class="s m" x="360" y="48" text-anchor="middle">logit bias</text>
<text class="s m" x="440" y="48" text-anchor="middle">mask only</text>
<path class="gr dash" d="M200,58 V238"/>
<path class="gr dash" d="M280,58 V238"/>
<path class="gr dash" d="M360,58 V238"/>
<path class="gr dash" d="M440,58 V238"/>
<text class="s" x="20" y="76">sinusoidal</text>
<circle class="fa" cx="200" cy="72" r="5"/>
<text class="s" x="20" y="102">learned absolute</text>
<circle class="fa" cx="200" cy="98" r="5"/>
<text class="s" x="20" y="128">Shaw relative</text>
<circle class="fa" cx="280" cy="124" r="5"/>
<text class="s" x="20" y="154">T5 buckets</text>
<circle class="fa" cx="360" cy="150" r="5"/>
<text class="s" x="20" y="180">RoPE</text>
<circle class="fa" cx="280" cy="176" r="5"/>
<text class="s" x="20" y="206">ALiBi</text>
<circle class="fa" cx="360" cy="202" r="5"/>
<text class="s" x="20" y="232">NoPE</text>
<circle class="fo" cx="440" cy="228" r="5"/>
<circle class="fa" cx="60" cy="256" r="4"/>
<text class="s" x="70" y="260">explicit injection</text>
<circle class="fo" cx="210" cy="256" r="4"/>
<text class="s" x="220" y="260">implicit, through the causal mask</text>
</svg>
<figcaption>The schemes are not variants of one formula: they hook into different parts of the block.</figcaption>
</figure>

## 1. Sinusoidal (2017): fixed waves at the input

Vaswani et al. add, at the bottom of the encoder and decoder stacks, a vector whose even and odd coordinates are

`PE(pos, 2i) = sin(pos / 10000^(2i/d))`, `PE(pos, 2i+1) = cos(pos / 10000^(2i/d))`

Each pair `(2i, 2i+1)` is a sinusoid of wavelength `2π · 10000^(2i/d)`. The wavelengths form a geometric progression from `2π` (about 6.3 tokens) to `10000·2π` (about 62,832 tokens), so the vector is a bank of clocks: some tick every few tokens, some barely move over an entire document. The pair also has a useful algebraic property: for any fixed offset `k`, `PE(pos+k)` is a linear function of `PE(pos)`, namely a block-diagonal rotation by `k·ω_i` that does not depend on `pos`. That is why the authors hypothesized the model could easily learn to attend by relative position.

The embedding is multiplied by `√d_model` before the positional vector is added, and the sum enters the first block. The original model is 512 wide with 8 heads of 64, and the position vector costs zero parameters.

Vaswani et al. also tried a learned table and reported the two "produced nearly identical results (see Table 3 row (E))" on the WMT 2014 English-German development set: 25.8 BLEU for sinusoidal, 25.7 for learned. They chose sinusoidal anyway because it "may allow the model to extrapolate to sequence lengths longer than the ones encountered during training". In practice that hope did not pan out: the ALiBi paper measured sinusoidal models degrading within a few dozen tokens of their training length.

## 2. Learned absolute (2018–2020): a table of vectors

The simplest alternative is an embedding matrix of shape `[max_len, d]`, indexed by position and added at the input exactly like the sinusoidal vector. BERT uses a 512-row table (about 0.39M parameters at width 768), GPT-2 uses 1,024 rows, GPT-3 uses 2,048.

- **Pro:** the model can learn any position interaction it wants, with no hand-set frequencies.
- **Con:** the parameters grow with the context length, and there is simply no row for a position beyond the table. As the ALiBi paper puts it: "The learned positional embedding approach does not have a way to encode positions greater than L; it therefore has no ability to extrapolate."

That limit is the reason later long-context work moved away from absolute tables.

## 3. Relative (2018–2021): position as a function of distance

Instead of saying "this is token 7", relative methods say "this key is 2 to the left". The information enters the attention score, in every layer, not the embedding.

**Shaw et al. 2018 (relative representations).** Learn vectors `a^K_{i-j}` and `a^V_{i-j}` for the relative distance, clip the distance at a maximum `k` (distances beyond it share one vector), and add them into the keys and values: `e_ij = (x_i Wq)(x_j Wk + a^K_{i-j})ᵀ/√d`. On WMT 2014 this gives +1.3 BLEU English-German and +0.3 English-French over absolute representations. The relative tensors are `O(L²d)` per layer, which is the memory problem Music Transformer later fixed by skewing: you never need to materialize the `L×L×D` tensor, a shift of the score matrix gives the same result in `O(L·D)` memory.

**Transformer-XL (2019).** The score is re-parameterized into four terms: content-to-content, content-to-position, a global content bias `u`, and a global position bias `v`:

`A_ij = (x_i Wq)ᵀ(x_j Wk) + (x_i Wq)ᵀ Wk R_{i-j} + uᵀ x_j Wk + vᵀ Wk R_{i-j}`

with `R` the sinusoidal encoding of the relative distance. Because `R` depends on `i-j` only, cached hidden states from a previous segment can be reused without knowing their absolute index: that is what makes segment recurrence possible.

**T5 (2019/2020).** A learned scalar bias per head and per bucket is added to the logits. `32` logarithmic buckets span distances up to `128`; closer distances get their own bucket and everything beyond 128 shares the last one. The bucket function differs for bidirectional and causal attention (causal uses half the buckets for the past). The bias is computed once and reused by every layer, so it costs only `32 × heads` parameters.

**DeBERTa (2020).** Disentangled attention splits the score into content-to-content, content-to-position and position-to-content terms, with separate projection matrices, and drops position-to-position entirely. Relative vectors are shared across layers, and an absolute position embedding is injected only at the last layer.

## 4. RoPE (2021): rotate q and k

RoPE multiplies queries and keys by a rotation whose angle grows with position. Split the `d` dimensions into `d/2` pairs; for pair `i`, with `θ_i = 10000^(-2i/d)`, rotate the pair by `m·θ_i` at position `m`. Then

`q_mᵀ k_n = qᵀ R((n-m)θ) k`

so the score is a function of the *offset* `m-n` and of content, exactly the relative property, with zero parameters. The norms are unchanged (a rotation), and only q and k are rotated: the value path carries no position, which some authors argue helps extrapolation. Su et al. also derive an upper bound on the score that shrinks with distance on average (an Abel-summation argument), their "long-term decay" property; it is a bound, not a monotone curve.

RoPE became the default of the open-weight world: GPT-J, GPT-NeoX, PaLM, LLaMA, Qwen, and most 2023-2025 models. Its weakness is the one it shares with every absolute scheme in practice: the frequencies are fixed at pretraining, so a longer context means positions the model never saw. That produced a family of context-extension tricks that all keep the rotation and change only the frequencies:

- **Position Interpolation (PI, 2023):** map position `m` to `m·L/L'`, i.e. divide every frequency by the scale `s = L'/L`. It extends LLaMA to 32,768 with fewer than 1,000 fine-tuning steps, and the paper bounds the interpolation error about 600× tighter than naive extrapolation.
- **NTK-aware (2023):** instead of scaling all frequencies equally, scale the base, `b' = b·s^(d/(d-2))`. High-frequency dimensions (the local ones) barely change; low-frequency dimensions (the global ones) are divided by about `s`. The name comes from an NTK argument about preserving high-frequency detail.
- **YaRN (2023):** NTK-by-parts (a per-dimension ramp: interpolate dimensions whose wavelength fits in the original context, keep the fast ones untouched), plus a temperature `√(1/t)` on the logits, plus dynamic scaling. It reaches 128k with a few hundred fine-tuning steps and adds only a handful of parameters.

Models also raise the base itself: SmolLM3's config uses `rope_theta = 5,000,000` instead of the original `10,000`.

## 5. ALiBi (2021): a linear penalty on the logits

ALiBi adds no position vector anywhere. It subtracts a distance penalty from the attention scores before the softmax:

`softmax(q_i Kᵀ + m · [-(i-1), …, -2, -1, 0])`

The slope `m` is fixed per head and never learned. For `n` heads the slopes are a geometric sequence starting at `2^(-8/n)` with the same ratio, e.g. `1/2, 1/4, …, 1/256` for 8 heads. Heads with a large slope decay fast and look locally; heads with a small slope look far. The bias is added after the `QKᵀ` product and is *not* multiplied by `1/√d_k`.

The results that made it famous: a 1.3B model trained on 1,024-token sequences, evaluated on 2,048, matched a sinusoidal model trained on 2,048 while training 11% faster and using 11% less memory. On smaller models a 512-token ALiBi model extrapolating to 3,072 reached 18.40 perplexity, better than a sinusoidal model *trained* on 3,072 (18.67). Performance peaks around 2× the training length but stays usable far beyond (10,000 tokens in their experiments). ALiBi was adopted by BLOOM (176B) and MPT-7B.

The same paper is a clean measurement of the alternatives: learned embeddings cannot extrapolate at all, sinusoidal degrades a few dozen tokens past `L`, T5 bias extrapolates well but trains at least twice as slowly.

## 6. NoPE (2022–2023): nothing but the mask

NoPE adds no positional information in any form. In a decoder-only model that is not the same as removing order, because the causal mask already makes the visible set position-dependent: token `i` can see `i+1` keys.

- **Haviv et al. 2022** showed that LMs without explicit position are competitive with standard models across datasets, sizes and lengths, and that probing finds an implicit notion of absolute position in their activations. Their conjecture: causal attention lets each token infer how many predecessors it has.
- **Kazemnejad et al. 2023** ran the systematic length-generalization comparison (absolute, relative, RoPE, ALiBi, NoPE) on decoder-only models. NoPE generalizes best to sequences longer than those seen in training, and their analysis attributes it to the fact that no explicit position function has to be extrapolated.

NoPE is therefore not "no position information"; it is "no explicit position parameters". In a bidirectional model with no mask it would be exactly permutation-equivariant and would fail, so the success is specific to causal attention.

## 7. Partial NoPE (2025): RoPE where it helps, nothing where it hurts

The modern compromise is to keep RoPE in most layers and drop it in a few. The 2025 papers and models agree on the pattern more than on the exact ratio:

- **RNoPE (Yang et al., 2025)** analyzes RoPE, NoPE and QK-Norm for long context and proposes a hybrid attention that interleaves them with global and local spans.
- **SmolLM3 (2025):** 36 layers, `no_rope_layers = [1,1,1,0]` repeated nine times, so 9 layers have no RoPE. The model card says this improves long-context performance while keeping short-context quality; with YaRN it reaches 128k.
- **Llama 4 (2025):** NoPE every fourth layer, and those layers use the full causal mask while the RoPE layers use chunked attention. Meta calls the combination `iRoPE`.
- **Command A (2025):** interleaved sliding-window and full attention in a 3:1 ratio. The sliding-window blocks use RoPE; the full-attention blocks use no positional embeddings.

The intuition is that RoPE layers handle local order and short context well, while unrotated layers avoid the frequency extrapolation problem and can attend globally. Dropping the rotation also saves a little compute and cache work in those layers.

**Do not confuse this with partial RoPE.** "Partial" is used in two different senses:

- *Layer-wise partial NoPE*: some whole layers have no rotation (SmolLM3, Llama 4, Command A).
- *Dimension-wise partial RoPE*: every layer rotates, but only a fraction of each head's dimensions (GPT-NeoX's `rotary_pct`, or the `d_rope` / `d_nope` split in DeepSeek's MLA).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Top: a strip of 16 layers with RoPE in the first three and no position encoding in the fourth, repeated: layer-wise partial NoPE. Bottom: one head's dimension bar split into a small rotated part and a large untouched part: dimension-wise partial RoPE, used in every layer.">
<text class="h" x="20" y="22">Two different "partials"</text>
<text class="s" x="20" y="56">Layer-wise: partial NoPE</text>
<rect class="bxa" x="40" y="66" width="14" height="18"/>
<rect class="bxa" x="58" y="66" width="14" height="18"/>
<rect class="bxa" x="76" y="66" width="14" height="18"/>
<rect class="bx" x="94" y="66" width="14" height="18"/>
<rect class="bxa" x="112" y="66" width="14" height="18"/>
<rect class="bxa" x="130" y="66" width="14" height="18"/>
<rect class="bxa" x="148" y="66" width="14" height="18"/>
<rect class="bx" x="166" y="66" width="14" height="18"/>
<rect class="bxa" x="184" y="66" width="14" height="18"/>
<rect class="bxa" x="202" y="66" width="14" height="18"/>
<rect class="bxa" x="220" y="66" width="14" height="18"/>
<rect class="bx" x="238" y="66" width="14" height="18"/>
<rect class="bxa" x="256" y="66" width="14" height="18"/>
<rect class="bxa" x="274" y="66" width="14" height="18"/>
<rect class="bxa" x="292" y="66" width="14" height="18"/>
<rect class="bx" x="310" y="66" width="14" height="18"/>
<text class="s m" x="20" y="110">each layer: RoPE or nothing (SmolLM3 9 of 36, Llama 4 every 4th)</text>
<text class="s" x="20" y="150">Dimension-wise: partial RoPE</text>
<rect class="bxa" x="40" y="160" width="70" height="26"/>
<text class="s" x="75" y="177" text-anchor="middle">rotated</text>
<rect class="bx" x="110" y="160" width="290" height="26"/>
<text class="s" x="255" y="177" text-anchor="middle">left as is</text>
<text class="s m" x="20" y="206">every layer rotates only the same few dims (GPT-NeoX rotary_pct,</text>
<text class="s m" x="20" y="222">MLA d_rope / d_nope); the unrotated dims carry no phase</text>
</svg>
<figcaption>Partial NoPE removes whole layers of rotation; partial RoPE keeps every layer but rotates fewer dimensions.</figcaption>
</figure>

## The frequency ladder

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="A logarithmic axis of wavelengths from 2 pi to 10000 times 2 pi with decade ticks. For d equal to 512 each decade takes 64 dimensions, so dimension 0 is the fastest and dimension 255 the slowest. Short wavelengths resolve local order, long ones carry global position.">
<text class="h" x="20" y="22">Wavelengths: geometric from 2π to 10000·2π</text>
<text class="s m" x="40" y="96">local order</text>
<text class="s m" x="440" y="96" text-anchor="end">global position</text>
<defs><marker id="d229b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M40,120 H440" marker-end="url(#d229b)"/>
<path class="ln" d="M40,110 V130"/>
<path class="ln" d="M140,110 V130"/>
<path class="ln" d="M240,110 V130"/>
<path class="ln" d="M340,110 V130"/>
<path class="ln" d="M440,110 V130"/>
<text class="s mono" x="40" y="150" text-anchor="middle">2π</text>
<text class="s mono" x="140" y="150" text-anchor="middle">20π</text>
<text class="s mono" x="240" y="150" text-anchor="middle">200π</text>
<text class="s mono" x="340" y="150" text-anchor="middle">2000π</text>
<text class="s mono" x="440" y="150" text-anchor="middle">10000·2π</text>
<text class="s m" x="40" y="172" text-anchor="middle">dim 0</text>
<text class="s m" x="140" y="172" text-anchor="middle">dim 64</text>
<text class="s m" x="240" y="172" text-anchor="middle">dim 128</text>
<text class="s m" x="340" y="172" text-anchor="middle">dim 192</text>
<text class="s m" x="440" y="172" text-anchor="middle">dim 255</text>
<text class="s m" x="20" y="200">d = 512: 256 frequencies, one decade every 64 dimensions</text>
</svg>
<figcaption>Low dimensions spin fast and see neighbouring tokens; high dimensions turn slowly and encode the broad position.</figcaption>
</figure>

## RoPE in one picture

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A query vector at angle m theta and a key vector at angle n theta in the plane of one dimension pair. The angle between them is theta times m minus n, so their dot product depends only on the offset, not on either absolute position.">
<defs><marker id="d229c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="d229d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One dimension pair, rotated by position</text>
<path class="gr" d="M40,150 H262"/>
<path class="gr" d="M150,58 V242"/>
<circle class="gr" cx="150" cy="150" r="72"/>
<path class="la" d="M150,150 L209,109" marker-end="url(#d229c)"/>
<path class="lo" d="M150,150 L215,180" marker-end="url(#d229d)"/>
<path class="ln dash" d="M194,170 A48,48 0 0 0 189,123"/>
<text class="s ac" x="222" y="100">q at mθ</text>
<text class="s ok" x="228" y="196">k at nθ</text>
<text class="s" x="200" y="146">θ(m−n)</text>
<text class="s m" x="150" y="254" text-anchor="middle">pair i of d/2, θ = 10000^(−2i/d)</text>
<text class="s" x="280" y="80">rotate q by mθ, k by nθ</text>
<text class="mono s" x="280" y="112">q_m = R(mθ) q</text>
<text class="mono s" x="280" y="140">k_n = R(nθ) k</text>
<text class="mono s" x="280" y="176">q_mᵀ k_n = qᵀR((n−m)θ)k</text>
<text class="s" x="280" y="206">only the offset survives</text>
<text class="s m" x="280" y="230">norms unchanged: it is a rotation</text>
</svg>
<figcaption>RoPE rotates each 2-D pair by position times its frequency; in the dot product the two rotations cancel down to the offset.</figcaption>
</figure>

## Comparison

| Scheme | Where it enters | Parameters | Extrapolation | Notable users |
|---|---|---|---|---|
| Sinusoidal | input add | none | weak in practice | original Transformer |
| Learned absolute | input add | `L × d` | none beyond `L` | BERT (512), GPT-2 (1024), GPT-3 (2048) |
| Shaw relative | keys and values, every layer | `2(2k+1)d` per layer | better | early NMT, Music Transformer |
| T5 buckets | logit bias, every layer | `32 × heads` | good, but slow | T5 |
| DeBERTa | logit bias (c2p, p2c) | relative vectors | good | DeBERTa |
| RoPE | rotate q,k, every layer | none | depends on scaling | LLaMA, Qwen, PaLM, GPT-J, GPT-NeoX |
| ALiBi | logit bias, every layer | none | strong | BLOOM, MPT |
| NoPE | nowhere | none | best in length-gen studies | experimental; hybrid layers in 2025 |

## The single fact

**Attention is permutation-equivariant, so order must be injected somewhere: the 2017 sinusoidal vector and the 2018-20 learned tables put it once at the input, 2018-21 relative methods and ALiBi put a distance term on every attention logit, RoPE rotates q and k so the score depends only on the offset, and NoPE leans on the causal mask; 2025 models mix RoPE layers with NoPE layers (SmolLM3 9 of 36, Llama 4 every 4th, Command A on its full-attention layers) to keep short-context quality and long-context reach at once.**

## Source list

1. Vaswani et al., *Attention Is All You Need* (2017), arXiv:1706.03762 — sinusoidal formulas, wavelength ladder, Table 3 row (E): 25.8 vs 25.7.
2. Shaw, Uszkoreit, Vaswani, *Self-Attention with Relative Position Representations* (NAACL 2018), aclanthology N18-2074 — clipped relative vectors, +1.3 / +0.3 BLEU.
3. Dai et al., *Transformer-XL* (ACL 2019), arXiv:1901.02860 — four-term relative score, segment recurrence.
4. Raffel et al., *T5* (JMLR 2020) and the Hugging Face `modeling_t5.py` `_relative_position_bucket` (32 buckets, max distance 128) — log-spaced bias.
5. He et al., *DeBERTa* (2020), arXiv:2006.03654, and *Position Information in Transformers: An Overview* (Computational Linguistics, 2022) — disentangled c2p / p2c, no p2p.
6. Huang et al., *Music Transformer* (2018), arXiv:1809.04281 — relative attention with skewing, `O(L·D)` memory.
7. Su et al., *RoFormer / RoPE* (2021), arXiv:2104.09864 — rotation, relative dot product, long-term decay.
8. Chen et al., *Position Interpolation* (2023), arXiv:2306.15595; Peng et al., *YaRN* (2023), arXiv:2309.00071; EleutherAI, *Extending the RoPE* (2023) — context extension, NTK-aware base scaling.
9. Press, Smith, Lewis, *ALiBi* (ICLR 2022), arXiv:2108.12409 — linear bias, slopes `2^(−8/n)`, extrapolation numbers.
10. Haviv et al., *Transformer Language Models without Positional Encodings Still Learn Positional Information* (EMNLP findings 2022), aclanthology 2022.findings-emnlp.99; Kazemnejad et al., *The Impact of Positional Encoding on Length Generalization* (NeurIPS 2023), arXiv:2305.19466 — NoPE.
11. Yang et al., *Rope to Nope and Back Again: A New Hybrid Attention Strategy* (2025), arXiv:2501.18795; SmolLM3 blog and `config.json` (36 layers, `[1,1,1,0]` × 9, `rope_theta = 5e6`); Llama 4 release notes (iRoPE); Cohere, *Command A* technical report (3:1 SWA:full, NoPE on full) — partial NoPE.
12. BLOOM (JMLR 2024), MPT-7B, PaLM (JMLR 2023), GPT-NeoX `positional_embeddings.py` — adoption.
