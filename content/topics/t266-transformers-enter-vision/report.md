# 266 — Transformers enter vision

**Part:** 07 Computer Vision > Backbones — the Architecture Lineage > Transformers enter vision
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read primary papers → cross-confirm → report

## Idea

For a decade the CNN was the only serious answer for images: locality, weight sharing and translation equivariance were built into the wiring, and that prior bought sample efficiency. ViT (Dosovitskiy et al., 2020) threw the wiring away: cut the image into 16×16 patches, embed each patch as a token, and run the same Transformer encoder that reads text. On ImageNet-1k alone it lost to a CNN. With enough pretraining data it matched or beat the best CNNs while using far less compute. That one result flipped the field's default backbone in about two years, and it turned "CNN or Transformer?" into a question about data, latency and task.

---

## Picture

```mermaid
flowchart LR
  A["CNN era<br/>LeNet → ResNet → EfficientNet"] --> B["ViT 2020<br/>patches as tokens"]
  B --> C["DeiT 2020<br/>ImageNet-only recipe"]
  B --> D["Swin / PVT 2021<br/>hierarchy + windows"]
  B --> E["CLIP 2021<br/>image-text"]
  B --> F["BEiT / MAE / DINO 2021<br/>self-supervised"]
  B --> G["ConvNeXt 2022<br/>modern CNN"]
  F --> H["DINOv2 2023 → DINOv3 2025<br/>frozen foundation features"]
  E --> I["multimodal LLMs"]
  D --> J["detection / segmentation"]
  G --> K["edge and small-data stacks"]
```

One fork, many children: the 2020 result was not a single architecture but a licence to put the Transformer everywhere in vision.

---

## The prerequisite: self-attention in one screen

*(↪ prereq: 06 Sequence Models & Transformers › The Transformer › Self-attention from first principles)*

Attention maps a sequence of tokens to the same sequence, mixing information from every position. Each token produces a query `q`, a key `k` and a value `v`. The output for token `i` is a weighted average of all values, where the weight on token `j` is how well `q_i` matches `k_j`:

```
scores = Q Kᵀ / √d_k        # (N, N): every token against every token
A      = softmax(scores)    # rows sum to 1
out    = A V               # (N, d): each row is a mix of all values
```

Multi-head attention runs `h` of these in parallel on `d/h` channels each and concatenates the results. The layer is wrapped as `x + MSA(LN(x))`, followed by `x + MLP(LN(x))`.

Two properties matter for images:

- **It is global from layer 1.** A convolution mixes a fixed local neighbourhood; attention can mix any two positions immediately.
- **It costs O(N²).** `N` tokens mean `N²` score entries. Doubling the number of tokens quadruples the attention work.

That is the whole prerequisite. ViT's contribution is the way it turns an image into `N` tokens.

---

## ViT (2020): an image is a sequence of patch tokens

### Patchify: the one vision-specific step

A 224×224 RGB image is a `224 × 224 × 3` tensor. Choose a patch size `P` (16 by default) and cut it into a grid:

```
grid      = (224/16) × (224/16) = 14 × 14
patches   = 14·14 = 196
per patch = 16·16·3 = 768 values
```

Each patch is flattened to a 768-vector and linearly projected to the model width `D` (768 for ViT-B). In code this projection is exactly a convolution with kernel size and stride equal to `P`:

```python
proj = nn.Conv2d(3, 768, kernel_size=16, stride=16)
tokens = proj(image).flatten(2).transpose(1, 2)   # (B, 196, 768)
```

Then, exactly as in BERT:

- prepend a learnable `[CLS]` token → 197 tokens,
- add a learnable 1-D position embedding to every token,
- feed the sequence through `L` standard pre-norm Transformer encoder layers,
- classify from the final `[CLS]` vector.

Formally, with patch embeddings `E·x_i`:

```
z_0     = [x_cls; x_1E; x_2E; …; x_NE] + E_pos
z'_l    = MSA(LN(z_{l-1})) + z_{l-1}
z_l     = MLP(LN(z'_l)) + z'_l
y       = LN(z_L[0]) → head
```

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="A 224 by 224 image is cut into a 14 by 14 grid of 16 by 16 patches; each patch becomes a 768-dimensional token, a CLS token is added, and 197 tokens go through 12 encoder layers to a 1000-way classifier.">
<defs><marker id="t266a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One image → 196 patch tokens</text>
<rect class="bx" x="20" y="40" width="140" height="140"/>
<path class="gr" d="M20,50 h140 M20,60 h140 M20,70 h140 M20,80 h140 M20,90 h140 M20,100 h140 M20,110 h140 M20,120 h140 M20,130 h140 M20,140 h140 M20,150 h140 M20,160 h140 M20,170 h140 M30,40 v140 M40,40 v140 M50,40 v140 M60,40 v140 M70,40 v140 M80,40 v140 M90,40 v140 M100,40 v140 M110,40 v140 M120,40 v140 M130,40 v140 M140,40 v140 M150,40 v140"/>
<rect class="bxa" x="20" y="40" width="10" height="10"/>
<text class="s m" x="90" y="198" text-anchor="middle">14 × 14 grid</text>
<text class="s m" x="90" y="214" text-anchor="middle">each cell 16×16 px</text>
<text class="s" x="90" y="236" text-anchor="middle">196 patches</text>
<text class="mono s" x="90" y="254" text-anchor="middle">16·16·3 = 768</text>
<text class="s m" x="90" y="276" text-anchor="middle">values per patch</text>
<rect class="bx" x="250" y="40" width="210" height="26" rx="4"/><text class="mono s" x="355" y="57" text-anchor="middle">(B, 3, 224, 224)</text>
<path class="ln" d="M355,66 V84" marker-end="url(#t266a)"/>
<text class="s m" x="365" y="79">conv 16×16, stride 16</text>
<rect class="bx" x="250" y="86" width="210" height="26" rx="4"/><text class="mono s" x="355" y="103" text-anchor="middle">(B, 768, 14, 14)</text>
<path class="ln" d="M355,112 V130" marker-end="url(#t266a)"/>
<text class="s m" x="365" y="125">flatten + transpose</text>
<rect class="bx" x="250" y="132" width="210" height="26" rx="4"/><text class="mono s" x="355" y="149" text-anchor="middle">(B, 196, 768)</text>
<path class="ln" d="M355,158 V176" marker-end="url(#t266a)"/>
<text class="s m" x="365" y="171">+ [CLS], + positions</text>
<rect class="bxa" x="250" y="178" width="210" height="26" rx="4"/><text class="mono s" x="355" y="195" text-anchor="middle">(B, 197, 768)</text>
<path class="ln" d="M355,204 V222" marker-end="url(#t266a)"/>
<rect class="bxa" x="250" y="224" width="210" height="26" rx="4"/><text class="s" x="355" y="241" text-anchor="middle">12 × encoder layer</text>
<path class="ln" d="M355,250 V268" marker-end="url(#t266a)"/>
<rect class="bxo" x="250" y="270" width="210" height="26" rx="4"/><text class="mono s" x="355" y="287" text-anchor="middle">[CLS] → (B, 1000)</text>
<text class="s m" x="20" y="310">Only patch extraction and positions are vision-specific.</text>
</svg>
<figcaption>A patch is a token: 196 of them plus a CLS token, then a plain Transformer encoder and a linear head.</figcaption>
</figure>

### Sizes and shapes

| model | layers | width | heads | MLP | patch | params |
|---|---:|---:|---:|---:|---:|---:|
| ViT-B | 12 | 768 | 12 | 3072 | 16 | 86M |
| ViT-L | 24 | 1024 | 16 | 4096 | 16 | 307M |
| ViT-H | 32 | 1280 | 16 | 5120 | 14 | 632M |

The naming `ViT-B/16` = the Base model with 16×16 patches. Smaller patches mean more tokens and more compute: sequence length is inversely proportional to `P²`.

### The inductive-bias inventory

CNNs bake the structure of images into every layer: locality (a unit sees a small neighbourhood), 2-D neighbourhood structure and translation equivariance (the same filter slides everywhere). ViT keeps almost none of that:

- **Locality** survives only in the MLP layers and in the patch extraction.
- **Translation equivariance** survives only in the MLP layers; attention is global and permutation-equivariant, not translation-equivariant.
- **2-D structure** is injected exactly twice: when cutting patches, and when interpolating position embeddings for a new resolution.
- The learned 1-D position embeddings carry no 2-D information at initialization; the model has to learn which patches are neighbours.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a CNN applies the same 3 by 3 kernel at every position, so locality and translation equivariance are built in. Right: a ViT token attends to every other token from the first layer, and positions are learned, not hard-coded.">
<defs><marker id="t266b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">CNN: prior in the wiring</text>
<text class="h" x="260" y="22">ViT: prior from data</text>
<line class="gr" x1="240" y1="10" x2="240" y2="286"/>
<rect class="bx" x="30" y="40" width="30" height="30"/><rect class="bx" x="60" y="40" width="30" height="30"/><rect class="bx" x="90" y="40" width="30" height="30"/><rect class="bx" x="120" y="40" width="30" height="30"/><rect class="bx" x="150" y="40" width="30" height="30"/>
<rect class="bx" x="30" y="70" width="30" height="30"/><rect class="bxa" x="60" y="70" width="30" height="30"/><rect class="bxa" x="90" y="70" width="30" height="30"/><rect class="bxa" x="120" y="70" width="30" height="30"/><rect class="bx" x="150" y="70" width="30" height="30"/>
<rect class="bx" x="30" y="100" width="30" height="30"/><rect class="bxa" x="60" y="100" width="30" height="30"/><rect class="bxa" x="90" y="100" width="30" height="30"/><rect class="bxa" x="120" y="100" width="30" height="30"/><rect class="bx" x="150" y="100" width="30" height="30"/>
<rect class="bx" x="30" y="130" width="30" height="30"/><rect class="bxa" x="60" y="130" width="30" height="30"/><rect class="bxa" x="90" y="130" width="30" height="30"/><rect class="bxa" x="120" y="130" width="30" height="30"/><rect class="bx" x="150" y="130" width="30" height="30"/>
<rect class="bx" x="30" y="160" width="30" height="30"/><rect class="bx" x="60" y="160" width="30" height="30"/><rect class="bx" x="90" y="160" width="30" height="30"/><rect class="bx" x="120" y="160" width="30" height="30"/><rect class="bx" x="150" y="160" width="30" height="30"/>
<rect class="bxw dash" x="90" y="40" width="30" height="30"/><rect class="bxw dash" x="120" y="40" width="30" height="30"/><rect class="bxw dash" x="150" y="40" width="30" height="30"/>
<rect class="bxw dash" x="90" y="70" width="30" height="30"/><rect class="bxw dash" x="120" y="70" width="30" height="30"/><rect class="bxw dash" x="150" y="70" width="30" height="30"/>
<rect class="bxw dash" x="90" y="100" width="30" height="30"/><rect class="bxw dash" x="120" y="100" width="30" height="30"/><rect class="bxw dash" x="150" y="100" width="30" height="30"/>
<text class="s m" x="20" y="216">same 3×3 weights at every position</text>
<text class="s m" x="20" y="234">locality + translation equivariance</text>
<text class="s m" x="20" y="252">receptive field grows with depth</text>
<rect class="bx" x="270" y="40" width="30" height="30"/><rect class="bx" x="300" y="40" width="30" height="30"/><rect class="bx" x="330" y="40" width="30" height="30"/><rect class="bx" x="360" y="40" width="30" height="30"/><rect class="bx" x="390" y="40" width="30" height="30"/>
<rect class="bx" x="270" y="70" width="30" height="30"/><rect class="bx" x="300" y="70" width="30" height="30"/><rect class="bx" x="330" y="70" width="30" height="30"/><rect class="bx" x="360" y="70" width="30" height="30"/><rect class="bx" x="390" y="70" width="30" height="30"/>
<rect class="bx" x="270" y="100" width="30" height="30"/><rect class="bx" x="300" y="100" width="30" height="30"/><rect class="bxa" x="330" y="100" width="30" height="30"/><rect class="bx" x="360" y="100" width="30" height="30"/><rect class="bx" x="390" y="100" width="30" height="30"/>
<rect class="bx" x="270" y="130" width="30" height="30"/><rect class="bx" x="300" y="130" width="30" height="30"/><rect class="bx" x="330" y="130" width="30" height="30"/><rect class="bx" x="360" y="130" width="30" height="30"/><rect class="bx" x="390" y="130" width="30" height="30"/>
<rect class="bx" x="270" y="160" width="30" height="30"/><rect class="bx" x="300" y="160" width="30" height="30"/><rect class="bx" x="330" y="160" width="30" height="30"/><rect class="bx" x="360" y="160" width="30" height="30"/><rect class="bx" x="390" y="160" width="30" height="30"/>
<path class="ln dash" d="M345,115 L285,55 M345,115 L315,55 M345,115 L345,55 M345,115 L375,55 M345,115 L405,55 M345,115 L285,85 M345,115 L315,85 M345,115 L375,85 M345,115 L405,85 M345,115 L285,115 M345,115 L315,115 M345,115 L375,115 M345,115 L405,115 M345,115 L285,145 M345,115 L315,145 M345,115 L375,145 M345,115 L405,145 M345,115 L285,175 M345,115 L315,175 M345,115 L345,175 M345,115 L375,175 M345,115 L405,175"/>
<text class="s m" x="260" y="216">each token sees every token, layer 1</text>
<text class="s m" x="260" y="234">no shared kernel; positions are added</text>
<text class="s m" x="260" y="252">cost O(N²) in the number of tokens</text>
<text class="s" x="20" y="282">Same data, different bet: the CNN bets on locality, the ViT bets on flexibility.</text>
</svg>
<figcaption>Left: convolution hard-codes locality and weight sharing. Right: attention is all-to-all from the first layer, and spatial structure has to be learned.</figcaption>
</figure>

### What the attention looks at

The ViT authors measured "attention distance" (how far a head reaches, weighted by attention) and found a split: some heads attend across most of the image already in the lowest layers, while others stay local. The local heads are less common in hybrid models that run a ResNet first, as if early attention were doing a convolution's job. Attention distance grows with depth (Dosovitskiy et al., 2020, https://arxiv.org/abs/2010.11929).

### The cost wall

`N = (H/P)·(W/P)`, and attention is `O(N²)`. That is fine at 224 with 16×16 patches (196 tokens), and painful for dense prediction:

| setting | tokens N | attention entries N² |
|---|---:|---:|
| 224², P=32 | 49 | 2,401 |
| 224², P=16 | 196 | 38,416 |
| 224², P=8 | 784 | 614,656 |
| 512², P=16 | 1,024 | 1,048,576 |

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Three token grids: 7 by 7 is 49 tokens with 2,401 attention entries, 14 by 14 is 196 tokens with 38,416 entries, 28 by 28 is 784 tokens with 614,656 entries. Four times the tokens means sixteen times the attention cost.">
<text class="h" x="20" y="22">Attention cost grows as N²</text>
<rect class="bx" x="30" y="50" width="35" height="35"/><rect class="bxa" x="30" y="50" width="5" height="5"/>
<path class="gr" d="M35,50 v35 M40,50 v35 M45,50 v35 M50,50 v35 M55,50 v35 M60,50 v35 M30,55 h35 M30,60 h35 M30,65 h35 M30,70 h35 M30,75 h35 M30,80 h35"/>
<text class="s" x="47" y="110" text-anchor="middle">N = 49</text>
<text class="s mono m" x="47" y="128" text-anchor="middle">2,401</text>
<text class="s m" x="47" y="146" text-anchor="middle">P = 32</text>
<rect class="bx" x="110" y="50" width="70" height="70"/><rect class="bxa" x="110" y="50" width="5" height="5"/>
<path class="gr" d="M115,50 v70 M120,50 v70 M125,50 v70 M130,50 v70 M135,50 v70 M140,50 v70 M145,50 v70 M150,50 v70 M155,50 v70 M160,50 v70 M165,50 v70 M170,50 v70 M175,50 v70 M110,55 h70 M110,60 h70 M110,65 h70 M110,70 h70 M110,75 h70 M110,80 h70 M110,85 h70 M110,90 h70 M110,95 h70 M110,100 h70 M110,105 h70 M110,110 h70 M110,115 h70"/>
<text class="s" x="145" y="140" text-anchor="middle">N = 196</text>
<text class="s mono m" x="145" y="158" text-anchor="middle">38,416</text>
<text class="s m" x="145" y="176" text-anchor="middle">P = 16</text>
<rect class="bx" x="220" y="50" width="140" height="140"/><rect class="bxa" x="220" y="50" width="5" height="5"/>
<path class="gr" d="M225,50 v140 M230,50 v140 M235,50 v140 M240,50 v140 M245,50 v140 M250,50 v140 M255,50 v140 M260,50 v140 M265,50 v140 M270,50 v140 M275,50 v140 M280,50 v140 M285,50 v140 M290,50 v140 M295,50 v140 M300,50 v140 M305,50 v140 M310,50 v140 M315,50 v140 M320,50 v140 M325,50 v140 M330,50 v140 M335,50 v140 M340,50 v140 M345,50 v140 M350,50 v140 M355,50 v140 M220,55 h140 M220,60 h140 M220,65 h140 M220,70 h140 M220,75 h140 M220,80 h140 M220,85 h140 M220,90 h140 M220,95 h140 M220,100 h140 M220,105 h140 M220,110 h140 M220,115 h140 M220,120 h140 M220,125 h140 M220,130 h140 M220,135 h140 M220,140 h140 M220,145 h140 M220,150 h140 M220,155 h140 M220,160 h140 M220,165 h140 M220,170 h140 M220,175 h140 M220,180 h140 M220,185 h140"/>
<text class="s" x="290" y="210" text-anchor="middle">N = 784</text>
<text class="s mono m" x="290" y="228" text-anchor="middle">614,656</text>
<text class="s m" x="290" y="246" text-anchor="middle">P = 8</text>
<text class="s" x="390" y="70">4× the tokens</text>
<text class="s" x="390" y="88">→ 16× the cost</text>
<text class="s m" x="390" y="118">512², P=16:</text>
<text class="s m" x="390" y="136">N = 1,024</text>
<text class="s m" x="390" y="154">≈ 27× the</text>
<text class="s m" x="390" y="172">196-token cost</text>
</svg>
<figcaption>Halving the patch size quadruples the token count and multiplies attention entries by 16; the same wall is why later ViTs went hierarchical or windowed.</figcaption>
</figure>

### Results: data beats bias

ViT trained from scratch on ImageNet-1k underperforms a comparable ResNet. Increasing the model makes it *worse*, not better, without more data:

| pretraining | ViT-L/16 ImageNet | note |
|---|---:|---|
| ImageNet-1k (1.3M) | 76.5 | ViT-B/16 gets 77.9: bigger model, worse result |
| ImageNet-21k (14M) | 85.3 | |
| JFT-300M (300M) | 87.76 | vs BiT-L 87.54, both on JFT |
| JFT-300M, ViT-H/14 | 88.55 | best model in the paper |

The compute story is the punchline: ViT-L/16 pretrained on JFT took **0.68k TPUv3-core-days** against **9.9k** for BiT-L, roughly 14× less compute for slightly better accuracy. ViT generally used 2–4× less compute than a ResNet at equal performance (average over 5 datasets). The paper's own summary: *"large scale training trumps inductive bias."*

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="ImageNet top-1 accuracy against pretraining data on a log scale. At 1.3 million images ViT-L is at 76.5 and ViT-B at 77.9, so the larger model is worse. At 14 million ViT-L reaches 85.3, at 300 million 87.76, and ViT-H 88.55, while BiT-L reaches 87.54.">
<defs><marker id="t266c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ImageNet top-1 vs pretraining data</text>
<path class="ln" d="M60,260 H450" marker-end="url(#t266c)"/>
<path class="ln" d="M60,260 V50" marker-end="url(#t266c)"/>
<text class="s m" x="55" y="264" text-anchor="end">70</text>
<text class="s m" x="55" y="214" text-anchor="end">75</text>
<text class="s m" x="55" y="164" text-anchor="end">80</text>
<text class="s m" x="55" y="114" text-anchor="end">85</text>
<text class="s m" x="55" y="64" text-anchor="end">90</text>
<path class="gr" d="M60,260 H450 M60,210 H450 M60,160 H450 M60,110 H450 M60,60 H450"/>
<text class="s m" x="60" y="282" text-anchor="middle">1M</text>
<text class="s m" x="210" y="282" text-anchor="middle">10M</text>
<text class="s m" x="360" y="282" text-anchor="middle">100M</text>
<text class="s m" x="432" y="282" text-anchor="middle">300M</text>
<text class="s m" x="250" y="304" text-anchor="middle">pretraining images (log scale)</text>
<circle class="fa" cx="77" cy="195" r="4"/><text class="s" x="88" y="199">ViT-L 76.5</text>
<circle class="fm" cx="77" cy="181" r="4"/><text class="s" x="88" y="181">ViT-B 77.9</text>
<circle class="fa" cx="232" cy="107" r="4"/><text class="s" x="243" y="111">ViT-L 85.3</text>
<circle class="fa" cx="432" cy="75" r="4"/>
<circle class="fa" cx="432" cy="82" r="4"/>
<circle class="fm" cx="432" cy="86" r="4"/>
<path class="gr" d="M432,75 L412,63 M432,82 L412,82 M432,86 L412,101"/>
<text class="s ac" x="408" y="63" text-anchor="end">ViT-H 88.55</text>
<text class="s ac" x="408" y="82" text-anchor="end">ViT-L 87.76</text>
<text class="s m" x="408" y="101" text-anchor="end">BiT-L 87.54</text>
<text class="s wa" x="20" y="146">bigger model,</text>
<text class="s wa" x="20" y="164">less data</text>
<text class="s wa" x="20" y="182">= worse</text>
</svg>
<figcaption>ViT-L beats ViT-B only after enough data; at 300M images the ViT line passes the CNN baseline (BiT-L) that took 14× the pretraining compute.</figcaption>
</figure>

---

## The Moment Everything Changed

### Before: attention as a guest in CNN hotels

Through 2019 attention in vision was an add-on. Squeeze-and-Excitation won ImageNet 2017 by reweighting channels. Non-local blocks put self-attention inside video and detection CNNs. DETR (2020) wrapped a Transformer around a CNN backbone. Even iGPT, which did apply a Transformer to raw pixels, maxed out around 72% ImageNet after shrinking resolution and colour space. The ViT paper's related work says it plainly: attention "is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place."

So the assumption in 2020 was not "Transformers are unproven in vision." It was "Transformers need a CNN around them to handle images."

### The pivot

ViT removed the CNN and kept only patch extraction. Three things made that more than an architecture curiosity:

1. **One architecture for every modality.** A 16×16 patch and a word are both tokens; the same block processes both. That is what made the multimodal era possible: CLIP (2021) trained a ViT image encoder against a text encoder on 400M image-text pairs and reached 76.2% zero-shot ImageNet, matching a fully supervised ResNet-50 without using ImageNet labels. Once pixels and text live in the same sequence format, the vision encoder becomes a component of language models.
2. **Pretraining became the point.** ViT's message was that the backbone's value comes from what it was pretrained on. The field then industrialised pretraining: BEiT and MAE for masked image modelling, DINO for self-distillation, CLIP for language supervision, DINOv2/v3 for frozen general-purpose features. By DINOv3 (2025) a single frozen backbone beats specialised models on dense tasks, and it is a 7B ViT trained on 1.69B curated images (https://arxiv.org/abs/2508.10104).
3. **The research question moved.** Before 2020 the question was "what is the right layer design for images?" After, it was "what data, objective and scale produce the best representation?" Classification heads, pooling and even convolutions became details.

### The follow-up wave

The two years after ViT are dense enough to read as a single burst:

- **Hierarchy and efficiency** (for dense prediction): Swin shifted windows and merged patches to get a feature pyramid (87.3% ImageNet-1k with 22k pretraining; 58.7 box AP on COCO), PVT did a pyramid without convolutions, CvT put convolutions back into tokenisation, LeViT and MobileViT targeted mobile budgets.
- **Self-supervision**: BEiT masked visual tokens (83.2% base, 86.3% large with ImageNet-1k only), MAE masked pixels with a 75% masking ratio and an asymmetric encoder-decoder (ViT-H 87.8% with ImageNet-1k only), DINO showed self-supervised ViT features segment objects (80.1% linear with ViT-B).
- **Language**: CLIP connected images to text and made zero-shot classification normal.
- **Sober second thoughts**: ConvNeXt showed a modernised CNN matches Swin; MetaFormer/PoolFormer showed a pooling token mixer still gets 82.1%; "Do You Even Need Attention?" got 74.9% with attention replaced by patch-wise feed-forward layers.

### What actually "changed"

It is tempting to say "attention won". The evidence says something narrower:

- The *Transformer block* (residual + norm + token mixer + MLP) became the shared unit of vision and language.
- The *pretraining* paradigm became the source of capability, not the hand-designed inductive bias.
- The *patchify* step became the standard interface between pixels and tokens.

The rest was contested, and stayed contested.

---

## Data hunger: from "needs JFT" to "ImageNet is enough"

The ViT paper's claim "needs large-scale pretraining" was quickly attacked on three fronts.

**Better training recipe.** DeiT (Touvron et al., 2020) trained a ViT-B on ImageNet-1k only, on a single machine for under 3 days, with strong augmentation (RandAugment, Mixup/CutMix, random erasing), stochastic depth and a distillation token. Results: 81.8% plain ViT-B, 83.1% with the distillation token at 224, and 85.2% at 384 with a RegNetY-16GF teacher (https://arxiv.org/abs/2012.12877). The distillation token is a second special token whose job is to reproduce the teacher's label through attention, not the true label.

**Self-supervised pretraining.** BEiT, MAE and DINO showed a ViT can learn excellent features without any labels:

| method | idea | headline |
|---|---|---|
| BEiT (2021) | mask patches, predict discrete visual tokens like BERT | 83.2% base / 86.3% large, ImageNet-1k only |
| MAE (2021) | mask 75% of patches, reconstruct pixels | 87.8% ViT-H, ImageNet-1k only |
| DINO (2021) | self-distillation with a momentum teacher, multi-crop | 80.1% linear / 78.3% kNN, ViT-B/small |
| DINOv2 (2023) | curated data + distillation | all-purpose frozen features |
| DINOv3 (2025) | 7B teacher, Gram anchoring, distilled students | frozen backbone beats specialists |

**Optimization and scaling.** "How to train your ViT" showed that compute plus augmentation/regularization can match JFT pretraining on ImageNet-21k. A sharpness-aware optimizer lifted ViT-B/16 by 5.3 points on ImageNet-1k with no pretraining at all (Bai et al., 2021, https://arxiv.org/abs/2106.01548). Scaling ViT reached 90.45% ImageNet with a 2B-parameter model (Zhai et al., 2021, https://arxiv.org/abs/2106.04560), and ViT-22B pushed to 22B parameters (https://arxiv.org/abs/2302.05442).

The synthesis: "weak inductive bias" is real, but it is a statement about sample efficiency, not a permanent requirement. Data, augmentation, regularization and optimizer together set how much data a ViT needs. As those improved, the crossover moved left.

---

## The Hybrid Question: CNN or Transformer — or Both?

### Four families, not two

The popular "CNN vs Transformer" framing hides four different designs:

| family | examples | what is convolutional |
|---|---|---|
| pure global ViT | ViT, DeiT, DINOv3 | only the patch stem |
| hierarchical ViT | Swin, PVT, CSWin, MaxViT | patch merging instead of pooling; windowed attention |
| hybrid | CvT, CoAtNet, LeViT, MobileViT, EfficientFormer, FastViT | convolutions in the stem, token embedding, or between attention blocks |
| modern CNN | ConvNeXt, ConvNeXt V2, InternImage | everything; design ideas borrowed from Transformers |

### The case for the CNN

- **Inductive bias is free sample efficiency.** Locality and translation equivariance are true of images almost everywhere, so hard-coding them saves data.
- **ConvNeXt (2022)** started from ResNet-50 and applied Transformer-era design choices one by one: patchify stem, 7×7 depthwise conv, inverted bottleneck, GELU, LayerNorm, fewer activations. Result: ConvNeXt-T 82.1% vs Swin-T 81.3%, ConvNeXt-B 83.8%, ConvNeXt-XL 87.8%, and better COCO detection and ADE20K segmentation than Swin. A pure CNN caught up without any attention (https://arxiv.org/abs/2201.03545).
- **MetaFormer / PoolFormer (2021)** replaced attention with average pooling and still got 82.1% ImageNet, beating DeiT-B while using 35% fewer parameters and 50% fewer MACs. The lesson: much of the gain is the general block structure, not the token mixer (https://arxiv.org/abs/2111.11418).
- **ConvMixer** and **MLP-Mixer** got competitive results with patches + convolutions or patches + MLPs only, again pointing at patch representation as a big part of the win.
- **"Do You Even Need Attention?"** replaced attention in a ViT/DeiT-sized model with a feed-forward layer over the patch dimension: 74.9% vs 77.9% (ViT) and 79.9% (DeiT). Attention helps, but its share is smaller than the name suggests.

### The case for attention

- **Global context from layer 1.** ViT's attention-distance analysis shows heads reaching across the image in the first layers; CNNs take many layers to get there. For tasks where distant parts of an image interact (a wheel and the car it belongs to), that is a structural advantage.
- **Hybrids win at every data size when designed well.** CoAtNet (2021) stacked depthwise convolutions and relative attention. With ImageNet-1k only it reached 86.0%; with ImageNet-21k (13M images) 88.56%, matching ViT-H trained on 23× more data (JFT-300M); with JFT-3B it reached 90.88% (https://arxiv.org/abs/2106.04803).
- **Dense prediction needed multi-scale.** Swin/PVT/CSWin brought the pyramid back, with attention inside, and became the default detection/segmentation backbones (Swin-L: 58.7 box AP COCO, 53.5 mIoU ADE20K).
- **Robustness and shape bias.** Naseer et al. (2021) found ViTs keep ~60% top-1 with 80% of the image occluded, are less texture-biased and more shape-biased than CNNs (https://arxiv.org/abs/2105.10497). ViT-22B reports state-of-the-art alignment with human shape/texture perception.
- **Self-supervised features.** DINO's ViT features contain explicit segmentation structure that supervised ViTs and CNNs do not show as clearly, which is why ViT became the backbone of choice for foundation models.

### The case for both

- **ViT's own hybrid experiment**: ResNet feature maps into a ViT beat pure ViT at small compute, and the gap vanished at larger sizes. The paper's Figure 5 is the cleanest statement of the trade-off (Dosovitskiy et al., 2020).
- **Early convolutions help.** Replacing ViT's 16×16 stride-16 stem with a few 3×3 stride-2 convolutions dramatically stabilised optimisation and improved top-1 by 1–2% at the same FLOPs (Xiao et al., 2021, https://arxiv.org/abs/2106.14881). The patchify stem was the problem, not the Transformer body.
- **ViTs learn convolution-like early layers.** Raghu et al. (2021) found ViT's lower layers have global attention but its representations become more uniform across layers, with residual connections strongly propagating low-level features; the early layers behave in ways that overlap with CNN function (https://arxiv.org/abs/2108.08810).
- **Convolutions in the tokenizer work.** CvT's convolutional token embedding and convolutional projection made the position embedding optional and reached 87.7% with ImageNet-22k (https://arxiv.org/abs/2103.15808).
- **Mobile budgets are hybrid budgets.** LeViT: 5× faster than EfficientNet at 80% top-1 on CPU. MobileViT: 78.4% with 6M parameters, +3.2 over MobileNetV3 and +6.2 over DeiT at similar size. EfficientFormer-L1: 79.2% at 1.6 ms on an iPhone 12.
- **The fair-comparison correction.** "Are Transformers More Robust Than CNNs?" (Bai et al., 2021) showed the robustness gap shrinks or disappears on adversarial attacks when CNNs get the same training recipes; the OOD advantage seems to come from self-attention itself rather than from the training setup (https://arxiv.org/abs/2111.05464).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A spectrum from pure CNN (ConvNeXt, InternImage) through hybrid (CvT, CoAtNet, MobileViT) and hierarchical ViT (Swin, PVT, CSWin) to global ViT (ViT, DeiT, DINOv3). More built-in bias on the left, more flexibility on the right. Small data and edge favour the left, large pretraining the right.">
<defs><marker id="t266d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The backbone spectrum</text>
<rect class="bxo" x="20" y="50" width="100" height="82" rx="6"/>
<text class="s" x="70" y="72" text-anchor="middle">pure CNN</text>
<text class="s m" x="70" y="94" text-anchor="middle">ConvNeXt</text>
<text class="s m" x="70" y="112" text-anchor="middle">InternImage</text>
<rect class="bxa" x="130" y="50" width="100" height="82" rx="6"/>
<text class="s" x="180" y="72" text-anchor="middle">hybrid</text>
<text class="s m" x="180" y="94" text-anchor="middle">CvT · CoAtNet</text>
<text class="s m" x="180" y="112" text-anchor="middle">MobileViT</text>
<rect class="bxa" x="240" y="50" width="100" height="82" rx="6"/>
<text class="s" x="290" y="72" text-anchor="middle">hierarchical ViT</text>
<text class="s m" x="290" y="94" text-anchor="middle">Swin · PVT</text>
<text class="s m" x="290" y="112" text-anchor="middle">CSWin · MaxViT</text>
<rect class="bxo" x="350" y="50" width="110" height="82" rx="6"/>
<text class="s" x="405" y="72" text-anchor="middle">global ViT</text>
<text class="s m" x="405" y="94" text-anchor="middle">ViT · DeiT</text>
<text class="s m" x="405" y="112" text-anchor="middle">DINOv3</text>
<path class="ln" d="M30,180 H450" marker-end="url(#t266d)"/>
<text class="s m" x="30" y="200">more built-in bias</text>
<text class="s m" x="450" y="200" text-anchor="end">more flexibility</text>
<text class="s ac" x="30" y="228">small data, edge →</text>
<text class="s ac" x="450" y="228" text-anchor="end">← big pretraining, multimodal</text>
</svg>
<figcaption>The real choice is not binary: every point on the spectrum still exists in production, and the right one depends on data and latency.</figcaption>
</figure>

### Where it landed

By the mid-2020s the honest answer is "both, chosen by budget":

- **Foundation models** are ViTs. DINOv3's frozen backbone posts 66.1 COCO detection mAP and 63.0 ADE20K mIoU without fine-tuning (https://arxiv.org/abs/2508.10104); SAM, RF-DETR and multimodal LLM encoders are ViT-based too.
- **Edge and small-data** are CNNs or hybrids. MobileNet-style CNNs and MobileViT/EfficientFormer hybrids still win the latency-per-watt contest that phones and cameras care about.
- **Dense prediction** uses hierarchical attention (Swin-family) or hybrid pyramids.
- **The theoretical story** is MetaFormer's: the general architecture matters, the token mixer is a dial. Convolution is a strong prior; attention is a weak, flexible one; you can mix them.

For the photo organizer: with 5k labelled photos, a pretrained ConvNeXt or ViT both work and the CNN often trains faster; on the phone, pick a hybrid; if you want "find my dog on the beach" text search, the CLIP-style ViT is the component that makes it possible.

---

## Recall

1. How many tokens does a 224×224 image become with 16×16 patches, and what is each token's dimension for ViT-B?
2. Why did ViT-L/16 score *lower* than ViT-B/16 on ImageNet-1k, and what changed on JFT-300M?
3. What are the only two places 2-D image structure is injected into a pure ViT?
4. Give three pieces of evidence that convolution's inductive bias is not necessary, and three pieces that it still helps.
5. Why is attention cost quadratic in the number of tokens, and what did Swin do about it?

<details><summary>Answers</summary>

1. 14×14 = 196 patches plus one CLS token = 197 tokens; each patch is 16·16·3 = 768 values, which is also ViT-B's width.
2. With only ImageNet-1k the larger model overfits: the CNN prior is doing work that the model has not learned yet. On 300M JFT images, ViT-L reached 87.76% and ViT-H 88.55%, beating BiT-L at the same data with ~14× less pretraining compute.
3. Patch extraction (the 16×16 convolution) and 2-D interpolation of position embeddings when fine-tuning at a higher resolution. Everything else, including which patch is next to which, is learned.
4. Not necessary: ConvNeXt-style modernisation aside, MLP-Mixer, ConvMixer and "Do You Even Need Attention?" all get competitive results without standard attention; a ResNet+ViT hybrid did not beat pure ViT at large compute; and ViT itself wins at scale. Still helps: CNNs dominate at small data, ConvNeXt matches Swin, PoolFormer matches DeiT, hybrids win on mobile, and a convolutional stem improves ViT optimisation.
5. Every token scores against every token, so N tokens give N² scores; doubling resolution or halving patch size multiplies N and squares the cost. Swin confines attention to local windows (and shifts them between layers), making cost linear in image size while retaining cross-window mixing.

</details>

---

## Sources

Primary papers and reports read for this note:

- ViT: https://arxiv.org/abs/2010.11929 · Google Research blog: https://research.google/blog/transformers-for-image-recognition-at-scale/
- DeiT: https://arxiv.org/abs/2012.12877
- Swin: https://arxiv.org/abs/2103.14030 · PVT: https://arxiv.org/abs/2102.12122 · CvT: https://arxiv.org/abs/2103.15808
- LeViT: https://arxiv.org/abs/2104.01136 · MobileViT: https://arxiv.org/abs/2110.02178 · EfficientFormer: https://arxiv.org/abs/2206.01191
- BEiT: https://arxiv.org/abs/2106.08254 · MAE: https://arxiv.org/abs/2111.06377 · DINO: https://arxiv.org/abs/2104.14294
- DINOv2: https://arxiv.org/abs/2304.07193 · DINOv3: https://arxiv.org/abs/2508.10104
- CLIP: https://arxiv.org/abs/2103.00020
- ConvNeXt: https://arxiv.org/abs/2201.03545 · ConvNeXt V2: https://arxiv.org/abs/2301.00808 · InternImage: https://arxiv.org/abs/2211.05778
- CoAtNet: https://arxiv.org/abs/2106.04803 · MetaFormer/PoolFormer: https://arxiv.org/abs/2111.11418
- "Do You Even Need Attention?": https://arxiv.org/abs/2105.02723 · MLP-Mixer: https://arxiv.org/abs/2105.01601 · ConvMixer: https://arxiv.org/abs/2201.09792
- "Do Vision Transformers See Like CNNs?": https://arxiv.org/abs/2108.08810 · "Early Convolutions Help Transformers See Better": https://arxiv.org/abs/2106.14881
- "Intriguing Properties of Vision Transformers": https://arxiv.org/abs/2105.10497 · "Are Transformers More Robust Than CNNs?": https://arxiv.org/abs/2111.05464
- "How to Train Your ViT?": https://arxiv.org/abs/2106.10270 · "Scaling Vision Transformers": https://arxiv.org/abs/2106.04560 · ViT-22B: https://arxiv.org/abs/2302.05442
- T2T-ViT: https://arxiv.org/abs/2101.11986 · CaiT: https://arxiv.org/abs/2103.17239 · XCiT: https://arxiv.org/abs/2106.09681 · CSWin: https://arxiv.org/abs/2107.00652
- "When Vision Transformers Outperform ResNets without Pre-training": https://arxiv.org/abs/2106.01548
- SegFormer: https://arxiv.org/abs/2105.15203 · DPT: https://arxiv.org/abs/2103.13413 · SETR: https://arxiv.org/abs/2012.15840
