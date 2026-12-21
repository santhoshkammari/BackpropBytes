# Modern Vision

*ViT · Swin · CLIP · DINOv2 · SAM · Foundation Models*

## Idea
Modern vision moved from one CNN per task to big pre-trained foundation models you adapt. Learn ViT, Swin, DeiT, ConvNeXt, CLIP, DINOv2 and SAM, and when to reach for each.

## Picture
```mermaid
flowchart LR
    accTitle: Modern Vision
    accDescr: Flowchart: ViT 2020 16×16 patches as tokens; Swin 2021 shifted windows, hierarchy; DeiT 2021 distill from CNN teacher; ConvNeXt, CoAtNet CNN and hybrids; Foundation models; CLIP ...
  A["ViT 2020<br/>16×16 patches as tokens"] --> B["Swin 2021<br/>shifted windows, hierarchy"]
  A --> C["DeiT 2021<br/>distill from CNN teacher"]
  B --> D["ConvNeXt, CoAtNet<br/>CNN and hybrids"]
  A --> E["Foundation models"]
  E --> F["CLIP<br/>image + text contrastive"]
  E --> G["DINOv2<br/>self-distillation, no labels"]
  E --> H["SAM<br/>promptable segmentation"]
  F --> I["Adapt cheaply:<br/>zero-shot, linear probe, fine-tune"]
  G --> I
  H --> I
```

**TL;DR:** ViT proved pure self-attention — no convolutions — can match or beat CNNs on images when data is large enough. Swin fixed ViT scaling with windowed attention, making transformers practical for detection and segmentation. CLIP put image and text encoders in shared embedding space, enabling zero-shot classification. DINOv2 learned strong visual features from images alone through self-distillation. Hybrid architectures like ConvNeXt blurred CNN-transformer boundary. SAM made segmentation promptable and universal. Era of training one model per task is ending. Modern vision uses foundation models you adapt, not architectures you build from scratch.

## The Moment Everything Changed

Long time, convolutions felt right for images. Locality, translation equivariance — physical sense. Then results piled up. ViT beat CNNs on ImageNet. Swin Transformer dominated detection and segmentation benchmarks. CLIP did zero-shot classification competitive with fully supervised models. DINOv2 learned features from raw images that transferred almost anywhere. Evidence got too strong to ignore.

## Vision Transformer: An Image Is Worth 16×16 Words

For decades, assumption was simple: images need convolutions. Local connectivity, weight sharing, hierarchical receptive fields — standard tools for spatial data. In 2020, Dosovitskiy and colleagues at Google Brain asked heretical question: what if we use no convolutions at all? What if transformer crushing NLP benchmarks goes straight onto images?

Problem: transformers eat token sequences, and images are not sequences. Image is 2D pixel grid. A 224×224 RGB image has 150,528 values. Feed each pixel as token, attention matrix becomes 50,176 × 50,176 — about 2.5 billion entries. Not workable.

### Patch Embedding — Turning Images Into Sequences

Fix: treat patches, not pixels, as tokens. Chop image into non-overlapping patches. Each patch becomes token. Like cutting photo into small squares, then reading left-to-right, top-to-bottom like sentence.

Take 224×224 image. Divide into 16×16 patches. Result: 14×14 grid — 196 patches total. Each patch is 16 × 16 × 3 = 768 values for RGB. Flatten patch into vector, run linear projection, get D-dimensional embedding. Now you have 196 tokens, each representing one image patch.

```text
  ViT: Image → Sequence of Patch Tokens
  ────────────────────────────────────────

  224×224 image, 16×16 patches:

  ┌────┬────┬────┬────┬─ ─ ─┬────┐
  │ P₁ │ P₂ │ P₃ │ P₄ │     │P₁₄│   Each patch: 16×16×3 = 768 values
  ├────┼────┼────┼────┤     ├────┤
  │P₁₅│P₁₆│P₁₇│P₁₈│     │P₂₈│   → flatten → linear projection
  ├────┼────┼────┼────┤     ├────┤
  │    │    │    │    │     │    │   → 196 tokens of dimension D
  ┆    ┆    ┆    ┆    ┆     ┆    ┆
  ├────┼────┼────┼────┤     ├────┤
  │    │    │    │    │     │P₁₉₆│
  └────┴────┴────┴────┴─ ─ ─┴────┘

  Sequence: [CLS, P₁, P₂, P₃, ... P₁₉₆]  +  positional embeddings
                ↓
         Standard Transformer Encoder
         (multi-head self-attention + MLP)
                ↓
         [CLS] output → classification head
```

Two more pieces matter. First, **positional embeddings** — learned vectors added to each patch token to tell model where patch lives in image. Without them, transformer cannot know patch 1 is top-left and patch 196 is bottom-right; it sees unordered bag of patches. ViT uses learned 1D positional embeddings, not sinusoidal encodings from NLP transformers, and they work well. Model infers 2D spatial structure from data.

Second, special **[CLS] token** is prepended to sequence, borrowed from BERT. This token attends with all 196 patches and aggregates whole-image information. After final transformer layer, [CLS] output goes to classification head. Model says: "summary of this image lives here."

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A 224 by 224 image is cut into a 14 by 14 grid of 16 by 16 patches. 196 patches of 768 values are projected to D dims, a CLS token is added to make 197 tokens, position embeddings are added, the Transformer encoder runs, and the CLS output goes to the class head."><title>A 224 by 224 image is cut into a 14 by 14 grid of 16 by 16 patches. 196 patches of 768 values are projected to D dims, a CLS token is added to make 197 tokens, position embeddings are added, the Transformer encoder runs, and the CLS output goes to the class head.</title><desc>Each 16×16 patch becomes one token: 196 patch tokens plus [CLS] give 197 tokens, and only the [CLS] output is used to classify.</desc>
<defs><marker id="b0906a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">224×224×3 image</text>
<rect class="bx" x="20" y="44" width="112" height="112"/>
<line class="gr" x1="28" y1="44" x2="28" y2="156"/>
<line class="gr" x1="20" y1="52" x2="132" y2="52"/>
<line class="gr" x1="36" y1="44" x2="36" y2="156"/>
<line class="gr" x1="20" y1="60" x2="132" y2="60"/>
<line class="gr" x1="44" y1="44" x2="44" y2="156"/>
<line class="gr" x1="20" y1="68" x2="132" y2="68"/>
<line class="gr" x1="52" y1="44" x2="52" y2="156"/>
<line class="gr" x1="20" y1="76" x2="132" y2="76"/>
<line class="gr" x1="60" y1="44" x2="60" y2="156"/>
<line class="gr" x1="20" y1="84" x2="132" y2="84"/>
<line class="gr" x1="68" y1="44" x2="68" y2="156"/>
<line class="gr" x1="20" y1="92" x2="132" y2="92"/>
<line class="gr" x1="76" y1="44" x2="76" y2="156"/>
<line class="gr" x1="20" y1="100" x2="132" y2="100"/>
<line class="gr" x1="84" y1="44" x2="84" y2="156"/>
<line class="gr" x1="20" y1="108" x2="132" y2="108"/>
<line class="gr" x1="92" y1="44" x2="92" y2="156"/>
<line class="gr" x1="20" y1="116" x2="132" y2="116"/>
<line class="gr" x1="100" y1="44" x2="100" y2="156"/>
<line class="gr" x1="20" y1="124" x2="132" y2="124"/>
<line class="gr" x1="108" y1="44" x2="108" y2="156"/>
<line class="gr" x1="20" y1="132" x2="132" y2="132"/>
<line class="gr" x1="116" y1="44" x2="116" y2="156"/>
<line class="gr" x1="20" y1="140" x2="132" y2="140"/>
<line class="gr" x1="124" y1="44" x2="124" y2="156"/>
<line class="gr" x1="20" y1="148" x2="132" y2="148"/>
<rect class="bxa" x="20" y="44" width="8" height="8"/>
<text class="s" x="20" y="176">14 × 14 = 196</text>
<text class="s m" x="20" y="194">patches of 16×16</text>
<text class="s m" x="20" y="212">16×16×3 = 768</text>
<path class="la" d="M134,60 H166" marker-end="url(#b0906a)"/>
<text class="s m" x="372" y="24">shape</text>
<rect class="bx" x="170" y="40" width="190" height="30" rx="4"/><text class="s" x="265" y="60" text-anchor="middle">cut + flatten</text><text class="mono s" x="372" y="60">(196, 768)</text>
<rect class="bx" x="170" y="86" width="190" height="30" rx="4"/><text class="s" x="265" y="106" text-anchor="middle">linear projection</text><text class="mono s" x="372" y="106">(196, D)</text>
<rect class="bx" x="170" y="132" width="190" height="30" rx="4"/><text class="s" x="265" y="152" text-anchor="middle">prepend [CLS]</text><text class="mono s" x="372" y="152">(197, D)</text>
<rect class="bx" x="170" y="178" width="190" height="30" rx="4"/><text class="s" x="265" y="198" text-anchor="middle">+ learned position</text><text class="mono s" x="372" y="198">(197, D)</text>
<rect class="bxa" x="170" y="224" width="190" height="30" rx="4"/><text class="s" x="265" y="244" text-anchor="middle">Transformer encoder</text><text class="mono s" x="372" y="244">(197, D)</text>
<rect class="bxo" x="170" y="270" width="190" height="30" rx="4"/><text class="s" x="265" y="290" text-anchor="middle">[CLS] out → head</text><text class="mono s" x="372" y="290">(D,)</text>
<path class="la" d="M265,70 V84" marker-end="url(#b0906a)"/>
<path class="la" d="M265,116 V130" marker-end="url(#b0906a)"/>
<path class="la" d="M265,162 V176" marker-end="url(#b0906a)"/>
<path class="la" d="M265,208 V222" marker-end="url(#b0906a)"/>
<path class="la" d="M265,254 V268" marker-end="url(#b0906a)"/>
</svg>
<figcaption>Each 16×16 patch becomes one token: 196 patch tokens plus [CLS] give 197 tokens, and only the [CLS] output is used to classify.</figcaption>
</figure>

### Why It Works (When It Has Enough Data)

Critical ViT insight: CNNs have strong **inductive biases** baked in. Locality: pixel relates most to nearby pixels. Translation equivariance: cat in top-left should be processed same way as cat in bottom-right. These assumptions give CNNs head start. They do not need to learn nearby pixels are correlated — architecture already knows.

ViT has almost none of these priors. It starts from blank slate. Every patch can attend to every other patch from layer one. Model must learn locality, spatial relationships, and feature hierarchies entirely from data. On small datasets, CNNs crush it. Original paper says this plainly: trained on ImageNet-1k alone (1.28 million images), ViT underperforms ResNets.

Give it enough data — ImageNet-21k (14M images) or JFT-300M (300M images) — and story flips. Lack of inductive bias becomes strength. Model is not boxed in by architectural assumptions about which relationships matter. It learns distant attention when useful, local focus when useful, and whatever feature hierarchy data demands. With enough examples, ViT surpasses CNNs on same benchmarks.

#### The Quadratic Problem

Self-attention computes N×N attention matrix, where N is token count. For ViT with 196 patches, matrix is 196×196 — manageable. But a 1024×1024 image with 16×16 patches gives 4,096 tokens and 4096×4096 attention matrix. Double image resolution, attention cost quadruples. This quadratic scaling is ViT's core limit. Swin Transformer exists because of it.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Attention matrix entries on a log scale. One Swin 7 by 7 window: 2,401. ViT on 224 images: 38,416. ViT on 1024 images: about 16.8 million. 224 pixels as tokens: about 2.5 billion."><title>Attention matrix entries on a log scale. One Swin 7 by 7 window: 2,401. ViT on 224 images: 38,416. ViT on 1024 images: about 16.8 million. 224 pixels as tokens: about 2.5 billion.</title><desc>Attention cost grows with tokens squared: patches make ViT workable at 224, but 1024 images reach millions of entries, while a Swin window stays fixed.</desc>
<text class="h" x="20" y="24">Attention matrix size, N × N</text>
<text class="s m" x="20" y="42">log scale: each tick is 100×</text>
<text class="s" x="20" y="70">Swin window 7×7</text><text class="mono s m" x="20" y="86">49² = 2,401</text>
<rect class="bxo" x="200" y="66" width="48" height="20"/>
<text class="s" x="20" y="120">ViT, 224 image</text><text class="mono s m" x="20" y="136">196² = 38,416</text>
<rect class="bxa" x="200" y="116" width="90" height="20"/>
<text class="s" x="20" y="170">ViT, 1024 image</text><text class="mono s m" x="20" y="186">4,096² ≈ 16.8 M</text>
<rect class="bxw" x="200" y="166" width="183" height="20"/>
<text class="s" x="20" y="220">224 pixels as tokens</text><text class="mono s m" x="20" y="236">50,176² ≈ 2.5 B</text>
<rect class="bxw" x="200" y="216" width="259" height="20"/>
<line class="ln" x1="200" y1="250" x2="460" y2="250"/>
<line class="ln" x1="200" y1="250" x2="200" y2="255"/><text class="s m" x="200" y="270" text-anchor="middle">10²</text>
<line class="ln" x1="270" y1="250" x2="270" y2="255"/><text class="s m" x="270" y="270" text-anchor="middle">10⁴</text>
<line class="ln" x1="340" y1="250" x2="340" y2="255"/><text class="s m" x="340" y="270" text-anchor="middle">10⁶</text>
<line class="ln" x1="410" y1="250" x2="410" y2="255"/><text class="s m" x="410" y="270" text-anchor="middle">10⁸</text>
</svg>
<figcaption>Attention cost grows with tokens squared: patches make ViT workable at 224, but 1024 images reach millions of entries, while a Swin window stays fixed.</figcaption>
</figure>

## Swin Transformer: Making Vision Transformers Practical

ViT proved transformers can work for vision. But real-world use had two big problems. First, quadratic attention cost made high-resolution images impractical. Second, it produced single-scale feature map — all tokens at same resolution. CNNs naturally produce multi-scale features, like ResNet /4, /8, /16, /32 maps. Detection and segmentation need that to find both tiny and large objects.

Swin Transformer (Liu et al., 2021) fixed both problems with two ideas that now feel inevitable: windowed attention and hierarchical feature maps.

### Windowed Attention — From Global to Local

Instead of letting every patch attend across whole image, Swin restricts attention to local windows. Split feature map into non-overlapping windows, say 7×7 patches. Self-attention runs inside each window independently. A 49-token window gives 49×49 attention matrix — same size no matter how large full image gets. Complexity drops from quadratic in image size to linear.

But now global context is gone. Patches in one window cannot see neighboring window. Fix: **shifted windows**. In alternating layers, window grid shifts by half window width. Patches separated in one layer share window in next layer, creating cross-window information flow.

```text
  Swin Transformer: Shifted Window Attention
  ────────────────────────────────────────────

  Layer L: Regular Windows         Layer L+1: Shifted Windows
  ┌─────────┬─────────┐           ┌────┬──────────┬────┐
  │         │         │           │    │          │    │
  │  Win 1  │  Win 2  │           │    │  Win A   │    │
  │         │         │           │    │          │    │
  ├─────────┼─────────┤    →      ├────┼──────────┼────┤
  │         │         │           │    │          │    │
  │  Win 3  │  Win 4  │           │    │  Win B   │    │
  │         │         │           │    │          │    │
  └─────────┴─────────┘           └────┴──────────┴────┘

  Patches at window boundaries in Layer L
  become window-interior in Layer L+1.
  Information flows across the entire image
  over successive layers.
```

Building analogy: regular windowed attention lets people talk only inside room. Shifted windows move walls. People separated before end up in same room and carry old information with them.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Two 8 by 8 patch grids. Layer L has four 4 by 4 windows; two marked patches sit in different windows. Layer L+1 shifts the window grid by 2 patches; the same two patches now share the center window."><title>Two 8 by 8 patch grids. Layer L has four 4 by 4 windows; two marked patches sit in different windows. Layer L+1 shifts the window grid by 2 patches; the same two patches now share the center window.</title><desc>Shifting the windows by half a window puts neighbors that were split by a border into one window, so information crosses windows layer by layer.</desc>
<text class="h" x="30" y="24">Layer L</text>
<text class="h" x="280" y="24">Layer L+1: shift by 2</text>
<rect class="bx" x="30" y="50" width="160" height="160"/>
<rect class="bx" x="280" y="50" width="160" height="160"/>
<line class="gr" x1="50" y1="50" x2="50" y2="210"/>
<line class="gr" x1="30" y1="70" x2="190" y2="70"/>
<line class="gr" x1="70" y1="50" x2="70" y2="210"/>
<line class="gr" x1="30" y1="90" x2="190" y2="90"/>
<line class="gr" x1="90" y1="50" x2="90" y2="210"/>
<line class="gr" x1="30" y1="110" x2="190" y2="110"/>
<line class="gr" x1="110" y1="50" x2="110" y2="210"/>
<line class="gr" x1="30" y1="130" x2="190" y2="130"/>
<line class="gr" x1="130" y1="50" x2="130" y2="210"/>
<line class="gr" x1="30" y1="150" x2="190" y2="150"/>
<line class="gr" x1="150" y1="50" x2="150" y2="210"/>
<line class="gr" x1="30" y1="170" x2="190" y2="170"/>
<line class="gr" x1="170" y1="50" x2="170" y2="210"/>
<line class="gr" x1="30" y1="190" x2="190" y2="190"/>
<line class="gr" x1="300" y1="50" x2="300" y2="210"/>
<line class="gr" x1="280" y1="70" x2="440" y2="70"/>
<line class="gr" x1="320" y1="50" x2="320" y2="210"/>
<line class="gr" x1="280" y1="90" x2="440" y2="90"/>
<line class="gr" x1="340" y1="50" x2="340" y2="210"/>
<line class="gr" x1="280" y1="110" x2="440" y2="110"/>
<line class="gr" x1="360" y1="50" x2="360" y2="210"/>
<line class="gr" x1="280" y1="130" x2="440" y2="130"/>
<line class="gr" x1="380" y1="50" x2="380" y2="210"/>
<line class="gr" x1="280" y1="150" x2="440" y2="150"/>
<line class="gr" x1="400" y1="50" x2="400" y2="210"/>
<line class="gr" x1="280" y1="170" x2="440" y2="170"/>
<line class="gr" x1="420" y1="50" x2="420" y2="210"/>
<line class="gr" x1="280" y1="190" x2="440" y2="190"/>
<path class="la" d="M110,50 V210 M30,130 H190"/>
<rect class="la" x="30" y="50" width="160" height="160"/>
<text class="s ac" x="36" y="66">1</text><text class="s ac" x="116" y="66">2</text>
<text class="s ac" x="36" y="146">3</text><text class="s ac" x="116" y="146">4</text>
<path class="la" d="M320,50 V210 M400,50 V210 M280,90 H440 M280,170 H440"/>
<rect class="la" x="280" y="50" width="160" height="160"/>
<rect class="bxa" x="320" y="90" width="80" height="80"/>
<text class="s ac" x="326" y="106">A</text>
<circle class="fa" cx="100" cy="120" r="6"/><circle class="fa" cx="120" cy="120" r="6"/>
<circle class="fa" cx="350" cy="120" r="6"/><circle class="fa" cx="370" cy="120" r="6"/>
<text class="s wa" x="30" y="232">dots: different</text>
<text class="s wa" x="30" y="248">windows, no talk</text>
<text class="s ok" x="280" y="232">dots: same window A,</text>
<text class="s ok" x="280" y="248">attention links them</text>
<text class="s m" x="30" y="276">window = 4×4 patches here (7×7 in Swin)</text>
</svg>
<figcaption>Shifting the windows by half a window puts neighbors that were split by a border into one window, so information crosses windows layer by layer.</figcaption>
</figure>

### Hierarchical Feature Maps

Second innovation: Swin builds multi-scale feature maps like CNN. It starts with 4×4 patches — small, high-resolution tokens — then progressively merges patches between stages. Adjacent 2×2 patch groups get concatenated and projected down. Spatial resolution halves and channel depth doubles at each stage, producing feature pyramid:

```text
  Stage 1:  56 × 56 tokens, C channels       (1/4 resolution)
  Stage 2:  28 × 28 tokens, 2C channels      (1/8 resolution)
  Stage 3:  14 × 14 tokens, 4C channels      (1/16 resolution)
  Stage 4:   7 ×  7 tokens, 8C channels      (1/32 resolution)
```

Same multi-scale structure as ResNet. Result: Swin drops straight into existing detection and segmentation frameworks — Feature Pyramid Networks, Mask R-CNN, UPerNet — anywhere CNN backbones were used. Then it beat CNNs on those benchmarks.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Swin builds a pyramid: 56 by 56 tokens with C channels, 28 by 28 with 2C, 14 by 14 with 4C, 7 by 7 with 8C. Patch merging concatenates each 2 by 2 group into 4C and a linear layer maps it to 2C."><title>Swin builds a pyramid: 56 by 56 tokens with C channels, 28 by 28 with 2C, 14 by 14 with 4C, 7 by 7 with 8C. Patch merging concatenates each 2 by 2 group into 4C and a linear layer maps it to 2C.</title><desc>Each stage merges 2×2 tokens into one, so the map halves and channels double, giving the /4 to /32 pyramid detectors expect.</desc>
<defs><marker id="b0906d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0906e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Four stages, like a CNN</text>
<rect class="bxa" x="20" y="40" width="112" height="112"/>
<rect class="bxa" x="172" y="96" width="56" height="56"/>
<rect class="bxa" x="268" y="124" width="28" height="28"/>
<rect class="bxa" x="336" y="138" width="14" height="14"/>
<path class="ln" d="M134,145 H170" marker-end="url(#b0906d)"/>
<path class="ln" d="M230,145 H266" marker-end="url(#b0906d)"/>
<path class="ln" d="M298,145 H334" marker-end="url(#b0906d)"/>
<text class="s" x="76" y="172" text-anchor="middle">56², C</text>
<text class="s" x="200" y="172" text-anchor="middle">28², 2C</text>
<text class="s" x="282" y="172" text-anchor="middle">14², 4C</text>
<text class="s" x="350" y="172" text-anchor="middle">7², 8C</text>
<text class="s m" x="76" y="190" text-anchor="middle">1/4</text>
<text class="s m" x="200" y="190" text-anchor="middle">1/8</text>
<text class="s m" x="282" y="190" text-anchor="middle">1/16</text>
<text class="s m" x="350" y="190" text-anchor="middle">1/32</text>
<text class="s ok" x="392" y="80">same sizes</text>
<text class="s ok" x="392" y="96">as ResNet:</text>
<text class="s ok" x="392" y="112">fits FPN,</text>
<text class="s ok" x="392" y="128">Mask R-CNN</text>
<line class="gr" x1="20" y1="206" x2="460" y2="206"/>
<text class="h" x="20" y="230">Patch merging</text>
<rect class="bx" x="20" y="242" width="24" height="24"/><text class="s" x="32" y="259" text-anchor="middle">C</text>
<rect class="bx" x="44" y="242" width="24" height="24"/><text class="s" x="56" y="259" text-anchor="middle">C</text>
<rect class="bx" x="20" y="266" width="24" height="24"/><text class="s" x="32" y="283" text-anchor="middle">C</text>
<rect class="bx" x="44" y="266" width="24" height="24"/><text class="s" x="56" y="283" text-anchor="middle">C</text>
<path class="la" d="M70,266 H104" marker-end="url(#b0906e)"/>
<text class="s m" x="87" y="258" text-anchor="middle">2×2</text>
<rect class="bx" x="106" y="250" width="110" height="32" rx="4"/><text class="s" x="161" y="271" text-anchor="middle">concat: 4C</text>
<path class="la" d="M216,266 H250" marker-end="url(#b0906e)"/>
<rect class="bxa" x="252" y="250" width="120" height="32" rx="4"/><text class="s" x="312" y="271" text-anchor="middle">linear → 2C</text>
<text class="s m" x="384" y="262">size ÷2,</text>
<text class="s m" x="384" y="278">channels ×2</text>
</svg>
<figcaption>Each stage merges 2×2 tokens into one, so the map halves and channels double, giving the /4 to /32 pyramid detectors expect.</figcaption>
</figure>

Swin became de facto vision backbone for dense prediction tasks. Swin v2 later scaled design to 3 billion parameters and 1536×1536 resolution, proving approach could grow.

## DeiT: Making ViT Practical Without Massive Data

ViT depended on hundreds of millions of training images. Real barrier. Most teams do not have JFT-300M lying around. Facebook Research's DeiT (Data-efficient Image Transformer, Touvron et al., 2021) showed ViT could train effectively on ImageNet-1k alone — with smarter setup.

Key idea: **knowledge distillation**. Train strong CNN teacher, like RegNet. Then train ViT student to match teacher outputs. DeiT adds special **distillation token** beside [CLS] token. [CLS] token trains against ground-truth labels in standard way. Distillation token trains against teacher soft predictions — learning not only answer, but teacher uncertainty across classes.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="DeiT input: CLS token, distillation token, then 196 patch tokens go through the ViT student encoder. The CLS output trains with cross-entropy on the true label. The distillation output trains to match the soft predictions of a CNN teacher such as RegNet."><title>DeiT input: CLS token, distillation token, then 196 patch tokens go through the ViT student encoder. The CLS output trains with cross-entropy on the true label. The distillation output trains to match the soft predictions of a CNN teacher such as RegNet.</title><desc>DeiT adds a distillation token: [CLS] learns from true labels, [DIST] learns from a CNN teacher's soft outputs.</desc>
<defs><marker id="b0906f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0906g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0906h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="64" height="30" rx="4"/><text class="s" x="52" y="50" text-anchor="middle">[CLS]</text>
<rect class="bxo" x="92" y="30" width="64" height="30" rx="4"/><text class="s" x="124" y="50" text-anchor="middle">[DIST]</text>
<rect class="bx" x="164" y="30" width="44" height="30" rx="4"/><text class="s" x="186" y="50" text-anchor="middle">P₁</text>
<rect class="bx" x="214" y="30" width="44" height="30" rx="4"/><text class="s" x="236" y="50" text-anchor="middle">P₂</text>
<text class="s m" x="276" y="50" text-anchor="middle">…</text>
<rect class="bx" x="294" y="30" width="56" height="30" rx="4"/><text class="s" x="322" y="50" text-anchor="middle">P₁₉₆</text>
<rect class="bx" x="20" y="80" width="330" height="34" rx="4"/><text class="s" x="185" y="102" text-anchor="middle">Transformer encoder (ViT student)</text>
<path class="ln" d="M185,60 V78" marker-end="url(#b0906f)"/>
<path class="la" d="M52,114 V146" marker-end="url(#b0906g)"/>
<path class="lo" d="M124,114 C124,132 250,128 250,146" marker-end="url(#b0906h)"/>
<rect class="bxa" x="20" y="148" width="140" height="44" rx="4"/><text class="s" x="90" y="166" text-anchor="middle">CE with</text><text class="s" x="90" y="184" text-anchor="middle">true label</text>
<rect class="bxo" x="180" y="148" width="170" height="44" rx="4"/><text class="s" x="265" y="166" text-anchor="middle">match teacher</text><text class="s" x="265" y="184" text-anchor="middle">soft probs</text>
<rect class="bx" x="370" y="148" width="96" height="44" rx="4"/><text class="s" x="418" y="166" text-anchor="middle">CNN teacher</text><text class="s m" x="418" y="184" text-anchor="middle">RegNet</text>
<path class="ln" d="M370,170 H352" marker-end="url(#b0906f)"/>
<text class="s m" x="20" y="218">hard labels + CNN's soft knowledge</text>
<text class="s ok" x="20" y="236">→ trains on ImageNet-1k alone</text>
</svg>
<figcaption>DeiT adds a distillation token: [CLS] learns from true labels, [DIST] learns from a CNN teacher's soft outputs.</figcaption>
</figure>

Dual supervision — hard labels from dataset plus soft knowledge from CNN — gives ViT student enough signal to learn without 300 million images. Strong data augmentation, like RandAugment, random erasing, Mixup, and CutMix, filled rest. DeiT matched ViT-on-JFT performance using only ImageNet-1k, making vision transformers broadly accessible.

Neat part: CNNs, with strong inductive biases, learn efficiently from limited data. Transformers, with minimal biases, can surpass CNNs when data is huge. DeiT lets CNN inductive biases flow into transformer through distillation. Best of both worlds.

## The Hybrid Question: CNN or Transformer — Or Both?

Once ViT showed pure attention can work for vision, and Swin showed it can scale, obvious question appeared: do we even need to choose between convolutions and attention? Maybe best architecture uses both.

### ConvNeXt — A CNN That Learned From Transformers

ConvNeXt (Liu et al., 2022) completely reframed CNN-vs-transformer debate. Authors started with standard ResNet-50 and modernized it step by step using design ideas from Swin Transformer, measuring impact of each change:

Larger kernels: 7×7 instead of 3×3. Inverted bottleneck blocks: wide → narrow → wide, like transformers' MLP. LayerNorm instead of BatchNorm. GELU instead of ReLU. Fewer activation and normalization layers. "Patchify" stem instead of traditional conv-pool-conv stem.

Result: pure CNN — no attention at all — matching Swin Transformer across classification, detection, and segmentation. ConvNeXt message is blunt: CNN-transformer gap was never mainly about attention versus convolution. It was about training recipes, architectural details, and scaling strategy. Modernize CNN with transformer-era lessons, performance gap disappears.

### CoAtNet and True Hybrids

**CoAtNet** (Dai et al., 2021) takes explicit hybrid approach: use convolution layers early, where local features matter most, then switch to transformer layers later, where global context matters. Intuition: early layers extract edges, textures, and local patterns — convolutions do this efficiently. Later layers reason about distant image parts — attention excels there.

This staged approach gets CNN data efficiency in early layers, where model must learn local patterns anyway, and transformer flexibility in later layers, where global reasoning adds most value. CoAtNet reached state-of-the-art ImageNet results with less data than pure ViT needed.

#### The Real Takeaway

CNN-versus-transformer debate is mostly settled: answer depends on constraints. Need best accuracy and massive data? Pure transformer. Need data efficiency and fast inference? CNN or hybrid. Need drop-in backbone for detection or segmentation? Swin or ConvNeXt. Architecture matters less than training recipe, data, and scale.

## CLIP: When Vision Learned to Read

For most of supervised computer vision history, workflow was simple: collect images, label them at high cost, train model on labels, hope it generalizes. If task changed — from classifying animals to classifying vehicles — you needed new labels and new training run. Each task lived in its own silo.

CLIP (Contrastive Language-Image Pre-training, Radford et al., 2021) broke that pattern. Instead of class labels, CLIP trains on image-caption pairs — 400 million scraped from internet. Example: image of golden retriever on beach paired with caption "a golden retriever playing on a sandy beach." No class taxonomy. No label ontology. Only images and natural-language descriptions.

### The Training Loop

CLIP has two encoders. Image encoder — ViT or ResNet — maps images to vectors. Text encoder — Transformer — maps text to vectors of same dimension. Training is contrastive: take batch of N image-text pairs, compute cosine similarity between every image and every text, push matching pairs on diagonal of N×N matrix together, push non-matching pairs apart.

```text
  CLIP Training
  ─────────────

  Batch of N image-text pairs:

  Image Encoder        Text Encoder
  (ViT-L/14)           (Transformer)
       │                     │
       ▼                     ▼
  [img₁]  [img₂]  [img₃]   [txt₁]  [txt₂]  [txt₃]

  Cosine Similarity Matrix (N × N):

              txt₁    txt₂    txt₃
   img₁  [  0.92    0.11    0.05  ]   ← match
   img₂  [  0.08    0.89    0.13  ]   ← match
   img₃  [  0.04    0.09    0.94  ]   ← match
           ────────────────────────
   Goal: maximize diagonal, minimize off-diagonal
```

Loss is symmetric cross-entropy applied row-wise — for each image, which text matches? — and column-wise — for each text, which image matches? After training, both encoders live in shared embedding space. Images and text describing same thing land near each other.

### Zero-Shot Classification

Here paradigm shifts. Suppose you want to classify images into categories never seen in training — say bird species. Traditional supervised learning needs labeled bird dataset and training run. CLIP needs text descriptions of classes: "a photo of a cardinal," "a photo of a blue jay," "a photo of a robin." Encode text. Encode image. Compute cosine similarities. Highest similarity wins.

```python
# Zero-shot classification with CLIP — no training data needed
import clip, torch
from PIL import Image

model, preprocess = clip.load("ViT-B/32", device="cuda")

image = preprocess(Image.open("mystery_bird.jpg")).unsqueeze(0).to("cuda")
texts = clip.tokenize([
    "a photo of a cardinal",
    "a photo of a blue jay",
    "a photo of a robin"
]).to("cuda")

with torch.no_grad():
    img_emb = model.encode_image(image)
    txt_emb = model.encode_text(texts)
    img_emb /= img_emb.norm(dim=-1, keepdim=True)
    txt_emb /= txt_emb.norm(dim=-1, keepdim=True)
    similarity = (img_emb @ txt_emb.T).softmax(dim=-1)

# similarity might be [0.03, 0.91, 0.06] → blue jay
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Zero-shot CLIP. The bird photo goes through the image encoder; three prompts go through the text encoder. Both embeddings are normalized, multiplied and softmaxed, giving cardinal 0.03, blue jay 0.91, robin 0.06, so the answer is blue jay."><title>Zero-shot CLIP. The bird photo goes through the image encoder; three prompts go through the text encoder. Both embeddings are normalized, multiplied and softmaxed, giving cardinal 0.03, blue jay 0.91, robin 0.06, so the answer is blue jay.</title><desc>For zero-shot classes, write each class as a text prompt; the prompt whose embedding is closest to the image embedding wins.</desc>
<defs><marker id="b0906i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="130" height="34" rx="4"/><text class="s" x="85" y="52" text-anchor="middle">bird photo</text>
<rect class="bxa" x="180" y="30" width="130" height="34" rx="4"/><text class="s" x="245" y="52" text-anchor="middle">image encoder</text>
<rect class="bx" x="340" y="30" width="120" height="34" rx="4"/><text class="mono s" x="400" y="52" text-anchor="middle">img (1, d)</text>
<path class="ln" d="M150,47 H178" marker-end="url(#b0906i)"/>
<path class="ln" d="M310,47 H338" marker-end="url(#b0906i)"/>
<text class="s m" x="20" y="92">"a photo of a …"</text>
<rect class="bx" x="20" y="100" width="130" height="24" rx="4"/><text class="s" x="85" y="117" text-anchor="middle">cardinal</text>
<rect class="bx" x="20" y="130" width="130" height="24" rx="4"/><text class="s" x="85" y="147" text-anchor="middle">blue jay</text>
<rect class="bx" x="20" y="160" width="130" height="24" rx="4"/><text class="s" x="85" y="177" text-anchor="middle">robin</text>
<rect class="bxa" x="180" y="100" width="130" height="84" rx="4"/><text class="s" x="245" y="146" text-anchor="middle">text encoder</text>
<path class="ln" d="M150,112 H178" marker-end="url(#b0906i)"/>
<path class="ln" d="M150,142 H178" marker-end="url(#b0906i)"/>
<path class="ln" d="M150,172 H178" marker-end="url(#b0906i)"/>
<rect class="bx" x="340" y="100" width="120" height="84" rx="4"/><text class="mono s" x="400" y="146" text-anchor="middle">txt (3, d)</text>
<path class="ln" d="M310,142 H338" marker-end="url(#b0906i)"/>
<path class="ln" d="M400,64 V72 H470 V214 H462" marker-end="url(#b0906i)"/>
<path class="ln" d="M400,184 V198" marker-end="url(#b0906i)"/>
<rect class="bxa" x="340" y="200" width="120" height="44" rx="4"/><text class="mono s" x="400" y="218" text-anchor="middle">norm, img@txtᵀ</text><text class="mono s" x="400" y="236" text-anchor="middle">softmax</text>
<text class="s m" x="20" y="200">softmax scores</text>
<text class="s" x="20" y="222">cardinal</text><rect class="bx" x="110" y="211" width="6" height="14"/><text class="mono s m" x="124" y="222">0.03</text>
<text class="s" x="20" y="250">blue jay</text><rect class="bxo" x="110" y="239" width="164" height="14"/><text class="mono s ok" x="282" y="250">0.91</text>
<text class="s" x="20" y="278">robin</text><rect class="bx" x="110" y="267" width="11" height="14"/><text class="mono s m" x="129" y="278">0.06</text>
<text class="s ok" x="340" y="272">→ blue jay</text>
<text class="s m" x="340" y="290">no training</text>
</svg>
<figcaption>For zero-shot classes, write each class as a text prompt; the prompt whose embedding is closest to the image embedding wins.</figcaption>
</figure>

CLIP zero-shot accuracy on ImageNet competes with fully supervised ResNet-50 trained on 1.28 million labeled ImageNet images. Model that never saw ImageNet labels ends up in same ballpark as model trained specifically on ImageNet. Wild result.

### Why CLIP Became the Foundation of Everything

CLIP influence goes far beyond classification. Its text encoder became language-understanding backbone of Stable Diffusion. Its image encoder — or Google's improved SigLIP variant, which swaps softmax loss for more scalable sigmoid loss — serves as vision backbone for multimodal LLMs like LLaVA and GPT-4V. Its contrastive framework inspired open-vocabulary object detection and visual search in vector databases. Understand CLIP, and you understand foundation of modern vision-language AI.

#### Prompt Engineering for Vision

CLIP is sensitive to class phrasing. "A photo of a dog" works much better than "dog" alone, because training data was image-caption pairs, not single-word labels. For better accuracy, average embeddings from multiple prompt templates: "a photo of a dog," "a picture of a dog," "a bright photo of a dog." Serious CLIP deployments usually use this prompt ensemble trick.

## DINOv2: Vision Without Words

CLIP needs image-text pairs. 400 million of them. That means heavy internet scraping and many assumptions about caption quality. Question: can you learn equally strong visual features from images alone — no captions, no labels, only raw pixels?

That is DINOv2 (Oquab et al., Meta, 2023). It learns visual representations through **self-distillation** — teacher-student setup where teacher is slowly updated copy of student.

### How Self-Distillation Works

Take image. Create multiple augmented views — different crops, scales, color distortions. Feed some views to student network and other, often larger and less distorted, views to teacher network. Student job: produce embeddings matching teacher embeddings for same image despite different views. Teacher weights update as exponential moving average (EMA) of student weights. Slow change gives stable target.

```text
  DINOv2: Self-Distillation
  ──────────────────────────

  Same image, different augmented views:

  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │ Global   │  │ Global   │  │  Local   │  │  Local   │
  │ crop 1   │  │ crop 2   │  │  crop 1  │  │  crop 2  │
  │ (large)  │  │ (large)  │  │ (small)  │  │ (small)  │
  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
  │ Teacher │   │ Teacher │   │ Student │   │ Student │
  │ (EMA)   │   │ (EMA)   │   │         │   │         │
  └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘
       │              │              │              │
       └──────┬───────┘              └──────┬───────┘
              │                             │
              ▼                             ▼
        Teacher outputs              Student outputs
              │                             │
              └──── consistency loss ────────┘

  Teacher weights = slow EMA of student weights
  No labels anywhere in this process
```

Model converges because teacher slow updates create stable learning signal — student keeps chasing smoothed version of its own improving representations. Over time, features settle into rich, semantically meaningful embeddings. DINOv2 trained on curated dataset of 142 million images, LVD-142M, with no labels at all.

### Why DINOv2 Matters

DINOv2 features are remarkably general. Freeze backbone, add linear layer on top, and you get strong performance on image classification, semantic segmentation, depth estimation, and instance retrieval — all without fine-tuning backbone. Closest thing we have to universal vision feature extractor.

DINOv2 especially shines on **dense prediction tasks** — segmentation, depth, surface normal estimation. CLIP, trained on image-level alignment with text, produces features tuned for understanding what is in image. DINOv2, trained on view consistency across spatial crops, preserves fine-grained spatial information telling you where things are. They are complementary. With no labeled data, use CLIP for text-related tasks and DINOv2 for spatial tasks.

## SAM: Segment Anything

SAM (Segment Anything Model, Kirillov et al., Meta, 2023) applies foundation-model philosophy directly to segmentation. Goal: one model that can segment any object in any image, prompted by point click, bounding box, or even text description.

Architecture has three pieces. Heavyweight **ViT image encoder** processes image once and produces dense feature map. Lightweight **prompt encoder** converts user prompts — points, boxes, masks — into embeddings. Lightweight **mask decoder** combines image features with prompt embeddings to predict segmentation masks. Image encoder runs once per image. Prompt encoder and mask decoder are fast enough for interactive use.

```text
  SAM Architecture
  ────────────────

  Input Image ──→ ViT Image Encoder ──→ Image Features (computed once)
                                              │
  User Prompt ──→ Prompt Encoder ──→ ─────────┤
  (point/box/mask)                             │
                                               ▼
                                        Mask Decoder
                                               │
                                               ▼
                                      Segmentation Mask(s)
                                      + confidence scores

  Image encoder: expensive, runs once
  Prompt + decoder: cheap, runs per interaction
```

SAM trained on SA-1B dataset — 11 million images with more than 1.1 billion masks, largest segmentation dataset ever created. Dataset was generated semi-automatically using SAM itself in data-engine loop. Result: zero-shot segmentation that works across domains — medical images, satellite photos, microscopy, everyday scenes — without domain-specific training.

SAM represents philosophical shift. Traditional segmentation models learn specific categories like person, car, tree. SAM learns objectness as concept — anything that looks like distinct thing in image. You do not specify class name. You specify target by pointing at it. Fundamentally different interface.

## The Foundation Model Paradigm

Step back from individual models and pattern appears. Modern vision has converged on two-phase paradigm that would have looked bizarre decade ago:

**Phase 1: Pre-train broadly.** Train massive model on massive dataset using general-purpose objective. CLIP uses contrastive image-text matching. DINOv2 uses self-distillation. SAM uses promptable segmentation. Model learns rich, transferable representations.

**Phase 2: Adapt cheaply.** Take pre-trained backbone and adapt it to specific task. Maybe add linear head for linear probing, fine-tune a few layers, or use model zero-shot. Key point: you should not need to train vision backbone from scratch again. Heavy lifting happens once, then whole community shares it.

```text
  The Foundation Model Paradigm
  ──────────────────────────────

  Before (2012-2020):
  ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ Task A   │    │ Task B   │    │ Task C   │
  │ Dataset  │    │ Dataset  │    │ Dataset  │
  │ Model    │    │ Model    │    │ Model    │
  │ Training │    │ Training │    │ Training │
  └──────────┘    └──────────┘    └──────────┘
  Each task: train from scratch or fine-tune ImageNet model

  Now (2021+):
                ┌─────────────────────┐
                │  Foundation Model   │
                │  (CLIP / DINOv2 /   │
                │   SAM / SigLIP)     │
                │  Pre-trained once   │
                └──────┬──────────────┘
                       │
            ┌──────────┼──────────┐
            ▼          ▼          ▼
       ┌─────────┐ ┌─────────┐ ┌─────────┐
       │ Task A  │ │ Task B  │ │ Task C  │
       │ Linear  │ │ Fine-   │ │ Zero-   │
       │ probe   │ │ tune    │ │ shot    │
       └─────────┘ └─────────┘ └─────────┘
  Adapt the foundation — don't rebuild it
```

Why this works so well is still not fully settled. Main theory: large-scale pre-training on diverse data forces model to learn general visual concepts — edges, textures, shapes, objects, scenes, spatial relationships — instead of task-specific shortcuts. But honest answer is simpler: nobody fully understands why representations from self-distillation or contrastive learning transfer so well across wildly different downstream tasks.

## When to Reach for What

Practical engineer question is not "which architecture is theoretically best?" It is "which model do I grab for this problem?" Here is how landscape maps to real decisions:

| **Scenario** | **Reach For** | **Why** |
|---|---|---|
| Classify images, no labeled data | CLIP zero-shot | Describe classes in text, compare embeddings |
| Classify images, some labeled data | DINOv2 or CLIP backbone + linear probe | Frozen foundation features + thin task head |
| Object detection or segmentation backbone | Swin Transformer or ConvNeXt | Multi-scale features, plug into FPN/Mask R-CNN |
| Interactive or zero-shot segmentation | SAM | Point/box prompts, works across domains |
| Visual search by text query | CLIP/SigLIP embeddings + vector DB | Images and text in the same embedding space |
| Dense prediction (depth, normals) | DINOv2 backbone + task head | Best spatial features without labels |
| Fast inference on edge/mobile | EfficientViT or MobileNetV3 | Designed for low latency and small memory |
| Maximum accuracy, large dataset | ViT-Large or ViT-Giant, fine-tuned | Pure transformers scale best with data |
| Limited data, need quick results | ConvNeXt or DeiT | CNN inductive bias or distillation helps |

## The Interview Lens

Modern vision shows up constantly in senior ML interviews. Questions separating candidates are not about memorizing architectures. They are about understanding trade-offs. These are threads interviewers pull on:

**ViT vs. CNN inductive bias.** ViT underperforms CNNs on small datasets because CNNs have locality and translation equivariance baked in. They do not need to learn nearby pixels are related. ViT must learn that from scratch, which costs data. But when data is abundant, those same inductive biases can become constraints limiting what model can learn.

**Attention complexity.** ViT self-attention is O(N²) in number of patches. Swin windowed attention is O(N) with respect to image size, or O(M²) per window where M is fixed. That is why Swin can handle high-resolution images where vanilla ViT cannot. This is not abstract theory. It directly determines what resolution production system can process.

**Supervised vs. self-supervised vs. contrastive.** Traditional ImageNet training is supervised — you need 1.28 million labeled images. CLIP is contrastive — you need image-text pairs but no class labels. DINOv2 is self-supervised — you need images and nothing else. Each paradigm produces features with different strengths. Supervised features optimize for labeled task. CLIP features capture language-aligned semantics. DINOv2 features preserve spatial structure. Knowing when each fits shows depth.

**The foundation model trade-off.** Do not fine-tune whole backbone for every task because catastrophic forgetting can destroy general features. Linear probing preserves them but limits adaptation. Practical answer usually sits in middle: fine-tune last few layers, or use adapters, or use LoRA. Interviewers want understanding of this spectrum from linear probing to full fine-tuning, and when each choice makes sense.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three ways to adapt a foundation backbone. Linear probe: all layers frozen, only the head trains. Middle: train the last layers, adapters or LoRA. Full fine-tune: every layer trains. Left keeps general features but adapts least; right adapts most but may forget."><title>Three ways to adapt a foundation backbone. Linear probe: all layers frozen, only the head trains. Middle: train the last layers, adapters or LoRA. Full fine-tune: every layer trains. Left keeps general features but adapts least; right adapts most but may forget.</title><desc>The more of the backbone you train, the more it adapts and the more it risks forgetting general features; the middle is the usual answer.</desc>
<rect class="bx" x="20" y="14" width="16" height="12"/><text class="s" x="42" y="25">frozen</text>
<rect class="bxa" x="110" y="14" width="16" height="12"/><text class="s" x="132" y="25">trained</text>
<rect class="bxa" x="50" y="44" width="80" height="22" rx="3"/><text class="s" x="90" y="60" text-anchor="middle">head</text>
<rect class="bx" x="50" y="72" width="80" height="22" rx="3"/>
<rect class="bx" x="50" y="98" width="80" height="22" rx="3"/>
<rect class="bx" x="50" y="124" width="80" height="22" rx="3"/>
<rect class="bx" x="50" y="150" width="80" height="22" rx="3"/>
<rect class="bxa" x="200" y="44" width="80" height="22" rx="3"/><text class="s" x="240" y="60" text-anchor="middle">head</text>
<rect class="bxa" x="200" y="72" width="80" height="22" rx="3"/>
<rect class="bxa" x="200" y="98" width="80" height="22" rx="3"/>
<rect class="bx" x="200" y="124" width="80" height="22" rx="3"/>
<rect class="bx" x="200" y="150" width="80" height="22" rx="3"/>
<rect class="bxa" x="350" y="44" width="80" height="22" rx="3"/><text class="s" x="390" y="60" text-anchor="middle">head</text>
<rect class="bxa" x="350" y="72" width="80" height="22" rx="3"/>
<rect class="bxa" x="350" y="98" width="80" height="22" rx="3"/>
<rect class="bxa" x="350" y="124" width="80" height="22" rx="3"/>
<rect class="bxa" x="350" y="150" width="80" height="22" rx="3"/>
<text class="s m" x="90" y="188" text-anchor="middle">backbone</text>
<text class="s m" x="240" y="188" text-anchor="middle">backbone</text>
<text class="s m" x="390" y="188" text-anchor="middle">backbone</text>
<text class="s" x="90" y="212" text-anchor="middle">linear probe</text>
<text class="s" x="240" y="212" text-anchor="middle">last layers/LoRA</text>
<text class="s" x="390" y="212" text-anchor="middle">full fine-tune</text>
<text class="s ok" x="90" y="236" text-anchor="middle">keeps features</text>
<text class="s wa" x="90" y="254" text-anchor="middle">adapts least</text>
<text class="s ac" x="240" y="236" text-anchor="middle">usual choice</text>
<text class="s ok" x="390" y="236" text-anchor="middle">adapts most</text>
<text class="s wa" x="390" y="254" text-anchor="middle">may forget</text>
</svg>
<figcaption>The more of the backbone you train, the more it adapts and the more it risks forgetting general features; the middle is the usual answer.</figcaption>
</figure>

## Recall
1. How does ViT turn a 224×224 image into a token sequence, and what do positional embeddings and the [CLS] token do?
2. Why does ViT lose to CNNs on ImageNet-1k alone but win with ImageNet-21k or JFT-300M?
3. How does Swin make attention cost linear, and how does it still let information cross windows?
4. What is DeiT's distillation token?
5. How does CLIP train, and how does it classify images zero-shot?
6. How does DINOv2 learn without labels, and where does it beat CLIP?
7. What is the two-phase foundation model paradigm?

<details><summary>Answers</summary>

1. It cuts the image into 16×16 patches (14×14 = 196 patches, each 16×16×3 = 768 values), flattens and linearly projects each into a D-dim token. Learned positional embeddings tell the model where each patch is; the [CLS] token aggregates whole-image information and feeds the classification head.
2. CNNs have built-in inductive biases (locality, translation equivariance) that give a head start on small data. ViT must learn these from data; with enough data, the lack of bias becomes a strength because it is not boxed in.
3. It runs attention only inside fixed local windows (e.g. 7×7 = 49 tokens), so cost grows linearly with image size. In alternating layers the window grid shifts by half a window, so patches from different windows end up together.
4. An extra token beside [CLS] that trains against a CNN teacher's soft predictions, while [CLS] trains against ground-truth labels. This lets ViT train well on ImageNet-1k alone.
5. It trains an image encoder and a text encoder on 400 million image-caption pairs with a contrastive loss: matching pairs on the diagonal of the N×N cosine similarity matrix are pulled together, others pushed apart. For zero-shot, encode text prompts like "a photo of a blue jay", encode the image, and pick the highest similarity.
6. A student matches a teacher's embeddings on different augmented views of the same image; the teacher is a slow EMA of the student. It preserves fine spatial information, so it beats CLIP on dense tasks like segmentation and depth.
7. Phase 1: pre-train a massive model on massive data with a general objective. Phase 2: adapt it cheaply (linear probe, fine-tune a few layers, or zero-shot) instead of training a backbone from scratch.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
