# 252 — Vision Transformer lineage: ViT → DeiT → Swin / PVT / CvT → BEiT → DINOv2 / v3

**Part:** 06 Sequence Models & Transformers > Transformers Beyond Text

**Status:** done

**Started:** 2026-12-21

**Method:** Primary papers → deep read → cross-check numbers → notes → report

## What we are looking at

A vision transformer is the text transformer with one new idea at the door: an image is chopped into patches, each patch is flattened and linearly projected to a token vector, and from then on nothing knows it came from pixels. ViT (Dosovitskiy et al., 2020) showed this works when pretraining data is large. The lineage after it is a sequence of fixes to the two things ViT got wrong in practice: it needed enormous labelled data, and its single-scale token grid was useless as a backbone for detection and segmentation. DeiT fixed the data hunger with distillation and augmentation. Swin, PVT and CvT fixed the shape with hierarchies and local attention. BEiT, DINO, DINOv2 and DINOv3 replaced labels with self-supervision until the pretrained encoder became the product.

This note covers the shared mechanics first (patch embedding, position embeddings, CLS token, attention, encoder block), then walks the lineage, then collects the data-requirement numbers.

## The base recipe

Take an image `x ∈ R^(H×W×C)`. Choose a patch size `P` and cut it into `N = H·W / P²` non-overlapping patches of `P×P×C` pixels. Flatten each patch to a vector of `P²·C` numbers and multiply by a learned matrix `E ∈ R^(P²·C × D)`. The result is `N` patch embeddings of width `D`.

For the canonical 224×224 RGB input with `P = 16`: `N = 14·14 = 196`, each patch has `16·16·3 = 768` numbers, and ViT-B projects them 768 → 768. A 14×14 patch grid gives 256 tokens; a 32×32 patch gives only 49, which is cheaper but loses detail. The token count is the knob that trades resolution for compute.

The projection is often written as a matrix multiply on flattened patches, and implemented as a strided convolution. `nn.Conv2d(3, D, kernel_size=P, stride=P)` is exactly the same function: each output location covers one non-overlapping patch and applies a linear map. timm's `PatchEmbed` is literally that convolution (timm `layers/patch_embed.py`). This is why ViT code often looks convolutional at the first layer and nowhere else.

Two more pieces are added before the encoder:

- A learnable **class token** `[CLS]`, prepended to the sequence, in the spirit of BERT. The output state of this token after the last block is the image representation `y`; a small MLP head (one hidden layer during pretraining, a single linear layer during fine-tuning) turns it into class logits (ViT, arXiv:2010.11929, §3.1).
- **Position embeddings** `E_pos ∈ R^((N+1)×D)`, added elementwise to the token embeddings. ViT uses learned 1D embeddings and reports no significant gain from 2D-aware or sinusoidal variants. Without them self-attention is permutation-invariant and the model sees a bag of patches, not a grid. At higher fine-tuning resolution the pretrained positions are interpolated in 2D.

The encoder is the standard pre-LN transformer block, repeated `L` times: `z' = MSA(LN(z)) + z`, then `z = MLP(LN(z')) + z'`, with a two-layer GELU MLP. In ViT-B: 12 layers, `D = 768`, 12 heads, MLP width 3072, 86M parameters. ViT-L is 24 layers / 1024 / 16 heads / 307M, ViT-H is 32 layers / 1280 / 16 heads / 632M.

Self-attention is where patches interact. For a sequence of `N+1` tokens, each head computes `A = softmax(QKᵀ/√d_h)` with `A ∈ R^((N+1)×(N+1))`, then `AV`. Every patch can read every other patch in the very first layer; there is no locality prior unless the data teaches it. The cost is quadratic in token count, `O(N²·D)`, which is the wall the efficient vision transformers attack.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Inside one ViT encoder block: layer norm then multi-head attention, added back to the input; layer norm then MLP, added back again. The MLP expands D to 4D and back to D. Layer norm comes before each sub-block.">
<defs><marker id="r252a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One encoder block (pre-LN)</text>
<text class="s mono" x="20" y="48">z: 197 × D</text>
<rect class="bx" x="20" y="60" width="140" height="30"/>
<text class="s" x="90" y="80" text-anchor="middle">LayerNorm</text>
<path class="ln" d="M90,90 V104" marker-end="url(#r252a)"/>
<rect class="bxa" x="20" y="108" width="140" height="30"/>
<text class="s" x="90" y="128" text-anchor="middle">multi-head attention</text>
<path class="ln" d="M90,138 V154" marker-end="url(#r252a)"/>
<circle class="bx" cx="90" cy="166" r="11"/>
<text x="90" y="171" text-anchor="middle">+</text>
<path class="ln dash" d="M164,73 H220 V166 H103" marker-end="url(#r252a)"/>
<path class="ln" d="M90,177 V192" marker-end="url(#r252a)"/>
<rect class="bx" x="20" y="196" width="140" height="30"/>
<text class="s" x="90" y="216" text-anchor="middle">LayerNorm</text>
<path class="ln" d="M90,226 V240" marker-end="url(#r252a)"/>
<rect class="bxa" x="20" y="244" width="140" height="30"/>
<text class="s" x="90" y="264" text-anchor="middle">MLP: D → 4D → D</text>
<path class="ln" d="M90,274 V290" marker-end="url(#r252a)"/>
<circle class="bx" cx="90" cy="302" r="11"/>
<text x="90" y="307" text-anchor="middle">+</text>
<path class="ln dash" d="M164,169 H238 V302 H103" marker-end="url(#r252a)"/>
<text class="s mono" x="20" y="336">z' = z + MLP(LN(z + MSA(LN(z))))</text>
<text class="s m" x="262" y="120">A = softmax(QKᵀ/√d)</text>
<text class="s m" x="262" y="140">N × N per head</text>
<text class="s m" x="262" y="160">O(N²·D)</text>
<text class="s m" x="262" y="250">GELU</text>
<text class="s m" x="262" y="270">residual every block</text>
</svg>
<figcaption>The block is unchanged from NLP: norm, attention, add; norm, MLP, add. Only the input construction knows about pixels.</figcaption>
</figure>

## The lineage

### ViT (2020): patches are enough, if you have data

The original result is a statement about scale, not about a new attention mechanism. On ImageNet-1k alone (1.3M images) ViT underperforms comparably sized ResNets, because it lacks locality and translation equivariance. On ImageNet-21k (14M) it matches, and on JFT-300M (303M) it beats them: ViT-H/14 reaches 88.55% top-1 on ImageNet versus 87.54% for BiT-L, while spending 2.5k TPUv3-core-days instead of 9.9k (ViT, Table 2). The paper's scaling study is explicit: ViT-L is *worse* than ViT-B when pretrained on ImageNet, equal on 21k, and better only on JFT (Figure 3). Large scale training trumps inductive bias.

Two observations in the paper became the seed of later work. Attention-distance analysis showed some heads already attend globally in the lowest layers, while others stay local; distance grows with depth. And masked patch prediction as self-supervision gave ViT-B/16 79.9% on ImageNet, better than from scratch but still behind supervised pretraining.

### DeiT (2021): the data-hungry problem, solved without extra data

DeiT trains ViT on ImageNet-1k only and reaches 83.1% top-1 with an 86M ViT-B, in 53 hours of pretraining on one 8-GPU node plus 20 hours of fine-tuning (DeiT, arXiv:2012.12877). Two changes do it: strong augmentation (RandAugment, MixUp, CutMix, random erasing) and a **distillation token**.

The distillation token is a second special token beside `[CLS]`. `[CLS]` is trained against the true label; the distillation token is trained to match the output of a teacher network, usually a convnet such as RegNet. Both tokens interact with the patches through the same self-attention, so the student learns from the teacher's soft/hard predictions through attention rather than through a separate loss on the logits. Hard distillation (argmax labels) beats soft distillation in their ablation, and the class+distillation pair is best. With a RegNetY-16GF teacher and 1000 epochs DeiT-B reaches 85.2% at 384 resolution. DeiT-Ti and DeiT-S are 5M and 22M parameters.

The takeaway: the CNN's inductive bias can be poured into the transformer through a teacher, and then the transformer's capacity does the rest.

### Swin / PVT / CvT (2021): give the column a pyramid

ViT outputs one low-resolution grid, which is wrong for detection and segmentation, and its global attention is quadratic in image size. Three papers fixed this in different ways in the same year.

**Swin Transformer** (Liu et al., arXiv:2103.14030) is the most influential. It starts with 4×4 patches, then builds four stages. Between stages, **patch merging** concatenates each 2×2 group of tokens and projects them down, so resolution halves and width doubles: Swin-T goes 56×56×96 → 28×28×192 → 14×14×384 → 7×7×768. Self-attention runs inside non-overlapping **windows** of 7×7 tokens, and alternate blocks **shift** the window partition by half a window so information crosses window borders; an attention mask handles the padded edges. It uses relative position bias instead of absolute position embeddings (+1.2% top-1 over no position, +0.8% over absolute in Swin-T), global average pooling instead of a CLS token for classification, and its cost is linear in image size. Swin-L reaches 87.3% top-1 on ImageNet-1k (384 resolution), 58.7 box AP / 51.1 mask AP on COCO test-dev, and 53.5 mIoU on ADE20K.

**PVT** (Wang et al., arXiv:2102.12122) is the same pyramid instinct with a plainer block. It has four stages with patch sizes 4, 2, 2, 2 (strides 4/8/16/32), learned position embeddings per stage, and **spatial-reduction attention** (SRA): before the key/value projection, the K/V feature map is reshaped and reduced by a ratio (8, 4, 2, 1 for PVT-S), so attention cost shrinks at high resolution. With a comparable parameter count, RetinaNet + PVT-S gets 40.4 AP on COCO versus 36.3 for RetinaNet + ResNet-50.

**CvT** (Wu et al., arXiv:2103.15808) puts convolutions back in two places: an overlapping convolutional token embedding at the start of each of three stages, and a convolutional projection (depthwise-separable convolution) before attention, with stride 2 on keys and values to cut cost. The convolution gives shift/scale/distortion invariance while attention keeps global context. A neat side effect: with convolutional token embedding, positional encoding can be removed entirely. CvT-W24 pretrained on ImageNet-22k reaches 87.7% top-1.

### BEiT (2021–22): BERT-style pretraining for images

BEiT (Bao et al., arXiv:2106.08254) asks what masked language modeling is for pixels. It first tokenizes an image into discrete visual tokens with a dVAE (the DALL-E tokenizer), then masks patches in blocks, feeds the corrupted image to a ViT encoder, and predicts the visual tokens of the masked positions. The masking is blockwise rather than uniform random; the released recipe masks 75 of 196 patches, about 40%. This is **masked image modeling** (MIM), and it gives a label-free pretraining objective that is a drop-in replacement for supervised pretraining.

Numbers: BEiT-B reaches 83.2% top-1 on ImageNet-1k, versus 81.8% for from-scratch DeiT with the same setup; BEiT-L reaches 86.3% at 384 resolution using only ImageNet-1k, beating ViT-L supervised on ImageNet-22k (85.2%). BEiT also adopts relative position bias and LayerScale for stability.

MAE (He et al., arXiv:2111.06377) is the other half of this branch: mask 75% of patches, encode only the visible ones, and reconstruct pixels with a light decoder. The asymmetric encoder-decoder makes training 3× faster and ViT-H reaches 87.8% on ImageNet-1k. BEiT predicts tokens, MAE predicts pixels; both replaced labels with images.

### DINO → DINOv2 → DINOv3 (2021–2025): the encoder becomes the product

**DINO** (Caron et al., arXiv:2104.14294) is self-distillation with no labels. Two augmented views go through a student and a momentum-updated teacher; the student is trained to match the teacher's sharpened, centered distribution, with multi-crop training. It reached 80.1% linear-probe top-1 with ViT-B and produced features that segment objects without any segmentation training.

**DINOv2** (Oquab et al., arXiv:2304.07193) scales that recipe. It combines DINO and iBOT losses (image-level and patch-level self-distillation), adds a KoLeo regularizer, trains a ViT-g/14 with 1.1B parameters on **LVD-142M**, a curated dataset of 142M images assembled from uncurated sources, and distills the giant into smaller models. The point is not a classifier: the frozen features transfer to classification, segmentation, depth and retrieval, often beating OpenCLIP without fine-tuning.

**DINOv3** (Siméoni et al., arXiv:2508.10104, 2025) scales again and fixes a known failure. Training bigger models longer degraded the dense feature maps; **Gram anchoring** keeps the patch-level Gram matrix close to an earlier teacher, preserving local structure while the global objective improves. The teacher is a ViT-7B: 6.7B parameters, 40 blocks, patch 16, width 4096, 32 heads, SwiGLU, 4 register tokens, and axial RoPE instead of learned positions. Pretraining uses **LVD-1689M**, 1,689M images (about 1.7B). The family is distilled to ViT-B/L and ConvNeXt variants. Frozen DINOv3 features set state of the art on dense tasks (detection, segmentation, depth) without fine-tuning the backbone.

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="Timeline of the vision transformer lineage. 2020 ViT: patches plus a transformer trained at JFT scale. 2021 DeiT: distillation token on ImageNet-1k. 2021 Swin, PVT, CvT: hierarchical pyramids and local attention. 2021 DINO: self-distillation. 2021 to 2022 BEiT: masked image modeling. 2023 DINOv2: 142 million curated images, frozen features. 2025 DINOv3: 1.7 billion images, 7 billion parameters, Gram anchoring.">
<text class="h" x="20" y="22">Lineage at a glance</text>
<path class="ln" d="M120,50 V410"/>
<circle class="fa" cx="120" cy="58" r="5"/>
<circle class="fa" cx="120" cy="116" r="5"/>
<circle class="fa" cx="120" cy="174" r="5"/>
<circle class="fa" cx="120" cy="232" r="5"/>
<circle class="fa" cx="120" cy="290" r="5"/>
<circle class="fa" cx="120" cy="348" r="5"/>
<circle class="fo" cx="120" cy="406" r="5"/>
<text class="s mono m" x="108" y="62" text-anchor="end">2020</text>
<text class="s mono m" x="108" y="120" text-anchor="end">2021</text>
<text class="s mono m" x="108" y="178" text-anchor="end">2021</text>
<text class="s mono m" x="108" y="236" text-anchor="end">2021</text>
<text class="s mono m" x="108" y="294" text-anchor="end">2021</text>
<text class="s mono m" x="108" y="352" text-anchor="end">2023</text>
<text class="s mono m" x="108" y="410" text-anchor="end">2025</text>
<text class="h" x="142" y="62">ViT</text>
<text class="s m" x="142" y="80">patches + transformer, JFT-300M scale</text>
<text class="h" x="142" y="120">DeiT</text>
<text class="s m" x="142" y="138">distillation token, ImageNet-1k only</text>
<text class="h" x="142" y="178">Swin / PVT / CvT</text>
<text class="s m" x="142" y="196">hierarchy, windows, reduced attention</text>
<text class="h" x="142" y="236">DINO</text>
<text class="s m" x="142" y="254">self-distillation, no labels</text>
<text class="h" x="142" y="294">BEiT</text>
<text class="s m" x="142" y="312">masked image modeling, dVAE tokens</text>
<text class="h" x="142" y="352">DINOv2</text>
<text class="s m" x="142" y="370">LVD-142M, 1.1B ViT-g, frozen features</text>
<text class="h" x="142" y="410">DINOv3</text>
<text class="s m" x="142" y="428">LVD-1689M, 7B, Gram anchoring</text>
</svg>
<figcaption>One line from pixels-plus-labels to a frozen, label-free encoder: every step removes a requirement (external data, dense-scale output, labels).</figcaption>
</figure>

## Data requirements

The recurring theme is that the amount of data decides whether the missing inductive bias hurts or helps.

| Model | Pretraining data | Labels | ImageNet top-1 |
|---|---|---|---|
| ViT-B/16 | ImageNet-1k (1.3M) | yes | below comparable ResNet |
| ViT-L/16 | ImageNet-21k (14M) | yes | 85.30 |
| ViT-H/14 | JFT-300M (303M) | yes | 88.55 |
| DeiT-B | ImageNet-1k (1.3M) | yes + teacher | 83.1 (85.2 distilled) |
| Swin-L | ImageNet-1k | yes | 87.3 |
| BEiT-L | ImageNet-1k | no (MIM) | 86.3 (384) |
| MAE ViT-H | ImageNet-1k | no (MIM) | 87.8 |
| DINOv2 ViT-g/14 | LVD-142M | no (self-distill) | frozen features |
| DINOv3 ViT-7B | LVD-1689M | no (self-distill) | frozen features |

Read the first three rows together: the same architecture goes from losing to a ResNet to beating BiT, purely by changing the dataset. Read the DeiT/BEiT rows as the response: if you cannot get 300M labelled images, get more out of 1.3M (distillation) or drop the labels (masked modeling). Read the last two as the destination: no labels at all, and the output is features for every task rather than a single classifier.

<figure class="dg">
<svg viewBox="0 0 480 370" role="img" aria-label="Three pretraining objectives. Supervised: image to encoder to class token to label, needs labels. Masked image modeling: masked image to encoder to decoder to reconstructed tokens or pixels, needs images only. Self-distillation: two views through student and teacher, match the two distributions, needs images only.">
<defs><marker id="r252c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways to pretrain</text>
<text class="h" x="20" y="52">supervised</text>
<rect class="bx" x="20" y="62" width="90" height="28"/>
<text class="s" x="65" y="80" text-anchor="middle">image</text>
<path class="ln" d="M110,76 H128" marker-end="url(#r252c)"/>
<rect class="bxa" x="132" y="62" width="100" height="28"/>
<text class="s" x="182" y="80" text-anchor="middle">encoder</text>
<path class="ln" d="M232,76 H250" marker-end="url(#r252c)"/>
<rect class="bx" x="254" y="62" width="70" height="28"/>
<text class="s" x="289" y="80" text-anchor="middle">CLS</text>
<path class="ln" d="M324,76 H342" marker-end="url(#r252c)"/>
<rect class="bxo" x="346" y="62" width="100" height="28"/>
<text class="s" x="396" y="80" text-anchor="middle">label</text>
<text class="s m" x="20" y="108">needs human labels</text>
<text class="h" x="20" y="146">masked image modeling</text>
<rect class="bxw" x="20" y="156" width="90" height="28"/>
<text class="s" x="65" y="174" text-anchor="middle">40% masked</text>
<path class="ln" d="M110,170 H128" marker-end="url(#r252c)"/>
<rect class="bxa" x="132" y="156" width="100" height="28"/>
<text class="s" x="182" y="174" text-anchor="middle">encoder</text>
<path class="ln" d="M232,170 H250" marker-end="url(#r252c)"/>
<rect class="bxa" x="254" y="156" width="90" height="28"/>
<text class="s" x="299" y="174" text-anchor="middle">decoder</text>
<path class="ln" d="M344,170 H362" marker-end="url(#r252c)"/>
<rect class="bxo" x="366" y="156" width="90" height="28"/>
<text class="s" x="411" y="174" text-anchor="middle">tokens</text>
<text class="s m" x="20" y="202">needs images only; BEiT predicts dVAE tokens, MAE pixels</text>
<text class="h" x="20" y="240">self-distillation</text>
<rect class="bx" x="20" y="250" width="90" height="28"/>
<text class="s" x="65" y="268" text-anchor="middle">view A</text>
<rect class="bx" x="20" y="288" width="90" height="28"/>
<text class="s" x="65" y="306" text-anchor="middle">view B</text>
<path class="ln" d="M110,264 H128" marker-end="url(#r252c)"/>
<path class="ln" d="M110,302 H128" marker-end="url(#r252c)"/>
<rect class="bxa" x="132" y="250" width="100" height="28"/>
<text class="s" x="182" y="268" text-anchor="middle">student</text>
<rect class="bx" x="132" y="288" width="100" height="28"/>
<text class="s" x="182" y="306" text-anchor="middle">teacher (EMA)</text>
<path class="ln" d="M232,264 H250" marker-end="url(#r252c)"/>
<path class="ln" d="M232,302 H250" marker-end="url(#r252c)"/>
<rect class="bxo" x="254" y="274" width="212" height="28"/>
<text class="s" x="360" y="292" text-anchor="middle">match, no labels</text>
<text class="s m" x="20" y="336">needs images only; no reconstruction, no negatives</text>
</svg>
<figcaption>Supervised learning needs labels; masked modeling needs pixels; self-distillation needs only two views of the same image and a teacher that is a moving average of the student.</figcaption>
</figure>

## What the lineage settled

- **The input recipe survived unchanged.** Patchify → linear projection → add positions → prepend CLS → standard encoder. Swin and PVT change the grid between stages and CvT changes the projection, but the token interface is the same.
- **Position handling evolved.** Learned absolute (ViT, PVT) → relative position bias (Swin, BEiT) → removed (CvT) → axial RoPE (DINOv3). The direction is toward positions that generalize across resolutions.
- **The classifier head evolved.** CLS (ViT) → CLS + distillation token (DeiT) → global average pooling (Swin) → prototypes / no classifier (DINOv2/v3).
- **The shape split into two products.** Columnar transformers for classification and features; hierarchical transformers for detection and segmentation. DINOv3 shows the column can serve dense tasks too, with high-resolution adaptation and dense features.
- **Data stopped being labels.** The first row of the table needs 300M labelled images; the last row needs 1.7B unlabelled ones. That is the real arc of the lineage.

## The single fact

**A ViT is a patch-embedding convolution followed by a standard pre-LN transformer encoder over `N+1` tokens; its weakness is not the attention but the missing priors, which the lineage buys back with data (ViT), distillation (DeiT), hierarchy and locality (Swin/PVT/CvT), or self-supervised objectives (BEiT, DINOv2/v3).**

## Source list

1. Dosovitskiy et al., *An Image is Worth 16x16 Words*, arXiv:2010.11929
2. Touvron et al., *Training data-efficient image transformers & distillation through attention*, arXiv:2012.12877
3. Liu et al., *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*, arXiv:2103.14030
4. Wang et al., *Pyramid Vision Transformer*, arXiv:2102.12122
5. Wu et al., *CvT: Introducing Convolutions to Vision Transformers*, arXiv:2103.15808
6. Bao et al., *BEiT: BERT Pre-Training of Image Transformers*, arXiv:2106.08254
7. Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*, arXiv:2104.14294
8. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, arXiv:2304.07193
9. Siméoni et al., *DINOv3*, arXiv:2508.10104
10. He et al., *Masked Autoencoders Are Scalable Vision Learners*, arXiv:2111.06377
11. timm, `layers/patch_embed.py` (PatchEmbed as Conv2d) — https://github.com/huggingface/pytorch-image-models
12. Hugging Face Transformers ViT/DeiT/Swin/DINOv2 docs; Wikipedia *Vision transformer* (cross-checks)
