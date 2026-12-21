# 276 — Semantic segmentation

**Part:** 07 Computer Vision > Segmentation > Semantic segmentation
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## What semantic segmentation is

Semantic segmentation assigns a class label to every pixel of an image. The output is a label map the same height and width as the input: each pixel gets one of `C` class ids. There is no box and no object identity, so two people standing together become one blob of "person". That is the whole difference from instance segmentation (one mask per object) and panoptic segmentation (both).

The classes come in two kinds. **Things** are countable objects (person, car, dog); **stuff** is amorphous regions (sky, road, grass, wall). Semantic segmentation is the only one of the three tasks that treats both the same way, which is why it is the natural fit for scene parsing where most of the image is stuff.

The task sits in the **dense prediction** family: detection, segmentation, depth, and optical flow all output a grid rather than one vector. What they share is the shape problem: a classifier throws away spatial resolution on purpose, and a dense task has to get it back.

## Shapes and conventions

- Input `(B, 3, H, W)` float, normalized.
- Logits `(B, C, H, W)`; probabilities after `softmax(dim=1)`.
- Target `(B, H, W)` int64 with class ids `0..C-1` and an ignore value (commonly `255`).
- Prediction `argmax(dim=1)` → `(B, H, W)`.
- Loss: `CrossEntropyLoss(ignore_index=255)` takes **logits**, not probabilities.
- Resize: upsample the **logits** to the target size (bilinear is fine), then argmax. Never resize a label map with bilinear; it invents class ids. Use nearest.

Standard label spaces differ per dataset, and mixing them up is a classic silent bug: PASCAL VOC trains and evaluates on 21 classes (20 objects + background, with a 255 border), Cityscapes annotates 34 raw ids but trains on 19 remapped `trainId`s with void ignored, ADE20K uses 150 classes. A model's mIoU number means nothing without its class set and ignore protocol.

## The core tension: resolution vs receptive field

To label a pixel correctly you need two things that pull in opposite directions:

- **Context** — is this grey patch road or building? You need a receptive field larger than the object.
- **Location** — where exactly does the object end? You need a high-resolution feature map.

A plain classification CNN resolves this by downsampling aggressively (context wins, location dies). Every segmentation architecture is a different answer to the trade:

- **Encoder–decoder** (U-Net, SegNet, DeepLabv3+): downsample for context, upsample for detail, and carry the lost detail across with skip connections.
- **Atrous / dilated convolution** (DeepLab, dilated context module): keep a high-resolution map and grow the receptive field by inserting holes in the kernel.
- **Multi-scale context modules** (ASPP, pyramid pooling): look at the same feature map at several rates or pool sizes.
- **Transformers** (SegFormer, Mask2Former): global attention from the start, then a light decoder.
- **Foundation models** (SAM family): class-agnostic masks from prompts; semantics attached later.

## Upsampling

Three options, with different failure modes:

- **Nearest** — cheap, blocky, but exact; the only correct choice for labels.
- **Bilinear** — smooth, parameter-free; the default for logits.
- **Transposed convolution** ("deconvolution") — learnable, but overlapping kernels produce **checkerboard artifacts** (Odena et al., *Deconvolution and Checkerboard Artifacts*: https://distill.pub/2016/deconv-checkerboard/). Fix by following it with a stride-1 conv, or by resizing first and convolving after.
- **Unpooling with saved indices** (SegNet) is the parameter-free version that remembers *where* the max came from.

<figure class="dg">
<svg viewBox="0 0 540 320" role="img" aria-label="Encoder-decoder shape flow. Input 3 by 480 by 320 is reduced to 64 by 240 by 160, 128 by 120 by 80, 256 by 60 by 40 and a 512 by 30 by 20 bottleneck, then decoded back up with skip connections at matching resolutions to C by 480 by 320 logits, and argmax gives 480 by 320 labels.">
<defs>
<marker id="p276ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
<marker id="p276rb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker>
<marker id="p276rc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">Encoder-decoder: context down, location up</text>
<text class="s m" x="30" y="44">encoder: stride 2 per stage</text>
<text class="s m" x="330" y="44">decoder: upsample + skip</text>
<rect class="bx" x="30" y="56" width="180" height="34"/>
<text class="s mono" x="120" y="77.9" text-anchor="middle">input 3×480×320</text>
<rect class="bx" x="30" y="108" width="180" height="34"/>
<text class="s mono" x="120" y="129.9" text-anchor="middle">64×240×160</text>
<rect class="bx" x="30" y="160" width="180" height="34"/>
<text class="s mono" x="120" y="181.9" text-anchor="middle">128×120×80</text>
<rect class="bx" x="30" y="212" width="180" height="34"/>
<text class="s mono" x="120" y="233.9" text-anchor="middle">256×60×40</text>
<rect class="bxa" x="30" y="264" width="180" height="34"/>
<text class="s mono" x="120" y="285.9" text-anchor="middle">512×30×20</text>
<rect class="bxo" x="330" y="56" width="180" height="34"/>
<text class="s mono" x="420" y="77.9" text-anchor="middle">logits C×480×320</text>
<rect class="bx" x="330" y="108" width="180" height="34"/>
<text class="s mono" x="420" y="129.9" text-anchor="middle">64×240×160</text>
<rect class="bx" x="330" y="160" width="180" height="34"/>
<text class="s mono" x="420" y="181.9" text-anchor="middle">128×120×80</text>
<rect class="bx" x="330" y="212" width="180" height="34"/>
<text class="s mono" x="420" y="233.9" text-anchor="middle">256×60×40</text>
<rect class="bx" x="330" y="264" width="180" height="34"/>
<text class="s mono" x="420" y="285.9" text-anchor="middle">512×30×20</text>
<path class="ln" d="M120,90 V104" marker-end="url(#p276rc)"/>
<path class="ln" d="M120,142 V156" marker-end="url(#p276rc)"/>
<path class="ln" d="M120,194 V208" marker-end="url(#p276rc)"/>
<path class="ln" d="M120,246 V260" marker-end="url(#p276rc)"/>
<path class="lo" d="M420,264 V250" marker-end="url(#p276rb)"/>
<path class="lo" d="M420,212 V206" marker-end="url(#p276rb)"/>
<path class="lo" d="M420,160 V154" marker-end="url(#p276rb)"/>
<path class="lo" d="M420,108 V102" marker-end="url(#p276rb)"/>
<path class="la dash" d="M210,125 H326" marker-end="url(#p276ra)"/>
<path class="la dash" d="M210,177 H326" marker-end="url(#p276ra)"/>
<path class="la dash" d="M210,229 H326" marker-end="url(#p276ra)"/>
<path class="lo" d="M210,281 H326" marker-end="url(#p276rb)"/>
<text class="s m" x="20" y="312">dashed = skip; logits (C,H,W) → argmax over C → (H,W) labels</text>
</svg>
<figcaption>Each encoder stage halves the resolution and doubles channels; the decoder reverses it and concatenates the matching encoder features.</figcaption>
</figure>

## Lineage

### Before deep learning

Hand-crafted features (colour, texture, location) plus a per-pixel classifier or superpixel classifier, followed by smoothing. Graph cuts and conditional random fields did the smoothing, and the fully connected CRF with Gaussian edge potentials (Krähenbühl & Koltun, NIPS 2011: https://arxiv.org/abs/1210.5644) stayed attached to DeepLab v1/v2 long after the features became learned.

### FCN: fully convolutional networks (Long, Shelhamer, Darrell, CVPR 2015)

The key observation: a classification CNN (VGG, GoogLeNet) is already all convolutions except its final fully connected layers. Replace those with 1×1 convolutions and the network accepts any input size and returns a score map. Then upsample with transposed convolution and add coarse high-level features from `pool4`/`pool3` to the fine predictions. FCN-8s reached **62.2 mIoU on PASCAL VOC 2012** (https://arxiv.org/abs/1411.4038) and defined the template every later model follows: encoder + context + decoder + skip.

### Encoder–decoders: SegNet and U-Net

**SegNet** (Badrinarayanan et al., 2015: https://arxiv.org/abs/1511.00561) mirrors VGG16 with a decoder that un-pools using the argmax indices saved during max pooling, then convolves. It learns no upsampling parameters, which makes it memory-efficient for road scenes at the cost of accuracy.

**U-Net** (Ronneberger, Fischer, Brox, MICCAI 2015: https://arxiv.org/abs/1505.04597) concatenates encoder features into the decoder at every level, giving the expanding path both semantic and spatial information. It trains end-to-end on very few annotated images thanks to heavy augmentation (elastic deformations) and a weighted loss that emphasizes object borders. It won the ISBI 2015 cell tracking challenge and is still the default medical segmenter.

### DeepLab: atrous convolution, CRF, ASPP

- **DeepLab v1** (ICLR 2015: https://arxiv.org/abs/1412.7062) reuses VGG, converts strides to dilation ("atrous"/"à trous") to keep resolution without new parameters, and sharpens boundaries with a fully connected CRF.
- **DeepLab v2** (TPAMI 2018: https://arxiv.org/abs/1606.00915) adds **ASPP** (Atrous Spatial Pyramid Pooling): parallel atrous convolutions at several rates plus image pooling, on ResNet-101.
- **Dilated context module** (Yu & Koltun, ICLR 2016: https://arxiv.org/abs/1511.07122): stacked dilations 1, 2, 4, 8 grow the receptive field exponentially without losing resolution.
- **DeepLab v3** drops the CRF and makes ASPP the whole head, with global image pooling.
- **DeepLab v3+** (ECCV 2018: https://arxiv.org/abs/1802.02611) adds a light decoder to the ASPP encoder and uses depthwise separable atrous convolution; **89.0 mIoU on VOC test** and **82.1 on Cityscapes test** without post-processing.

<figure class="dg">
<svg viewBox="0 0 540 216" role="img" aria-label="A 3 by 3 kernel on a 9 by 9 grid at dilation 1 taps a 3 by 3 area, at dilation 2 taps a 5 by 5 span, and at dilation 4 taps a 9 by 9 span. The number of weights is always 9, so the receptive field grows without losing resolution.">
<text class="h" x="20" y="22">Dilated convolution: same 9 weights, bigger span</text>
<g class="gr">
<path d="M30,50 V162 M44,50 V162 M58,50 V162 M72,50 V162 M86,50 V162 M100,50 V162 M114,50 V162 M128,50 V162 M142,50 V162"/>
<path d="M30,50 H142 M30,64 H142 M30,78 H142 M30,92 H142 M30,106 H142 M30,120 H142 M30,134 H142 M30,148 H142 M30,162 H142"/>
<path d="M210,50 V162 M224,50 V162 M238,50 V162 M252,50 V162 M266,50 V162 M280,50 V162 M294,50 V162 M308,50 V162 M322,50 V162"/>
<path d="M210,50 H322 M210,64 H322 M210,78 H322 M210,92 H322 M210,106 H322 M210,120 H322 M210,134 H322 M210,148 H322 M210,162 H322"/>
<path d="M390,50 V162 M404,50 V162 M418,50 V162 M432,50 V162 M446,50 V162 M460,50 V162 M474,50 V162 M488,50 V162 M502,50 V162"/>
<path d="M390,50 H502 M390,64 H502 M390,78 H502 M390,92 H502 M390,106 H502 M390,120 H502 M390,134 H502 M390,148 H502 M390,162 H502"/>
</g>
<circle class="fa" cx="72" cy="92" r="3.4"/><circle class="fa" cx="86" cy="92" r="3.4"/><circle class="fa" cx="100" cy="92" r="3.4"/>
<circle class="fa" cx="72" cy="106" r="3.4"/><circle class="fa" cx="86" cy="106" r="3.4"/><circle class="fa" cx="100" cy="106" r="3.4"/>
<circle class="fa" cx="72" cy="120" r="3.4"/><circle class="fa" cx="86" cy="120" r="3.4"/><circle class="fa" cx="100" cy="120" r="3.4"/>
<circle class="fa" cx="252" cy="78" r="3.4"/><circle class="fa" cx="266" cy="78" r="3.4"/><circle class="fa" cx="280" cy="78" r="3.4"/>
<circle class="fa" cx="252" cy="106" r="3.4"/><circle class="fa" cx="266" cy="106" r="3.4"/><circle class="fa" cx="280" cy="106" r="3.4"/>
<circle class="fa" cx="252" cy="134" r="3.4"/><circle class="fa" cx="266" cy="134" r="3.4"/><circle class="fa" cx="280" cy="134" r="3.4"/>
<circle class="fa" cx="390" cy="50" r="3.4"/><circle class="fa" cx="446" cy="50" r="3.4"/><circle class="fa" cx="502" cy="50" r="3.4"/>
<circle class="fa" cx="390" cy="106" r="3.4"/><circle class="fa" cx="446" cy="106" r="3.4"/><circle class="fa" cx="502" cy="106" r="3.4"/>
<circle class="fa" cx="390" cy="162" r="3.4"/><circle class="fa" cx="446" cy="162" r="3.4"/><circle class="fa" cx="502" cy="162" r="3.4"/>
<text class="s" x="86" y="184" text-anchor="middle">dilation 1: span 3×3</text>
<text class="s" x="266" y="184" text-anchor="middle">dilation 2: span 5×5</text>
<text class="s" x="446" y="184" text-anchor="middle">dilation 4: span 9×9</text>
<text class="s m" x="20" y="208">span = (k − 1)·d + 1; no extra weights, no lost resolution</text>
</svg>
<figcaption>The kernel keeps 9 weights; dilation only spreads them out, so the receptive field grows without pooling.</figcaption>
</figure>

### PSPNet

Zhao et al. (CVPR 2017: https://arxiv.org/abs/1612.01105) added a **pyramid pooling module**: average-pool the feature map at 1×1, 2×2, 3×3 and 6×6 grid sizes, upsample each back, and concatenate with the original features. It is a cheap way to inject global context, and it reached **85.4 mIoU on VOC 2012** and **80.2 on Cityscapes**. The same paper popularized the auxiliary loss on a mid-level head and the poly learning-rate schedule that later papers kept.

### High resolution and real time

- **HRNet** (Wang et al., TPAMI 2020: https://arxiv.org/abs/1908.07919) keeps a high-resolution stream alive the whole way down and runs parallel 1/2, 1/4, 1/8 streams that exchange information repeatedly. The representation stays semantically rich *and* spatially precise.
- **BiSeNet** (ECCV 2018: https://arxiv.org/abs/1808.00897) splits into a shallow spatial path (1/8) and a deep context path (1/32), fused by a feature fusion module: **68.4 mIoU** on Cityscapes test at **105 FPS** on a Titan XP.
- **DDRNet** (https://arxiv.org/abs/2101.06085) uses two deep branches with bilateral fusion and a DAPPM context module: **77.4 mIoU at 102 FPS** on Cityscapes test.
- **PIDNet** (CVPR 2023: https://arxiv.org/abs/2206.02066) adds a third boundary branch, inspired by a PID controller, to stop context from washing out detail: **78.6 mIoU at 93.2 FPS** on Cityscapes.

### Transformers

A ViT tokenizes the image and mixes information globally, which solves context but destroys the pyramid. The fixes converged on a hierarchical encoder plus a cheap decoder:

- **SegFormer** (NeurIPS 2021: https://arxiv.org/abs/2105.15203): hierarchical transformer (MiT) with no positional encoding (so test resolution can change without interpolating codes) and a tiny MLP decoder; SegFormer-B5 reaches **84.0 mIoU on Cityscapes val**.
- **SegNeXt** (NeurIPS 2022: https://arxiv.org/abs/2209.08575) argues convolutional attention is enough: **90.6 mIoU on VOC 2012 test** with about a tenth of the parameters of EfficientNet-L2 + NAS-FPN.
- **ViT-Adapter** (ICLR 2023: https://arxiv.org/abs/2205.08534) attaches a convolutional adapter to a plain ViT to put the image priors back for dense prediction.
- **DINOv2** (https://arxiv.org/abs/2304.07193) shows self-supervised ViT features work at the pixel level too: a light head on frozen features is a strong segmenter.

### Mask classification: MaskFormer and Mask2Former

Instead of classifying each pixel, predict a set of binary masks each with one class label (the DETR idea). **MaskFormer** (NeurIPS 2021: https://arxiv.org/abs/2107.06278) uses the same model, loss, and training for semantic and panoptic segmentation, and reaches **55.6 mIoU on ADE20K**. **Mask2Former** (CVPR 2022: https://arxiv.org/abs/2112.01527) adds masked attention, restricting cross-attention to the predicted mask region, and reaches **57.7 mIoU on ADE20K**, **57.8 PQ** and **50.1 AP** on COCO. A semantic map is recovered by merging masks of the same class.

### Foundation models: SAM → SAM 2 → SAM 3

- **SAM** (Kirillov et al., ICCV 2023: https://arxiv.org/abs/2304.02643) is *promptable* and *class-agnostic*. An image encoder, a prompt encoder (points, boxes, masks, text), and a light mask decoder return several masks with IoU scores to represent ambiguity. It was trained on **SA-1B: 1B+ masks on 11M images**, collected with a model-in-the-loop data engine. It segments *what you point at*, not *what it is*: semantics come from a second model on the mask.
- **SAM 2** (ICLR 2025: https://arxiv.org/abs/2408.00714) adds streaming memory for video: memory attention over past frames and prompts. It is **6× faster than SAM on images** and needs **3× fewer interactions** on video.
- **SAM 3** (ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/e0982cbc81401df3430ee1ff780dc7a2-Paper-Conference.pdf) defines **Promptable Concept Segmentation (PCS)**: a short noun phrase or an image exemplar returns masks and identities for *all* matching instances. Its data engine produced 4M unique concept labels (the SA-Co benchmark). **SAM 3.1** (March 2026) adds Object Multiplex, sharing computation across objects: up to 16 objects per forward pass and roughly 7× speedup at 128 objects on an H100.

### Medical segmentation

- **U-Net** is the base. **V-Net** (https://arxiv.org/abs/1606.04797) moved it to 3D and introduced the **Dice loss** for volumetric MRI.
- **nnU-Net** (Isensee et al.: https://arxiv.org/abs/1809.10486) stops architecture search: it derives preprocessing, patch size, batch size, depth, and ensembling from dataset properties, and won the Medical Segmentation Decathlon with plain 2D/3D U-Nets.
- **MedSAM** (Ma et al., Nature Communications 2024: https://arxiv.org/abs/2304.12306) finetunes SAM on **1,570,263 medical image–mask pairs** (10 modalities, 30+ cancer types) and beats modality-specific specialists across 60 external validation tasks.

### Adjacent lines worth knowing

- **Open-vocabulary segmentation** replaces the fixed classifier with text embeddings: LSeg, OpenSeg, CLIPSeg. SAM 3's PCS is the foundation-model version.
- **Domain adaptation**: train on synthetic GTA5/SYNTHIA, adapt to Cityscapes with feature or output alignment and self-training.
- **Weak supervision**: image-level labels → class activation maps → pseudo-masks; scribbles, points, and boxes trade annotation cost for noise.

## Losses

| Loss | Formula (per class) | Use when |
|---|---|---|
| Cross-entropy | `−Σ y log p` per pixel | default; add class weights or `ignore_index` |
| Dice | `1 − 2|P∩G| / (|P|+|G|)` | foreground is tiny (medical); optimizes overlap directly |
| Tversky | `TP / (TP + α FN + β FP)` | tune recall vs precision; α=β=0.5 is Dice |
| Focal | `−(1−p)^γ log p` | extreme imbalance, many easy pixels (γ=2) |
| Lovász-Softmax | convex surrogate of mIoU | optimize the actual metric after CE warms up |
| Boundary / distance | weight by distance to the GT contour | boundaries matter (thin structures, medical) |
| Combo | Dice + weighted CE | both overlap and calibration matter |

Practical rule: multi-class natural images → cross-entropy (often + auxiliary head, sometimes Lovász at the end); medical binary/3D with a tiny foreground → Dice or Tversky plus cross-entropy; extreme background dominance → focal or weighted CE. Dice is unstable when a class is absent from a batch (0/0), so smooth it.

## Metrics

Everything except boundary metrics comes from **one C×C confusion matrix** accumulated over the whole split, rows = ground truth, columns = prediction:

```
TP_c = M[c][c]            FN_c = row_c.sum() - TP_c
FP_c = col_c.sum() - TP_c
IoU_c  = TP_c / (TP_c + FP_c + FN_c)      mIoU = mean over classes
Acc_c  = TP_c / (TP_c + FN_c)             mAcc = mean over classes
Dice_c = 2 TP_c / (2 TP_c + FP_c + FN_c)
pixel acc = diag(M).sum() / M.sum()
PQ = Σ IoU(matched) / (TP + 0.5 FP + 0.5 FN)   (panoptic)
```

<figure class="dg">
<svg viewBox="0 0 520 240" role="img" aria-label="A 3 by 3 confusion matrix with rows cat, dog, background and totals 60, 40, 100, columns totals 50, 45, 105 and 200 pixels. IoU is 40 over 70, 30 over 55, 90 over 115, so mIoU is 0.63 while pixel accuracy is 160 over 200, 0.80.">
<text class="h" x="20" y="22">mIoU from one confusion matrix</text>
<text class="s m" x="105" y="42" text-anchor="middle">cat</text>
<text class="s m" x="155" y="42" text-anchor="middle">dog</text>
<text class="s m" x="205" y="42" text-anchor="middle">bg</text>
<text class="s m" x="253" y="42" text-anchor="middle">Σ</text>
<text class="s m" x="75" y="71" text-anchor="end">cat</text>
<text class="s m" x="75" y="105" text-anchor="end">dog</text>
<text class="s m" x="75" y="139" text-anchor="end">bg</text>
<rect class="bxa" x="80" y="50" width="50" height="34"/><text class="mono" x="105" y="71.9" text-anchor="middle">40</text>
<rect class="bx" x="130" y="50" width="50" height="34"/><text class="mono" x="155" y="71.9" text-anchor="middle">10</text>
<rect class="bx" x="180" y="50" width="50" height="34"/><text class="mono" x="205" y="71.9" text-anchor="middle">10</text>
<rect class="bx" x="230" y="50" width="46" height="34"/><text class="s mono" x="253" y="71.9" text-anchor="middle">60</text>
<rect class="bx" x="80" y="84" width="50" height="34"/><text class="mono" x="105" y="105.9" text-anchor="middle">5</text>
<rect class="bxa" x="130" y="84" width="50" height="34"/><text class="mono" x="155" y="105.9" text-anchor="middle">30</text>
<rect class="bx" x="180" y="84" width="50" height="34"/><text class="mono" x="205" y="105.9" text-anchor="middle">5</text>
<rect class="bx" x="230" y="84" width="46" height="34"/><text class="s mono" x="253" y="105.9" text-anchor="middle">40</text>
<rect class="bx" x="80" y="118" width="50" height="34"/><text class="mono" x="105" y="139.9" text-anchor="middle">5</text>
<rect class="bx" x="130" y="118" width="50" height="34"/><text class="mono" x="155" y="139.9" text-anchor="middle">5</text>
<rect class="bxa" x="180" y="118" width="50" height="34"/><text class="mono" x="205" y="139.9" text-anchor="middle">90</text>
<rect class="bx" x="230" y="118" width="46" height="34"/><text class="s mono" x="253" y="139.9" text-anchor="middle">100</text>
<rect class="bx" x="80" y="152" width="50" height="30"/><text class="s mono" x="105" y="171.9" text-anchor="middle">50</text>
<rect class="bx" x="130" y="152" width="50" height="30"/><text class="s mono" x="155" y="171.9" text-anchor="middle">45</text>
<rect class="bx" x="180" y="152" width="50" height="30"/><text class="s mono" x="205" y="171.9" text-anchor="middle">105</text>
<rect class="bx" x="230" y="152" width="46" height="30"/><text class="s mono" x="253" y="171.9" text-anchor="middle">200</text>
<text class="s mono" x="300" y="70">cat  40/(40+20+10) = 0.57</text>
<text class="s mono" x="300" y="92">dog  30/(30+10+15) = 0.55</text>
<text class="s mono" x="300" y="114">bg   90/(90+10+15) = 0.78</text>
<text class="s mono ac" x="300" y="146">mIoU = 0.63</text>
<text class="s mono" x="300" y="168">pixel acc = 160/200 = 0.80</text>
<text class="s m" x="20" y="208">IoU = TP / (TP + FP + FN), averaged over classes.</text>
<text class="s m" x="20" y="228">Pixel accuracy is dominated by the big class; mIoU is not.</text>
</svg>
<figcaption>One matrix gives every metric; the diagonal is TP, the margins give FP and FN.</figcaption>
</figure>

Why mIoU is the standard: pixel accuracy is dominated by large classes (predict background everywhere and you can still score 90%), while mIoU averages per class, so a class covering 0.1% of pixels counts as much as the sky. IoU is also symmetric, unlike pixel accuracy, which rewards masks that are simply too large.

Metric pitfalls:

- **Averaging classes present vs all C** changes the number; always report the protocol.
- **Per-image IoU averaged** is not the dataset IoU. Accumulate the confusion matrix first.
- **Ignore regions** must be dropped from both the loss and the metric.
- **Resize before scoring** back to the original label size, with nearest.
- **Boundary quality** barely moves mIoU on large objects; use Boundary IoU (Cheng et al., CVPR 2021: https://arxiv.org/abs/2103.16562) when edges matter.
- **Different label sets** (VOC 21, Cityscapes 19, ADE20K 150) make cross-dataset numbers incomparable.

## Data

| Dataset | Classes | Size / split | Why it matters |
|---|---|---|---|
| PASCAL VOC 2012 | 21 | 1,464 train / 1,449 val / 1,456 test; SBD-augmented train set is much larger | the classic benchmark; 255 border |
| Cityscapes | 19 (from 34 raw) | 5,000 fine (2,975 / 500 / 1,525), 20k coarse; 2048×1024 | driving; the real-time benchmark |
| ADE20K | 150 | ~20k train / 2k val | scene parsing, indoor + outdoor |
| COCO-Stuff | 171 (80 things + 91 stuff) | 164k version | stuff + things, panoptic source |
| LIP | 20 | 50k images | human parsing, heavy imbalance |
| CamVid / Mapillary | 11 / many | video frames / street scenes | small-scale driving, varied labels |
| GTA5 / SYNTHIA | 19-compatible | synthetic | domain adaptation to Cityscapes |
| Medical (MSD, BraTS, ISIC, BTCV…) | task-specific | tens to thousands of volumes | foreground is a few percent of voxels |

Annotation is the bottleneck: a mask costs far more than a box, which costs more than a label. That is why segmentation datasets are small next to ImageNet, and why pretraining, augmentation, synthetic data, and semi-automatic labelling (SAM plus a class label) matter more here than in classification.

Class imbalance is structural: background and a few stuff classes cover most pixels, while a long tail of small things contributes almost no pixels but most of the mIoU. Report per-class IoU, and look at it.

<figure class="dg">
<svg viewBox="0 0 520 252" role="img" aria-label="Bar chart of pixel frequency on a driving dataset: background 55 percent, road 18, building 12, sky 8, vegetation 5, person 1.2, pole 0.3, traffic light 0.1. mIoU gives each class equal weight, so the smallest classes decide most of the score.">
<text class="h" x="20" y="22">Pixel frequency is not the weight in mIoU</text>
<text class="s m" x="140" y="46" text-anchor="end">class</text>
<text class="s m" x="188" y="46" text-anchor="end">pixels</text>
<text class="s" x="20" y="76">background</text><text class="s mono" x="140" y="76" text-anchor="end">55%</text><rect class="bxa" x="148" y="64" width="320" height="14"/>
<text class="s" x="20" y="98">road</text><text class="s mono" x="140" y="98" text-anchor="end">18%</text><rect class="bxa" x="148" y="86" width="105" height="14"/>
<text class="s" x="20" y="120">building</text><text class="s mono" x="140" y="120" text-anchor="end">12%</text><rect class="bxa" x="148" y="108" width="70" height="14"/>
<text class="s" x="20" y="142">sky</text><text class="s mono" x="140" y="142" text-anchor="end">8%</text><rect class="bxa" x="148" y="130" width="47" height="14"/>
<text class="s" x="20" y="164">vegetation</text><text class="s mono" x="140" y="164" text-anchor="end">5%</text><rect class="bxa" x="148" y="152" width="29" height="14"/>
<text class="s" x="20" y="186">person</text><text class="s mono" x="140" y="186" text-anchor="end">1.2%</text><rect class="bxw" x="148" y="174" width="7" height="14"/>
<text class="s" x="20" y="208">pole</text><text class="s mono" x="140" y="208" text-anchor="end">0.3%</text><rect class="bxw" x="148" y="196" width="2" height="14"/>
<text class="s" x="20" y="230">traffic light</text><text class="s mono" x="140" y="230" text-anchor="end">0.1%</text><rect class="bxw" x="148" y="218" width="2" height="14"/>
<text class="s m" x="300" y="230">each class still gets 1/C of mIoU</text>
</svg>
<figcaption>The bars are pixel share; the score treats every class equally, so rare classes dominate the mean.</figcaption>
</figure>

## Training and inference practice

Training:

- Start from an ImageNet (or self-supervised) backbone; the decoder is random. Small datasets converge far better this way.
- Output stride 8 or 16; batch norm needs a decent batch, so freeze it or use SyncBN/GroupNorm when crops are large and batches are small.
- Cross-entropy with `ignore_index`, class weights or balanced sampling for the long tail; auxiliary head on a mid-level feature (PSPNet, DeepLab).
- Poly LR `(1 − it/max)^0.9` is the standard schedule; 512×512 random crops, scale jitter, flips, colour jitter.
- Hard-example mining helps medical and thin-structure tasks.

Inference:

- Fully convolutional means any size, but memory grows with H·W, so huge images and 3D volumes use sliding windows with overlap.
- Multi-scale + flip TTA averages **softmax probabilities**, never argmax maps.
- Upsample logits to the original size before argmax; keep the label transform nearest.
- 3D medical data is often handled as 2D slices, 2.5D stacks, or 3D patches; nnU-Net's mirroring TTA is the strong baseline.
- Report latency at the deployment resolution on the deployment GPU. FPS numbers without resolution and hardware are meaningless.

<figure class="dg">
<svg viewBox="0 0 520 265" role="img" aria-label="A 1500 by 900 image covered by overlapping 512 by 512 crops with stride 384, drawn as a 3 by 2 grid of overlapping windows. The four steps are pad, run each crop, average scores in overlaps, then argmax once.">
<defs>
<marker id="p276rd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker>
</defs>
<text class="h" x="20" y="22">Sliding-window inference on a big image</text>
<rect class="bx" x="20" y="50" width="300" height="180"/>
<rect class="la" x="20" y="50" width="120" height="90"/>
<rect class="la" x="90" y="50" width="120" height="90"/>
<rect class="la" x="160" y="50" width="120" height="90"/>
<rect class="la" x="20" y="95" width="120" height="90"/>
<rect class="la" x="90" y="95" width="120" height="90"/>
<rect class="la" x="160" y="95" width="120" height="90"/>
<text class="s m" x="170" y="248" text-anchor="middle">1500×900 image, 512² crops, stride 384 (25% overlap)</text>
<rect class="bx" x="345" y="50" width="155" height="36"/>
<text class="s" x="422" y="72.9" text-anchor="middle">1. pad the image</text>
<path class="la" d="M422,86 V96" marker-end="url(#p276rd)"/>
<rect class="bx" x="345" y="96" width="155" height="36"/>
<text class="s" x="422" y="118.9" text-anchor="middle">2. run each crop</text>
<path class="la" d="M422,132 V142" marker-end="url(#p276rd)"/>
<rect class="bx" x="345" y="142" width="155" height="36"/>
<text class="s" x="422" y="164.9" text-anchor="middle">3. average overlaps</text>
<path class="la" d="M422,178 V188" marker-end="url(#p276rd)"/>
<rect class="bxo" x="345" y="188" width="155" height="36"/>
<text class="s" x="422" y="210.9" text-anchor="middle">4. argmax once</text>
</svg>
<figcaption>Same weights, any input size; overlapping windows and score averaging remove seams at crop borders.</figcaption>
</figure>

## Pitfalls and gotchas

1. **Softmax on the wrong axis.** For `(B, C, H, W)` it is `dim=1`. A softmax over the last dim silently trains a different model.
2. **Double softmax.** `CrossEntropyLoss` wants logits. Applying softmax first compresses the loss range and slows learning.
3. **Bilinear-resized masks.** Class ids become meaningless fractions. Always nearest for labels.
4. **Ignore index forgotten in the metric.** Void pixels get counted as a class and the mIoU drops for no reason.
5. **Averaging per-image IoU.** Not the same as dataset mIoU; accumulate the confusion matrix.
6. **Reporting pixel accuracy only.** It hides total failure on rare classes.
7. **Checkerboards** from transposed convolution, especially at high upsampling factors.
8. **Skip mismatches.** Concatenation needs equal H and W (crop one side); addition needs equal channels.
9. **Batch norm with batch size 1–2.** At 1024² crops that is common; use GroupNorm, freeze BN, or SyncBN.
10. **Train/test resolution mismatch.** Transformers with fixed positional codes degrade when the test size changes; SegFormer dropped them for this reason.
11. **Overfitting tiny medical sets.** Patches, heavy augmentation, pretrained encoder, and cross-validation, not a bigger decoder.
12. **Calling SAM a semantic segmenter.** It returns class-agnostic masks. Without a label per mask it is not semantic segmentation.
13. **Comparing FPS across papers.** Resolution, GPU, and whether TTA is included differ.
14. **Train ID vs raw label ID.** Cityscapes is the classic version of this bug.

## Interview questions

1. **Why mIoU instead of pixel accuracy?** Pixel accuracy is dominated by big classes; mIoU averages per class and is symmetric.
2. **Why skip connections?** Downsampling throws away spatial detail that no amount of upsampling can recreate; skips pass it across.
3. **What does atrous convolution buy?** A larger receptive field at the same resolution and parameter count.
4. **Dice vs cross-entropy in medical segmentation?** Dice optimizes overlap directly and survives imbalance; CE gives smoother, better-calibrated gradients. Use both.
5. **How do you run a 10000×10000 image?** Sliding windows with overlap, batch the crops, average scores, argmax once.
6. **Why does a model trained at 512² fail at 1024²?** Object scale changes, positional codes may not extrapolate, and batch-norm statistics shift.
7. **How do you measure boundary quality?** Boundary IoU or boundary F-score; mIoU on large objects is nearly blind to edges.
8. **Semantic vs instance vs panoptic?** Per-pixel class; per-object masks; both, with each pixel owned by exactly one segment.
9. **How would you label 50k images cheaply?** SAM proposals plus a class model, then human review of the uncertain masks; or weak labels turned into pseudo-masks.

## Sources

- FCN: https://arxiv.org/abs/1411.4038
- U-Net: https://arxiv.org/abs/1505.04597
- SegNet: https://arxiv.org/abs/1511.00561
- DeepLab v1: https://arxiv.org/abs/1412.7062
- DeepLab v2: https://arxiv.org/abs/1606.00915
- DeepLab v3+: https://arxiv.org/abs/1802.02611
- Dilated convolutions: https://arxiv.org/abs/1511.07122
- PSPNet: https://arxiv.org/abs/1612.01105
- CRF: https://arxiv.org/abs/1210.5644
- Mask R-CNN: https://arxiv.org/abs/1703.06870
- HRNet: https://arxiv.org/abs/1908.07919
- SegFormer: https://arxiv.org/abs/2105.15203
- SegNeXt: https://arxiv.org/abs/2209.08575
- MaskFormer: https://arxiv.org/abs/2107.06278
- Mask2Former: https://arxiv.org/abs/2112.01527
- ViT-Adapter: https://arxiv.org/abs/2205.08534
- DINOv2: https://arxiv.org/abs/2304.07193
- BiSeNet: https://arxiv.org/abs/1808.00897
- DDRNet: https://arxiv.org/abs/2101.06085
- PIDNet: https://arxiv.org/abs/2206.02066
- nnU-Net: https://arxiv.org/abs/1809.10486
- MedSAM: https://arxiv.org/abs/2304.12306
- SAM: https://arxiv.org/abs/2304.02643
- SAM 2: https://arxiv.org/abs/2408.00714
- SAM 3: https://proceedings.iclr.cc/paper_files/paper/2026/file/e0982cbc81401df3430ee1ff780dc7a2-Paper-Conference.pdf
- Boundary IoU: https://arxiv.org/abs/2103.16562
- Lovász-Softmax: https://arxiv.org/abs/1705.08790
- Tversky loss: https://arxiv.org/abs/1706.05721
- Combo loss: https://arxiv.org/abs/1805.02798
- Focal loss: https://arxiv.org/abs/1708.02002
- V-Net (Dice): https://arxiv.org/abs/1606.04797
- Checkerboard artifacts: https://distill.pub/2016/deconv-checkerboard/
- Metric definitions: https://derekallman.github.io/hotcoco/guide/semantic
- mmsegmentation: https://github.com/open-mmlab/mmsegmentation
- PASCAL VOC: http://host.robots.ox.ac.uk/pascal/VOC/
- Cityscapes: https://www.cityscapes-dataset.com
- COCO-Stuff: https://github.com/nightrome/cocostuff
- Torchvision segmentation models: https://docs.pytorch.org/vision/stable/models.html#semantic-segmentation
- PyTorch CrossEntropyLoss: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
