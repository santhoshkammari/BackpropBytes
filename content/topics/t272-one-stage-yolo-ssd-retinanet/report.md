# 272 — One-stage lineage: YOLO, SSD, RetinaNet

**Part:** Computer Vision > Object Detection
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers (YOLOv1–v4, v6, v7, v9, v10, SSD, RetinaNet, YOLO-World) + Ultralytics docs + survey, cross-checked.

## The one-line version

A one-stage detector skips the proposal step: one convolutional network scores and regresses boxes at every location of a dense feature map, and NMS cleans up the duplicates. YOLO made detection a single regression, SSD made dense prediction multi-scale, and RetinaNet made it trainable by fixing the foreground/background imbalance with focal loss.

## Why two-stage detectors came first

The R-CNN family separates the problem into two questions: *where might something be?* and *what is it?* A proposal mechanism (selective search, then a learned RPN) suggests a few thousand candidate regions; a classifier then looks at a tight crop of each one and decides the class, while a regressor nudges the box.

That split is accurate because the classifier always sees a small, high-resolution region centered on the object. The cost is structural: proposals are a separate stage, and every region needs its own crop-and-resize plus a head forward pass. Faster R-CNN made the proposals nearly free by sharing the backbone and learning the RPN, but the per-region head stayed. At test time the latency budget goes to hundreds of region evaluations that are mostly background.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two-stage detectors propose regions and then classify and refine each crop, while one-stage detectors apply one dense head over a feature pyramid and produce boxes and scores in a single pass. Both end with non-maximum suppression.">
<defs><marker id="t272a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">two-stage</text>
<text class="s m" x="20" y="40">R-CNN family</text>
<text class="h" x="260" y="22">one-stage</text>
<text class="s m" x="260" y="40">YOLO / SSD / RetinaNet</text>
<rect class="bx" x="20" y="50" width="190" height="30" rx="4"/><text class="s mono" x="115" y="69" text-anchor="middle">image</text>
<rect class="bx" x="260" y="50" width="200" height="30" rx="4"/><text class="s mono" x="360" y="69" text-anchor="middle">image</text>
<path class="ln" d="M115,80 V94" marker-end="url(#t272a)"/>
<path class="ln" d="M360,80 V94" marker-end="url(#t272a)"/>
<rect class="bx" x="20" y="96" width="190" height="30" rx="4"/><text class="s mono" x="115" y="115" text-anchor="middle">region proposals</text>
<rect class="bx" x="260" y="96" width="200" height="30" rx="4"/><text class="s mono" x="360" y="115" text-anchor="middle">backbone + FPN</text>
<path class="ln" d="M115,126 V140" marker-end="url(#t272a)"/>
<path class="ln" d="M360,126 V140" marker-end="url(#t272a)"/>
<rect class="bx" x="20" y="142" width="190" height="30" rx="4"/><text class="s mono" x="115" y="161" text-anchor="middle">crop + CNN per region</text>
<rect class="bx" x="260" y="142" width="200" height="30" rx="4"/><text class="s mono" x="360" y="161" text-anchor="middle">dense head: every anchor</text>
<path class="ln" d="M115,172 V186" marker-end="url(#t272a)"/>
<path class="ln" d="M360,172 V186" marker-end="url(#t272a)"/>
<rect class="bx" x="20" y="188" width="190" height="30" rx="4"/><text class="s mono" x="115" y="207" text-anchor="middle">classify + refine</text>
<rect class="bx" x="260" y="188" width="200" height="30" rx="4"/><text class="s mono" x="360" y="207" text-anchor="middle">boxes + scores in one pass</text>
<path class="ln" d="M115,218 V232" marker-end="url(#t272a)"/>
<path class="ln" d="M360,218 V232" marker-end="url(#t272a)"/>
<rect class="bxo" x="20" y="234" width="190" height="30" rx="4"/><text class="s mono" x="115" y="253" text-anchor="middle">NMS</text>
<rect class="bxo" x="260" y="234" width="200" height="30" rx="4"/><text class="s mono" x="360" y="253" text-anchor="middle">NMS (or none)</text>
<text class="s m" x="20" y="288">the proposal stage is the whole difference</text>
</svg>
<figcaption>Two-stage spends its budget on a few regions; one-stage spends it on every location once. Both end in NMS.</figcaption>
</figure>

## The one-stage bet

One-stage detectors bet that a strong backbone plus enough capacity can classify *in place*, without ever cropping a region. Predict at every cell or anchor, and let the loss sort out which predictions matter.

The bet has one hard obstacle: **extreme class imbalance**. A 7×7 grid has 49 cells and maybe two objects; a RetinaNet input has about 100k anchors and maybe ten objects. If every anchor contributes equally to the loss, the easy background anchors outnumber the objects by four or five orders of magnitude, and the gradient is almost entirely "there is nothing here". Two-stage detectors dodge this by construction: the proposal stage has already thrown most background away before the classifier sees it.

Every one-stage detector is a different answer to that imbalance:

- **SSD:** sample the negatives. Keep at most 3 negatives for every positive (hard negative mining).
- **RetinaNet:** reweight the loss. Focal loss down-weights examples the model already gets right.
- **YOLO:** accept a coarse grid, so the imbalance is smaller, and weight the terms (λ_coord, λ_noobj).

## SSD: default boxes at every scale

SSD (Liu et al., ECCV 2016) keeps the YOLO-style single pass but fixes YOLO's biggest weakness: one grid is bad at both a cup and a bus. It runs the head on **six feature maps** of decreasing resolution, so each scale is responsible for objects of a matching size.

For a 300×300 input the maps are 38², 19², 10², 5², 3² and 1². At each location SSD tiles a set of **default boxes** (priors) with different aspect ratios. The box scales grow linearly from 0.2 to 0.9 across the six maps, with ratios {1, 2, 3, 1/2, 1/3}; a ratio-1 box is also added at the geometric mean √(s_k·s_{k+1}) of consecutive scales. The number of boxes per cell is 4, 6, 6, 6, 4, 4, which sums to **8,732 predictions** per image.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="SSD300 runs its head on six feature maps: 38 by 38 with 4 boxes, 19 by 19 with 6, 10 by 10 with 6, 5 by 5 with 6, 3 by 3 with 4 and 1 by 1 with 4. That is 8732 default boxes before non-maximum suppression.">
<text class="h" x="20" y="22">SSD300: one head per scale</text>
<text class="s m" x="20" y="40">deeper map = coarser = bigger objects</text>
<text class="s mono" x="20" y="68">conv4_3</text><rect class="bxa" x="120" y="52" width="200" height="20"/><text class="s" x="328" y="67">38×38 · 4 = 5776</text>
<text class="s mono" x="20" y="108">conv7</text><rect class="bxa" x="120" y="92" width="160" height="20"/><text class="s" x="288" y="107">19×19 · 6 = 2166</text>
<text class="s mono" x="20" y="148">conv8_2</text><rect class="bxa" x="120" y="132" width="120" height="20"/><text class="s" x="248" y="147">10×10 · 6 = 600</text>
<text class="s mono" x="20" y="188">conv9_2</text><rect class="bxa" x="120" y="172" width="85" height="20"/><text class="s" x="213" y="187">5×5 · 6 = 150</text>
<text class="s mono" x="20" y="228">conv10_2</text><rect class="bxa" x="120" y="212" width="58" height="20"/><text class="s" x="186" y="227">3×3 · 4 = 36</text>
<text class="s mono" x="20" y="268">conv11_2</text><rect class="bxa" x="120" y="252" width="38" height="20"/><text class="s" x="166" y="267">1×1 · 4 = 4</text>
<text class="h" x="20" y="302">8,732 default boxes → NMS</text>
<text class="s m" x="20" y="322">scales 0.2 → 0.9; ratios 1, 2, 3, 1/2, 1/3</text>
</svg>
<figcaption>Six resolutions, a handful of priors each: small maps handle large objects, the 38×38 map handles small ones.</figcaption>
</figure>

**Matching.** Each ground-truth box is matched to its best prior (by IoU), and any other prior with IoU above 0.5 is matched too. Everything else is negative.

**Hard negative mining.** Sort the negatives by their confidence loss and keep the worst ones, at most three negatives per positive. This is the imbalance fix, and it works: SSD300 reaches 72.1 mAP on VOC2007 at 58 FPS on a Titan X, and SSD500 reaches 75.1 mAP at 23 FPS (the paper's own Table 5). On COCO the same models report 23.2 and 26.8 AP. It still needs NMS.

The weak spots are visible in those numbers: default boxes are hand-shaped, the smallest objects still only have one coarse map, and the 8,732 predictions are mostly redundant.

## RetinaNet: the imbalance is the loss

RetinaNet (Lin et al., ICCV 2017) is the clean argument that one-stage accuracy was never limited by the architecture, only by the loss. Take a standard FPN backbone, put a small classification subnet and a small box subnet on every level, tile 9 anchors per location, and you have ~100k anchors. Train it with ordinary cross entropy and it is worse than a two-stage detector.

The reason is the loss curve. Cross entropy for a positive example is −log(p). At p = 0.9, an example the model already classifies correctly, it is still 0.105; hundreds of thousands of such examples dominate the sum. **Focal loss** multiplies it by (1 − p)^γ:

```text
FL(p_t) = -α_t (1 - p_t)^γ log(p_t)      γ = 2, α = 0.25
```

At p = 0.9 with γ = 2 the weight is (0.1)² = 0.01, so the loss falls from 0.105 to about 0.001, a hundredfold cut. At p = 0.5 the weight is 0.25; at p = 0.1 it is 0.81. The loss now concentrates on examples the model has not learned yet. α = 0.25 balances the positive and negative classes on top of that.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Cross entropy and focal loss plotted against the predicted probability of the true class. Cross entropy falls steadily; focal loss with gamma equal to 2 collapses toward zero once the prediction is confident, so easy examples stop contributing.">
<text class="h" x="20" y="22">loss on one example</text>
<path class="gr" d="M60,40 V240 H440"/>
<text class="s m" x="52" y="44" text-anchor="end">3</text>
<text class="s m" x="52" y="111" text-anchor="end">2</text>
<text class="s m" x="52" y="178" text-anchor="end">1</text>
<text class="s m" x="52" y="244" text-anchor="end">0</text>
<text class="s m" x="60" y="258" text-anchor="middle">0</text>
<text class="s m" x="250" y="258" text-anchor="middle">0.5</text>
<text class="s m" x="440" y="258" text-anchor="middle">1</text>
<text class="s m" x="250" y="280" text-anchor="middle">p = predicted probability of the true class</text>
<polyline class="ln" points="79,40 98,86 136,133 174,160 212,179 250,194 288,206 326,216 364,225 402,233 421,237 436,239"/>
<polyline class="la" points="79,60 98,116 136,171 174,201 212,218 250,228 288,234 326,238 364,239 402,240 421,240 436,240"/>
<text class="s ac" x="300" y="100">focal, γ = 2</text>
<text class="s m" x="300" y="150">cross entropy</text>
<path class="la dash" d="M402,233 V240"/>
<text class="s m" x="402" y="272" text-anchor="middle">p = 0.9</text>
<text class="s" x="300" y="190">CE 0.105 → FL 0.001</text>
</svg>
<figcaption>Same example, two losses: focal loss keeps the gradient where the model is wrong and almost removes it where it is right.</figcaption>
</figure>

**Assignment.** RetinaNet uses IoU thresholds rather than SSD's per-cell priors: an anchor with IoU ≥ 0.5 to a ground truth is positive, [0.4, 0.5) is ignored (neither rewarded nor punished), and the rest is negative. The FPN levels are P3–P7, with anchors of three scales and three ratios per level.

**Result.** ResNet-101-FPN reaches **39.1 AP** on COCO test-dev at 5 FPS; ResNeXt-101-FPN reaches 40.8 AP. That was two-stage accuracy at one-stage speed. Focal loss alone added 3.2 AP over the best OHEM baseline, which is the cleanest evidence that the loss, not the head, was the bottleneck. One detail from the paper matters in practice: the last classification layer's bias is initialized to −log((1−π)/π) with π = 0.01, otherwise the huge background loss at step 0 destabilizes training.

## YOLO: detection as one regression

YOLO v1 (Redmon et al., 2015/2016) made the strongest possible version of the one-stage claim: detection is not classification over regions at all, it is a single regression from pixels to a fixed-size tensor.

### The grid

The image is divided into an S×S grid (S = 7). The cell that contains an object's **center** is responsible for detecting it. Each cell predicts B bounding boxes (B = 2), each with five numbers: x, y, w, h and a confidence score; plus C class probabilities (C = 20 for VOC). The output is:

```text
S × S × (B × 5 + C) = 7 × 7 × (2 × 5 + 20) = 7 × 7 × 30
```

That is **98 boxes** per image. Note the v1 quirk: the class probabilities are per *cell*, not per box. Both boxes in a cell share one class vector, which is why v1 could only ever predict one class per cell even with two boxes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 7 by 7 grid where one highlighted cell predicts two boxes of five numbers each plus 20 class probabilities, for 30 numbers per cell and a 7 by 7 by 30 output tensor.">
<text class="h" x="20" y="22">one cell of the 7 × 7 grid</text>
<path class="gr" d="M20,40 V208 M44,40 V208 M68,40 V208 M92,40 V208 M116,40 V208 M140,40 V208 M164,40 V208 M188,40 V208"/>
<path class="gr" d="M20,40 H188 M20,64 H188 M20,88 H188 M20,112 H188 M20,136 H188 M20,160 H188 M20,184 H188 M20,208 H188"/>
<rect class="bxa" x="116" y="112" width="24" height="24"/>
<circle class="fo" cx="128" cy="124" r="3"/>
<text class="h" x="210" y="52">the cell predicts</text>
<rect class="bx" x="210" y="64" width="250" height="26" rx="4"/><text class="s mono" x="220" y="82">box 1: x y w h conf</text>
<rect class="bx" x="210" y="94" width="250" height="26" rx="4"/><text class="s mono" x="220" y="112">box 2: x y w h conf</text>
<rect class="bxa" x="210" y="124" width="250" height="74" rx="4"/><text class="s mono" x="220" y="144">20 class scores</text><text class="s mono ok" x="220" y="168">dog 0.91</text><text class="s mono" x="220" y="188">cat 0.02</text>
<text class="s m" x="210" y="222">2 × 5 + 20 = 30 numbers</text>
<text class="s ac" x="210" y="246">output: 7 × 7 × 30</text>
<text class="s m" x="20" y="240">98 boxes = 7 × 7 × 2</text>
<text class="s m" x="20" y="262">a cell owns an object when</text>
<text class="s m" x="20" y="278">its centre falls inside the cell</text>
</svg>
<figcaption>The whole detection head is this one tensor: no proposals, no per-region crops, just a fixed grid of predictions.</figcaption>
</figure>

### v1: the direct approach

The network is 24 conv layers followed by 2 fully connected layers (a GoogLeNet-inspired trunk, 448×448 input). It is trained end to end on a sum-squared-error loss, with three hand-tuned pieces:

- **λ_coord = 5** to make localization count more than classification,
- **λ_noobj = 0.5** to stop empty cells from dominating,
- **√w and √h** so small box errors are not drowned by large ones.

The confidence target is IoU between the predicted box and the ground truth, so the model learns both "is there an object" and "how good is my box".

It runs at **45 FPS** on a Titan X and reaches 63.4 mAP on VOC2007; Fast YOLO, a smaller network, runs at **155 FPS** with 52.7 mAP, still twice the mAP of other real-time detectors of the time. The error analysis in the paper is as interesting as the numbers: compared with Fast R-CNN, YOLO makes *more localization errors* but *fewer background false positives*, because it sees the whole image at once rather than a pile of crops.

The limits come from the tensor shape. Two boxes per cell means a cell cannot separate three nearby objects; the 7×7 grid is coarse for small objects; the fully connected layers fix the input size.

### v2 and v3: borrow what works

**YOLOv2 / YOLO9000** (2016) is a list of fixes, each measured:

- batch norm on every conv layer (+2 mAP),
- a 448×448 classifier fine-tune before detection,
- **anchor boxes** with 5 priors chosen by k-means on the dataset (+7 recall over hand-picked boxes),
- **direct location prediction**: sigmoid on x, y so the box stays in its cell,
- a passthrough layer to keep fine-grained features,
- **multi-scale training**: the same net trained at 320 to 608 px in steps of 32, so you pick speed or accuracy at test time.

With Darknet-19 it gets **76.8 mAP at 67 FPS** and 78.6 mAP at 40 FPS on VOC2007. The 416×416 input gives a 13×13 grid (odd size, so one cell is the center). YOLO9000 extends this with a WordTree to detect 9,000 classes by training on detection and classification data together.

**YOLOv3** (2018) is the "incremental improvement" that became the long-lived baseline:

- **Darknet-53**, residual blocks, much better than Darknet-19.
- **Three prediction scales** (13², 26², 52²) with **9 anchors**, three per scale, upsampling and concatenating the previous level's features: an FPN in all but name.
- **Logistic classifiers** instead of softmax, so classes need not be exclusive (person and rider can both be true).
- Better box parameterization: sigmoid for x, y, exp for w, h relative to the prior.

At 320 px it runs in 22 ms at 28.2 mAP; at full resolution it reaches **57.9 AP50 in 51 ms**, against RetinaNet's 57.5 AP50 at 198 ms. Same accuracy, roughly four times faster.

A useful negative result is buried in the paper's "things we tried that didn't work": **focal loss hurt YOLOv3 by about 2 mAP**. The loss that saved RetinaNet did not help a model whose anchors were already well matched and whose positive/negative ratio was far less extreme. Loss fixes are not universal; they fix a specific failure.

### v4, v5, v7: the engineering era

**YOLOv4** (Bochkovskiy, Wang, Liao, 2020) is a controlled study of everything that might help, split into *bag of freebies* (training-only tricks) and *bag of specials* (inference-costly modules):

- backbone **CSPDarknet53** (cross-stage partial connections),
- **SPP** over the backbone output to widen the receptive field,
- **PANet** neck instead of FPN, adding a bottom-up path,
- **Mish** activation, **Mosaic** and CutMix augmentation, **CIoU** loss, CmBN, DropBlock, self-adversarial training.

It reaches **43.5 AP on COCO and 65.7 AP50 at about 65 FPS on a V100**, roughly twice the speed of EfficientDet at comparable accuracy. The lasting contribution is the vocabulary: it made clear that most of the gain in modern detectors comes from many small training choices, not one architecture idea.

**YOLOv5** (Ultralytics, June 2020) deliberately has **no paper**. It is a clean PyTorch implementation of a CSP backbone with a PANet neck and an anchor-based head, plus autoanchor, mosaic, and above all a usable ecosystem: `yolov5n/s/m/l/x`, one-line training, and export to ONNX, CoreML, TFLite and TensorRT. It won not by inventing a block but by being the first YOLO you could actually ship without fighting a C build.

**YOLOv7** (Wang, Bochkovskiy, Liao, July 2022) returns to architecture research:

- **E-ELAN** (extended efficient layer aggregation) to scale the computation without breaking the gradient path,
- **planned re-parameterization**: extra branches at train time that fold into plain conv at inference,
- **auxiliary head with coarse-to-fine lead-head guided assignment**: a coarse auxiliary head assigns targets, a fine lead head learns from them.

It reports **56.8 AP at 30+ FPS on V100**, and claims the best accuracy across 5–160 FPS at release.

### v6, v8–v11: after the name split

From 2022 the version numbers stop describing one project. Each of these is a separate team's detector that happens to use the name.

- **YOLOv6** (Meituan, 2022): an industrial deployment toolkit. RepVGG-style re-parameterizable backbone, decoupled head, anchor-free assignment, distillation. Reported 35.9 AP at 1,234 FPS for the nano model and 43.5 AP at 495 FPS for the small on a T4.
- **YOLOv8** (Ultralytics, January 2023): **anchor-free decoupled head**, **C2f** blocks (all bottleneck outputs concatenated), **task-aligned assignment** (TAL), and **distribution focal loss** (DFL) with `reg_max = 16` to model the box edges as distributions. It also unified detect/segment/pose/classify under one Python API. No paper; the docs are the source.
- **YOLOv9** (Wang, Yeh, Liao, February 2024): **programmable gradient information** (PGI) and **GELAN**. The argument is about the information bottleneck: a deep net loses information about the input that the objective still needs, so PGI adds a lightweight auxiliary reversible branch whose gradient is more reliable, while GELAN mixes ELAN and CSP for parameter efficiency. YOLOv9-E reports 55.6 AP on COCO.
- **YOLOv10** (Tsinghua, May 2024): the first genuinely **NMS-free** YOLO. **Consistent dual assignments** train with both a one-to-many head (rich supervision) and a one-to-one head (exactly one prediction per object), and inference uses the one-to-one head, so no NMS. Plus rank-guided block design, large-kernel depthwise convs and partial self-attention. It reports the S model 1.8× faster than RT-DETR-R18, and the B model 46% lower latency than YOLOv9-C.
- **YOLO11** (Ultralytics, September 2024): **C3k2** blocks (a C2f whose repeating unit is a configurable C3k or bottleneck) and **C2PSA** (attention at the end of the backbone), SPPF. The 11m model reports 22% fewer parameters than 8m at similar accuracy.

- **YOLO-World** (Tencent, January 2024) is the interesting break in direction: **open-vocabulary** detection. A CLIP text encoder embeds class names; a region-text contrastive loss aligns boxes to text during pretraining; the **RepVL-PAN** lets text guide the neck (text-guided CSPLayer) and pools image features for the text embeddings. At inference a fixed vocabulary can be re-parameterized into the model weights ("offline vocabulary"), so speed stays YOLO-like. It reports 35.4 AP on LVIS zero-shot at 52 FPS on a V100, against open-vocab detectors that are much slower.

## Timeline comparison

<figure class="dg">
<svg viewBox="0 0 480 350" role="img" aria-label="A timeline of YOLO releases from YOLOv1 in 2015 through YOLOv11 in 2024, showing that the versions come from different teams: Redmon and Bochkovskiy and Wang, Ultralytics, Meituan, Tsinghua, and Tencent for YOLO-World.">
<text class="h" x="20" y="22">YOLO releases: one name, many teams</text>
<path class="gr" d="M70,40 V328"/>
<text class="s mono m" x="4" y="56">2015 Jun</text><rect class="bxa" x="66" y="48" width="8" height="8"/><text class="s mono" x="84" y="56">v1</text><text class="s" x="150" y="56">one net, 7×7 grid, 45 FPS</text>
<text class="s mono m" x="4" y="80">2016 Dec</text><rect class="bxa" x="66" y="72" width="8" height="8"/><text class="s mono" x="84" y="80">v2</text><text class="s" x="150" y="80">anchors, BN, Darknet-19</text>
<text class="s mono m" x="4" y="104">2018 Apr</text><rect class="bxa" x="66" y="96" width="8" height="8"/><text class="s mono" x="84" y="104">v3</text><text class="s" x="150" y="104">3 scales, 9 anchors, logistic</text>
<text class="s mono m" x="4" y="128">2020 Apr</text><rect class="bxa" x="66" y="120" width="8" height="8"/><text class="s mono" x="84" y="128">v4</text><text class="s" x="150" y="128">CSP, SPP, PAN, trick study</text>
<text class="s mono m" x="4" y="152">2020 Jun</text><rect class="bxa" x="66" y="144" width="8" height="8"/><text class="s mono" x="84" y="152">v5</text><text class="s" x="150" y="152">Ultralytics PyTorch, no paper</text>
<text class="s mono m" x="4" y="176">2022 Jul</text><rect class="bxa" x="66" y="168" width="8" height="8"/><text class="s mono" x="84" y="176">v7</text><text class="s" x="150" y="176">E-ELAN, lead head</text>
<text class="s mono m" x="4" y="200">2022 Sep</text><rect class="bxa" x="66" y="192" width="8" height="8"/><text class="s mono" x="84" y="200">v6</text><text class="s" x="150" y="200">Meituan industrial, RepVGG</text>
<text class="s mono m" x="4" y="224">2023 Jan</text><rect class="bxa" x="66" y="216" width="8" height="8"/><text class="s mono" x="84" y="224">v8</text><text class="s" x="150" y="224">anchor-free, DFL, C2f</text>
<text class="s mono m" x="4" y="248">2024 Jan</text><rect class="bxa" x="66" y="240" width="8" height="8"/><text class="s mono" x="84" y="248">World</text><text class="s" x="150" y="248">open vocabulary, CLIP text</text>
<text class="s mono m" x="4" y="272">2024 Feb</text><rect class="bxa" x="66" y="264" width="8" height="8"/><text class="s mono" x="84" y="272">v9</text><text class="s" x="150" y="272">PGI, GELAN</text>
<text class="s mono m" x="4" y="296">2024 May</text><rect class="bxa" x="66" y="288" width="8" height="8"/><text class="s mono" x="84" y="296">v10</text><text class="s" x="150" y="296">NMS-free dual assignment</text>
<text class="s mono m" x="4" y="320">2024 Sep</text><rect class="bxa" x="66" y="312" width="8" height="8"/><text class="s mono" x="84" y="320">v11</text><text class="s" x="150" y="320">C3k2, C2PSA</text>
</svg>
<figcaption>The numbers look like one family tree. They are not: Redmon/Darknet, Ultralytics, Meituan, Wang's group and Tsinghua each own different versions.</figcaption>
</figure>

| Version | Date | Team | Backbone | Head / idea | Reported |
|---|---|---|---|---|---|
| YOLOv1 | 2015/16 | Redmon (Darknet) | 24 conv + 2 FC | 7×7 grid, 2 boxes, regression | 63.4 mAP VOC07 at 45 FPS |
| YOLOv2 | 2016 | Redmon | Darknet-19 | anchors (k-means), BN, multi-scale | 76.8 mAP at 67 FPS |
| YOLOv3 | 2018 | Redmon | Darknet-53 | 3 scales, 9 anchors, logistic | 57.9 AP50 at 51 ms |
| YOLOv4 | 2020 | Bochkovskiy, Wang | CSPDarknet53 | SPP + PANet, BoF/BoS | 43.5 AP COCO at ~65 FPS |
| YOLOv5 | 2020 | Ultralytics | CSP | PyTorch, autoanchor, export | no paper |
| YOLOv6 | 2022 | Meituan | RepVGG-style | decoupled head, distillation | 43.5 AP (s) at 495 FPS |
| YOLOv7 | 2022 | Wang, Bochkovskiy | E-ELAN | planned re-param, lead head | 56.8 AP at 30+ FPS |
| YOLOv8 | 2023 | Ultralytics | C2f | anchor-free, TAL, DFL | no paper |
| YOLOv9 | 2024 | Wang, Yeh, Liao | GELAN | PGI, reversible branch | 55.6 AP (E) |
| YOLOv10 | 2024 | Tsinghua | rank-guided | dual assignment, NMS-free | 46% lower latency than v9-C |
| YOLO11 | 2024 | Ultralytics | C3k2 | C2PSA attention | 22% fewer params than v8m |
| YOLO-World | 2024 | Tencent | YOLO + CLIP | region-text contrastive, RepVL-PAN | 35.4 AP LVIS at 52 FPS |

Numbers are as reported by each paper or docs, on different hardware, input sizes and datasets (VOC2007 vs COCO vs LVIS). Treat the table as a map of claims, not a fair ranking.

## What actually changed

Under the version churn, the one-stage detector changed in four durable steps:

1. **Dense prediction** (YOLOv1, SSD): no proposals; score every location once.
2. **Multi-scale heads** (SSD, YOLOv3, FPN): different levels answer for different object sizes.
3. **A loss that survives imbalance** (SSD hard negative mining, RetinaNet focal loss, YOLO's λ terms): the difference between a detector that trains and one that does not.
4. **Assignment and decode** (from anchors to anchor-free points, TAL, DFL, dual assignment): the part that still drives the modern numbers, and the part that finally removed NMS in YOLOv10.

The name is branding; the ideas are the lineage.

## Sources

- YOLOv1: https://arxiv.org/abs/1506.02640 (CVPR 2016 paper: https://openaccess.thecvf.com/content_cvpr_2016/papers/Redmon_You_Only_Look_CVPR_2016_paper.pdf)
- YOLOv2 / YOLO9000: https://arxiv.org/abs/1612.08242
- YOLOv3: https://arxiv.org/abs/1804.02767
- YOLOv4: https://arxiv.org/abs/2004.10934
- YOLOv5 docs: https://docs.ultralytics.com/models/yolov5/
- YOLOv6: https://arxiv.org/abs/2209.02976
- YOLOv7: https://arxiv.org/abs/2207.02696 (CVPR 2023 version)
- YOLOv8 docs: https://docs.ultralytics.com/models/yolov8/
- YOLOv9: https://arxiv.org/abs/2402.13616
- YOLOv10: https://arxiv.org/abs/2405.14458
- YOLO11 docs: https://docs.ultralytics.com/models/yolo11/
- YOLO-World: https://arxiv.org/abs/2401.17270
- SSD: https://arxiv.org/abs/1512.02325 (torchvision walkthrough: https://pytorch.org/blog/torchvision-ssd-implementation)
- RetinaNet / focal loss: https://arxiv.org/abs/1708.02002
- Survey of the YOLO family: https://arxiv.org/abs/2508.02067
- Ultralytics architecture guide: https://docs.ultralytics.com/guides/yolo-architecture
