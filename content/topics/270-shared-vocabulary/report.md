# 270 — Shared vocabulary (every detector uses these)

**Part:** 07 Computer Vision > Object Detection > Shared vocabulary
**Status:** done
**Method:** start from the long read in this section → confirm each fact against primary papers and the COCO evaluation spec → notes with worked numbers

## What we are looking at

Every detector from R-CNN (2014) to RT-DETR (2024) is a different answer to the same
question: *which objects are where, and how sure am I?* The architectures change, but the
eight ideas below survive all of them, because they are the language the whole family is
written in:

1. **IoU** — how two boxes are compared.
2. **Anchor boxes** — predefined box templates the network adjusts.
3. **Anchor-free detection** — predict boxes from points instead of templates.
4. **NMS** — delete duplicate boxes.
5. **Post-processing** — the decode → threshold → suppress → cap pipeline.
6. **FPN** — features at several scales, so small and large objects both work.
7. **mAP** — ranking quality measured against an IoU threshold.
8. **Speed–accuracy tradeoff** — what you give up for real time.

The long read in this section (`content/book/ch09/05-detection-segmentation.md`) covers
them in passing while telling the detector history. This note slows down and pins each one
with the numbers that matter.

## 1. Bounding boxes and the four numbers

A detector's output is a list of `(class, score, box)`. The box is an axis-aligned
rectangle, written in one of three formats, and mixing them is the classic silent bug:

```text
(x1, y1, x2, y2)   corners          Pascal VOC XML, torchvision.ops.nms
(cx, cy, w, h)     center + size   YOLO labels, many one-stage heads
(x, y, w, h)      top-left + size  COCO annotations
```

Converting is arithmetic, but a box passed as center format to a function expecting
corners is shifted by half its size, and the detector can still "work" while scoring badly.
Check the format at the dataset boundary, not deep inside the model.

## 2. IoU — the one metric everything reuses

**IoU (Intersection over Union)**, the Jaccard index for regions, is

```text
IoU(A, B) = |A ∩ B| / |A ∪ B| = intersection / (area(A) + area(B) − intersection)
```

It is 0 when the boxes do not touch and 1 when they are identical. It is scale-invariant:
the same relative overlap gives the same IoU for a bolt and a forklift, which is why it is
used alike for boxes, segmentation masks and tracking. The quantity is the Jaccard index
(Jaccard, 1912) and the box form is standard in detection (see e.g.
https://giou.stanford.edu/ and https://pyimagesearch.com/2016/11/07/intersection-over-union-iou-for-object-detection/).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A truth box and a predicted box each 100 by 100, shifted by 20 pixels. Their overlap is 80 by 80 = 6,400, the union is 10,000 + 10,000 − 6,400 = 13,600, so IoU is 0.47, below the 0.5 hit threshold.">
<text class="h" x="20" y="24">IoU = overlap / union</text>
<rect class="bx" x="30" y="50" width="100" height="100"/>
<rect class="bxa" x="50" y="70" width="100" height="100"/>
<rect class="bxo" x="50" y="70" width="80" height="80"/>
<text class="s" x="34" y="44">truth</text>
<text class="s ac" x="104" y="190">prediction</text>
<text class="s ok" x="90" y="106" text-anchor="middle">overlap</text>
<text class="s ok" x="90" y="124" text-anchor="middle">80×80</text>
<line class="gr" x1="236" y1="16" x2="236" y2="238"/>
<text class="mono s" x="252" y="46">intersection = 6,400</text>
<text class="mono s" x="252" y="68">union = 10,000 + 10,000</text>
<text class="mono s" x="252" y="86">      − 6,400 = 13,600</text>
<text class="mono s" x="252" y="108">IoU = 6,400 / 13,600</text>
<text class="mono s" x="252" y="126">    ≈ 0.47</text>
<text class="s wa" x="252" y="156">0.47 &lt; 0.5: not a hit</text>
<text class="s m" x="252" y="178">VOC counts a hit at 0.5;</text>
<text class="s m" x="252" y="196">COCO also tests 0.55 … 0.95.</text>
<text class="s ok" x="252" y="224">same ratio for any box size</text>
</svg>
<figcaption>IoU divides the shared area by the total area; the same 100×100 boxes shifted by 20 px score 0.47, just under the classic 0.5 hit threshold.</figcaption>
</figure>

### Thresholds and variants

- **PASCAL VOC** counts a detection correct at **IoU ≥ 0.5** (one threshold).
- **COCO** averages over **IoU 0.50, 0.55, …, 0.95** (ten thresholds), so a detector must
  localize well, not just find objects. COCO's page is the source:
  https://cocodataset.org/#detection-eval
- **GIoU** (Rezatofighi et al., CVPR 2019, https://arxiv.org/abs/1902.09630) fixes the
  zero-gradient problem when boxes do not overlap by subtracting the empty share of the
  smallest enclosing box:
  `GIoU = IoU − |C \ (A ∪ B)| / |C|`.
- **DIoU** adds normalized center distance, **CIoU** also aspect ratio (Zheng et al., AAAI
  2020, https://arxiv.org/abs/1911.08287):
  `DIoU = IoU − d²/c²`, `CIoU = DIoU − αv`.
  These are used as regression *losses*, not only metrics, and DIoU also as an NMS criterion.

The distinction that matters in practice: IoU is the matching rule at evaluation time
(Section 7) and the suppression rule at NMS time (Section 4); GIoU/DIoU/CIoU are mostly
training signals that make box regression converge faster.

## 3. Anchor boxes

Anchors are predefined reference boxes tiled over every feature-map location. Instead of
regressing absolute coordinates, the network predicts an **offset** from the nearest anchor:
"shift by (dx, dy), scale by (dw, dh)". Small offsets are much easier to learn than
coordinates from nothing.

Faster R-CNN (Ren et al., NeurIPS 2015, https://arxiv.org/abs/1506.01497) introduced them
for the Region Proposal Network with **3 scales (128², 256², 512²) × 3 aspect ratios
(1:1, 1:2, 2:1) = 9 anchors per location**. On a 1000×600 image that is roughly 20,000
anchors; the RPN scores all of them and keeps 300 proposals at test time. Training labels
an anchor **positive at IoU ≥ 0.7** with any ground-truth box (or the best anchor for each
object), **negative below 0.3**, and ignores the band in between.

<figure class="dg">
<svg viewBox="0 0 500 300" role="img" aria-label="Left: a 3 by 3 feature grid where one cell carries three anchor shapes, 1:1, 1:2 and 2:1, out of nine per cell. Right: an anchor-free point inside an object box predicts distances to the left, top, right and bottom edges, 50, 40, 70 and 50, plus a center-ness score.">
<text class="h" x="20" y="24">Anchor-based</text>
<rect class="gr" x="20" y="44" width="90" height="90"/>
<line class="gr" x1="50" y1="44" x2="50" y2="134"/>
<line class="gr" x1="80" y1="44" x2="80" y2="134"/>
<line class="gr" x1="20" y1="74" x2="110" y2="74"/>
<line class="gr" x1="20" y1="104" x2="110" y2="104"/>
<rect class="bxa" x="50" y="74" width="30" height="30"/>
<rect class="ln dash" x="56" y="70" width="18" height="38"/>
<rect class="ln dash" x="45" y="79" width="40" height="20"/>
<circle class="fa" cx="65" cy="89" r="3"/>
<text class="s m" x="120" y="64">template +</text>
<text class="s m" x="120" y="82">offset</text>
<text class="s" x="20" y="160">3 scales × 3 ratios</text>
<text class="s" x="20" y="178">= 9 anchors per cell</text>
<text class="s m" x="20" y="196">~20k anchors per image</text>
<line class="gr" x1="250" y1="16" x2="250" y2="286"/>
<text class="h" x="266" y="24">Anchor-free</text>
<rect class="bxa" x="290" y="60" width="120" height="90"/>
<circle class="fo" cx="340" cy="100" r="4"/>
<path class="lo" d="M340,100 H292" marker-end="url(#t270aa)"/>
<path class="lo" d="M340,100 V62" marker-end="url(#t270aa)"/>
<path class="lo" d="M340,100 H408" marker-end="url(#t270aa)"/>
<path class="lo" d="M340,100 V148" marker-end="url(#t270aa)"/>
<text class="s ok" x="300" y="94">l = 50</text>
<text class="s ok" x="346" y="74">t = 40</text>
<text class="s ok" x="386" y="94">r = 70</text>
<text class="s ok" x="346" y="132">b = 50</text>
<text class="s m" x="266" y="180">a point predicts 4 distances</text>
<text class="s m" x="266" y="198">+ center-ness =</text>
<text class="mono s" x="266" y="218">sqrt( min(l,r)/max(l,r)</text>
<text class="mono s" x="266" y="236">   × min(t,b)/max(t,b) )</text>
<text class="s m" x="266" y="264">FCOS, CenterNet, YOLOv8</text>
<defs><marker id="t270aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Anchors start from templates and regress offsets; anchor-free heads start from a point and regress distances to the four edges, with center-ness down-weighting points far from the center.</figcaption>
</figure>

Anchors were the default from 2015 to about 2022, and their cost is real: sizes, ratios,
matching thresholds and per-dataset tuning (often k-means on ground-truth boxes, as in
YOLOv2, https://arxiv.org/abs/1612.08242). SSD (Liu et al., ECCV 2016,
https://arxiv.org/abs/1512.02325) showed the other big anchor idea: put anchors of different
scales on several feature-map levels, small anchors on the high-resolution maps.

## 4. Anchor-free detection

Anchor-free detectors drop the templates and predict boxes from points or keypoints:

- **CornerNet** (Law & Deng, ECCV 2018, https://arxiv.org/abs/1808.01244): two heatmaps for
  top-left and bottom-right corners, then group corners into boxes.
- **CenterNet** (Zhou et al., 2019, https://arxiv.org/abs/1904.07850): one heatmap of object
  *centers*; at each peak regress width, height and a sub-pixel offset. Peaks are found with
  3×3 max-pooling, which replaces NMS, and only the top 100 peaks are kept.
- **FCOS** (Tian et al., ICCV 2019, https://arxiv.org/abs/1904.01355): every foreground pixel
  predicts `(l, t, r, b)` distances to its box's edges plus a **center-ness** score; no
  anchors, no proposals. Center-ness is the formula in the figure and is multiplied into
  the score before NMS, so low-quality edge detections lose ranking.

The trade: fewer hyperparameters and no anchor–object matching, but you need a way to
handle ambiguity when a point lies in two objects (FCOS uses per-level size ranges to
assign objects to FPN levels), and you need center-ness or equivalent to prune bad boxes.
Modern YOLO moved the same way: Ultralytics YOLOv8 (2023) uses an anchor-free, decoupled
head (https://docs.ultralytics.com/models/yolov8), and YOLO26 can even run an NMS-free head
(https://docs.ultralytics.com/models/yolo26).

## 5. NMS — duplicate removal

A dense detector fires many boxes on the same forklift. **Non-Maximum Suppression** keeps
the best one:

```text
NMS(boxes B, scores S, threshold τ):
  D ← {}
  while B not empty:
    m ← argmax S            # most confident box left
    D ← D ∪ {m};  B ← B − m
    for b in B:
      if IoU(m, b) > τ:  B ← B − b     # duplicate of m
  return D
```

Usually τ = 0.5 and the procedure runs **once per class**, so a person box never suppresses
an overlapping bicycle box. torchvision's `nms` is exactly this: it discards a box when its
IoU with a *higher-scoring* box is above the threshold
(https://docs.pytorch.org/vision/stable/ops.html).

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Before NMS, four boxes: A 0.92, B 0.85 overlapping A at IoU 0.62, C 0.55 elsewhere, D 0.40 overlapping C at IoU 0.52. After NMS at threshold 0.5 only A and C remain, because B and D are suppressed.">
<text class="h" x="20" y="24">Before: 4 candidates</text>
<rect class="bxa" x="30" y="40" width="120" height="80"/>
<rect class="bx dash" x="45" y="50" width="120" height="80"/>
<rect class="bxo" x="200" y="60" width="80" height="60"/>
<rect class="bx dash" x="210" y="70" width="90" height="60"/>
<text class="s ac" x="34" y="34">A 0.92</text>
<text class="s" x="138" y="42">B 0.85</text>
<text class="s ok" x="196" y="54">C 0.55</text>
<text class="s" x="288" y="86">D 0.40</text>
<text class="h" x="20" y="166">After NMS, τ = 0.5</text>
<rect class="bxo" x="30" y="182" width="120" height="80"/>
<rect class="bxo" x="200" y="192" width="80" height="60"/>
<text class="s ok" x="34" y="176">A 0.92</text>
<text class="s ok" x="196" y="186">C 0.55</text>
<text class="mono s" x="20" y="288">B: IoU(A,B) = 0.62 &gt; 0.5 → drop</text>
<text class="mono s" x="20" y="306">D: IoU(C,D) = 0.52 &gt; 0.5 → drop</text>
</svg>
<figcaption>Greedy NMS keeps the top box, deletes everything overlapping it above the threshold, then repeats; A and C survive because B and D are duplicates of them.</figcaption>
</figure>

The weakness is crowds: two genuinely different people standing close can overlap more than
0.5, and hard NMS deletes one. **Soft-NMS** (Bodla et al., ICCV 2017,
https://arxiv.org/abs/1704.04503) decays scores instead of deleting:

```text
linear:   s_i ← s_i (1 − IoU)        if IoU ≥ τ
Gaussian: s_i ← s_i exp(−IoU² / σ)   for every box
```

It gained +1.7 mAP on VOC 2007 for both R-FCN and Faster R-CNN, and +1.3 / +1.1 AP on COCO,
with the same complexity as NMS. Variants continue the idea: DIoU-NMS (center distance),
Matrix NMS and Cluster-NMS (parallel/vectorized), Fast NMS, and Weighted Boxes Fusion (merge
instead of delete). At the other end, DETR deletes the need for NMS: one-to-one Hungarian
matching during training gives each object exactly one query, so there is nothing to
deduplicate (Carion et al., ECCV 2020, https://arxiv.org/abs/2005.12872).

One cost fact worth carrying: NMS is sequential and input-dependent, so it is hard to
optimize away. The RT-DETR authors measured NMS time on COCO and argued it makes "model
FPS" misleading; they benchmark end-to-end latency instead (Zhao et al., CVPR 2024,
https://arxiv.org/abs/2304.08069).

## 6. Post-processing strategies

Everything between the raw head output and the final list:

1. **Decode.** Turn per-cell predictions into image-space boxes: add the grid offset,
   multiply by the stride, apply `sigmoid` to scores, `exp` to width/height (anchor heads),
   or use the predicted distances (FCOS) / heatmap peaks (CenterNet).
2. **Score threshold.** Evaluation uses a very low threshold (COCO's default caps at
   100 detections per image; pycocotools sorts by score), while deployment uses a high one.
   Mixing the two makes speed or accuracy claims meaningless.
3. **Per-class or class-agnostic.** Per-class NMS is standard; class-agnostic is cheaper and
   used when classes rarely overlap.
4. **Top-k cap.** Keep at most `max_det` boxes (100 for COCO eval, 300 for many real-time
   models) *after* NMS.
5. **Suppression.** Hard NMS, Soft-NMS, DIoU-NMS, matrix/cluster NMS, or none (DETR-family,
   CenterNet peaks).
6. **Merge / TTA.** Flip or multi-scale test-time augmentation produces several lists;
   Weighted Boxes Fusion (Solovyev et al., 2019, https://arxiv.org/abs/1910.13302) averages
   the boxes of a cluster instead of picking one.
7. **Cleanup.** Clip to image bounds, drop degenerate boxes, convert back to the requested
   format.

The order matters: threshold before NMS or after changes both the count and the score of
what survives; capping before NMS can throw away a true object because 300 duplicates of
another one came first.

## 7. FPN — features at every scale

A backbone naturally produces a pyramid: `C2` stride 4, `C3` stride 8, `C4` stride 16,
`C5` stride 32 (ResNet naming). Deep levels know *what* but have lost *where*; shallow
levels know *where* but are semantically weak.

**FPN** (Lin et al., CVPR 2017, https://arxiv.org/abs/1612.03144) adds a **top-down
pathway** with **lateral connections**:

```text
P5 = 1×1(C5)
P4 = 3×3( 1×1(C4) + upsample×2(P5) )
P3 = 3×3( 1×1(C3) + upsample×2(P4) )
P2 = 3×3( 1×1(C2) + upsample×2(P3) )
```

Every level has `d = 256` channels, so one shared head runs on all of them. Upsampling is
nearest-neighbour; the final 3×3 conv smooths the aliasing. `P6 = stride-2 max-pool(P5)` adds
one coarser level for very large objects.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Backbone maps C5 to C2 on the left, shrinking boxes as depth grows. Lateral 1 by 1 connections feed P5 to P2 on the right, and top-down arrows upsample P5 into P4, P4 into P3, P3 into P2. Each P level has a stride and anchor area: P2 stride 4 with 32 squared anchors up to P5 stride 32 with 256 squared.">
<defs><marker id="t270fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t270fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Bottom-up</text>
<text class="h" x="250" y="22">Top-down + lateral</text>
<rect class="bx" x="20" y="40" width="50" height="24"/><text class="s" x="45" y="57" text-anchor="middle">C5</text>
<rect class="bx" x="20" y="90" width="70" height="24"/><text class="s" x="55" y="107" text-anchor="middle">C4</text>
<rect class="bx" x="20" y="140" width="90" height="24"/><text class="s" x="65" y="157" text-anchor="middle">C3</text>
<rect class="bx" x="20" y="190" width="110" height="24"/><text class="s" x="75" y="207" text-anchor="middle">C2</text>
<rect class="bxa" x="250" y="40" width="50" height="24"/><text class="s" x="275" y="57" text-anchor="middle">P5</text>
<rect class="bxa" x="250" y="90" width="70" height="24"/><text class="s" x="285" y="107" text-anchor="middle">P4</text>
<rect class="bxa" x="250" y="140" width="90" height="24"/><text class="s" x="295" y="157" text-anchor="middle">P3</text>
<rect class="bxa" x="250" y="190" width="110" height="24"/><text class="s" x="305" y="207" text-anchor="middle">P2</text>
<path class="ln" d="M70,52 H248" marker-end="url(#t270fa)"/>
<path class="ln" d="M90,102 H248" marker-end="url(#t270fa)"/>
<path class="ln" d="M110,152 H248" marker-end="url(#t270fa)"/>
<path class="ln" d="M130,202 H248" marker-end="url(#t270fa)"/>
<path class="la" d="M235,64 V88" marker-end="url(#t270fb)"/>
<path class="la" d="M235,114 V138" marker-end="url(#t270fb)"/>
<path class="la" d="M235,164 V188" marker-end="url(#t270fb)"/>
<text class="s ac" x="230" y="80" text-anchor="end">×2</text>
<text class="s ac" x="230" y="130" text-anchor="end">×2</text>
<text class="s ac" x="230" y="180" text-anchor="end">×2</text>
<text class="s m" x="365" y="57">s32 · 256²</text>
<text class="s m" x="365" y="107">s16 · 128²</text>
<text class="s m" x="365" y="157">s8 · 64²</text>
<text class="s m" x="365" y="207">s4 · 32²</text>
<text class="s m" x="20" y="252">lateral: 1×1 conv to 256 ch · merge: add · output: 3×3 conv</text>
<text class="s m" x="20" y="274">P6 = stride-2 pool of P5, anchors 512² (stride 64)</text>
<text class="s ok" x="20" y="296">each level owns one object size: 15 anchors over P2–P6</text>
</svg>
<figcaption>The top-down path carries semantics to fine maps, lateral 1×1 connections add the precise bottom-up detail, and each output level gets anchors sized to its stride.</figcaption>
</figure>

Why it matters: FPN raised RetinaNet's small-object AP by 5.8 points on COCO in the
RetinaNet paper (Lin et al., ICCV 2017, https://arxiv.org/abs/1708.02002), and it became the
universal neck for Faster R-CNN, Mask R-CNN, RetinaNet, FCOS and EfficientDet. Later
variants add a bottom-up path (PANet, https://arxiv.org/abs/1803.01534) or weighted
bidirectional fusion (BiFPN in EfficientDet, https://arxiv.org/abs/1911.09070).

## 8. mAP — ranking and overlap together

A detector outputs a **ranked** list (by score). For one class and one IoU threshold:

1. Sort detections by confidence, highest first.
2. Walk the list; match each box to an unmatched ground-truth box of the same class with
   IoU ≥ threshold. A match is a true positive (TP); otherwise false positive (FP).
   Unmatched ground truth at the end is a false negative (FN).
3. At each rank k compute `precision = TP/(TP+FP)` and `recall = TP/(TP+FN)`.
4. Smooth precision into its monotone envelope: `p_interp(r) = max over r' ≥ r of p(r')`.
5. **AP** is the area under that envelope. **mAP** is the mean of AP over classes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Precision-recall curve for one class with four ground truths and six ranked detections: TP, FP, TP, FP, TP, TP. The raw curve zigzags through precision 1, 0.5, 0.667, 0.5, 0.6, 0.667 at recalls 0.25, 0.25, 0.5, 0.5, 0.75, 1. The monotone envelope is 1 up to recall 0.25 then 0.667, giving AP 0.75.">
<line class="ln" x1="60" y1="240" x2="410" y2="240"/>
<line class="ln" x1="60" y1="240" x2="60" y2="36"/>
<line class="gr dash" x1="60" y1="140" x2="400" y2="140"/>
<line class="gr dash" x1="60" y1="40" x2="400" y2="40"/>
<line class="gr dash" x1="145" y1="40" x2="145" y2="240"/>
<line class="gr dash" x1="230" y1="40" x2="230" y2="240"/>
<line class="gr dash" x1="315" y1="40" x2="315" y2="240"/>
<text class="s m" x="52" y="244" text-anchor="end">0</text>
<text class="s m" x="52" y="144" text-anchor="end">0.5</text>
<text class="s m" x="52" y="44" text-anchor="end">1</text>
<text class="s m" x="60" y="258" text-anchor="middle">0</text>
<text class="s m" x="145" y="258" text-anchor="middle">0.25</text>
<text class="s m" x="230" y="258" text-anchor="middle">0.5</text>
<text class="s m" x="315" y="258" text-anchor="middle">0.75</text>
<text class="s m" x="400" y="258" text-anchor="middle">1</text>
<text class="s m" x="400" y="276" text-anchor="middle">recall</text>
<text class="s m" x="24" y="36">precision</text>
<path class="la" d="M60,40 L145,40 L145,140 L230,106.7 L230,140 L315,120 L400,106.7"/>
<path class="lo" d="M60,40 H145 V106.7 H400"/>
<circle class="fa" cx="145" cy="40" r="3"/><circle class="fa" cx="145" cy="140" r="3"/>
<circle class="fa" cx="230" cy="106.7" r="3"/><circle class="fa" cx="230" cy="140" r="3"/>
<circle class="fa" cx="315" cy="120" r="3"/><circle class="fa" cx="400" cy="106.7" r="3"/>
<text class="s ac" x="250" y="170">raw ranking</text>
<text class="s ok" x="300" y="92">envelope</text>
<text class="mono s" x="60" y="292">AP = Σ (R_k − R_{k−1}) · P_interp(R_k) = 0.75</text>
</svg>
<figcaption>Six ranked detections against four objects give a zigzag precision-recall curve; AP is the area under its smoothed envelope, 0.75 here.</figcaption>
</figure>

Then the averages stack:

- **AP per class**, then **mAP** = mean over C classes.
- **mAP@0.5** (VOC-style) counts any box with IoU ≥ 0.5 as correct. **mAP@0.75** is strict.
- **COCO AP** = mean over the 10 IoU thresholds 0.50:0.05:0.95, using 101 recall samples.
  COCO calls this "AP" and notes there is no distinction from "mAP"
  (https://cocodataset.org/#detection-eval). pycocotools is the reference implementation
  (`cocoeval.py`).
- **AP_S / AP_M / AP_L** split by object area: small &lt; 32², medium 32²–96², large &gt; 96².
  Always look at AP_S: a model can win overall and still be useless on small objects.

Two practical traps:

- AP only cares about the **order** of detections, so any strictly increasing rescaling of
  scores leaves it unchanged. A model with poorly calibrated scores can still have good AP.
- Numbers are comparable only under the same rule. 11-point VOC AP, all-point VOC AP and
  101-point COCO AP of the same detections differ; AP@0.5 and AP@[.5:.95] differ a lot.
  Always state dataset + IoU rule + interpolation.

## 9. Speed–accuracy tradeoff

Detection is a deployment problem as much as an accuracy problem. The tradeoff has several
knobs, and they are not interchangeable:

- **Input resolution.** RetinaNet-50-FPN on COCO: 400 px → 30.5 AP at 64 ms; 600 px →
  34.3 AP at 98 ms; 800 px → 35.7 AP at 153 ms (RetinaNet paper, Table 1e). Same model,
  more pixels, more accuracy, more time.
- **Backbone.** RetinaNet-101 at 800 px: 37.8 AP at 198 ms vs 35.7 AP at 153 ms for
  ResNet-50. Depth buys accuracy, not speed.
- **Architecture family.** Two-stage detectors spend a proposal step for accuracy;
  one-stage detectors skip it for speed; transformer detectors remove NMS but pay attention
  cost. The frontier moves: RT-DETR-R50 reaches 53.1 AP at 108 FPS on a T4, and R101 54.3 AP
  at 74 FPS (https://arxiv.org/abs/2304.08069), numbers no 2017 detector approached.
- **Post-processing.** NMS is sequential and grows with the number of boxes; it can be a
  large share of end-to-end latency for small models (the YOLOv10 paper measures it as the
  dominant part of YOLOv8n latency, https://arxiv.org/abs/2405.14458). NMS-free heads trade a
  little accuracy for predictable latency.
- **Scaling.** EfficientDet shows compound scaling of backbone, BiFPN and resolution:
  D0 33.8 AP at 2.5 GFLOPs up to D7 52.2 AP at 325 GFLOPs
  (https://arxiv.org/abs/1911.09070).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="COCO AP against frames per second. Faster R-CNN FPN is about 36 AP near 6 FPS, RetinaNet-101-800 about 38 AP near 5 FPS, YOLOv8-L about 53 AP at 71 FPS, RT-DETR-R101 54.3 AP at 74 FPS and RT-DETR-R50 53.1 AP at 108 FPS. The frontier moves up and right from 2017 to 2024.">
<line class="ln" x1="60" y1="240" x2="440" y2="240"/>
<line class="ln" x1="60" y1="240" x2="60" y2="40"/>
<text class="s m" x="58" y="256" text-anchor="middle">0</text>
<text class="s m" x="182" y="256" text-anchor="middle">40</text>
<text class="s m" x="306" y="256" text-anchor="middle">80</text>
<text class="s m" x="430" y="256" text-anchor="middle">120</text>
<text class="s m" x="250" y="278" text-anchor="middle">FPS (higher is better)</text>
<text class="s m" x="20" y="40">AP</text>
<text class="s m" x="52" y="244" text-anchor="end">30</text>
<text class="s m" x="52" y="145" text-anchor="end">43</text>
<text class="s m" x="52" y="50" text-anchor="end">56</text>
<path class="gr dash" d="M78,195 C150,170 240,110 394,71"/>
<circle class="fa" cx="78" cy="195" r="4"/><text class="s ac" x="88" y="199">Faster R-CNN-FPN 36.2</text>
<circle class="fa" cx="76" cy="183" r="4"/><text class="s ac" x="88" y="180">RetinaNet-101 37.8</text>
<circle class="fo" cx="279" cy="73" r="4"/><text class="s ok" x="270" y="62" text-anchor="end">YOLOv8-L 52.9</text>
<circle class="fo" cx="288" cy="62" r="4"/><text class="s ok" x="298" y="58">RT-DETR-R101 54.3</text>
<circle class="fo" cx="393" cy="71" r="4"/><text class="s ok" x="388" y="88" text-anchor="end">RT-DETR-R50 53.1</text>
<text class="s m" x="130" y="140">frontier 2017 → 2024</text>
</svg>
<figcaption>Every generation pushes the curve up and to the right; exact FPS depends on the GPU (M40 for the 2017 points, T4 for the 2024 ones), so read the shape, not the gap.</figcaption>
</figure>

The honest way to report a detector is a table with AP@[.5:.95], AP50, AP75, AP_S/M/L,
latency in ms, FPS, input size, batch size and hardware. A single FPS number without the
rest is marketing.

## The whole vocabulary on one line

`image → FPN features → anchors or points → boxes + scores → decode → threshold → NMS (or
not) → ranked list → match at IoU → AP → mAP`, and the design pressure is always the same:
how much accuracy do you buy with how much latency.

## Sources

- COCO detection evaluation: https://cocodataset.org/#detection-eval ; pycocotools
  `cocoeval.py`: https://github.com/cocodataset/cocoapi
- Everingham et al., PASCAL VOC: http://host.robots.ox.ac.uk/pascal/VOC/
- Jaccard (1912), GIoU: https://giou.stanford.edu/ ; Rezatofighi et al.:
  https://arxiv.org/abs/1902.09630
- Zheng et al., DIoU/CIoU: https://arxiv.org/abs/1911.08287
- Ren et al., Faster R-CNN: https://arxiv.org/abs/1506.01497
- Liu et al., SSD: https://arxiv.org/abs/1512.02325
- Redmon et al., YOLO: https://arxiv.org/abs/1506.02640 ; Redmon & Farhadi, YOLO9000:
  https://arxiv.org/abs/1612.08242
- Lin et al., FPN: https://arxiv.org/abs/1612.03144 ; RetinaNet/focal loss:
  https://arxiv.org/abs/1708.02002
- Liu et al., PANet: https://arxiv.org/abs/1803.01534 ; Tan et al., EfficientDet:
  https://arxiv.org/abs/1911.09070
- Law & Deng, CornerNet: https://arxiv.org/abs/1808.01244 ; Zhou et al., CenterNet:
  https://arxiv.org/abs/1904.07850 ; Tian et al., FCOS: https://arxiv.org/abs/1904.01355
- Bodla et al., Soft-NMS: https://arxiv.org/abs/1704.04503 ; Solovyev et al., WBF:
  https://arxiv.org/abs/1910.13302
- Carion et al., DETR: https://arxiv.org/abs/2005.12872 ; Zhu et al., Deformable DETR:
  https://arxiv.org/abs/2010.04159 ; Zhang et al., DINO: https://arxiv.org/abs/2203.03605
- Zhao et al., RT-DETR: https://arxiv.org/abs/2304.08069 ; Wang et al., YOLOv10:
  https://arxiv.org/abs/2405.14458
- Ultralytics docs: https://docs.ultralytics.com/models/yolov8 ,
  https://docs.ultralytics.com/models/yolo26
