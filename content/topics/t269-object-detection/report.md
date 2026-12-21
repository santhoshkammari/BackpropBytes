# 269 — Object Detection

**Part:** 07 Computer Vision > Object Detection > Object Detection
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers (abstracts and full text) → cross-check with the section long read and surveys → notes → report

## 1. Detection motivation: the question classification cannot ask

A classifier answers one question: *which class is in this image?* Its output is a fixed vector, one score per class (YOLO, 2016: https://arxiv.org/abs/1506.02640; DETR, 2020: https://arxiv.org/abs/2005.12872). A detector answers a different question: *which objects are in this image, where is each one, and how many are there?* The answer is a **set** of `(box, class, score)` triples whose size changes from image to image. A warehouse camera may see two people in one frame and twenty in the next (section long read: `content/book/ch09/05-detection-segmentation.md`).

That variable cardinality is the defining difficulty. The MultiBox paper states it directly: a network that predicts one box and one confidence per class "cannot handle multiple instances of the same object in the image without naively replicating the number of outputs for each instance" (Erhan et al., 2013: https://arxiv.org/abs/1312.2249). Everything else in detection follows from that sentence: candidates, assignment, suppression and set losses exist to turn a fixed-size network into a variable-size output.

Three framings of the same task:

- **Classification** → one label per image.
- **Localization** → one box per image (the ImageNet localization task that OverFeat won in 2013: https://arxiv.org/abs/1312.6229). This is the narrow sense of "the localization problem": regress four continuous numbers.
- **Detection** → many boxes, each with a label, plus the decision of *how many*. This is localization repeated over an unknown set of objects, with duplicates to resolve.

Segmentation goes one step further and labels every pixel; detection only draws a rectangle around each instance (the three task families are laid out in the section long read, and in the COCO paper: https://arxiv.org/abs/1405.0312).

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Classification gives one label for the whole image. Detection gives a variable number of labelled boxes. Segmentation gives a label for every pixel.">
<text class="h" x="85" y="20" text-anchor="middle">classify</text>
<text class="h" x="240" y="20" text-anchor="middle">detect</text>
<text class="h" x="395" y="20" text-anchor="middle">segment</text>
<rect class="bx" x="20" y="30" width="130" height="80"/>
<rect class="bxa" x="45" y="46" width="80" height="48" rx="4"/>
<text class="s" x="85" y="75" text-anchor="middle">cat</text>
<rect class="bx" x="175" y="30" width="130" height="80"/>
<rect class="bxa" x="190" y="42" width="46" height="40"/>
<rect class="bxo" x="248" y="62" width="44" height="38"/>
<text class="s ac" x="213" y="66" text-anchor="middle">1</text>
<text class="s ok" x="270" y="84" text-anchor="middle">2</text>
<rect class="bx" x="330" y="30" width="130" height="80"/>
<rect class="bxa" x="336" y="36" width="18" height="18"/>
<rect class="bxa" x="354" y="36" width="18" height="18"/>
<rect class="bxa" x="336" y="54" width="18" height="18"/>
<rect class="bxa" x="354" y="54" width="18" height="18"/>
<rect class="bxa" x="372" y="54" width="18" height="18"/>
<rect class="bxa" x="354" y="72" width="18" height="18"/>
<rect class="bxa" x="372" y="72" width="18" height="18"/>
<rect class="bxa" x="354" y="90" width="18" height="18"/>
<rect class="bxo" x="408" y="36" width="18" height="18"/>
<rect class="bxo" x="426" y="36" width="18" height="18"/>
<rect class="bxo" x="408" y="54" width="18" height="18"/>
<rect class="bxo" x="426" y="54" width="18" height="18"/>
<rect class="bxo" x="390" y="72" width="18" height="18"/>
<rect class="bxo" x="408" y="72" width="18" height="18"/>
<rect class="bxo" x="426" y="72" width="18" height="18"/>
<rect class="bxo" x="408" y="90" width="18" height="18"/>
<path class="ln" d="M85,110 V126" marker-end="url(#p269a)"/>
<path class="ln" d="M240,110 V126" marker-end="url(#p269a)"/>
<path class="ln" d="M395,110 V126" marker-end="url(#p269a)"/>
<defs><marker id="p269a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="128" width="130" height="30" rx="4"/>
<text class="s" x="85" y="147" text-anchor="middle">cat 0.98</text>
<rect class="bxo" x="175" y="128" width="130" height="30" rx="4"/>
<text class="s" x="240" y="147" text-anchor="middle">box + class, × N</text>
<rect class="bxo" x="330" y="128" width="130" height="30" rx="4"/>
<text class="s" x="395" y="147" text-anchor="middle">H × W labels</text>
<text class="s m" x="85" y="178" text-anchor="middle">one fixed vector</text>
<text class="s wa" x="240" y="178" text-anchor="middle">N is unknown</text>
<text class="s m" x="395" y="178" text-anchor="middle">one label per pixel</text>
</svg>
<figcaption>The output type is the whole design problem: a fixed vector, a variable-size set, or a dense map.</figcaption>
</figure>

Why boxes at all? A box is cheap to annotate, cheap to predict and cheap to compare. It is also a blunt description: an angled object gets a rectangle full of background, and two overlapping objects get boxes that overlap even when the objects do not (section long read). That bluntness is why the **localization problem** is not "predict the exact object outline" but "predict a box good enough that a downstream consumer can use it" — and why the metric (IoU-based) is part of the definition of success.

## 2. The localization problem

### 2.1 Four numbers, several conventions

A box is four numbers, but which four is a convention. The three that appear in every codebase:

| Convention | Numbers | Where it is used |
|---|---|---|
| Corner / Pascal VOC | `(x1, y1, x2, y2)` | VOC annotations, many classic repos |
| COCO | `(x, y, w, h)`, `x, y` = **top-left** | COCO JSON annotations |
| Center / YOLO | `(cx, cy, w, h)`, often divided by image size | YOLO labels |

COCO's own documentation defines the detection annotation as the top-left corner plus width and height (COCO dataset: https://cocodataset.org/#format-data); YOLO's documentation describes its normalized center format (Ultralytics: https://docs.ultralytics.com/datasets/detect/). The conversion is trivial arithmetic, and mixing the conventions is one of the most common silent bugs in detection code: a center-format box read as a corner-format box is shifted by half its size, and nothing crashes.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="One box drawn at x 70, y 50, width 200, height 120. Its top-left corner is 70,50 and its center is 170,110. VOC writes 70,50,270,170; COCO writes 70,50,200,120; YOLO writes 170,110,200,120.">
<text class="h" x="20" y="20">Same box, three number sets</text>
<rect class="bxa" x="70" y="50" width="200" height="120"/>
<path class="ln" d="M70,36 H270" marker-start="url(#p269b)" marker-end="url(#p269b)"/>
<text class="s m" x="170" y="30" text-anchor="middle">w = 200</text>
<path class="ln" d="M60,50 V170" marker-start="url(#p269b)" marker-end="url(#p269b)"/>
<text class="s m" x="54" y="114" text-anchor="end">h=120</text>
<defs><marker id="p269b" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<circle class="fa" cx="70" cy="50" r="4"/>
<text class="s ac" x="80" y="46">top-left (x, y)</text>
<circle class="fo" cx="170" cy="110" r="4"/>
<text class="s ok" x="180" y="114">(cx, cy)</text>
<text class="mono s" x="20" y="196">VOC   (x1, y1, x2, y2) = (70, 50, 270, 170)</text>
<text class="mono s" x="20" y="216">COCO  (x, y, w, h)    = (70, 50, 200, 120)</text>
<text class="mono s" x="20" y="236">YOLO  (cx, cy, w, h)  = (170, 110, 200, 120)</text>
<text class="s wa" x="20" y="254">same box, different numbers → silent bugs</text>
</svg>
<figcaption>The corner is the reference for VOC and COCO, the center for YOLO; converting without checking shifts every box by half its size.</figcaption>
</figure>

Practical rules: store one convention internally, convert at the boundary, assert `x2 > x1` and `y2 > y1`, clip to the image, and remember that `x2` is sometimes inclusive (integer pixel indices) and sometimes exclusive (continuous coordinates).

### 2.2 Regression: predicting continuous coordinates

Once the box is parameterized, predicting it is a regression, and regression has different failure modes from classification:

- **Scale sensitivity.** A 10-pixel error on a 40×40 box is a disaster; on a 140×140 box it is minor. Plain L1/L2 sees both as "10" and weights them equally. IoU sees them differently: the small box drops to IoU 0.60, the large one only to 0.87. That asymmetry is the reason IoU-based losses exist.
- **The IoU plateau.** IoU is 0 whenever two boxes do not overlap, no matter how close they are, so its gradient vanishes exactly where a detector needs help (GIoU, 2019: https://arxiv.org/abs/1902.09630). GIoU adds the area of the smallest enclosing box, DIoU adds center distance, and CIoU adds aspect ratio (DIoU/CIoU, 2019: https://arxiv.org/abs/1911.08287).
- **Parameterization.** A network usually predicts a delta relative to an anchor or a reference: `tx, ty, tw, th`, with widths in log space so that "twice as wide" is a constant step. DETR instead normalizes `(cx, cy, w, h)` to `[0,1]` and lets each learned query predict a box directly (DETR, 2020: https://arxiv.org/abs/2005.12872). Both are regressions; they differ in what the network has to learn from scratch.
- **Ambiguity.** Ground truth is itself noisy: annotators disagree about where a box ends, especially for occluded or amorphous objects. A detector that predicts a slightly different box is not necessarily wrong, which is why the metric tolerates overlap thresholds instead of demanding exact coordinates (COCO: https://arxiv.org/abs/1405.0312).

The modern box losses are exactly this list turned into a loss: smooth L1 on box deltas (Fast R-CNN: https://arxiv.org/abs/1504.08083), then IoU, GIoU, DIoU, CIoU. The progression is a good example of "the metric should be the loss" (GIoU paper).

### 2.3 Assignment: which prediction owns which object?

A dense detector evaluates tens of thousands of candidates per image. The focal-loss paper counts "∼100k locations that densely cover spatial positions, scales, and aspect ratios" (RetinaNet, 2017: https://arxiv.org/abs/1708.02002). Almost all are background. The network therefore needs a rule that says which candidate is responsible for which ground-truth object:

- **One-to-many** (R-CNN family, YOLO, SSD, RetinaNet): every anchor or point with IoU above a threshold is a positive for that object. Many predictions learn the same object; NMS cleans up at inference. This gives dense supervision and fast convergence, but duplicates.
- **One-to-one** (DETR): a Hungarian matching pairs each ground-truth object with exactly one prediction slot; all other slots are trained to "no object". No NMS, but harder optimization and slow convergence (DETR needed 500 epochs; DN-DETR and DAB-DETR attacked exactly that: https://arxiv.org/abs/2201.12329, https://arxiv.org/abs/2203.01305).
- **Hybrid / dual** (YOLOv10, YOLO26): train with both a one-to-many head (rich signal) and a one-to-one head (clean output) (YOLOv10, 2024: https://arxiv.org/abs/2405.14458; YOLO26, 2026: https://arxiv.org/abs/2606.03748).

Anchors were the first practical assignment mechanism. Faster R-CNN centers 9 boxes at every sliding position — 3 scales (128², 256², 512²) × 3 aspect ratios (1:1, 1:2, 2:1) (Faster R-CNN, 2015: https://arxiv.org/abs/1506.01497). The modern alternative is anchor-free: FCOS predicts distances to the four box edges from each point (https://arxiv.org/abs/1904.01355), CenterNet predicts a center heatmap and regresses size (https://arxiv.org/abs/1904.07850), CornerNet predicts paired corners (https://arxiv.org/abs/1808.01244).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: one object with three candidate anchors, two above IoU 0.5 marked positive, so several predictions learn the same object and NMS is needed. Right: four query slots with one Hungarian match to the object, so exactly one slot is positive and no NMS is needed.">
<text class="h" x="120" y="22" text-anchor="middle">one-to-many</text>
<text class="h" x="360" y="22" text-anchor="middle">one-to-one</text>
<rect class="bxo" x="60" y="50" width="80" height="80"/>
<rect class="bxa dash" x="46" y="40" width="104" height="100"/>
<rect class="bxa dash" x="54" y="58" width="92" height="64"/>
<rect class="bxw dash" x="86" y="30" width="44" height="120"/>
<text class="s ok" x="46" y="156">pos 0.72</text>
<text class="s ok" x="46" y="172">pos 0.61</text>
<text class="s wa" x="120" y="172">neg 0.31</text>
<text class="s m" x="120" y="196" text-anchor="middle">many positives</text>
<text class="s wa" x="120" y="214" text-anchor="middle">→ NMS needed</text>
<line class="gr" x1="240" y1="14" x2="240" y2="232"/>
<rect class="bxo" x="320" y="50" width="80" height="80"/>
<rect class="bxa" x="286" y="58" width="30" height="20" rx="3"/>
<rect class="bx" x="286" y="84" width="30" height="20" rx="3"/>
<rect class="bx" x="286" y="110" width="30" height="20" rx="3"/>
<rect class="bx" x="286" y="136" width="30" height="20" rx="3"/>
<path class="la" d="M316,68 C328,68 334,80 342,86" marker-end="url(#p269c)"/>
<path class="ln dash" d="M316,94 C330,94 334,88 342,88"/>
<path class="ln dash" d="M316,120 C330,120 334,92 342,90"/>
<path class="ln dash" d="M316,146 C330,146 334,96 342,92"/>
<defs><marker id="p269c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="410" y="86">match</text>
<text class="s m" x="410" y="110">∅</text>
<text class="s m" x="410" y="132">∅</text>
<text class="s m" x="410" y="154">∅</text>
<text class="s m" x="360" y="196" text-anchor="middle">exactly one positive</text>
<text class="s ok" x="360" y="214" text-anchor="middle">→ no NMS</text>
</svg>
<figcaption>One-to-many assignment gives every matching anchor the same object (so duplicates need NMS); Hungarian matching gives the object exactly one slot.</figcaption>
</figure>

### 2.4 Duplicates: NMS and its alternatives

Non-maximum suppression is the classic cleaner. Sort boxes by score; keep the best; delete every box whose IoU with a kept box exceeds a threshold (typically 0.5); repeat. It is simple and it works, but it has a structural flaw: it cannot tell "duplicate" from "two real objects that overlap". Two people standing shoulder to shoulder can have correct boxes with IoU above 0.5, and one gets deleted. Soft-NMS replaces deletion with a score decay, so a suppressed box can still survive with a lower score (Soft-NMS, 2017: https://arxiv.org/abs/1704.04503).

The alternatives are architectural, not post-processing: DETR's set loss trains duplicates away (DETR: https://arxiv.org/abs/2005.12872), and YOLOv10/YOLO26 add a one-to-one head so inference needs no NMS at all (https://arxiv.org/abs/2405.14458, https://arxiv.org/abs/2606.03748). NMS cost also matters in production: it is sequential and its latency grows with the number of boxes, which is why "NMS-free" is a deployment feature, not only an accuracy one (RT-DETR: https://arxiv.org/abs/2304.08069).

### 2.5 The metric: AP, mAP, and the localization hidden inside them

For one class, sort detections by confidence and sweep down the list, computing precision and recall at each step. The area under that precision-recall curve is **average precision (AP)**; averaging over classes gives **mAP** (section long read; COCO: https://arxiv.org/abs/1405.0312).

The threshold is the point. A prediction counts as a true positive only if its IoU with an unmatched ground truth exceeds a threshold. PASCAL VOC used 0.5. COCO averages ten thresholds, 0.5 to 0.95 in steps of 0.05, and also reports AP for small, medium and large objects, with at most 100 detections per image (pycocotools, the reference implementation: https://github.com/cocodataset/cocoapi). Two detectors can swap rank when the threshold moves from 0.5 to 0.75; that swap is exactly the localization axis, and a single mAP@0.5 number hides it.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A truth box and three predicted boxes. Prediction A has IoU 0.47, B 0.68, C 0.81. At threshold 0.5 two count as hits; at 0.75 only one.">
<text class="h" x="20" y="18">Same detections, two thresholds</text>
<text class="s ok" x="30" y="40">truth</text>
<rect class="bxo" x="30" y="48" width="120" height="120"/>
<rect class="bxw dash" x="54" y="72" width="120" height="120"/>
<rect class="bxa dash" x="42" y="60" width="120" height="120"/>
<rect class="bx dash" x="36" y="54" width="108" height="108"/>
<text class="s wa" x="180" y="80">A  IoU 0.47</text>
<text class="s ac" x="180" y="100">B  IoU 0.68</text>
<text class="s m" x="180" y="120">C  IoU 0.81</text>
<line class="ln" x1="40" y1="210" x2="450" y2="210"/>
<circle class="fa" cx="150" cy="210" r="4"/>
<circle class="fa" cx="260" cy="210" r="4"/>
<text class="s" x="150" y="232" text-anchor="middle">0.5</text>
<text class="s" x="260" y="232" text-anchor="middle">0.75</text>
<text class="s ok" x="150" y="196" text-anchor="middle">2 hits</text>
<text class="s wa" x="260" y="196" text-anchor="middle">1 hit</text>
<text class="s m" x="40" y="254">AP@0.5: B and C count.  AP@0.75: only C.</text>
</svg>
<figcaption>Moving the IoU threshold from 0.5 to 0.75 changes which predictions count, so it changes the score even though the detector did not change.</figcaption>
</figure>

## 3. The design space in one page

Every detector is the same four-stage recipe with different choices at each stage: **candidates → head → assignment → dedup**. The history is the story of removing hand-designed parts from that recipe.

| Era | Candidates | Assignment | Dedup | Representative |
|---|---|---|---|---|
| Classic | sliding window / DPM parts | heuristic | NMS | Viola-Jones, HOG+SVM, DPM |
| Region proposals | selective search (~2k) | IoU | NMS | R-CNN, SPPnet, Fast R-CNN |
| Learned proposals | RPN anchors | IoU | NMS | Faster R-CNN, Mask R-CNN |
| Dense one-stage | grid + anchors | IoU | NMS | YOLO, SSD, RetinaNet |
| Anchor-free | points / centers / corners | IoU or centerness | NMS | FCOS, CenterNet, CornerNet |
| Set prediction | learned queries | Hungarian | none | DETR, Deformable DETR, DINO, RT-DETR, RF-DETR |
| Hybrid modern | queries + dense heads | dual | none | YOLOv10, YOLO26 |

Landmarks with numbers, all from the primary papers:

- **R-CNN** (2014): 2,000 selective-search proposals, CNN per proposal, SVM classifier; 53.3 mAP on VOC 2012 (https://arxiv.org/abs/1311.2524).
- **SPPnet** (2014): pool features from one full-image pass; 24-102× faster than R-CNN (https://arxiv.org/abs/1406.4729).
- **Fast R-CNN** (2015): RoI pooling + one multi-task loss; 213× faster at test time, 9× faster training (https://arxiv.org/abs/1504.08083).
- **Faster R-CNN** (2015): RPN replaces selective search; 9 anchors per location; 5 fps including all steps (https://arxiv.org/abs/1506.01497).
- **YOLO** (2016): one 7×7×30 tensor for 20 classes; 45 fps, Fast YOLO 155 fps (https://arxiv.org/abs/1506.02640).
- **SSD** (2016): default boxes on several feature maps; 72.1 mAP on VOC2007 at 58 fps for 300×300 input (https://arxiv.org/abs/1512.02325).
- **FPN** (2017): top-down + lateral connections, multi-scale at marginal cost; 5 fps with Faster R-CNN (https://arxiv.org/abs/1612.03144).
- **RetinaNet** (2017): focal loss `−(1−p_t)^γ log(p_t)` fixes foreground/background imbalance (https://arxiv.org/abs/1708.02002).
- **CornerNet / CenterNet / FCOS** (2018-19): anchor-free; 42.2 AP, 28.1 AP at 142 fps, 44.7 AP respectively (https://arxiv.org/abs/1808.01244, https://arxiv.org/abs/1904.07850, https://arxiv.org/abs/1904.01355).
- **DETR** (2020): 100 queries, Hungarian matching, no anchors or NMS; 500 training epochs (https://arxiv.org/abs/2005.12872).
- **Deformable DETR** (2021): sparse sampling points; 10× fewer epochs (https://arxiv.org/abs/2010.04159).
- **DINO** (2022): denoising + anchor boxes + mixed query selection; 49.4 AP in 12 epochs (https://arxiv.org/abs/2203.03605).
- **RT-DETR** (2023): hybrid encoder, 53.1 AP at 108 fps on a T4 (https://arxiv.org/abs/2304.08069).
- **D-FINE** (2024): box distributions refined iteratively; 54.0 AP at 124 fps on a T4 (https://arxiv.org/abs/2410.13842).
- **RF-DETR** (2026): NAS over a DETR for a target domain; 48.0 AP (nano), first real-time detector above 60 AP (https://arxiv.org/abs/2511.09554).
- **YOLO26** (2026): NMS-free dual head, DFL removed, STAL assignment; 40.9-57.5 mAP at 1.7-11.8 ms T4 TensorRT (https://arxiv.org/abs/2606.03748).

The trend line: hand-designed proposals → learned proposals → dense anchors → anchor-free points → learned queries → hybrid heads. Each step moves a human decision into the loss.

## 4. Practical failure modes

- **Box convention bugs.** Center vs corner, normalized vs pixels, inclusive vs exclusive `x2`. Assert ranges and draw a few boxes before training (COCO format: https://cocodataset.org/#format-data).
- **Resize/letterbox mismatch.** Images are resized and padded; boxes must follow the same transform, and predictions must be mapped back to original coordinates. Augmentation and box transforms must stay in sync.
- **Class imbalance.** Dense candidates are mostly background; without focal loss or hard-example mining the easy negatives dominate the gradient (RetinaNet: https://arxiv.org/abs/1708.02002; OHEM: https://arxiv.org/abs/1604.03540).
- **Small objects.** They occupy few pixels, get few positive assignments, and are the first thing to fail; COCO reports them separately (APs) for exactly this reason (pycocotools: https://github.com/cocodataset/cocoapi). YOLO26's STAL assignment explicitly targets positive coverage for small objects (https://arxiv.org/abs/2606.03748).
- **Crowded scenes.** NMS deletes real objects when boxes overlap; Soft-NMS or NMS-free heads help (https://arxiv.org/abs/1704.04503).
- **Domain shift.** A detector trained on COCO can lose a lot on a new domain; open-vocabulary detectors trained on web data still fail on out-of-distribution classes, which is the motivation RF-DETR gives for target-dataset NAS (https://arxiv.org/abs/2511.09554).
- **Metric-product mismatch.** mAP@[.5:.95] rewards tight boxes; a product may care about recall at fixed precision, per-class AP, or latency. Choose the metric before tuning thresholds.
- **Latency.** NMS is sequential, high input resolution dominates compute, and a model that is fast on paper may not be fast in the deployment stack (RT-DETR: https://arxiv.org/abs/2304.08069).

## 5. Documents and OCR: detection that ships everywhere

Document understanding is detection in disguise. A page is an image; the first stage finds layout regions (title, paragraph, table, figure), the next finds text lines, then recognizes characters. DocLayout-YOLO is a YOLO trained for exactly this, with document-specific pretraining (Mesh-candidate BestFit, DocSynth-300K) and a global-to-local receptive module (https://arxiv.org/abs/2410.12628). Text detection has its own lineage: DBNet turns binarization into a differentiable step (https://arxiv.org/abs/1911.08947), CRAFT detects characters and their affinity (https://arxiv.org/abs/1904.01941).

The current twist is that vision-language models now do layout, text and relations in one pass: dots.ocr reports state of the art on OmniDocBench with a single VLM (https://arxiv.org/abs/2512.02498), and DeepSeek-OCR compresses page text into vision tokens (97% OCR precision below 10× compression: https://arxiv.org/abs/2510.18234). Even then, the detection vocabulary (box, region, IoU, reading order) is how their outputs are evaluated.

## 6. The mental model to keep

1. Detection is **classification + localization + assignment** with a variable-size output.
2. The box is four numbers in a convention; most bugs are convention bugs.
3. Regression is easy; **knowing which prediction is responsible** is hard.
4. Duplicates are a consequence of one-to-many assignment; NMS or set prediction removes them.
5. The metric is IoU-thresholded AP; report the threshold and the size buckets, or the number means little.
6. Every architectural trend is the same move: replace a hand-designed stage with a learned one.
