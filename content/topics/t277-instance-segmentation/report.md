# 277 — Instance Segmentation

**Part:** 07 Computer Vision
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers and official evaluation code, read like code → notes → report

## What we are looking at

Instance segmentation answers one question per image: **which pixels belong to each individual object?**

It is detection plus a mask. Detection gives a box per object; instance segmentation gives the exact pixels of each object. The output is not a label map. It is a **set** of records, one per object:

```text
[(mask_1, class_1, score_1), (mask_2, class_2, score_2), ...]
```

The set can be empty. It can hold three objects or a hundred. Each mask is an independent binary image, so two masks are allowed to overlap. That last point is the difference that breaks every habit carried over from semantic segmentation: there is no partition, no argmax, no "every pixel exactly once".

Why it matters: counting and measuring. A robot must grasp *one* cup, not "the cup region". A pathologist must count and measure *each* nucleus. A warehouse must find *each* pallet, not the pile. The mask is what lets a downstream system act on an individual object.

Mask R-CNN's own paper puts the relationship well: instance segmentation is *both* semantic and a form of detection [Mask R-CNN, arXiv:1703.06870].

## The task, exactly

| Task | Output | Pixels | Overlap allowed | Counts objects |
|---|---|---|---|---|
| Semantic | one label per pixel | every pixel | no (a partition) | no |
| Instance | a set of object masks + labels | only object pixels | yes | yes |
| Panoptic | stuff map + thing instances | every pixel | no (a partition) | yes, for things |
| Promptable | a mask per prompt | any region | yes | only if asked per object |

- **Input:** image `I` of shape `(H, W, 3)`.
- **Output:** `S = {(m_i, c_i, s_i)}` with `m_i ∈ {0,1}^(H×W)`, `c_i ∈ {1..K}`, `s_i ∈ [0,1]`, and `N = |S|` variable.
- **Ground truth is also a set.** Training therefore needs a matching step (Hungarian assignment) or a proposal step that decides which prediction owns which object.
- **"Thing" classes only** in the classic COCO task. Stuff (sky, road, wall) is left to semantic and panoptic segmentation.
- **Two objects of the same class are two instances**, even when they touch. Two masks of *different* classes can also cover the same pixel (a person and the shirt).
- **COCO evaluates at most 100 predictions per image** (`maxDets = 100`), so a model that fires 300 good masks still loses the extras.

## Why it is hard

1. **Variable cardinality.** A classifier has one output vector. An instance segmenter has an output *set* whose size is unknown before seeing the image. Every family below is a different answer to this.
2. **No mutual exclusion.** Semantic segmentation can use a softmax over classes. Two instances of the same class cannot be separated that way, so instance masks are predicted independently (sigmoid), and something else must separate them (boxes, grid cells, queries, clustering).
3. **Matching for training.** With a set output, which predicted mask should receive which ground-truth mask? Proposals inherit the detector's assignment; query models use bipartite matching.
4. **Boundaries.** A mask must be pixel-accurate at the edge. Mask AP is dominated by the interior (PointRend and Boundary IoU both make this point), so a model can look good and still have ugly edges.
5. **Scale.** Mask R-CNN with ResNet-101-FPN reports AP-small 15.5 against AP-large 52.4 on COCO [1703.06870, Table 1]. Small objects are a few pixels; one pixel of error is a large IoU change.
6. **The long tail.** LVIS has over 1000 categories, most with few examples [arXiv:1908.03195]. A model that is good on "person" can be blind to "snowmobile".
7. **Annotation cost.** Polygons are slow to draw. SAM's data engine cut mask annotation from 34 s to 14 s per mask, 6.5× faster than COCO's process [arXiv:2304.02643].
8. **Ambiguity.** Is a cup the cup only, or cup plus handle? Is a crowd one instance or twelve? Datasets answer this with rules (`iscrowd`, "thing" definitions), and models inherit the confusion.

## Five answers to "how many objects?"

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Five families of instance segmentation branch from one root: top-down detects boxes then masks each, bottom-up embeds pixels then clusters, location assigns each grid cell one object, query set uses N learned slots each producing a mask or nothing, and promptable maps a point, box or text prompt to a mask.">
<rect class="bxa" x="120" y="18" width="240" height="36" rx="6"/>
<text x="240" y="41" text-anchor="middle">instance segmentation</text>
<path class="ln" d="M120,36 H30 V268"/>
<circle class="fa" cx="30" cy="84" r="4"/><circle class="fa" cx="30" cy="126" r="4"/><circle class="fa" cx="30" cy="168" r="4"/><circle class="fa" cx="30" cy="210" r="4"/><circle class="fa" cx="30" cy="252" r="4"/>
<rect class="bx" x="50" y="68" width="130" height="32" rx="5"/><text class="s" x="115" y="89" text-anchor="middle">top-down</text>
<text class="s" x="196" y="82">detect boxes, then mask each</text><text class="s m" x="196" y="98">Mask R-CNN · HTC · PointRend</text>
<rect class="bx" x="50" y="110" width="130" height="32" rx="5"/><text class="s" x="115" y="131" text-anchor="middle">bottom-up</text>
<text class="s" x="196" y="124">embed pixels, then cluster</text><text class="s m" x="196" y="140">discriminative loss · watershed</text>
<rect class="bx" x="50" y="152" width="130" height="32" rx="5"/><text class="s" x="115" y="173" text-anchor="middle">location</text>
<text class="s" x="196" y="166">each grid cell owns one object</text><text class="s m" x="196" y="182">SOLO · SOLOv2</text>
<rect class="bx" x="50" y="194" width="130" height="32" rx="5"/><text class="s" x="115" y="215" text-anchor="middle">query set</text>
<text class="s" x="196" y="208">N learned slots, each mask or empty</text><text class="s m" x="196" y="224">DETR · MaskFormer · Mask2Former</text>
<rect class="bx" x="50" y="236" width="130" height="32" rx="5"/><text class="s" x="115" y="257" text-anchor="middle">promptable</text>
<text class="s" x="196" y="250">point, box or text in, mask out</text><text class="s m" x="196" y="266">SAM · SAM 2 · SAM 3</text>
</svg>
<figcaption>Every method is one of five answers to the variable-length output: filter proposals, cluster pixels, assign cells, match queries, or let a prompt say which object.</figcaption>
</figure>

The five families are not a historical sequence; they coexist. A 2026 production system may use a YOLO detector, a Mask R-CNN-style mask head and SAM for annotation.

## Family 1: detect, then segment (top-down)

This is the lineage that made instance segmentation mainstream.

- **SDS** (2014) framed the task as *simultaneous detection and segmentation*: classify region proposals and refine each with a figure-ground mask [arXiv:1407.1808]. Segmentation followed recognition.
- **DeepMask** (2015) learned class-agnostic mask proposals with an objectness score, applied densely over the image [arXiv:1506.06204].
- **SharpMask** (2016) added a top-down refinement path so coarse mask encodings are sharpened with low-level features, 10–20% better average recall and 50% faster than DeepMask [arXiv:1603.08695].
- **MNC** (2015) cascaded three networks: differentiate instances, estimate masks, categorize objects. It won the COCO 2015 segmentation challenge and ran in 360 ms with VGG-16 [arXiv:1512.04412].
- **FCIS** (2016) made the pipeline fully convolutional with position-sensitive score maps, won COCO 2016, but produced systematic errors on overlapping instances and spurious edges [arXiv:1611.07709; Mask R-CNN §2].
- **Mask R-CNN** (2017) made the mask branch parallel to classification and box regression, and fixed the alignment with RoIAlign [arXiv:1703.06870]. It is the canonical model and the next section.
- **Cascade Mask R-CNN** (2017) chains detectors trained at increasing IoU thresholds [arXiv:1712.00726]; **HTC** (2018) interleaves box and mask refinement and adds a semantic branch, winning COCO 2018 with 48.6 mask AP on the test-challenge split [arXiv:1901.07518].
- **PointRend** (2019) treats segmentation as rendering: it picks uncertain points near boundaries and computes a high-resolution mask only there [arXiv:1912.08193]. **Mask Transfiner** (2021) does the same idea with a quadtree and a Transformer over error-prone nodes: +3.0 mask AP on COCO and BDD100K, +6.6 boundary AP on Cityscapes [arXiv:2111.13673].
- **Panoptic FPN** (2019) bolts a semantic branch onto Mask R-CNN and gets panoptic segmentation from the same FPN [arXiv:1901.02446].

The family's strength is precision: a per-object crop can afford a high-resolution mask head. Its weakness is the detector: if the box misses the object, the mask never exists. It is also sequential: proposals, then per-box masks.

## Mask R-CNN, read like code

Mask R-CNN is Faster R-CNN plus a third head. That is the whole idea. The engineering is in three details.

**1. The backbone and proposals.** A ResNet (optionally with FPN) produces feature maps. A region proposal network (RPN) slides over them and proposes boxes with objectness scores. This part is unchanged from Faster R-CNN. FPN matters because a small object is a few pixels on a stride-32 map and many pixels on a stride-8 map; the pyramid lets each proposal read the level that matches its size.

**2. RoIAlign instead of RoIPool.** RoIPool rounds the floating-point box to the feature grid (`x/16` → `round(x/16)`), rounds again when it divides the box into bins, and max-pools each bin. Each rounding shifts the features relative to the pixels. Classification tolerates a shift; a mask cannot.

RoIAlign does no rounding. It keeps the exact floating coordinates, divides the box into a fixed grid of bins, and samples four points per bin by bilinear interpolation from the four neighboring feature-map values. The paper's numbers: +3 mask AP over RoIPool with ResNet-50-C4, and +7.3 mask AP (10.5 AP75) with stride-32 C5 features; even RoIWarp, which does bilinear sampling but still quantizes the box, performs like RoIPool [1703.06870 §4.2]. Alignment, not interpolation, is the active ingredient.

**3. The mask head.** For each RoI, a small fully convolutional network predicts a `K × m × m` output: one `m × m` binary mask per class. The paper's default is `m = 28`, and every element is a logit for "this pixel is in the object, given this class". The common implementation uses RoIAlign at 14×14, four 3×3 convs, a 2×2 transposed conv (14→28) and a 1×1 conv to K channels [torchvision `mask_rcnn.py`].

The loss is the design decision that matters most:

```python
# Mask R-CNN mask branch. K = classes, N = sampled RoIs.
logits = mask_head(roi_align(features, boxes, out_size=14))   # (N, K, 28, 28)
k = gt_labels                                               # (N,) true class per RoI
target = gt_masks                                           # (N, 28, 28) 0/1
loss_mask = F.binary_cross_entropy_with_logits(logits[arange(N), k], target)
# only the true class gets loss; the other K-1 masks are ignored
```

- Per-pixel **sigmoid**, not softmax. Each class mask competes with no other class.
- **Only the ground-truth class's mask** contributes loss. The box/class head already decided *what*; the mask head only has to answer *where*.
- The target is the intersection of the RoI and the ground-truth mask, resized to `m × m`.
- The paper measured the alternative: a per-pixel softmax with multinomial loss (the FCN habit) loses **5.5 mask AP** [1703.06870 §4.1]. Class-agnostic masks (one mask, any class) score 29.7 against 30.3 for per-class masks on ResNet-50-C4: the decoupling is doing the work, not the K× duplication.

At inference:

1. Run the box head on proposals, apply box NMS, keep the top 100 detections.
2. Run the mask branch only on those 100 boxes.
3. For detection `i`, pick mask `k = predicted class`.
4. Resize the 28×28 logits to the box size, sigmoid, threshold at 0.5.
5. Paste it into the full-image mask at that box.

Steps 3–5 explain why the mask branch costs only ~20% over Faster R-CNN: masks are computed for 100 boxes, not thousands [1703.06870 §3].

**Numbers** (COCO test-dev, single model):

| Model | mask AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|
| Mask R-CNN, ResNet-101-C4 | 33.1 | 54.9 | 34.8 | 12.1 | 35.6 | 51.1 |
| Mask R-CNN, ResNet-101-FPN | 35.7 | 58.0 | 37.8 | 15.5 | 38.1 | 52.4 |
| Mask R-CNN, ResNeXt-101-FPN | 37.1 | 60.0 | 39.4 | 16.9 | 39.9 | 53.5 |

Same model, box AP 39.8 against mask AP 37.1: the 2.7-point gap shows how much of instance segmentation is already solved by detection [1703.06870 §4].

Later training recipes moved the same architecture a long way. Detectron2's ResNet-50-FPN 1x baseline is 38.6 box AP / 35.2 mask AP; torchvision's v2 recipe reaches 47.4 box / 41.8 mask on COCO val2017 [Detectron2 MODEL_ZOO.md; torchvision MaskRCNN_ResNet50_FPN_V2_Weights]. Architecture and recipe both matter.

## Family 2: segment, then group (bottom-up)

Instead of detecting objects, predict a per-pixel representation and group pixels afterwards.

- **Discriminative loss** (2017) maps each pixel to an embedding: same instance close together, different instances far apart, then clusters the embedding [arXiv:1708.02551].
- **Deep watershed** (2016) predicts an energy landscape and cuts it with a watershed transform [arXiv:1611.08303].
- **InstanceCut** (2016) predicts semantic classes and instance boundaries, then solves a MultiCut problem over the two [arXiv:1611.08272].
- **MaskLab** (2017) refines detection with semantic and direction features, a hybrid of the two views [arXiv:1712.04837].

Strengths: one dense pass, no proposal bottleneck, natural for touching objects and for things without clear boxes (cells, nuclei). Weaknesses: clustering has hyperparameters, errors are global (a bad embedding merges two objects), and class-aware grouping is awkward. In practice this family survives in medical imaging (cells) and in mask-classification hybrids.

## Family 3: one-stage dense prediction

Kill the proposal step; predict masks densely and resolve duplicates with NMS or assignment.

- **TensorMask** (2019) showed dense sliding-window masks can work with an aligned representation, closing much of the gap to Mask R-CNN [arXiv:1903.12174].
- **YOLACT** (2019) split the job: a protonet produces `k` full-image prototype masks, the detector head predicts `k` coefficients per instance, and the mask is the linear combination `M = sigmoid(P · Cᵀ)` cropped by the box. 29.8 mAP at 33.5 FPS on a Titan Xp, trained on one GPU; the mask branch costs ~5 ms [arXiv:1904.02689]. Fast NMS removes the sequential suppression loop, 12 ms faster with a small accuracy cost.
- **YOLACT++** (2019) improved the backbone and anchors to stay above 30 FPS with better accuracy [arXiv:1912.06218].
- **SOLO** (2019) turned instance segmentation into two classification tasks: divide the image into an `S × S` grid; if an object's center falls in a cell, that cell predicts the object's mask ("instance categories"). No boxes, no NMS for separation [arXiv:1912.04488].
- **SOLOv2** (2020) decoupled the mask head into a kernel branch (per location) and a feature branch (shared high-resolution features), and added Matrix NMS: 38.8 mask AP at 18 FPS (ResNet-50-FPN, V100); the light model 37.1 AP at 31.3 FPS; Matrix NMS processes 500 masks in under 1 ms [arXiv:2003.10152].
- **BlendMask** (2020) blends top-down per-instance attention with bottom-up prototypes: 34.2 mAP at 25 FPS on a 1080Ti, beating Mask R-CNN under the same schedule while 20% faster [arXiv:2001.00309].
- **CondInst** (2020) drops RoIs entirely: a dynamic, instance-conditioned mask head (3 convs of 8 channels) is generated per object from the detector's features [arXiv:2003.05664]. Fully convolutional, compact and fast.
- **CenterMask** (2020) adds a spatial-attention mask branch to the anchor-free FCOS detector [arXiv:1911.06667].
- **SparseInst** (2022) uses a sparse set of instance activation maps as object representation and bipartite matching to avoid NMS: 37.9 AP at 40 FPS [arXiv:2203.12827].
- **RTMDet-Ins** (2022) pushed the real-time accuracy frontier with a matched backbone/neck capacity and soft-label assignment [arXiv:2212.07784].
- **YOLO26-seg** (2025) is the current Ultralytics line: 34.3 mask mAP for the nano model up to 47.3 for the extra-large at 640 px on COCO val2017 [Ultralytics segment docs].

Strengths: speed and a single pass. Weaknesses: masks are lower resolution or entangled with the detector; crowded scenes still need NMS or a good assignment.

## Family 4: query-based mask classification

Set prediction. Predict a fixed number of "slots" and match them to ground truth with bipartite matching.

- **DETR** (2020) introduced the recipe for detection: `N` learned queries, Hungarian matching, no anchors and no NMS; it also showed a panoptic extension [arXiv:2005.12872].
- **MaskFormer** (2021) made the key generalization: *per-pixel classification is not all you need*. Predict `N` binary masks with one class per mask ("mask classification"), and the same model, loss and training loop solve semantic, instance and panoptic segmentation [arXiv:2107.06278].
- **Mask2Former** (2022) fixed the slow convergence with **masked attention**: cross-attention is restricted to the foreground of each query's predicted mask instead of the whole image, plus multi-scale high-resolution features fed one scale per decoder layer, and mask loss on 12,544 sampled points (112×112) instead of the full mask, cutting training memory from 18 GB to 6 GB. One architecture: 50.1 AP COCO instance, 57.8 PQ COCO panoptic, 57.7 mIoU ADE20K; it beats strong Mask R-CNN baselines with **8× fewer training epochs** [arXiv:2112.01527].
- **K-Net** (2021) uses learnable kernels and updates them across stages to segment both things and stuff [arXiv:2106.14855].
- **QueryInst** (2021) puts dynamic mask heads on DETR-style queries: 42.8 mask AP on COCO test-dev, +2 over HTC and 2.4× faster [arXiv:2105.01928].
- **Panoptic SegFormer** (2021) decouples thing and stuff queries [arXiv:2109.03814].
- **Mask DINO** (2022) adds a mask branch to DINO and scales it: 54.5 AP COCO instance, 59.4 PQ panoptic, 60.8 mIoU ADE20K under one billion parameters [arXiv:2206.02777].
- **OneFormer** (2022) argues for one universal model trained once on a multi-task dataset [arXiv:2211.06220].
- **OMG-Seg** (2024) asks whether one model can do all segmentation tasks [arXiv:2401.10229].

Strengths: no NMS, no anchors, one loss and one decoder for all three segmentation tasks, and set output is the natural shape of the problem. Weaknesses: many epochs, heavy memory, matching instability early in training, and small objects are hard without multi-scale features.

## Family 5: promptable foundation models

A model that takes a prompt and returns a mask reframes instance segmentation as "ask for each object".

- **SAM** (2023): promptable segmentation with a heavyweight image encoder (ViT-H in the largest version), a prompt encoder for points, boxes and masks, and a light mask decoder that runs in ~50 ms in a browser; three masks per ambiguous prompt; trained on SA-1B, 1.1B masks over 11M images, 400× more masks than the largest prior segmentation dataset [arXiv:2304.02643].
- **SAM 2** (2024): adds streaming memory for video, is 6× faster and more accurate than SAM on images, and needs 3× fewer interactions for video segmentation [arXiv:2408.00714].
- **SAM 3** (2025): *promptable concept segmentation*. Prompts are short noun phrases, image exemplars, or both; the model returns masks and unique identities for every matching instance, in images and video. It uses a presence head to decouple recognition from localization, and introduces the SA-Co benchmark [arXiv:2511.16719].
- **FastSAM** (2023) reformulates the task as ordinary instance segmentation and trains a CNN detector on 1/50 of SA-1B: comparable performance, ~50× faster [arXiv:2306.12156].
- **MobileSAM** (2023) distills SAM's ViT-H encoder into a tiny one: >60× smaller, ~10 ms per image, on par with SAM [arXiv:2306.14289].
- **EfficientSAM** (2023) uses masked-image pretraining to reconstruct SAM features in lightweight encoders, ~4 AP better than other fast SAM variants on COCO/LVIS [arXiv:2312.00863].
- **SEEM** (2023) unifies point, box, scribble, mask and text prompts in one interface [arXiv:2304.06718].
- **Grounded SAM** (2024) composes an open-set detector (Grounding DINO) with SAM: text → boxes → masks. 48.7 mean AP on the SegInW zero-shot benchmark with Grounding DINO-Base + SAM-Huge [arXiv:2401.14159].
- **FreeSOLO** (2022) shows unsupervised class-agnostic instance segmentation is possible (9.8 AP50 on COCO), useful as pretraining [arXiv:2202.12181].

The important caveat: SAM alone is *class-agnostic*. It segments "the thing you pointed at", not "a cup". To get instance segmentation with labels you pair it with a detector, a classifier, or a concept prompt (SAM 3). Its biggest practical role is annotation and mask refinement, not replacing a trained detector.

## Video and 3D

- **Video instance segmentation** (VIS) extends the task over time: detect, segment and track every instance in a video. YouTube-VIS defined it with 2,883 videos, 40 categories and 131k masks, plus **MaskTrack R-CNN** (Mask R-CNN with a tracking branch) [arXiv:1905.04804].
- **VisTR** (2020) treats a clip as a sequence and predicts masks end-to-end with a Transformer [arXiv:2011.14503]. **SeqFormer** (2021) keeps one video-level instance query and attends per frame: 47.4 AP with ResNet-50 on YouTube-VIS [arXiv:2112.08275]. **DVIS** (2023) decouples segmentation, tracking and refinement [arXiv:2306.03413]. **SAM 2/3** now handle the promptable version with memory.
- **3D instance segmentation** (point clouds, LiDAR, indoor scans) uses the same output shape: masks over points plus classes. Backbones and grouping differ, the evaluation idea (mask AP over matched instances) carries over.

## Evaluation: mask AP and its friends

COCO's mask AP is the standard. It is average precision over a sweep of IoU thresholds and categories.

**Matching, for one class and one IoU threshold `t`:**

1. Sort predictions by score, highest first.
2. For each prediction, greedily match it to the unmatched ground-truth mask with the highest IoU ≥ `t` (COCO does this per image, per category).
3. A matched prediction is a TP; unmatched is a FP; unmatched GT is a FN. Detections matched to `iscrowd` GT are ignored.
4. Walk down the sorted list and build a precision-recall curve.
5. Interpolate precision at 101 recall points and take the area under it: `AP_t = (1/101) Σ_r p_interp(r)`.

**Then average:** `AP = mean over t ∈ {.50,.55,...,.95} and over the 80 categories`. The official parameters are `iouThrs = 0.50:0.05:0.95` (10 values), `recThrs = 0:0.01:1` (101 values) and `maxDets = [1, 10, 100]` [pycocotools `cocoeval.py`].

The family of reported numbers:

| Metric | Meaning |
|---|---|
| AP | mean over 10 IoU thresholds, 80 classes, 101 recall points, maxDets 100 |
| AP50 / AP75 | AP at a single IoU threshold of 0.50 / 0.75 |
| APs / APm / APl | AP for objects with area < 32² / 32²–96² / > 96² |
| AR@1 / @10 / @100 | mean max recall at 1 / 10 / 100 detections per image |

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="One predicted mask against a ground-truth mask has IoU 0.72. On the ten COCO thresholds from 0.50 to 0.95 it counts as a true positive at the first five and a false positive at the last five, so it earns partial credit. AP averages over the ten thresholds and eighty classes.">
<text class="h" x="20" y="24">Mask AP: one mask, ten verdicts</text>
<rect class="bx" x="30" y="44" width="120" height="74"/>
<rect class="bxa" x="39" y="51" width="120" height="74"/>
<rect class="bxo" x="39" y="51" width="111" height="67"/>
<text class="s" x="34" y="136">GT</text><text class="s ac" x="166" y="136">pred</text><text class="s ok" x="94" y="88" text-anchor="middle">overlap</text>
<text class="h" x="220" y="80">IoU = 0.72</text>
<text class="s m" x="220" y="100">overlap / union, not accuracy</text>
<line class="ln" x1="40" y1="176" x2="440" y2="176"/>
<circle class="fo" cx="40" cy="164" r="5"/><circle class="fo" cx="84" cy="164" r="5"/><circle class="fo" cx="129" cy="164" r="5"/><circle class="fo" cx="173" cy="164" r="5"/><circle class="fo" cx="218" cy="164" r="5"/>
<circle class="fw" cx="262" cy="164" r="5"/><circle class="fw" cx="307" cy="164" r="5"/><circle class="fw" cx="351" cy="164" r="5"/><circle class="fw" cx="396" cy="164" r="5"/><circle class="fw" cx="440" cy="164" r="5"/>
<text class="s ok" x="129" y="150" text-anchor="middle">TP</text><text class="s wa" x="351" y="150" text-anchor="middle">FP</text>
<text class="mono s m" x="40" y="194" text-anchor="middle">.50</text><text class="mono s m" x="84" y="194" text-anchor="middle">.55</text><text class="mono s m" x="129" y="194" text-anchor="middle">.60</text><text class="mono s m" x="173" y="194" text-anchor="middle">.65</text><text class="mono s m" x="218" y="194" text-anchor="middle">.70</text><text class="mono s m" x="262" y="194" text-anchor="middle">.75</text><text class="mono s m" x="307" y="194" text-anchor="middle">.80</text><text class="mono s m" x="351" y="194" text-anchor="middle">.85</text><text class="mono s m" x="396" y="194" text-anchor="middle">.90</text><text class="mono s m" x="440" y="194" text-anchor="middle">.95</text>
<text class="s m" x="240" y="214" text-anchor="middle">COCO IoU thresholds: .50:.05:.95 (10 of them)</text>
<text class="s" x="20" y="244">A 0.72 mask is not simply wrong: it is a hit at 5 of 10 thresholds,</text>
<text class="s" x="20" y="262">so it earns partial credit. AP also punishes a good mask on the</text>
<text class="s" x="20" y="280">wrong class, or the same object predicted twice (a duplicate is a FP).</text>
<text class="s m" x="20" y="304">AP = mean over 10 IoU × 80 classes × 101 recall points · maxDets 100</text>
</svg>
<figcaption>A prediction with IoU 0.72 passes five of the ten COCO thresholds; AP is the average over thresholds and classes, so quality is graded, not pass/fail.</figcaption>
</figure>

**Boundary AP.** Mask IoU is area-weighted, so the interior dominates and a blurry boundary costs little. Boundary IoU computes IoU only inside a band near the mask boundary; Boundary AP replaces mask IoU in the same AP protocol. It is significantly more sensitive to boundary errors on large objects and does not over-penalize small ones [arXiv:2103.16562]. PointRend reports the same phenomenon from the modeling side [arXiv:1912.08193].

**Other metrics.** Semantic segmentation uses mIoU; medical segmentation uses Dice (equivalent to pixel F1, `Dice = 2·IoU/(1+IoU)`); panoptic uses PQ, which multiplies segmentation quality (mean IoU of matched segments) by recognition quality (TP / (TP + 0.5 FP + 0.5 FN)). Video instance segmentation uses mask AP plus track matching, so the same object must keep its identity across frames.

**Pitfalls.**
- Mask AP is a *ranking* metric: a low-confidence correct mask still counts, but later.
- It is macro-averaged over categories: a rare class counts as much as person.
- APs is much lower than APl, so a single "AP" hides where a model is weak.
- COCO's `maxDets=100` is a hard recall ceiling in crowded images.
- Crowd regions are ignored, so a model is not punished for segmenting individual people inside a crowd annotation.
- Mask AP and Boundary AP can rank two models differently: always say which one you report.

## Datasets

| Dataset | Size | Categories | Role |
|---|---|---|---|
| COCO 2017 | 118k train, 5k val, 41k test; ~1.2M masks | 80 things | the standard instance benchmark |
| LVIS | 164k images, ~2M masks | 1000+ | large vocabulary, long tail |
| Cityscapes | 5000 fine, 20k coarse | 8 instance classes | driving, high-quality boundaries |
| ADE20K | 25k images, 19.5 instances/image | 150 semantic | scene parsing and instance benchmark |
| YouTube-VIS | 2,883 videos, 131k masks | 40 | video instance segmentation |
| SA-1B | 11M images, 1.1B masks | class-agnostic | promptable mask pretraining |

COCO's numbers come from the LVIS paper's comparison and the COCO paper itself [arXiv:1405.0312; arXiv:1908.03195]; Cityscapes [arXiv:1604.01685]; ADE20K [arXiv:1608.05442]; YouTube-VIS [arXiv:1905.04804]; SA-1B [arXiv:2304.02643].

## What actually bites in practice

- **Resolution is a mask decision.** A 28×28 mask upsampled to a 200×300 object has ~7×10 pixels per mask cell. For thin structures (poles, wires, vessels) this is the bottleneck; PointRend/Mask Transfiner exist for it.
- **Threshold at 0.5, but keep the soft mask for IoU.** COCO binarizes before matching; the soft probability is still useful for ranking and for merging.
- **NMS is the real separator in detector-based methods.** Two heavily overlapping objects can suppress each other. Mask NMS (using mask IoU) or class-aware NMS helps; crowded scenes remain hard.
- **A good box does not imply a good mask.** Report mask AP and box AP separately, and check both.
- **Per-class masks vs class-agnostic.** Per-class is the paper default; class-agnostic is nearly as good and cheaper, and is the right choice with an external classifier.
- **Long training matters.** Detectron2's 1x vs 3x schedule moves R50-FPN from 35.2 to 37.2 mask AP; Mask2Former's 50-epoch recipe is already past Mask R-CNN's 400.
- **Copy-paste augmentation** (paste object instances onto other images) is a strong, simple win for instance segmentation; Detectron2's LSJ baselines use it [arXiv:2012.07177].
- **Evaluation hygiene.** Fix `maxDets`, report AP50 and APs/m/l, and never compare a mask AP to a box AP.
- **Deployment.** YOLO26-seg exports to ONNX, TensorRT, CoreML, OpenVINO and more [Ultralytics docs]; torchvision Mask R-CNN is a 177 MB, 46M-parameter model at 333.6 GFLOPs; SAM's encoder is the expensive part, so cache image embeddings when prompting repeatedly.

## Medical and document notes

- **Nuclei and cells** are the classic instance problem: thousands of touching objects, no meaningful "box", and a count that matters clinically. **StarDist** predicts star-convex polygons for each nucleus [arXiv:1806.03535]; **Cellpose** learns a generalist flow-like representation for cellular segmentation [arXiv:2105.00794]; **nnU-Net** is the self-configuring baseline often followed by a watershed or connected-components step to turn a semantic map into instances [arXiv:1809.10486].
- **Documents** need instances of tables, figures, headers and text blocks; layout detection plus masks feeds OCR and reading order. The same detect-then-mask pattern applies, with very wide aspect ratios.
- **Driving** (Cityscapes) is instance segmentation over 8 classes with strict boundary requirements; boundary AP is a better fit than mask AP here.

## Timeline

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="Timeline from 2014 to 2026: SDS in 2014, DeepMask and MNC in 2015, SharpMask and FCIS in 2016, Mask R-CNN in 2017, HTC in 2018, YOLACT, LVIS and YouTube-VIS in 2019, SOLO, SOLOv2, BlendMask, CondInst and DETR in 2020, MaskFormer, QueryInst and K-Net in 2021, Mask2Former, Mask DINO and SparseInst in 2022, SAM in 2023, SAM 2 in 2024, SAM 3 and YOLO26-seg in 2025.">
<text class="h" x="20" y="22">Instance segmentation, 2014 to 2026</text>
<line class="gr" x1="86" y1="38" x2="86" y2="366"/>
<circle class="fa" cx="86" cy="52" r="4"/><text class="mono s" x="76" y="56" text-anchor="end">2014</text><text class="s" x="100" y="56">SDS: boxes and masks, jointly</text>
<circle class="fa" cx="86" cy="76" r="4"/><text class="mono s" x="76" y="80" text-anchor="end">2015</text><text class="s" x="100" y="80">DeepMask proposals; MNC wins COCO</text>
<circle class="fa" cx="86" cy="100" r="4"/><text class="mono s" x="76" y="104" text-anchor="end">2016</text><text class="s" x="100" y="104">SharpMask refines; FCIS wins COCO</text>
<circle class="fa" cx="86" cy="124" r="4"/><text class="mono s" x="76" y="128" text-anchor="end">2017</text><text class="s" x="100" y="128">Mask R-CNN: RoIAlign + mask head</text>
<circle class="fa" cx="86" cy="148" r="4"/><text class="mono s" x="76" y="152" text-anchor="end">2018</text><text class="s" x="100" y="152">HTC wins COCO: 48.6 mask AP</text>
<circle class="fa" cx="86" cy="172" r="4"/><text class="mono s" x="76" y="176" text-anchor="end">2019</text><text class="s" x="100" y="176">YOLACT real-time; LVIS; YouTube-VIS</text>
<circle class="fa" cx="86" cy="196" r="4"/><text class="mono s" x="76" y="200" text-anchor="end">2020</text><text class="s" x="100" y="200">SOLO, SOLOv2, BlendMask, CondInst</text>
<circle class="fa" cx="86" cy="220" r="4"/><text class="mono s" x="76" y="224" text-anchor="end">2021</text><text class="s" x="100" y="224">MaskFormer; QueryInst; K-Net</text>
<circle class="fa" cx="86" cy="244" r="4"/><text class="mono s" x="76" y="248" text-anchor="end">2022</text><text class="s" x="100" y="248">Mask2Former 50.1; Mask DINO 54.5</text>
<circle class="fa" cx="86" cy="268" r="4"/><text class="mono s" x="76" y="272" text-anchor="end">2023</text><text class="s" x="100" y="272">SAM: promptable, class-agnostic masks</text>
<circle class="fa" cx="86" cy="292" r="4"/><text class="mono s" x="76" y="296" text-anchor="end">2024</text><text class="s" x="100" y="296">SAM 2: streaming memory for video</text>
<circle class="fa" cx="86" cy="316" r="4"/><text class="mono s" x="76" y="320" text-anchor="end">2025</text><text class="s" x="100" y="320">SAM 3: concept prompts; YOLO26-seg</text>
<circle class="fa" cx="86" cy="340" r="4"/><text class="mono s" x="76" y="344" text-anchor="end">2026</text><text class="s" x="100" y="344">open-vocab, video and 3D by default</text>
</svg>
<figcaption>The field moved from proposal-and-refine, to one canonical two-stage model, to speed, to set prediction, to promptable foundation models.</figcaption>
</figure>

## Where it is still open

- **Crowded scenes.** Dense crowds, shelves and cell cultures punish NMS and box-based pipelines. Bottom-up and query methods have not solved them either.
- **Boundary quality.** Mask AP is nearly blind to it; Boundary AP helps but is not yet the default in model zoos.
- **Open vocabulary.** Grounded SAM and SAM 3 are strong, but arbitrary nouns, attributes and hard negatives remain hard.
- **The long tail.** LVIS exists because COCO's 80 classes flatter models.
- **Video.** Identity over long occlusions and re-appearances is still the weak point.
- **3D and multi-view.** Point-cloud instance segmentation is a separate ecosystem with the same output shape.
- **Evaluation.** One number (mask AP) hides scale, boundary and category imbalance; conformal prediction sets and calibration for instance segmentation are active 2025–2026 research themes.
- **Efficiency.** SAM's encoder, and the memory cost of Mask2Former-style decoders, keep the field interested in distillation (MobileSAM, EfficientSAM) and small detectors (YOLO-seg, SparseInst).

## Recall

1. What makes instance segmentation different from semantic segmentation, in one sentence?
2. Why does Mask R-CNN use a per-pixel sigmoid instead of a softmax?
3. What does RoIAlign fix, and how large is the effect?
4. Why is the mask loss computed only on the ground-truth class's mask?
5. How does YOLACT produce an instance mask without a per-instance convolution?
6. How does SOLO decide which grid cell owns an object?
7. What does Mask2Former's masked attention restrict?
8. What is mask AP, exactly? Which parameters are averaged?
9. Why can Boundary AP rank two models differently from mask AP?
10. Where does SAM sit in the taxonomy, and what does it not provide?

<details><summary>Answers</summary>

1. Semantic assigns one class per pixel (a partition); instance outputs a separate binary mask per object, may overlap, and counts objects.
2. Because instances of the same class must not compete: each class mask is an independent binary decision, and the class head already chose the class. Softmax cost 5.5 mask AP in the paper.
3. The quantization in RoIPool (box coordinates and bin boundaries rounded to the feature grid). RoIAlign samples bilinearly at exact coordinates: +3 mask AP (ResNet-50-C4) and +7.3 AP with stride-32 features.
4. The box/class branch already decided *what* the object is; the mask branch only needs to resolve *where* it is, so training it on every class would make the classes compete.
5. A protonet produces k full-image prototype masks; the detection head predicts k coefficients per instance; the mask is `sigmoid(P·Cᵀ)`, cropped by the box.
6. The cell containing the object's center predicts that object's mask; the paper calls this "instance categories".
7. Cross-attention: each query attends only inside the foreground region of its own predicted mask, not the whole image.
8. Average precision over 10 IoU thresholds (.50:.05:.95), 80 categories and 101 recall points, with greedy score-ordered matching, maxDets 100. AP50, AP75 and APs/m/l are slices of it.
9. Because mask IoU is area-weighted and interior-dominated; Boundary IoU looks only at a band along the boundary, so a model that improves edges is rewarded even when overall area IoU barely moves.
10. It is the promptable foundation-model family: a prompt (point, box, mask, later text/concept) returns a mask. It is class-agnostic by itself; labels must come from a detector, classifier or concept prompt.

</details>

## Sources

Primary sources read for this report:

1. He, Gkioxari, Dollár, Girshick. *Mask R-CNN.* arXiv:1703.06870.
2. Hariharan et al. *Simultaneous Detection and Segmentation (SDS).* arXiv:1407.1808.
3. Pinheiro et al. *Learning to Segment Object Candidates (DeepMask).* arXiv:1506.06204.
4. Pinheiro et al. *Learning to Refine Object Segments (SharpMask).* arXiv:1603.08695.
5. Dai et al. *Instance-aware Semantic Segmentation via Multi-task Network Cascades (MNC).* arXiv:1512.04412.
6. Li et al. *Fully Convolutional Instance-aware Semantic Segmentation (FCIS).* arXiv:1611.07709.
7. Dai et al. *Instance-sensitive Fully Convolutional Networks.* arXiv:1603.08678.
8. Cai, Vasconcelos. *Cascade R-CNN.* arXiv:1712.00726.
9. Chen et al. *Hybrid Task Cascade (HTC).* arXiv:1901.07518.
10. Kirillov et al. *PointRend.* arXiv:1912.08193.
11. Ke et al. *Mask Transfiner.* arXiv:2111.13673.
12. Kirillov et al. *Panoptic Feature Pyramid Networks.* arXiv:1901.02446.
13. Wang et al. *TensorMask.* arXiv:1903.12174.
14. Bolya et al. *YOLACT.* arXiv:1904.02689.
15. Bolya et al. *YOLACT++.* arXiv:1912.06218.
16. Wang et al. *SOLO.* arXiv:1912.04488.
17. Wang et al. *SOLOv2.* arXiv:2003.10152.
18. Chen et al. *BlendMask.* arXiv:2001.00309.
19. Tian et al. *CondInst.* arXiv:2003.05664.
20. Wang et al. *CenterMask.* arXiv:1911.06667.
21. Jain et al. *SparseInst.* arXiv:2203.12827.
22. Lyu et al. *RTMDet.* arXiv:2212.07784.
23. Carion et al. *DETR.* arXiv:2005.12872.
24. Cheng et al. *MaskFormer.* arXiv:2107.06278.
25. Cheng et al. *Mask2Former.* arXiv:2112.01527.
26. Fang et al. *Mask DINO.* arXiv:2206.02777.
27. Zhang et al. *QueryInst.* arXiv:2105.01928.
28. Zhang et al. *K-Net.* arXiv:2106.14855.
29. Jain et al. *OneFormer.* arXiv:2211.06220.
30. Li et al. *Panoptic SegFormer.* arXiv:2109.03814.
31. De Brabandere et al. *Discriminative Loss.* arXiv:1708.02551.
32. Bai, Urtasun. *Deep Watershed Transform.* arXiv:1611.08303.
33. Kirillov et al. *InstanceCut.* arXiv:1611.08272.
34. Chen et al. *MaskLab.* arXiv:1712.04837.
35. Kirillov et al. *Panoptic Segmentation.* arXiv:1801.00868.
36. Kirillov et al. *Segment Anything (SAM).* arXiv:2304.02643.
37. Ravi et al. *SAM 2.* arXiv:2408.00714.
38. Carion et al. *SAM 3.* arXiv:2511.16719.
39. Zhao et al. *FastSAM.* arXiv:2306.12156.
40. Zhang et al. *MobileSAM.* arXiv:2306.14289.
41. Xiong et al. *EfficientSAM.* arXiv:2312.00863.
42. Ren et al. *Grounded SAM.* arXiv:2401.14159.
43. Zou et al. *SEEM.* arXiv:2304.06718.
44. Wang et al. *FreeSOLO.* arXiv:2202.12181.
45. Yang et al. *YouTube-VIS / MaskTrack R-CNN.* arXiv:1905.04804.
46. Wang et al. *VisTR.* arXiv:2011.14503.
47. Wu et al. *SeqFormer.* arXiv:2112.08275.
48. Zhang et al. *DVIS.* arXiv:2306.03413.
49. Lin et al. *Microsoft COCO.* arXiv:1405.0312.
50. Gupta et al. *LVIS.* arXiv:1908.03195.
51. Cordts et al. *Cityscapes.* arXiv:1604.01685.
52. Zhou et al. *ADE20K.* arXiv:1608.05442.
53. Cheng et al. *Boundary IoU.* arXiv:2103.16562.
54. Long et al. *FCN.* arXiv:1411.4038.
55. Ronneberger et al. *U-Net.* arXiv:1505.04597.
56. Chen et al. *DeepLabv3+.* arXiv:1802.02611.
57. Schmidt et al. *StarDist.* arXiv:1806.03535.
58. Stringer et al. *Cellpose (3D extension).* arXiv:2105.00794.
59. Isensee et al. *nnU-Net.* arXiv:1809.10486.
60. Liu et al. *Grounding DINO.* arXiv:2303.05499.
61. Ghiasi et al. *Simple Copy-Paste.* arXiv:2012.07177.
62. Official code and docs: pycocotools `cocoeval.py`, Detectron2 `MODEL_ZOO.md`, torchvision `mask_rcnn.py` and `roi_heads.py`, Ultralytics segment docs.
