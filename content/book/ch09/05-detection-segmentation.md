# Detection & Segmentation

*Object Detection · Semantic Segmentation · Instance Segmentation*

## Idea
Detection finds *what* objects are in an image and *where* (boxes). Segmentation goes further and labels every pixel. Learn the shared tools (IoU, anchors, NMS), the main detector and segmenter families, and how to measure them.

## Picture
```mermaid
flowchart TD
    accTitle: Detection & Segmentation
    accDescr: Flowchart: Image; Backbone CNN or Transformer; Detection: boxes + classes; Segmentation: label per pixel; Two-stage Faster R-CNN: RPN then classify; One-stage YOLO, SSD, RetinaNet ...
  A["Image"] --> B["Backbone CNN or Transformer"]
  B --> C["Detection: boxes + classes"]
  B --> D["Segmentation: label per pixel"]
  C --> C1["Two-stage<br/>Faster R-CNN: RPN then classify"]
  C --> C2["One-stage<br/>YOLO, SSD, RetinaNet + focal loss"]
  C --> C3["Set prediction<br/>DETR, no anchors, no NMS"]
  D --> D1["Semantic<br/>FCN, U-Net, DeepLab"]
  D --> D2["Instance<br/>Mask R-CNN"]
  D --> D3["Promptable<br/>SAM, SAM 2"]
  C1 --> E["Evaluate: mAP at IoU thresholds"]
  D1 --> F["Evaluate: mIoU, Dice"]
```

Object detection finds *what* objects image contains and *where* they are. Core computer vision problem since early 2010s. Segmentation goes further: classify every pixel, not rough rectangles. Together, they power autonomous driving, medical imaging, robotics, and systems that must *understand* visual scenes, not only label them.

## Object Detection

Compare two questions. "Is there cat in this photo?" Classification — one image, one label. "Where are all cats, dogs, and people in this photo, and how big is each one?" Detection. Hard part is not "what." Hard part is "how many."

Classifier gives exactly one output. Detector may give zero predictions or fifty. Variable-length output makes detection hard. Fixed-size output layer fails when object count is unknown. Every major detector answers one question: how handle variable, unknown number of outputs?

Concrete example: security camera for small warehouse. Camera sees loading dock — forklifts move, workers walk, pallets stack. Job: detect and locate every person, forklift, and pallet in each frame. Some frames have two objects. Some have twenty. System must handle both.

### The Shared Vocabulary

Every detection model, from R-CNN to newest DETR variant, shares four core concepts. These are tools every builder carries.

**Bounding box** is axis-aligned rectangle saying "object is somewhere inside." Rough approximation — angled person gets rectangle with lots of empty background — but useful and cheap to predict.

Two main formats matter. Mixing them up causes common detection bugs:

```python
# Center format: where is the center, how big is it?
(cx, cy, w, h)    # YOLO uses this

# Corner format: where are the top-left and bottom-right corners?
(x1, y1, x2, y2)  # Pascal VOC uses this

# COCO uses a hybrid: top-left corner + size
(x, y, w, h)      # x,y is top-left, NOT center
```

Conversion is easy arithmetic. Mixing formats silently shifts or rescales boxes wrong. Real production bugs come from this. Always verify format expected by data and model.

**IoU** measures predicted-box match to ground-truth box. Compute overlap area. Divide by union area. Done.

```text
IoU = Area of Overlap / Area of Union

Ranges from 0 (no overlap) to 1 (perfect match)
```

Warehouse example: model predicts forklift box, but right side is too wide. If predicted box and true box share 70% of combined area, IoU = 0.7. Standard "correct detection" threshold is IoU > 0.5. COCO is stricter: average thresholds from 0.5 to 0.95 in steps of 0.05. IoU is scale-invariant — tiny boxes and huge boxes get same IoU when relative overlap matches.

Subtle limit: if boxes do not overlap, IoU is zero. Close miss and totally wrong look same. That led to **GIoU** (Generalized IoU), **DIoU** (Distance IoU), and **CIoU** (Complete IoU), which also use distance and aspect ratio. These often serve as regression losses during training, helping box prediction converge faster.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: a truth box and a predicted box, each 5 by 5, overlap in a 4 by 4 square, so IoU is 16 over 34, about 0.47. Right: a close miss and a far miss both get IoU 0."><title>Left: a truth box and a predicted box, each 5 by 5, overlap in a 4 by 4 square, so IoU is 16 over 34, about 0.47. Right: a close miss and a far miss both get IoU 0.</title><desc>IoU divides the shared area by the total area; when boxes do not touch it is 0 however close they are, which GIoU, DIoU and CIoU fix.</desc>
<text class="h" x="20" y="24">IoU = overlap / union</text>
<rect class="bx" x="30" y="50" width="100" height="100"/>
<rect class="bxa" x="50" y="70" width="100" height="100"/>
<rect class="bxo" x="50" y="70" width="80" height="80"/>
<text class="s" x="36" y="64">truth 5×5</text>
<text class="s ac" x="56" y="165">pred 5×5</text>
<text class="s ok" x="90" y="106" text-anchor="middle">overlap</text>
<text class="s ok" x="90" y="124" text-anchor="middle">4×4 = 16</text>
<text class="mono s" x="20" y="198">IoU = 16 / (25 + 25 − 16)</text>
<text class="mono s" x="20" y="218">    = 16 / 34 ≈ 0.47</text>
<text class="s wa" x="20" y="244">below 0.5: not a hit</text>
<line class="gr" x1="248" y1="12" x2="248" y2="250"/>
<text class="h" x="262" y="24">No overlap: IoU = 0</text>
<rect class="bx" x="270" y="50" width="60" height="46"/>
<rect class="bxa" x="340" y="56" width="60" height="46"/>
<text class="s" x="270" y="122">close miss: IoU = 0</text>
<rect class="bx" x="270" y="136" width="60" height="46"/>
<rect class="bxa" x="410" y="140" width="50" height="46"/>
<text class="s" x="270" y="206">far miss:   IoU = 0</text>
<text class="s wa" x="270" y="228">same score, no hint</text>
<text class="s ok" x="262" y="248">GIoU/DIoU/CIoU add distance</text>
</svg>
<figcaption>IoU divides the shared area by the total area; when boxes do not touch it is 0 however close they are, which GIoU, DIoU and CIoU fix.</figcaption>
</figure>

Warehouse detector faces ugly search space. Boxes can be any size and any aspect ratio. Standing worker is tall and narrow. Flat pallet is wide and short. Forklift is roughly square. Predicting raw coordinates from scratch is hard for neural networks because search space is enormous.

**Anchor boxes** shrink search space. They are predefined box templates — shapes and sizes — placed at every spatial location in feature map. Instead of predicting box from nothing, network predicts offsets: "box at this grid location is 1.2× wider and 0.8× taller than anchor template #4, and shifted 5 pixels right."

Small offsets from good starting point are much easier than absolute coordinates. Common setup uses 3 aspect ratios (1:1, 1:2, 2:1) at 3 scales, giving 9 anchors per location. Many teams run k-means clustering on ground-truth boxes to choose anchor shapes that fit dataset.

Anchors dominated detection from 2015 to about 2022. Newer anchor-free methods can match or beat anchor-based ones with simpler designs. More on that shift later.

Warehouse detector evaluates thousands of candidate locations per image. Many fire on same forklift, creating cluster of overlapping boxes. Need one final detection. **NMS** — Non-Maximum Suppression — does this.

Idea is simple. Sort predicted boxes by confidence. Keep most confident box. Remove any other box overlapping it above IoU threshold (usually 0.5). Take next surviving box. Repeat until no boxes remain.

NMS usually works. Weakness: real overlap. Two workers standing close may have high-IoU correct boxes, so NMS may suppress valid detection. **Soft-NMS** helps by decaying scores instead of deleting boxes. DETR removes NMS entirely with different approach.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Before NMS three boxes: two overlapping boxes on one forklift with scores 0.92 and 0.85, and one box with score 0.55 on a nearby object. After NMS the 0.85 box is removed."><title>Before NMS three boxes: two overlapping boxes on one forklift with scores 0.92 and 0.85, and one box with score 0.55 on a nearby object. After NMS the 0.85 box is removed.</title><desc>NMS keeps the most confident box, then removes any box that overlaps a kept box above IoU 0.5; a box on a different object survives.</desc>
<text class="h" x="20" y="24">Before NMS</text>
<rect class="bxa" x="40" y="56" width="110" height="80"/>
<rect class="ln dash" x="50" y="62" width="110" height="80"/>
<rect class="bx" x="140" y="70" width="60" height="70" fill="none"/>
<text class="s ac" x="40" y="50">0.92</text>
<text class="s" x="156" y="158" text-anchor="end">0.85</text>
<text class="s" x="172" y="64">0.55</text>
<line class="gr" x1="236" y1="12" x2="236" y2="166"/>
<text class="h" x="250" y="24">After NMS</text>
<rect class="bxo" x="270" y="56" width="110" height="80"/>
<rect class="bxo" x="370" y="70" width="60" height="70" fill="none"/>
<text class="s ok" x="270" y="50">0.92</text>
<text class="s ok" x="402" y="64">0.55</text>
<text class="s m" x="276" y="128">forklift</text>
<line class="gr" x1="20" y1="174" x2="460" y2="174"/>
<text class="mono s" x="20" y="196">1  sort: 0.92, 0.85, 0.55</text>
<text class="mono s ok" x="20" y="216">2  keep 0.92</text>
<text class="mono s wa" x="20" y="236">3  0.85: IoU 0.7 &gt; 0.5 → remove</text>
<text class="mono s ok" x="20" y="256">4  0.55: IoU 0.05 &lt; 0.5 → keep</text>
</svg>
<figcaption>NMS keeps the most confident box, then removes any box that overlaps a kept box above IoU 0.5; a box on a different object survives.</figcaption>
</figure>

#### The Detection Recipe

Generate candidate locations → predict box offsets (from anchors or directly) → classify boxes → apply NMS to remove duplicates. Every classical detector follows some form of this pipeline. Big differences lie in *how* candidates are generated and *when* classification happens.

### Two-Stage Detectors — The R-CNN Family

Modern detection story starts with family of models using two explicit steps: first *propose* regions that might contain objects, then *classify* each proposal and refine box. This two-step approach dominated from 2014 to 2016. Descendants remain competitive today.

Trace evolution because each step fixes specific painful bottleneck. Understanding bottlenecks makes architecture choices feel inevitable, not arbitrary.

**R-CNN** (Regions with CNN features) proved deep learning could dominate detection. Idea was brute force but effective: use Selective Search to generate about 2,000 region proposals per image — rectangular crops that "might contain something." Warp each crop to fixed size. Feed each through CNN independently. Classify with SVMs. Refine boxes with regression.

Accurate? Yes — it crushed Pascal VOC. Practical? No. Each image needed 2,000 separate CNN forward passes. Inference took 47 seconds per image. Training took 84 GPU hours. Warehouse system needs 30 FPS; this gives about 23 minutes per frame. Bad.

But insight was powerful: CNNs extract features so rich that even simple classifier on top beats hand-engineered detectors. Next question: how keep that power while removing absurd redundancy?

Waste in R-CNN was obvious. Those 2,000 proposals overlap heavily. Many share same image pixels. No reason to recompute CNN features from scratch for each one.

**Fast R-CNN** fixed this with one key change: run CNN once on full image to get one shared feature map. Then extract each proposal's features from that map with **RoI Pooling** (Region of Interest Pooling). RoI Pooling turns variable-sized region into fixed-size output by splitting region into grid and max-pooling within each cell.

Massive speedup. Expensive CNN computation happens once, not 2,000 times. Classification and box regression now happen in one end-to-end network. But one bottleneck remained: Selective Search still ran on CPU and took about 2 seconds per image. Neural network was fast. Proposal generation was not.

**Faster R-CNN** removed last hand-crafted piece. Instead of Selective Search, it introduced **Region Proposal Network (RPN)** — small convolutional network sliding over shared feature map. At each position and for each anchor, it predicts two things: objectness and box offsets.

```text
# Faster R-CNN pipeline
Image → Backbone CNN → Shared Feature Map
                              ↓
                   Region Proposal Network (RPN)
                     "Is there something here? Adjust this anchor."
                              ↓
                   ~300 highest-scoring proposals
                              ↓
                   RoI Align → Fixed-size features per proposal
                              ↓
                   Classification head: "What is it?"
                   Box regression head: "Where exactly?"
```

RPN is light — only few convolutional layers — and shares backbone features, so proposals cost almost nothing. What took 2 seconds with Selective Search takes about 10 milliseconds with RPN. Full pipeline — features, proposals, classification, box regression — becomes one end-to-end network with multi-task loss.

In 18 months, jump was huge. R-CNN: 47 seconds per image, four separate stages, SVMs, external proposals. Faster R-CNN: 200 milliseconds per image, fully differentiable, one network. Same core idea — propose then classify. Engineering changed from "research prototype" to production foundation.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Three pipelines. R-CNN: Selective Search makes 2,000 crops, the CNN runs 2,000 times, then SVM, 47 seconds per image. Fast R-CNN: the CNN runs once, Selective Search takes about 2 seconds on CPU, RoI Pool feeds class and box heads. Faster R-CNN: CNN once, RPN about 10 ms, RoI Align, heads, 0.2 seconds per image."><title>Three pipelines. R-CNN: Selective Search makes 2,000 crops, the CNN runs 2,000 times, then SVM, 47 seconds per image. Fast R-CNN: the CNN runs once, Selective Search takes about 2 seconds on CPU, RoI Pool feeds class and box heads. Faster R-CNN: CNN once, RPN about 10 ms, RoI Align, heads, 0.2 seconds per image.</title><desc>Each step removes the slowest part: 2,000 CNN runs become one, then Selective Search on CPU becomes a small RPN on the shared features.</desc>
<defs><marker id="b0905c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">R-CNN: 47 s per image</text>
<rect class="bx" x="20" y="34" width="100" height="44" rx="5"/><text class="s" x="70" y="52" text-anchor="middle">Sel. Search</text><text class="s m" x="70" y="70" text-anchor="middle">2,000 crops</text>
<rect class="bxw" x="135" y="34" width="100" height="44" rx="5"/><text class="s" x="185" y="52" text-anchor="middle">CNN × 2,000</text><text class="s wa" x="185" y="70" text-anchor="middle">one per crop</text>
<rect class="bx" x="250" y="34" width="100" height="44" rx="5"/><text class="s" x="300" y="52" text-anchor="middle">SVM class</text><text class="s m" x="300" y="70" text-anchor="middle">+ box regr.</text>
<path class="ln" d="M120,56 H133" marker-end="url(#b0905c)"/>
<path class="ln" d="M235,56 H248" marker-end="url(#b0905c)"/>
<text class="h" x="20" y="118">Fast R-CNN: CNN runs once</text>
<rect class="bxa" x="20" y="128" width="100" height="44" rx="5"/><text class="s" x="70" y="146" text-anchor="middle">CNN × 1</text><text class="s m" x="70" y="164" text-anchor="middle">whole image</text>
<rect class="bxw" x="135" y="128" width="100" height="44" rx="5"/><text class="s" x="185" y="146" text-anchor="middle">Sel. Search</text><text class="s wa" x="185" y="164" text-anchor="middle">≈2 s on CPU</text>
<rect class="bx" x="250" y="128" width="100" height="44" rx="5"/><text class="s" x="300" y="155" text-anchor="middle">RoI Pool</text>
<rect class="bx" x="365" y="128" width="100" height="44" rx="5"/><text class="s" x="415" y="155" text-anchor="middle">class + box</text>
<path class="ln" d="M235,150 H248" marker-end="url(#b0905c)"/>
<path class="ln" d="M70,172 V184 H290 V174" marker-end="url(#b0905c)"/>
<text class="s m" x="180" y="198" text-anchor="middle">feature map</text>
<path class="ln" d="M350,150 H363" marker-end="url(#b0905c)"/>
<text class="h" x="20" y="230">Faster R-CNN: 0.2 s per image</text>
<rect class="bxa" x="20" y="240" width="100" height="44" rx="5"/><text class="s" x="70" y="258" text-anchor="middle">CNN × 1</text><text class="s m" x="70" y="276" text-anchor="middle">whole image</text>
<rect class="bxo" x="135" y="240" width="100" height="44" rx="5"/><text class="s" x="185" y="258" text-anchor="middle">RPN</text><text class="s ok" x="185" y="276" text-anchor="middle">≈10 ms</text>
<rect class="bx" x="250" y="240" width="100" height="44" rx="5"/><text class="s" x="300" y="258" text-anchor="middle">RoI Align</text><text class="s m" x="300" y="276" text-anchor="middle">~300 boxes</text>
<rect class="bx" x="365" y="240" width="100" height="44" rx="5"/><text class="s" x="415" y="267" text-anchor="middle">class + box</text>
<path class="la" d="M120,262 H133" marker-end="url(#b0905c)"/>
<path class="la" d="M235,262 H248" marker-end="url(#b0905c)"/>
<path class="la" d="M350,262 H363" marker-end="url(#b0905c)"/>
</svg>
<figcaption>Each step removes the slowest part: 2,000 CNN runs become one, then Selective Search on CPU becomes a small RPN on the shared features.</figcaption>
</figure>

Need mention **RoI Align**. This detail separates real understanding from memorized names. Original RoI Pooling snapped proposal coordinates to nearest integer grid cell. That quantization causes small spatial misalignments. Classification tolerates it. Pixel-level tasks do not.

**RoI Align** (Mask R-CNN, 2017) replaces rounding with bilinear interpolation. Instead of snapping to cells, it samples exact floating-point coordinates. Small code change. Big mask-quality gain. Modern two-stage detectors use RoI Align by default.

#### Why Two Stages Still Make Sense

RPN acts like coarse attention — it removes ~99% background, so second stage classifies only few hundred promising regions. Divide-and-conquer gives two-stage detectors top accuracy on benchmarks. Cost is speed.

### One-Stage Detectors — The Speed Path

Two-stage detectors are accurate. Obvious question: need two steps at all? What if class labels and bounding boxes come directly from feature map in one pass?

That is one-stage detection. It trades careful region-by-region attention for speed. With right training tricks, accuracy gap can shrink too.

YOLO first looked almost too simple. **YOLO** (2016) divides input image into S×S grid. Each grid cell handles objects whose centers fall inside it. Each cell predicts B bounding boxes with confidence and C class probabilities. One forward pass does everything.

```text
# YOLO's output tensor
Input image → CNN backbone → S × S × (B × 5 + C) tensor

# Each grid cell predicts:
#   B boxes: (cx, cy, w, h, confidence) for each
#   C class probabilities shared across all boxes in that cell

# Example: S=7, B=2, C=20 (Pascal VOC)
# Output: 7 × 7 × (2 × 5 + 20) = 7 × 7 × 30
```

Back to warehouse. With 7×7 grid, image splits into 49 cells. Forklift whose center lands in cell (3, 4) gets detected by that cell. Cell predicts two boxes and confidence scores, and class distribution says "98% forklift." Full detection happens in one shot — no proposals, no second stage.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A 7 by 7 grid over the image. The forklift center falls in cell (3, 4). That cell outputs 30 numbers: two boxes of 5 numbers each and 20 class probabilities. The whole output is 7 by 7 by 30."><title>A 7 by 7 grid over the image. The forklift center falls in cell (3, 4). That cell outputs 30 numbers: two boxes of 5 numbers each and 20 class probabilities. The whole output is 7 by 7 by 30.</title><desc>The cell that holds an object's center predicts it: B = 2 boxes of 5 numbers plus C = 20 class scores, so the output is 7 × 7 × 30.</desc>
<defs><marker id="b0905d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">7 × 7 grid = 49 cells</text>
<rect class="bx" x="20" y="44" width="196" height="196"/>
<line class="gr" x1="20" y1="44" x2="20" y2="240"/>
<line class="gr" x1="20" y1="44" x2="216" y2="44"/>
<line class="gr" x1="48" y1="44" x2="48" y2="240"/>
<line class="gr" x1="20" y1="72" x2="216" y2="72"/>
<line class="gr" x1="76" y1="44" x2="76" y2="240"/>
<line class="gr" x1="20" y1="100" x2="216" y2="100"/>
<line class="gr" x1="104" y1="44" x2="104" y2="240"/>
<line class="gr" x1="20" y1="128" x2="216" y2="128"/>
<line class="gr" x1="132" y1="44" x2="132" y2="240"/>
<line class="gr" x1="20" y1="156" x2="216" y2="156"/>
<line class="gr" x1="160" y1="44" x2="160" y2="240"/>
<line class="gr" x1="20" y1="184" x2="216" y2="184"/>
<line class="gr" x1="188" y1="44" x2="188" y2="240"/>
<line class="gr" x1="20" y1="212" x2="216" y2="212"/>
<line class="gr" x1="216" y1="44" x2="216" y2="240"/>
<line class="gr" x1="20" y1="240" x2="216" y2="240"/>
<rect class="bxa" x="132" y="128" width="28" height="28"/>
<rect class="ln dash" x="96" y="104" width="100" height="76"/>
<circle class="fa" cx="146" cy="142" r="4"/>
<text class="s m" x="100" y="196">forklift</text>
<text class="s ac" x="20" y="262">cell (3, 4) owns it</text>
<path class="la" d="M162,142 H246" marker-end="url(#b0905d)"/>
<text class="h" x="252" y="24">one cell predicts</text>
<rect class="bx" x="252" y="44" width="208" height="32" rx="4"/><text class="mono s" x="260" y="65">box 1: cx cy w h conf</text>
<rect class="bx" x="252" y="84" width="208" height="32" rx="4"/><text class="mono s" x="260" y="105">box 2: cx cy w h conf</text>
<rect class="bxo" x="252" y="124" width="208" height="52" rx="4"/><text class="mono s" x="260" y="145">20 class probs</text><text class="mono s ok" x="260" y="165">forklift 0.98</text>
<text class="mono s" x="252" y="202">2 × 5 + 20 = 30 numbers</text>
<text class="mono s ac" x="252" y="236">output: 7 × 7 × 30</text>
<text class="mono s m" x="252" y="256">S × S × (B×5 + C)</text>
</svg>
<figcaption>The cell that holds an object's center predicts it: B = 2 boxes of 5 numbers plus C = 20 class scores, so the output is 7 × 7 × 30.</figcaption>
</figure>

YOLOv1 ran at 45 FPS — real time on one GPU. But limits were clear. Each cell could detect only B objects, so nearby objects in same cell caused misses. Small objects suffered because they occupied tiny parts of cells. Still, core insight — treat detection as one regression problem — opened new design space.

YOLO family changed dramatically across versions. Evolution shows what matters in practical detection.

**YOLOv2** (2017) added anchor boxes, so network predicted offsets from templates instead of raw coordinates. It added batch normalization everywhere and trained at multiple input resolutions. Accuracy jumped.

**YOLOv3** (2018) added multi-scale predictions — three feature-map resolutions via Feature Pyramid Network. This fixed small-object weakness. Backbone moved to much deeper Darknet-53.

**YOLOv4** (2020) was engineering masterclass. It added "bag of freebies" — mosaic augmentation, CIoU loss, self-adversarial training — which improve accuracy without slowing inference, plus "bag of specials" — CSPDarknet and PANet — which add small inference cost for larger accuracy gains.

**YOLOv5** (2020) had no academic paper and naming was controversial, but Ultralytics' PyTorch implementation became most-deployed YOLO variant because engineering was excellent — easy training, easy export, strong docs.

**YOLOv8** (2023) made major shift: anchor-free detection. Instead of template offsets, it predicts object centers and dimensions directly. Decoupled head separates classification and box regression, letting each task use features tuned for its own goal. YOLOv8 supports detection, instance segmentation, and pose estimation in one architecture.

**YOLO11** (2024) is latest version, with better backbone efficiency and better accuracy across tasks.

Trend across versions is clear: stronger backbones, better feature fusion, fewer hand-crafted parts, more general tasks. YOLO started as speed hack. Now it is production-grade family that rivals two-stage detectors on accuracy while keeping real-time performance.

**SSD** (Single Shot MultiBox Detector, 2016) attacked YOLO's small-object weakness by predicting from multiple feature-map layers at once. Early high-resolution layers handle small objects. Later large-receptive-field layers handle big ones. SSD attaches prediction heads to each layer, each with anchors scaled to that resolution.

This multi-scale idea proved fundamental. Feature Pyramid Networks (FPN), YOLOv3's three-scale predictions, and nearly every modern detector adopted some version.

For years, one-stage detectors were faster but less accurate than two-stage ones. Many thought reason was architecture — two stages give richer features. **RetinaNet** (2017) showed real problem was training.

Problem: one-stage detector evaluates about 100,000 candidate locations per image. Maybe 10 contain objects. Rest are background. Standard cross-entropy weights all examples equally, so 99.99% of training compute goes into trivially easy background. Hard examples — true objects, ambiguous boundaries — get drowned out.

Two-stage detectors avoid this because RPN removes most background before classification. One-stage detectors see everything at once. Imbalance is brutal.

**Focal loss** fixed this with simple modification:

```text
# Standard cross-entropy
CE(p) = -log(p)

# Focal loss
FL(p) = -(1 - p)^γ × log(p)
# When p is high (easy example, model already confident):
#   (1 - 0.95)^2 = 0.0025 → loss multiplied by 0.0025 → nearly zero
#
# When p is low (hard example, model struggling):
#   (1 - 0.3)^2 = 0.49 → loss barely reduced → full learning signal
#
# γ = 2 is typical. Easy examples get ~100× less weight.
```

`(1 - p)^γ` acts as dynamic difficulty weight. Easier example means higher model confidence, so loss gets crushed harder. Training compute shifts naturally toward hard, informative examples.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Loss against p, the probability of the true class. Cross-entropy and focal loss with gamma 2. At p 0.3 focal loss keeps about half of the loss; at p 0.95 it is near zero."><title>Loss against p, the probability of the true class. Cross-entropy and focal loss with gamma 2. At p 0.3 focal loss keeps about half of the loss; at p 0.95 it is near zero.</title><desc>Focal loss multiplies cross-entropy by (1 − p)²: hard examples keep most of their loss, confident easy ones drop to almost nothing.</desc>
<line class="ln" x1="60" y1="230" x2="450" y2="230"/>
<line class="ln" x1="60" y1="230" x2="60" y2="36"/>
<line class="gr dash" x1="60" y1="166.7" x2="440" y2="166.7"/>
<line class="gr dash" x1="60" y1="103.3" x2="440" y2="103.3"/>
<line class="gr dash" x1="60" y1="40" x2="440" y2="40"/>
<text class="s m" x="52" y="234" text-anchor="end">0</text>
<text class="s m" x="52" y="171" text-anchor="end">1</text>
<text class="s m" x="52" y="107" text-anchor="end">2</text>
<text class="s m" x="52" y="44" text-anchor="end">3</text>
<text class="s m" x="60" y="248" text-anchor="middle">0</text>
<text class="s m" x="250" y="248" text-anchor="middle">0.5</text>
<text class="s m" x="440" y="248" text-anchor="middle">1</text>
<text class="s" x="250" y="270" text-anchor="middle">p = model prob of the true class</text>
<text class="s m" x="20" y="24">loss</text>
<path class="ln" d="M79.0,40.3 L82.8,51.8 L86.6,61.6 L90.4,70.0 L94.2,77.5 L98.0,84.2 L101.8,90.2 L105.6,95.7 L109.4,100.8 L113.2,105.5 L117.0,109.8 L120.8,113.9 L124.6,117.8 L128.4,121.4 L132.2,124.8 L136.0,128.1 L139.8,131.2 L143.6,134.1 L147.4,136.9 L151.2,139.6 L155.0,142.2 L158.8,144.7 L162.6,147.1 L166.4,149.4 L170.2,151.6 L174.0,153.7 L181.6,157.8 L189.2,161.7 L196.8,165.3 L204.4,168.7 L212.0,172.0 L219.6,175.1 L227.2,178.0 L234.8,180.8 L242.4,183.5 L250.0,186.1 L261.4,189.8 L272.8,193.3 L284.2,196.6 L295.6,199.7 L307.0,202.7 L318.4,205.6 L329.8,208.3 L341.2,210.9 L352.6,213.4 L364.0,215.9 L375.4,218.2 L386.8,220.4 L398.2,222.6 L409.6,224.7 L421.0,226.8 L432.4,228.7 L440.0,230.0"/>
<path class="la" d="M79.0,58.8 L82.8,72.6 L86.6,84.3 L90.4,94.6 L94.2,103.7 L98.0,111.9 L101.8,119.3 L105.6,126.0 L109.4,132.2 L113.2,137.9 L117.0,143.2 L120.8,148.1 L124.6,152.7 L128.4,157.0 L132.2,161.0 L136.0,164.8 L139.8,168.3 L143.6,171.7 L147.4,174.8 L151.2,177.8 L155.0,180.6 L158.8,183.3 L162.6,185.8 L166.4,188.2 L170.2,190.5 L174.0,192.6 L181.6,196.6 L189.2,200.2 L196.8,203.5 L204.4,206.4 L212.0,209.1 L219.6,211.5 L227.2,213.7 L234.8,215.7 L242.4,217.4 L250.0,219.0 L261.4,221.1 L272.8,222.9 L284.2,224.4 L295.6,225.6 L307.0,226.7 L318.4,227.5 L329.8,228.2 L341.2,228.7 L352.6,229.1 L364.0,229.4 L375.4,229.7 L386.8,229.8 L398.2,229.9 L409.6,230.0 L440.0,230.0"/>
<line class="lw dash" x1="174" y1="153.7" x2="174" y2="192.6"/>
<circle class="fw" cx="174" cy="153.7" r="3"/><circle class="fw" cx="174" cy="192.6" r="3"/>
<text class="s wa" x="182" y="124">hard, p = 0.3</text>
<text class="s wa" x="182" y="140">kept: × 0.49</text>
<circle class="fo" cx="421" cy="226.8" r="3"/>
<text class="s ok" x="440" y="176" text-anchor="end">easy, p = 0.95</text>
<text class="s ok" x="440" y="192" text-anchor="end">× 0.0025</text>
<line class="ln" x1="300" y1="56" x2="326" y2="56"/><text class="s" x="334" y="60">CE = −log p</text>
<line class="la" x1="300" y1="78" x2="326" y2="78"/><text class="s ac" x="334" y="82">FL, γ = 2</text>
</svg>
<figcaption>Focal loss multiplies cross-entropy by (1 − p)²: hard examples keep most of their loss, confident easy ones drop to almost nothing.</figcaption>
</figure>

With focal loss, RetinaNet became first one-stage detector to match Faster R-CNN accuracy at one-stage speed. It proved gap was training problem — specifically loss-function problem — not fundamental architectural limit. That insight changed field direction.

#### Focal Loss Beyond Detection

Focal loss matters anywhere dense predictions face extreme class imbalance — segmentation, dense retrieval, multi-label classification with many rare labels. Principle is general: stop spending training capacity on examples model already gets right.

### DETR — When Transformers Replaced the Pipeline

Everything so far shares pattern: anchors, proposals, NMS, hand-tuned thresholds. These parts work, but they are engineering artifacts. **DETR** (DEtection TRansformer, 2020) asked: what if all of it disappears?

DETR treats detection as **direct set prediction**. Image goes through CNN backbone. Feature map becomes sequence. Transformer encoder processes sequence. Transformer decoder uses N learned **object queries** — embeddings that learn to ask about object locations. Decoder outputs N predictions. No anchors. No NMS. No proposal stage.

```text
# DETR pipeline
Image → CNN backbone → Feature map → Flatten to sequence
    → Transformer Encoder (global reasoning across image)
    → Transformer Decoder (N learned object queries attend to image)
    → N predictions: (class, bounding box) pairs
# N is fixed (e.g., 100). Most slots predict "no object."
# Each query specializes during training to handle different
# spatial regions or object types.
```

Key idea is **bipartite matching**. During training, DETR uses Hungarian algorithm to find optimal one-to-one assignment between N predictions and ground-truth objects. Each object matches exactly one prediction slot. Unmatched slots learn "no object." Duplicate detections disappear *by design*, so NMS is unnecessary.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="DETR has N prediction slots. Hungarian matching links slot 2 to the forklift and slot 5 to the worker, one to one. All other slots are trained to say no object."><title>DETR has N prediction slots. Hungarian matching links slot 2 to the forklift and slot 5 to the worker, one to one. All other slots are trained to say no object.</title><desc>Hungarian matching pairs each real object with exactly one slot; every other slot learns "no object", so duplicates are trained away.</desc>
<defs><marker id="b0905f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0905g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">N slots</text>
<text class="h" x="320" y="24">ground truth</text>
<rect class="bx" x="20" y="40" width="110" height="26" rx="4"/><text class="s" x="75" y="58" text-anchor="middle">slot 1</text>
<rect class="bxa" x="20" y="74" width="110" height="26" rx="4"/><text class="s" x="75" y="92" text-anchor="middle">slot 2</text>
<rect class="bx" x="20" y="108" width="110" height="26" rx="4"/><text class="s" x="75" y="126" text-anchor="middle">slot 3</text>
<rect class="bx" x="20" y="142" width="110" height="26" rx="4"/><text class="s" x="75" y="160" text-anchor="middle">slot 4</text>
<rect class="bxa" x="20" y="176" width="110" height="26" rx="4"/><text class="s" x="75" y="194" text-anchor="middle">slot 5</text>
<rect class="bx" x="20" y="210" width="110" height="26" rx="4"/><text class="s" x="75" y="228" text-anchor="middle">slot 6</text>
<text class="s m" x="75" y="256" text-anchor="middle">… up to N = 100</text>
<rect class="bxo" x="320" y="62" width="140" height="34" rx="4"/><text class="s" x="390" y="84" text-anchor="middle">forklift</text>
<rect class="bxo" x="320" y="128" width="140" height="34" rx="4"/><text class="s" x="390" y="150" text-anchor="middle">worker</text>
<rect class="bx dash" x="320" y="196" width="140" height="34" rx="4"/><text class="s m" x="390" y="218" text-anchor="middle">no object ∅</text>
<path class="la" d="M130,87 C220,87 230,79 318,79" marker-end="url(#b0905f)"/>
<path class="la" d="M130,189 C220,189 230,145 318,145" marker-end="url(#b0905f)"/>
<path class="ln dash" d="M130,53 C230,53 240,207 318,209" marker-end="url(#b0905g)"/>
<path class="ln dash" d="M130,121 C230,121 240,211 318,211"/>
<path class="ln dash" d="M130,155 C230,155 240,213 318,213"/>
<path class="ln dash" d="M130,223 C230,223 240,215 318,215"/>
<text class="s ac" x="20" y="282">one-to-one match: a duplicate has no partner, so no NMS</text>
</svg>
<figcaption>Hungarian matching pairs each real object with exactly one slot; every other slot learns "no object", so duplicates are trained away.</figcaption>
</figure>

DETR paper felt elegant. No hand-crafted components. End-to-end differentiable. Conceptually clean. Price was high: DETR needed 500 training epochs (vs. ~36 for Faster R-CNN) and struggled with small objects. Global attention treats all spatial locations equally, so DETR lacked multi-scale bias that FPN detectors get free.

Follow-up work fixed practical issues. **Deformable DETR** replaced global attention with deformable attention — sparse learned sampling points instead of all locations — cutting convergence to ~50 epochs and greatly improving small objects. **DINO** added denoising training and better query initialization, reaching or beating best traditional detectors. **RT-DETR** optimized real-time inference, making transformer detection deployable.

DETR family shows important lesson: transformers can work for detection, but they needed targeted engineering — deformable attention, multi-scale features, better training recipes — before they became practical. Initial elegance was necessary. Not sufficient.

### Anchor-Free Detectors — Simplifying the Pipeline

Alongside DETR, another movement simplified detection from different direction: remove anchors.

Anchor design is tedious. Need aspect ratios, scales, and counts. Wrong choices miss objects. Teams often run k-means on ground-truth boxes to pick anchors. Works, but remains hand-tuned step in learned pipeline.

**CornerNet** (2018) predicted top-left and bottom-right corners as heatmaps, then grouped them into boxes. **CenterNet** (2019) simplified further: predict object centers as heatmaps and regress width/height from each center. **FCOS** (2019) went fully convolutional — each feature-map pixel predicts distances to four box edges of nearest object, plus centerness score that down-weights poor predictions far from object center.

These methods are simpler, use fewer hyperparameters, and avoid anchor-object matching complexity. Modern YOLOv8+ adopted anchor-free designs. Field has mostly moved past explicit anchors — useful intermediate step, but direct regression from points or centers proved enough.

### Detection Evaluation — Metrics That Matter

Detection evaluation is harder than classification because metric must answer two questions at once: did model find right objects, and did it place boxes correctly?

For each class, sort detections by confidence. Sweep down list and compute precision and recall at each step. Area under precision-recall curve is **Average Precision (AP)** for that class — measure of how well model ranks true detections above false ones. Average AP across classes gives **mAP** (mean Average Precision), standard detector comparison number.

But mAP depends on IoU threshold: how tight must box be to count as correct?

**mAP@0.5** (Pascal VOC) counts boxes with IoU above 0.5 as correct. Lenient. **mAP@0.75** demands tighter boxes. **mAP@[0.5:0.95]** (COCO) averages ten thresholds — gold standard because it rewards precise localization, not rough hits.

COCO also reports size breakdown: **APS** (small, area &lt; 32²), **APM** (medium), **APL** (large). This matters because detectors behave very differently by size. Model with strong overall mAP may still fail on small objects. In warehouse, pallets are large and easy. Loose bolts on floor are tiny and critical. Always inspect size breakdown.

| **Detector** | **Type** | **Speed** | **Accuracy** | **Best For** |
|---|---|---|---|---|
| **Faster R-CNN** | Two-stage | ~5–15 FPS | High | Offline processing, accuracy-critical tasks |
| **YOLOv8 / YOLO11** | One-stage, anchor-free | ~80–160 FPS | High | Real-time video, edge deployment |
| **RetinaNet** | One-stage | ~10–20 FPS | High | One-stage speed, two-stage accuracy |
| **DETR / DINO** | Transformer | ~10–20 FPS | Very high | NMS-free pipelines, clean architectures |
| **RT-DETR** | Transformer | ~30–70 FPS | High | Real-time transformer detection |
| **FCOS / CenterNet** | One-stage, anchor-free | ~30–50 FPS | High | Simple pipeline, fewer hyperparameters |

These speeds are rough guides. Real performance depends heavily on backbone, input resolution, hardware, and batch size. Core tradeoff remains: more computation buys accuracy; simplicity buys speed. Gap narrows every year.

## Segmentation

Detection draws rectangles around things. Useful, but rectangle is blunt. It includes background, ignores shape, and cannot say which pixel belongs to which object. In warehouse, one box around stacked pallets includes empty gaps. Robotic arm needs exact boundary, not "somewhere inside rectangle."

Segmentation is pixel-level classification. Instead of one label per image or one label per box, it assigns label to every pixel. Output is map same size as input. Each pixel carries prediction. Three flavors exist, each answering different question.

### Three Flavors of Segmentation

#### Semantic segmentation

Every pixel gets class label. All forklift pixels are "forklift." All floor pixels are "floor." All worker pixels are "worker." Limitation: semantic segmentation cannot separate individual objects of same class. Two nearby workers become one blob of "worker" pixels. You know class in region. You do not know count or exact instance boundaries.

Fine when instance identity does not matter — autonomous driving, satellite land-use mapping, scene parsing. Not fine when you must count items or track individuals.

#### Instance segmentation

Each object gets its own pixel-perfect mask. Worker 1, Worker 2, Worker 3 — separate boundaries. Harder task: model must classify pixels and group them into distinct instances. It combines detection with segmentation.

In warehouse, instance segmentation lets system count exact pallet stacks and trace precise outline of each one. Critical for robotic manipulation and inventory management.

#### Panoptic segmentation

Panoptic segmentation unifies both flavors. Scene splits into **stuff** (amorphous regions like floor, walls, sky) and **things** (countable objects like forklifts, workers, pallets). Stuff gets semantic labels. Things get individual instance masks. Every pixel is covered — no gaps, no overlaps.

| **Task** | **What It Tells You** | **Warehouse Example** | **Limitation** |
|---|---|---|---|
| **Semantic** | Class of every pixel | All "floor" pixels labeled, all "pallet" pixels labeled | Can't separate Pallet 1 from Pallet 2 |
| **Instance** | Which object each pixel belongs to | Pallet 1 mask, Pallet 2 mask, Worker 1 mask | Doesn't label amorphous stuff (floor, walls) |
| **Panoptic** | Both, for everything | Floor (stuff) + Pallet 1, Pallet 2, Worker 1 (things) | More complex training and evaluation |

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Three panels of the same scene with two workers on a floor. Semantic: both workers are one worker blob and the floor is labelled. Instance: W1 and W2 are separate, the floor has no label. Panoptic: floor as stuff plus W1 and W2 as things."><title>Three panels of the same scene with two workers on a floor. Semantic: both workers are one worker blob and the floor is labelled. Instance: W1 and W2 are separate, the floor has no label. Panoptic: floor as stuff plus W1 and W2 as things.</title><desc>Semantic labels classes but merges touching workers; instance splits W1 and W2 but skips the floor; panoptic does both.</desc>
<text class="h" x="20" y="24">Semantic</text>
<text class="h" x="174" y="24">Instance</text>
<text class="h" x="328" y="24">Panoptic</text>
<rect class="gr" x="20" y="40" width="132" height="120"/>
<rect class="bx" x="20" y="130" width="132" height="30"/><text class="s" x="86" y="150" text-anchor="middle">floor</text>
<rect class="bxa" x="51" y="56" width="70" height="74"/>
<text class="s ac" x="86" y="98" text-anchor="middle">worker</text>
<rect class="gr" x="174" y="40" width="132" height="120"/>
<rect class="bx dash" x="174" y="130" width="132" height="30" fill="none"/><text class="s m" x="240" y="150" text-anchor="middle">no label</text>
<rect class="bxa" x="205" y="56" width="35" height="74"/><text class="s ac" x="222" y="98" text-anchor="middle">W1</text>
<rect class="bxo" x="240" y="56" width="35" height="74"/><text class="s ok" x="257" y="98" text-anchor="middle">W2</text>
<rect class="gr" x="328" y="40" width="132" height="120"/>
<rect class="bx" x="328" y="130" width="132" height="30"/><text class="s" x="394" y="150" text-anchor="middle">floor: stuff</text>
<rect class="bxa" x="359" y="56" width="35" height="74"/><text class="s ac" x="376" y="98" text-anchor="middle">W1</text>
<rect class="bxo" x="394" y="56" width="35" height="74"/><text class="s ok" x="411" y="98" text-anchor="middle">W2</text>
<text class="s" x="20" y="184">2 workers =</text><text class="s wa" x="20" y="202">one blob</text>
<text class="s" x="174" y="184">W1, W2 apart</text><text class="s wa" x="174" y="202">floor: none</text>
<text class="s" x="328" y="184">stuff + things</text><text class="s ok" x="328" y="202">every pixel</text>
</svg>
<figcaption>Semantic labels classes but merges touching workers; instance splits W1 and W2 but skips the floor; panoptic does both.</figcaption>
</figure>

Recent **Mask2Former** deserves mention. It treats all three segmentation tasks as one problem — predict set of binary masks with class labels — using Transformer decoder with learned mask embeddings. One architecture. Three tasks. State-of-the-art results on COCO, ADE20K, and Cityscapes. Strong sign field is converging toward unified models.

### FCN — The Starting Point

Before 2015, pixel-level segmentation meant sliding patch classifier across image, one pixel at a time. Thousands of overlapping forward passes per image. Very slow.

**Fully Convolutional Network** (Long et al., 2015) made one key observation: replace fully connected layers in classification CNN with 1×1 convolutions, and whole network becomes fully convolutional. Then it accepts any input size and outputs spatial map in one forward pass. Instead of "this image is a cat," it outputs spatial probability map of cat-ness.

Catch: repeated pooling makes output tiny — maybe 7×7 for 224×224 input. FCN restores resolution with **transposed convolutions** (learned upsampling). Paper showed that combining upsampled predictions with earlier-layer features (FCN-32s → FCN-16s → FCN-8s) — skip connections — sharpened boundaries.

FCN proved end-to-end pixel prediction was possible. But outputs stayed coarse, and architecture lacked principled way to mix low-level spatial detail with high-level semantics. Then U-Net arrived.

### U-Net — The Architecture That Conquered Medical Imaging

If one segmentation architecture deserves deep understanding, it is **U-Net** (Ronneberger et al., 2015). Built first for biomedical image segmentation, where labeled data is scarce. Now default segmentation architecture across domains — cells, satellites, industrial inspection, even backbone inside diffusion models like Stable Diffusion.

U-Net has symmetric structure that looks like letter U. Left side is **encoder** (contracting path): convolution stacks plus max-pooling, steadily shrinking spatial resolution while increasing channels. Each pooling step halves resolution and doubles channels. This path captures *what* image contains, but loses *where* details.

Right side is **decoder** (expanding path): transposed convolutions that raise spatial resolution while reducing channels. This path tries to recover spatial detail destroyed by pooling.

```text
U-Net Architecture (Simplified)

Input (572×572)
    │
    ▼
┌─────────────┐                    ┌─────────────┐
│ Conv 3×3 ×2 │─── skip concat ──▶│ Conv 3×3 ×2 │──▶ Output (C classes)
│  64 ch      │                    │  64 ch      │
└──────┬──────┘                    └──────▲──────┘
  pool ↓                             up   │
┌─────────────┐                    ┌─────────────┐
│ Conv 3×3 ×2 │─── skip concat ──▶│ Conv 3×3 ×2 │
│  128 ch     │                    │  128 ch     │
└──────┬──────┘                    └──────▲──────┘
  pool ↓                             up   │
┌─────────────┐                    ┌─────────────┐
│ Conv 3×3 ×2 │─── skip concat ──▶│ Conv 3×3 ×2 │
│  256 ch     │                    │  256 ch     │
└──────┬──────┘                    └──────▲──────┘
  pool ↓                             up   │
┌─────────────┐                    ┌─────────────┐
│ Conv 3×3 ×2 │─── skip concat ──▶│ Conv 3×3 ×2 │
│  512 ch     │                    │  512 ch     │
└──────┬──────┘                    └──────▲──────┘
  pool ↓                             up   │
   ┌──────────────┐                       │
   │  Conv 3×3 ×2 │───────────────────────┘
   │  1024 ch     │  (bottleneck — deepest features)
   └──────────────┘
```

Encoder-decoder alone is not special — FCN had that. U-Net magic is **skip connections**. At each level, encoder feature maps are concatenated — not added, concatenated — with decoder upsampled maps before more convolution.

What does this do? Bottleneck features (1024 channels, tiny spatial map) hold strong semantics — "this region is tumor" — but almost no spatial precision. Encoder features at same scale hold exact spatial structure — "edge exists at these coordinates" — but weaker semantics. Concatenation gives decoder *both*: high-level "what" from deep features and fine-grained "where" from encoder skip. Later convolutions learn fusion.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Deepest U-Net decoder level. The 1024-channel bottleneck is up-sampled to 512 channels. The 512-channel encoder skip is copied across. Concatenation gives 1024 channels, then two 3 by 3 convs give 512 channels."><title>Deepest U-Net decoder level. The 1024-channel bottleneck is up-sampled to 512 channels. The 512-channel encoder skip is copied across. Concatenation gives 1024 channels, then two 3 by 3 convs give 512 channels.</title><desc>At each level the decoder stacks the encoder's sharp "where" maps next to its upsampled "what" maps, doubling the channels before the convs.</desc>
<defs><marker id="b0905h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0905i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">width = channels, height = map size</text>
<rect class="bxo" x="20" y="70" width="40" height="100"/>
<text class="s ok" x="40" y="208" text-anchor="middle">where</text>
<rect class="bxa" x="90" y="130" width="80" height="40"/>
<text class="s ac" x="130" y="208" text-anchor="middle">what</text>
<rect class="bxa" x="220" y="70" width="40" height="100"/>
<rect class="bxo" x="290" y="70" width="40" height="100"/>
<rect class="bxa" x="330" y="70" width="40" height="100"/>
<rect class="bx" x="420" y="70" width="40" height="100"/>
<path class="lo" d="M40,70 V40 H310 V68" marker-end="url(#b0905i)"/>
<text class="s ok" x="175" y="36" text-anchor="middle">skip: copy as is</text>
<path class="ln" d="M170,150 H218" marker-end="url(#b0905h)"/>
<text class="s m" x="194" y="142" text-anchor="middle">up</text>
<path class="ln" d="M260,120 H288" marker-end="url(#b0905h)"/>
<path class="ln" d="M370,120 H418" marker-end="url(#b0905h)"/>
<text class="s m" x="394" y="112" text-anchor="middle">conv</text>
<text class="s" x="40" y="190" text-anchor="middle">enc 512</text>
<text class="s" x="130" y="190" text-anchor="middle">1024</text>
<text class="s" x="240" y="208" text-anchor="middle">up 512</text>
<text class="s" x="330" y="190" text-anchor="middle">concat 1024</text>
<text class="s" x="440" y="190" text-anchor="middle">512</text>
<line class="gr" x1="20" y1="222" x2="460" y2="222"/>
<text class="s wa" x="20" y="242">add: 512 + 512 → 512, mixed together</text>
<text class="s ok" x="20" y="262">concat: 1024, both kept; conv learns fusion</text>
</svg>
<figcaption>At each level the decoder stacks the encoder's sharp "where" maps next to its upsampled "what" maps, doubling the channels before the convs.</figcaption>
</figure>

Without skip connections, decoder reconstructs detail from heavily compressed bottleneck — like painting detailed picture from blurry sketch. With skip connections, fine details shortcut directly from encoder. Spatial information does not need to survive bottleneck. That is why U-Net gives sharp boundaries even with limited data.

Medical imaging has two properties that fit U-Net almost perfectly:

**Data scarcity.** Expert pixel-level annotation from radiologists is expensive and slow. U-Net's skip connections provide strong inductive bias — architecture already expects encoder spatial detail to guide decoder — so model learns effective segmentation from hundreds of images, not millions.

**Boundary precision matters clinically.** Few pixels of error around tumor can change "operable" to "invaded surrounding tissue." U-Net's direct spatial transfer preserves sub-pixel precision needed for clinical decisions.

Modern variants extend idea. **U-Net++** uses nested dense skip connections to capture features at multiple semantic levels. **Attention U-Net** adds learnable gates to skips, so model can decide which spatial details pass through. **nnU-Net** (no-new-Net) auto-configures U-Net hyperparameters for any medical segmentation task — preprocessing, depth, patch size, augmentation — and often wins medical segmentation challenges without manual tuning. Core idea stays same: symmetric encoder-decoder with skip concatenation.

### DeepLab — Seeing More Without Losing Detail

U-Net strategy: lose spatial detail in encoder, then recover it in decoder with skip connections. **DeepLab** asks different question: what if spatial detail never disappears?

Standard convolutions with pooling or stride reduce spatial resolution to grow receptive field. Large receptive field gives context — is pixel part of car or building? — but pooling destroys spatial precision. Fundamental tension.

**Atrous convolutions** (dilated convolutions) solve this by inserting gaps between kernel elements. Name comes from French "à trous" — "with holes." Kernel samples spaced-out positions instead of contiguous ones:

```text
Standard 3×3 conv (receptive field = 3×3):
  X X X        9 parameters, sees 3×3 area
  X X X
  X X X
Dilated 3×3 conv, rate=2 (receptive field = 5×5):
  X . X . X    still 9 parameters, but sees 5×5 area
  . . . . .
  X . X . X
  . . . . .
  X . X . X

Dilated 3×3 conv, rate=4 (receptive field = 9×9):
  X . . . X . . . X    9 parameters, sees 9×9 area
  . . . . . . . . .
  . . . . . . . . .
  . . . . . . . . .
  X . . . X . . . X
  . . . . . . . . .
  . . . . . . . . .
  . . . . . . . . .
  X . . . X . . . X
```

Same parameter count. Same compute cost. Much larger receptive field. No resolution loss. Network sees more context without pooling. Tradeoff is memory — high-resolution feature maps stay alive throughout network — but for segmentation, where spatial precision is whole goal, tradeoff is worth it.

In warehouse, nearby forklift may cover thousands of pixels. Same forklift across room may cover hundred. Model must recognize both. **ASPP** (Atrous Spatial Pyramid Pooling) solves this by applying atrous convolutions with multiple dilation rates in parallel and concatenating results:

```text
ASPP Module (DeepLabv3):

                  ┌── Atrous Conv, rate=6  ──┐
                  ├── Atrous Conv, rate=12 ──┤
Feature map ──────┼── Atrous Conv, rate=18 ──┼──▶ Concat ──▶ 1×1 Conv ──▶ Output
                  ├── 1×1 Conv ──────────────┤
                  └── Global Avg Pool ───────┘

Each branch captures context at a different spatial scale.
The 1×1 conv captures point-level features.
Global avg pool captures image-level context.
Concatenation fuses everything.
```

**DeepLabv3+** combines ASPP with lightweight decoder and modified backbone (Xception or ResNet with atrous convolutions in later stages). Result: multi-scale context awareness plus sharp boundary recovery. It remains top choice for semantic segmentation in driving scenes and outdoor environments.

### Mask R-CNN — Detection Meets Pixel Masks

Here detection and segmentation meet. **Mask R-CNN** (He et al., 2017) takes Faster R-CNN — two-stage detector from earlier — and adds one elegant branch: for each detected region, predict binary segmentation mask along with class label and bounding box.

```text
Mask R-CNN:

Image → Backbone (ResNet + FPN) → Region Proposal Network
                                         ↓
                                   RoI Proposals
                                         ↓
                                    RoI Align
                                  ╱      │      ╲
                            Class Head  Box Head  Mask Head
                            (softmax)  (regress)  (28×28 binary
                                                   mask per class)
```

Two design choices make it work. First, **RoI Align replaces RoI Pooling**. Quantization errors that barely hurt classification destroy pixel-level masks. Bilinear interpolation preserves sub-pixel precision. Second, mask head predicts K separate binary masks — one per class — and uses mask for predicted class. This **decouples classification from segmentation**. Mask branch focuses only on pixel location. Classification head handles "what." Mask head handles "where, exactly." Each task gets features tuned for its own job.

Mask R-CNN ruled instance segmentation benchmarks for years. It is two-stage, so not fastest, but it remains go-to starting point for instance segmentation projects and foundation for many production systems.

### SAM — Segment Anything, Zero-Shot

Every architecture so far is trained for fixed class set. Cityscapes model segments roads and cars. Medical model segments tumors. Train on one domain. Deploy on same domain. **SAM** — Segment Anything Model (Meta AI, 2023) — broke that pattern.

SAM is segmentation **foundation model**. Trained on more than 1 billion masks across 11 million diverse images, it can segment objects never explicitly trained as classes. No fine-tuning. No domain-specific labels. Give image plus prompt — click, bounding box, point set — and it returns mask.

```text
SAM Architecture:

┌─────────────────────────────────────────────────────┐
│ Image Encoder (ViT-H)                               │
│ Input image → Patch embeddings → Transformer layers │
│ → Dense image embeddings                            │  ← Heavy. Runs once.
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│ Prompt Encoder                                      │
│ Points/boxes → positional encodings                 │
│ Masks → lightweight CNN                             │  ← Lightweight.
│                        ↓                            │     Runs per prompt.
│ Mask Decoder (lightweight transformer)              │
│ Cross-attention between prompt and image embeddings │
│ → Predicted masks + confidence scores               │
└─────────────────────────────────────────────────────┘
```

Architecture is intentionally split. Image encoder — huge Vision Transformer (ViT-Huge) — is expensive but runs once per image and produces reusable embeddings. Prompt encoder and mask decoder are light, so you can try many prompts interactively in real time. Click worker helmet, get helmet mask. Click torso, get full-body mask. Draw box around pallet stack, get pixel-accurate stack boundary.

This design makes SAM transformative for data annotation. Hand-drawing masks takes minutes per object. SAM can produce usable mask from one click in milliseconds. Teams can annotate segmentation datasets 10× to 50× faster. SAM masks also feed downstream pipelines — classifiers, trackers, 3D reconstruction — where SAM handles "where" and other models handle "what." **SAM 2** (2024) extends idea to video, keeping segmentation masks consistent across frames with memory mechanism. Prompt object in one frame, and SAM 2 tracks mask through full video. Move from "segment anything in image" to "segment anything in video" is natural and opens video annotation, editing, and temporal analysis at scale.

Zero-shot ability still has limits. Highly specialized domains — some medical imaging modalities, unusual industrial inspection cases — may need fine-tuning. But broad pattern is clear: segmentation foundation models work remarkably well out of box, and they are changing how field thinks about task-specific training.

### Loss Functions for Segmentation

Segmentation losses face problem classification losses do not: extreme pixel-level class imbalance. In driving scene, maybe 60% of pixels are "road," 20% "sky," and last 20% split across many classes. Model that predicts "road" everywhere gets 60% pixel accuracy and is still useless.

**Cross-entropy**, applied per pixel, is baseline. It works, but majority class dominates. You can add class weights — larger loss for rare classes — but then you must tune another hyperparameter.

```python
# Weighted cross-entropy
weights = torch.tensor([0.5, 2.0, 3.0, 5.0, ...])  # rare classes get higher weight
loss = nn.CrossEntropyLoss(weight=weights)
```

**Dice loss** directly optimizes overlap between predicted and ground-truth masks. It measures fraction of predicted and actual regions that coincide, and naturally handles class imbalance because it depends on overlap *ratio*, not raw pixel counts:

```text
Dice coefficient = 2 × |Prediction ∩ Ground Truth|
                   ─────────────────────────────────
                     |Prediction| + |Ground Truth|

Dice loss = 1 − Dice coefficient

Perfect overlap → Dice = 1.0 → Loss = 0.0
No overlap     → Dice = 0.0 → Loss = 1.0
```

Dice loss matters especially in medical imaging, where lesion or tumor may cover only 1–2% of image. Cross-entropy can let model ignore those pixels. Dice loss forces attention onto small region because denominator normalizes by region size.

In practice, most production segmentation pipelines combine both: `Loss = CE + λ × Dice`. Cross-entropy gives stable per-pixel gradients for optimization. Dice loss prevents small regions from being ignored. Together they beat either one alone reliably.

### Segmentation Evaluation

| **Metric** | **Formula** | **What It Measures** | **When to Use** |
|---|---|---|---|
| **IoU (Jaccard)** | `\|P ∩ G\| / \|P ∪ G\|` | Overlap per class | Per-class analysis |
| **mIoU** | Mean of per-class IoU | Average quality across classes | Standard for semantic segmentation (Cityscapes, ADE20K) |
| **Dice Score** | `2\|P ∩ G\| / (\|P\| + \|G\|)` | Overlap (equivalent to pixel-level F1) | Standard in medical imaging |
| **Pixel Accuracy** | Correct / Total pixels | Raw accuracy | Avoid as primary metric — misleading with imbalanced classes |

IoU and Dice are related: `Dice = 2 × IoU / (1 + IoU)`. Dice is always ≥ IoU for same prediction. For benchmarking, **mIoU** is standard on PASCAL VOC, Cityscapes, and ADE20K. In medical imaging, Dice score is standard. Know both. Know when each is expected.

### The Full Landscape

| **Task** | **Key Architectures** | **Output** | **Primary Use Cases** |
|---|---|---|---|
| Semantic | DeepLabv3+, U-Net, FCN | Class label per pixel | Driving, satellite, scene parsing |
| Instance | Mask R-CNN, Mask2Former | Per-object binary mask + class | Counting, robotics, manipulation |
| Panoptic | Mask2Former, Panoptic FPN | Stuff labels + thing instance masks | Full scene understanding |
| Promptable | SAM, SAM 2 | Binary mask for prompted region | Annotation, zero-shot, interactive |

## Recall
1. What is IoU, and why did GIoU, DIoU and CIoU appear?
2. What do anchor boxes and NMS each do in a classical detector?
3. What bottleneck did each step fix: R-CNN → Fast R-CNN → Faster R-CNN?
4. What problem does focal loss solve, and how?
5. How does DETR remove the need for NMS?
6. Why are U-Net's skip connections so important, especially in medical imaging?
7. How do atrous convolutions and ASPP help DeepLab?
8. Why do production segmentation pipelines often combine cross-entropy and Dice loss?

<details><summary>Answers</summary>

1. IoU = area of overlap / area of union, from 0 (no overlap) to 1 (perfect). If boxes do not overlap, IoU is zero, so a close miss looks the same as a total miss; GIoU, DIoU and CIoU also use distance and aspect ratio and help box regression converge faster.
2. Anchors are predefined box templates at every feature-map location, so the network predicts small offsets instead of raw coordinates. NMS keeps the most confident box and removes other boxes that overlap it above an IoU threshold (usually 0.5), so each object gets one detection.
3. R-CNN ran a CNN 2,000 times per image (47 s). Fast R-CNN ran the CNN once and used RoI Pooling on a shared feature map, but Selective Search still took about 2 s. Faster R-CNN replaced Selective Search with a Region Proposal Network (about 10 ms), giving one end-to-end network.
4. One-stage detectors see about 100,000 locations with maybe 10 objects, so easy background dominates cross-entropy. Focal loss multiplies by (1 − p)^γ, so confident easy examples get almost no weight (about 100× less with γ = 2) and training focuses on hard examples.
5. It predicts a fixed set of N outputs from learned object queries and uses Hungarian bipartite matching so each ground-truth object matches exactly one prediction. Duplicates disappear by design.
6. They concatenate encoder feature maps (exact spatial detail) with decoder maps (strong semantics), so fine detail does not have to survive the bottleneck. This gives sharp boundaries from hundreds of images, which fits scarce, boundary-critical medical data.
7. Atrous (dilated) convolutions widen the receptive field with the same parameters and no resolution loss. ASPP runs several dilation rates in parallel (plus 1×1 conv and global pooling) and concatenates them, so the model sees objects at many scales.
8. Cross-entropy gives stable per-pixel gradients, and Dice loss depends on overlap ratio, so small regions (like a 1–2% tumor) are not ignored. Together they beat either one alone.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [038 — Loss functions, callbacks, transforms, data pipelines](../topics/038-loss-functions-callbacks-transforms-data-pipelines.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
