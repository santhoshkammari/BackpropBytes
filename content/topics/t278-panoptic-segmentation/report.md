# 278 — Panoptic segmentation

**Part:** 07 Computer Vision
**Section:** Segmentation
**Status:** studying

## The task in one line

Panoptic segmentation gives every pixel one semantic class and, for countable objects, one instance id:
pixel `i` maps to `(l_i, z_i)` with `l_i` a class and `z_i` an instance id (Kirillov et al., *Panoptic Segmentation*, CVPR 2019).
It unifies semantic segmentation ("what is this pixel?") and instance segmentation ("which object is this pixel?") into one
non-overlapping scene map.

The class set splits into **things** (countable objects: person, car, cup) and **stuff** (amorphous regions: road, sky, grass).
For a stuff class the instance id is ignored: all road pixels are one segment. For a thing class, pixels with the same
`(class, id)` pair are one object and every object gets its own pair. Ambiguous or out-of-taxonomy pixels may be left `void`.

It matters because the two older tasks were drifting apart: semantic models were fully convolutional, instance models were
proposal-based, and their outputs could disagree. Panoptic asks for one coherent answer, which is what a robot or a driving
stack actually consumes.

## The output format

A panoptic prediction is a dense label image plus a segment table. Every pixel has exactly one segment id, so segments cannot
overlap by construction. COCO stores it as an RGB PNG (ids encoded in the three channels) and a JSON `segments_info` list with
`id`, `category_id` and `iscrowd` for each segment (panopticapi).

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A panoptic PNG holding segment ids 1, 2 and 3, a JSON table mapping id 1 and 2 to car and id 3 to road, and the resulting per-pixel pairs: car instance 1, car instance 2, and one road segment.">
<defs><marker id="p278d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">COCO panoptic: ids in a PNG, meaning in a JSON</text>
<text class="s m" x="80" y="46" text-anchor="middle">PNG ids</text>
<text class="s m" x="250" y="46" text-anchor="middle">segments_info</text>
<text class="s m" x="415" y="46" text-anchor="middle">what a pixel means</text>
<rect class="bxa" x="20" y="56" width="40" height="40"/><text class="s mono" x="40" y="81" text-anchor="middle">1</text>
<rect class="bxa" x="60" y="56" width="40" height="40"/><text class="s mono" x="80" y="81" text-anchor="middle">1</text>
<rect class="bx" x="100" y="56" width="40" height="40"/><text class="s mono" x="120" y="81" text-anchor="middle">3</text>
<rect class="bxo" x="20" y="96" width="40" height="40"/><text class="s mono" x="40" y="121" text-anchor="middle">2</text>
<rect class="bxo" x="60" y="96" width="40" height="40"/><text class="s mono" x="80" y="121" text-anchor="middle">2</text>
<rect class="bx" x="100" y="96" width="40" height="40"/><text class="s mono" x="120" y="121" text-anchor="middle">3</text>
<rect class="bxo" x="20" y="136" width="40" height="40"/><text class="s mono" x="40" y="161" text-anchor="middle">2</text>
<rect class="bxo" x="60" y="136" width="40" height="40"/><text class="s mono" x="80" y="161" text-anchor="middle">2</text>
<rect class="bx" x="100" y="136" width="40" height="40"/><text class="s mono" x="120" y="161" text-anchor="middle">3</text>
<path class="ln" d="M144,116 H166" marker-end="url(#p278d1)"/>
<rect class="bx" x="170" y="56" width="160" height="26"/><text class="s mono" x="178" y="74">id  class  crowd</text>
<rect class="bx" x="170" y="82" width="160" height="26"/><text class="s mono" x="178" y="100">1   car    0</text>
<rect class="bx" x="170" y="108" width="160" height="26"/><text class="s mono" x="178" y="126">2   car    0</text>
<rect class="bx" x="170" y="134" width="160" height="26"/><text class="s mono" x="178" y="152">3   road   0</text>
<path class="ln" d="M334,116 H356" marker-end="url(#p278d1)"/>
<rect class="bxa" x="360" y="56" width="100" height="26"/><text class="s" x="410" y="74" text-anchor="middle">(car, 1)</text>
<rect class="bxo" x="360" y="90" width="100" height="26"/><text class="s" x="410" y="108" text-anchor="middle">(car, 2)</text>
<rect class="bx" x="360" y="124" width="100" height="26"/><text class="s" x="410" y="142" text-anchor="middle">(road, ·)</text>
<text class="s m" x="20" y="202">Same class, different id = two objects. Stuff keeps one id.</text>
</svg>
<figcaption>The PNG carries segment ids; the JSON says what each id means. Instance id is just the segment id for thing classes.</figcaption>
</figure>

Two properties of this format matter later:

- **No overlaps.** A pixel belongs to one segment, unlike instance segmentation where masks may overlap. This is what makes the
  panoptic metric's matching unique (below).
- **No confidence scores required.** Instance segmentation's AP needs a score per mask; panoptic does not. That makes the task
  symmetric between a human annotator and a machine, which is why the original paper could measure human consistency with PQ.

## Panoptic quality (PQ)

PQ is computed per class and then averaged over classes. For one class:

1. **Match** each predicted segment to a ground-truth segment of the same class if their IoU is strictly greater than 0.5.
2. Matched pairs are true positives (TP); unmatched predictions are false positives (FP); unmatched ground truth are false
   negatives (FN).
3. `PQ = Σ IoU(TP) / (|TP| + ½|FP| + ½|FN|)`.

The 0.5 threshold plus non-overlap gives a unique matching: a ground-truth segment cannot have two predictions each with
IoU > 0.5, because the two predictions are disjoint (Theorem 1 in the paper). So no Hungarian matching is needed.

PQ decomposes into two readable terms:

`PQ = SQ × RQ`, where `SQ = Σ IoU(TP) / |TP|` (average IoU of matches) and
`RQ = |TP| / (|TP| + ½|FP| + ½|FN|)` (the F1 score of segment detection).

A one-class worked example: two ground-truth cars, two predicted cars, one match at IoU 0.75.
Then TP = 1, FP = 1, FN = 1, so PQ = 0.75 / (1 + 0.5 + 0.5) = 0.375, SQ = 0.75, RQ = 0.5.

### What PQ rewards and hides

- **Every segment counts the same, whatever its area.** A tiny traffic sign and a whole building contribute equally.
- **It is per-class, then averaged**, so common classes do not drown rare ones. The flip side: classes with few segments
  add noise, and a method that ignores a rare class loses a full class share.
- **Matching is all-or-nothing at IoU 0.5.** A nearly perfect mask at 0.49 scores zero for that segment.
- **SQ and RQ are not independent**, because SQ is measured only on matched segments.
- **No confidence scores**, so you cannot trade precision for recall by thresholding, as you can with AP.

### Void, crowd and absent classes

The reference implementation (panopticapi `evaluation.py`) shows the details the paper describes:

- Void pixels are removed from the union when computing IoU.
- Crowd ground-truth segments are skipped during matching.
- An unmatched predicted segment is ignored (not counted FP) if more than half of it falls on void or on a crowd region
  of its own class.
- Categories with no ground truth and no prediction are skipped in the mean. A category that was predicted but does not
  exist in the ground truth still enters the mean with PQ 0, so hallucinating a class hurts.

## Datasets

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Stacked bars of thing and stuff class counts. COCO has 80 things and 53 stuff, 133 total. Cityscapes has 8 and 11, 19 total. ADE20K has 100 and 50, 150 total. Mapillary Vistas has 37 and 28, 65 total.">
<text class="h" x="20" y="22">Class counts: things vs stuff</text>
<text class="s" x="100" y="46" text-anchor="end">COCO</text>
<rect class="bxa" x="110" y="32" width="160" height="22"/>
<rect class="bx" x="270" y="32" width="106" height="22"/>
<text class="s mono" x="190" y="48" text-anchor="middle">80</text>
<text class="s mono" x="323" y="48" text-anchor="middle">53</text>
<text class="s mono m" x="382" y="48">= 133</text>
<text class="s" x="100" y="86" text-anchor="end">Cityscapes</text>
<rect class="bxa" x="110" y="72" width="16" height="22"/>
<rect class="bx" x="126" y="72" width="22" height="22"/>
<text class="s mono m" x="156" y="88">8 + 11 = 19</text>
<text class="s" x="100" y="126" text-anchor="end">ADE20K</text>
<rect class="bxa" x="110" y="112" width="200" height="22"/>
<rect class="bx" x="310" y="112" width="100" height="22"/>
<text class="s mono" x="210" y="128" text-anchor="middle">100</text>
<text class="s mono" x="360" y="128" text-anchor="middle">50</text>
<text class="s mono m" x="416" y="128">= 150</text>
<text class="s" x="100" y="166" text-anchor="end">Vistas</text>
<rect class="bxa" x="110" y="152" width="74" height="22"/>
<rect class="bx" x="184" y="152" width="56" height="22"/>
<text class="s mono" x="147" y="168" text-anchor="middle">37</text>
<text class="s mono" x="212" y="168" text-anchor="middle">28</text>
<text class="s mono m" x="246" y="168">= 65</text>
<rect class="bxa" x="20" y="196" width="18" height="18"/><text class="s" x="44" y="210">thing classes</text>
<rect class="bx" x="150" y="196" width="18" height="18"/><text class="s" x="174" y="210">stuff classes</text>
</svg>
<figcaption>Bars are drawn to the same scale. COCO and ADE20K are dominated by things; Cityscapes is mostly stuff.</figcaption>
</figure>

| Dataset | Size | Classes | Things | Stuff |
|---|---|---|---|---|
| COCO panoptic | COCO 2017 images | 133 | 80 | 53 |
| Cityscapes | 5,000 fine images (2,975 train / 500 val / 1,525 test) | 19 | 8 | 11 |
| ADE20K | over 25k images | 150 | 100 | 50 |
| Mapillary Vistas | 25k images | 65 | 37 | 28 |

ADE20K's 100/50 split is the closed vocabulary used for the 2017 Places Challenge and the panoptic benchmark; the
dataset's full label set has 150 classes.

- **COCO panoptic** was released for the 2018 challenge, with panoptic annotations over COCO 2017 and the 133-category
  vocabulary in `panoptic_coco_categories.json` (80 thing, 53 stuff). It is the main benchmark for general scenes.
- **Cityscapes** is ego-centric driving: 19 evaluated classes, 8 with instance annotations, dense pixels over about 97% of
  each image. Panoptic was added as a benchmark task in 2019.
- **ADE20K** is indoor/outdoor scenes with an open vocabulary; the 2017 Places Challenge used a closed set of 100 thing and
  50 stuff classes covering 89% of pixels.
- **Mapillary Vistas** is street-level imagery in many resolutions with 28 stuff and 37 thing classes.

Other benchmarks extend the task: KITTI panoptic (introduced with EfficientPS), Panoptic nuScenes for LiDAR
(Fong et al., 2021), Waymo panoramic video panoptic, Cityscapes-VPS and VIPER for video.

## Methods

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Timeline of panoptic segmentation: 2018 the task and PQ metric plus COCO panoptic; 2019 Panoptic FPN and UPSNet; 2020 Panoptic-DeepLab, EfficientPS and video panoptic; 2021 MaskFormer, Panoptic SegFormer and Panoptic nuScenes; 2022 Mask2Former and kMaX-DeepLab; 2023 ODISE and FC-CLIP for open vocabulary.">
<defs><marker id="p278e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Lineage: fusing heads → mask classification</text>
<path class="gr" d="M86,42 V320" marker-end="url(#p278e1)"/>
<circle class="fa" cx="86" cy="58" r="4"/>
<text class="s mono m" x="74" y="63" text-anchor="end">2018</text>
<rect class="bxa" x="100" y="42" width="360" height="32" rx="5"/><text class="s" x="112" y="63">task defined + PQ metric; COCO panoptic</text>
<circle class="fa" cx="86" cy="102" r="4"/>
<text class="s mono m" x="74" y="107" text-anchor="end">2019</text>
<rect class="bx" x="100" y="86" width="360" height="32" rx="5"/><text class="s" x="112" y="107">Panoptic FPN, UPSNet: shared backbone + fusion</text>
<circle class="fa" cx="86" cy="146" r="4"/>
<text class="s mono m" x="74" y="151" text-anchor="end">2020</text>
<rect class="bx" x="100" y="130" width="360" height="32" rx="5"/><text class="s" x="112" y="151">Panoptic-DeepLab (bottom-up), EfficientPS, VPS</text>
<circle class="fa" cx="86" cy="190" r="4"/>
<text class="s mono m" x="74" y="195" text-anchor="end">2021</text>
<rect class="bx" x="100" y="174" width="360" height="32" rx="5"/><text class="s" x="112" y="195">MaskFormer, Panoptic SegFormer, Panoptic nuScenes</text>
<circle class="fa" cx="86" cy="234" r="4"/>
<text class="s mono m" x="74" y="239" text-anchor="end">2022</text>
<rect class="bxo" x="100" y="218" width="360" height="32" rx="5"/><text class="s" x="112" y="239">Mask2Former, kMaX-DeepLab: queries everywhere</text>
<circle class="fa" cx="86" cy="278" r="4"/>
<text class="s mono m" x="74" y="283" text-anchor="end">2023</text>
<rect class="bx" x="100" y="262" width="360" height="32" rx="5"/><text class="s" x="112" y="283">ODISE, FC-CLIP: open vocabulary</text>
<circle class="fa" cx="86" cy="322" r="4"/>
<text class="s mono m" x="74" y="327" text-anchor="end">2025+</text>
<rect class="bx" x="100" y="306" width="360" height="32" rx="5"/><text class="s" x="112" y="327">video, LiDAR, 3D, open-world panoptic</text>
</svg>
<figcaption>The field moved from stitching two heads together to one mask-classification model that outputs things and stuff the same way.</figcaption>
</figure>

### Top-down: segment objects, then fuse

The first strong methods kept the two-task split inside one network.

- **Panoptic FPN** (Kirillov et al., 2019) adds a semantic segmentation branch to Mask R-CNN on a shared FPN. It is a
  deliberately simple, strong baseline for both tasks.
- **UPSNet** (Xiong et al., 2019) uses a deformable-convolution semantic head and a Mask R-CNN instance head, then a
  parameter-free *panoptic head* that treats the problem as pixel-wise classification over semantic classes, instances and
  an extra "unknown" class. The unknown class absorbs conflicts, and the whole thing trains end to end.
- **EfficientPS** (Mohan and Valada, 2021) shares a backbone and fuses multi-scale features, with a semantic head, a Mask
  R-CNN variant and a panoptic fusion module; it also introduced the KITTI panoptic dataset.

The fusion step is where these methods differ. A common rule, already in the original paper's baseline, is that a pixel
claimed by both a thing and stuff goes to the thing; leftover pixels get the semantic label. Low-area stuff segments are
often dropped, and ties between two instance masks need a rule too.

### Bottom-up: cluster pixels

- **Panoptic-DeepLab** (Cheng et al., 2020) predicts semantic labels and a class-agnostic instance center heatmap plus
  center offsets, then groups pixels by their predicted centers. One forward pass, no proposals, and a MobileNetV3 version
  runs at 15.8 FPS on a 1025×2049 Cityscapes image. It reached 65.5 PQ on Cityscapes test and showed bottom-up could match
  top-down methods.

### Mask classification: N masks and N labels

The current dominant family drops the thing/stuff split at the architecture level. A model outputs N binary masks and N
class probabilities; each mask gets its best class, and any class can be a thing or stuff.

- **MaskFormer** (Cheng et al., 2021) showed the same mask-classification model, loss and training loop handle semantic,
  instance and panoptic tasks, with 52.7 PQ on COCO.
- **Mask2Former** (Cheng et al., 2022) adds masked attention (cross-attention restricted to each predicted mask region)
  and multi-scale high-resolution features, reaching 57.8 PQ on COCO, 50.1 AP and 57.7 mIoU on ADE20K with one architecture.
- **kMaX-DeepLab** (Yu et al., 2022) reformulates cross-attention as k-means clustering between pixels and queries,
  reaching 58.0 PQ on COCO val, 68.4 PQ on Cityscapes val and 50.9 PQ on ADE20K.
- **Panoptic SegFormer** (Li et al., 2022) builds on deformable DETR with deep supervision, a query-decoupling strategy for
  things and stuff, and better conflict post-processing: 56.2 PQ on COCO test-dev.

### Open vocabulary

Closed-set panoptic models cannot name a class they never saw. Open-vocabulary panoptic uses a vision-language space:

- **ODISE** (Xu et al., 2023) uses frozen text-to-image diffusion features plus CLIP for classification and reports
  23.4 PQ on ADE20K after training on COCO only.
- **FC-CLIP** (Yu et al., 2023) uses a single frozen convolutional CLIP backbone for both mask generation and
  classification: 26.8 PQ on ADE20K zero-shot, 44.0 PQ on Cityscapes and 18.2 PQ on Mapillary Vistas.

### Video, LiDAR and 3D

- **Video panoptic segmentation** (Kim et al., 2020) adds temporal association: every object keeps its id across frames.
  It introduced the VPQ metric and the Cityscapes-VPS and VIPER datasets.
- **Panoptic nuScenes** (Fong et al., 2021) extends nuScenes with point-wise panoptic labels and tracking, and proposes
  the instance-centric PAT metric.
- **EfficientLPS** (Sirohi et al., 2021) does panoptic segmentation directly on LiDAR point clouds.
- 4D panoptic segmentation extends the idea to point-cloud sequences with temporal tracks.

### Medical and other domains

Panoptic methods show up wherever both organs/tissue (stuff) and lesions/nuclei (things) matter: nuclei segmentation with
HoVer-Net, mammogram lesion segmentation with diffusion features, and joint semantic/instance models such as Co-Seg++.
A practical obstacle is annotation cost: dense class labels are cheap compared with instance ids for thousands of
touching cells.

## Metric variants

- `PQ_th` / `PQ_st`: PQ averaged over thing or stuff classes only.
- `VPQ`: video panoptic quality, matching over time with id consistency.
- `DVPQ`: depth-aware video panoptic quality.
- `STQ`: segmenting and tracking quality for video.
- `PAT`: instance-centric panoptic tracking accuracy (nuScenes).
- `APQ` / `APC`: amodal panoptic quality and amodal parsing coverage.
- `PartPQ`: part-aware panoptic quality (things, stuff and their parts).
- `uPQ` / `pECE`: uncertainty-aware PQ and panoptic expected calibration error.

## Practical notes and failure modes

- **Stuff splitting is punished twice.** If one road region is predicted as two segments, only one can match; the other is
  FP and the split-off part of ground truth is FN.
- **Merged instances are punished once.** One predicted mask over two cars matches one and leaves the other FN.
- **Small objects dominate RQ losses.** The original human study found RQ drops sharply for small objects while SQ stays
  reasonable.
- **Class absence matters.** In COCO evaluation, absent classes are skipped, but a hallucinated class is scored 0, so a
  model that invents segments on empty images scores worse than one that stays quiet.
- **Crowds and void are ignored**, so scores are not directly comparable across datasets with different ignore policies.
- **PQ is not AP.** No confidence scores, no ranking, no threshold sweep; a single hard threshold at IoU 0.5.
- **Numbers are not comparable across datasets.** Different class sets, annotation quality and ignore rules make
  cross-dataset PQ comparisons misleading; compare on the same benchmark and split.

## Recall

1. What is the difference between a thing and a stuff segment in the panoptic format?
2. Why is PQ matching unique without a Hungarian algorithm?
3. A class has TP = 2 with IoUs 0.8 and 0.6, FP = 1, FN = 2. Compute PQ, SQ and RQ.
4. Why can a panoptic model not simply be evaluated with instance AP?

<details><summary>Answers</summary>

1. A thing segment is one object instance, identified by `(class, instance id)`; a stuff segment is one region per class, and its instance id is ignored.
2. Predicted segments cannot overlap, so two predictions cannot both have IoU > 0.5 with one ground-truth segment (their intersections with it would sum to more than its area).
3. `SQ = (0.8 + 0.6) / 2 = 0.7`; `RQ = 2 / (2 + 0.5 + 1) = 2/3.5 ≈ 0.571`; `PQ = 1.4 / 3.5 = 0.4` (also `SQ × RQ`).
4. AP needs a confidence score per mask and only covers thing classes; panoptic output has no scores and must also score stuff.

</details>

## Sources

- Kirillov, He, Girshick, Rother, Dollár, *Panoptic Segmentation*, CVPR 2019: https://arxiv.org/abs/1801.00868
- Kirillov, Girshick, He, Dollár, *Panoptic Feature Pyramid Networks*, CVPR 2019: https://arxiv.org/abs/1901.02446
- Xiong et al., *UPSNet: A Unified Panoptic Segmentation Network*, CVPR 2019: https://arxiv.org/abs/1901.03784
- Cheng et al., *Panoptic-DeepLab*, CVPR 2020: https://arxiv.org/abs/1911.10194
- Mohan, Valada, *EfficientPS: Efficient Panoptic Segmentation*, IJCV 2021: https://arxiv.org/abs/2004.02307
- Cheng, Schwing, Kirillov, *Per-Pixel Classification is Not All You Need for Semantic Segmentation* (MaskFormer), NeurIPS 2021: https://arxiv.org/abs/2107.06278
- Cheng et al., *Masked-attention Mask Transformer for Universal Image Segmentation* (Mask2Former), CVPR 2022: https://arxiv.org/abs/2112.01527
- Yu et al., *kMaX-DeepLab: k-means Mask Transformer*, ECCV 2022: https://arxiv.org/abs/2207.04044
- Li et al., *Panoptic SegFormer*, CVPR 2022: https://arxiv.org/abs/2109.03814
- Xu et al., *Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models* (ODISE), CVPR 2023: https://arxiv.org/abs/2303.04803
- Yu et al., *Convolutions Die Hard: Open-Vocabulary Segmentation with Single Frozen Convolutional CLIP* (FC-CLIP), NeurIPS 2023: https://arxiv.org/abs/2308.02487
- Kim et al., *Video Panoptic Segmentation*, CVPR 2020: https://arxiv.org/abs/2006.11339
- Fong et al., *Panoptic nuScenes*, 2021: https://arxiv.org/abs/2109.03805
- Sirohi et al., *EfficientLPS: Efficient LiDAR Panoptic Segmentation*, IEEE T-RO 2021: https://arxiv.org/abs/2102.08009
- Elharrouss et al., *Panoptic Segmentation: A Review*, 2021: https://arxiv.org/abs/2111.10250
- Mohan, Valada, *Amodal Panoptic Segmentation*, 2022: https://arxiv.org/abs/2202.11542
- de Geus et al., *Part-aware Panoptic Segmentation*, CVPR 2021: https://arxiv.org/abs/2106.06351
- Graber et al., *Panoptic Segmentation Forecasting*, CVPR 2021: https://arxiv.org/abs/2104.03962
- COCO panoptic categories (80 things, 53 stuff): https://github.com/cocodataset/panopticapi/blob/master/panoptic_coco_categories.json
- panopticapi (format, converters, PQ evaluation): https://github.com/cocodataset/panopticapi
- Cityscapes dataset overview and benchmarks: https://www.cityscapes-dataset.com/dataset-overview/
