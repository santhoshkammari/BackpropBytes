# 275 — Segmentation

**Part:** 07 Computer Vision > Segmentation
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers and dataset documentation read directly (FCN, U-Net, DeepLab, Mask R-CNN, Panoptic, Mask2Former, SAM, SAM 2, V-Net, Tversky, focal loss, Boundary IoU), cross-checked against benchmark leaderboards and dataset sites.

## The one-line version

Segmentation is dense prediction: instead of one label per image or a handful of boxes, the model returns an answer for every pixel (or voxel) — a class, an instance id, or a foreground fraction. It is what turns "there is a tumor somewhere in this scan" into "these voxels are tumor", and "there is a car" into "these pixels are road, these are sidewalk, this is the car".

## Why segmentation: the questions boxes cannot answer

Classification compresses the whole image into one vector and one label. Detection keeps a set of boxes. Both are set-level answers, and a box is a blunt object: it includes background, it cannot separate two overlapping instances, and it says nothing about shape, area, or which side of a boundary a pixel lies on.

Most decisions that matter downstream are per-pixel:

- A driver needs the drivable surface, not a box labelled "road". Cityscapes was built for exactly this: semantic understanding of urban street scenes (https://www.cityscapes-dataset.com/dataset-overview).
- A clinician needs tumor extent to measure volume and plan treatment; BraTS has been scoring brain-tumor segmentation on MRI since 2012 (https://www.med.upenn.edu/cbica/brats/).
- An editor needs the outline of the object, and for hair or fur a fractional alpha, not a binary mask (Deep Image Matting: https://arxiv.org/abs/1703.03872).
- A document pipeline needs to know which pixels are text, table or figure before it can read them (the documents thread continues in topic 274).
- A robot needs the pixels it may grasp and the floor it may drive on.

There is also a structural reason. Convolutional features are already a spatial grid; classification throws that grid away with global pooling. Segmentation keeps it and asks a question at every location. That is why FCN described itself as "pixels to pixels" (https://arxiv.org/abs/1411.4038), and why the same shape of network serves depth, optical flow, surface normals, saliency, matting and panoptic segmentation: they are all dense fields over the same H×W lattice, differing only in channel count and loss.

## What the model actually outputs

The raw output is a tensor `C×H×W` of logits (one channel per class), or `K×H×W` masks for K instances. From there:

| Output | Shape | Each pixel holds | Used for |
|---|---|---|---|
| Label map | H×W int | class id | semantic segmentation |
| Probability map | C×H×W float | per-class score after softmax | training, confidence |
| Instance masks | K×H×W bool | which object | instance segmentation |
| Panoptic map | H×W (class, id) | class + instance id; stuff id ignored | panoptic segmentation |
| Alpha matte | H×W float | foreground fraction 0..1 | matting, editing |

Storage matters in practice. COCO stores instance masks as polygons when `iscrowd=0` and as run-length encoding (RLE) when `iscrowd=1` (https://cocodataset.org/#format-data); many pipelines use PNG label maps or packed bitmasks instead. A 1024×1024 binary mask is 1 MB raw, 128 KB bit-packed, and usually a few KB as RLE.

## The task family

- **Semantic segmentation** — one class per pixel, no instances: every car shares the label "car" (FCN; PASCAL VOC2012: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/).
- **Instance segmentation** — detect each object and return its own mask: car #1, car #2. Mask R-CNN adds a mask branch and RoIAlign to Faster R-CNN, runs at 5 fps, and reports 35.7 mask AP on COCO (https://arxiv.org/abs/1703.06870).
- **Panoptic segmentation** — the union: every pixel gets a class, every *thing* also gets a unique id, and *stuff* is merged. Kirillov et al. define it as unifying semantic and instance segmentation, and introduce PQ to score both (https://arxiv.org/abs/1801.00868).
- **Stuff vs things** — things are countable objects (person, car); stuff is amorphous region (sky, road, grass). COCO panoptic has 80 thing and 53 stuff classes, 133 in total (COCO panoptic challenge: http://presentations.cocodataset.org/ECCV18/COCO18-Panoptic-Overview.pdf).
- **Variants that change the query, not the idea** — interactive (click or box), referring (language), few-shot (support image), video (mask in frame 1, propagate), 3D (voxels or points), matting (soft alpha), part segmentation.

## Why it is hard

1. **The output is structured.** Pixels are not independent. A few stray errors inside a mask barely matter; a boundary shifted by two pixels can halve IoU. Plain per-pixel cross-entropy treats both the same.
2. **Class imbalance.** A small lesion can be under 1% of voxels, so a model that predicts all background still scores high pixel accuracy. V-Net introduced the Dice loss precisely because the anatomy of interest occupies only a small region and training gets trapped predicting background (https://arxiv.org/html/1606.04797v1).
3. **Boundaries carry the information.** For thin structures (vessels, poles, wires, text) most of the object is boundary. Boundary IoU exists because mask IoU under-weights boundary errors (https://arxiv.org/abs/2103.16562).
4. **Ambiguity.** Is a door part of a building? Is a crowd one instance or twenty? Stuff/thing boundaries are conventions, and annotators disagree.
5. **Annotation cost.** Pixel labels are slow: full-image annotation can take up to 90 minutes per image (Block Annotation: https://openaccess.thecvf.com/content_ICCV_2019/papers/Lin_Block_Annotation_Better_Image_Annotation_With_Sub-Image_Decomposition_ICCV_2019_paper.pdf), and Cityscapes reports more than 1.5 hours per fine annotated image.
6. **Domain shift and resolution.** Scanners, cameras, weather and magnification change the statistics; high-resolution masks stress memory.

## The supervision spectrum

Full masks are the gold standard and the most expensive. Each step down buys scale at the cost of noise:

| Signal | Cost | Method family |
|---|---|---|
| full pixel mask | highest | supervised segmentation |
| bounding box | medium | box-supervised / weakly supervised |
| scribble or points | low | scribble and point supervision |
| image-level label | lowest | CAM and seed-expand (https://arxiv.org/abs/1512.04150) |
| support example | few | few-shot (OSLSM: https://arxiv.org/abs/1709.03410) |
| click or box prompt | at test time | interactive (GrabCut: https://www.microsoft.com/en-us/research/wp-content/uploads/2004/08/siggraph04-grabcut.pdf; SAM: https://arxiv.org/abs/2304.02643) |

CAM showed that global average pooling already gives localization from image-level labels alone: 37.1% top-5 localization error on ILSVRC 2014, close to the 34.2% of a fully supervised CNN (https://arxiv.org/abs/1512.04150). Self-supervised pretraining sits underneath the whole table: better features make every row cheaper.

## How it is learned (short version)

- **FCN (2015)** turned a classifier into a segmenter: replace fully connected layers with convolutions, upsample the coarse output, and add skips from fine layers (https://arxiv.org/abs/1411.4038). It reached 62.2 mIoU on VOC2012, a 20% relative improvement, at about a third of a second per image.
- **U-Net (2015)** made the encoder–decoder symmetric with concatenative skip connections and became the default medical architecture; it won the ISBI cell-tracking challenge by a large margin and segments a 512×512 image in under a second on a GPU (https://arxiv.org/abs/1505.04597).
- **DeepLab (2015–2018)** kept resolution with atrous (dilated) convolutions, added ASPP for multi-scale context, used a CRF for boundaries in v1/v2, and added a decoder in v3+ (https://arxiv.org/abs/1802.02611).
- **Mask R-CNN (2017)** added a per-instance mask branch plus RoIAlign to Faster R-CNN (https://arxiv.org/abs/1703.06870).
- **Mask classification** unified the tasks: predict a set of masks and a class per mask. Mask2Former does it with masked attention and reports 57.8 PQ on COCO panoptic, 50.1 AP on COCO instance and 57.7 mIoU on ADE20K (https://arxiv.org/abs/2112.01527).
- **Promptable foundation models**: SAM was trained on 1.1B masks over 11M images and transfers zero-shot (https://arxiv.org/abs/2304.02643); SAM 2 adds memory attention for video, with SA-V holding 50.9K videos, 642.6K masklets and 35.5M masks, 53× more masks than any prior video segmentation dataset (https://arxiv.org/abs/2408.00714); SAM 3 adds concept prompts (https://ai.meta.com/blog/segment-anything-model-3).

Losses follow the same logic. Per-pixel cross-entropy is the default. Dice = 2TP/(2TP+FP+FN) directly optimizes overlap (https://arxiv.org/abs/1606.04797). Tversky generalizes Dice with weights α on FN and β on FP, so you can trade recall against precision (https://arxiv.org/abs/1706.05721). Focal loss multiplies cross-entropy by (1−p_t)^γ so easy pixels contribute little (https://arxiv.org/abs/1708.02002). Lovász-Softmax optimizes a smooth surrogate of IoU directly (https://arxiv.org/abs/1705.08790), and boundary losses concentrate capacity on the contour.

## How it is measured

- **Pixel accuracy** = correct pixels / all pixels. Misleading under imbalance: 95% background gives 95% accuracy to a model that predicts nothing.
- **mIoU** = mean over classes of |pred ∩ gt| / |pred ∪ gt|. It is the standard for semantic segmentation (VOC2012, Cityscapes, ADE20K) because averaging per class makes a rare class count as much as road.
- **Dice / F1** = 2TP/(2TP+FP+FN), the medical default, monotone with IoU.
- **Mask AP** for instance segmentation: IoU-thresholded matches averaged over thresholds and classes (COCO).
- **PQ** = SQ × RQ for panoptic. SQ is the mean IoU of matched segments; RQ is TP / (TP + ½FP + ½FN); a match requires IoU > 0.5 (https://arxiv.org/abs/1801.00868).
- **Boundary IoU**, **Hausdorff distance** (often its 95th percentile) and **average symmetric surface distance** for boundary and surface accuracy in medical masks.

The metric is a design decision: pixel accuracy rewards big objects, mIoU rewards rare classes, Dice is sensitive to small foregrounds, and PQ punishes both missed instances and merged ones.

## Data and benchmarks

| Dataset | Domain | Size | Classes |
|---|---|---|---|
| PASCAL VOC2012 | natural images | 9,993 segmentation images | 20 + background |
| COCO panoptic | natural images | 118k train / 5k val | 133 = 80 things + 53 stuff |
| Cityscapes | driving | 5,000 fine + 20,000 coarse | 30 (19 evaluated: 8 things + 11 stuff) |
| ADE20K | indoor/outdoor scenes | 25,574 train / 2,000 val (site); 20,210 train in the 2017 paper | 150 |
| BraTS | brain MRI | yearly challenge volumes | tumor sub-regions |
| Medical Segmentation Decathlon | 10 medical tasks | multi-modal 3D | task-specific |
| DAVIS | video | short clips with per-frame masks | object instances |
| SA-V | video | 50.9K videos, 35.5M masks | masklets |
| ScanNet | 3D indoor | 2.5M views, 1500+ scans | instance-level semantics |

Sources: VOC (http://host.robots.ox.ac.uk/pascal/VOC/voc2012/), COCO panoptic slides (http://presentations.cocodataset.org/ECCV18/COCO18-Panoptic-Overview.pdf), Cityscapes (https://www.cityscapes-dataset.com/dataset-overview/), ADE20K (https://groups.csail.mit.edu/vision/datasets/ADE20K/), BraTS (https://www.med.upenn.edu/cbica/brats/), MSD (http://medicaldecathlon.com/), DAVIS (https://davischallenge.org/), SAM 2 for SA-V (https://arxiv.org/abs/2408.00714), ScanNet (http://www.scan-net.org/).

## Applications

- **Medical imaging** is the deepest application: organ and tumor segmentation on CT/MRI, radiotherapy target volumes, volumetry, and surgical planning. BraTS standardizes brain-tumor sub-regions (https://www.med.upenn.edu/cbica/brats/); the Medical Segmentation Decathlon packages ten heterogeneous 3D tasks to test generalization (http://medicaldecathlon.com/); and nnU-Net showed that a well-configured standard pipeline still beats bespoke methods across datasets (Nature Methods, 2021).
- **Driving** needs drivable area, lane boundaries, pedestrians and obstacles per pixel, with Cityscapes as the reference benchmark (https://www.cityscapes-dataset.com/dataset-overview).
- **Video and editing**: video object segmentation propagates a first-frame mask through a clip; DAVIS defines the semi-supervised (mask given) and unsupervised settings (https://davischallenge.org/). Matting adds soft alpha for compositing (https://arxiv.org/abs/1703.03872).
- **3D scenes**: ScanNet annotates instance-level semantics on reconstructed RGB-D indoor scans, feeding voxel and point-based segmentation (http://www.scan-net.org/).
- **Documents and OCR**: layout segmentation (text, table, figure) precedes recognition; the thread continues in topic 274.
- **Anywhere a quantity is needed**: crop area, defect area, organ volume. Segmentation is the measurement layer.

## A short history

Classical segmentation (1970s–2000s) was built from low-level cues: thresholding that maximizes between-class variance (Otsu, 1979), region growing and watershed flooding on gradients (Beucher & Meyer), mode seeking on color–space density (mean shift: Comaniciu & Meer, TPAMI 2002), graph partitioning by a global normalized-cut criterion (Shi & Malik, TPAMI 2000), energy minimization by graph cuts (Boykov & Jolly, ICCV 2001; GrabCut, SIGGRAPH 2004), evolving curves (active contours: Kass et al., 1988), and superpixels as compact atomic regions (SLIC: Achanta et al., TPAMI 2012). These methods rely on appearance and need a human to define what a region means.

Deep segmentation started in 2015 with FCN, which made the network itself produce the label map, and U-Net, which made the encoder–decoder with skips the standard. DeepLab kept resolution with dilation and multi-scale context. Mask R-CNN turned the dense output into per-instance masks. Panoptic segmentation (2018–19) merged the two. Transformers (SETR, SegFormer, Mask2Former) replaced convolutions or the whole mask head. From 2023, SAM and its successors moved the field from fixed label sets toward promptable, open-world masks.

## What is still open

- **Annotation** is still the bottleneck: interactive and foundation models cut cost, but someone must verify the masks.
- **Evaluation**: IoU is insensitive to boundary quality, PQ mixes things and stuff into one number, and benchmark numbers saturate.
- **Ambiguity and label noise**: taxonomies differ between datasets, and annotators disagree on boundaries and instance counts.
- **Long tail and domain shift**: rare classes and new scanners/cameras remain hard.
- **3D, video and efficiency**: memory grows with volume and time; real-time on-device segmentation is still a constraint.
- **Foundation models**: how to adapt SAM to a domain without forgetting, and how to compare promptable models fairly, are open questions.

## Where to go next

This page is the overview. The rest of the section goes deeper: 276 semantic segmentation, 277 instance segmentation, 278 panoptic segmentation, 279 the dense-prediction lineage (FCN → U-Net → DeepLab → universal), 280 the promptable foundation lineage (SAM), 281 losses and metrics, 282 medical imaging.

## Sources

- FCN: https://arxiv.org/abs/1411.4038
- U-Net: https://arxiv.org/abs/1505.04597
- DeepLabv3+: https://arxiv.org/abs/1802.02611
- Mask R-CNN: https://arxiv.org/abs/1703.06870
- Panoptic segmentation: https://arxiv.org/abs/1801.00868
- Mask2Former: https://arxiv.org/abs/2112.01527
- SAM: https://arxiv.org/abs/2304.02643
- SAM 2: https://arxiv.org/abs/2408.00714
- SAM 3: https://ai.meta.com/blog/segment-anything-model-3
- V-Net (Dice loss): https://arxiv.org/html/1606.04797v1
- Tversky loss: https://arxiv.org/abs/1706.05721
- Focal loss: https://arxiv.org/abs/1708.02002
- Lovász-Softmax: https://arxiv.org/abs/1705.08790
- Boundary IoU: https://arxiv.org/abs/2103.16562
- CAM: https://arxiv.org/abs/1512.04150
- OSLSM (few-shot): https://arxiv.org/abs/1709.03410
- Deep Image Matting: https://arxiv.org/abs/1703.03872
- GrabCut: https://www.microsoft.com/en-us/research/wp-content/uploads/2004/08/siggraph04-grabcut.pdf
- Block Annotation: https://openaccess.thecvf.com/content_ICCV_2019/papers/Lin_Block_Annotation_Better_Image_Annotation_With_Sub-Image_Decomposition_ICCV_2019_paper.pdf
- PASCAL VOC2012: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/
- COCO panoptic challenge slides: http://presentations.cocodataset.org/ECCV18/COCO18-Panoptic-Overview.pdf
- COCO format: https://cocodataset.org/#format-data
- Cityscapes: https://www.cityscapes-dataset.com/dataset-overview/
- ADE20K: https://groups.csail.mit.edu/vision/datasets/ADE20K/
- BraTS: https://www.med.upenn.edu/cbica/brats/
- Medical Segmentation Decathlon: http://medicaldecathlon.com/
- DAVIS: https://davischallenge.org/
- ScanNet: http://www.scan-net.org/
