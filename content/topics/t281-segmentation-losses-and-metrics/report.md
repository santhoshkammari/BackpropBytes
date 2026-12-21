# 281 — Losses & metrics

**Part:** 07 Computer Vision > Segmentation > Losses & metrics
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## Two mismatches, not one

Segmentation is classification at every pixel: logits `(B, C, H, W)`, labels `(B, H, W)`. Two mismatches make it harder than image classification.

1. **The classes are wildly unbalanced.** In a road scene, road, sky and building cover most pixels while a traffic light is a few hundred. In a medical volume a lesion can be a tiny fraction of the voxels: the Generalised Dice paper's most unbalanced 3D case had a foreground–background ratio of 0.02% (Sudre et al., 2017, §1: https://arxiv.org/abs/1707.03237). Cross-entropy averages over pixels, so the biggest class owns the gradient.
2. **The loss is not the metric.** We report IoU (Jaccard), Dice, boundary distances, panoptic quality. IoU is a ratio of discrete counts, so it is not directly differentiable. Every loss below is a *surrogate* for some metric, and each surrogate makes a different trade.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A 10 by 10 image with a 3-pixel object. A model that predicts all background is 97 percent correct by pixel accuracy, but its Dice and IoU for the object are both 0.">
<text class="h" x="20" y="22">All-background prediction on an unbalanced image</text>
<rect class="bx" x="20" y="40" width="200" height="160"/>
<rect class="bxa" x="104" y="104" width="14" height="14"/>
<rect class="bxa" x="118" y="104" width="14" height="14"/>
<rect class="bxa" x="118" y="118" width="14" height="14"/>
<text class="s m" x="120" y="216" text-anchor="middle">10 × 10 pixels, object = 3</text>
<text class="s" x="248" y="66">predict all background:</text>
<text class="s mono" x="248" y="94">correct = 97/100</text>
<text class="s mono ok" x="248" y="116">pixel accuracy = 97%</text>
<text class="s mono wa" x="248" y="146">Dice(object) = 0</text>
<text class="s mono wa" x="248" y="168">IoU(object) = 0</text>
<text class="s m" x="248" y="196">a metric the background can</text>
<text class="s m" x="248" y="212">inflate is not measuring the object</text>
</svg>
<figcaption>Pixel accuracy is 97% because background is 97% of the image; Dice and IoU for the object are 0 because nothing was predicted.</figcaption>
</figure>

There is a third mismatch: **aggregation**. Is IoU computed per image and then averaged, or accumulated over the whole dataset? They are different numbers, and the official benchmark metric is almost always the dataset-level one (Berman et al., 2018, §3: https://arxiv.org/abs/1705.08790).

## Cross-entropy: the baseline and its blind spot

For C classes with logits z and softmax p:

`CE = −Σ_c y_c log p_c = −log p_y`

- PyTorch's `CrossEntropyLoss` takes raw logits and class indices, not one-hot. `ignore_index` (default −100) drops void pixels, `weight` up-weights rare classes, `label_smoothing` softens targets (https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html).
- The gradient per pixel is `p − y`: bounded, never vanishing for a confidently wrong pixel, but **averaged**. Ten thousand easy background pixels outvote one lesion pixel.
- It optimizes likelihood / pixel accuracy, not overlap. The all-background predictor in the figure above gets 97% accuracy and Dice 0.
- It is still the best-behaved loss: convex in the logits, calibrated probabilities, stable training. nnU-Net does not throw it away; it adds Dice to it.

## Dice loss: train on the overlap you report

### The formula

V-Net (Milletari et al., 2016, https://arxiv.org/abs/1606.04797) trains directly on the Dice coefficient:

`D = 2 Σ_i p_i g_i / (Σ_i p_i² + Σ_i g_i²)`

with `p_i` the sigmoid probability and `g_i ∈ {0,1}` the ground truth. For binary masks the squared sums equal the counts, so `D = 2TP/(2TP+FP+FN)`, which is the F1 score. The loss is `1 − D`.

The squared terms keep the expression differentiable for soft masks; with hard masks they are just `|P|` and `|G|`. The gradient pushes up pixels in the intersection and pushes down predicted pixels outside it, normalized by the size of both masks.

### Why it fixes imbalance

Dice is a ratio, not a sum. A 10-pixel lesion and a 10,000-pixel organ both score in [0, 1], and both get the same say. The gradient for a small object is normalized by its own size, which is exactly what cross-entropy lacks.

### The evidence

V-Net on PROMISE12 prostate MRI (Milletari et al., 2016, Table 2):

| Loss | Avg Dice | Avg Hausdorff | Challenge score |
| --- | --- | --- | --- |
| Dice-based | 0.869 ± 0.033 | 5.71 ± 1.20 mm | 82.39 |
| Weighted logistic | 0.739 ± 0.088 | 10.55 ± 5.38 mm | 63.30 |

The best leaderboard entries were Imorphics at 0.879 Dice / 5.94 mm and ScrAutoProstate at 0.874 / 5.58 mm, so the Dice-trained V-Net was already in their range.

### Failure modes

- **0/0.** Empty ground truth and empty prediction. Either define Dice = 1 (the metric convention) or add a smoothing constant. MONAI's `DiceLoss` defaults to `smooth_nr = smooth_dr = 1e-5` (https://github.com/Project-MONAI/MONAI/blob/dev/monai/losses/dice.py).
- **Small objects.** Few pixels means high variance: one false positive can halve the score. This is what Generalised Dice and Tversky attack.
- **No calibration.** Dice only cares about the mask after thresholding; it can leave over-confident probabilities.
- **Per-image vs per-batch.** Averaging per image gives every image equal weight. "Batch Dice" sums over the batch, which lets large images dominate but stabilizes tiny ones; nnU-Net uses `batch_dice=True`.
- **Non-decomposable.** Dice over a batch is not the mean of per-image Dice.

## Focal loss: down-weight the easy pixels

Lin et al. (2017, https://arxiv.org/abs/1708.02002) wrote, for binary classification with `p_t` the probability of the true class:

`FL(p_t) = −α_t (1 − p_t)^γ log(p_t)`

- `γ = 0` gives plain, α-weighted cross-entropy. `γ > 0` shrinks the loss for well-classified examples.
- With `γ = 2`, an example at `p_t = 0.9` has 100× smaller loss, and at `p_t ≈ 0.968` it has 1000× smaller loss (paper, §3.2).
- `α_t` balances the classes. In RetinaNet, `γ = 2` and `α = 0.25` were best; torchvision's `sigmoid_focal_loss` defaults to `alpha=0.25, gamma=2`.
- The paper also initializes the final bias so the model starts predicting `p ≈ 0.01` for the rare class, which stabilizes the first iterations.

In segmentation the argument is the same as in detection: most pixels are easy background. Focal is a **re-weighting** loss: it changes which pixels matter, not how overlap is measured. That is why MONAI offers `DiceFocalLoss` rather than focal alone as the segmentation answer.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Weight applied to each example by focal loss as confidence in the true class grows. Gamma 0 stays at 1, gamma 1 falls linearly, gamma 2 falls as one minus p squared. At p 0.9 the gamma 2 weight is 0.01, a hundred times smaller; at 0.968 it is 0.001, a thousand times smaller.">
<text class="h" x="20" y="22">Focal loss: weight = (1 − p_t)^γ</text>
<path class="gr" d="M60,240 H430"/>
<path class="gr" d="M60,240 V50"/>
<text class="s m" x="60" y="258" text-anchor="middle">0</text>
<text class="s m" x="168" y="258" text-anchor="middle">0.3</text>
<text class="s m" x="240" y="258" text-anchor="middle">0.5</text>
<text class="s m" x="312" y="258" text-anchor="middle">0.7</text>
<text class="s m" x="384" y="258" text-anchor="middle">0.9</text>
<text class="s m" x="420" y="258" text-anchor="middle">1</text>
<text class="s m" x="52" y="244" text-anchor="end">0</text>
<text class="s m" x="52" y="154" text-anchor="end">0.5</text>
<text class="s m" x="52" y="64" text-anchor="end">1</text>
<text class="s m" x="240" y="276" text-anchor="middle">p_t = confidence in the true class</text>
<path class="ln dash" d="M60,60 H420"/>
<text class="s m" x="66" y="52">γ = 0 (CE)</text>
<path class="la" d="M60,240 L420,60"/>
<text class="s ac" x="398" y="120" text-anchor="end">γ = 1</text>
<path class="lo" d="M60,60 L96,94 L132,125 L168,152 L204,175 L240,195 L276,211 L312,224 L348,233 L384,238 L420,240"/>
<text class="s ok" x="428" y="196" text-anchor="end">p_t = 0.9 → 100× less</text>
<text class="s ok" x="428" y="214" text-anchor="end">p_t = 0.968 → 1000× less</text>
<text class="s ok" x="330" y="150" text-anchor="end">γ = 2</text>
</svg>
<figcaption>γ sets how fast the weight falls with confidence: γ = 2 crushes easy examples and leaves hard ones almost untouched.</figcaption>
</figure>

## Tversky loss: choose your error

Salehi et al. (2017, https://arxiv.org/abs/1706.05721) generalized Dice:

`T = |P∩G| / (|P∩G| + α|P\G| + β|G\P|)`

`|P\G|` counts false positives and `|G\P|` false negatives. So:

- `α = β = 0.5` → Dice / F1
- `α = β = 1` → Jaccard / Tanimoto
- `α + β = 1` → the `F_β` family

The loss is `1 − T`. Raising β penalizes missed lesions more, which buys recall at the cost of precision. In their multiple-sclerosis lesion experiment (15 subjects, three MRI modalities, 3D U-Net, 2-fold cross-validation), test DSC was:

| α, β | DSC | Sensitivity | F2 | APR |
| --- | --- | --- | --- | --- |
| 0.5, 0.5 (Dice) | 53.42 | 49.85 | 51.77 | 52.57 |
| 0.3, 0.7 | **56.42** | 56.85 | **57.32** | **56.04** |
| 0.1, 0.9 | 46.42 | **65.57** | 56.11 | 51.65 |

Sensitivity rises monotonically with β (49.85 → 56.85 → 65.57) while DSC peaks at β = 0.7 and then falls as the model over-predicts. The honest lesson: β moves the operating point, it does not create accuracy.

## Generalised Dice: let every class count

Plain multiclass Dice averages per-class Dice equally. A class with 10 voxels and a class with 1,000,000 both get weight `1/|C|`, so the tiny class's Dice is pure noise. Sudre et al. (2017) weight each class by the inverse square of its reference volume:

`GDL = 1 − 2 Σ_l w_l Σ_n r_ln p_ln / Σ_l w_l Σ_n (r_ln + p_ln)`,  `w_l = 1 / (Σ_n r_ln)²`

- The squared weight is deliberate: it beat the linear `1/volume` weighting in their experiments.
- It directly targets their 0.02% foreground–background case.
- MONAI's `GeneralizedDiceLoss` exposes it as `w_type=Weight.SQUARE` (the default).
- The background class gets a weight too, so `include_background=False` is common in multiclass use.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Three classes with reference volumes 10000, 1000 and 10 voxels. Generalised Dice weights them by one over volume squared: 1e-8, 1e-6 and 1e-2, a relative ratio of 1 to 100 to one million. The tiny lesion therefore dominates the loss.">
<defs><marker id="r281ga" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Generalised Dice: weight = 1 / volume²</text>
<rect class="bx" x="20" y="44" width="440" height="34" rx="5"/>
<text class="s" x="32" y="66">reference volume r_l</text>
<text class="s mono" x="448" y="66" text-anchor="end">10000 · 1000 · 10</text>
<path class="ln" d="M240,78 V100" marker-end="url(#r281ga)"/>
<rect class="bxa" x="20" y="102" width="440" height="34" rx="5"/>
<text class="s" x="32" y="124">w_l = 1 / (Σ r_l)²</text>
<text class="s mono ac" x="448" y="124" text-anchor="end">1e-8 · 1e-6 · 1e-2</text>
<path class="ln" d="M240,136 V158" marker-end="url(#r281ga)"/>
<rect class="bxo" x="20" y="160" width="440" height="34" rx="5"/>
<text class="s" x="32" y="182">relative weight</text>
<text class="s mono ok" x="448" y="182" text-anchor="end">1 · 100 · 1,000,000</text>
<text class="s m" x="20" y="222">A 10-voxel lesion gets a million times the weight of the</text>
<text class="s m" x="20" y="240">10,000-voxel background. That is how a tiny class stays</text>
<text class="s m" x="20" y="258">visible instead of being averaged away.</text>
</svg>
<figcaption>Each class's contribution is divided by its volume squared, so small structures are not outvoted by large ones.</figcaption>
</figure>

## Lovász-Softmax: optimize IoU itself

IoU is a set function, not a sum of per-pixel losses. Berman et al. (2018, https://arxiv.org/abs/1705.08790) exploit the fact that the Jaccard loss `Δ_J = 1 − J` is submodular, so its Lovász extension is a convex piecewise-linear surrogate that can be computed by sorting per-pixel errors.

Sketch for one class c:

1. Errors `m_i = 1 − x_c(f_i)` for every pixel (x = predicted probability, f = image).
2. Sort `m` in descending order.
3. Compute the Jaccard gradient `g_i` from cumulative errors and the class counts.
4. `Δ_J = Σ_i m_i (g_i − g_{i+1})`, with `g_{|V|+1} = 0`.

The loss averages `Δ_J` over the classes *present in the batch*, a heuristic chosen because it mimics the dataset-level mIoU, which is the official PASCAL VOC metric.

The paper is explicit that **image-mIoU and dataset-mIoU are different objectives**. Image-mIoU is sensitive to a single pixel in a small image; dataset-mIoU accumulates over all pixels. They also adopt the `0/0 = 1` convention for absent classes.

On PASCAL VOC test with DeepLab-v2, dataset mIoU was **79.00** with Lovász-Softmax + equibatch (30K iterations, multi-scale + CRF) versus **76.44** for the cross-entropy baseline with the same inference. Validation single-scale: 77.41 vs 74.64 (paper, Table 2).

## Metrics: what to report

### The basic scores

- **Pixel accuracy** = correct pixels / total pixels. Dominated by background; a dead predictor can score 90%+.
- **Mean accuracy** = mean per-class recall. Fixes background dominance but ignores false positives.
- **IoU (Jaccard)** per class = `TP / (TP + FP + FN)`. **mIoU** = mean over classes.
- **Dice / F1** per class = `2TP / (2TP + FP + FN)`. For one class, `Dice = 2·IoU / (1 + IoU)`: a monotone transform, so Dice and IoU rank models identically but the numbers differ (Dice ≥ IoU).
- **Boundary scores**: Hausdorff distance (the worst nearest-surface distance in either direction), HD95 (95th percentile of surface distances, so a few outlier pixels do not dominate), ASSD (average symmetric surface distance), Boundary F1. They matter because shifting a large object one pixel barely moves IoU but doubles the boundary error. MONAI has `HausdorffDistanceMetric` (set `percentile=95`) and `SurfaceDistanceMetric`.
- **PQ (panoptic quality)** for panoptic segmentation: per class, `PQ_c = Σ IoU / (TP + 0.5FP + 0.5FN) = SQ × RQ`, averaged over classes. `panopticapi` implements it; unmatched segments cost half, not a full miss.

### Aggregate the right way

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Two 2 by 2 confusion matrices. Image A is perfect: 6 and 4 on the diagonal. Image B is inverted: 0 on the diagonal and 4 off it. Their sum has road true positive 6 with 4 false positives and 4 false negatives, and car true positive 4 with 4 false positives and 4 false negatives. The mean of the image mIoUs is 0.50, but the dataset mIoU is 0.381.">
<text class="h" x="20" y="22">Accumulate counts, then average: dataset mIoU ≠ mean image mIoU</text>
<text class="s m" x="66" y="48" text-anchor="middle">image A</text>
<text class="s m" x="176" y="48" text-anchor="middle">image B</text>
<text class="s m" x="286" y="48" text-anchor="middle">dataset</text>
<rect class="bxo" x="30" y="58" width="36" height="36"/><text class="s mono" x="48" y="81" text-anchor="middle">6</text>
<rect class="bx" x="66" y="58" width="36" height="36"/><text class="s mono" x="84" y="81" text-anchor="middle">0</text>
<rect class="bx" x="30" y="94" width="36" height="36"/><text class="s mono" x="48" y="117" text-anchor="middle">0</text>
<rect class="bxo" x="66" y="94" width="36" height="36"/><text class="s mono" x="84" y="117" text-anchor="middle">4</text>
<text class="h" x="118" y="102">+</text>
<rect class="bx" x="140" y="58" width="36" height="36"/><text class="s mono" x="158" y="81" text-anchor="middle">0</text>
<rect class="bxw" x="176" y="58" width="36" height="36"/><text class="s mono" x="194" y="81" text-anchor="middle">4</text>
<rect class="bxw" x="140" y="94" width="36" height="36"/><text class="s mono" x="158" y="117" text-anchor="middle">4</text>
<rect class="bx" x="176" y="94" width="36" height="36"/><text class="s mono" x="194" y="117" text-anchor="middle">0</text>
<text class="h" x="228" y="102">=</text>
<rect class="bxo" x="250" y="58" width="36" height="36"/><text class="s mono" x="268" y="81" text-anchor="middle">6</text>
<rect class="bxw" x="286" y="58" width="36" height="36"/><text class="s mono" x="304" y="81" text-anchor="middle">4</text>
<rect class="bxw" x="250" y="94" width="36" height="36"/><text class="s mono" x="268" y="117" text-anchor="middle">4</text>
<rect class="bxo" x="286" y="94" width="36" height="36"/><text class="s mono" x="304" y="117" text-anchor="middle">4</text>
<text class="s m" x="20" y="160">mean of image mIoU = (1.00 + 0.00) / 2 = 0.50</text>
<text class="s ok" x="20" y="182">dataset mIoU: road 0.429, car 0.333 → 0.381</text>
<text class="s m" x="20" y="210">rows = true class, columns = predicted; each pixel counts once</text>
</svg>
<figcaption>A perfect image and a fully inverted image average to 0.50, but the dataset matrix, where every pixel counts once, gives 0.381.</figcaption>
</figure>

- **Dataset-level (the standard):** accumulate a C×C confusion matrix over every image, then `IoU_c = C_cc / (row_c + col_c − C_cc)`, then mean over classes. MMSegmentation's `IoUMetric` does exactly this, skips `ignore_index=255`, and drops classes with an empty denominator (https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/evaluation/metrics/iou_metric.py).
- **Image-level:** compute per image, then average. Gives small images equal weight. The Lovász paper argues it is a poor proxy for the official metric.
- **Which classes?** PASCAL VOC mIoU includes background (21 classes). Cityscapes evaluates 19 classes and ignores void. ADE20K's SceneParse150 reports pixel accuracy, mean accuracy, mean IoU and weighted IoU over 150 classes. A number without its class list is not comparable.

### Dataset conventions

- **Cityscapes** (Cordts et al., 2016, https://arxiv.org/abs/1604.01685): 5,000 images, 2,975 train / 500 val / 1,525 test, 19 evaluation classes, void ignored, IoU per class then mean. It also reports iIoU, which weights each class by instance size.
- **ADE20K** (Zhou et al., 2017/2019, https://arxiv.org/abs/1608.05442): 20,210 train / 2,000 val / 3,000 test; 150 classes in SceneParse150.
- **PASCAL VOC:** 21 classes including background; official metric is dataset-level mIoU.
- **COCO panoptic:** 80 thing and 53 stuff classes; metric is PQ.

### The traps

- mIoU hides boundary errors and merges errors: a class can score 90 IoU with every boundary 2 px off.
- Dice hides class size: a small class can score 0.9 while being missed half the time.
- Averaging per-image mIoU is not dataset mIoU when images contain different classes.
- Empty masks: define 0/0 (1 for evaluation, epsilon for losses).
- Report per-class IoU, not just the mean. The mean hides which class collapsed.

## What people actually use

- **nnU-Net** (Isensee et al., 2018, https://arxiv.org/abs/1809.10486): the default is `DC_and_CE_loss`, softmax Dice on the foreground classes (background excluded), `batch_dice=True`, `smooth=1`, equal CE and Dice weights (https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/loss/compound_losses.py).
- **MONAI:** `DiceLoss` (smooth 1e-5, `include_background=True`, optional `jaccard`), `GeneralizedDiceLoss`, `DiceCELoss`, `DiceFocalLoss`.
- **segmentation_models_pytorch:** `DiceLoss`, `JaccardLoss`, `FocalLoss`, `TverskyLoss`, `LovaszLoss`, `SoftBCEWithLogitsLoss`, plus combinations.
- **MMSegmentation:** evaluation through `IoUMetric` (mIoU, mDice, mFscore from one confusion matrix); training losses are per model, cross-entropy as the default.

A practical order:

1. Start with CE, or CE + Dice. Stable, calibrated, hard to beat.
2. One tiny class? Add Dice/GDL, or Tversky with β > α.
3. Most pixels trivial? Focal, or Dice (already region-based).
4. The leaderboard is mIoU and you can afford another run? Lovász-Softmax or a compound loss.
5. Report mIoU, per-class IoU, Dice, and for thin structures a boundary score.

## The single fact

Every segmentation loss is an answer to "which pixels own the gradient". Cross-entropy gives every pixel one vote. Dice gives each class mask one vote. Focal gives easy pixels less vote. Tversky lets you choose whether a false positive or a false negative costs more. Generalised Dice gives each class a vote inverse to its volume squared. Lovász gives the vote directly to IoU. The metric is separate: mIoU is the average of per-class ratios accumulated over the dataset, and that is the number everyone reports.

## Source list

1. **V-Net** — Milletari, Navab, Ahmadi, *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*, 3DV 2016. https://arxiv.org/abs/1606.04797
2. **Focal Loss** — Lin, Goyal, Girshick, He, Dollár, *Focal Loss for Dense Object Detection*, ICCV 2017. https://arxiv.org/abs/1708.02002
3. **Tversky loss** — Salehi, Erdogmus, Gholipour, *Tversky loss function for image segmentation using 3D fully convolutional deep networks*, MLMI 2017. https://arxiv.org/abs/1706.05721
4. **Generalised Dice** — Sudre, Li, Vercauteren, Ourselin, Cardoso, *Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations*, DLMIA 2017. https://arxiv.org/abs/1707.03237
5. **Lovász-Softmax** — Berman, Rannen Triki, Blaschko, *The Lovász-Softmax loss*, CVPR 2018. https://arxiv.org/abs/1705.08790
6. **nnU-Net** — Isensee et al., *nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation*, 2018. https://arxiv.org/abs/1809.10486
7. **Cityscapes** — Cordts et al., *The Cityscapes Dataset for Semantic Urban Scene Understanding*, CVPR 2016. https://arxiv.org/abs/1604.01685
8. **ADE20K** — Zhou et al., *Semantic Understanding of Scenes through the ADE20K Dataset*, IJCV 2019. https://arxiv.org/abs/1608.05442
9. **MONAI losses** — https://github.com/Project-MONAI/MONAI/blob/dev/monai/losses/dice.py
10. **MMSegmentation IoUMetric** — https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/evaluation/metrics/iou_metric.py
11. **panopticapi evaluation** — https://github.com/cocodataset/panopticapi/blob/master/panopticapi/evaluation.py
12. **Sørensen–Dice coefficient** — https://en.wikipedia.org/wiki/S%C3%B8rensen%E2%80%93Dice_coefficient
13. **Jaccard index** — https://en.wikipedia.org/wiki/Jaccard_index
