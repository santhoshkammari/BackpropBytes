# 02. Milestones

> Eight milestones, in order. Each one has a goal, concrete steps, a done check and the traps that eat the most hours.
> Do not start the next milestone until the done check passes. The numbers are the point, not the code.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Milestone flow: setup leads to baselines, then transfer and augmentation, then three branches for segmentation, detection and the embedding index, then interpretability, and finally shipping.">
<defs><marker id="cap02a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="110" height="32" rx="5"/>
<text class="s" x="75" y="35" text-anchor="middle">M0 setup</text>
<rect class="bxa" x="20" y="76" width="110" height="32" rx="5"/>
<text class="s" x="75" y="97" text-anchor="middle">M1 baselines</text>
<rect class="bxa" x="20" y="138" width="110" height="32" rx="5"/>
<text class="s" x="75" y="159" text-anchor="middle">M2 transfer</text>
<rect class="bx" x="180" y="138" width="110" height="32" rx="5"/>
<text class="s" x="235" y="159" text-anchor="middle">M3 segmentation</text>
<rect class="bx" x="180" y="196" width="110" height="32" rx="5"/>
<text class="s" x="235" y="217" text-anchor="middle">M4 detection</text>
<rect class="bx" x="180" y="254" width="110" height="32" rx="5"/>
<text class="s" x="235" y="275" text-anchor="middle">M5 the index</text>
<rect class="bxw" x="335" y="196" width="125" height="32" rx="5"/>
<text class="s" x="397" y="217" text-anchor="middle">M6 explain</text>
<rect class="bxo" x="335" y="284" width="125" height="32" rx="5"/>
<text class="s" x="397" y="305" text-anchor="middle">M7 ship it</text>
<path class="la" d="M75,46 V74" marker-end="url(#cap02a)"/>
<path class="la" d="M75,108 V136" marker-end="url(#cap02a)"/>
<path class="la" d="M130,154 H178" marker-end="url(#cap02a)"/>
<path class="la" d="M235,170 V194" marker-end="url(#cap02a)"/>
<path class="la" d="M235,228 V252" marker-end="url(#cap02a)"/>
<path class="la" d="M290,212 H333" marker-end="url(#cap02a)"/>
<path class="la" d="M397,228 V282" marker-end="url(#cap02a)"/>
<path class="ln dash" d="M290,270 H333 V302 H333" marker-end="url(#cap02a)"/>
<text class="s m" x="20" y="320">M3, M4 and M5 can run in any order once M2 is done.</text>
</svg>
<figcaption>Each milestone produces one table and one artifact. Later ones reuse the earlier models.</figcaption>
</figure>

## M0 - Setup and the honest split (3 h)

**Goal:** a dataset you can trust and a loader you can reuse.

1. Download and extract. Count images, trimaps and XMLs (page 01).
2. Build `splits.json` from `trainval.txt` (85/15 stratified) and `test.json`.
3. Write `PetDataset` returning `(image, breed, trimap, box)`. One class, four targets, optional flags.
4. Write paired transforms: image gets resize / crop / flip / jitter; mask gets resize / crop / flip with nearest interpolation; box gets the same crop and flip, then clamp.
5. Cache the resized short side at 256 px as JPEG to make the rest of the project 3-5× faster. Verify a cached image still matches its trimap size after your resize.
6. Plot 12 random samples with their breed, mask and box. Look at them with your eyes.

**Done check:** `python pets.py` prints the counts, the class histogram and `0 overlaps`, and `figs/samples.png` shows 12 samples with their breed, mask and box. Every box is inside its image.

**Traps:** masks resized with bilinear; boxes not flipped with the image; a file appearing in both train and val because of a stem mismatch; caching with `Image.resize` on the mask.

## M1 - A baseline you can beat (2 h)

**Goal:** three honest rows that make every later improvement meaningful.

1. **Majority class.** Predict the most common breed. Top-1 is the class share; macro-F1 is lower and that is the point.
2. **Trivial features.** Shrink each image to 16×16 grayscale, flatten, train logistic regression. This is the "anything can see a dog" baseline.
3. **Small CNN from scratch.** Four blocks of `Conv3x3 → BN → ReLU`, max-pool, global average pool, dropout, linear. 128 px, 30 epochs, AdamW, cosine schedule, label smoothing 0.1.

Report a table: model, parameters, train time, top-1, macro-F1, and the confusion matrix for the CNN.

**Done check:** the table exists, with three rows, on the same validation split. The from-scratch CNN beats the 16×16 probe.

**Traps:** comparing rows trained on different splits; reporting only accuracy when one breed has 20% fewer images; forgetting `model.eval()` before validation.

## M2 - Transfer and augmentation (5 h)

**Goal:** find the backbone and the augmentation recipe, with evidence.

**Experiment A - linear probe.** Take `resnet18`, `mobilenet_v3_large`, `convnext_tiny`, `vit_b_16`
(torchvision, ImageNet weights). Freeze everything, train a linear head for 5 epochs at 224 px.
Same split, same schedule, same seed. Table: backbone, params, top-1, macro-F1, ms/image on CPU.

**Experiment B - fine-tune the top two.** Unfreeze, use a 10× lower learning rate for the backbone than for the head,
cosine schedule, 15 epochs, early stopping on val macro-F1. Compare with the frozen number.

**Experiment C - augmentation ablation.** On the best backbone, four recipes:

| Recipe | Transforms |
|---|---|
| A0 | resize + center crop |
| A1 | random resized crop + horizontal flip |
| A2 | A1 + color jitter + rotation ±15° |
| A3 | A2 + MixUp or CutMix (p=0.5) |

Run each with 3 seeds and report mean ± std. A one-seed ablation usually cannot tell A2 from A3.

**Done check:** the two tables and one paragraph naming the winner, the size of the gap, and the seed noise. If the gap is smaller than the std, say so.

**Traps:** a "frozen" backbone still in train mode (BatchNorm statistics drift, and the probe looks worse than it is); ViT fine-tuning with the same LR as ResNet (it diverges); MixUp with hard labels; augmentation applied to validation.

## M3 - Segmentation (5 h)

**Goal:** a mask model, with the boundary class treated honestly.

1. Build a U-Net: four encoder stages (64, 128, 256, 512), bottleneck, four decoder stages, skip concatenation, `ConvTranspose2d` or upsample+conv. About 7-30 M parameters depending on width.
2. Train on the three-class trimap at 128 px and 256 px. Loss: cross-entropy, then cross-entropy + Dice.
3. Augment with paired flip and random crop. Never colour-jitter the mask.
4. Evaluate mIoU, per-class IoU and Dice on val. Resize predictions back to the original size with nearest before scoring, or score everything at the training size consistently - but say which.
5. If time permits, fine-tune a pretrained `fcn_resnet50` or `deeplabv3_resnet50` and put it in the same table as the ceiling.

**Done check:** a table with at least four runs (128/256 × CE/CE+Dice), per-class IoU, and a 6-image grid of good and bad masks. One sentence on why the boundary class is the weak one.

**Traps:** `ignore_index` swallowing the boundary; Dice on an image with no foreground (epsilon, or skip); bilinear mask resize; a U-Net that "converges" to all background at 90% accuracy (look at per-class IoU, not accuracy).

## M4 - Head detection (5 h)

**Goal:** the detection vocabulary, on a one-object dataset.

1. Parse the XML boxes into `(x1, y1, x2, y2)` per image. One class: `head`.
2. Build the trivial baseline: predict the full image as one box with score 1. Its AP50 shows you what "no localization" scores.
3. Train a detector. Either fine-tune `fasterrcnn_mobilenet_v3_large_fpn` (replace the head, `num_classes=2`) or `retinanet_resnet50_fpn_v2`, for 5-10 epochs on the train split. Use the detector's own transforms.
4. Evaluate on val with `pycocotools`, COCO format. Report `AP50`, `AP` (0.50:0.95) and `AR@100`.
5. Sweep the score threshold and NMS IoU on val. Plot precision-recall or at least a small table.
6. Look at 8 predictions next to their ground truth. Name three failure modes.

**Done check:** a table with the trivial box baseline and the trained detector, both `AP50` and `AP`, plus the inference time per image and a failure-mode list.

**Traps:** boxes outside the image after augmentation; zero-area boxes; forgetting the detector expects `[x1, y1, x2, y2]` floats and a label tensor; matching boxes with the wrong IoU convention; comparing your mAP to a paper's mAP on a different split (you cannot).

## M5 - The index (3 h)

**Goal:** "show me more like this", measured.

1. Gallery = test images. For each query, exclude itself and rank the rest by cosine similarity.
2. Relevance = same breed. Report Recall@1, @5, @10 and mAP.
3. Embedders:
   - your best classifier's penultimate features,
   - a self-supervised ViT (`torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")`),
   - CLIP, if you have it installed (`open_clip` or `transformers`),
   - the trivial 16×16 gray-pixel vector.
4. L2-normalise every embedding. Cosine and dot product then agree.
5. Duplicate flag: top-1 cosine above a threshold. Pick the threshold on validation pairs, then inspect 20 test pairs. Report precision at that threshold by eye, with examples.

**Done check:** a four-row table including the trivial baseline, one qualitative figure (query + top 5), and a paragraph on when CLIP beats DINOv2 and when it loses.

**Traps:** averaging embeddings without normalising; using the classifier's logits instead of features; a gallery that contains the query; claiming "semantic search" when the 16×16 baseline already wins.

## M6 - Explain it and break it (3 h)

**Goal:** evidence that you know why it works and where it stops.

1. **Grad-CAM** on the last convolutional stage for 5 correct and 5 wrong predictions. Overlay.
2. **Occlusion** with a 32×32 patch, stride 16: mean class-score drop per patch, as a heat map. Compare with Grad-CAM on the same image.
3. **Deletion test.** Remove the top 10%, 20%, ..., 50% of pixels ranked by Grad-CAM, and at random. Plot the class score. Report the area under each curve. A faithful map drops the score faster than random.
4. **Sanity check.** Randomize the weights of the last block and recompute the map. If the map looks identical, your method is reading the input, not the model (Adebayo et al.).
5. **Corruptions.** Blur, Gaussian noise, low contrast, rotate 15°, occlude the head. Report accuracy for each. One table.
6. Write down one belief the results changed.

**Done check:** a section with 3 figures (Grad-CAM grid, deletion curve, corruption table) and one honest paragraph on a failure mode you cannot fix.

**Traps:** Grad-CAM on a model in train mode; ReLU omitted (negative evidence leaks in); a heat map that is just a center blob (compare with the occlusion map); claiming "the model looks at the pet" without a deletion number.

## M7 - Ship it (3 h)

**Goal:** a service with a measured latency and an honest model card.

1. Export the classifier to ONNX (opset 17, dynamic batch). Check outputs against PyTorch (max abs diff < 1e-4).
2. Quantize: static INT8 with a calibration set of 200-500 val images. Compare FP32 vs INT8 on size, top-1 and latency.
3. Benchmark: batch 1, 10 warmup, 100 timed runs, report p50 and p95, one and four threads, CPU model written down. Save `bench.json`.
4. `serve.py`: CLI `python serve.py predict IMAGES...` and `uvicorn serve:app` with `POST /predict` returning JSON (breed, confidence, box, mask summary, neighbours).
5. `MODEL_CARD.md`: intended use, not-intended use, dataset, metrics on test, latency, limitations, license and privacy (these are photos of pets; do not ship faces).

**Done check:** `bench.json` plus a table; the INT8 accuracy delta; a `curl` example and its response; a model card with numbers copied from the report, not invented.

**Traps:** assuming quantization makes a CNN faster (often it does not - dynamic quantization in particular is aimed at matrix-heavy models; measure both, and prefer static for CNNs); timing without warmup; timing the first run; forgetting `torch.no_grad()`; benchmarking while another job runs on the machine.

## Stretch goals

Only after M0-M7. Each one is a small, self-contained extension:

- **Video (Beyond the single image).** Take a short pet video (or a synthetic pan over a still). Sample every 5th frame, detect, associate by IoU (SORT-style greedy match), draw tracks. Report ID switches and frame throughput. Add Farneback optical flow to show motion. This is the "video understanding" branch in miniature.
- **3D.** Monocular relative depth with MiDaS-small on each photo. Use it to order the head box and the body mask, and make a point cloud from a still + depth (fake intrinsics). Report what relative depth can and cannot answer.
- **Promptable segmentation.** Use a SAM checkpoint with the head box as the prompt. Compare its mask with your U-Net on the trimap. Zero-shot SAM is the "foundation model" branch.
- **Distillation.** Teacher = best fine-tuned backbone, student = MobileNetV3. Train with soft targets + CE. Plot accuracy against latency and say whether it lands on the Pareto front.
- **Medical imaging variant.** Same U-Net code, a public medical segmentation set (for example ISIC skin lesions or a brain-MRI set). Same metric, different domain. One paragraph on what changed.

## Time budget

| Milestone | Hours | Can be cut? |
|---|---:|---|
| M0 | 3 | no |
| M1 | 2 | no |
| M2 | 5 | no |
| M3 | 5 | yes, to one run |
| M4 | 5 | yes, to the regression baseline |
| M5 | 3 | no, it is cheap and covers a whole branch |
| M6 | 3 | yes, to Grad-CAM + deletion |
| M7 | 3 | no |

Minimum viable project: M0, M1, M2, M5, M6, M7 (19 h). Full project: all eight (29 h).
