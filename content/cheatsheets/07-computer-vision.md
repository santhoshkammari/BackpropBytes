# Part 07 Computer Vision · cheat sheet

Compressed from this part's pages: the eight long reads on CNNs, backbones, transfer learning, augmentation,
detection and segmentation, modern vision, interpretability and extras, plus the full syllabus.

## 1 · Tensors, convolution, shapes

- An image batch is `(N, C, H, W)` in PyTorch. A batch of 8 RGB 224×224 images is `(8, 3, 224, 224)`.
- Convolution slides one shared kernel: local connectivity + weight sharing + translation *equivariance*.
- Output size, where `W + 2P` is the padded width (PyTorch floors when the division is not exact):

```text
H_out = floor((H - K + 2P) / S) + 1
```

- Same padding for a `K` kernel is `P = K // 2`; with dilation, `P = K_eff // 2`.
- Effective kernel with dilation `D`: `K_eff = K + (K - 1)(D - 1)`.
- Transposed convolution (upsampling): `H_out = (H - 1)S - 2P + K`.
- Parameters of one conv: `(K × K × C_in + bias) × C_out`. Bias costs `C_out`, so use `bias=False` before BatchNorm.
- 512→512 3×3 = `(9×512+1)×512` = 2,359,808 parameters: cost grows with `C_in × C_out`.
- 1×1 conv = a tiny MLP applied at every pixel: `C_in × C_out` weights, no spatial context.
- Depthwise separable = depthwise `K×K` per channel + pointwise 1×1: `K²·C + C·C_out` versus `K²·C·C_out`,
  a ratio `1/C_out + 1/K²` (≈ 1/9 for K=3). 256→256 3×3: 589,824 standard versus 67,840, 8.7× fewer.
- Receptive field, stride 1: `RF = L (K - 1) + 1`. Three 3×3 layers see 7×7; two 3×3 layers = one 5×5 view with
  18 weights instead of 25, plus an extra ReLU.
- *Effective* receptive field is much smaller than theoretical, roughly its square root; center pixels matter most.
- GAP `(N,C,H,W) → (N,C)`: VGG's first FC layer was 25,088→4,096 ≈ 102M parameters; a GAP + 512→1,000 head is 512K, ~200× fewer.
- Pooling: max keeps the strongest response (translation *invariance*), average smooths. Strided conv learns the downsample instead.

<figure class="dg">
<svg viewBox="0 0 480 132" role="img" aria-label="A row of seven cells padded with one zero on each side. A three-wide kernel has seven start positions at stride one and four at stride two.">
<text class="h" x="20" y="20">one row: W=7, K=3, P=1</text>
<rect class="bx dash" x="20" y="32" width="26" height="26"/><text class="mono s m" x="33" y="50" text-anchor="middle">0</text>
<rect class="bx" x="46" y="32" width="26" height="26"/><text class="mono s" x="59" y="50" text-anchor="middle">x1</text>
<rect class="bx" x="72" y="32" width="26" height="26"/><text class="mono s" x="85" y="50" text-anchor="middle">x2</text>
<rect class="bx" x="98" y="32" width="26" height="26"/><text class="mono s" x="111" y="50" text-anchor="middle">x3</text>
<rect class="bx" x="124" y="32" width="26" height="26"/><text class="mono s" x="137" y="50" text-anchor="middle">x4</text>
<rect class="bx" x="150" y="32" width="26" height="26"/><text class="mono s" x="163" y="50" text-anchor="middle">x5</text>
<rect class="bx" x="176" y="32" width="26" height="26"/><text class="mono s" x="189" y="50" text-anchor="middle">x6</text>
<rect class="bx" x="202" y="32" width="26" height="26"/><text class="mono s" x="215" y="50" text-anchor="middle">x7</text>
<rect class="bx dash" x="228" y="32" width="26" height="26"/><text class="mono s m" x="241" y="50" text-anchor="middle">0</text>
<path class="la" d="M47,66 V72 H125 V66"/>
<path class="la" d="M73,66 V72 H151 V66"/>
<text class="s ac" x="280" y="76">stride 1: 7 starts</text>
<path class="lo" d="M47,88 V94 H125 V88"/>
<path class="lo" d="M99,88 V94 H177 V88"/>
<text class="s ok" x="280" y="98">stride 2: 4 starts</text>
<text class="mono s" x="20" y="120">S=1: (7−3+2)/1+1 = 7      S=2: (7−3+2)/2+1 = 4</text>
</svg>
<figcaption>Padding adds one zero per side; stride 1 visits every start, stride 2 every other one, so 7 then 4.</figcaption>
</figure>

## 2 · Blocks and the backbone lineage

- **Conv-BN-ReLU** is the default unit. Conv → BatchNorm → ReLU, repeated; channels grow while space shrinks (224→112→56→28→1, 3→64→128→256).
- **ResNet**: the block learns `F(x) = H(x) − x` and outputs `F(x) + x`. The 56-layer plain net had *higher training error* than the 20-layer one: it is the degradation problem, not overfitting. Identity is hard to learn; a near-zero residual is easy.
- ResNet bottleneck: 1×1 reduce → 3×3 → 1×1 expand (expansion 4), ~70K weights versus ~590K for a direct 3×3 on 256 channels.
- **Inception**: parallel 1×1, 3×3, 5×5 and pool branches, concatenated; 1×1 bottlenecks first (256→64 = 4× less work).
- **DenseNet**: concatenate every earlier feature map (not add); growth rate `k` (e.g. 32), so layer 6 sees `k₀ + 160` channels. Efficient but memory-hungry.
- **MobileNet**: depthwise separable convs; V2 adds inverted residuals (1×1 expand → depthwise → 1×1 project).
- **EfficientNet**: compound scaling `d = α^φ`, `w = β^φ`, `r = γ^φ` with `α·β²·γ² ≈ 2` (each step ≈ 2× FLOPs); α=1.2, β=1.1, γ=1.15.
- **ViT**: split into patches, flatten, project, add position embeddings and a `[CLS]` token; the encoder is a plain Transformer. Attention is `O(N²)` in tokens.
- **Swin**: attention inside shifted 7×7 windows, `49² = 2,401` entries per window, cost linear in image size; patch merging restores a CNN-like pyramid.
- **SE block**: squeeze with GAP → 512→32→512 bottleneck → sigmoid → multiply channels. Channel attention, about +1% top-1 for almost no cost.

<figure class="dg">
<svg viewBox="0 0 480 118" role="img" aria-label="Residual block: x goes through a 3 by 3 convolution, batch norm and ReLU, then a second convolution and batch norm; the original x is added before the final ReLU.">
<defs><marker id="c664ra" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="c664rb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="mono" x="16" y="64">x</text>
<path class="ln" d="M34,60 H48" marker-end="url(#c664ra)"/>
<rect class="bx" x="50" y="42" width="140" height="34" rx="4"/><text class="s" x="120" y="63" text-anchor="middle">3×3 conv · BN · ReLU</text>
<path class="ln" d="M190,59 H204" marker-end="url(#c664ra)"/>
<rect class="bx" x="206" y="42" width="112" height="34" rx="4"/><text class="s" x="262" y="63" text-anchor="middle">3×3 conv · BN</text>
<path class="ln" d="M318,59 H340" marker-end="url(#c664ra)"/>
<circle class="bxo" cx="353" cy="59" r="11"/><text x="353" y="64" text-anchor="middle">+</text>
<path class="ln" d="M364,59 H386" marker-end="url(#c664ra)"/>
<rect class="bxa" x="388" y="42" width="72" height="34" rx="4"/><text class="s" x="424" y="63" text-anchor="middle">ReLU</text>
<path class="la" d="M24,50 V20 H353 V46" marker-end="url(#c664rb)"/>
<text class="s ok" x="190" y="16" text-anchor="middle">identity shortcut</text>
<text class="mono s" x="120" y="100">out = F(x) + x</text>
<text class="s m" x="262" y="100">if F≈0 the block does nothing, safely</text>
</svg>
<figcaption>The shortcut carries x around both convolutions; the block only has to learn the residual F(x).</figcaption>
</figure>

| Backbone | Year | One idea | Top-1 | Params |
|---|---|---|---|---|
| LeNet-5 | 1998 | conv-pool-FC template | MNIST | 60K |
| AlexNet | 2012 | ReLU, dropout, GPU | 63.3% | 60M |
| VGG-16 | 2014 | stacked 3×3 | 71.5% | 138M |
| GoogLeNet | 2014 | Inception + 1×1 bottleneck | 69.8% | 6.8M |
| ResNet-50 | 2015 | skip connections | 76.1% | 25.6M |
| DenseNet-121 | 2017 | dense concatenation | 74.4% | 8M |
| MobileNetV2 | 2018 | depthwise separable, inverted residual | 72.0% | 3.4M |
| EfficientNet-B0 | 2019 | compound scaling | 77.1% | 5.3M |
| ViT-B/16 | 2020 | pure Transformer on patches | 77.9%* | 86M |
| DeiT-B | 2021 | data-efficient ViT recipe | 81.8% | 86M |
| Swin-B | 2021 | shifted windows, hierarchy | 83.5% | 88M |
| ConvNeXt-B | 2022 | modernised CNN | 83.8% | 89M |

\*ImageNet-only; ViT-L/16 reaches 87.8% with JFT-300M pretraining.

## 3 · Training with little data

- Feature extraction: freeze the backbone, replace the head, train only the head. ResNet-50 wildlife example trains 10,245 of 23,518,277 parameters, 0.04%, and often gets 85–90% with 800 images.
- Fine-tuning: unfreeze some or all, but use a much lower LR (1e-4, not the 1e-2 of training from scratch). Too high destroys pretrained features.
- Gradual unfreezing (ULMFiT): train head first, then unfreeze the last block, then the one before. Discriminative LR: head 1e-3, layer4 1e-4, layer3 1e-5 (each group 10× smaller). Typically +2–5%.
- **Freeze BatchNorm during fine-tuning** (`module.eval()` after `model.train()`): noisy batch statistics can cost 5–15% validation accuracy while training loss still looks fine.
- Use the pretraining preprocessing exactly: ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Different normalization silently shifts every activation. Head names differ: `model.fc` (ResNet), `model.classifier` (VGG, DenseNet, EfficientNet).

| Data | Domain similarity | Strategy | LR |
|---|---|---|---|
| <1K | high | feature extraction | 1e-3 head |
| <1K | low | extraction + heavy augmentation | 1e-3 head |
| 1–10K | high | gradual unfreezing, last 1–2 blocks | 1e-4 backbone, 1e-3 head |
| 1–10K | low | gradual unfreezing + discriminative LR | 1e-5 to 1e-3 |
| >10K | high | full fine-tune, low flat LR | 1e-4 |
| >10K | low | full fine-tune or from scratch | 1e-4 / 1e-2 |

- Augmentation order: spatial transforms → color transforms → `ToTensor` → `Normalize`. Jittering after normalization pushes pixels off the range the model expects.
- Classification flips a label for free; detection must also mirror boxes (`x_min' = W − x_max`), segmentation must transform the mask with nearest-neighbor interpolation. Misaligned annotations train silently on nonsense.
- Standard pipeline: `RandomResizedCrop(224, scale=(0.08, 1.0))` → `RandomHorizontalFlip` → `RandAugment(N=2, M=9)` → `ToTensor` → `Normalize`.
- RandAugment is the default: N random ops at magnitude M. TrivialAugment uses one random op and zero hyperparameters. AutoAugment cost ~15,000 GPU hours (~$50k) to find policies that RandAugment nearly matches.
- Color jitter ±20% is sensible; hue shifts above ~10% look unnatural. Random grayscale with low probability (0.05–0.2) breaks color shortcuts.
- **MixUp**: `λ ~ Beta(α, α)`, `x = λx_a + (1−λ)x_b`, `y = λy_a + (1−λ)y_b`; α 0.2–0.4 is the usual sweet spot. Smooths decision boundaries, but destroys spatial coherence.
- **CutMix**: paste a box of area `1−λ`, then set `λ` from the *actual* pasted area. Locally coherent and every pixel teaches; typically +1–2% top-1.
- **Mosaic** (YOLO): four images in one composite, boxes adjusted; strong small-object augmentation.
- TTA: average predictions over original, flip and a few crops. 2–5 views in production, 10–20 in competitions; cost is `n×` inference.
- **Distillation**: `L = α · T² · KL(student/T ‖ teacher/T) + (1−α) · CE(student, y)`, e.g. T=4, α=0.7. Soft targets carry "dark knowledge" (cat is 12% dog).
- **LoRA**: freeze `W`, learn `ΔW = BA` with rank 4–8, under 1% of parameters.
- Negative transfer: pretrained features *hurt* when the domain is structurally different (X-rays, satellite, spectrograms). Signs: fine-tuning worse than scratch, flat mediocre accuracy, validation loss rising while training loss falls.

## 4 · Detection

- Box formats: center `(cx, cy, w, h)` in YOLO; corners `(x1, y1, x2, y2)` in Pascal VOC; `(x, y, w, h)` with a top-left corner in COCO. Mixing them silently shifts every box.
- `IoU = |A ∩ B| / |A ∪ B|`, 0 to 1. A hit is usually IoU ≥ 0.5; COCO AP averages 0.5:0.05:0.95.
- GIoU, DIoU, CIoU add distance and aspect ratio because IoU is 0 for any non-overlap, close miss or far miss.
- Anchors: predefined box templates, commonly 3 scales × 3 ratios = 9 per location; the net predicts offsets, not absolute boxes.
- NMS: sort by score, keep the best, delete boxes with IoU > 0.5 against it, repeat. Soft-NMS decays instead of deleting; DETR removes NMS.
- Recipe: generate candidates → regress offsets → classify → NMS.
- R-CNN: 2,000 proposals, 2,000 CNN passes, 47 s/image. Fast R-CNN: one CNN pass + RoI pooling, but Selective Search still ~2 s. Faster R-CNN: RPN replaces it, ~10 ms, about 0.2 s/image end to end.
- YOLO output is `S × S × (B×5 + C)`; 7×7×30 for 2 boxes and 20 classes; YOLOv1 ran at 45 FPS. SSD and FPN add multi-scale heads.
- One-stage imbalance: ~100,000 candidate locations, maybe 10 objects. Focal loss:
  `FL(p) = −(1−p)^γ log p`, γ=2. At p=0.95 the loss is ×0.0025; at p=0.3 it is ×0.49.
- DETR: set prediction with N=100 learned queries and Hungarian one-to-one matching, so duplicates vanish by design and NMS is unnecessary. Cost: 500 epochs vs ~36, and weak small objects; Deformable DETR cuts it to ~50.
- mAP: per class, sort detections by confidence, compute precision/recall, area under the PR curve = AP; mean over classes = mAP. Report APs / APm / APl too (small = area < 32²).

<figure class="dg">
<svg viewBox="0 0 480 132" role="img" aria-label="A truth box and a predicted box, each 5 by 5, overlap in a 4 by 4 square, so the union is 25 plus 25 minus 16 equals 34 and IoU is 16 over 34, about 0.47.">
<text class="h" x="20" y="20">IoU = overlap / union</text>
<rect class="bx" x="30" y="36" width="60" height="60"/>
<rect class="bxa" x="42" y="48" width="60" height="60"/>
<rect class="bxo" x="42" y="48" width="48" height="48"/>
<text class="s m" x="20" y="118">truth 5×5</text>
<text class="s ac" x="20" y="130">pred 5×5</text>
<text class="mono s" x="140" y="56">overlap 4×4 = 16</text>
<text class="mono s" x="140" y="76">union = 25+25−16 = 34</text>
<text class="mono s ok" x="140" y="96">IoU = 16/34 ≈ 0.47</text>
</svg>
<figcaption>IoU divides the shared area by the total area; without overlap it is 0, which is why GIoU and CIoU add distance.</figcaption>
</figure>

## 5 · Segmentation

- Four tasks: **semantic** (class per pixel), **instance** (one mask per object), **panoptic** (stuff + instance), **promptable** (anything you point at).
- Lineage: FCN (fully convolutional) → U-Net (encoder-decoder with skip concatenation) → DeepLab (atrous conv + ASPP at several dilation rates) → Mask R-CNN (detection + mask branch, RoIAlign) → SAM.
- U-Net skips matter most in medical imaging: exact spatial detail from the encoder rejoins the semantic decoder, so boundaries survive the bottleneck.
- DeepLab ASPP runs 1×1, several dilated 3×3 branches and global pooling in parallel, then concatenates: many scales, same parameters, no resolution loss.
- `Dice = 2|P ∩ G| / (|P| + |G|)`; `Dice loss = 1 − Dice`; `Dice = 2·IoU / (1 + IoU)`.
- Production loss is usually `CE + λ·Dice`: CE gives stable per-pixel gradients, Dice stops 1–2% tumor regions from being ignored.
- Metrics: mIoU is standard on VOC, Cityscapes, ADE20K; Dice is standard in medical imaging. Pixel accuracy misleads under class imbalance.
- SAM: a heavy ViT image encoder runs once, then a light prompt encoder (points, boxes, masks) and mask decoder answer each prompt. SA-1B: 11M images, 1.1B masks, zero-shot across domains.

## 6 · Modern vision and foundation models

- ViT token count: `(H/p)²`. 224 with p=16 gives 14×14 = 196 patches, 197 tokens with `[CLS]`, 768 values per RGB patch. ViT-B/16 ≈ 86M parameters.
- Attention cost is `O(N²)`: 196² = 38,416 entries at 224², but 4,096² ≈ 16.8M at 1024². That is why Swin uses windows.
- ViT lacks CNN inductive biases, so it underperforms on ImageNet-1k alone and wins with ImageNet-21k or JFT-300M. DeiT closed the gap on ImageNet alone with heavy augmentation, stochastic depth and a distillation token.
- **CLIP**: image encoder + text encoder, cosine similarity over an N×N batch, symmetric cross-entropy (diagonal positive). 400M image-caption pairs. Zero-shot = encode prompts, pick the nearest text embedding; average several prompt templates.
- SigLIP swaps softmax for a sigmoid loss, which scales better.
- **DINOv2**: self-distillation, student matches a slowly EMA-updated teacher across augmented views; 142M unlabeled images. Best for dense spatial tasks (segmentation, depth); CLIP is best for language-aligned tasks.
- **SAM** as above: objectness, not class labels.
- Adapting a foundation backbone: linear probe (frozen, least adaptation) → last layers / LoRA (usual choice) → full fine-tune (most adaptation, most forgetting).
- Reach for: CLIP zero-shot with no labels; DINOv2 or CLIP + linear probe with a few; Swin or ConvNeXt for detection/segmentation; SAM for interactive masks; EfficientViT or MobileNetV3 on the edge; ViT-L for accuracy at scale.

## 7 · Interpretability and robustness

- Saliency: `|∂S_c/∂x|`, then max over RGB channels. Noisy by nature: a gradient is a local, single-pixel estimate.
- SmoothGrad: average the maps of ~50 copies with Gaussian noise (σ ≈ 0.15); speckle cancels, real regions survive.
- Integrated Gradients: `(x − x') · mean_k ∂F(x' + k/m (x − x'))/∂x` along a path from a baseline. Satisfies sensitivity and implementation invariance; the baseline is not cosmetic (black is wrong for X-rays or dermoscopy, use a dataset mean).
- Grad-CAM: `α_k = GAP(∂y_c/∂A_k)`, then `L = ReLU(Σ_k α_k A^k)`, upscaled. Class-specific, fast, but coarse (7×7 on ResNet-50).
- TCAV: fit a linear boundary between concept and non-concept activations, its normal is the CAV; the score is the fraction of class images whose score rises along it. 0.5 = random.
- Attention ≠ attribution: attention shows where the model looks, not what causes the output. Use attention rollout or Grad-CAM on patches for a causal claim.
- Sanity check (Adebayo): randomize the weights. A method whose map barely changes is showing edges of the input, not the model. Guided Backpropagation failed this test; Grad-CAM changes but less than expected, so corroborate with occlusion.
- Debug playbook: wrong prediction → Grad-CAM; suspiciously high accuracy → Grad-CAM on 50–100 correct images for leakage (watermarks, rulers, vignette); one weak class → feature visualization; fairness question → TCAV.

## 8 · Beyond the single image

- Optical flow: dense `(dx, dy)` per pixel. RAFT builds an all-pairs correlation volume `H×W×H×W` and refines flow with a ConvGRU for 12–32 iterations.
- Tracking-by-detection: detect every frame, then associate. SORT = Kalman prediction + Hungarian matching on position; DeepSORT adds an appearance embedding; ByteTrack also matches low-confidence boxes in a second round.
- Pose: top-down detects then crops each animal (HRNet keeps high resolution throughout); bottom-up finds all keypoints in one pass and groups them with Part Affinity Fields (OpenPose).
- Video: 3D conv `3×3×3` sees three frames, while a 5 s action at 30 fps spans 150; video Transformers (TimeSformer, ViViT) attend over space and time; VideoMAE masks 90% of patches.
- 3D: NeRF learns `MLP(x, y, z, θ, φ) → (r, g, b, σ)` and renders with differentiable volume integration (50–100 photos, slow). Gaussian splatting blends millions of projected 3D Gaussians: real-time, 60+ FPS, more memory.
- Super-resolution (ESRGAN, Real-ESRGAN) *hallucinates* plausible detail; it cannot recover information lost at capture. Never identify individuals or diagnose from upscaled images.
- Deformable convolution predicts `2·k·k` offsets (18 for 3×3) and bilinear-samples, so the kernel follows the object's shape.

## 9 · Numbers worth memorizing

| Number | What it is |
|---|---|
| `(W−K+2P)/S+1` | conv output size |
| `(K²C_in+b)C_out` | conv parameters |
| 8.7× | depthwise separable savings, 3×3, 256→256 |
| 196 / 197 | ViT patches / tokens at 224², p=16 |
| 49² = 2,401 | Swin attention entries per 7×7 window |
| 400M | CLIP image-text pairs |
| 142M | DINOv2 pretraining images |
| 11M / 1.1B | SA-1B images / masks |
| 0.04% | ResNet-50 head parameters in feature extraction |
| 5–15% | accuracy lost by not freezing BN |
| γ=2 | focal loss default |
| 0.5 / 0.5:0.95 | IoU hit threshold / COCO AP range |
| 0.5 | TCAV random score |

## 10 · Common mistakes

- Fine-tuning with a scratch LR (1e-2): destroys pretrained features. Use 1e-4 or lower.
- Forgetting to freeze BatchNorm: training loss looks fine, validation drops 5–15%.
- Normalizing with the wrong mean/std, or augmenting *after* normalization.
- Augmenting detection boxes or segmentation masks incorrectly (or not at all): silently misaligned labels.
- Padding math with dilation: "same" padding must use `K_eff // 2`.
- Transposed convolution with stride that does not divide the kernel: checkerboard artifacts. Prefer bilinear upsample + conv.
- Stacking one dilation rate: gridding artifacts. Mix rates (1, 2, 4).
- Judging a one-stage detector or segmenter by accuracy only: use mAP with size breakdown, mIoU or Dice.
- ViT on a small dataset without a pretrained checkpoint or a DeiT-style recipe.
- Trusting one saliency method, or a pretty map that did not pass the weight-randomization check.
