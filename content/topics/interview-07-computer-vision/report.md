# Part 07 Interview Bank: Computer Vision

**Part:** 07 Computer Vision

**What this is:** 67 original questions on the material in Part 07, grouped by its nine sections. Each question is tagged concept, math, code or system design, has a short model answer, and ends with a link to the exact topic (or long read) that explains it. Try answering out loud before reading the answer.

The questions are about reasoning, not trivia. A strong answer states the idea, gives the shape or formula, and names the trade-off.

## What is inside

| Section | Questions |
| - | - |
| 1 · Image as Tensor → Convolution → Building Blocks | 8 |
| 2 · Backbones — the Architecture Lineage | 9 |
| 3 · Training With Limited Data — Augmentation & Transfer | 6 |
| 4 · Object Detection | 9 |
| 5 · Segmentation | 11 |
| 6 · Representation Learning & Foundation Models | 7 |
| 7 · Beyond the Single Image — Motion, Video & 3D | 6 |
| 8 · Interpretability & Robustness | 6 |
| 9 · Shipping Vision Models | 5 |
| **Total** | **67** |

## 1. Image as Tensor → Convolution → Building Blocks

Long read for this section: [CNN Building Blocks](../notes/cnn-building-blocks.html)

```mermaid
flowchart LR
  X["x (B,3,224,224)"] --> C["conv 3x3 s1 p1, 64 filters"]
  C --> N["BN + ReLU"]
  N --> D["conv 3x3 s2 p1, 128 filters"]
  D --> G["global average pool"]
  G --> H["Linear 128 to 10"]
```

**Q1 · concept.** Why does a fully connected layer on a 224×224 RGB image explode, and which three properties of images does convolution put back?

**Model answer.** Flattening gives `224 × 224 × 3 = 150,528` inputs; one dense layer to 1,000 units needs about 150 million weights, and it treats every pixel pair as unrelated. Convolution instead encodes local connectivity (nearby pixels interact), weight sharing (one filter slides everywhere), and translation equivariance (a shifted pattern shifts the response). Those priors cut parameters by orders of magnitude and let one detector work at any position.

**Where it lives:** [t258 · Why convolution](../parts/07-computer-vision.html#t258)

**Q2 · math.** A 224×224 input goes through a 7×7 convolution with padding 3 and stride 2. What is the output size, and how many parameters does the layer have for 3 input and 64 output channels with bias?

**Model answer.** `H' = floor((224 − 7 + 2·3)/2) + 1 = floor(223/2) + 1 = 111 + 1 = 112`. Parameters: `(7·7·3 + 1)·64 = 148·64 = 9,472`. This is exactly ResNet's opening layer, which is why 224 images become 112-wide feature maps before the first residual stage.

**Where it lives:** [t259 · Shape arithmetic](../parts/07-computer-vision.html#t259)

**Q3 · math.** A 3×3 kernel is used with dilation 4. How wide is the region it covers, how many weights does it have, and what padding keeps the output size unchanged?

**Model answer.** Effective size is `K + (K−1)(d−1) = 3 + 2·3 = 9`, so it covers 9×9 while still using only 9 weights. For "same" output with stride 1, padding must be half the effective size minus one, `(9−1)/2 = 4`. Mixing dilation rates (1, 2, 4) across layers avoids the gridding artifacts that a single rate produces.

**Where it lives:** [t259 · Shape arithmetic](../parts/07-computer-vision.html#t259)

**Q4 · concept.** A 1×1 convolution sees one pixel at a time. Why is it useful, and how much does a bottleneck save?

**Model answer.** At each spatial location it is a small MLP across channels: it mixes 256 channel values into a new vector, with no spatial mixing. A direct 3×3 convolution from 256 to 256 needs `9·256·256 = 589,824` weights. The bottleneck `1×1 256→64`, `3×3 64→64`, `1×1 64→256` needs `16,384 + 36,864 + 16,384 = 69,632`, about 70K, roughly 8.5× fewer, while doing the expensive spatial work at 64 channels.

**Where it lives:** [t260 · The blocks](../parts/07-computer-vision.html#t260)

**Q5 · math.** Compare a standard 3×3 convolution with a depthwise separable one for 256 input and 256 output channels. Where does the saving come from?

**Model answer.** Standard: `9·256·256 = 589,824`. Separable: depthwise `256·9 = 2,304` plus pointwise `256·256 = 65,536`, total `67,840`, about 8.7× fewer. The general ratio is `1/C_out + 1/K²`, so for large `C_out` and `K = 3` it approaches 1/9. The saving comes from never multiplying every input channel by every output channel inside the spatial kernel.

**Where it lives:** [t260 · The blocks](../parts/07-computer-vision.html#t260)

**Q6 · concept.** Max pooling, average pooling and stride-2 convolution all shrink a feature map. How do they differ, and why did global average pooling replace the big fully connected head?

**Model answer.** Max pooling keeps the strongest response and makes the output locally invariant to small shifts; average pooling smooths responses; stride-2 convolution learns how to downsample but adds weights and compute. Global average pooling collapses each `H×W` map to one number, so a `(B, 512, 7, 7)` tensor becomes `(B, 512)`. VGG's first FC layer needed `25,088 × 4,096 ≈ 102M` weights; a GAP plus `512→1,000` head needs about `512K`, roughly 200× fewer, and it accepts any input resolution.

**Where it lives:** [t260 · The blocks](../parts/07-computer-vision.html#t260)

**Q7 · math.** What is the receptive field after three 3×3 convolutions with stride 1? What if the strides are 1, 2, 2?

**Model answer.** With stride 1 each layer adds `K−1 = 2`, so `3·2 + 1 = 7`. With strides use `RF_i = RF_{i−1} + (K_i−1)·J_{i−1}`, where `J` is the product of earlier strides: layer 1 gives RF 3, J 1; layer 2 gives `3 + 2·1 = 5`, J 2; layer 3 gives `5 + 2·2 = 9`, J 4. Downsampling grows the field faster, which is why backbones alternate convolution with stride or pooling.

**Where it lives:** [t261 · What the stack learns](../parts/07-computer-vision.html#t261)

**Q8 · code.** Write a Conv-BN-ReLU block and explain why the convolution uses `bias=False`.

```python
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
```

**Model answer.** BatchNorm subtracts the batch mean and then applies its own learnable shift `β`, so a convolution bias would be canceled and then re-added. Dropping it removes one redundant parameter per output channel and a redundant degree of freedom. `inplace=True` on ReLU saves memory because the activation overwrites its input.

**Where it lives:** [t260 · The blocks](../parts/07-computer-vision.html#t260)

## 2. Backbones — the Architecture Lineage

Long read for this section: [Architecture Evolution](../notes/architecture-evolution.html)

```mermaid
flowchart LR
  L["LeNet 1998"] --> A["AlexNet 2012"]
  A --> V["VGG 2014"]
  V --> I["Inception 2014"]
  I --> R["ResNet 2015"]
  R --> M["MobileNet 2017"]
  M --> E["EfficientNet 2019"]
  E --> T["ViT 2020"]
  T --> S["Swin 2021"]
  S --> CN["ConvNeXt 2022"]
```

**Q9 · concept.** VGG replaced one 5×5 convolution with two 3×3 convolutions. Why is that not just a cosmetic change?

**Model answer.** Two 3×3 layers give the same 5×5 receptive field with `2·9 = 18` weights per channel pair instead of 25, and they add an extra ReLU in between, so the block represents more functions than a single linear 5×5. The trade-off is more layers and more memory for activations, but VGG showed that depth built from small kernels is a strong, simple recipe.

**Where it lives:** [t264 · CNN lineage](../parts/07-computer-vision.html#t264)

**Q10 · concept.** What is the degradation problem, and how does a residual connection address it?

**Model answer.** Past roughly 20 plain layers, training error itself got worse as depth grew: a 56-layer net had higher training error than a 20-layer one. That is not overfitting, since the deeper net contains the shallower one and could in principle learn identity layers. The residual reframing asks each block to learn `F(x) = H(x) − x`, so the output is `F(x) + x`. If the best transformation is close to identity, `F` only needs to be near zero, which is easy for weight decay and initialization.

**Where it lives:** [t264 · CNN lineage](../parts/07-computer-vision.html#t264)

**Q11 · concept.** Inception goes wide instead of deep. What is the point of its parallel branches, and why does it need 1×1 convolutions?

**Model answer.** Branches with different kernel sizes see different scales at the same depth, and their outputs are concatenated so later layers can choose among them. A naive 5×5 branch on 256 channels is expensive, so a 1×1 convolution first projects to a small channel count; the spatial convolution then runs on that cheap representation before another 1×1 expands it back. The same bottleneck idea reappears in ResNet-50.

**Where it lives:** [t264 · CNN lineage](../parts/07-computer-vision.html#t264)

**Q12 · concept.** What does a squeeze-and-excitation block do, and why is it cheap?

**Model answer.** Squeeze: global average pool each channel to one number. Excite: a small two-layer network with a bottleneck ratio (often 16) maps `C → C/r → C` with a sigmoid. Scale: multiply each channel map by its weight. It adds channel attention for a few tens of thousands of parameters, because the expensive spatial work is untouched and the bottleneck keeps the MLP small.

**Where it lives:** [t265 · Plug-in modules](../parts/07-computer-vision.html#t265)

**Q13 · concept.** What does a deformable convolution change compared with a normal one?

**Model answer.** A normal 3×3 convolution samples a fixed 3×3 grid. Deformable convolution learns an offset `(Δx, Δy)` for each sampling point and reads features at the shifted locations with bilinear interpolation, so the kernel can follow object shape instead of a rigid grid. The offsets come from a parallel convolution on the same feature map; the added cost is small, and it helps on non-rigid objects and in detection/segmentation backbones.

**Where it lives:** [t265 · Plug-in modules](../parts/07-computer-vision.html#t265)

**Q14 · math.** For a 224×224 image and 16×16 patches, how many tokens does ViT get, what is each patch dimension for RGB, and how does the attention matrix compare with treating every pixel as a token?

**Model answer.** `224/16 = 14`, so `14×14 = 196` patches, plus one [CLS] token makes 197. Each patch is `16·16·3 = 768` values before projection. Attention entries: `196² = 38,416` versus `50,176² ≈ 2.5 billion` for pixel tokens. At 1024×1024 with the same patch size it is `4,096² ≈ 16.8 million`, which is why Swin's local windows exist.

**Where it lives:** [t266 · Transformers enter vision](../parts/07-computer-vision.html#t266)

**Q15 · concept.** ViT has fewer image-specific priors than a CNN. When is that a disadvantage, and when an advantage?

**Model answer.** On ImageNet-1k alone, ViT underperforms a comparable ResNet because it must learn locality and translation structure from data. With ImageNet-21k or JFT-300M pretraining, the lack of hard-coded bias becomes a strength: the model is free to learn long-range attention or local focus as the data demands. DeiT later showed that the gap on ImageNet alone was mostly a training-recipe problem: heavy augmentation, regularization, stochastic depth and distillation closed it.

**Where it lives:** [t266 · Transformers enter vision](../parts/07-computer-vision.html#t266)

**Q16 · concept.** ConvNeXt starts from ResNet-50 and steals Transformer design choices. What does its result say about the "CNN versus Transformer" debate?

**Model answer.** It adopts Swin-like stage ratios, a 4×4 stride-4 patchify stem, depthwise convolutions, inverted bottlenecks, 7×7 kernels, GELU, LayerNorm and fewer activation/normalization layers. ConvNeXt-T reaches 82.1% top-1 versus Swin-T's 81.3% at similar size, with a pure CNN. The lesson is that a large share of Transformer gains came from training recipes and design details that help convolutions too, so the choice is often about deployment constraints, not a fundamental capability gap.

**Where it lives:** [t264 · CNN lineage](../parts/07-computer-vision.html#t264)

**Q17 · concept.** What is compound scaling, and why does EfficientNet scale width and resolution with squares in its compute constraint?

**Model answer.** Instead of scaling depth, width or resolution alone, it sets `d = α^φ`, `w = β^φ`, `r = γ^φ` subject to `α·β²·γ² ≈ 2`. A convolution's cost grows linearly with depth (more layers), quadratically with width (both `C_in` and `C_out`), and quadratically with resolution (both height and width), hence the squares. With α=1.2, β=1.1, γ=1.15, one φ step roughly doubles FLOPs; φ=6 turns B0 (5.3M params, 77.1% top-1, 224px) into B7 (66M, 84.3%, 600px).

**Where it lives:** [t264 · CNN lineage](../parts/07-computer-vision.html#t264)

## 3. Training With Limited Data — Augmentation & Transfer

Long reads for this section: [Transfer Learning](../notes/transfer-learning.html) · [Image Augmentation](../notes/image-augmentation.html)

**Q18 · concept.** What does a horizontal flip actually teach a classifier, and why does the same augmentation need care in detection?

**Model answer.** It encodes an invariance claim: for a cat photo, `f(T(x)) = f(x)` — the label survives the flip. In detection or segmentation the claim is different: the output must transform with the input, `f(T(x)) = T(f(x))`, so boxes and masks have to be flipped too. Using a classification augmentation pipeline that transforms images but not annotations silently trains the model on misaligned targets.

**Where it lives:** [t267 · Data augmentation](../parts/07-computer-vision.html#t267)

**Q19 · math.** Write the mixup rule and explain what it does to the decision boundary.

**Model answer.** Draw `λ ~ Beta(α, α)`, then `x = λ·x_a + (1−λ)·x_b` and `y = λ·y_a + (1−λ)·y_b`. With α ≈ 0.2 most blends are close to one image; α = 1 gives uniform blends. Training on these convex combinations asks the model to interpolate linearly between examples, which smooths the boundary, improves calibration and tends to help adversarial robustness. It destroys spatial coherence, so it is less useful for detection and segmentation.

**Where it lives:** [t267 · Data augmentation](../parts/07-computer-vision.html#t267)

**Q20 · concept.** Compare Cutout, MixUp and CutMix in one paragraph each, and say why CutMix often wins for classification.

**Model answer.** Cutout erases a patch to zeros and keeps the original label; it forces redundant features but wastes those pixels. MixUp blends two whole images and their labels; it smooths the boundary but produces ghostly images with weak spatial structure. CutMix pastes a real patch from image B into image A and mixes labels by the pasted area; every pixel carries real signal and local structure survives. In practice CutMix adds roughly 1–2% top-1 on ImageNet over a baseline and is standard in DeiT, Swin and ConvNeXt recipes.

**Where it lives:** [t267 · Data augmentation](../parts/07-computer-vision.html#t267)

**Q21 · concept.** Feature extraction versus fine-tuning: how do you choose, and what learning rate do you use?

**Model answer.** Freeze the backbone and train a head when the target set is small and close to the source domain; with ResNet-50 and a 5-class head that trains about 10K of 23.5M parameters (0.04%) and often reaches 85–90% on a few hundred natural images. Fine-tune when you have more data or a real domain shift, but use a much smaller learning rate (for example 1e-4 rather than 1e-2) so you adapt pretrained features instead of destroying them. Always keep a frozen baseline to compare against.

**Where it lives:** [t268 · Transfer learning](../parts/07-computer-vision.html#t268)

**Q22 · concept.** What is gradual unfreezing, and what is negative transfer?

**Model answer.** Gradual unfreezing starts with the head only, then unfreezes the top block, trains for an epoch, and works downward, often with discriminative learning rates that shrink toward the input. Early layers hold generic edges and textures that need little change; later layers hold task-specific features that need more. Negative transfer is the opposite of the hoped-for gain: the source task teaches features that mislead the target, visible as worse accuracy than training from scratch. It shows up when domains are far apart or the pretrained task's shortcuts are irrelevant.

**Where it lives:** [t268 · Transfer learning](../parts/07-computer-vision.html#t268)

**Q23 · concept.** Write the knowledge-distillation loss and explain the `T²` factor.

**Model answer.** `L = α·CE(y, p_s) + (1−α)·T²·KL(p_t^T ‖ p_s^T)`, where `p^T = softmax(z/T)`. The soft teacher targets carry similarity information that one-hot labels do not, for example that two classes are easily confused. Raising temperature softens both distributions; the `T²` factor compensates for the fact that gradients of the soft term scale like `1/T²`, so the relative weight of the two terms does not drift as you tune `T`.

**Where it lives:** [t268 · Transfer learning](../parts/07-computer-vision.html#t268)

## 4. Object Detection

Long read for this section: [Detection & Segmentation](../notes/detection-segmentation.html)

```mermaid
flowchart LR
  I["image"] --> B["backbone + FPN"]
  B --> P["anchors or proposals"]
  P --> C["classify + regress boxes"]
  C --> N["NMS at IoU 0.5"]
  N --> O["boxes, scores, labels"]
  O --> M["mAP@0.5, mAP@0.5:0.95"]
```

**Q24 · math.** Two 5×5 boxes overlap in a 4×4 square. What is their IoU, and what IoU thresholds do Pascal VOC and COCO use to call a detection correct?

**Model answer.** Intersection `16`, union `25 + 25 − 16 = 34`, so `IoU = 16/34 ≈ 0.47`. VOC counts a detection as correct at `IoU > 0.5`; COCO averages ten thresholds from 0.5 to 0.95 in steps of 0.05, which rewards tighter localization. IoU is scale-invariant, but it is zero when boxes do not overlap at all, however close they are, which motivated GIoU, DIoU and CIoU losses.

**Where it lives:** [t270 · Shared vocabulary](../parts/07-computer-vision.html#t270)

**Q25 · concept.** Walk through non-maximum suppression. When does it fail, and what are the alternatives?

**Model answer.** Sort boxes by confidence, keep the top one, remove every remaining box whose IoU with it exceeds a threshold (usually 0.5), then repeat with the next survivor. It fails when two real objects genuinely overlap: a correct box for a second worker can be suppressed by a nearby correct box. Soft-NMS decays scores instead of deleting; DETR removes NMS entirely by training one prediction per object.

**Where it lives:** [t270 · Shared vocabulary](../parts/07-computer-vision.html#t270)

**Q26 · math.** YOLOv1 uses a 7×7 grid, two boxes per cell and 20 Pascal VOC classes. What is the output tensor, and what does each number mean?

**Model answer.** `7×7×(2·5 + 20) = 7×7×30`, so 1,470 numbers. Per cell: two boxes, each `(cx, cy, w, h, confidence)` = 10 numbers, plus 20 class probabilities shared by the cell. The cell that contains an object's center is responsible for it, which is why a cell with two centered objects must drop one, one of YOLOv1's known limits.

**Where it lives:** [t272 · One-stage lineage](../parts/07-computer-vision.html#t272)

**Q27 · concept.** What bottleneck did each step fix: R-CNN → Fast R-CNN → Faster R-CNN?

**Model answer.** R-CNN ran a CNN on ~2,000 warped proposals per image, so inference took about 47 s. Fast R-CNN runs the backbone once and pools features per proposal with RoI pooling, cutting the neural cost but leaving Selective Search at about 2 s on CPU. Faster R-CNN replaces it with an RPN on the shared feature map, about 10 ms, giving a fully differentiable pipeline at roughly 0.2 s per image. Mask R-CNN later replaced RoI pooling with RoI Align, using bilinear sampling instead of rounding, because quantization that barely hurts classification destroys pixel masks.

**Where it lives:** [t271 · Two-stage lineage](../parts/07-computer-vision.html#t271)

**Q28 · concept.** Why is class imbalance brutal for one-stage detectors, and how does focal loss help?

**Model answer.** A one-stage head scores ~100,000 candidate locations while only a handful are objects, so easy background dominates the average cross-entropy. Focal loss multiplies CE by `(1−p)^γ`: at `p = 0.95` with γ=2 the factor is `0.05² = 0.0025`, nearly zero; at `p = 0.3` it is `0.7² = 0.49`, so hard examples keep most of their gradient. The model stops spending capacity on examples it already gets right, and one-stage RetinaNet matched two-stage accuracy.

**Where it lives:** [t272 · One-stage lineage](../parts/07-computer-vision.html#t272)

**Q29 · concept.** How does DETR remove anchors and NMS, and what did it cost?

**Model answer.** It treats detection as set prediction: a backbone produces a sequence, a transformer encoder reasons globally, and `N` learned object queries (for example 100) each output a class and a box. Training uses Hungarian matching to assign each ground-truth object to exactly one query, so duplicates have no partner and are trained toward "no object." No anchors, no NMS, fully differentiable. The cost was slow convergence, about 500 epochs versus 36 for Faster R-CNN, plus weak small objects; Deformable DETR's sparse multi-scale attention cut that to about 50 epochs, and RT-DETR made it real-time.

**Where it lives:** [t273 · Transformer lineage](../parts/07-computer-vision.html#t273)

**Q30 · concept.** Define AP and mAP. Why are there several mAP numbers, and what do AP_S, AP_M and AP_L add?

**Model answer.** For one class, sort detections by confidence, sweep the list, and record precision and recall at each step; AP is the area under that precision-recall curve, so it measures how well the model ranks true detections above false ones. mAP averages AP over classes. The threshold matters, so people report mAP@0.5 (VOC), mAP@0.75, or mAP@[0.5:0.95] (COCO). COCO also splits by object area: AP_S for area < 32², AP_M for 32²–96², AP_L for > 96². A model can have decent overall mAP and still fail on small objects, so always read the size breakdown.

**Where it lives:** [t270 · Shared vocabulary](../parts/07-computer-vision.html#t270)

**Q31 · concept.** Anchors were dominant from 2015 to roughly 2022. What did anchor-free detectors change, and why did the field move on?

**Model answer.** Anchors require choosing scales, aspect ratios and counts per location, and mismatched templates miss objects, so teams often clustered ground-truth boxes with k-means just to pick them. CornerNet predicted box corners as heatmaps, CenterNet predicted centers plus width/height, and FCOS predicted distances to the four edges plus a centerness score at every pixel. Fewer hyperparameters and no anchor-matching heuristics; YOLOv8 and later adopted anchor-free heads, and the field largely moved past explicit anchors.

**Where it lives:** [t272 · One-stage lineage](../parts/07-computer-vision.html#t272)

**Q32 · system design.** You must ship a warehouse detector at 30 FPS on an edge GPU. Walk through the choices.

**Model answer.** 30 FPS gives a 33 ms budget per frame, shared by decode, resize, backbone, neck, head, NMS and tracking. Pick a one-stage anchor-free family (YOLO-style) or RT-DETR if NMS is a bottleneck; choose input resolution by measuring mAP versus latency, since conv cost scales with pixels. Export to ONNX then TensorRT, use FP16, and only go INT8 with a calibration set that covers warehouse lighting. Batch size 1 for latency; keep NMS cheap with a confidence floor and class-agnostic pre-NMS. Measure p50 and p95 latency on the target device, not on a desktop GPU.

**Where it lives:** [t269 · Object Detection](../parts/07-computer-vision.html#t269)

## 5. Segmentation

Long read for this section: [Detection & Segmentation](../notes/detection-segmentation.html)

```mermaid
flowchart TD
  Q["what must the output say?"] --> S["class per pixel -> semantic"]
  Q --> I["one mask per object -> instance"]
  Q --> P["stuff + things, every pixel -> panoptic"]
  S --> SM["mIoU"]
  I --> IM["mask AP"]
  P --> PM["PQ"]
```

**Q33 · concept.** Semantic, instance and panoptic segmentation all label pixels. What is the difference, and what are "stuff" and "things"?

**Model answer.** Semantic gives every pixel a class, so two touching workers merge into one "worker" blob. Instance gives each object its own mask and class, but does not label amorphous background. Panoptic unifies them: "stuff" (floor, wall, sky) gets semantic labels, "things" (countable objects) get instance masks, and every pixel is covered exactly once. Choose semantic for land cover, instance for counting or manipulation, panoptic for full scene understanding.

**Where it lives:** [t275 · Segmentation](../parts/07-computer-vision.html#t275)

**Q34 · concept.** What did FCN change to make segmentation end-to-end, and why did it need skip connections?

**Model answer.** It replaced the classifier's fully connected layers with 1×1 convolutions, so the network accepts any input size and outputs a spatial map instead of one label. Repeated pooling still leaves a tiny map (7×7 from 224), so it upsamples with transposed convolutions. FCN-32s alone is coarse; adding earlier-layer features (FCN-16s, FCN-8s) sharpens boundaries because those layers still carry spatial detail.

**Where it lives:** [t279 · Dense-prediction lineage](../parts/07-computer-vision.html#t279)

**Q35 · concept.** U-Net has an encoder-decoder like FCN. What is its actual key idea, and why does that help with small datasets?

**Model answer.** Skip connections: at each level the encoder feature map is concatenated (not added) with the upsampled decoder map before two convolutions. The bottleneck knows "what" (tumor) with almost no "where"; the encoder skip knows "where" (edges, coordinates) with weaker semantics. Concatenation keeps both and the following convolutions learn the fusion. That strong inductive bias lets it train from hundreds of annotated images rather than millions, which is why it became the default in medical imaging.

**Where it lives:** [t279 · Dense-prediction lineage](../parts/07-computer-vision.html#t279)

**Q36 · math.** Classic U-Net takes 572×572 input and produces 388×388 output. Why is the output smaller, and why does the decoder crop the skip feature maps?

**Model answer.** Every 3×3 convolution is valid (no padding), so each convolution loses 2 pixels per side: with 18 convolutions the total loss is 36 pixels, `572 − 36 = 536`, but pooling and upsampling change which levels align. Concretely, after the encoder the feature map at each level is 2 pixels wider than the corresponding upsampled decoder map, so the encoder map must be center-cropped before concatenation. That is why the paper's shape is 572 in and 388 out, and why later U-Net variants use padded convolutions to avoid the crop.

**Where it lives:** [t279 · Dense-prediction lineage](../parts/07-computer-vision.html#t279)

**Q37 · concept.** What does DeepLab's atrous convolution buy, and what does ASPP add?

**Model answer.** Atrous (dilated) convolution inserts gaps so the receptive field grows without pooling or stride, keeping the feature map at high resolution. ASPP runs several dilated convolutions in parallel (rates 6, 12, 18 in DeepLabv3) plus a 1×1 and a global-average-pool branch, then concatenates, so it captures context at several scales at once. The cost is memory, since high-resolution maps stay alive, and a single repeated dilation rate can produce gridding artifacts, which is why rates are mixed.

**Where it lives:** [t279 · Dense-prediction lineage](../parts/07-computer-vision.html#t279)

**Q38 · concept.** Mask R-CNN adds a mask branch to Faster R-CNN. Which two design details make it work?

**Model answer.** RoI Align replaces RoI pooling's coordinate rounding with bilinear interpolation, because sub-pixel error that classification tolerates ruins pixel masks. The mask head predicts `K` binary masks per proposal, one per class (28×28 in the paper), and the loss uses only the mask for the predicted class. That decouples "what" (classification head) from "where exactly" (mask head), so each branch can specialize.

**Where it lives:** [t277 · Instance segmentation](../parts/07-computer-vision.html#t277)

**Q39 · concept.** How is SAM built, and why is it a foundation model rather than a big segmenter?

**Model answer.** A heavyweight ViT image encoder runs once per image; a lightweight prompt encoder turns points, boxes or masks into embeddings; a light mask decoder cross-attends between them and outputs masks with confidence. It was trained on SA-1B, 11 million images and more than 1.1 billion masks, generated semi-automatically with SAM itself in the loop. It segments objects it was never trained as classes, by pointing rather than naming, so the interface is "what looks like a distinct thing here," and prompts can be tried interactively in real time.

**Where it lives:** [t280 · Promptable foundation lineage](../parts/07-computer-vision.html#t280)

**Q40 · math.** A mask has IoU 0.5 with the ground truth. What is its Dice score, and why is Dice the standard in medical imaging?

**Model answer.** `Dice = 2·IoU/(1 + IoU) = 1/1.5 ≈ 0.667`. Dice equals `2|P∩G|/(|P|+|G|)`, the pixel-level F1, and it is always at least as large as IoU. Medical segmentation cares about the overlap ratio of a small lesion, and Dice normalizes by the predicted and true region sizes, so a 1–2% tumor is not ignored the way it can be by plain cross-entropy.

**Where it lives:** [t281 · Losses & metrics](../parts/07-computer-vision.html#t281)

**Q41 · concept.** Why do production segmentation systems often use `CE + λ·Dice` instead of either loss alone?

**Model answer.** Cross-entropy gives stable per-pixel gradients and trains well, but with extreme class imbalance the majority class dominates. Dice directly optimizes overlap and focuses on the small region, but its gradients can be unstable early and it is undefined or flat when both masks are empty. Combining them keeps CE's optimization stability and Dice's attention to rare regions; the two losses reliably beat either one alone.

**Where it lives:** [t281 · Losses & metrics](../parts/07-computer-vision.html#t281)

**Q42 · concept.** Why is pixel accuracy a bad primary metric for semantic segmentation, and what should you report instead?

**Model answer.** A model that predicts "road" everywhere can hit 60% pixel accuracy on a driving scene and be useless. mIoU averages per-class IoU, so every class counts equally and a missed rare class shows up. Report mIoU as the primary number, per-class IoU for diagnosis, and for medical data report Dice as well, since that is what clinicians and challenges expect.

**Where it lives:** [t281 · Losses & metrics](../parts/07-computer-vision.html#t281)

**Q43 · system design.** You are building a 3D tumor-segmentation system from 50 CT volumes. What choices matter?

**Model answer.** Use a U-Net-family 3D model and start from nnU-Net, which configures preprocessing, patch size, depth and augmentation for the dataset instead of hand-tuning. Handle anisotropic spacing explicitly, sample patches around the foreground, use `CE + Dice`, and augment anatomically (flips only where anatomy allows, elastic and intensity shifts). Evaluate with Dice per organ and per-case, keep a held-out hospital's data for generalization, and treat explainability and regulatory workflow constraints as part of the product, not an afterthought.

**Where it lives:** [t282 · Medical imaging](../parts/07-computer-vision.html#t282)

## 6. Representation Learning & Foundation Models

Long read for this section: [Modern Vision](../notes/modern-vision.html)

```mermaid
flowchart LR
  U["unlabeled images"] --> C["contrastive: SimCLR, MoCo"]
  U --> N["no negatives: BYOL, SimSiam"]
  U --> M["masked: MAE"]
  U --> D["self-distillation: DINO, DINOv2"]
  T["image-text pairs"] --> L["CLIP, SigLIP"]
  C --> F["backbone for downstream tasks"]
  N --> F
  M --> F
  D --> F
  L --> F
```

**Q44 · concept.** What is the contrastive objective in visual self-supervised learning, and how do SimCLR and MoCo differ?

**Model answer.** Two augmented views of one image are the positive pair; other images in the batch are negatives. InfoNCE pulls the positive pair together and pushes negatives apart in cosine similarity, usually with a temperature. SimCLR uses a large batch so negatives come from the batch itself; MoCo keeps a queue (a moving dictionary) of past embeddings with a momentum encoder, so it can have many negatives without a huge batch.

**Where it lives:** [t283 · Self-supervised](../parts/07-computer-vision.html#t283)

**Q45 · concept.** BYOL works without negative pairs. Why does it not collapse to a constant embedding?

**Model answer.** A student network predicts the output of a teacher that is an exponential moving average of the student, on a different augmented view. The asymmetry does the work: a predictor head on the student side, a stop-gradient on the teacher side, and the slowly moving teacher as a stable target. Without negatives there is no explicit repulsion, but the predictor/EMA/stop-grad combination has been shown empirically to prevent collapse; SimSiam shows the predictor plus stop-gradient alone can be enough.

**Where it lives:** [t283 · Self-supervised](../parts/07-computer-vision.html#t283)

**Q46 · concept.** How does MAE work, and why can it mask so much?

**Model answer.** It masks a high fraction of image patches (75% in the paper), encodes only the visible patches, and a lightweight decoder reconstructs pixel values for masked patches; the loss is computed only on masked patches. Images are spatially redundant, so a high ratio is still solvable and makes the task non-trivial, while the asymmetric encoder keeps compute low because it processes a quarter of the tokens. That forces the model to learn semantic structure rather than copying neighboring pixels.

**Where it lives:** [t283 · Self-supervised](../parts/07-computer-vision.html#t283)

**Q47 · concept.** Explain CLIP's training objective and its zero-shot classifier. What does SigLIP change?

**Model answer.** CLIP has an image encoder and a text encoder trained on 400M image-caption pairs; in a batch of N pairs it computes the N×N cosine similarity matrix and applies symmetric cross-entropy, matching each image to its caption and each caption to its image. For zero-shot classification, embed the image and a set of prompts ("a photo of a cardinal"), normalize, and take the highest cosine similarity; averaging several prompt templates helps because training data was captions, not single words. SigLIP replaces the global softmax with a pairwise sigmoid loss, which does not need all-pairs normalization and scales better with batch size.

**Where it lives:** [t284 · Language-supervised](../parts/07-computer-vision.html#t284)

**Q48 · concept.** How is DINOv2 trained, and why are its frozen features often better than CLIP's for dense tasks?

**Model answer.** It uses self-distillation with a student and an EMA teacher on multiple augmented views, plus centering and sharpening to avoid collapse, trained on a curated 142M-image dataset with no labels. CLIP aligns an image with a caption, so its features are tuned for "what is in this image"; DINOv2 enforces consistency across spatial crops, which preserves fine-grained "where" information. Freeze the backbone and a linear head already does well on classification, segmentation, depth and retrieval, which is why it is a strong default feature extractor.

**Where it lives:** [t283 · Self-supervised](../parts/07-computer-vision.html#t283)

**Q49 · concept.** What is the foundation-model paradigm, and how does the adaptation interface differ from classic supervised learning?

**Model answer.** One large model is pretrained on broad data, then adapted to many tasks instead of training a new model per task. The interface shifts from a fixed label head to prompts, linear probes, few-shot examples or light fine-tuning. Vision examples are CLIP for open-vocabulary classification, SAM for prompted segmentation and DINOv2 for general features; the engineering question moves from "how do I train it" to "which pretrained model, which adaptation, and how do I evaluate it."

**Where it lives:** [t285 · The foundation-model paradigm](../parts/07-computer-vision.html#t285)

**Q50 · concept.** You have a new 5,000-image labeled dataset. How do you evaluate a pretrained backbone fairly?

**Model answer.** First freeze the backbone and train a linear probe, then a small MLP head; also try k-nearest-neighbor for a no-training sanity number. Compare against training from scratch and against the current production model on the same splits. Only then try fine-tuning with a small learning rate, and keep the probe result as the baseline so you can tell whether unfreezing actually helped. Report per-class and per-size metrics, not just top-1.

**Where it lives:** [t285 · The foundation-model paradigm](../parts/07-computer-vision.html#t285)

## 7. Beyond the Single Image — Motion, Video & 3D

Long read for this section: [Nice to know: CNNs & Computer Vision](../notes/cnns-computer-vision-nice-to-know-cnns-computer-vision.html)

**Q51 · concept.** What is optical flow, what assumptions do classical methods make, and how does RAFT differ?

**Model answer.** Optical flow is a dense field `(dx, dy)` per pixel describing where each point moved between two frames. Classical Lucas-Kanade and Farnebäck assume brightness constancy and local smoothness, which breaks on large motion, occlusion and textureless regions. RAFT runs a shared CNN on both frames, builds an all-pairs correlation volume (H×W×H×W), and iteratively refines a flow estimate with a ConvGRU that looks up the current estimate in the volume; 12–32 iterations handle large motion far better than a single pass.

**Where it lives:** [t286 · Motion, tracking & pose](../parts/07-computer-vision.html#t286)

**Q52 · concept.** Explain tracking-by-detection and how SORT, DeepSORT and ByteTrack differ.

**Model answer.** Run a detector on each frame, then link detections into identities across frames. SORT predicts each track's next position with a Kalman filter and matches predictions to detections with the Hungarian algorithm, using position only; it loses identity through occlusion. DeepSORT adds an appearance embedding from a small CNN, so it can re-find an object after a gap, at extra latency. ByteTrack keeps low-confidence detections that other trackers discard and matches them in a second round, which maintains identity for partially occluded objects without an appearance network.

**Where it lives:** [t286 · Motion, tracking & pose](../parts/07-computer-vision.html#t286)

**Q53 · concept.** Compare top-down and bottom-up pose estimation, naming a model for each.

**Model answer.** Top-down first detects each individual, crops the box, then runs a keypoint network per crop; HRNet is the standard, keeping high-resolution features through the whole network for precise joints. It is accurate per individual but cost grows with the number of people. Bottom-up detects all keypoints in one pass and groups them afterwards; OpenPose uses Part Affinity Fields to encode which joints connect. Cost is constant in crowd size but grouping struggles when bodies overlap. Use top-down for a few subjects, bottom-up for crowds.

**Where it lives:** [t286 · Motion, tracking & pose](../parts/07-computer-vision.html#t286)

**Q54 · concept.** How do 3D convolutions, two-stream networks and video transformers model time, and what does VideoMAE add?

**Model answer.** 3D convolution adds a time axis to the kernel (3×3×3 sees three frames), as in C3D, and I3D inflates pretrained 2D filters along time. Two-stream runs an RGB appearance CNN and a precomputed optical-flow CNN and fuses them. Video transformers, such as TimeSformer and ViViT, patchify frames and factor attention over space and time, relating distant frames directly. A 3D kernel sees only a few frames while a 5-second action at 30 FPS spans 150; VideoMAE adds self-supervised pretraining by masking 90% of video patches, which works because neighboring frames are highly redundant.

**Where it lives:** [t287 · Video understanding](../parts/07-computer-vision.html#t287)

**Q55 · concept.** How do you feed an unordered point cloud to a network, and why is PointNet's design permutation-invariant?

**Model answer.** A point cloud is a set of `(x, y, z)` points with no canonical order, so the network must satisfy `f(π(P)) = f(P)` for any permutation π. PointNet applies a shared MLP per point, then a symmetric aggregation (max pooling) across points; the max is permutation-invariant, and the per-point features capture local geometry. Voxel methods instead rasterize points onto a regular grid and use 3D convolutions, trading quantization error and memory for regular structure.

**Where it lives:** [t288 · 3D vision](../parts/07-computer-vision.html#t288)

**Q56 · concept.** Compare NeRF and 3D Gaussian Splatting, and give the stereo depth formula.

**Model answer.** NeRF represents a scene as an MLP mapping `(x, y, z, θ, φ)` to color and density, rendered by sampling hundreds of points per ray and compositing; quality is high but rendering takes seconds. Gaussian Splatting stores millions of 3D ellipsoids with position, shape, color and opacity, projects and alpha-composites them, and renders at 60+ FPS, at the cost of memory and storage. For stereo, disparity `d = x_left − x_right` and depth `z = f·B/d`, where `f` is focal length and `B` the baseline; monocular depth is only up to scale.

**Where it lives:** [t288 · 3D vision](../parts/07-computer-vision.html#t288)

## 8. Interpretability & Robustness

Long read for this section: [Interpretability & Visualization](../notes/interpretability-visualization.html)

```mermaid
flowchart TD
  Q["what do you need to know?"] --> P["which pixels? -> saliency, SmoothGrad, IG"]
  Q --> R["which region? -> Grad-CAM, occlusion"]
  Q --> C["which concept? -> TCAV"]
  Q --> T["can I trust it? -> randomize weights, cross-check two methods"]
```

**Q57 · concept.** Raw saliency maps are noisy. What do SmoothGrad and Integrated Gradients each do about it, and which axioms does IG satisfy?

**Model answer.** Saliency is `|∂score/∂x|`; gradients are local, so a single map looks like speckle. SmoothGrad averages maps over many copies of the input with Gaussian noise (50 copies, noise ≈ 0.15), so uncorrelated speckle cancels and consistent regions survive. Integrated Gradients averages gradients along a straight path from a baseline `x'` to the input, then multiplies by `(x − x')`; it satisfies sensitivity and implementation invariance, and completeness means attributions sum to `F(x) − F(x')`. The baseline is not a detail: a black baseline can be wrong for X-rays or dermoscopy, where dark pixels carry meaning.

**Where it lives:** [t292 · Attributing a prediction to pixels](../parts/07-computer-vision.html#t292)

**Q58 · concept.** Give the Grad-CAM recipe and its main limitation.

**Model answer.** Hook the last convolutional layer to get activations `A` (e.g. `2048×7×7`) and gradients of the class score. Global-average the gradients over spatial positions to get one weight per channel, `α_k = mean(∂y/∂A_k)`. Compute `L = ReLU(Σ_k α_k·A_k)`, then upsample to input size and overlay. The ReLU keeps only features that positively support the class. The limitation is resolution: a 7×7 map tells you "upper-left quadrant," not which 20 pixels, so use it to find regions and IG or occlusion to refine.

**Where it lives:** [t292 · Attributing a prediction to pixels](../parts/07-computer-vision.html#t292)

**Q59 · concept.** What is the weight-randomization sanity check, and what did it reveal about Guided Backpropagation?

**Model answer.** Take a trained model, randomize its weights, and rerun the attribution method. A trustworthy method should change dramatically, because the learned reasoning is gone. Guided Backpropagation produced nearly identical sharp maps before and after randomization, meaning it was mostly doing edge detection on the input, not explaining the model. Grad-CAM did change, though sometimes less than expected. The practical rule: never trust one attribution method; cross-check two, such as Grad-CAM and occlusion.

**Where it lives:** [t293 · Trusting the explanations](../parts/07-computer-vision.html#t293)

**Q60 · concept.** What is an adversarial example, write the FGSM update, and what is the robustness-accuracy trade-off?

**Model answer.** A small, often imperceptible input perturbation flips the prediction: `x_adv = x + ε·sign(∇_x L(f(x), y))`, the fast gradient sign method, which takes one step in the direction that most increases the loss under an `ℓ∞` budget. Perturbations often transfer between models. Adversarial training (include such examples in training) improves robustness but usually lowers clean accuracy and is expensive, and robustness is typically specific to the attack and budget you trained on.

**Where it lives:** [t293 · Trusting the explanations](../parts/07-computer-vision.html#t293)

**Q61 · concept.** How does TCAV test whether a model uses a human concept, and what does it not prove?

**Model answer.** Collect activations for concept examples (say "striped") and random counterexamples, train a linear classifier to get a concept activation vector (CAV), then take the directional derivative of each class logit along that CAV. The TCAV score is the fraction of class examples with a positive derivative, significantly above the 0.5 chance baseline. It shows the concept direction influences predictions, not that the model is causally using it, and it depends on the chosen examples, the layer and the linearity assumption.

**Where it lives:** [t292 · Attributing a prediction to pixels](../parts/07-computer-vision.html#t292)

**Q62 · system design.** A dermoscopy model reports 99% accuracy. How do you decide whether to trust it before deployment?

**Model answer.** Treat 99% as an alarm, not a win. Run Grad-CAM over 50–100 correctly classified images and look for heat on rulers, watermarks or vignette rather than the lesion; a wolf-versus-husky shortcut (snow) is the classic failure. Cross-check with occlusion, which is harder to fool, and audit the data for source leakage between hospitals. Check per-class performance and skin-tone subgroups with TCAV, re-evaluate on a hospital not in training, and only deploy behind a monitoring gate with a human review path.

**Where it lives:** [t293 · Trusting the explanations](../parts/07-computer-vision.html#t293)

## 9. Shipping Vision Models

**Q63 · system design.** How do you spend a 33 ms budget for 30 FPS?

**Model answer.** Write down the pipeline: decode and resize, preprocess, backbone, neck, head, NMS, tracking, postprocess. Measure each stage's p50 and p95 on the target device. Convolution FLOPs scale with `H·W·K²·C_in·C_out`, so resolution and channel width are the first levers; batch 1 is usually right for latency even if throughput favors larger batches. Use TensorRT or ONNX Runtime with FP16, keep NMS cheap with a score floor, and reserve headroom for the OS and network jitter.

**Where it lives:** [t294 · Efficient inference](../parts/07-computer-vision.html#t294)

**Q64 · concept.** Post-training quantization versus quantization-aware training: what is the difference, and what usually breaks?

**Model answer.** PTQ quantizes a trained model using a calibration set to choose activation ranges, and is fast but can lose accuracy, especially on detection heads and the first and last layers. QAT simulates quantization in the forward pass during fine-tuning, so the weights adapt to the rounding, usually recovering most of the gap at the cost of a training run. Per-channel weight quantization, keeping sensitive layers in higher precision and checking calibration-set coverage usually matter more than the nominal bit width.

**Where it lives:** [t294 · Efficient inference](../parts/07-computer-vision.html#t294)

**Q65 · system design.** What changes when inference becomes a stream instead of single images?

**Model answer.** You gain a temporal prior and a latency constraint. Sample frames (every Nth) if the model cannot keep up, feed a tracker so identities persist between detections, and smooth or vote predictions over time to remove flicker. Handle backpressure: if the queue grows, drop stale frames instead of processing old ones, because a late answer is worthless. Measure end-to-end age, not just model time, and keep temporal consistency as a metric alongside per-frame mAP.

**Where it lives:** [t295 · Production systems](../parts/07-computer-vision.html#t295)

**Q66 · system design.** What would you monitor after deploying a vision model?

**Model answer.** Input drift (brightness, blur, camera angle, new scene types), prediction drift (confidence distribution, class mix, box size distribution), and the true delayed labels when annotations arrive. Track calibration, not just accuracy, and keep per-class and small-object breakdowns. Run shadow mode before a full rollout, then a canary or A/B test with guardrail metrics such as mAP, false positives per 1,000 frames and p95 latency. Close the loop with an annotation pipeline for flagged low-confidence or out-of-distribution frames.

**Where it lives:** [t295 · Production systems](../parts/07-computer-vision.html#t295)

**Q67 · concept.** You must run a detector on a phone or a Jetson. What dominates the decision?

**Model answer.** Memory bandwidth, power and thermal limits dominate more than raw FLOPs. Pick a mobile-friendly backbone (MobileNet-style depthwise blocks, EfficientNet-lite, or a small YOLO), export through the platform runtime (CoreML, TFLite, TensorRT), and use the precision the accelerator actually supports well. Measure sustained FPS after warm-up, not a burst number, and watch for thermal throttling. Batching helps throughput but adds latency, and input resolution usually buys more accuracy per millisecond than a wider backbone.

**Where it lives:** [t295 · Production systems](../parts/07-computer-vision.html#t295)
