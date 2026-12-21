# 265 — Plug-in modules

**Part:** 07 Computer Vision > Backbones — the Architecture Lineage
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers → source notes → report

## What a plug-in module is

A plug-in module is a small block that wraps or replaces one layer inside an existing backbone while keeping its input and output contract: same tensor rank, usually the same spatial size and channel count. You can drop it into ResNet, MobileNet, a detector trunk or a segmentation head without redesigning the network, train it end to end, and remove it again. The point is leverage: a few extra parameters and a few percent more compute buy a consistent accuracy gain, and the gain stacks on top of whatever else the architecture already does.

Two families dominate the idea in vision:

- **Reweight what is already computed.** The module looks at the feature map, decides which channels or which pixels matter, and multiplies. Squeeze-and-Excitation (SE) is the canonical example, followed by CBAM and ECA.
- **Change where features are sampled.** The module moves the sampling grid of the convolution itself, learning offsets from the input. Deformable convolution is the canonical example, extended by DCNv2, DCNv3 and deformable attention.

The first family is cheap and deployment-friendly but cannot fix geometric misalignment. The second can align to object shape but costs more and is harder to run fast. That trade-off is the whole story of this topic.

## Squeeze-and-Excitation blocks

Paper: Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu, *Squeeze-and-Excitation Networks*, CVPR 2018 / TPAMI 2019 (https://arxiv.org/abs/1709.01507). Code: https://github.com/hujie-frank/SENet.

### The setup

Take a normal convolution `F_tr` that maps an input `X` of shape `H' × W' × C'` to a feature map `U` of shape `H × W × C`. An SE block is inserted right after that convolution (after the non-linearity, in practice) and produces `X̃`, the recalibrated version of `U`. Nothing about the convolution changes. The SE block only learns a per-input set of channel weights.

### Squeeze: one number per channel

The first step is global average pooling over the spatial dimensions:

```
z_c = (1 / (H·W)) · Σ_i Σ_j u_c(i, j)
```

`z` is a vector of length `C`. Each entry summarizes how strongly channel `c` fired anywhere in the image. This is the "squeeze": it collapses `H × W` into one scalar so every later layer can use information from the whole receptive field, not just the local patch the convolution saw.

The authors tried global max pooling too. Average pooling won slightly (22.28 vs 22.57 top-1 error on SE-ResNet-50), and both worked, so the choice is not fragile.

### Excitation: a tiny gating network

The squeezed vector goes through a two-layer bottleneck:

```
s = σ(W2 · δ(W1 · z))
```

with `W1` of shape `C/r × C`, `W2` of shape `C × C/r`, `δ` = ReLU and `σ` = sigmoid. `r` is the reduction ratio, 16 by default. The bottleneck is deliberate: a single linear layer could only learn a fixed linear reweighting, while the ReLU in between lets the gate model non-linear interactions between channels. The sigmoid keeps each weight in `(0, 1)` and, unlike softmax, allows many channels to be active at once.

For `C = 256` and `r = 16` the shapes are `256 → 16 → 256`. That is 8,192 weights in total, about 0.03M, versus 65,536 for a full `256 × 256` channel mix.

### Scale: multiply back

```
x̃_c = s_c · u_c
```

The gate is broadcast over the spatial dimensions and multiplies each channel map. This is the only place the block touches the main tensor, so the block is trivially insertable anywhere.

### Parameter count

Only the two fully connected layers add parameters:

```
2/r · Σ_s N_s · C_s²
```

where `s` runs over stages, `N_s` is the number of repeated blocks in a stage and `C_s` the stage's channel width. For SE-ResNet-50 this is about 2.5M extra parameters on top of 25M, roughly 10%. The last stage dominates because `C_s` is largest there. Dropping SE from that stage costs under 0.1% top-5 error and cuts the increase to about 4%, which matters on small devices.

Compute grows far less: 3.86 → 3.87 GFLOPs on ResNet-50 (0.26%). Wall-clock is less free: one forward+backward pass with batch 256 took 190 ms for ResNet-50 and 209 ms for SE-ResNet-50 on eight Titan X GPUs; CPU inference at 224×224 went from 164 to 167 ms. Global pooling forces a synchronization, which is why the FLOP number undersells the latency.

### Where to put it

In a ResNet block, SE goes on the non-identity branch, before the addition with the shortcut. In an Inception module it goes after the module's output. In a MobileNet/EfficientNet inverted-residual block it sits between the depthwise convolution and the projection, which is how torchvision's `MBConv` uses it (https://github.com/pytorch/vision/blob/main/torchvision/models/efficientnet.py). torchvision exposes the block directly as `torchvision.ops.SqueezeExcitation` (https://pytorch.org/vision/stable/ops.html).

The ablation over stages (SE in stage 2 only, 3 only, 4 only, or all) showed gains from every placement, with stage 4 giving most of the single-stage benefit and all stages the best result.

### What the ablations say

- **Reduction ratio:** `r = 16` is the sweet spot (22.28 top-1 error). `r = 2` reaches 22.29 with 45.7M parameters instead of 28.1M: no accuracy for four times the parameters. `r = 32` drops to 22.72.
- **Excitation non-linearity:** sigmoid 22.28, tanh 23.00, ReLU 23.47. With ReLU the block is worse than the plain ResNet-50 baseline (23.30). The gate must be able to suppress channels, and ReLU cannot output a zero gate.
- **Squeeze operator:** average 22.28, max 22.57.
- **Bias:** removing the FC biases helped on ResNet.

### Results

ImageNet validation, single crop (SE paper Table II):

| model | top-1 err | top-5 err |
|---|---|---|
| ResNet-50 | 24.80 | 7.48 |
| SE-ResNet-50 | 23.29 | 6.62 |
| ResNet-101 | 23.17 | 6.52 |
| SE-ResNet-101 | 22.38 | 6.07 |
| ResNet-152 | 22.42 | 6.34 |
| SE-ResNet-152 | 21.57 | 5.73 |
| SE-ResNeXt-50 | 21.10 | 5.49 |
| SE-ResNeXt-101 | 20.70 | 5.01 |

SE-ResNet-50 beats ResNet-50 by 1.51 top-1 points and comes close to ResNet-101 (22.38 vs 23.17) at half the compute. SE-ResNeXt-101 at 20.70 beats the much larger ResNeXt-101 baseline. The ensemble entry won ILSVRC 2017 with 2.251% top-5 error, about 25% relative better than the 2016 winner; SENet-154 alone reaches 18.68% top-1 / 4.47% top-5 at a 224 crop and 16.88 / 3.58 at 320.

The gain is not ImageNet-specific:

- CIFAR-10: ResNet-110 6.37 → 5.21, ResNet-164 5.46 → 4.39.
- CIFAR-100: ResNet-110 26.88 → 23.85.
- Places365: SE-ResNet-152 11.01 top-5 vs ResNet-152 11.61.
- COCO detection with Faster R-CNN: ResNet-50 38.0 → 40.4 AP, ResNet-101 39.9 → 41.9 AP.
- MobileNet: 28.4 → 25.3 top-1 with 4.2M → 4.7M parameters; ShuffleNet 32.6 → 31.0.

### Why it works

The gate is a self-attention over channels: a global summary of the image decides, per channel, how much to keep. Early layers learn class-agnostic emphasis (edges, textures); later layers become class-specific. Because the decision is conditioned on the input, the same filter can be amplified for one image and suppressed for another, something a plain convolution cannot do.

It is not a fix for spatial misalignment. SE cannot move a feature; it can only rescale it. If the object is rotated or the receptive field is in the wrong place, SE helps less than a sampling module.

### Descendants

- **CBAM** (Woo et al., ECCV 2018, https://arxiv.org/abs/1807.06521): channel attention with both average and max pooling through a shared MLP (r = 16), summed and sigmoided, followed by spatial attention: channel-wise average and max maps concatenated and passed through a 7×7 convolution. Sequential channel-first beat parallel. ResNet-50 top-1 error 24.56 → 22.66 (SE: 23.14), with 28.09M parameters and 3.864 GFLOPs; COCO detection mAP@[.5,.95] 27.0 → 28.1.
- **ECA** (Wang et al., CVPR 2020, https://arxiv.org/abs/1910.03151): drops the bottleneck entirely and learns cross-channel interaction with a 1D convolution whose kernel size adapts to the channel count. On ResNet-50 that is 80 parameters and 4.7e-4 GFLOPs against a 24.37M-parameter, 3.86-GFLOP backbone, with a claimed >2% top-1 gain. The paper's argument: dimensionality reduction hurts channel attention, and local cross-channel interaction is enough.
- SE also became a standard part of mobile inverted-residual blocks (EfficientNet-style `MBConv` in torchvision).

## Deformable convolutions

Paper: Jifeng Dai, Haozhi Qi, Yuwen Xiong, Yi Li, Guodong Zhang, Han Hu, Yichen Wei, *Deformable Convolutional Networks*, ICCV 2017 (https://arxiv.org/abs/1703.06211). Code: https://github.com/msracver/Deformable-ConvNets.

### Why a fixed grid is a limitation

A standard convolution samples a fixed grid `R` around each output location. For a 3×3 kernel with dilation 1:

```
R = {(-1,-1), (-1,0), ..., (0,1), (1,1)}
```

so every output pixel looks at exactly the same nine relative positions. That is a strong prior: it matches translation-equivariance but not rotation, scale or non-rigid deformation. CNNs compensate with data augmentation and big capacity, but the sampling geometry itself never adapts. The receptive field of every unit in a layer is also identical, even though different locations may cover objects of different sizes.

### The equation

Deformable convolution augments each grid point with a learned 2D offset `Δp_n`:

```
y(p0) = Σ_{pn ∈ R} w(pn) · x(p0 + pn + Δpn)
```

For a 3×3 kernel, `N = 9` sampling points and therefore `2N = 18` offset values per output location. The offsets are not supervised. They are produced by another convolution applied to the same input feature map, with the same kernel size and dilation as the main convolution, and trained by backpropagation through the sampling operation. The offset branch's weights are initialized to zero, so at the start `Δp = 0` and the layer is exactly a regular convolution. Training then bends it away.

This is a generalization of atrous/dilated convolution: dilation is a fixed offset pattern, deformable offsets are learned and input-dependent. In the paper's terms, the learned offsets give an adaptive receptive field: measured "effective dilation" (mean distance between adjacent sampling points) on R-FCN's last three deformable layers grew with object size, from about 5.3 for small objects to 8.4 for large ones at res5c, while background sat at 6.2. The filter really does stretch over bigger objects.

### Bilinear sampling

`p0 + pn + Δpn` is usually fractional, so the feature value there is interpolated from the four nearest integer locations:

```
x(p) = Σ_q G(q, p) · x(q)
G(q, p) = g(qx, px) · g(qy, py)
g(a, b) = max(0, 1 - |a - b|)
```

Only a few `q` have non-zero weight, so this is cheap. The gradient with respect to `Δp` flows through `G`, which is how the offsets learn. The gradient with respect to the input is the usual convolution gradient scattered back through the same weights.

Deformable RoI pooling applies the same idea to the bins of a region proposal: each bin gets an offset, predicted from the pooled features and scaled by the RoI's width and height with a factor `γ = 0.1` so learning is invariant to RoI size.

### Results (DCNv1)

PASCAL VOC (Table 1 and Table 3 of the paper), ResNet-101:

| task | plain | deformable |
|---|---|---|
| DeepLab, mIoU@V | 69.7 | 75.2 |
| class-aware RPN, mAP@0.5 | 68.0 | 74.5 |
| Faster R-CNN, mAP@0.5 / @0.7 | 78.1 / 62.1 | 78.6 / 63.3 |
| R-FCN, mAP@0.5 / @0.7 | 80.0 / 61.8 | 81.4 / 64.7 |
| R-FCN + deformable conv & RoI pooling | — | 82.6 / 68.5 |

COCO test-dev: Faster R-CNN 29.4 → 33.1 AP, R-FCN 30.8 → 34.5 AP, class-aware RPN 23.2 → 25.8 AP. The parameter cost is small (DeepLab 46.0 → 46.1M, Faster R-CNN 58.3 → 59.9M), but the runtime is not negligible: net forward for Faster R-CNN went 0.147 → 0.192 s on a K40.

Three deformable layers was the default trade-off. More layers kept helping on segmentation and RPN but saturated quickly elsewhere.

### DCNv2: modulation and more layers

Paper: Xizhou Zhu, Han Hu, Stephen Lin, Jifeng Dai, *Deformable ConvNets v2: More Deformable, Better Results*, CVPR 2019 (https://arxiv.org/abs/1811.11168).

DCNv1's sampling support follows the object but can spill into background. DCNv2 adds a second, learned scalar per sampling point:

```
y(p) = Σ_k w_k · x(p + p_k + Δp_k) · Δm_k
```

`Δm_k` is a modulation scalar in `[0, 1]`, produced by a sigmoid from the same offset branch. The branch now outputs `3K` channels: `2K` offsets and `K` masks. The mask lets the layer down-weight or zero a sample it considers irrelevant, which is a soft, content-adaptive version of the sampling mask. The mask branch is zero-initialized, so `Δm` starts at 0.5, and its learning rate is 0.1× the base.

DCNv2 also stacks deformable layers through conv3–conv5 (12 layers in ResNet-50) instead of three layers in conv5, and adds an auxiliary R-CNN feature-mimicking loss that pushes the detector's RoI features toward features from a cropped-image R-CNN teacher. The mimicking loss is applied to positive RoIs only; on background RoIs more context is useful.

COCO 2017 val, shorter side 1000 (Faster R-CNN + ResNet-50): plain aligned RoI pooling 34.7 AP; DCNv1 38.0; DCNv2 deformable conv3-5 + deformable pooling 41.0; with modulation 41.7. Adding feature mimicking reaches 43.1. COCO test-dev Faster R-CNN: 35.1 regular → 38.4 DCNv1 → 43.3 DCNv2 on ResNet-50; 44.8 on ResNet-101 and 45.3 on ResNeXt-101. Mask R-CNN: 37.0/32.4 box/mask regular → 44.5/38.4 DCNv2 on ResNet-50.

ImageNet classification also benefits: ResNet-50 76.5 → 78.2 top-1 with DCNv2, for 26.6M → 27.4M parameters.

### DCNv3: groups, softmax and shared weights

Paper: Wenhai Wang et al., *InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions*, CVPR 2023 (https://arxiv.org/abs/2211.05778).

DCNv3 is DCNv2 adapted for foundation-model scale:

1. **Share projection weights across sampling points.** A regular 3×3 conv has nine independent linear projections; DCNv2 inherits that, so parameters and memory grow with `K`. DCNv3 splits the work into a depthwise part (the per-point modulation scalar `m_gk`) and one shared pointwise projection `w_g`, like a separable convolution.
2. **Multi-group aggregation.** Split channels into `G` groups, each with its own offsets and modulation, so different groups can attend to different regions, analogous to attention heads.
3. **Softmax over sampling points.** Instead of per-point sigmoid, normalize `m_gk` with softmax over the `K` points, so the modulation weights sum to 1 and gradients stay stable at scale.

Ablation on InternImage-T (ImageNet top-1 / COCO box AP): full DCNv3 83.5 / 47.2; no weight sharing 83.6 / 47.4 but 66.1% more parameters; no multi-group 82.3 / 43.8; sigmoid instead of softmax collapses to 65.7 / 38.7. At the H scale, sharing saves 42.0% of parameters and 84.2% of GPU memory per image.

InternImage scales to 1.08B parameters and reaches 89.6% top-1 at a 640 input (88.9% at 224), and with a DINO head 65.4 box AP on COCO test-dev. The paper's conclusion is explicit that latency of DCN-based operators remains an issue for high-speed downstream deployment.

### Deformable attention

The sampling idea escaped convolution. Deformable DETR (Zhu et al., ICLR 2021, https://arxiv.org/abs/2010.04159) replaces dense attention over feature-map pixels with attention over a small set of learned sampling points around a reference point:

```
DeformAttn(zq, pq, x) = Σ_m W_m [ Σ_k A_mqk · W'_m x(pq + Δp_mqk) ]
```

`K` is small (4 in the paper), `M = 8` heads, and the module extends naturally to `L` feature levels, sampling `L·K` points. Offsets and attention weights both come from a linear projection of the query. Complexity becomes linear in the feature-map size instead of quadratic. With `L = 1`, `K = 1` and `W'` the identity, it degenerates exactly to deformable convolution.

Deformable DETR reaches 43.8 AP on COCO val after 50 epochs, against 36.2 AP for DETR-DC5+ at 50 epochs and 43.3 AP for DETR at 500 epochs: about 10× fewer training epochs, and much better small-object AP (26.4 vs 16.3).

## Side by side

| | SE (and CBAM/ECA) | Deformable convolution |
|---|---|---|
| What changes | channel (and spatial) weights | sampling locations (and weights) |
| Output shape | identical | identical |
| Extra parameters | `2C²/r` per block, ~10% on ResNet-50 | one 3×3 conv per deformable layer, ~1-3% |
| Extra compute | ~0.3% FLOPs, real latency from global pooling | more: irregular memory access, 20-30% slower in DCNv1 |
| Learns | what to emphasize | where to look |
| Fixes misalignment | no | yes |
| Hardware friendliness | high, easy to fuse/export | lower; custom op, latency-sensitive |
| Typical use | classification, detection trunks, mobile blocks | detection, segmentation, dense prediction |

The two compose. SE sits on channels of a feature map; deformable conv changes how that feature map is produced. Detectors such as TSD used SENet-154 with DCN, and Deformable DETR uses both deformable attention and a DCN backbone.

## Practical notes

- **Zero-init the offset branch.** Both DCNv1 and DCNv2 do. It makes the layer start as a regular convolution, which stabilizes fine-tuning from pretrained weights.
- **Lower learning rate for the new branch.** DCNv2 uses 0.1×; DCNv1 uses `β = 1` by default and 0.01 for the Faster R-CNN fc layers.
- **Boundary handling matters.** The official DCNv2 operator notes that an earlier version mishandled sampling outside the image boundary, which could hurt ImageNet accuracy (https://github.com/msracver/Deformable-ConvNets).
- **torchvision has both ops.** `torchvision.ops.deform_conv2d` takes `offset` of shape `(B, 2·kh·kw, Hout, Wout)` and an optional `mask` of shape `(B, kh·kw, Hout, Wout)`; with `mask=None` it is DCNv1, with a mask it is DCNv2 (https://pytorch.org/vision/stable/generated/torchvision.ops.deform_conv2d.html). `torchvision.ops.SqueezeExcitation` is the SE block.
- **SE gotchas.** Use sigmoid, not ReLU, in the gate; keep the reduction ratio around 16; don't bother putting SE on the last stage if parameters are tight; max pooling is a fine alternative to average.
- **Don't expect deformable conv to be free.** It is a custom CUDA op; check that your export path (ONNX/TensorRT/Metal) supports it before committing, and benchmark latency, not only FLOPs.

## Sources

- Hu, Shen, Albanie, Sun, Wu. *Squeeze-and-Excitation Networks.* arXiv:1709.01507 (CVPR 2018; TPAMI 2019). https://arxiv.org/abs/1709.01507
- Woo, Park, Lee, Kweon. *CBAM: Convolutional Block Attention Module.* arXiv:1807.06521 (ECCV 2018). https://arxiv.org/abs/1807.06521
- Wang, Wu, Zhu, Li, Zuo, Hu. *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks.* arXiv:1910.03151 (CVPR 2020). https://arxiv.org/abs/1910.03151
- Dai, Qi, Xiong, Li, Zhang, Hu, Wei. *Deformable Convolutional Networks.* arXiv:1703.06211 (ICCV 2017). https://arxiv.org/abs/1703.06211
- Zhu, Hu, Lin, Dai. *Deformable ConvNets v2: More Deformable, Better Results.* arXiv:1811.11168 (CVPR 2019). https://arxiv.org/abs/1811.11168
- Wang et al. *InternImage: Exploring Large-Scale Vision Foundation Models with Deformable Convolutions.* arXiv:2211.05778 (CVPR 2023). https://arxiv.org/abs/2211.05778
- Zhu, Su, Lu, Li, Wang, Dai. *Deformable DETR: Deformable Transformers for End-to-End Object Detection.* arXiv:2010.04159 (ICLR 2021). https://arxiv.org/abs/2010.04159
- PyTorch Vision operators: `SqueezeExcitation`, `deform_conv2d`. https://pytorch.org/vision/stable/ops.html
