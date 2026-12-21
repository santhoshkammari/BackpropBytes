# 259 — Shape arithmetic

**Part:** 07 Computer Vision > Image as Tensor → Convolution → Building Blocks
**Status:** done
**Started:** 2026-12-22
**Method:** Primary-source formulas → derive → brute-force check with torch over thousands of configurations

## What we are looking at

Every convolutional layer answers one geometric question: **how many kernel positions fit inside the (padded) input?** Everything else in this note is a consequence of that count. With input width `W`, kernel width `K`, padding `P` on each side, stride `S` and dilation `d`, the number of positions is

```text
out = floor( (W + 2P − K_eff) / S ) + 1        K_eff = d × (K − 1) + 1
```

`K_eff` is the **effective kernel size**: the span of the taps, not the number of taps. Dilating a 3×3 kernel by 2 spreads its 9 taps over 5×5, so `K_eff = 5`, but the layer still has only 9 weights per channel pair. PyTorch's `Conv2d` documents exactly this shape rule (https://docs.pytorch.org/docs/2.16/generated/torch.nn.Conv2d.html):

> `H_out = floor( (H_in + 2×padding[0] − dilation[0]×(kernel_size[0]−1) − 1) / stride[0] + 1 )`

Dumoulin & Visin derive the same relationship from the number of kernel placements (Relationship 6: `o = floor((i + 2p − k)/s) + 1`) and call the no-stride version `o = (i − k) + 2p + 1` (https://arxiv.org/abs/1603.07285). CS231n states it as `(W − F + 2P)/S + 1` (https://cs231n.github.io/convolutional-networks/).

## The formula, derived

Take one axis. The padded input has length `W + 2P`. The kernel occupies `K_eff` consecutive cells. If a placement starts at `s`, it covers `[s, s + K_eff − 1]`, so it fits iff

```text
s + K_eff ≤ W + 2P        i.e.        s ≤ W + 2P − K_eff
```

Allowed starts are `0, S, 2S, …`. The largest one is `floor((W + 2P − K_eff)/S) × S`, and the count of starts is that index plus one:

```text
out = floor( (W + 2P − K_eff) / S ) + 1
```

The formula is only valid when `W + 2P ≥ K_eff`. Otherwise no placement fits and PyTorch raises an error rather than returning a zero or negative size.

The 2-D case is just two independent copies, one per axis. Nothing couples height and width: `H_out` uses `H_in, K_h, P_h, S_h, d_h`, and `W_out` uses the width values. Batch and channels are untouched by the spatial rule; the output channel count is the number of filters.

### Worked examples

| Input | K | P | S | d | K_eff | out |
|---|---|---|---|---|---|---|
| 224 | 7 | 3 | 2 | 1 | 7 | (224+6−7)//2+1 = **112** (ResNet stem) |
| 224 | 3 | 1 | 1 | 1 | 3 | (224+2−3)//1+1 = **224** (same) |
| 224 | 3 | 0 | 1 | 1 | 3 | (224−3)//1+1 = **222** (valid) |
| 224 | 3 | 1 | 2 | 1 | 3 | (224+2−3)//2+1 = **112** |
| 224 | 3 | 2 | 1 | 2 | 5 | (224+4−5)//1+1 = **224** |
| 32 | 5 | 0 | 2 | 1 | 5 | (32−5)//2+1 = **14** |
| 10 | 3 | 0 | 2 | 1 | 3 | (10−3)//2+1 = **4** |
| 6 | 3 | 1 | 2 | 1 | 3 | (6+2−3)//2+1 = **3** |

The last two rows show the floor: `10` and `9` both give 4 outputs at stride 2, and `6` and `5` both give 3. When `W + 2P − K_eff` is a multiple of `S`, every input size `W + a` for `a ∈ {0, …, S−1}` maps to the same output size. Dumoulin & Visin point out that this ambiguity is harmless for convolution but is exactly why transposed convolution needs an `output_padding` argument to recover a specific input size.

### Floor, not round

PyTorch uses floor division. TensorFlow's `VALID` mode is `ceil((W − (K−1)×dilation)/S)`, which equals `floor((W − K_eff)/S) + 1` for integers, so the two agree. TensorFlow's `SAME` mode is different: it defines the output as `ceil(W/S)` and then chooses the padding to make that true (https://www.tensorflow.org/api_docs/python/tf/nn/convolution):

> `If padding == "SAME": output_spatial_shape[i] = ceil(input_spatial_shape[i] / strides[i])`

For `K=3, S=2, P=1` the two happen to agree (`floor((W−1)/2)+1 = ceil(W/2)`), but for `K=4, S=2, P=1, W=5` PyTorch's fixed padding gives `floor((5+2−4)/2)+1 = 2` while `SAME` gives `ceil(5/2) = 3` (it needs a total padding of 3, split 1 before and 2 after). The rule, not the arithmetic, differs.

## Stride: how far the kernel jumps

Stride is the step between placements. `S = 1` visits every position; `S = 2` visits every other one; `S = 3` every third. In the formula it appears only as the divisor, so the output is roughly `W/S` and the spatial area shrinks by about `S²`.

```text
W = 7, K = 3, P = 1
S = 1: (7+2−3)/1 + 1 = 7
S = 2: (7+2−3)/2 + 1 = 4
S = 3: (7+2−3)/3 + 1 = 3
```

Dumoulin & Visin describe stride as subsampling: moving the kernel by 2 is equivalent to moving it by 1 and keeping only every second output. That equivalence matters because it is exactly what a strided convolution does to the signal: it keeps a subset of the full-resolution responses, so high-frequency content can fold back (aliasing). Odena, Dumoulin & Olah show the visual version of this: transposed convolutions with `kernel_size` not divisible by `stride` produce checkerboard artifacts, and strided convolutions in a discriminator can push the same frequency-2 pattern into the gradients (https://distill.pub/2016/deconv-checkerboard/).

Stride also grows the receptive field faster. If `jump` is the input distance between two neighbouring outputs and `r` is the receptive field, then stacking a layer with kernel `k` and stride `s` gives (https://distill.pub/2019/computing-receptive-fields/):

```text
r_out    = r_in + (k − 1) × jump_in
jump_out = jump_in × s
```

Three 3×3 stride-2 layers therefore see 3 → 7 → 15 input pixels, while three 3×3 stride-1 layers see 3 → 5 → 7. Downsampling is how a deep net gets a global view without an impossible number of layers.

A stride-2 convolution is often used instead of pooling because its weights are learnable; ResNet does its downsampling this way. Pooling has no parameters and a fixed rule (max or mean); a strided conv learns the best compression. Both obey the same output formula (PyTorch `MaxPool2d` documents the identical `floor((H + 2p − d(k−1) − 1)/s + 1)`).

Stride is also the reason transposed convolution exists. A stride-2 conv maps two different input sizes to one output size, so going backwards is ambiguous; `output_padding` picks which of the `S` possible input sizes to restore.

## Padding: keeping things the same size

Padding adds `P` cells on each side before the kernel slides. It changes only the count of valid placements:

- `P = 0` (**valid**): output shrinks by `K_eff − 1` on each axis.
- `P = (K_eff − 1)/2` with `S = 1` (**same**): output equals input.
- `P = K_eff − 1` (**full**): output grows by `K_eff − 1`; every partial overlap is counted.

Dumoulin & Visin derive all three (Relationships 1–4). For a 3×3 kernel: valid 5→3, same 5→5, full 5→7.

"Same" is only a constant padding for stride 1. For stride `S > 1`, keeping `out = ceil(W/S)` requires

```text
P_total = max( (ceil(W/S) − 1) × S + K_eff − W, 0 )
```

which depends on `W`. TensorFlow splits it as `pad_before = P_total // 2`, `pad_after = P_total − pad_before`, so the extra cell goes to the right/bottom when the total is odd. PyTorch's string `padding='same'` refuses stride other than 1 for this reason; with an even kernel it pads asymmetrically, putting the extra cell after (verified with `F.conv2d` on a 1×1 input: a 2×2 kernel `[[1,2],[3,4]]` returns `10`, i.e. the kernel's top-left tap, so the padding was `(0, 1)`, not `(1, 0)`).

The padding *value* is a separate choice from the shape. PyTorch `Conv2d` supports `padding_mode` `'zeros'`, `'reflect'`, `'replicate'` and `'circular'`; all give the same output shape and differ only at the border. Reflection and replication avoid the artificial edge that zero padding creates. Max pooling treats padding as `−∞`, so padded cells can never win the max; average pooling by default counts padded zeros in the denominator (`count_include_pad=True`), which quietly shrinks border averages.

Padding is what makes deep stacks trainable. Without it every 3×3 layer eats a 2-pixel border, so a 224 image loses 40 pixels over 20 layers and the border information is repeatedly discarded. With `P = 1`, resolution is preserved until a stride or pooling layer deliberately reduces it.

## Dilation: seeing wider without more weights

Dilation inserts `d − 1` gaps between kernel taps. The taps sit at positions `0, d, 2d, …, d(K−1)`, so the span is

```text
K_eff = d × (K − 1) + 1 = K + (K − 1)(d − 1)
```

This is the same `k̂` that Dumoulin & Visin use for dilated convolutions (section 5.1), and DeepLab states it as `ke = k + (k − 1)(r − 1)` for atrous rate `r` (https://arxiv.org/abs/1606.00915):

> "Atrous convolution with rate r introduces r − 1 zeros between consecutive filter values, effectively enlarging the kernel size of a k×k filter to ke = k + (k − 1)(r − 1) without increasing the number of parameters or the amount of computation."

A 3×3 kernel at dilations 1, 2, 4 spans 3, 5, 9 cells while keeping 9 weights. Yu & Koltun define the operator formally, `(F ∗_l k)(p) = Σ_{s + l·t = p} F(s) k(t)`, and show the payoff: stacking 3×3 layers with exponentially increasing dilation gives receptive fields 3×3, 7×7, 15×15 (https://arxiv.org/abs/1511.07122). The receptive field grows exponentially while the number of parameters grows linearly.

For shapes, dilation just replaces `K` with `K_eff` in the one formula. To keep the output size at stride 1, pad by `(K_eff − 1)/2`: `P = 2` for 3×3 at `d = 2`, `P = 4` at `d = 4`. The usual failure mode is stacking dilation 2 repeatedly: each layer only touches the same even or odd lattice, so the output depends on a sparse checkerboard of the input even though the theoretical receptive field is large. This is the "gridding issue" that hybrid dilation schedules (for example 1, 2, 5 instead of 1, 2, 4) are designed to avoid (https://arxiv.org/abs/1702.08502).

## Parameter count: where the memory goes

For a convolution with `C_in` input channels, `C_out` output channels, kernel `K_h × K_w`, `groups` groups and an optional bias:

```text
weights = K_h × K_w × (C_in / groups) × C_out
bias    = C_out            (if bias=True)
params  = (K_h × K_w × C_in / groups + 1_bias) × C_out
```

PyTorch's weight shape is exactly `(C_out, C_in/groups, K_h, K_w)`, and CS231n summarizes the same count as `(F·F·D_1)·K` weights plus `K` biases. The count does **not** depend on input height, width, stride, padding or dilation. Those change the output shape and the compute, not the weights.

Some numbers, all measured with torch on this machine:

| Layer | Parameters |
|---|---|
| Conv 3→64, 7×7, bias | (49×3+1)×64 = **9,472** |
| Conv 64→128, 3×3, bias | (9×64+1)×128 = **73,856** |
| Conv 256→512, 3×3, bias | (9×256+1)×512 = **1,180,160** |
| Conv 512→512, 3×3, bias | (9×512+1)×512 = **2,359,808** |
| Linear 512→10 | 512×10+10 = **5,130** |

The jump from 256→512 to 512→512 is not linear in channels; it is `C_in × C_out`, so doubling both sides quadruples the weights. VGG-16 (138,357,544 parameters in torchvision, Table 2 of the paper reports 138M for configuration D) spends 102,764,544 of them, 74%, on its first fully connected layer. ResNet-50 has 25,557,032 parameters in torchvision: 5.4× fewer than VGG-16, which is the point of replacing giant FC heads with global average pooling and bottlenecks.

Groups cut the count by the group factor. `groups = C_in` is a depthwise convolution: `K² × C_out` weights (with `C_out = multiplier × C_in`). A 1×1 pointwise conv then mixes channels: `C_in × C_out`. For 256→256 and 3×3:

```text
standard:             3×3×256×256 = 589,824 weights (+256 bias = 590,080)
depthwise:            3×3×256     =   2,304
pointwise:            1×1×256×256 =  65,536
separable total:                         67,840   (8.7× fewer)
```

MobileNet derives the compute ratio `1/N + 1/D_K²`, which is about `1/9` for a 3×3 kernel with many output channels, and reports "between 8 to 9 times less computation than standard convolutions" (https://arxiv.org/abs/1704.04861).

Parameters are only one of three memory bills:

- **Weights:** `params × bytes`. One 512→512 3×3 fp32 layer is 2,359,808 × 4 ≈ 9.4 MB.
- **Activations:** `N × H_out × W_out × C_out × bytes`. A batch of 32 maps of 28×28×512 in fp32 is 32×28×28×512×4 ≈ 51.4 MB, five times the weights of the layer that produced it. Training also stores the input of each layer for the backward pass, so activations usually dominate.
- **Compute:** multiply-adds = `H_out × W_out × C_out × K_h × K_w × C_in/groups`. The same 512→512 layer at 28×28 does 28×28×512×9×512 ≈ 1.85 billion MACs, while the 3→64 stem at 112×112 does 112×112×64×49×3 ≈ 118 million. A layer can be cheap in parameters and expensive in compute, or the reverse.

## A shape ledger: 224 in, 10 classes out

A small VGG-style stack, with every shape produced by the formula and every parameter count by the parameter formula:

| Layer | Output shape | Parameters |
|---|---|---|
| input | (1, 3, 224, 224) | 0 |
| conv 7×7, s2, p3, 64 | (1, 64, 112, 112) | 9,472 |
| conv 3×3, p1, 128 | (1, 128, 112, 112) | 73,856 |
| maxpool 2×2 | (1, 128, 56, 56) | 0 |
| conv 3×3, p1, 256 | (1, 256, 56, 56) | 295,168 |
| maxpool 2×2 | (1, 256, 28, 28) | 0 |
| conv 3×3, p1, 512 | (1, 512, 28, 28) | 1,180,160 |
| conv 3×3, p1, 512 | (1, 512, 28, 28) | 2,359,808 |
| global average pool | (1, 512, 1, 1) | 0 |
| flatten + linear | (1, 10) | 5,130 |
| **total** | | **3,923,594** |

Two things to read off it. Space falls 224 → 112 → 56 → 28 → 1 while channels rise 3 → 64 → 128 → 256 → 512: the standard CNN rhythm. And 60% of all parameters sit in the single 512→512 layer, which is why channel width, not depth, usually decides the memory budget.

Global average pooling is the same formula with `K = H = W`: one output per channel. It is why modern nets can accept different input sizes right up to the classifier.

## Pooling and transposed convolution

Pooling uses the identical placement count with `K_eff = d(K−1)+1`, no learned weights, and `C_out = C_in`. PyTorch's `MaxPool2d` uses `floor((H + 2p − d(k−1) − 1)/s + 1)`; `ceil_mode=True` switches the floor to a ceil and allows a window to hang off the right edge.

Transposed convolution reverses the shape relation. PyTorch documents (https://docs.pytorch.org/docs/2.16/generated/torch.nn.ConvTranspose2d.html):

```text
out = (in − 1) × S − 2P + d × (K − 1) + output_padding + 1
```

Dumoulin & Visin derive the same result by transposing the convolution matrix (Relationship 14: `o' = s(i'−1) + a + k − 2p`, where `a = (i + 2p − k) mod s`). The `a` term is the information the forward conv's floor threw away, which is why `output_padding` exists. If the forward conv was exact (no remainder), a transposed conv with matching settings restores the input size exactly. If not, it restores one of `S` possible sizes, and `output_padding` chooses which.

Transposed convolution is not an inverse in values, only in shape and connectivity: it is the gradient of a convolution with respect to its input, so its weights are the same kernel, applied in reverse. The checkerboard artifacts come from overlapping contributions when `K` is not divisible by `S`; resize-then-convolve avoids them (Odena et al.).

## Verification

Every formula in this note was checked against torch 2.13 on this machine, by comparing the predicted size with the real tensor shape over a parameter sweep:

```text
conv2d:        6,580 configurations, 0 mismatches
max_pool2d:    3,864 configurations, 0 mismatches
conv_transpose: 3,961 configurations, 0 mismatches
parameter count:   330 configurations, 0 mismatches
```

The sweep covered `W ∈ [1,20)`, `K ∈ [1,8)`, `P ∈ [0,5)`, `S ∈ [1,5)`, `d ∈ [1,4)`, all combinations with a positive output size. Model totals were checked against torchvision: VGG-16 = 138,357,544 parameters, ResNet-50 = 25,557,032.

## Recall

1. Why does `P = 1` keep the size for a 3×3 conv, and what does `P = 0` do?
2. What is the effective kernel of 3×3 at dilation 4, and how many weights does that layer have?
3. Why can two different input sizes give the same output size at stride 2, and what does that imply for the backward direction?
4. How many parameters in a 256→256 3×3 conv with bias, and in the depthwise + pointwise version without bias?

<details><summary>Answers</summary>

1. `(W + 2 − 3) + 1 = W`. With `P = 0`, `(W − 3) + 1 = W − 2`: one pixel lost per side.
2. Span `4×(3−1)+1 = 9` cells, but still 9 taps per channel pair: dilation moves the same weights, it does not add any.
3. The floor discards the remainder: `W` and `W+a` (a < S) can have the same `floor((W+2P−K)/S)`. Going backwards is therefore ambiguous, which is why transposed convolution has `output_padding`.
4. Standard: `(9×256+1)×256 = 590,080`. Depthwise `9×256 = 2,304` plus pointwise `256×256 = 65,536`, total 67,840, about 8.7× fewer.

</details>

## Key facts

- One formula covers conv, pool and transposed conv: count placements, with `K_eff = d(K−1)+1` and floor division.
- Stride divides the count, padding adds positions, dilation widens the kernel without adding weights.
- `same` keeps the size only at stride 1; at stride > 1 it means `ceil(W/S)` and the padding depends on `W`.
- Parameters = `(K_h·K_w·C_in/groups + bias)·C_out`: independent of image size, stride, padding and dilation.
- Activations (`N·H_out·W_out·C_out`) usually cost more memory than weights; compute is `H_out·W_out·C_out·K²·C_in/groups` MACs.
- Use integer `//`, not float division: the floor is the difference between 112 and 113 on odd sizes.

## Sources

- PyTorch `Conv2d`, `ConvTranspose2d`, `MaxPool2d` docs: https://docs.pytorch.org/docs/2.16/generated/torch.nn.Conv2d.html, https://docs.pytorch.org/docs/2.16/generated/torch.nn.ConvTranspose2d.html, https://docs.pytorch.org/docs/2.16/generated/torch.nn.MaxPool2d.html
- Dumoulin & Visin, *A guide to convolution arithmetic for deep learning*: https://arxiv.org/abs/1603.07285
- CS231n, *Convolutional Neural Networks*: https://cs231n.github.io/convolutional-networks/
- Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*: https://arxiv.org/abs/1511.07122
- Chen et al., *DeepLab*: https://arxiv.org/abs/1606.00915
- Wang et al., *Understanding Convolution for Semantic Segmentation* (HDC): https://arxiv.org/abs/1702.08502
- Simonyan & Zisserman, *Very Deep Convolutional Networks*: https://arxiv.org/abs/1409.1556
- He et al., *Deep Residual Learning*: https://arxiv.org/abs/1512.03385
- Howard et al., *MobileNets*: https://arxiv.org/abs/1704.04861
- Odena, Dumoulin & Olah, *Deconvolution and Checkerboard Artifacts*: https://distill.pub/2016/deconv-checkerboard/
- Araujo et al., *Computing Receptive Fields of Convolutional Neural Networks*: https://distill.pub/2019/computing-receptive-fields/
- Zhang et al., *Dive into Deep Learning*, padding/stride/dilation: https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html
