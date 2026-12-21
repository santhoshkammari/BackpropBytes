# 258 — Why convolution

**Part:** 07 Computer Vision > Image as Tensor → Convolution → Building Blocks
**Status:** done
**Started:** 2026-12-22
**Method:** Start from the section's long read (`content/book/ch09/01-cnn-building-blocks.md`) → read primary sources (LeCun et al. 1998, Krizhevsky et al. 2012, Hubel & Wiesel 1962, Fukushima 1980, Olshausen & Field 1996, Zeiler & Fergus 2014, Cohen & Welling 2016, Luo et al. 2017, plus the CS231n and Dive into Deep Learning notes) → notes below. Search engines were rate-limited during this session, so sources were fetched directly by URL.

## The short answer

A convolution is a linear layer with two constraints baked into its weights: each output depends only on a **local** window of the input, and the **same weights** are used at every position. Images reward exactly those constraints. Nearby pixels are strongly correlated, and a visual pattern such as an edge means the same thing wherever it occurs. The result is a layer whose parameter count does not grow with image size, whose output moves when the input moves, and whose weights can be learned from data with backpropagation.

Everything else in this note is that one idea, made precise, with the numbers attached.

## Why images break fully-connected networks

Flatten an image and hand it to a dense layer and three separate problems appear.

**1. The parameter count explodes.** A 224×224 RGB image has 224 × 224 × 3 = 150,528 numbers. A single dense layer with 1,000 units needs 150,528 × 1,000 = 150,528,000 weights (plus 1,000 biases), about 150 million. In fp32 that is roughly 600 MB for one layer. Dive into Deep Learning makes the scaling vivid: a 1000×1000 grayscale image fed to a 1,000-unit hidden layer needs 10⁹ weights (4 GB in fp32), and a full-resolution hidden map of the same size needs 10¹² weights (https://d2l.ai/chapter_convolutional-neural-networks/why-conv.html). AlexNet, the network that broke ImageNet open in 2012, still had 60 million parameters in total (Krizhevsky, Sutskever & Hinton, 2012: https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html).

**2. Flattening throws away the grid.** A dense layer receives an unordered vector. Pixel (0, 0) and pixel (223, 223) are equally related to every unit, and the knowledge that one pixel sits next to another is gone (d2l, above).

**3. The network must relearn every detector at every location.** A dense layer gives each pixel–unit pair its own weight. A horizontal edge at the top-left and the same edge at the bottom-right excite completely different weights, so the network has to learn the same detector many times over. CS231n states the assumption a convolution makes instead: "if one feature is useful to compute at some spatial position (x,y), then it should also be useful to compute at a different position (x2,y2)" (https://cs231n.github.io/convolutional-networks/).

The three fixes are usually named **local connectivity**, **weight sharing** and **translation equivariance**. They are not three independent tricks: the second and third are the same constraint seen from two angles, and locality is the extra pruning that makes the receptive field small.

## Making it precise: the only linear layer that commutes with shifts

Let T_v be the shift operator: `[T_v X][i, j] = X[i − v1, j − v2]`. An image-to-image map f is **translation equivariant** if

```
f(T_v X) = T_v f(X)          for every shift v
```

and an image-to-label map is **translation invariant** if `f(T_v X) = f(X)`. Equivariance preserves *where* something happened; invariance throws location away. A detector that finds edges should be equivariant. A classifier that answers "is there a face?" should end up invariant, usually by pooling the equivariant response map (d2l, above).

The constraint is surprisingly rigid. Consider a 1D signal of 8 samples mapped to 8 hidden units by a linear layer, `h_i = u_i + Σ_k W[i, k] x_k`. Feed in an impulse with a 1 at position k. The output is column k of W. Shift the impulse to k+1: equivariance demands that column k+1 equal column k shifted down one row, so `W[i+1, k+1] = W[i, k]`. Every diagonal of W must be constant (a **Toeplitz** matrix). The 64 free weights of the 8×8 dense matrix collapse to 15, one per offset from −7 to +7. Imposing locality (offsets −1, 0, +1 only) leaves 3 weights, repeated in every row: one tiny template swept across the whole signal. This derivation, with the proof of the converse, is in d2l (above).

The same argument in 2D says: if a layer is equivariant to every translation and local, its weights must be a single shared kernel `K[a, b]`:

```
H[i, j] = u + Σ_a Σ_b K[a, b] · X[i+a, j+b]
```

That is a convolution. Equivariance alone already forces sharing; locality only limits how far the kernel reaches. In a dense layer the weight tensor has a free value for every (output position, input position, offset); equivariance deletes the position dependence, and locality deletes all but a few offsets.

## The convolution operation

### One dimension

For a 1D input x and kernel w of length K:

```
y[t] = b + Σ_{k=0}^{K−1} w[k] · x[t+k]
```

With `x = [0, 0, 1, 1, 1, 0, 0]` and the rising-edge kernel `w = [−1, 0, 1]`, the valid output is `[1, 1, 0, −1, −1]`: positive where brightness rises, negative where it falls, zero on flat stretches. Nothing was tuned to that signal; the same three weights produced every entry.

A 1D convolution is also a matrix multiply with a Toeplitz matrix: the same w appears on each diagonal, shifted by one row per output. That is the weight-sharing constraint in linear-algebra form.

### Two dimensions and channels

For an input with C_in channels and a kernel of size K_h × K_w, one output channel o is

```
Y[o, i, j] = b[o] + Σ_{c=0}^{C_in−1} Σ_{a=0}^{K_h−1} Σ_{b=0}^{K_w−1}
             W[o, c, a, b] · X[c, i+a, j+b]
```

A layer with C_out output channels holds a weight tensor of shape `(C_out, C_in, K_h, K_w)` and a bias vector of length C_out. In PyTorch the input is `(B, C_in, H, W)` and the output is `(B, C_out, H', W')`.

The classic 5×5 example: image rows `[0, 0, 1, 1, 1]`, vertical-edge kernel rows `[−1, 0, 1]`. At the top-left window the dot product is 0 + 0 + 1 per row, so 3.0. Sliding one pixel right still straddles the edge, 3.0. One more step lands on a uniform bright region, 0.0. The 3×3 output `[[3,3,0],[3,3,0],[3,3,0]]` is a map of *where* the edge is and how strong it is.

### Shape arithmetic

For input width W, kernel K, padding P and stride S:

```
W' = floor((W − K + 2P) / S) + 1
```

Same-padding for stride 1 is `P = (K − 1) / 2`. A 224-wide input with a 7×7 kernel, padding 3 and stride 2 gives `(224 − 7 + 6)/2 + 1 = 112`, the opening of ResNet (CS231n, above; d2l conv-layer notes: https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html).

### "Convolution" is really cross-correlation

The mathematical convolution flips the kernel before sliding: `(f * g)(i) = Σ_a f(a) g(i − a)`. Deep learning frameworks compute the unflipped sum, which is **cross-correlation**:

```
Σ_a K[a] X[i+a]  =  Σ_a K'[a] X[i−a]   with  K'[a] = K[−a]
```

Since the kernel is learned, the flip has no effect on what the layer can represent: whatever optimum the flipped convention would learn, the unflipped one learns its mirror image. PyTorch, TensorFlow and JAX all compute cross-correlation and call it convolution (CS231n, above; d2l conv-layer notes, above). The distinction matters when you compare against signal-processing textbooks, not when you train a network.

One more property worth knowing: the backward pass of a convolution is also a convolution, with the kernel flipped spatially. That is why gradient computation costs about the same as the forward pass (CS231n, above).

## One-dimensional convolution

Nothing in the definition needs height and width. A 1D convolution slides a kernel along time (or tokens) and sums over a window:

```
y[t] = b + Σ_{k} w[k] · x[t+k]
```

Three places where this is the whole model:

- **Text.** Kim (2014) runs 1D convolutions over rows of word vectors, with several window widths at once (say 3, 4, 5 tokens), then max-pools each feature map. The window width is the n-gram size, and the shared kernel is an n-gram detector usable anywhere in the sentence (https://arxiv.org/abs/1408.5882).
- **Audio.** WaveNet generates raw waveforms one sample at a time with **causal** 1D convolutions: the kernel only looks left, and dilation grows exponentially (1, 2, 4, 8, …) so a small number of layers reaches thousands of samples back without a parameter explosion (van den Oord et al., 2016: https://arxiv.org/abs/1609.03499).
- **Time series.** Sensors become channels and time is the length axis, so `(B, C, T)` is the same tensor layout as `(B, C, H)`.

Two practical differences from the 2D case. First, for autoregressive models the convolution must be **causal**, implemented by padding K−1 on the left and nothing on the right. Second, `C` (channels) is the feature axis, not a spatial axis: a 1D conv layer with C_in = 16, C_out = 32 and K = 5 holds 32 × (16 × 5 + 1) = 2,592 weights, regardless of sequence length.

## Sliding window and reuse

The kernel visits every valid position, and adjacent windows overlap by K−1 pixels. For a 5×5 input and a 3×3 kernel there are 3 × 3 = 9 positions; each window shares 6 of its 9 pixels with the next one. This overlap is the source of both the efficiency and the redundancy:

- **Parameter reuse.** A kernel with K² weights is evaluated H' × W' times, so each weight participates in H'×W' multiply-adds. Multiply-adds per layer are `H' × W' × K² × C_in × C_out`, while parameters are only `C_out × (C_in × K² + 1)`.
- **Computation is not free.** The LeNet example in d2l makes the split concrete: the two conv layers are 4% of the parameters but 86% of the multiply-adds, while the first fully connected layer is 78% of the parameters and 12% of the arithmetic (https://d2l.ai/chapter_convolutional-neural-networks/lenet.html). Convolutions are cheap in *memory*, expensive in *FLOPs*.
- **im2col.** Every K×K×C_in window can be flattened into a row, giving a patch matrix of shape `(H'·W', K²·C_in)`; the weights form a `(C_out, K²·C_in)` matrix; one GEMM produces all output positions (CS231n, above). This is why cuDNN and friends can hand convolutions to BLAS at near-peak throughput, at the cost of materializing duplicated input.
- **Receptive fields grow by stacking.** After L layers of K×K stride-1 convolution, one unit sees `L(K − 1) + 1` input pixels. Three 3×3 layers give a 7×7 view with `3 × 9 C² = 27 C²` weights, versus `49 C²` for one 7×7 layer, and they have two extra nonlinearities in between. That is VGG's argument for small kernels (CS231n, above; Simonyan & Zisserman, 2014: https://arxiv.org/abs/1409.1556).
- **Effective vs theoretical receptive field.** Luo et al. (2017) show the actual influence of an input pixel on a deep unit is Gaussian-ish and occupies only a fraction of the theoretical box, so a layer that "could see" a 200×200 object may effectively see much less (https://arxiv.org/abs/1701.04128).

## Multi-channel filters

A filter is not a single K×K patch once the input has channels. One filter is a stack of C_in kernels, one per input channel, plus one bias. It sums over all input channels at each position and produces exactly one output feature map. C_out filters produce C_out maps.

```
weight: (C_out, C_in, K_h, K_w)
bias:   (C_out,)
params: C_out × (C_in × K_h × K_w + 1)
output: (B, C_out, H', W')
```

For a 3×3 layer on RGB with 64 output channels: 64 × (3 × 9 + 1) = 64 × 28 = 1,792 parameters, independent of whether the image is 32×32 or 4,096×4,096 (d2l, above). The same layer on a 224×224 input still has 1,792 weights; only the number of multiply-adds changes with resolution.

The channel axis is where a lot of modern design lives:

- **1×1 convolutions** are per-pixel fully connected layers across channels: `(C_in) → (C_out)` with K = 1. They mix channels without looking at neighbours. Network in Network introduced them as a micro-MLP inside a receptive field (Lin, Chen & Yan, 2013: https://arxiv.org/abs/1312.4400), and CS231n notes that on a 3-channel input a 1×1 conv is just a 3-dimensional dot product at each pixel.
- **Depthwise separable convolutions** split a standard conv into a depthwise K×K per input channel (no channel mixing) followed by a 1×1 pointwise mix. For 256 → 256 channels and K = 3: standard `256×256×9 = 589,824`; separable `256×9 + 256×256 = 2,304 + 65,536 = 67,840`, about 8.7× fewer. The general ratio is roughly `1/C_out + 1/K²`.

## Parameter sharing and translation equivariance

The formal statement: a convolution layer f satisfies `f(T_v X) = T_v f(X)` (away from the borders). It is **equivariant**, not invariant. Pooling is what turns one into the other. Max pooling over a window asks "was the feature present anywhere here?" and drops the exact location; global average or max pooling drops all of it, which is why a classifier can end with a conv stack plus a pooling head and still be translation invariant.

Some consequences and limits:

- **Sharing is literal weight tying.** There is one copy of each kernel weight. Backprop sums the gradients from every position where that weight was used, which is why a shared weight gets a stronger, lower-variance gradient than any single position would.
- **The equivariance is exact only in the interior.** Zero padding introduces a border where a shifted image is not simply the shifted response. d2l notes that on finite images equivariance holds strictly away from borders.
- **Stride and pooling coarsen the symmetry.** After a stride-2 layer, shifts by one input pixel are no longer visible as shifts by one output pixel. The response is equivariant on the downsampled grid.
- **Rotation and reflection need more.** Cohen & Welling (2016) generalize the same weight-sharing argument from the translation group to groups generated by translations, reflections and rotations. G-CNNs share weights across the whole group, increasing expressive capacity without increasing parameter count (https://arxiv.org/abs/1602.07576).
- **A locally connected layer is not a convolution.** It keeps locality but drops sharing, so it has separate weights at every position (CS231n, above). It is useful when position genuinely matters, such as centred faces, but it loses the parameter savings and the equivariance.

## Filters and kernels: what the network actually learns

### The words

Usage is inconsistent, so here is the most common convention:

- **Kernel** (or window): the K_h × K_w spatial weight block.
- **Filter**: one kernel per input channel plus a bias, producing one output map. In PyTorch `Conv2d(out, in, k)` has `out` filters and `weight.shape == (out, in, k, k)`.
- **Feature map / activation map**: the H' × W' output of one filter.

Some books call the whole K×K array a filter and the per-channel stack a kernel, exactly the other way round. The math does not care; the shape `(C_out, C_in, K, K)` always tells you what is there.

### Hand-designed kernels

Before learning, people designed them. The Sobel vertical edge kernel

```
[−1  0  1]
[−2  0  2]
[−1  0  1]
```

responds to horizontal intensity gradients; its transpose finds horizontal edges. The 5×5 example above uses the simplest version, `[−1, 0, 1]` in every row. A Gaussian kernel blurs, a Laplacian kernel finds blobs. These are linear filters with a long history in image processing, and they are still the right mental picture for what a learned filter does.

### What a trained network finds

Nobody tells a CNN to learn edges. Give it pixels and labels and backpropagation adjusts the kernels to reduce the loss. So what do they become?

- **First layer: oriented edges and colour blobs.** Zeiler & Fergus (2014) visualized the layers of a trained ImageNet network with deconvolution and showed the learned filters directly: the first layer responds to edges, stripes and colour opponency, and deeper layers respond to corners, textures and object parts (https://arxiv.org/abs/1311.2901).
- **That is not an accident of supervision.** Olshausen & Field (1996) trained a sparse coding model on natural images with no labels at all, and the resulting basis functions were localized, oriented and bandpass, like simple-cell receptive fields in V1 (https://www.nature.com/articles/381607a0). The statistics of natural images themselves favour Gabor-like filters. A supervised CNN starts layer 1 in the same place for the same reason.
- **The hierarchy is real.** Hubel & Wiesel (1962) described simple cells with oriented receptive fields and complex cells that tolerate small position shifts in the cat's visual cortex (J Physiol 160:106–154, https://doi.org/10.1113/jphysiol.1962.sp006837). Fukushima's Neocognitron (1980) turned that into a network of alternating S-cells (learned feature detectors) and C-cells (fixed, shift-tolerant), with shared connections inside each cell plane (https://www.scholarpedia.org/article/Neocognitron). Modern CNNs rediscover the same division of labour with learned weights: conv → nonlinearity → pooling, repeated.
- **Deeper layers learn parts and objects.** Layer 2 combines edges into corners and junctions, layer 3 into textures, layers 4–5 into object parts. For a person detector, early layers see silhouette edges, middle layers heads and limbs, deep layers whole people.

### Caveats

A filter visualization shows what maximizes a unit, not everything the unit computes. Channels are often polysemantic, and a network can be right for the wrong reason. The honest summary: the *shape* of the learned hierarchy is well established; the exact meaning of any single filter in a deep layer is not something to read off a picture.

### Why it still matters

ConvNets did not die when Transformers arrived. ConvNeXt (Liu et al., 2022) modernized a ResNet step by step and reached 87.8% ImageNet top-1 accuracy, competing with Swin Transformers while keeping the simplicity of standard conv modules (https://arxiv.org/abs/2201.03545). The inductive bias of convolution is a strong prior when data is limited or when the task is genuinely spatial, and attention is a strong alternative when it is not.

## Numbers to remember

| What | Count |
|---|---|
| 224×224 RGB input | 150,528 numbers |
| Dense 150,528 → 1,000 | 150,528,000 weights + 1,000 biases |
| Dense 150,528 → 64 | 9,633,792 weights + 64 biases |
| Conv 3×3, 3 → 64 | 64 × (27 + 1) = 1,792 weights |
| Same conv on a 1000×1000 image | still 1,792 weights |
| LeNet (d2l's modern implementation) | 61,706 parameters, 416,520 multiply-adds |
| AlexNet | ~60 million parameters, 500,000 neurons |
| 5×5 image, 3×3 kernel, stride 1 | 9 positions, 3×3 output |
| 3 stacked 3×3 layers | 7×7 receptive field, 27C² weights |

## Gotchas

- "Convolution" in deep learning is cross-correlation; the kernel is not flipped.
- Parameter count is independent of image size. FLOPs are not: they scale with H' × W'.
- One filter spans **all** input channels. Confusing `C_in` with the number of filters is the classic shape bug.
- `(W − K + 2P) / S + 1` uses floor division when it is not exact.
- Equivariance is not invariance. Convolution moves the response; pooling removes the position.
- Zero padding gives the border different statistics from the interior, so equivariance is only exact away from the edge.
- Weight sharing is the defining constraint. Locality alone (a locally connected layer) does not give you the parameter savings or the equivariance.
- Stacked small kernels beat one large kernel at equal receptive field: fewer weights, more nonlinearities.

## Sources

- LeCun, Bottou, Bengio & Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proc. IEEE, 1998: http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf (LeNet overview: http://yann.lecun.com/exdb/lenet/)
- Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, NeurIPS 2012: https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
- Hubel & Wiesel, *Receptive fields, binocular interaction and functional architecture in the cat's visual cortex*, J Physiol 160:106–154, 1962: https://doi.org/10.1113/jphysiol.1962.sp006837 (PMC1359523)
- Fukushima, *Neocognitron*, Biological Cybernetics 36:193–202, 1980; overview: https://www.scholarpedia.org/article/Neocognitron
- Olshausen & Field, *Emergence of simple-cell receptive field properties by learning a sparse code for natural images*, Nature 381:607–609, 1996: https://www.nature.com/articles/381607a0
- Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks*, ECCV 2014: https://arxiv.org/abs/1311.2901
- Cohen & Welling, *Group Equivariant Convolutional Networks*, ICML 2016: https://arxiv.org/abs/1602.07576
- Luo, Li, Urtasun & Zemel, *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*, NeurIPS 2016: https://arxiv.org/abs/1701.04128
- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, ICLR 2015: https://arxiv.org/abs/1409.1556
- Lin, Chen & Yan, *Network In Network*, ICLR 2014: https://arxiv.org/abs/1312.4400
- Springenberg et al., *Striving for Simplicity: The All Convolutional Net*, ICLR 2015 workshop: https://arxiv.org/abs/1412.6806
- van den Oord et al., *WaveNet: A Generative Model for Raw Audio*, 2016: https://arxiv.org/abs/1609.03499
- Kim, *Convolutional Neural Networks for Sentence Classification*, EMNLP 2014: https://arxiv.org/abs/1408.5882
- Liu et al., *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022: https://arxiv.org/abs/2201.03545
- CS231n, *Convolutional Neural Networks (CNNs / ConvNets)*: https://cs231n.github.io/convolutional-networks/
- Dive into Deep Learning, *From Fully Connected Layers to Convolutions*: https://d2l.ai/chapter_convolutional-neural-networks/why-conv.html
- Dive into Deep Learning, *Convolutions for Images*: https://d2l.ai/chapter_convolutional-neural-networks/conv-layer.html
- Dive into Deep Learning, *LeNet*: https://d2l.ai/chapter_convolutional-neural-networks/lenet.html
