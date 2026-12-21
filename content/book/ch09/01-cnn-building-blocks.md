# CNN Building Blocks

*Convolution · Pooling · Feature hierarchies · Receptive field*

## Idea
A CNN slides small shared kernels over an image to find patterns. Learn convolution, stride, padding, pooling, receptive field and parameter counts, so you can design and debug a CNN.

## Picture
```mermaid
flowchart LR
    accTitle: CNN Building Blocks
    accDescr: Flowchart: Image 224×224×3; Conv 3×3 shared kernel slides; BatchNorm; ReLU; Pool or stride-2 conv space halves; More Conv-BN-ReLU blocks channels grow; ...
  A["Image 224×224×3"] --> B["Conv 3×3<br/>shared kernel slides"]
  B --> C["BatchNorm"]
  C --> D["ReLU"]
  D --> E["Pool or stride-2 conv<br/>space halves"]
  E --> F["More Conv-BN-ReLU blocks<br/>channels grow"]
  F --> G["Global average pooling<br/>one number per channel"]
  G --> H["Linear layer"]
  H --> I["person / no person"]
  F -.->|"each layer adds"| J["Bigger receptive field<br/>edges to parts to objects"]
```

Convolutions feel magic until break. First time model missed large objects, I could not reason about parameter counts or whether architecture even *capable*. So I rebuilt whole thing from scratch, piece by piece.

A **convolutional neural network** (CNN) uses convolutional layers to exploit spatial structure in grid-like data, especially images. Yann LeCun introduced core idea in late 1980s with LeNet; CNNs took over after AlexNet crushed ImageNet in 2012. Since then, backbone for image classification, object detection, segmentation, medical imaging, autonomous driving, more.

Before this, know basic neural network flow: forward pass, backpropagation, weight updates. Also need enough Python/PyTorch to read class definition. If shaky, chapters 7 and 8 fix that. If solid, ready. No math degree needed; hardest formula here is four-variable division.

## Why Images Break Fully-Connected Networks

Start with problem. Security camera grayscale image at 5×5 gives 25 numbers. Fully-connected layer with 10 neurons needs 25 × 10 = 250 weights. Fine. Real image at 224 × 224 × 3 gives 150,528 inputs. One FC layer with 1,000 neurons needs *150 million* weights. One layer. Model gets huge, slow, overfits unless dataset massive.

Parameter explosion not worst part. Fully-connected layer gives every pixel-neuron pair unique weight. Pixel (0, 0) and pixel (223, 223) get treated as equally related. Layer knows nothing about proximity. Third problem: person on left half triggers one weight pattern; same person on right half triggers *completely different* weights. Network must learn separate detectors for every position. Wasteful.

Need three image facts. Nearby pixels relate more than distant ones (**local connectivity**). Same pattern, like horizontal edge, means same thing anywhere (**weight sharing**). When pattern shifts, detector output should shift same way (**translation equivariance**). Convolutional layers give all three.

## The Convolution Operation

Here comes first security-camera image: 5×5 grayscale grid. Each cell stores brightness from 0 (black) to 1 (white). Rough vertical edge sits in middle: left dark, right light, like silhouette against bright wall.

```python
# Our 5×5 "security camera" image
# Left side dark, right side bright — a vertical edge
image = [
    [0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 1.0, 1.0, 1.0],
    [0.0, 0.0, 1.0, 1.0, 1.0],
]
```

Now 3×3 **kernel** (or **filter**): tiny weight grid that detects patterns. This one hunts vertical edges: negative weights on left, positive weights on right.

```python
# A vertical edge detection kernel
kernel = [
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
]
```

Convolution works like this. Place kernel on image with top-left corners aligned. Multiply each kernel weight by overlapping pixel, sum nine products, get one output number. Start with first position: kernel over top-left 3×3 patch.

```python
# Position (0,0): kernel overlaps image rows 0-2, cols 0-2
#
# image patch:     kernel:
# 0.0  0.0  1.0    -1  0  1
# 0.0  0.0  1.0    -1  0  1
# 0.0  0.0  1.0    -1  0  1
#
# element-wise multiply and sum:
# (0.0×-1) + (0.0×0) + (1.0×1) +
# (0.0×-1) + (0.0×0) + (1.0×1) +
# (0.0×-1) + (0.0×0) + (1.0×1)
# = 0 + 0 + 1 + 0 + 0 + 1 + 0 + 0 + 1
# = 3.0  ← strong vertical edge detected here!
```

Value 3.0 is maximum for this kernel: three 1s times three +1 weights. Meaning: strong vertical edge here. Next step: slide kernel one pixel right and repeat.

```python
# Position (0,1): kernel overlaps rows 0-2, cols 1-3
#
# image patch:     kernel:
# 0.0  1.0  1.0    -1  0  1
# 0.0  1.0  1.0    -1  0  1
# 0.0  1.0  1.0    -1  0  1
#
# (0.0×-1) + (1.0×0) + (1.0×1) +
# (0.0×-1) + (1.0×0) + (1.0×1) +
# (0.0×-1) + (1.0×0) + (1.0×1)
# = 0 + 0 + 1 + 0 + 0 + 1 + 0 + 0 + 1
# = 3.0  ← still on the edge

# Position (0,2): kernel overlaps rows 0-2, cols 2-4
#
# image patch:     kernel:
# 1.0  1.0  1.0    -1  0  1
# 1.0  1.0  1.0    -1  0  1
# 1.0  1.0  1.0    -1  0  1
#
# (1.0×-1) + (1.0×0) + (1.0×1) +
# (1.0×-1) + (1.0×0) + (1.0×1) +
# (1.0×-1) + (1.0×0) + (1.0×1)
# = -1 + 0 + 1 + (-1) + 0 + 1 + (-1) + 0 + 1
# = 0.0  ← uniform region, no edge
```

Keep sliding kernel across every valid position. With 5×5 image and 3×3 kernel, fit exists in 3 horizontal × 3 vertical positions, so output is 3×3 **feature map**. Feature map shows *where* vertical edge appeared and how strongly.

```python
# Complete feature map (output of convolving our 5×5 image with the 3×3 kernel)
output = [
    [3.0, 3.0, 0.0],
    [3.0, 3.0, 0.0],
    [3.0, 3.0, 0.0],
]
# The left two columns light up (edge present), right column doesn't (uniform area)
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A 5 by 5 image with a dark left part and bright right part, a 3 by 3 vertical-edge kernel, and the 3 by 3 feature map of 3, 3, 0 in each row."><title>A 5 by 5 image with a dark left part and bright right part, a 3 by 3 vertical-edge kernel, and the 3 by 3 feature map of 3, 3, 0 in each row.</title><desc>The kernel sits on the top-left 3×3 patch, multiplies and sums to 3.0; sliding it to every position fills the 3×3 feature map.</desc>
<defs><marker id="b0901aam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">image 5×5</text>
<text class="h" x="200" y="22">kernel</text>
<text class="h" x="340" y="22">feature map</text>
<rect class="bx" x="20" y="36" width="28" height="28"/>
<text class="mono s m" x="34" y="55" text-anchor="middle">0</text>
<rect class="bx" x="48" y="36" width="28" height="28"/>
<text class="mono s m" x="62" y="55" text-anchor="middle">0</text>
<rect class="bx" x="76" y="36" width="28" height="28"/>
<text class="mono s" x="90" y="55" text-anchor="middle">1</text>
<rect class="bx" x="104" y="36" width="28" height="28"/>
<text class="mono s" x="118" y="55" text-anchor="middle">1</text>
<rect class="bx" x="132" y="36" width="28" height="28"/>
<text class="mono s" x="146" y="55" text-anchor="middle">1</text>
<rect class="bx" x="20" y="64" width="28" height="28"/>
<text class="mono s m" x="34" y="83" text-anchor="middle">0</text>
<rect class="bx" x="48" y="64" width="28" height="28"/>
<text class="mono s m" x="62" y="83" text-anchor="middle">0</text>
<rect class="bx" x="76" y="64" width="28" height="28"/>
<text class="mono s" x="90" y="83" text-anchor="middle">1</text>
<rect class="bx" x="104" y="64" width="28" height="28"/>
<text class="mono s" x="118" y="83" text-anchor="middle">1</text>
<rect class="bx" x="132" y="64" width="28" height="28"/>
<text class="mono s" x="146" y="83" text-anchor="middle">1</text>
<rect class="bx" x="20" y="92" width="28" height="28"/>
<text class="mono s m" x="34" y="111" text-anchor="middle">0</text>
<rect class="bx" x="48" y="92" width="28" height="28"/>
<text class="mono s m" x="62" y="111" text-anchor="middle">0</text>
<rect class="bx" x="76" y="92" width="28" height="28"/>
<text class="mono s" x="90" y="111" text-anchor="middle">1</text>
<rect class="bx" x="104" y="92" width="28" height="28"/>
<text class="mono s" x="118" y="111" text-anchor="middle">1</text>
<rect class="bx" x="132" y="92" width="28" height="28"/>
<text class="mono s" x="146" y="111" text-anchor="middle">1</text>
<rect class="bx" x="20" y="120" width="28" height="28"/>
<text class="mono s m" x="34" y="139" text-anchor="middle">0</text>
<rect class="bx" x="48" y="120" width="28" height="28"/>
<text class="mono s m" x="62" y="139" text-anchor="middle">0</text>
<rect class="bx" x="76" y="120" width="28" height="28"/>
<text class="mono s" x="90" y="139" text-anchor="middle">1</text>
<rect class="bx" x="104" y="120" width="28" height="28"/>
<text class="mono s" x="118" y="139" text-anchor="middle">1</text>
<rect class="bx" x="132" y="120" width="28" height="28"/>
<text class="mono s" x="146" y="139" text-anchor="middle">1</text>
<rect class="bx" x="20" y="148" width="28" height="28"/>
<text class="mono s m" x="34" y="167" text-anchor="middle">0</text>
<rect class="bx" x="48" y="148" width="28" height="28"/>
<text class="mono s m" x="62" y="167" text-anchor="middle">0</text>
<rect class="bx" x="76" y="148" width="28" height="28"/>
<text class="mono s" x="90" y="167" text-anchor="middle">1</text>
<rect class="bx" x="104" y="148" width="28" height="28"/>
<text class="mono s" x="118" y="167" text-anchor="middle">1</text>
<rect class="bx" x="132" y="148" width="28" height="28"/>
<text class="mono s" x="146" y="167" text-anchor="middle">1</text>
<rect class="la" x="19" y="35" width="86" height="86"/>
<text class="l" x="181" y="112" text-anchor="middle">×</text>
<rect class="bxa" x="200" y="64" width="28" height="28"/>
<text class="mono s" x="214" y="83" text-anchor="middle">−1</text>
<rect class="bxa" x="228" y="64" width="28" height="28"/>
<text class="mono s" x="242" y="83" text-anchor="middle">0</text>
<rect class="bxa" x="256" y="64" width="28" height="28"/>
<text class="mono s" x="270" y="83" text-anchor="middle">1</text>
<rect class="bxa" x="200" y="92" width="28" height="28"/>
<text class="mono s" x="214" y="111" text-anchor="middle">−1</text>
<rect class="bxa" x="228" y="92" width="28" height="28"/>
<text class="mono s" x="242" y="111" text-anchor="middle">0</text>
<rect class="bxa" x="256" y="92" width="28" height="28"/>
<text class="mono s" x="270" y="111" text-anchor="middle">1</text>
<rect class="bxa" x="200" y="120" width="28" height="28"/>
<text class="mono s" x="214" y="139" text-anchor="middle">−1</text>
<rect class="bxa" x="228" y="120" width="28" height="28"/>
<text class="mono s" x="242" y="139" text-anchor="middle">0</text>
<rect class="bxa" x="256" y="120" width="28" height="28"/>
<text class="mono s" x="270" y="139" text-anchor="middle">1</text>
<path class="la" d="M288,106 H334" marker-end="url(#b0901aam)"/>
<text class="s ac" x="311" y="96" text-anchor="middle">sum</text>
<rect class="bxo" x="340" y="64" width="32" height="32"/>
<text class="mono s" x="356" y="85" text-anchor="middle">3.0</text>
<rect class="bx" x="372" y="64" width="32" height="32"/>
<text class="mono s" x="388" y="85" text-anchor="middle">3.0</text>
<rect class="bx" x="404" y="64" width="32" height="32"/>
<text class="mono s" x="420" y="85" text-anchor="middle">0.0</text>
<rect class="bx" x="340" y="96" width="32" height="32"/>
<text class="mono s" x="356" y="117" text-anchor="middle">3.0</text>
<rect class="bx" x="372" y="96" width="32" height="32"/>
<text class="mono s" x="388" y="117" text-anchor="middle">3.0</text>
<rect class="bx" x="404" y="96" width="32" height="32"/>
<text class="mono s" x="420" y="117" text-anchor="middle">0.0</text>
<rect class="bx" x="340" y="128" width="32" height="32"/>
<text class="mono s" x="356" y="149" text-anchor="middle">3.0</text>
<rect class="bx" x="372" y="128" width="32" height="32"/>
<text class="mono s" x="388" y="149" text-anchor="middle">3.0</text>
<rect class="bx" x="404" y="128" width="32" height="32"/>
<text class="mono s" x="420" y="149" text-anchor="middle">0.0</text>
<text class="s" x="20" y="204">top-left patch: each row gives 0 + 0 + 1 = 1</text>
<text class="s" x="20" y="222">3 rows → 1 + 1 + 1 = 3.0 (the max for this kernel)</text>
<text class="s ac" x="20" y="242">the same 9 weights are used at all 9 positions</text>
</svg>
<figcaption>The kernel sits on the top-left 3×3 patch, multiplies and sums to 3.0; sliding it to every position fills the 3×3 feature map.</figcaption>
</figure>

Crucial insight: **same 9 kernel weights get used at every position**. No separate weights for top-left and bottom-right. This is **parameter sharing**. Huge win. Vertical-edge detector works same at top or bottom. Person walking across frame carries edge features with them.

### A Technical Footnote on "Convolution"

If you took signal processing, this may look wrong. True convolution flips kernel 180 degrees before sliding. Deep learning frameworks use **cross-correlation** instead—no flip. Matter for neural nets? No. Kernel weights are *learned*. If flipped optimum is [−1, 0, 1], backprop can learn [1, 0, −1] and produce same result after flip convention. Distinction matters in textbooks, not practice. PyTorch, TensorFlow, JAX all do cross-correlation and call it convolution.

### Multi-Channel Convolution

Security camera image is not grayscale. It has red, green, blue channels. Input is not 2D grid; input is 3D volume with shape (height, width, channels), like (224, 224, 3). How convolution handles this?

Kernel becomes 3D too. Instead of 3×3 weights, use 3×3×3 block: one 3×3 slice per input channel. At each position, multiply all 27 values, sum them, get one output number. Kernel sees all three color channels at once at each spatial location.

```python
import torch
import torch.nn as nn
# Single conv layer: 3 input channels (RGB), 16 output filters
conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)

# Each of the 16 filters is a 3×3×3 weight block (3×3 spatial × 3 channels)
# plus one bias term per filter
# Parameters: (3 × 3 × 3 + 1) × 16 = 28 × 16 = 448
print(sum(p.numel() for p in conv.parameters()))  # 448

# Feed in a batch of one 224×224 RGB image
x = torch.randn(1, 3, 224, 224)
out = conv(x)
print(out.shape)  # torch.Size([1, 16, 224, 224])
# 16 feature maps, each 224×224 — one per filter
```

Important number: 16 filters covering whole 224×224×3 image use 448 parameters. Fully-connected layer doing same mapping—150,528 inputs to 16 outputs—needs 2,408,448 weights. About 5,000× more. Gap grows as network gets deeper.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A 224 by 224 by 3 input, one 3 by 3 by 3 filter, and 16 filters making 16 output maps; the conv layer has 448 parameters while a fully connected layer would need 2,408,448."><title>A 224 by 224 by 3 input, one 3 by 3 by 3 filter, and 16 filters making 16 output maps; the conv layer has 448 parameters while a fully connected layer would need 2,408,448.</title><desc>Each filter spans all 3 input channels; 16 filters give 16 maps with only 448 weights, while a dense layer needs about 5,000× more.</desc>
<defs><marker id="b0901bam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="36" y="40" width="80" height="80"/>
<rect class="bx" x="28" y="48" width="80" height="80"/>
<rect class="bx" x="20" y="56" width="80" height="80"/>
<text class="s" x="60" y="158" text-anchor="middle">input</text>
<text class="mono s" x="60" y="174" text-anchor="middle">224×224×3</text>
<text class="s ac" x="166" y="60" text-anchor="middle">16 filters</text>
<rect class="bxa" x="158" y="72" width="24" height="24"/>
<rect class="bxa" x="154" y="76" width="24" height="24"/>
<rect class="bxa" x="150" y="80" width="24" height="24"/>
<text class="s" x="166" y="124" text-anchor="middle">1 filter</text>
<text class="mono s" x="166" y="140" text-anchor="middle">3×3×3</text>
<text class="s m" x="166" y="156" text-anchor="middle">27 w + 1 b</text>
<path class="la" d="M214,92 H268" marker-end="url(#b0901bam)"/>
<rect class="bxo" x="310" y="40" width="70" height="70"/>
<rect class="bxo" x="304" y="46" width="70" height="70"/>
<rect class="bxo" x="298" y="52" width="70" height="70"/>
<rect class="bxo" x="292" y="58" width="70" height="70"/>
<rect class="bxo" x="286" y="64" width="70" height="70"/>
<rect class="bxo" x="280" y="70" width="70" height="70"/>
<text class="s" x="330" y="158" text-anchor="middle">16 maps</text>
<text class="mono s" x="330" y="174" text-anchor="middle">224×224×16</text>
<text class="mono s" x="240" y="198" text-anchor="middle">(1,3,224,224) → (1,16,224,224)</text>
<text class="s" x="20" y="228">conv, 16 filters</text>
<rect class="bxo" x="150" y="217" width="2" height="16"/>
<text class="s ok" x="160" y="229">448</text>
<text class="s" x="20" y="254">dense 150,528→16</text>
<rect class="bxw" x="150" y="242" width="310" height="16"/>
<text class="s" x="158" y="254">2,408,448  (about 5,000× more)</text>
</svg>
<figcaption>Each filter spans all 3 input channels; 16 filters give 16 maps with only 448 weights, while a dense layer needs about 5,000× more.</figcaption>
</figure>

## Filters and Kernels — What the Network Actually Learns

We hand-built that vertical-edge kernel. Real CNN learns kernel weights through backpropagation. Network starts random, then adjusts weights to minimize loss. Nobody tells it to learn edges.

So what does it learn? Zeiler and Fergus showed this in 2013 by visualizing filters in trained CNNs. First layer learns **Gabor filters**: oriented edges and color blobs. Horizontal lines, vertical lines, diagonals, color-sensitive patches. These filters look almost same across networks and datasets. Visual alphabet.

Layers 2 and 3 combine edges into corners, T-junctions, simple textures like grids and stripes, small circles. By layers 4 and 5, filters respond to object parts: dog faces, wheels, eyes, text. Nobody fully knows why this hierarchy appears so reliably. Network gets only pixel inputs and labels, yet backprop rediscovers deep structure in visual information. Still striking.

For security camera, first layer learns person-silhouette edges. Next layers learn heads, limbs, torso parts. Deep layers assemble those into "person" vs "not person." All from labeled examples and gradient descent.

## Stride: How Far the Kernel Jumps

So far kernel moved one pixel at a time: **stride 1**. But kernel can skip positions. With **stride 2**, kernel jumps two pixels each move, visiting every other position in both directions. Output feature map becomes roughly half height and half width.

Back to security camera. Raw image might be 224×224—more resolution than needed. Stride-2 convolution in first layer drops it to 112×112, cutting data for later layers by 4×. One operation does feature extraction and downsampling.

```python
# Stride 1: output stays the same size (with padding)
conv_s1 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
x = torch.randn(1, 64, 224, 224)
print(conv_s1(x).shape)  # torch.Size([1, 128, 224, 224])

# Stride 2: output halved
conv_s2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
print(conv_s2(x).shape)  # torch.Size([1, 128, 112, 112])
```

ResNet uses stride-2 convolutions instead of pooling at downsampling points. Reason: stride-2 convolution has learnable weights, so network can learn best compression of spatial information. Pooling is fixed—max or average—with no learning. We come back to comparison in pooling section.

## Padding: Keeping Things the Same Size

Toy example showed this: 5×5 image with 3×3 kernel produced 3×3 output. We lost 2 pixels of width and 2 of height. Reason: kernel cannot center on border pixels without hanging off edge.

Two standard choices. **Valid padding** accepts shrinkage: compute only where kernel fully fits. 3×3 on 5×5 gives 3×3. Lose 1 pixel per side. **Same padding** adds zeros around border so output keeps input size. For 3×3 kernel, add 1 zero pixel on every side, turning 5×5 into 7×7; then kernel fits in 5 positions per dimension, so output returns to 5×5.

Why care? Without padding, feature map shrinks by (kernel\_size − 1) pixels every layer. In 20-layer network with 3×3 kernels, width drops by 40 pixels. 224-wide image becomes 184, and border information keeps disappearing. Same padding lets you stack many conv layers with no shrinkage, then downsample with stride or pooling when *you* choose.

```python
# Valid padding: output shrinks
conv_valid = nn.Conv2d(1, 1, kernel_size=3, padding=0)
x = torch.randn(1, 1, 32, 32)
print(conv_valid(x).shape)  # torch.Size([1, 1, 30, 30]) — lost 2 pixels

# Same padding: output size preserved
conv_same = nn.Conv2d(1, 1, kernel_size=3, padding=1)
print(conv_same(x).shape)   # torch.Size([1, 1, 32, 32])
```

## The Output Size Formula

First time I saw output-size formula, I memorized it and moved on. Felt like trivia. Then architecture design and shape bugs showed up. Turns out this one formula carries lot of weight.

```text
output_size = (W - K + 2P) / S + 1

# W = input width (or height)
# K = kernel size
# P = padding
# S = stride
```

Break it apart instead of memorizing. Start with input width W. Kernel needs K pixels, so it can start at positions 0 through W−K. That gives W−K+1 positions. Padding adds P pixels on each side, making width W+2P, so without stride you get (W + 2P − K + 1) positions. Stride S means visit every S-th position, so divide by S: (W − K + 2P) / S + 1.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="One padded row of 7 cells: a 3-wide kernel fits at 5 places with stride 1 and at 3 places with stride 2, matching the output size formula."><title>One padded row of 7 cells: a 3-wide kernel fits at 5 places with stride 1 and at 3 places with stride 2, matching the output size formula.</title><desc>Padding adds one zero cell per side; stride 1 visits 5 start places and stride 2 visits every other one, so 3.</desc>
<text class="h" x="20" y="22">one row: W=5, K=3, P=1</text>
<rect class="bx dash" x="120" y="40" width="34" height="34"/>
<text class="mono s m" x="137" y="62" text-anchor="middle">0</text>
<rect class="bx" x="156" y="40" width="34" height="34"/>
<text class="mono s" x="173" y="62" text-anchor="middle">x1</text>
<rect class="bx" x="192" y="40" width="34" height="34"/>
<text class="mono s" x="209" y="62" text-anchor="middle">x2</text>
<rect class="bx" x="228" y="40" width="34" height="34"/>
<text class="mono s" x="245" y="62" text-anchor="middle">x3</text>
<rect class="bx" x="264" y="40" width="34" height="34"/>
<text class="mono s" x="281" y="62" text-anchor="middle">x4</text>
<rect class="bx" x="300" y="40" width="34" height="34"/>
<text class="mono s" x="317" y="62" text-anchor="middle">x5</text>
<rect class="bx dash" x="336" y="40" width="34" height="34"/>
<text class="mono s m" x="353" y="62" text-anchor="middle">0</text>
<text class="s m" x="20" y="62">padded</text>
<path class="la" d="M122,91 V96 H224 V91"/>
<path class="la" d="M158,103 V108 H260 V103"/>
<path class="la" d="M194,115 V120 H296 V115"/>
<path class="la" d="M230,127 V132 H332 V127"/>
<path class="la" d="M266,139 V144 H368 V139"/>
<text class="s" x="20" y="124">stride 1</text>
<text class="s ac" x="384" y="124">5 places</text>
<path class="lo" d="M122,167 V172 H224 V167"/>
<path class="lo" d="M194,179 V184 H296 V179"/>
<path class="lo" d="M266,191 V196 H368 V191"/>
<text class="s" x="20" y="188">stride 2</text>
<text class="s ok" x="384" y="188">3 places</text>
<text class="mono s" x="20" y="230">S=1: (5 − 3 + 2×1)/1 + 1 = 5</text>
<text class="mono s" x="20" y="250">S=2: (5 − 3 + 2×1)/2 + 1 = 3</text>
</svg>
<figcaption>Padding adds one zero cell per side; stride 1 visits 5 start places and stride 2 visits every other one, so 3.</figcaption>
</figure>

```python
# Let's verify with our running example
# Security camera image: W=224, 3×3 kernel, padding=1, stride=1
# (224 - 3 + 2×1) / 1 + 1 = 224  ← same padding preserves size

# First downsample: W=224, 3×3 kernel, padding=1, stride=2
# (224 - 3 + 2) / 2 + 1 = 223/2 + 1 = 111 + 1 = 112  (floor division)
# ResNet's opening: W=224, 7×7 kernel, padding=3, stride=2
# (224 - 7 + 6) / 2 + 1 = 223/2 + 1 = 112  ← exactly what ResNet does
```

When division is not exact, PyTorch floors result. Formula also extends to dilated convolutions—next section—by replacing K with effective kernel size K + (K−1) × (dilation−1).

## Dilation: Seeing Wider Without More Weights

Standard 3×3 kernel sees 3×3 patch. Need wider view without bigger kernel? Use **dilated convolution** (or **atrous convolution**). It spaces kernel elements with gaps. Dilation=2 spreads 9 weights across 5×5 area. Dilation=3 spreads them across 7×7. Same 9 parameters. Much wider view.

```python
# Standard 3×3: covers 3×3 area, 9 weights
conv_d1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, dilation=1)

# Dilation=2: covers 5×5 area, still 9 weights
conv_d2 = nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2)

# Dilation=4: covers 9×9 area, still 9 weights
conv_d4 = nn.Conv2d(64, 64, kernel_size=3, padding=4, dilation=4)

x = torch.randn(1, 64, 32, 32)
print(conv_d1(x).shape)  # [1, 64, 32, 32]
print(conv_d2(x).shape)  # [1, 64, 32, 32]
print(conv_d4(x).shape)  # [1, 64, 32, 32]
# Same output sizes, but each "sees" a different area of the input
```

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Three 9 by 9 grids: the 9 kernel taps cover a 3 by 3 area at dilation 1, a 5 by 5 area at dilation 2, and a 9 by 9 area at dilation 4."><title>Three 9 by 9 grids: the 9 kernel taps cover a 3 by 3 area at dilation 1, a 5 by 5 area at dilation 2, and a 9 by 9 area at dilation 4.</title><desc>The same 9 taps spread out as dilation grows, so the view widens from 3×3 to 5×5 to 9×9 with no new weights.</desc>
<text class="h" x="78.5" y="26" text-anchor="middle">dilation 1</text>
<path class="gr" d="M20,40 h117 M20,53 h117 M20,66 h117 M20,79 h117 M20,92 h117 M20,105 h117 M20,118 h117 M20,131 h117 M20,144 h117 M20,157 h117 M20,40 v117 M33,40 v117 M46,40 v117 M59,40 v117 M72,40 v117 M85,40 v117 M98,40 v117 M111,40 v117 M124,40 v117 M137,40 v117"/>
<rect class="ln dash" x="57" y="77" width="43" height="43"/>
<rect class="fa" x="61" y="81" width="9" height="9"/>
<rect class="fa" x="61" y="94" width="9" height="9"/>
<rect class="fa" x="61" y="107" width="9" height="9"/>
<rect class="fa" x="74" y="81" width="9" height="9"/>
<rect class="fa" x="74" y="94" width="9" height="9"/>
<rect class="fa" x="74" y="107" width="9" height="9"/>
<rect class="fa" x="87" y="81" width="9" height="9"/>
<rect class="fa" x="87" y="94" width="9" height="9"/>
<rect class="fa" x="87" y="107" width="9" height="9"/>
<text class="s" x="78.5" y="178" text-anchor="middle">3×3 area</text>
<text class="s m" x="78.5" y="196" text-anchor="middle">9 weights</text>
<text class="h" x="240.5" y="26" text-anchor="middle">dilation 2</text>
<path class="gr" d="M182,40 h117 M182,53 h117 M182,66 h117 M182,79 h117 M182,92 h117 M182,105 h117 M182,118 h117 M182,131 h117 M182,144 h117 M182,157 h117 M182,40 v117 M195,40 v117 M208,40 v117 M221,40 v117 M234,40 v117 M247,40 v117 M260,40 v117 M273,40 v117 M286,40 v117 M299,40 v117"/>
<rect class="ln dash" x="206" y="64" width="69" height="69"/>
<rect class="fa" x="210" y="68" width="9" height="9"/>
<rect class="fa" x="210" y="94" width="9" height="9"/>
<rect class="fa" x="210" y="120" width="9" height="9"/>
<rect class="fa" x="236" y="68" width="9" height="9"/>
<rect class="fa" x="236" y="94" width="9" height="9"/>
<rect class="fa" x="236" y="120" width="9" height="9"/>
<rect class="fa" x="262" y="68" width="9" height="9"/>
<rect class="fa" x="262" y="94" width="9" height="9"/>
<rect class="fa" x="262" y="120" width="9" height="9"/>
<text class="s" x="240.5" y="178" text-anchor="middle">5×5 area</text>
<text class="s m" x="240.5" y="196" text-anchor="middle">9 weights</text>
<text class="h" x="402.5" y="26" text-anchor="middle">dilation 4</text>
<path class="gr" d="M344,40 h117 M344,53 h117 M344,66 h117 M344,79 h117 M344,92 h117 M344,105 h117 M344,118 h117 M344,131 h117 M344,144 h117 M344,157 h117 M344,40 v117 M357,40 v117 M370,40 v117 M383,40 v117 M396,40 v117 M409,40 v117 M422,40 v117 M435,40 v117 M448,40 v117 M461,40 v117"/>
<rect class="ln dash" x="342" y="38" width="121" height="121"/>
<rect class="fa" x="346" y="42" width="9" height="9"/>
<rect class="fa" x="346" y="94" width="9" height="9"/>
<rect class="fa" x="346" y="146" width="9" height="9"/>
<rect class="fa" x="398" y="42" width="9" height="9"/>
<rect class="fa" x="398" y="94" width="9" height="9"/>
<rect class="fa" x="398" y="146" width="9" height="9"/>
<rect class="fa" x="450" y="42" width="9" height="9"/>
<rect class="fa" x="450" y="94" width="9" height="9"/>
<rect class="fa" x="450" y="146" width="9" height="9"/>
<text class="s" x="402.5" y="178" text-anchor="middle">9×9 area</text>
<text class="s m" x="402.5" y="196" text-anchor="middle">9 weights</text>
<text class="mono s" x="240" y="222" text-anchor="middle">area = K + (K−1)(d−1)</text>
</svg>
<figcaption>The same 9 taps spread out as dilation grows, so the view widens from 3×3 to 5×5 to 9×9 with no new weights.</figcaption>
</figure>

DeepLab uses dilated convolutions heavily to keep spatial resolution while capturing large context. WaveNet uses growing dilation (1, 2, 4, 8, 16, ...) to capture long-range time dependencies without parameter explosion. Padding math still bites sometimes: effective kernel size is K + (K−1) × (dilation−1), and "same" padding must match half of that. Check with quick shape test.

#### Gridding artifacts

Dilated convolutions skip intermediate positions, so fine-grained patterns in gaps can get missed. Stack many layers with same dilation and you get **gridding artifacts**: grid-like output patterns where some pixels never contributed directly. Fix: mix dilation rates like 1, 2, 4 across successive layers so gaps fill in. DeepLab v3 does this.

## 1×1 Convolutions — The Surprisingly Powerful Pixel-Wise Mixer

A 1×1 convolution sounds useless. It sees one pixel at a time—no spatial context, no neighbors. But one "pixel" in feature map is channel vector. If input has 256 channels, 1×1 convolution takes those 256 values at each location and computes weighted sum plus bias and nonlinearity, producing new channel value. Per-pixel fully-connected layer across channels. Tiny MLP applied independently at every spatial location.

The "Network in Network" paper (Lin et al., 2013) introduced this idea. Very useful. GoogLeNet uses 1×1 convolutions as **bottleneck layers**: before expensive 3×3 or 5×5 convolution, 1×1 conv cuts channels from 256 to 64. Then 3×3 conv runs on 64 instead of 256, cutting compute by 4×. ResNet bottleneck uses same pattern: 1×1 reduce channels → 3×3 process spatially → 1×1 expand back.

```python
# 1×1 conv as a channel reducer (bottleneck)
reduce = nn.Conv2d(256, 64, kernel_size=1)  # 256 channels → 64 channels
expand = nn.Conv2d(64, 256, kernel_size=1)  # 64 channels → 256 channels

x = torch.randn(1, 256, 56, 56)
print(reduce(x).shape)  # [1, 64, 56, 56] — spatial unchanged, channels reduced
print(expand(reduce(x)).shape)  # [1, 256, 56, 56] — restored

# ResNet bottleneck pattern: reduce → spatial conv → expand
bottleneck = nn.Sequential(
    nn.Conv2d(256, 64, kernel_size=1, bias=False),     # reduce: 256 → 64
    nn.BatchNorm2d(64),
    nn.ReLU(inplace=True),
    nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),  # spatial: 3×3 on 64 channels
    nn.BatchNorm2d(64),
    nn.ReLU(inplace=True),
    nn.Conv2d(64, 256, kernel_size=1, bias=False),     # expand: 64 → 256
    nn.BatchNorm2d(256),
)
print(sum(p.numel() for p in bottleneck.parameters()))  # ~70K vs ~590K for a direct 3×3 on 256 channels
```

For security camera, 1×1 convolution lets network mix 256 feature detectors at each pixel—"strong edge + strong skin-color + weak texture" becomes "likely person" at this location—without looking at neighbors yet.

## Pooling: Throwing Away the Right Information

Convolutions detect patterns. Pooling compresses result. Idea: once you know "vertical edge exists somewhere in this 2×2 region," exact pixel matters less. Pooling slides small window over feature map, usually 2×2 with stride 2, and reduces each window to one value, halving width and height.

### Max Pooling

**Max pooling** keeps largest value in each window. If activations in 2×2 region are [0.1, 0.3, 2.8, 0.5], output is 2.8: strongest edge response here. Exact sub-pixel location gets dropped. Good side effect: small input shifts—person moves slightly—do not change max. This gives **translation invariance**, beyond convolution's translation equivariance.

```python
pool = nn.MaxPool2d(kernel_size=2, stride=2)

# Simulate a feature map from our security camera
x = torch.randn(1, 64, 112, 112)
print(pool(x).shape)  # [1, 64, 56, 56] — halved spatial dims, channels untouched

# Max pooling has zero learnable parameters
print(sum(p.numel() for p in pool.parameters()))  # 0
```

### Average Pooling

Average pooling uses mean instead of max. Max pooling asks "is feature present *anywhere* here?" Average pooling asks "how much of this feature is present *on average*?" Smoother, less aggressive. In practice, max pooling dominates middle layers because strongest-response behavior works better for classification. Average pooling shows up mainly at end as global average pooling.

### Strided Convolution as an Alternative

Third option: skip pooling and use stride-2 convolution for downsampling. "Striving for Simplicity" (Springenberg et al., 2014) showed this works as well or better. Advantage: strided convolution has learnable parameters, so network learns *how* to downsample instead of taking fixed max or average. ResNet uses this. Trade-off: pooling is parameter-free and cheap; strided convs add weights and compute.

| **Method** | **Learnable** | **Parameters** | **Best For** |
|---|---|---|---|
| Max pool 2×2 | No | 0 | Feature detection, keeping strongest activations |
| Average pool 2×2 | No | 0 | Smooth aggregation, averaging responses |
| Global average pool | No | 0 | Replacing FC layers, classification heads |
| Stride-2 conv 3×3 | Yes | K²·C\_in·C\_out | Modern architectures, learnable downsampling |

## Global Average Pooling — The FC Layer Killer

**Global average pooling** (GAP) pushes average pooling to limit: window covers whole feature map. If last convolutional layer outputs (batch, 512, 7, 7), GAP averages each 7×7 map into one number, producing (batch, 512). One scalar per channel. Done.

Why big deal? Before GAP, networks like VGG ended with fully-connected layers. VGG's first FC layer took 7×7×512 = 25,088 values and connected them to 4,096 neurons. That one layer had **102 million parameters**—over 70% of VGG's whole budget—and did no feature extraction. GAP replaces it with parameter-free averaging, then one small FC classifier: 512 × 1,000 = 512,000 parameters. About 200× fewer.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Global average pooling turns an 8 by 512 by 7 by 7 tensor into 8 by 512, then a small linear layer; its head has about 512 thousand parameters against about 102 million in the first VGG fully connected layer."><title>Global average pooling turns an 8 by 512 by 7 by 7 tensor into 8 by 512, then a small linear layer; its head has about 512 thousand parameters against about 102 million in the first VGG fully connected layer.</title><desc>GAP averages each 7×7 map to one number, so the head needs about 200× fewer weights than the first VGG dense layer.</desc>
<defs><marker id="b0901gam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0901gm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="110" height="34" rx="5"/>
<text class="mono s" x="75" y="52" text-anchor="middle">(8,512,7,7)</text>
<path class="la" d="M134,47 H184" marker-end="url(#b0901gam)"/>
<text class="s ac" x="160" y="40" text-anchor="middle">GAP</text>
<rect class="bxa" x="190" y="30" width="90" height="34" rx="5"/>
<text class="mono s" x="235" y="52" text-anchor="middle">(8,512)</text>
<path class="ln" d="M284,47 H324" marker-end="url(#b0901gm)"/>
<text class="s" x="304" y="40" text-anchor="middle">FC</text>
<rect class="bxo" x="330" y="30" width="130" height="34" rx="5"/>
<text class="mono s" x="395" y="52" text-anchor="middle">(8,2)</text>
<text class="s m" x="75" y="84" text-anchor="middle">512 maps, 7×7</text>
<text class="s m" x="235" y="84" text-anchor="middle">1 number/map</text>
<text class="s m" x="395" y="84" text-anchor="middle">person / no</text>
<text class="s m" x="20" y="118">head params, 1,000 ImageNet classes</text>
<text class="s" x="20" y="146">VGG FC1</text>
<rect class="bxw" x="120" y="132" width="340" height="22"/>
<text class="s" x="130" y="148">≈102 million</text>
<text class="s m" x="20" y="170">25,088 → 4,096</text>
<text class="s" x="20" y="204">GAP + FC</text>
<rect class="bxo" x="120" y="190" width="2" height="22"/>
<text class="s ok" x="130" y="206">512,000 (about 200× fewer)</text>
<text class="s m" x="20" y="228">512 → 1,000</text>
</svg>
<figcaption>GAP averages each 7×7 map to one number, so the head needs about 200× fewer weights than the first VGG dense layer.</figcaption>
</figure>

GoogLeNet popularized this in 2014, and now it is nearly universal. GAP also regularizes structure: fewer parameters, less overfitting. It also gives **input-size flexibility**: with no FC layers expecting fixed size, model can take images of many resolutions. Convolutional layers make feature maps of different spatial sizes; GAP collapses them to same channel vector anyway.

```python
# Global Average Pooling in our security camera classifier
gap = nn.AdaptiveAvgPool2d(1)  # output 1×1 regardless of input spatial size

features = torch.randn(8, 512, 7, 7)  # batch of 8, 512 channels, 7×7 spatial
out = gap(features)            # (8, 512, 1, 1)
out = out.flatten(1)           # (8, 512) — ready for the classifier

# Complete classification head
classifier = nn.Sequential(
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Dropout(0.2),
    nn.Linear(512, 2)   # person vs no-person for our camera
)
# Total classifier params: 512 × 2 + 2 = 1,026. That's it.
```

## Feature Hierarchies — The Deep Reason CNNs Work

We built individual pieces. Now stack them. This is core idea for why CNNs work so well, and why transfer learning works.

When convolutional layers stack, each layer builds on features from layer below. First layer sees raw pixels, so it learns simple patterns: edges, color blobs, brightness gradients. Second layer combines those into corners and arcs. Third and fourth layers turn corners and textures into parts: eye, wheel, window frame. By layer five and deeper, network recognizes whole objects and scenes.

Zeiler and Fergus (2013) visualized this clearly. Layer 1 learns Gabor-like edge filters. Layers 2–3 learn texture and corner detectors. Layers 4–5 learn neurons that fire for dog faces, bird legs, bicycle wheels. Remarkable part: backpropagation and labels alone create this hierarchy. Nobody hard-codes "edges first, then corners, then parts." Learning finds it.

For security camera, early layers find outlines and textures in frame. Middle layers assemble head shapes, arm-like limbs, torso regions. Deep layers combine parts into whole "person" detector. This hierarchy powers **transfer learning**: early features like edges, textures, corners help in almost any visual task. Take ResNet trained on ImageNet's 1,000 classes, fine-tune it for person detection, keep early layers almost unchanged, retrain deeper task-specific layers.

## Receptive Field — What Each Neuron Can "See"

**Receptive field** of neuron is region of original image that can influence that neuron's output. This matters for architecture design. Easy to miss until it bites.

One 3×3 conv layer gives each output neuron 3×3 view of input. Stack second 3×3 layer: layer-2 neuron sees 3×3 region of layer-1 output, and each of those already saw 3×3 of input, so coverage becomes 5×5. Add third 3×3 layer and coverage becomes 7×7. Pattern: each 3×3 layer adds 2 to receptive field.

```python
# Theoretical receptive field after L layers of K×K conv, stride 1:
# RF = L × (K - 1) + 1
#
# K=3, L=1:  RF = 3
# K=3, L=2:  RF = 5
# K=3, L=3:  RF = 7
# K=3, L=5:  RF = 11
# K=3, L=10: RF = 21

# This is why VGG chose to stack 3×3 layers:
# Two 3×3 layers = 5×5 receptive field, 2 × (3×3) = 18 params per channel pair
# One 5×5 layer  = 5×5 receptive field, 25 params per channel pair
# Same receptive field, fewer parameters, PLUS an extra nonlinearity between layers
```

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Three stacked 3-wide layers in one dimension: the top neuron sees 3 neurons in layer 2, 5 in layer 1 and 7 input pixels."><title>Three stacked 3-wide layers in one dimension: the top neuron sees 3 neurons in layer 2, 5 in layer 1 and 7 input pixels.</title><desc>Each 3×3 layer adds 2 to the view: one layer sees 3 pixels, two see 5, three see 7.</desc>
<rect class="bxa" x="225" y="40" width="30" height="26" rx="4"/>
<text class="s" x="20" y="58">layer 3</text>
<text class="s ac" x="384" y="58">sees 7</text>
<rect class="bx" x="189" y="90" width="30" height="26" rx="4"/>
<rect class="bx" x="225" y="90" width="30" height="26" rx="4"/>
<rect class="bx" x="261" y="90" width="30" height="26" rx="4"/>
<text class="s" x="20" y="108">layer 2</text>
<text class="s ac" x="384" y="108">sees 5</text>
<rect class="bx" x="153" y="140" width="30" height="26" rx="4"/>
<rect class="bx" x="189" y="140" width="30" height="26" rx="4"/>
<rect class="bx" x="225" y="140" width="30" height="26" rx="4"/>
<rect class="bx" x="261" y="140" width="30" height="26" rx="4"/>
<rect class="bx" x="297" y="140" width="30" height="26" rx="4"/>
<text class="s" x="20" y="158">layer 1</text>
<text class="s ac" x="384" y="158">sees 3</text>
<rect class="bx" x="117" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="153" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="189" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="225" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="261" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="297" y="190" width="30" height="26" rx="4"/>
<rect class="bx" x="333" y="190" width="30" height="26" rx="4"/>
<text class="s" x="20" y="208">input</text>
<path class="ln" d="M240,66 L204,90"/>
<path class="ln" d="M240,66 L240,90"/>
<path class="ln" d="M240,66 L276,90"/>
<path class="ln" d="M204,116 L168,140"/>
<path class="ln" d="M204,116 L204,140"/>
<path class="ln" d="M204,116 L240,140"/>
<path class="ln" d="M240,116 L204,140"/>
<path class="ln" d="M240,116 L240,140"/>
<path class="ln" d="M240,116 L276,140"/>
<path class="ln" d="M276,116 L240,140"/>
<path class="ln" d="M276,116 L276,140"/>
<path class="ln" d="M276,116 L312,140"/>
<path class="ln" d="M168,166 L132,190"/>
<path class="ln" d="M168,166 L168,190"/>
<path class="ln" d="M168,166 L204,190"/>
<path class="ln" d="M204,166 L168,190"/>
<path class="ln" d="M204,166 L204,190"/>
<path class="ln" d="M204,166 L240,190"/>
<path class="ln" d="M240,166 L204,190"/>
<path class="ln" d="M240,166 L240,190"/>
<path class="ln" d="M240,166 L276,190"/>
<path class="ln" d="M276,166 L240,190"/>
<path class="ln" d="M276,166 L276,190"/>
<path class="ln" d="M276,166 L312,190"/>
<path class="ln" d="M312,166 L276,190"/>
<path class="ln" d="M312,166 L312,190"/>
<path class="ln" d="M312,166 L348,190"/>
<text class="mono s" x="240" y="240" text-anchor="middle">RF = L×(K−1)+1 = 3×2+1 = 7</text>
</svg>
<figcaption>Each 3×3 layer adds 2 to the view: one layer sees 3 pixels, two see 5, three see 7.</figcaption>
</figure>

Last point matters. Two 3×3 layers with ReLU between them are more expressive than one 5×5 layer with same receptive field, because nonlinearity lets network represent more functions. This was VGG's key insight. Many later architectures followed.

Stride and pooling grow receptive field faster. Stride-2 layer doubles later receptive-field growth because each pixel in downsampled map corresponds to 2× wider input region. This is why architectures downsample progressively: deep layers must "see" whole objects.

### Effective vs. Theoretical Receptive Field

Here comes humbling part. **Theoretical receptive field** is full input region that *could* influence neuron. **Effective receptive field** (Luo et al., 2016) is region that *actually does* influence it strongly. Real influence looks Gaussian: center pixels matter most, border pixels barely matter. Effective receptive field is often much smaller than theoretical one, roughly scaling with square root.

Practical consequence is direct. If security-camera image has person covering 200×200 pixels, detection layer's *effective* receptive field must cover at least 200×200. Theoretical receptive field may need 400×400 or more to get that. If network misses large objects, first check receptive field size. If too small, no amount of data or training time fixes it. Architecture blocks solution.

#### Receptive field debugging tip

When model fails on large objects but handles small ones, calculate effective receptive field at detection layer. If smaller than target objects, change architecture: add layers, bigger strides, dilated convolutions, or feature pyramid network. Structural problem, not data problem.

## Depthwise Separable Convolutions — The Efficiency Revolution

Standard convolution does two jobs at once: spatial filtering across height and width, and channel mixing across channels. **Depthwise separable convolution** splits them into two steps. Savings are huge.

Standard 3×3 convolution with 256 input and 256 output channels has 589,824 parameters. Depthwise separable version uses two steps. First, **depthwise convolution**: one 3×3 filter per input channel. That is 256 filters × 9 weights = 2,304 parameters. Channels get spatial filtering, but do not mix yet. Second, **pointwise convolution**: 1×1 convolution mixes 256 filtered channels into 256 output channels. That is 65,536 parameters. Total: 67,840. About 8.7× fewer than standard convolution.

```python
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # Depthwise: one filter per input channel (groups=in_ch)
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size,
            stride=stride, padding=padding, groups=in_ch, bias=False
        )
        # Pointwise: 1×1 conv mixes channels
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

# Compare
dw_sep = DepthwiseSeparableConv(256, 256)
standard = nn.Conv2d(256, 256, 3, padding=1)

dw_params = sum(p.numel() for p in dw_sep.parameters())
std_params = sum(p.numel() for p in standard.parameters())
print(f"Depthwise separable: {dw_params:,}")   # 67,840
print(f"Standard:            {std_params:,}")   # 590,080
print(f"Reduction:           {std_params / dw_params:.1f}×")  # ~8.7×
```

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Bar chart of parameters for 256 to 256 channels: standard 3 by 3 conv 589,824; depthwise 2,304; pointwise 65,536; separable total 67,840."><title>Bar chart of parameters for 256 to 256 channels: standard 3 by 3 conv 589,824; depthwise 2,304; pointwise 65,536; separable total 67,840.</title><desc>Splitting the conv into a depthwise 3×3 and a pointwise 1×1 keeps the channel counts but cuts weights about 8.7×.</desc>
<text class="h" x="20" y="22">weights, 256 → 256 channels</text>
<text class="s" x="20" y="54">standard 3×3</text>
<rect class="bxw" x="150" y="40" width="310" height="22"/>
<text class="s" x="158" y="56">589,824</text>
<text class="s" x="20" y="96">depthwise 3×3</text>
<rect class="bxa" x="150" y="82" width="2" height="22"/>
<text class="s" x="160" y="98">2,304 (256×9)</text>
<text class="s" x="20" y="134">pointwise 1×1</text>
<rect class="bxa" x="150" y="120" width="34" height="22"/>
<text class="s" x="192" y="136">65,536 (256×256)</text>
<text class="s" x="20" y="172">separable sum</text>
<rect class="bxo" x="150" y="158" width="36" height="22"/>
<text class="s ok" x="194" y="174">67,840: 8.7× fewer</text>
<text class="mono s" x="20" y="206">cost ratio ≈ 1/C_out + 1/K²</text>
<text class="mono s m" x="20" y="226">K=3, large C_out → about 1/9</text>
</svg>
<figcaption>Splitting the conv into a depthwise 3×3 and a pointwise 1×1 keeps the channel counts but cuts weights about 8.7×.</figcaption>
</figure>

General cost ratio is 1/C\_out + 1/K². For large C\_out and K=3, that is about 1/9, so roughly 9× reduction. MobileNet V1 built whole architecture on this idea and reached AlexNet-level accuracy with 1/30th computation. MobileNet V2 added **inverted residuals**: expand with 1×1 conv, apply depthwise conv in expanded space, then project back down with another 1×1. EfficientNet later used depthwise separable convolutions as core block, scaling width, depth, and resolution together with compound scaling.

For security camera on cheap edge device with limited compute, depthwise separable convolutions can mean 2 frames per second vs 30 frames per second. Accuracy trade-off exists, but often stays small enough for real use.

## Transposed Convolutions — Going Back Up

So far everything went *down*: extract features, reduce spatial resolution. Some tasks must go back *up*. Semantic segmentation needs per-pixel labels, so small feature map must expand back to full image. Autoencoders reconstruct input. GANs generate images from low-dimensional noise. All need upsampling.

**Transposed convolution** (often misleadingly called "deconvolution") does this. Conceptually, it inserts zeros between input elements to spread them out, then applies regular convolution to fill gaps. Output becomes larger than input.

```python
# Transposed conv: double the spatial dimensions
up = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)

x = torch.randn(1, 256, 14, 14)
print(up(x).shape)  # torch.Size([1, 128, 28, 28])
# Output size for transposed conv:
# out = (in - 1) × stride - 2 × padding + kernel_size
# (14 - 1) × 2 - 2 × 1 + 4 = 26 - 2 + 4 = 28
```

Well-known problem exists. When stride does not divide kernel size evenly, transposed convolution creates uneven overlap: some output pixels get contributions from more kernel positions than others. Result: **checkerboard artifacts**, visible grid patterns in output. Odena et al. analyzed this and proposed cleaner alternative: **bilinear upsampling followed by regular convolution**. Upsampling does smooth resizing. Convolution learns features. Most modern architectures use this.

```python
# Clean alternative: upsample then convolve
class SmoothUpsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))

smooth = SmoothUpsample(256, 128)
x = torch.randn(1, 256, 14, 14)
print(smooth(x).shape)  # [1, 128, 28, 28] — no checkerboard
```

If security camera system needed pixel-level mask—where person is in frame—we would need decoder-path upsampling. Bilinear-then-conv is safer default.

## The Conv-BN-ReLU Block — Putting It All Together

In practice, modern architectures almost never use bare Conv2d layers. Standard block is **Conv → BatchNorm → ReLU**, repeated many times. Build one first. Then build complete feature extractor for security camera.

```python
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        # bias=False because BatchNorm has its own bias parameter
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size,
                              stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))
```

bias=False matters. BatchNorm subtracts mean, divides by standard deviation, then applies its own learnable shift and scale. Any bias from convolution gets canceled immediately. Waste. Setting bias=False saves one parameter per output channel and removes redundant freedom that can slow optimization.

Now wire full security-camera classifier. Watch dimensions. This is CNN rhythm: spatial size goes down, channel count goes up.

```python
# Complete security camera person detector
model = nn.Sequential(
    # Stage 1: 224×224×3 → 224×224×64
    ConvBlock(3, 64),
    ConvBlock(64, 64),
    nn.MaxPool2d(2, 2),               # → 112×112×64

    # Stage 2: 112×112×64 → 112×112×128
    ConvBlock(64, 128),
    ConvBlock(128, 128),
    nn.MaxPool2d(2, 2),               # → 56×56×128

    # Stage 3: 56×56×128 → 28×28×256 (stride-2 conv instead of pool)
    ConvBlock(128, 256, stride=2),
    ConvBlock(256, 256),

    # Classification head
    nn.AdaptiveAvgPool2d(1),          # → 1×1×256
    nn.Flatten(),                      # → 256
    nn.Linear(256, 2)                  # → person / no-person
)

x = torch.randn(2, 3, 224, 224)
print(model(x).shape)  # torch.Size([2, 2])

total = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total:,}")  # ~1.15M — fits on almost any device
```

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="The security camera model as stacked tensors: 224 by 224 by 3, then 64, 128 and 256 channels while space shrinks to 112, 56 and 28, then global pooling to 256 numbers and a linear layer to 2 classes."><title>The security camera model as stacked tensors: 224 by 224 by 3, then 64, 128 and 256 channels while space shrinks to 112, 56 and 28, then global pooling to 256 numbers and a linear layer to 2 classes.</title><desc>Read top to bottom: bar width is spatial size, bar height is channel count; space shrinks while channels grow.</desc>
<defs><marker id="b0901im" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="145" y="30" width="200" height="4"/>
<text class="s" x="20" y="36">input</text>
<text class="mono s" x="360" y="36">224×224×3</text>
<rect class="bxa" x="145" y="68" width="200" height="8"/>
<text class="s" x="20" y="76">2×ConvBlock</text>
<text class="mono s" x="360" y="76">224×224×64</text>
<rect class="bx" x="195" y="108" width="100" height="8"/>
<text class="s" x="20" y="116">MaxPool 2×2</text>
<text class="mono s" x="360" y="116">112×112×64</text>
<rect class="bxa" x="195" y="144" width="100" height="16"/>
<text class="s" x="20" y="156">2×ConvBlock</text>
<text class="mono s" x="360" y="156">112×112×128</text>
<rect class="bx" x="220" y="184" width="50" height="16"/>
<text class="s" x="20" y="196">MaxPool 2×2</text>
<text class="mono s" x="360" y="196">56×56×128</text>
<rect class="bxa" x="232.5" y="216" width="25" height="32"/>
<text class="s" x="20" y="236">conv s2+conv</text>
<text class="mono s" x="360" y="236">28×28×256</text>
<rect class="bxo" x="243" y="256" width="4" height="32"/>
<text class="s" x="20" y="276">GAP+Flatten</text>
<text class="mono s" x="360" y="276">256</text>
<rect class="bxo" x="243" y="310" width="4" height="4"/>
<text class="s" x="20" y="316">Linear</text>
<text class="mono s" x="360" y="316">2 classes</text>
<path class="ln" d="M128,22 V318" marker-end="url(#b0901im)"/>
</svg>
<figcaption>Read top to bottom: bar width is spatial size, bar height is channel count; space shrinks while channels grow.</figcaption>
</figure>

#### The universal pattern

224 → 112 → 56 → 28 → 1 in space, and 3 → 64 → 128 → 256 in channels. Every major classification architecture follows this rhythm: trade spatial resolution for richer features. Early layers know *where* things are at high resolution. Deep layers know *what* things are with many feature channels.

## Parameter Count: Where the Memory Goes

Computing parameter counts in your head is practical skill. It shows where memory goes, which layers dominate training time, and whether model fits deployment device. Formula for one convolution layer:

```python
# params = (K × K × C_in + bias) × C_out
# with bias=True:  bias = 1
# with bias=False: bias = 0

# Conv2d(3, 64, 7) with bias:
# (7 × 7 × 3 + 1) × 64 = 148 × 64 = 9,472

# Conv2d(64, 128, 3) with bias:
# (3 × 3 × 64 + 1) × 128 = 577 × 128 = 73,856

# Conv2d(512, 512, 3) with bias:
# (3 × 3 × 512 + 1) × 512 = 4,609 × 512 = 2,359,808  ← 2.3M in one layer
```

Notice parameter count scales with *square* of channel count (C\_in × C\_out). 512→512 layer has about 250× more parameters than 3→64 layer. This is why VGG-16, with wide 512-channel layers, reaches 138M parameters. This is also why depthwise separable convolutions exist: they break C\_in × C\_out coupling.

```python
# Verify with PyTorch
layers = [
    ("Conv2d(3, 64, 7)",    nn.Conv2d(3, 64, 7)),
    ("Conv2d(64, 128, 3)",  nn.Conv2d(64, 128, 3)),
    ("Conv2d(512, 512, 3)", nn.Conv2d(512, 512, 3)),
]
for name, layer in layers:
    params = sum(p.numel() for p in layer.parameters())
    print(f"{name:25s} → {params:>10,} parameters")

# For our security camera model (~1.15M), the vast majority sits in
# the 128→256 and 256→256 stages. The 3→64 layers are tiny.
```

## Recall
1. Which three image facts do convolutional layers give that fully-connected layers do not?
2. Use the output size formula for W=224, a 7×7 kernel, padding 3, stride 2. What is the output size?
3. Why does global average pooling remove so many parameters compared with VGG's first FC layer?
4. Why do two stacked 3×3 layers beat one 5×5 layer?
5. How many parameters does a depthwise separable 3×3 conv with 256 in and 256 out channels use, and how does that compare with a standard conv?
6. Why do we set bias=False on a convolution that feeds into BatchNorm?

<details><summary>Answers</summary>

1. Local connectivity (nearby pixels relate more), weight sharing (same pattern means same thing anywhere), and translation equivariance (when the pattern shifts, the output shifts the same way).
2. (224 − 7 + 6) / 2 + 1 = 112 (PyTorch floors the division). This is exactly ResNet's opening layer.
3. VGG's first FC layer connected 7×7×512 = 25,088 values to 4,096 neurons: about 102 million parameters, over 70% of the model. GAP averages each channel map with zero parameters, so the head needs only a small classifier (512 × 1,000 = 512,000), about 200× fewer.
4. They give the same 5×5 receptive field with fewer weights (18 vs 25 per channel pair) and add an extra nonlinearity between them, so they are more expressive.
5. Depthwise 256 × 9 = 2,304 plus pointwise 256 × 256 = 65,536, total 67,840, versus 589,824 for a standard 3×3 conv: about 8.7× fewer.
6. BatchNorm subtracts the mean and adds its own learnable shift, so the conv bias gets canceled. It is a wasted parameter and redundant freedom that can slow optimization.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [101 — Transpose and stride changes, reshape with -1, flatten vs ravel, batches and images](../topics/101-transpose-and-stride-changes-reshape-with-1-flatten-vs-ravel-batches-and-images.html)
- [109 — Broadcasting in practice: pairwise distances, batch norm](../topics/109-broadcasting-in-practice-pairwise-distances-batch-norm.html)
