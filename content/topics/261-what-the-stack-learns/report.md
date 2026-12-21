# 261 — What the stack learns

**Part:** 07 Computer Vision > Image as Tensor → Convolution → Building Blocks > What the stack learns
**Status:** done
**Started:** 2026-12-22
**Method:** read the primary sources → keep quotes → grow the two halves (feature hierarchy, receptive field) → synthesize

## What we are looking at

One convolution is a filter. A stack of convolutions is a *representation learner*, and it changes in two ways as it gets deeper:

1. **Feature hierarchy** — what a unit responds to gets more abstract: edges, then textures, then parts, then objects.
2. **Receptive field** — how much of the input a unit can see grows with depth, so later units can combine evidence from a wider region.

They are two views of the same stack. The hierarchy says *what* is computed; the receptive field says *where it can come from*. This note covers both, with the numbers and the sources.

## Part 1 — Feature hierarchies

### The biological template: simple and complex cells

Hubel and Wiesel (1959, 1962) found two kinds of cells in cat visual cortex:

- **Simple cells** respond to an oriented edge or bar at a precise position in the visual field.
- **Complex cells** respond to the same kind of feature over a wider area, and keep responding when the stimulus shifts a little.

That is already a hierarchy in miniature: a precise detector, followed by a stage that pools over position. They also showed that the arrangement is hierarchical across areas (retina → LGN → V1 → higher cortex), with progressively more complex and more tolerant responses. Modern CNNs are the same idea with learned filters and backpropagation.

### Neocognitron (Fukushima, 1980): S-cells and C-cells

The first computational version of the idea is the neocognitron. Its architecture alternates two cell types:

> "Layers of "S-cells" and "C-cells" are arranged alternately in the hierarchical network." (Fukushima, *Scholarpedia* 2007, http://www.scholarpedia.org/article/Neocognitron)

> "S-cells work as feature-extracting cells. They resemble simple cells of the primary visual cortex in their response. Their input connections are variable and are modified through learning. After having finished learning, each S-cell come to respond selectively to a particular feature presented in its receptive field." (same)

> "Generally speaking, local features, such as edges or lines in particular orientations, are extracted in lower stages. More global features, such as parts of learning patterns, are extracted in higher stages." (same)

> "C-cells, which resembles complex cells in the visual cortex, are inserted in the network to allow for positional errors in the features of the stimulus." (same)

The whole modern recipe is there: **S = learned feature detector, C = position tolerance, repeated**. What changed later is how S filters are trained (backprop instead of local Hebbian rules) and what C does in practice (max-pool or strided conv).

<figure class="dg">
<svg viewBox="0 0 480 150" role="img" aria-label="A chain of four stages: S1 matches an edge, C1 takes the max over a small neighborhood, S2 combines the results into a corner, C2 takes the max again. Each S stage builds a bigger feature and each C stage adds tolerance to position.">
<defs><marker id="p261r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="34" width="90" height="36" rx="4"/>
<text class="s" x="65" y="56" text-anchor="middle">S1: edge</text>
<rect class="bxo" x="130" y="34" width="90" height="36" rx="4"/>
<text class="s" x="175" y="56" text-anchor="middle">C1: max</text>
<rect class="bxa" x="240" y="34" width="90" height="36" rx="4"/>
<text class="s" x="285" y="56" text-anchor="middle">S2: corner</text>
<rect class="bxo" x="350" y="34" width="90" height="36" rx="4"/>
<text class="s" x="395" y="56" text-anchor="middle">C2: max</text>
<path class="ln" d="M110,52 H126" marker-end="url(#p261r2a)"/>
<path class="ln" d="M220,52 H236" marker-end="url(#p261r2a)"/>
<path class="ln" d="M330,52 H346" marker-end="url(#p261r2a)"/>
<text class="s m" x="65" y="92" text-anchor="middle">detect</text>
<text class="s m" x="175" y="92" text-anchor="middle">tolerate shift</text>
<text class="s m" x="285" y="92" text-anchor="middle">combine</text>
<text class="s m" x="395" y="92" text-anchor="middle">tolerate shift</text>
<text class="s" x="240" y="126" text-anchor="middle">repeat: features get bigger, position matters less</text>
</svg>
<figcaption>The Neocognitron pattern: S stages extract a feature, C stages pool over nearby positions so a shifted feature still fires. Modern conv nets keep the same rhythm with conv and pool.</figcaption>
</figure>

### HMAX (Riesenhuber & Poggio, 1999): the same idea with a MAX

HMAX made the S/C idea quantitative for object recognition:

> "Visual processing in cortex is classically modeled as a hierarchy of increasingly sophisticated representations, naturally extending the model of simple to complex cells of Hubel and Wiesel." (Riesenhuber & Poggio, *Nature Neuroscience* 2, 1019–1025, 1999, https://doi.org/10.1038/14819)

> "The model is based on a MAX-like operation applied to inputs to certain cortical neurons that may have a general role in cortical function." (same)

The MAX is the important detail: a C unit reports the strongest response among a small set of S units that prefer the same feature at slightly different positions. That is exactly max-pooling, and it is why a feature can move a little without changing the next layer's answer.

### Learned instead of designed: LeNet → AlexNet → VGG → ResNet

Neocognitron and HMAX hand-designed (or locally learned) the templates. LeCun's LeNet-5 (1998) trained the whole stack end-to-end with backpropagation on digits. AlexNet (2012) ran the same recipe at ImageNet scale on GPUs. VGG (2014) showed that depth with tiny 3×3 kernels is a strong prior. ResNet (2015) added shortcuts so 50–150 layers train. The hierarchy was never the thing that changed; the *learning* and the *depth* did.

### What the layers actually contain

Zeiler and Fergus (2014) projected activations back to pixels and gave the canonical layer-by-layer description:

> "The projections from each layer show the hierarchical nature of the features in the network. Layer 2 responds to corners and other edge/color conjunctions. Layer 3 has more complex invariances, capturing similar textures … Layer 4 shows significant variation, but is more class-specific: dog faces … bird legs." (Zeiler & Fergus, arXiv:1311.2901, https://arxiv.org/abs/1311.2901)

Layer 1 is edges and color blobs; layer 5 responds to whole objects. Later work found the same trend with better tools:

- **Network Dissection** (Bau et al., 2017) aligns individual units with objects, parts, scenes, textures, materials and colors: "We propose a general framework called Network Dissection for quantifying the interpretability of latent representations of CNNs by evaluating the alignment between individual hidden units and a set of semantic concepts." (https://arxiv.org/abs/1704.05796)
- **Object detectors emerge** (Zhou et al., 2014) even when you only train scene classification: "Here we show that object detectors emerge from training CNNs to perform scene classification." (https://arxiv.org/abs/1412.6856)
- **Circuits** (Olah et al., 2020) zooms into early InceptionV1 and finds a zoo of edge, color-contrast and curve detectors rather than one clean role per layer. (https://distill.pub/2020/circuits/early-vision/)

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Five layers stacked from bottom to top: layer 1 finds edges and color blobs, layer 2 corners and edge-color combinations, layer 3 textures, layer 4 object parts such as dog faces and bird legs, layer 5 whole objects.">
<text class="h" x="20" y="22">What each layer responds to</text>
<rect class="bx" x="70" y="224" width="360" height="34" rx="4"/>
<text class="s m" x="27" y="245">L1</text>
<text class="s" x="250" y="245" text-anchor="middle">edges, color blobs</text>
<rect class="bx" x="90" y="178" width="320" height="34" rx="4"/>
<text class="s m" x="27" y="199">L2</text>
<text class="s" x="250" y="199" text-anchor="middle">corners, edge + color</text>
<rect class="bx" x="110" y="132" width="280" height="34" rx="4"/>
<text class="s m" x="27" y="153">L3</text>
<text class="s" x="250" y="153" text-anchor="middle">textures (mesh, text)</text>
<rect class="bx" x="130" y="86" width="240" height="34" rx="4"/>
<text class="s m" x="27" y="107">L4</text>
<text class="s" x="250" y="107" text-anchor="middle">parts (dog face, bird leg)</text>
<rect class="bxa" x="150" y="40" width="200" height="34" rx="4"/>
<text class="s m" x="27" y="61">L5</text>
<text class="s" x="250" y="61" text-anchor="middle">whole objects</text>
</svg>
<figcaption>From pixels to objects: each layer composes the features of the layer below, so the same stack goes from edges to whole objects.</figcaption>
</figure>

**Caveat: the hierarchy is a trend, not a clean ladder.** Units are often polysemantic and a concept is usually spread across many units; a layer's "job" is a statistical summary, not a contract. The trend is real and strong, which is why the next section works.

### Why the hierarchy is reusable: transfer learning

If early layers encode generic edge and color statistics, they should transfer to other tasks. Yosinski et al. (2014) tested exactly that:

> "on the first layer they learn features similar to Gabor filters and color blobs. Such first-layer features appear not to be specific to a particular dataset or task, but general in that they are applicable to many datasets and tasks. Features must eventually transition from general to specific by the last layer of the network." (https://arxiv.org/abs/1411.1792)

That is the practical version of the hierarchy: freeze the early layers, fine-tune the late ones. It is also why pretrained backbones are the default starting point for detection, segmentation and medical imaging.

### What depth buys, in one sentence

Each layer *composes* the previous layer's features, so the number of ways to combine lower-level features grows combinatorially with depth, while the receptive field only grows linearly (at stride 1). Depth is cheap in spatial reach and expensive in representational power. That asymmetry is the reason to go deep rather than wide.

## Part 2 — Receptive field

### Definition

The **receptive field (RF)** of a unit is the region of the input image that can influence its value. Two different quantities hide behind the name:

- **Theoretical RF** — the full extent of that region. This is what the arithmetic below computes.
- **Effective RF (ERF)** — where the influence is actually strong. This is what the network effectively uses.

The region also has a **stride**: the distance in input pixels between neighbouring units of the same layer (the product of all strides so far).

### The arithmetic

For one layer with kernel size `k`, stride `s`, and dilation `d`, walk from the input up. Keep two numbers: `r` (RF size so far) and `j` (jump between adjacent units, in input pixels).

```
k_eff = d * (k - 1) + 1          # the spread the dilated kernel samples
r     = r + (k_eff - 1) * j      # this layer widens the window
j     = j * s                   # and stride stretches everything after it
```

Start with `r = 1`, `j = 1`. The closed form is

```
r = 1 + Σ_l (k_l - 1) * Π_{i<l} s_i
```

Two consequences worth memorizing:

- **Padding does not change the RF size.** Padding moves where the window sits and keeps border units full-size; only kernel size and stride change the size. (Derived dimension-by-dimension in Araujo et al., *Computing Receptive Fields of Convolutional Neural Networks*, Distill, 2019, https://distill.pub/2019/computing-receptive-fields/.)
- **Stride is a multiplier on everything after it.** A stride-2 layer early in the net doubles every later layer's contribution.

Pooling is just a convolution with a fixed kernel (max or average), so it counts like one: a 2×2 stride-2 pool adds 1 pixel of RF and doubles the jump.

### Worked numbers

One dimension, 3×3 kernels:

| stack | RF | weights per C→C |
|---|---:|---:|
| 2 × 3×3 | 5 | 18C² |
| 1 × 5×5 | 5 | 25C² |
| 3 × 3×3 | 7 | 27C² |
| 1 × 7×7 | 7 | 49C² |

Same kernel, different strides:

| layers | RF |
|---|---:|
| 3 × 3×3, stride 1 | 7 |
| 3 × 3×3, stride 2 | 15 |
| 3 × 3×3, dilation 1, 2, 4 | 15 |

Three 3×3 convs with stride 2 reach as far as three with dilation 1, 2, 4. The difference is what happens to the grid: stride throws positions away, dilation keeps them and just skips.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="A pyramid of rows: nine input cells, seven conv1 cells, five conv2 cells and three conv3 cells. The middle seven inputs, five conv1 cells, three conv2 cells and one conv3 cell form a funnel, showing that one deep neuron sees seven input pixels.">
<text class="h" x="20" y="22">One neuron at conv3, 3×3 kernels, stride 1</text>
<rect class="bx" x="60" y="190" width="24" height="24"/>
<rect class="bxa" x="84" y="190" width="24" height="24"/>
<rect class="bxa" x="108" y="190" width="24" height="24"/>
<rect class="bxa" x="132" y="190" width="24" height="24"/>
<rect class="bxa" x="156" y="190" width="24" height="24"/>
<rect class="bxa" x="180" y="190" width="24" height="24"/>
<rect class="bxa" x="204" y="190" width="24" height="24"/>
<rect class="bxa" x="228" y="190" width="24" height="24"/>
<rect class="bx" x="252" y="190" width="24" height="24"/>
<rect class="bx" x="72" y="140" width="24" height="24"/>
<rect class="bxa" x="96" y="140" width="24" height="24"/>
<rect class="bxa" x="120" y="140" width="24" height="24"/>
<rect class="bxa" x="144" y="140" width="24" height="24"/>
<rect class="bxa" x="168" y="140" width="24" height="24"/>
<rect class="bxa" x="192" y="140" width="24" height="24"/>
<rect class="bx" x="216" y="140" width="24" height="24"/>
<rect class="bx" x="96" y="90" width="24" height="24"/>
<rect class="bxa" x="120" y="90" width="24" height="24"/>
<rect class="bxa" x="144" y="90" width="24" height="24"/>
<rect class="bxa" x="168" y="90" width="24" height="24"/>
<rect class="bx" x="192" y="90" width="24" height="24"/>
<rect class="bx" x="120" y="40" width="24" height="24"/>
<rect class="bxa" x="144" y="40" width="24" height="24"/>
<rect class="bx" x="168" y="40" width="24" height="24"/>
<text class="s m" x="14" y="206">input</text>
<text class="s m" x="14" y="156">conv1</text>
<text class="s m" x="14" y="106">conv2</text>
<text class="s m" x="14" y="56">conv3</text>
<text class="s m" x="300" y="206">sees 1</text>
<text class="s m" x="300" y="156">sees 3</text>
<text class="s m" x="300" y="106">sees 5</text>
<text class="s m" x="300" y="56">sees 7</text>
<path class="la" d="M144,64 L120,90"/>
<path class="la" d="M168,64 L192,90"/>
<path class="la" d="M120,114 L96,140"/>
<path class="la" d="M192,114 L216,140"/>
<path class="la" d="M96,164 L84,190"/>
<path class="la" d="M216,164 L252,190"/>
</svg>
<figcaption>The funnel is one neuron's view: three 3×3 convs turn a single unit into a 7-pixel-wide window. Each extra 3×3 layer adds 2.</figcaption>
</figure>

### Why VGG stacks 3×3

The VGG paper states the case directly:

> "It is easy to see that a stack of two 3×3 conv. layers (without spatial pooling in between) has an effective receptive field of 5×5; three such layers have a 7×7 effective receptive field." (Simonyan & Zisserman, arXiv:1409.1556, https://arxiv.org/abs/1409.1556)

> "assuming that both the input and the output of a three-layer 3×3 convolution stack has C channels, the stack is parametrised by 3(3²C²)=27C² weights; at the same time, a single 7×7 conv. layer would require 7²C² = 49C² parameters." (same)

The other half of the argument is nonlinearity: three conv layers give three ReLU decisions instead of one, so the decision function is more discriminative at the same RF. Fewer weights *and* more nonlinearity for the same window is a rare double win.

### Effective vs theoretical RF

The theoretical window is not how the network behaves. Luo et al. (2016) measured influence by backpropagating gradients from one unit:

> "We introduce the notion of an effective receptive field, and show that it both has a Gaussian distribution and only occupies a fraction of the full theoretical receptive field." (https://arxiv.org/abs/1701.04128)

The center of the window matters most; the border barely matters at all. Two reasons: many paths from a border pixel to the unit are long and get multiplied by many small weights, and with a total stride of 32, the deep feature map is a coarse grid over the image anyway. Practical consequence: if a model misses large objects, check the ERF (and the stride), not just the theoretical RF.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="A wide bracket marks the theoretical receptive field. Inside it a narrow bell curve shows the effective receptive field: influence is strong only near the center and fades to almost nothing at the edges.">
<text class="h" x="20" y="24">Theoretical extent vs effective influence</text>
<line class="gr" x1="40" y1="150" x2="440" y2="150"/>
<path class="fa" opacity="0.2" d="M70,150 C130,150 160,55 240,55 C320,55 350,150 410,150 Z"/>
<path class="la" d="M70,150 C130,150 160,55 240,55 C320,55 350,150 410,150"/>
<line class="la dash" x1="240" y1="55" x2="240" y2="150"/>
<text class="s ac" x="240" y="44" text-anchor="middle">effective RF</text>
<defs><marker id="p261r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="ln" d="M70,165 H410" marker-start="url(#p261r4a)" marker-end="url(#p261r4a)"/>
<text class="s m" x="240" y="185" text-anchor="middle">theoretical RF</text>
<text class="s m" x="240" y="205" text-anchor="middle">most pixels in the window have almost no effect</text>
</svg>
<figcaption>The theoretical receptive field is the full window; the effective one is the narrow bell where influence actually lives (after Luo et al., 2016).</figcaption>
</figure>

### Real networks

Araujo et al. computed the RF of standard backbones at the last convolutional stage (Distill, 2019). All of these downsample by 32, yet the windows differ by an order of magnitude:

| network | RF | total stride |
|---|---:|---:|
| AlexNet | 195 | 32 |
| VGG16 | 212 | 32 |
| MobileNetV1 | 315 | 32 |
| ResNet-50 | 483 | 32 |
| ResNet-101 | 1027 | 32 |
| ResNet-152 | 1507 | 32 |
| Inception-v4 | 2071 | 32 |

I recomputed AlexNet (195) and VGG16 (212) with the recurrence above and they match the published table. The lesson: RF is an architectural choice, not an automatic consequence of depth. ResNet-101 reaches five times farther than AlexNet with a comparable input size.

### Dilation: reach without losing resolution

Stride buys reach by throwing away resolution. Dilation skips instead:

> "the presented module uses dilated convolutions to systematically aggregate multi-scale contextual information without losing resolution." (Yu & Koltun, arXiv:1511.07122, https://arxiv.org/abs/1511.07122)

> "dilated convolutions support exponential expansion of the receptive field without loss of resolution or coverage." (same)

> "Stacked dilated convolutions enable networks to have very large receptive fields with just a few layers, while preserving the input resolution throughout the network as well as computational efficiency." (van den Oord et al., WaveNet, arXiv:1609.03499, https://arxiv.org/abs/1609.03499)

With kernel 3 and dilations 1, 2, 4, the RF is 1 + 2 + 4 + 8 = 15 using 27 weights. A single 15×15 convolution would need 225. Each layer's contribution doubles, so L layers reach `2^(L+1) − 1`. WaveNet uses dilations up to 512 for this reason.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Three rows of nine input positions. Dilation 1 highlights three adjacent positions, spanning 3. Dilation 2 highlights positions 0, 2 and 4, spanning 5. Dilation 4 highlights 0, 4 and 8, spanning 9. Stacked, the three layers reach 15 positions with 27 weights.">
<text class="s m" x="20" y="53">d = 1</text>
<rect class="bxa" x="90" y="34" width="28" height="28"/>
<rect class="bxa" x="118" y="34" width="28" height="28"/>
<rect class="bxa" x="146" y="34" width="28" height="28"/>
<rect class="bx" x="174" y="34" width="28" height="28"/>
<rect class="bx" x="202" y="34" width="28" height="28"/>
<rect class="bx" x="230" y="34" width="28" height="28"/>
<rect class="bx" x="258" y="34" width="28" height="28"/>
<rect class="bx" x="286" y="34" width="28" height="28"/>
<rect class="bx" x="314" y="34" width="28" height="28"/>
<text class="s m" x="360" y="53">span 3</text>
<text class="s m" x="20" y="103">d = 2</text>
<rect class="bxa" x="90" y="84" width="28" height="28"/>
<rect class="bx" x="118" y="84" width="28" height="28"/>
<rect class="bxa" x="146" y="84" width="28" height="28"/>
<rect class="bx" x="174" y="84" width="28" height="28"/>
<rect class="bxa" x="202" y="84" width="28" height="28"/>
<rect class="bx" x="230" y="84" width="28" height="28"/>
<rect class="bx" x="258" y="84" width="28" height="28"/>
<rect class="bx" x="286" y="84" width="28" height="28"/>
<rect class="bx" x="314" y="84" width="28" height="28"/>
<text class="s m" x="360" y="103">span 5</text>
<text class="s m" x="20" y="153">d = 4</text>
<rect class="bxa" x="90" y="134" width="28" height="28"/>
<rect class="bx" x="118" y="134" width="28" height="28"/>
<rect class="bx" x="146" y="134" width="28" height="28"/>
<rect class="bx" x="174" y="134" width="28" height="28"/>
<rect class="bxa" x="202" y="134" width="28" height="28"/>
<rect class="bx" x="230" y="134" width="28" height="28"/>
<rect class="bx" x="258" y="134" width="28" height="28"/>
<rect class="bx" x="286" y="134" width="28" height="28"/>
<rect class="bxa" x="314" y="134" width="28" height="28"/>
<text class="s m" x="360" y="153">span 9</text>
<text class="s" x="240" y="186" text-anchor="middle">stacked RF = 1 + 2 + 4 + 8 = 15, still 27 weights</text>
</svg>
<figcaption>The same three weights sample farther apart as dilation grows. Stacking dilations 1, 2, 4 reaches 15 positions with 27 weights.</figcaption>
</figure>

### What RF means for architecture choice

- **Classification** needs the final RF to cover the object. Hundreds of pixels at stride 32 is the norm.
- **Dense prediction** (segmentation, depth, super-resolution) needs a large RF *and* fine detail. That conflict produced encoder–decoders with skip connections (U-Net), dilated convs (DeepLab), and feature pyramids (FPN) that combine deep, coarse features with shallow, sharp ones.
- **Efficiency** trades RF for compute: stride and pooling shrink the map (quadratically fewer pixels), which is why every backbone downsamples. Depthwise separable convs cut channel cost but not RF.
- **Large kernels came back** when training and hardware caught up: ConvNeXt uses 7×7 depthwise convs, RepLKNet uses 31×31. They buy RF with fewer sequential layers.
- **Transformers** replace the local window with global self-attention, so the theoretical RF is the whole image from layer 1 (ViT). Windowed attention (Swin) adds locality back for compute, and the effective-vs-theoretical gap still applies: attention is not uniform.

### Gotchas

- RF is a property of a *unit*, not a layer; every unit in a layer has the same RF if the architecture is uniform.
- Padding shifts the window; it does not change its size.
- Pooling counts. A 3×3 pool is not free.
- Skip connections add shorter paths; the theoretical RF is set by the longest path, so shortcuts do not shrink it.
- Global average pooling gives the classifier access to everything, which is a different (and much larger) RF than the last conv.
- The numbers are for one dimension; a 2D square kernel gives r × r.
- A large theoretical RF is not a guarantee of a large *effective* RF. Measure the gradient spread if it matters.

## The single fact

**A deep conv stack learns a hierarchy of features (edges → textures → parts → objects) because each layer composes the previous one's outputs, and the same composition makes each unit's receptive field grow: `r ← r + (k−1)·j`, `j ← j·s`, so three 3×3 convs see 7 pixels, stride 2 makes the same three see 15, and dilation 1, 2, 4 also reaches 15 with 27 weights. The theoretical window is a ceiling; the effective one is Gaussian and much narrower. Hierarchy explains what the features mean, RF explains how far the evidence reaches, and architecture (stride, dilation, skips, pyramids) is the dial between them.**

## Sources

- Fukushima, K. *Neocognitron.* Scholarpedia 2(1):1717, 2007. http://www.scholarpedia.org/article/Neocognitron
- Hubel, D. H. & Wiesel, T. N. Receptive fields, binocular interaction and functional architecture in the cat's visual cortex. *J. Physiol.* 160, 106–154, 1962. https://pmc.ncbi.nlm.nih.gov/articles/PMC1363130/
- Riesenhuber, M. & Poggio, T. Hierarchical models of object recognition in cortex. *Nature Neuroscience* 2, 1019–1025, 1999. https://doi.org/10.1038/14819
- Simonyan, K. & Zisserman, A. Very Deep Convolutional Networks for Large-Scale Image Recognition. arXiv:1409.1556. https://arxiv.org/abs/1409.1556
- Zeiler, M. D. & Fergus, R. Visualizing and Understanding Convolutional Networks. arXiv:1311.2901. https://arxiv.org/abs/1311.2901
- Yosinski, J., Clune, J., Bengio, Y. & Lipson, H. How transferable are features in deep neural networks? arXiv:1411.1792. https://arxiv.org/abs/1411.1792
- Luo, W., Li, Y., Urtasun, R. & Zemel, R. Understanding the Effective Receptive Field in Deep Convolutional Neural Networks. arXiv:1701.04128. https://arxiv.org/abs/1701.04128
- Araujo, A., Norris, W. & Sim, J. Computing Receptive Fields of Convolutional Neural Networks. *Distill*, 2019. https://distill.pub/2019/computing-receptive-fields/
- Yu, F. & Koltun, V. Multi-Scale Context Aggregation by Dilated Convolutions. arXiv:1511.07122. https://arxiv.org/abs/1511.07122
- van den Oord, A. et al. WaveNet: A Generative Model for Raw Audio. arXiv:1609.03499. https://arxiv.org/abs/1609.03499
- Bau, D. et al. Network Dissection. arXiv:1704.05796. https://arxiv.org/abs/1704.05796
- Zhou, B., Khosla, A., Lapedriza, A., Oliva, A. & Torralba, A. Object Detectors Emerge in Deep Scene CNNs. arXiv:1412.6856. https://arxiv.org/abs/1412.6856
- Olah, C. et al. An Overview of Early Vision in InceptionV1. *Distill*, 2020. https://distill.pub/2020/circuits/early-vision/
