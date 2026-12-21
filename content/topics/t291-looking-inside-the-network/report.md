# 291 — Looking inside the network

**Part:** 07 Computer Vision > Interpretability & Robustness
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## Three levels of "inside"

A convolutional network is a stack of tensor functions. At any layer there are exactly three things you can inspect, and they answer different questions:

| What you look at | What it is | Question it answers | Changes per image? |
|---|---|---|---|
| filters (weights) | the learned kernels `W`, `b` | what patterns *could* this layer detect? | no |
| activation maps | `A = f(x)` for one image | where did it fire on *this* image? | yes |
| optimized inputs | an image `x*` chosen to maximize a target | what *would* make this unit fire? | no — one image per objective |

A fourth question — which pixels of *this* image caused *this* score — is attribution, the next topic (292). This note stays with filters, activation maps and synthesized inputs. The classic reference for all of it is Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks* (ECCV 2014, https://arxiv.org/abs/1311.2901), and the modern best-practice reference is Olah, Mordvintsev & Schubert, *Feature Visualization* (Distill 2017, https://distill.pub/2017/feature-visualization/).

## Convolutional filter behavior

### What a filter is

A convolution layer holds `K` filters. Each filter is a small tensor `W[k, :, :, :]` of shape `(C_in, k_h, k_w)` plus a bias `b[k]`. At every spatial position it computes a dot product over a patch of the input:

```text
y[k, i, j] = b[k] + Σ_c Σ_u Σ_v  W[k, c, u, v] · x[c, i+u, j+v]
```

That is one number per position per filter. Stack all positions of one filter and you get a 2-D **activation map** (a channel). Stack all `K` filters and you get the layer output `(K, H_out, W_out)`. The output size follows the standard arithmetic (Dumoulin & Visin, *A guide to convolution arithmetic for deep learning*, https://arxiv.org/abs/1603.07285):

```text
H_out = (H_in − k_h + 2·pad) / stride + 1
```

So a `224×224×3` input, 96 filters of `7×7`, stride 2, no padding gives `(224 − 7)/2 + 1 = 109` per side. With Zeiler & Fergus's following `3×3` max-pool, stride 2, the maps become `55×55`; their caption states the layer output as `96 × 55 × 55` feature maps.

The parameter count of that layer is `7·7·3·96 + 96 = 14,208` numbers. Compare that with AlexNet's total of 60 million parameters and 500,000 neurons (Krizhevsky, Sutskever & Hinton, NIPS 2012, https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html): the first layer is tiny; most of the capacity sits in the deeper convolutions and the classifier.

### What filters learn, layer by layer

For the first layer the filter *is* a picture: it has three channels, so you can draw it as a tiny RGB image. Zeiler & Fergus famously found that these are oriented edge and color detectors, and that deeper layers compose them:

> "Layer 2 responds to corners and other edge/color conjunctions. Layer 3 has more complex invariances, capturing similar textures (e.g. mesh patterns (Row 1, Col 1); text (R2,C4)). Layer 4 shows significant variation, but is more class-specific: dog faces (R1,C1); bird's legs (R4,C2). Layer 5 shows entire objects with significant pose variation, e.g. keyboards (R1,C11) and dogs (R4)."
> — Zeiler & Fergus 2014, §4 (https://arxiv.org/html/1311.2901v3)

That is the whole hierarchy in one paragraph: edges → conjunctions → textures → parts → objects. Yosinski et al. saw the same progression in their visualization toolbox: "edges, corners, wheels, eyes, shoulders, faces, handles, bottles, etc. Complexity increases in higher-layer features as they combine simpler features from lower layers." (*Understanding Neural Networks Through Deep Visualization*, https://yosinski.com/deepvis)

Two practical consequences:

- **Deeper filters stop being viewable directly.** A layer-5 filter operates on a 13×13×256 input, not on pixels. You cannot draw it as an image; you have to *project* or *optimize* (next sections).
- **Filters are shared.** One filter is applied at every position, so it cannot represent "dog in the corner". It represents a local pattern; the location lives in *which* activation map cells are high.

### Filter behavior is visible in the activations, not only the weights

For a first-layer filter, drawing the weights and looking at what activates it give the same answer. For deeper layers they diverge: a filter may have weights that look like noise but fire consistently on a semantic pattern. That is why the field moved from "plot the kernels" to "plot the reconstructions" (Zeiler & Fergus) and then to "plot the optimized images" (Erhan et al., Yosinski et al., Olah et al.).

Zeiler & Fergus's reconstruction is a **deconvnet**: a mirrored network that maps an activation back to pixel space. It undoes the forward pass in reverse:

1. **Unpool** using the switches (argmax positions) recorded during max pooling.
2. **Rectify** (ReLU) the reconstruction.
3. **Filter** with the transposed (flipped) kernels.

```text
forward:  pixels → conv → ReLU → maxpool → ... → activation
backward: activation → unpool(switches) → ReLU → convᵀ → ... → pixels
```

They are explicit that this is not a generative sample: "our reconstructions are not samples from the model: they are reconstructed patterns from the validation set that cause high activations in a given feature map" (Zeiler & Fergus 2014, Figure 2 caption). Simonyan, Vedaldi & Zisserman later showed the mathematical relation: for a conv layer the gradient w.r.t. the input is convolution with the flipped kernel; for max-pooling it is exactly the switch; only the ReLU differs (the deconvnet uses the *output* sign, the gradient uses the *input* sign). So deconvnet is "gradient backprop, approximately" (*Deep Inside Convolutional Networks*, https://arxiv.org/abs/1312.6034).

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Top row is the forward pass: convolution, ReLU, max pooling, then higher layers. Max pooling records the argmax switches. Bottom row walks back: unpool with those switches, ReLU, then deconvolution with flipped weights, back to pixels.">
<defs><marker id="p291r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p291r2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">forward: record the switches</text>
<rect class="bx" x="20" y="34" width="100" height="32" rx="4"/><text class="s" x="70" y="55" text-anchor="middle">conv</text>
<rect class="bx" x="130" y="34" width="100" height="32" rx="4"/><text class="s" x="180" y="55" text-anchor="middle">ReLU</text>
<rect class="bx" x="240" y="34" width="100" height="32" rx="4"/><text class="s" x="290" y="55" text-anchor="middle">max pool</text>
<rect class="bx" x="350" y="34" width="110" height="32" rx="4"/><text class="s" x="405" y="55" text-anchor="middle">higher layers</text>
<path class="ln" d="M120,50 H128" marker-end="url(#p291r2a)"/>
<path class="ln" d="M230,50 H238" marker-end="url(#p291r2a)"/>
<path class="ln" d="M340,50 H348" marker-end="url(#p291r2a)"/>
<path class="ln" d="M290,66 V92" marker-end="url(#p291r2a)"/>
<text class="s m" x="300" y="88">argmax positions</text>
<rect class="bx" x="262" y="96" width="28" height="28"/>
<rect class="bx" x="290" y="96" width="28" height="28"/>
<rect class="bx" x="262" y="124" width="28" height="28"/>
<rect class="bxa" x="290" y="124" width="28" height="28"/>
<text class="s ac" x="326" y="118">the max</text>
<text class="s ac" x="326" y="134">cell</text>
<text class="s m" x="20" y="164">backward: project one activation to pixels</text>
<rect class="bx" x="350" y="176" width="110" height="32" rx="4"/><text class="s" x="405" y="197" text-anchor="middle">deconv</text>
<rect class="bx" x="240" y="176" width="100" height="32" rx="4"/><text class="s" x="290" y="197" text-anchor="middle">ReLU</text>
<rect class="bx" x="130" y="176" width="100" height="32" rx="4"/><text class="s" x="180" y="197" text-anchor="middle">unpool</text>
<rect class="bxo" x="20" y="176" width="100" height="32" rx="4"/><text class="s" x="70" y="197" text-anchor="middle">pixels</text>
<path class="la" d="M350,192 H342" marker-end="url(#p291r2b)"/>
<path class="la" d="M240,192 H232" marker-end="url(#p291r2b)"/>
<path class="la" d="M130,192 H122" marker-end="url(#p291r2b)"/>
<text class="s m" x="405" y="224" text-anchor="middle">flipped weights</text>
<text class="s m" x="180" y="224" text-anchor="middle">switches</text>
</svg>
<figcaption>The deconvnet is the forward pass run backwards with the same pieces: switches from pooling, flipped filters, and ReLU.</figcaption>
</figure>

## Activation maps

### The activation cube

For a batch of one image, a conv layer's output is a 3-D cube `(C, H, W)`: channels on one axis, spatial positions on the other two. Olah et al. call this the activation cube and note that you can slice it three ways (*The Building Blocks of Interpretability*, https://distill.pub/2018/building-blocks/):

- **by channel** → a spatial heatmap: *where* did detector `k` fire?
- **by position** → a `C`-vector: *what* does the network see at this spot?
- **by neuron** → one cell: one detector at one position.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: the activation cube with channels, height and width axes, and three ways to slice it: a channel gives a where map, one position gives a C-vector of what, one cell is a single neuron. Right: the activation atlas pipeline turns one million activation vectors into a 2D map, averages them on a grid, and inverts each cell to get labeled concept icons.">
<defs><marker id="p291r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The activation cube</text>
<rect class="bx" x="52" y="44" width="92" height="92"/>
<rect class="bx" x="38" y="56" width="92" height="92"/>
<rect class="bx" x="24" y="68" width="92" height="92"/>
<text class="s m" x="170" y="62">C channels</text>
<path class="ln" d="M116,68 L156,48" marker-end="url(#p291r3a)"/>
<text class="s m" x="170" y="86">H × W positions</text>
<path class="ln" d="M116,160 L156,160" marker-end="url(#p291r3a)"/>
<text class="s" x="170" y="118">channel: where</text>
<text class="s" x="170" y="138">position: what</text>
<text class="s" x="170" y="158">cell: one neuron</text>
<rect class="bxa" x="24" y="68" width="92" height="92" fill-opacity="0.15"/>
<line class="gr" x1="20" y1="180" x2="460" y2="180"/>
<text class="h" x="20" y="206">Activation atlas (InceptionV1, mixed4c)</text>
<rect class="bx" x="20" y="220" width="80" height="30" rx="4"/><text class="s" x="60" y="240" text-anchor="middle">1M images</text>
<rect class="bx" x="110" y="220" width="80" height="30" rx="4"/><text class="s" x="150" y="240" text-anchor="middle">1M vectors</text>
<rect class="bx" x="200" y="220" width="80" height="30" rx="4"/><text class="s" x="240" y="240" text-anchor="middle">UMAP 2D</text>
<rect class="bx" x="290" y="220" width="80" height="30" rx="4"/><text class="s" x="330" y="240" text-anchor="middle">grid avg</text>
<rect class="bxa" x="380" y="220" width="80" height="30" rx="4"/><text class="s" x="420" y="240" text-anchor="middle">invert</text>
<path class="ln" d="M100,235 H108" marker-end="url(#p291r3a)"/>
<path class="ln" d="M190,235 H198" marker-end="url(#p291r3a)"/>
<path class="ln" d="M280,235 H288" marker-end="url(#p291r3a)"/>
<path class="ln" d="M370,235 H378" marker-end="url(#p291r3a)"/>
<rect class="bx" x="200" y="262" width="80" height="26"/>
<rect class="bxa" x="200" y="262" width="26" height="26" fill-opacity="0.3"/>
<rect class="bxa" x="254" y="262" width="26" height="26" fill-opacity="0.3"/>
<text class="s m" x="290" y="280">cells = averaged concepts</text>
</svg>
<figcaption>The cube has three natural slices; aggregating millions of position vectors and inverting the averages builds an atlas of what the layer can represent.</figcaption>
</figure>

### Receptive fields: why deeper maps are smaller but "see" more

Every cell of an activation map is computed from a `k×k×C_in` patch. Stack layers and that patch grows: a cell in layer 3 depends on a larger region of the input than a cell in layer 1. The map grid shrinks (`224 → 109 → 55 → ... → 7`), while each cell's **receptive field** grows. This is why a layer-4 map can respond to a dog face while a layer-1 map responds to an edge, and why the last conv layer of a ResNet-50 is `2048×7×7` for a 224 input: 2,048 detectors, each summarized on a 7×7 grid. Every one of those 49 positions is a vector of 2,048 numbers.

Practical reading rules:

- Normalize each channel independently before drawing; raw activation magnitudes differ by orders of magnitude between channels.
- Upsample the map to input size to overlay it. It is a coarse map, not a pixel mask.
- A bright cell means "this detector fired here", not "this pixel is important".
- ReLU makes maps sparse: many cells are exactly zero. That sparsity is a feature, not a bug.

### From single activations to a global picture

A single image's activation grid is informative but narrow. Three ways to zoom out:

1. **Semantic dictionaries.** At each position take the `C`-vector, pair each channel with its feature visualization, and sort by activation magnitude. The abstract index `channel 137` becomes an icon ("floppy ear").
2. **Activation atlases.** Sample one spatial activation from each of a million images, reduce with UMAP or t-SNE to 2-D, draw a grid, average the vectors in each cell, and feature-invert each average. The result is a map of the concepts the layer can represent, with neighboring cells blending into each other (Carter et al., *Exploring Neural Networks with Activation Atlases*, Distill 2019, https://distill.pub/2019/activation-atlas/).
3. **Network dissection.** Score each unit against a labeled concept set (objects, parts, scenes, textures, materials, colors) and report how many units align with a concept (Bau et al., *Network Dissection*, CVPR 2017, https://arxiv.org/abs/1704.05796).

The atlas paper's most useful finding for practitioners is not the pretty shapes but the failure it exposes: a detector that fires on "red stitching on a baseball" also fires on "shark teeth and pink mouth", and adding a baseball to a whale image flips the label to great white shark. Feature visualization made a *multi-use* feature visible; no accuracy metric would have.

### Caveats: an activation is not a concept

- **Polysemy.** One channel can respond to cats, foxes and car bodies (Olah et al. 2017, "Interaction between Neurons"). A neuron is not a clean semantic unit.
- **Superposition.** Features are packed into overlapping directions; the number of meaningful directions can exceed the number of channels.
- **Basis directions are not special.** Szegedy et al. found no distinction between individual high-level units and random linear combinations of them (*Intriguing properties of neural networks*, https://arxiv.org/abs/1312.6199). Later work found unit directions are interpretable more often than random ones (Bau et al. 2017; Olah et al. 2017), but the gap is not categorical.
- **Context.** An activation vector depends on the rest of the image; the same channel value can mean different things in different contexts.

## Feature visualization: what neurons dream about

### The objective

Feature visualization asks: *what input would make this unit fire?* Formally, maximize an activation minus a prior:

```text
x* = argmax_x  a_target(x) − λ · R(x)
```

The target can be a **neuron** `layer[i, j, k]`, a **channel** `Σ_{i,j} layer[i, j, k]`, a whole **layer** (DeepDream), or a **class logit** `logit_k`. Olah et al. lay out these objectives explicitly, and note one practical detail: optimize pre-softmax logits, not probabilities. Maximizing a probability can be achieved by pushing down the other classes rather than making the target look more like itself.

Optimization (rather than searching the dataset for examples) matters because it separates *causes* from *correlates*: a neuron might fire on dogs in the dataset only because dogs are always photographed on grass; optimizing the neuron directly shows whether it cares about dogs or grass.

### A short history

| Year | Work | Contribution |
|---|---|---|
| 2009 | Erhan, Bengio, Courville & Vincent | activation maximization by gradient ascent in image space, with careful initialization and regularization |
| 2013 | Szegedy et al. | adversarial examples: optimized inputs are not natural |
| 2014 | Simonyan, Vedaldi & Zisserman | L2-regularized class models; saliency; link to deconvnet |
| 2014 | Zeiler & Fergus | deconvnet-based reconstruction of activations |
| 2015 | Nguyen, Yosinski & Clune | "fooling images": no natural prior → unrecognizable but confident |
| 2015 | Mordvintsev, Olah & Tyka | DeepDream / Inceptionism: jitter, multi-scale, layer objective |
| 2015 | Mahendran & Vedaldi | feature inversion with natural-image priors |
| 2015 | Yosinski et al. | several regularizers combined; interactive toolbox |
| 2016 | Nguyen, Yosinski & Clune | multifaceted visualization: several facets per neuron |
| 2016 | Nguyen, Clune, Bengio, Dosovitskiy & Yosinski | Plug & Play Generative Networks: GAN prior |
| 2017 | Olah, Mordvintsev & Schubert | systematic regularization + preconditioning; the modern recipe |
| 2018 | Olah et al. | building blocks: feature viz + attribution + factorization |
| 2019 | Carter et al. | activation atlas: inversion of averaged activations |

### Filter visualization by optimization

The algorithm is short:

```python
x = torch.randn(1, 3, H, W, requires_grad=True)
for step in range(N):
    a = target_activation(model, x)          # e.g. conv4(x)[0, 137].mean()
    loss = -a + lam * regularizer(x)
    loss.backward()
    g = x.grad / x.grad.abs().mean()          # scale-free step size
    x.data.add_(g, alpha=lr)                 # ascent
    x.grad.zero_()
    x.data = transform(x.data)               # jitter / rotate / scale
    x.data.clamp_(-clip, clip)
```

Details that matter:

- **Start from noise** (Erhan et al.), or from a dataset image if you want to see what a code contains (inversion, next section).
- **Normalize the gradient** per step; otherwise the learning rate interacts with activation scale.
- **Regularize or get adversarial examples.** Unregularized optimization produces high-frequency patterns that excite the unit but look nothing like natural images (Nguyen et al., *Deep Neural Networks are Easily Fooled*, https://arxiv.org/abs/1412.1897; Olah et al. 2017, "The Enemy of Feature Visualization").
- **Transform the image, not just the gradient.** Jitter, rotate and scale before applying the update; this forces the feature to be invariant to those transforms. Olah et al.'s setting: pad 16 px, jitter up to 16 px, scale from {1, 0.975, 1.025, 0.95, 1.05}, rotate by ±5°, jitter again by up to 8 px, then optimize 2,560 steps with Adam at lr 0.05 in a color-decorrelated Fourier basis.
- **Precondition.** Optimizing in a whitened Fourier space (frequencies scaled to equal energy, colors decorrelated by Cholesky) is not a regularizer in the strict sense but changes which direction is steepest; it dramatically improves results.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: the optimization loop. An image goes forward through the network to an activation, the loss is minus that activation, backward gives the gradient, a regularizer blurs and jitters it, and the image is updated, repeating. Bottom: the regularization spectrum from none (adversarial noise) through frequency and transformation priors to learned priors and dataset examples.">
<defs><marker id="p291r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p291r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The optimization loop</text>
<rect class="bx" x="20" y="38" width="110" height="38" rx="4"/><text class="s" x="75" y="62" text-anchor="middle">image x</text>
<rect class="bx" x="190" y="38" width="140" height="38" rx="4"/><text class="s" x="260" y="62" text-anchor="middle">forward: a = f(x)</text>
<rect class="bxa" x="350" y="38" width="110" height="38" rx="4"/><text class="s" x="405" y="62" text-anchor="middle">loss = −a</text>
<rect class="bxa" x="350" y="112" width="110" height="38" rx="4"/><text class="s" x="405" y="136" text-anchor="middle">g = ∂a/∂x</text>
<rect class="bx" x="190" y="112" width="140" height="38" rx="4"/><text class="s" x="260" y="136" text-anchor="middle">blur, jitter, rotate</text>
<rect class="bx" x="20" y="112" width="110" height="38" rx="4"/><text class="s" x="75" y="136" text-anchor="middle">x ← x + η·g</text>
<path class="ln" d="M130,57 H188" marker-end="url(#p291r4a)"/>
<path class="ln" d="M330,57 H348" marker-end="url(#p291r4a)"/>
<path class="la" d="M405,76 V110" marker-end="url(#p291r4b)"/>
<path class="la" d="M350,131 H332" marker-end="url(#p291r4b)"/>
<path class="la" d="M190,131 H132" marker-end="url(#p291r4b)"/>
<path class="la" d="M75,112 V78" marker-end="url(#p291r4b)"/>
<text class="s m" x="20" y="180">repeat until the unit fires strongly</text>
<line class="gr" x1="20" y1="192" x2="460" y2="192"/>
<text class="h" x="20" y="214">The prior decides what you see</text>
<rect class="bxw" x="20" y="224" width="210" height="28" rx="4"/><text class="s" x="30" y="243">none: adversarial noise</text>
<rect class="bx" x="20" y="256" width="210" height="28" rx="4"/><text class="s" x="30" y="275">frequency: blur, TV</text>
<rect class="bx" x="20" y="288" width="210" height="28" rx="4"/><text class="s" x="30" y="307">transform: jitter, rotate, scale</text>
<rect class="bxo" x="250" y="224" width="210" height="28" rx="4"/><text class="s" x="260" y="243">learned prior: GAN, VAE</text>
<rect class="bxo" x="250" y="256" width="210" height="28" rx="4"/><text class="s" x="260" y="275">dataset examples</text>
<text class="s m" x="250" y="307">more prior: prettier,</text>
<text class="s m" x="250" y="325">more of the prior, less model</text>
</svg>
<figcaption>Gradient ascent on an activation, with a prior applied every step; stronger priors give prettier images but explain less of the unit.</figcaption>
</figure>

### The regularization spectrum

Think of a line from "no constraints" to "only real data":

- **None** → adversarial examples: high activation, unrecognizable, brittle.
- **Frequency penalization** (L2, Gaussian blur, total variation) → smooth images; suppresses noise but also legitimate high-frequency detail such as edges.
- **Transformation robustness** (jitter, rotation, scale) → features that survive small transforms; usually the biggest quality jump.
- **Learned priors** (GAN/VAE generator, denoising autoencoder) → photo-realistic images, but it becomes unclear how much is the model and how much is the prior.
- **Dataset examples** → guaranteed real, but you only see what the data contains and cannot isolate causes from correlates.

The trade-off is fundamental: the more you constrain the image to look natural, the less of the unit's actual preference you can see. Olah et al. recommend combining a weak frequency prior with transformation robustness, and using dataset examples alongside optimized images to cross-check.

### Diversity: a neuron has facets

A single optimized image shows one facet. Nguyen et al. addressed this by clustering dataset activations and starting optimization from each cluster (*Multifaceted Feature Visualization*, https://arxiv.org/abs/1602.03616); Olah et al. add a diversity term based on the Gram matrix of the channels, penalizing cosine similarity between different visualizations. The effect is concrete: a neuron that looked like "dog heads" with one image turns out to be mostly a fur-texture detector once four diverse images are shown.

### Evaluation and what can go wrong

There is no fully satisfying automatic metric. The practical checks are:

- **Cross-check with dataset examples.** Does the optimized image resemble the images that actually activate the unit?
- **Check multiple facets.** One image is an anecdote.
- **Check a randomized model.** If the visualization looks the same after shuffling the weights, it is showing the input distribution, not the model.
- **Check whether the unit is polysemantic.** If different facets are unrelated concepts, do not summarize it with one word.
- **Remember the image is adversarial by construction.** It is the input that maximizes a number, not a typical input.

## Feature inversion

Feature visualization asks "what does this unit want?" **Feature inversion** asks a different question: "how much of *this specific image* survives in its representation?" Given a real image `x0` and a layer `Φ`, find:

```text
x* = argmin_x  ||Φ(x) − Φ(x0)||² + λ · R(x)
```

Mahendran & Vedaldi introduced the framework for HOG, SIFT and CNNs: start from the target code, optimize an image to reproduce it, use a natural-image prior (total variation and an L2 penalty). Their findings (*Understanding Deep Image Representations by Inverting Them*, CVPR 2015, https://arxiv.org/abs/1412.0035):

- Several CNN layers retain **photographically accurate** information about the image, with increasing geometric and photometric invariance as you go deeper.
- Higher layers lose exact pixel layout but keep color and rough contours; fully connected layers keep even less spatial structure but still carry class-relevant appearance.
- Inversion is a direct probe of what a layer *discards*: if an image cannot be reconstructed, that information is not in the code.

Dosovitskiy & Brox made it fast by *learning* the inverse: train an up-convolutional network to map codes back to images, then invert any code in one forward pass (*Inverting Visual Representations with Convolutional Networks*, CVPR 2016, https://arxiv.org/abs/1506.02753). They found that colors and rough contours can be reconstructed from high layers, and even from the predicted class probabilities. Mahendran & Vedaldi later unified inversion, activation maximization and caricaturization under "natural pre-image" energy minimization (https://arxiv.org/abs/1512.02017).

Inversion is also the engine behind activation atlases: the atlas inverts the *average* activation of each grid cell, so each cell shows a representative image for a whole neighborhood of codes.

Key distinction: inversion is anchored to a specific code from a specific image; visualization is anchored to a unit and free to choose any image. Inversion tells you what information is preserved; visualization tells you what the unit is looking for.

<figure class="dg">
<svg viewBox="0 0 520 264" role="img" aria-label="Three lenses side by side. Activation maximization starts from noise and maximizes one channel to show what it wants. Feature inversion starts from a real image, records its code, and reconstructs an image that matches the code. DeepDream starts from a photo, maximizes a whole layer, and feeds the result back, amplifying what the layer detects.">
<defs><marker id="p291r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p291r5b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="90" y="22" text-anchor="middle">activation max</text>
<text class="h" x="260" y="22" text-anchor="middle">inversion</text>
<text class="h" x="430" y="22" text-anchor="middle">DeepDream</text>
<rect class="bx" x="20" y="36" width="140" height="36" rx="4"/><text class="s" x="90" y="59" text-anchor="middle">start: noise</text>
<rect class="bx" x="190" y="36" width="140" height="36" rx="4"/><text class="s" x="260" y="59" text-anchor="middle">real image x0</text>
<rect class="bx" x="360" y="36" width="140" height="36" rx="4"/><text class="s" x="430" y="59" text-anchor="middle">photo x</text>
<rect class="bxa" x="20" y="96" width="140" height="36" rx="4"/><text class="s" x="90" y="119" text-anchor="middle">max one channel</text>
<rect class="bxa" x="190" y="96" width="140" height="36" rx="4"/><text class="s" x="260" y="119" text-anchor="middle">record code Φ(x0)</text>
<rect class="bxa" x="360" y="96" width="140" height="36" rx="4"/><text class="s" x="430" y="119" text-anchor="middle">max whole layer</text>
<rect class="bxo" x="20" y="164" width="140" height="46" rx="4"/><text class="s" x="90" y="184" text-anchor="middle">what it wants</text><text class="s m" x="90" y="200" text-anchor="middle">surreal icon</text>
<rect class="bxo" x="190" y="164" width="140" height="46" rx="4"/><text class="s" x="260" y="184" text-anchor="middle">best reconstruction</text><text class="s m" x="260" y="200" text-anchor="middle">of that code</text>
<rect class="bxo" x="360" y="164" width="140" height="46" rx="4"/><text class="s" x="430" y="184" text-anchor="middle">amplified photo</text><text class="s m" x="430" y="200" text-anchor="middle">fed back in</text>
<path class="ln" d="M90,72 V94" marker-end="url(#p291r5a)"/>
<path class="ln" d="M260,72 V94" marker-end="url(#p291r5a)"/>
<path class="ln" d="M430,72 V94" marker-end="url(#p291r5a)"/>
<path class="la" d="M90,132 V162" marker-end="url(#p291r5a)"/>
<path class="la" d="M260,132 V162" marker-end="url(#p291r5a)"/>
<path class="la" d="M430,132 V162" marker-end="url(#p291r5a)"/>
<path class="lo" d="M430,210 V234 H90 V212" marker-end="url(#p291r5b)"/>
<text class="s m" x="260" y="252" text-anchor="middle">DeepDream repeats; the others stop</text>
</svg>
<figcaption>Same gradient machinery, three different questions: what a unit wants, what a code keeps, and what a layer amplifies.</figcaption>
</figure>

## DeepDream

DeepDream is the layer objective, starting from a real image, applied repeatedly. Instead of maximizing one channel, it maximizes the overall activation of a layer:

```text
x* = argmax_x  ||A_L(x)||²
```

Olah et al. list this as the "Layer / DeepDream" objective, and it is the objective used in Google's 2015 `deepdream` notebook (https://github.com/google/deepdream).

The procedure, in the notebook's terms:

1. Pick a layer and a starting image.
2. Build an **octave pyramid**: resize the image by a factor (about 1.4) several times, from small to large.
3. At each octave, run a few gradient-ascent steps on the layer activation, with:
   - the gradient normalized by its average magnitude,
   - random **jitter** (shift) before each step,
   - a **Gaussian blur** of the gradient/image,
   - clipping to a valid range.
4. Upscale to the next octave and repeat.
5. Feed the result back as the input for another round ("dream on the dream") to accumulate detail.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="DeepDream runs the same image through octaves of increasing size. In each octave it takes gradient ascent steps on a layer activation, with jitter, blur and clipping, then upscales to the next octave. The final dream is fed back as the next input, so detail accumulates.">
<defs><marker id="p291r6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p291r6b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Octaves: small first, then upscale</text>
<rect class="bx" x="20" y="150" width="70" height="30" rx="3"/><text class="s" x="55" y="170" text-anchor="middle">input</text>
<rect class="bx" x="110" y="140" width="70" height="40" rx="3"/><text class="s" x="145" y="165" text-anchor="middle">oct 1</text>
<rect class="bx" x="200" y="124" width="70" height="56" rx="3"/><text class="s" x="235" y="156" text-anchor="middle">oct 2</text>
<rect class="bx" x="290" y="102" width="70" height="78" rx="3"/><text class="s" x="325" y="145" text-anchor="middle">oct 3</text>
<rect class="bxo" x="380" y="74" width="80" height="106" rx="3"/><text class="s" x="420" y="131" text-anchor="middle">dream</text>
<path class="ln" d="M90,165 H108" marker-end="url(#p291r6a)"/>
<path class="ln" d="M180,160 H198" marker-end="url(#p291r6a)"/>
<path class="ln" d="M270,152 H288" marker-end="url(#p291r6a)"/>
<path class="ln" d="M360,140 H378" marker-end="url(#p291r6a)"/>
<text class="s m" x="145" y="200" text-anchor="middle">×1.4 each step</text>
<text class="s m" x="325" y="200" text-anchor="middle">jitter, blur, clip at every ascent step</text>
<path class="lo" d="M420,180 V240 H55 V182" marker-end="url(#p291r6b)"/>
<text class="s ok" x="240" y="256" text-anchor="middle">feed the dream back in: repeat</text>
</svg>
<figcaption>DeepDream climbs a layer's activation across a pyramid of resolutions, then reuses its own output as the next input.</figcaption>
</figure>

What comes out depends on the layer. Early layers amplify edges and swirls; deep layers amplify object-like patterns, which is why the 2015 images are full of eyes and dog faces ("Inceptionism"). This is not the network "imagining" in a generative sense: it is gradient ascent finding inputs the layer already responds to, and repeating that amplifies whatever the layer detects.

DeepDream is a useful bridge between visualization and inversion:

- It uses the **layer** objective, like an activation atlas averages a whole layer, not a single unit.
- It starts from an **image**, like inversion, but does not try to preserve that image's code; it exaggerates it.
- It **iterates**, so each pass is an adversarial perturbation of the last. The result is a fixed point of the amplification, not a sample from the data distribution.

## Reading the pictures honestly

Every method in this note produces an image by optimizing a number. That makes the images informative and untrustworthy in the same way:

1. **They are not samples.** Zeiler & Fergus say it for deconv reconstructions; Olah et al. say it for optimized feature visualizations. A pretty picture is evidence about a gradient, not about the data distribution.
2. **They can be adversarial.** The image that maximizes a neuron may be one the neuron was never meant to see. Regularization reduces this but does not eliminate it.
3. **Neurons are polysemantic.** One channel can mean several unrelated things. Use multiple facets and cross-check with dataset examples.
4. **The unit is not the model.** A single channel's visualization says nothing about what the network does with it downstream. Attribution (topic 292) and causal interventions are the next steps.
5. **Randomization is the cheapest sanity check.** Change the weights to random and re-run: if the picture is unchanged, it came from the input prior, not the model. Adebayo et al. formalized this for saliency methods (*Sanity Checks for Saliency Maps*, https://arxiv.org/abs/1810.03292); the same logic applies to feature visualization.
6. **Quantify when you can.** Network dissection gives a number for how many units align with concepts; human studies give a number for how interpretable the images are. Neither is the whole story, but both beat "looks good".

## Code

### Capture and draw activation maps

```python
import torch
import matplotlib.pyplot as plt

acts = {}

def hook(module, inp, out):
    acts["conv4"] = out.detach()          # (B, C, H, W)

model.conv4.register_forward_hook(hook)
model(img)
a = acts["conv4"][0]                       # (C, H, W)

fig, axes = plt.subplots(2, 4, figsize=(10, 5))
for ax, k in zip(axes.ravel(), [0, 17, 42, 99, 137, 200, 311, 400]):
    ax.imshow(a[k].cpu(), cmap="viridis")   # where channel k fired
    ax.set_title(f"channel {k}")
    ax.axis("off")
```

### Draw the first-layer filters

```python
w = model.conv1.weight.detach().cpu()      # (K, C_in, k, k)
w = (w - w.min()) / (w.max() - w.min())    # per-tensor normalize for display
grid = torch.nn.functional.interpolate(w, scale_factor=4, mode="nearest")
# tile grid into a (K*4k, K*4k) image and imshow it
```

First-layer filters are the only ones that are directly images. For deeper layers, use optimization or a deconvnet.

### Activation maximization

```python
import torch.nn.functional as F

x = torch.randn(1, 3, 224, 224, requires_grad=True)
for step in range(300):
    a = model.conv4(x)[0, 137]              # channel 137, all positions
    loss = -a.mean()
    loss.backward()
    g = x.grad / x.grad.abs().mean()         # scale-free step
    x.data.add_(g, alpha=0.05)              # ascent
    x.grad.zero_()
    x.data = F.avg_pool2d(x.data, 3, 1, 1)  # blur prior
```

Add jitter and rotation around this loop for much better images. Optimize a channel, a single neuron `[0, 137, i, j]`, a layer (DeepDream), or a class logit.

### Feature inversion

```python
x = torch.randn_like(x0, requires_grad=True)
target = layer(model(x0)).detach()
for step in range(500):
    loss = F.mse_loss(layer(model(x)), target) + 1e-4 * x.abs().mean()
    loss.backward()
    x.data.add_(-x.grad, alpha=0.1)
    x.grad.zero_()
```

### DeepDream sketch

```python
def deepdream(model, img, layer, octaves=4, scale=1.4, steps=10):
    for octave in range(octaves):
        size = [int(d * scale ** octave) for d in img.shape[-2:]]
        img = F.interpolate(img, size=size, mode="bilinear", align_corners=False)
        for _ in range(steps):
            x = img.clone().requires_grad_(True)
            a = layer(model(x))
            (-(a ** 2).mean()).backward()    # maximize layer energy
            g = x.grad / x.grad.abs().mean()
            img = img + 0.01 * g
            img = F.avg_pool2d(img, 3, 1, 1)  # blur
            img = img.clamp(-2, 2)
    return img
```

## Recall

1. Why is a conv filter's activation map a spatial grid rather than one number?
2. What does layer 4 of a CNN tend to detect that layer 1 does not, and who showed it?
3. Why does unregularized activation maximization produce adversarial-looking images, and what are the three main families of fixes?
4. How does feature inversion differ from feature visualization?
5. What is DeepDream maximizing, and why does it feed its own output back?
6. Why is "neuron = concept" a risky assumption?

<details><summary>Answers</summary>

1. A filter is applied at every spatial position (weight sharing); each position gives one dot product, so the responses form an `H×W` plane per filter. The full layer output is `(C, H, W)`.
2. Layer 1 detects edges and color blobs; layer 4 detects class-specific object parts such as dog faces or bird legs. Zeiler & Fergus showed this by projecting the top activations of each feature map back to pixels with a deconvnet.
3. With no natural-image prior, gradient ascent finds high-frequency inputs that exploit the network; these are adversarial examples. Fixes: frequency penalization (blur, TV, L2), transformation robustness (jitter, rotate, scale), and learned priors (GAN/VAE) or dataset examples.
4. Inversion reconstructs an image from a *specific* code `Φ(x0)` (what the layer keeps), while visualization maximizes a *unit's* activation over any image (what the unit wants).
5. It maximizes the squared norm of a whole layer's activations, `||A_L(x)||²`. Feeding the output back repeats the amplification, so patterns the layer detects become stronger and spread across scales.
6. Channels are polysemantic and features are superposed; one unit can respond to several unrelated concepts, and random combinations of units can be as interpretable as single units. Use multiple facets, dataset examples and a randomized-model check.

</details>

## Sources

- Zeiler & Fergus, *Visualizing and Understanding Convolutional Networks* (ECCV 2014) — https://arxiv.org/abs/1311.2901
- Simonyan, Vedaldi & Zisserman, *Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps* (ICLR workshop 2014) — https://arxiv.org/abs/1312.6034
- Erhan, Bengio, Courville & Vincent, *Visualizing Higher-Layer Features of a Deep Network* (Tech Report 1341, University of Montreal, 2009) — described in the above and in Distill's Feature Visualization
- Olah, Mordvintsev & Schubert, *Feature Visualization*, Distill 2017 — https://distill.pub/2017/feature-visualization/
- Olah et al., *The Building Blocks of Interpretability*, Distill 2018 — https://distill.pub/2018/building-blocks/
- Carter et al., *Exploring Neural Networks with Activation Atlases*, Distill 2019 — https://distill.pub/2019/activation-atlas/
- Yosinski et al., *Understanding Neural Networks Through Deep Visualization* (ICML DL workshop 2015) — https://arxiv.org/abs/1506.06579 and https://yosinski.com/deepvis
- Mahendran & Vedaldi, *Understanding Deep Image Representations by Inverting Them* (CVPR 2015) — https://arxiv.org/abs/1412.0035
- Mahendran & Vedaldi, *Visualizing Deep Convolutional Neural Networks Using Natural Pre-Images* (IJCV 2016) — https://arxiv.org/abs/1512.02017
- Dosovitskiy & Brox, *Inverting Visual Representations with Convolutional Networks* (CVPR 2016) — https://arxiv.org/abs/1506.02753
- Mordvintsev, Olah & Tyka, *Inceptionism: Going Deeper into Neural Networks* (Google Research Blog, 2015), code at https://github.com/google/deepdream
- Nguyen, Yosinski & Clune, *Deep Neural Networks are Easily Fooled* (CVPR 2015) — https://arxiv.org/abs/1412.1897
- Nguyen, Yosinski & Clune, *Multifaceted Feature Visualization* (2016) — https://arxiv.org/abs/1602.03616
- Nguyen, Clune, Bengio, Dosovitskiy & Yosinski, *Plug & Play Generative Networks* (CVPR 2017) — https://arxiv.org/abs/1612.00005
- Szegedy et al., *Intriguing properties of neural networks* (ICLR 2014) — https://arxiv.org/abs/1312.6199
- Springenberg et al., *Striving for Simplicity: The All Convolutional Net* (ICLR workshop 2015) — https://arxiv.org/abs/1412.6806
- Adebayo et al., *Sanity Checks for Saliency Maps* (NeurIPS 2018) — https://arxiv.org/abs/1810.03292
- Bau et al., *Network Dissection: Quantifying Interpretability of Deep Visual Representations* (CVPR 2017) — https://arxiv.org/abs/1704.05796
- Dumoulin & Visin, *A guide to convolution arithmetic for deep learning* (2016) — https://arxiv.org/abs/1603.07285
- Krizhevsky, Sutskever & Hinton, *ImageNet Classification with Deep Convolutional Neural Networks* (NIPS 2012) — https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
