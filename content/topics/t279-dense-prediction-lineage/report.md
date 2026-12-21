# 279 — Dense-prediction lineage: FCN → U-Net → DeepLab → universal

**Part:** 07 Computer Vision > Segmentation
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers → notes → report

## What dense prediction is

Classification maps an image to one label; detection maps it to a set of boxes; dense prediction maps every pixel to a value. Segmentation is dense prediction with structured labels: a class per pixel (semantic), an object id per pixel (instance), or both (panoptic). The output is a tensor `H × W × C`, and the loss is summed over spatial positions.

That sum is the quiet insight of FCN: if the loss is a sum over positions, then gradient descent on whole images is the same as gradient descent on every receptive field at once (Long et al., 2015, §3). Whole-image dense training is therefore not an approximation; it is the exact objective, computed more efficiently because overlapping patches share work.

Two tensions run through the whole lineage:

1. **Context versus localization.** Pooling and stride grow the receptive field, which is good for "what", but shrink the map, which is bad for "where". Every architecture here is a different answer to keeping both.
2. **Fixed versus variable output.** Per-pixel classification has a fixed `C`-channel output. Instances are a variable-length set: zero objects, or fifty. Universal models resolve this by predicting a fixed set of `N` masks plus `N` class labels.

The metrics differ by task and are not interchangeable: mIoU and Dice for semantic masks, AP for instance masks, PQ for panoptic. One model can produce all three, but the numbers live in different units.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Timeline of four stages. FCN 2015: classifier to one-by-one convolutions, upsample and skip, 62.2 mIoU on VOC 2012. U-Net 2015: symmetric encoder-decoder with concatenated skips, 23 convolution layers, 92.0 percent IoU on ISBI cells. DeepLab 2015 to 2018: atrous convolution and ASPP, then an encoder-decoder, VOC 2012 from 71.6 to 89.0 mIoU. MaskFormer, Mask2Former and OneFormer 2021 to 2023: N masks times N class labels, one architecture for three tasks, 57.8 PQ and 50.1 AP on COCO, 57.7 mIoU on ADE20K.">
<defs><marker id="r279d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="gr" x1="34" y1="40" x2="34" y2="312"/>
<circle class="fa" cx="34" cy="70" r="5"/>
<circle class="fa" cx="34" cy="140" r="5"/>
<circle class="fa" cx="34" cy="210" r="5"/>
<circle class="fa" cx="34" cy="280" r="5"/>
<rect class="bx" x="60" y="41" width="400" height="58" rx="6"/>
<text class="h" x="72" y="62">FCN · 2015 · Long, Shelhamer, Darrell</text>
<text class="s" x="72" y="79">classifier → 1×1 conv → learned upsample + skip</text>
<text class="s mono ac" x="72" y="93">VOC12 test 62.2 mIoU · ~175 ms</text>
<rect class="bx" x="60" y="111" width="400" height="58" rx="6"/>
<text class="h" x="72" y="132">U-Net · 2015 · Ronneberger, Fischer, Brox</text>
<text class="s" x="72" y="149">symmetric encoder-decoder, concat skips</text>
<text class="s mono ok" x="72" y="163">ISBI cells 92.0% IoU · 23 conv layers</text>
<rect class="bx" x="60" y="181" width="400" height="58" rx="6"/>
<text class="h" x="72" y="202">DeepLab v1 → v3+ · 2015–2018 · Chen et al.</text>
<text class="s" x="72" y="219">atrous convolution + ASPP → encoder-decoder</text>
<text class="s mono ac" x="72" y="233">VOC12 test 71.6 → 79.7 → 85.7 → 89.0</text>
<rect class="bx" x="60" y="251" width="400" height="58" rx="6"/>
<text class="h" x="72" y="272">MaskFormer → Mask2Former · 2021–2023</text>
<text class="s" x="72" y="289">N masks × N class labels: one architecture, 3 tasks</text>
<text class="s mono ok" x="72" y="303">COCO 57.8 PQ · 50.1 AP · ADE20K 57.7 mIoU</text>
</svg>
<figcaption>Four moves: make the classifier dense, add skips, keep resolution with dilation, then replace per-pixel labels with a set of masks.</figcaption>
</figure>

## Stage 1 — FCN (2015): a classifier is already a heatmap

Take a classification network (AlexNet, VGG-16, GoogLeNet) and throw away nothing but the final classifier. Every fully connected layer is a convolution whose kernel covers its whole input: a 4096-d fc becomes a 4096-channel convolution. The net now accepts any input size and returns a coarse `C × h × w` heatmap instead of one vector.

Three pieces complete the segmentation net:

- a `1 × 1` convolution with `C` class channels, giving a score at every coarse location;
- a **deconvolution** (backwards strided convolution) that learns to upsample the scores back to pixels;
- **skip connections** that fuse a coarse, semantic layer with a fine, appearance layer.

For VGG-16 the coarsest stride is 32, so the plain model is FCN-32s. Fusing the pool4 prediction at stride 16 gives FCN-16s; fusing pool3 at stride 8 gives FCN-8s. The fusion is elementwise addition after upsampling, and each finer net is initialized from the coarser one.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Nested feature maps at one eighth, one sixteenth and one thirty-second resolution. Fusing the coarse map with finer maps produces FCN-32s at 59.4 mIoU, FCN-16s at 62.4 and FCN-8s at 62.7 on VOC 2011 validation.">
<defs><marker id="r279d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="26">Coarse semantics + fine appearance</text>
<rect class="bx" x="45" y="75" width="150" height="150" rx="4"/>
<rect class="bxa" x="72" y="102" width="96" height="96" rx="4"/>
<rect class="bxo" x="98" y="128" width="44" height="44" rx="4"/>
<text class="s" x="52" y="91">1/8 · pool3</text>
<text class="s" x="79" y="118">1/16 · pool4</text>
<text class="s" x="105" y="144">1/32</text>
<text class="s" x="105" y="158">conv7</text>
<circle class="fa" cx="120" cy="150" r="0"/>
<path class="la" d="M195,150 H230 V78 H250" marker-end="url(#r279d2a)"/>
<path class="la" d="M195,150 H230 V158 H250" marker-end="url(#r279d2a)"/>
<path class="la" d="M195,150 H230 V238 H250" marker-end="url(#r279d2a)"/>
<rect class="bx" x="250" y="60" width="110" height="36" rx="5"/>
<text class="s" x="262" y="83">FCN-32s</text>
<text class="s mono" x="400" y="83" text-anchor="end">59.4</text>
<rect class="bx" x="250" y="140" width="110" height="36" rx="5"/>
<text class="s" x="262" y="163">FCN-16s</text>
<text class="s mono" x="400" y="163" text-anchor="end">62.4</text>
<rect class="bx" x="250" y="220" width="110" height="36" rx="5"/>
<text class="s" x="262" y="243">FCN-8s</text>
<text class="s mono" x="400" y="243" text-anchor="end">62.7</text>
<text class="s m" x="250" y="270">VOC 2011 val mIoU</text>
</svg>
<figcaption>Each skip brings a finer map into the prediction: 59.4 → 62.4 → 62.7 mIoU on VOC 2011 validation.</figcaption>
</figure>

The numbers: FCN-8s reaches **62.2 mIoU on VOC 2012 test**, a 20% relative improvement over SDS (51.6), and takes about **175 ms** for a 500 × 500 image against roughly 50 s for SDS (114× for the convnet alone, 286× overall) (Long et al., 2015, Table 3). On VOC 2011 validation, the skip ladder is 59.4 → 62.4 → 62.7.

Why it mattered: it made dense prediction an end-to-end whole-image learning problem, with no patch sampling and no per-region classifier. What it did not solve: the output is still a fixed `C`-channel map, at stride 8 at best, with no notion of an object. The VGG-16 version also carries 134M parameters (Table 1).

## Stage 2 — U-Net (2015): symmetric skips for very few labels

U-Net takes the FCN idea and makes the shape symmetric. The contracting path is a plain convnet: two 3×3 convolutions with ReLU, then 2×2 max pooling, doubling channels at every level (64 → 128 → 256 → 512 → 1024). The expanding path does a 2×2 up-convolution (halving channels), **concatenates** the matching encoder feature map, then applies two 3×3 convolutions. A final 1×1 convolution maps 64 channels to the classes. In total: **23 convolutional layers** (Ronneberger et al., 2015, §2).

The skip is a concatenation, not an addition. The decoder receives the actual high-resolution appearance from the encoder and learns how to combine it with the upsampled context, instead of being forced to add them in a fixed way. That is the whole architectural trick, and it is why the family outlives the paper.

Two practical details matter as much as the architecture:

- **Valid convolutions** shrink the map (572 × 572 input → 388 × 388 output), so the net segments large images by overlap-tiling and mirrors the missing border context.
- **Augmentation with few labels**: the EM experiment uses only **30 images** of 512 × 512. Elastic deformations (random displacements on a coarse 3 × 3 grid, Gaussian σ = 10 px, bicubic interpolation), shifts, rotations and gray-value changes carry the training. A weighted cross-entropy (weight `w0 = 10` near cell borders, σ ≈ 5 px) forces the net to learn the thin separation between touching cells (Ronneberger et al., 2015, §3 and §3.1).

<figure class="dg">
<svg viewBox="0 0 480 375" role="img" aria-label="U-Net: encoder boxes from 128 squared with 64 channels down to 8 squared with 1024 channels, then a symmetric decoder back to 128 squared with 64 channels. Dashed skip connections copy and crop each encoder map into the matching decoder level. Input 572 squared, output 388 squared labels.">
<defs><marker id="r279d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker>
<marker id="r279d3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="67" y="30" text-anchor="middle">572² input</text>
<text class="s m" x="412" y="30" text-anchor="middle">388² labels</text>
<path class="ln" d="M67,34 V45" marker-end="url(#r279d3a)"/>
<path class="ln" d="M412,45 V34" marker-end="url(#r279d3a)"/>
<rect class="bxa" x="25" y="45" width="85" height="34" rx="5"/>
<text class="s mono" x="67" y="66" text-anchor="middle">128² · 64</text>
<rect class="bxa" x="25" y="110" width="85" height="34" rx="5"/>
<text class="s mono" x="67" y="131" text-anchor="middle">64² · 128</text>
<rect class="bxa" x="25" y="175" width="85" height="34" rx="5"/>
<text class="s mono" x="67" y="196" text-anchor="middle">32² · 256</text>
<rect class="bxa" x="25" y="240" width="85" height="34" rx="5"/>
<text class="s mono" x="67" y="261" text-anchor="middle">16² · 512</text>
<rect class="bxo" x="185" y="305" width="110" height="34" rx="5"/>
<text class="s mono" x="240" y="326" text-anchor="middle">8² · 1024</text>
<path class="ln" d="M67,79 V110" marker-end="url(#r279d3a)"/>
<path class="ln" d="M67,144 V175" marker-end="url(#r279d3a)"/>
<path class="ln" d="M67,209 V240" marker-end="url(#r279d3a)"/>
<text class="s m" x="75" y="99">pool</text>
<text class="s m" x="75" y="164">pool</text>
<text class="s m" x="75" y="229">pool</text>
<path class="ln" d="M67,274 V322 H185" marker-end="url(#r279d3a)"/>
<path class="ln" d="M295,322 H412 V274" marker-end="url(#r279d3a)"/>
<rect class="bxa" x="370" y="240" width="85" height="34" rx="5"/>
<text class="s mono" x="412" y="261" text-anchor="middle">16² · 512</text>
<rect class="bxa" x="370" y="175" width="85" height="34" rx="5"/>
<text class="s mono" x="412" y="196" text-anchor="middle">32² · 256</text>
<rect class="bxa" x="370" y="110" width="85" height="34" rx="5"/>
<text class="s mono" x="412" y="131" text-anchor="middle">64² · 128</text>
<rect class="bxa" x="370" y="45" width="85" height="34" rx="5"/>
<text class="s mono" x="412" y="66" text-anchor="middle">128² · 64</text>
<path class="ln" d="M412,240 V209" marker-end="url(#r279d3a)"/>
<path class="ln" d="M412,175 V144" marker-end="url(#r279d3a)"/>
<path class="ln" d="M412,110 V79" marker-end="url(#r279d3a)"/>
<text class="s m" x="420" y="230">up 2×2</text>
<text class="s m" x="420" y="165">up 2×2</text>
<text class="s m" x="420" y="100">up 2×2</text>
<path class="la dash" d="M110,62 H370" marker-end="url(#r279d3b)"/>
<path class="la dash" d="M110,127 H370" marker-end="url(#r279d3b)"/>
<path class="la dash" d="M110,192 H370" marker-end="url(#r279d3b)"/>
<path class="la dash" d="M110,257 H370" marker-end="url(#r279d3b)"/>
<text class="s ac" x="240" y="56" text-anchor="middle">copy + crop (concat)</text>
<text class="s m" x="120" y="367">skip gives the decoder both where and what</text>
</svg>
<figcaption>The U is symmetric on purpose: every downsampling has a matching upsampling, and every decoder level gets its encoder map concatenated back.</figcaption>
</figure>

The results are the reason the paper endured. On the ISBI EM challenge it reaches warping error **0.000353** and rand error **0.0382**, beating the sliding-window net of Ciresan et al. (0.000420 / 0.0504). On the ISBI cell tracking challenge 2015 it gets **92.03% IoU** on PhC-U373 (second best 83%) and **77.56%** on DIC-HeLa (second best 46%). A 512 × 512 image takes under a second on a GPU, and training took 10 hours on a 6 GB Titan (Ronneberger et al., 2015, §4).

The descendants are a family, not a model: U-Net++ with nested dense skips, Attention U-Net with gated skips, and nnU-Net, which configures the whole pipeline (preprocessing, patch size, augmentation) for a new dataset and wins medical challenges without manual tuning. The pattern "encoder-decoder with a skip" is now a default for any dense task with small data.

## Stage 3 — DeepLab (2015–2018): keep the resolution, grow the context

### 3.1 Atrous convolution

A pooling layer or a strided convolution is how a convnet grows its receptive field, and also how it loses the pixel grid. Atrous (dilated) convolution breaks that coupling: insert `r − 1` zeros between kernel taps. A 3×3 kernel keeps its **9 weights** but covers `2r + 1` pixels: `r = 1` is ordinary, `r = 2` spans 5×5, `r = 6` spans 13×13, `r = 18` spans 37×37 (Chen et al., 2016, §2). "Output stride" is input size divided by feature size; DeepLab evaluates at 8 or 16 instead of 32.

The trade is memory, not parameters: high-resolution feature maps stay alive through the network. DeepLab's answer is to accept that cost for segmentation, where spatial precision is the whole point.

<figure class="dg">
<svg viewBox="0 0 480 355" role="img" aria-label="Left: a seven by seven pixel grid with a three by three kernel at rate two. Nine highlighted weights are spread over a five by five footprint. Right: ASPP runs one-by-one, three-by-three at rates six, twelve and eighteen, and image pooling in parallel, then concatenates and applies a one-by-one convolution.">
<defs><marker id="r279d4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Atrous: same 9 weights, wider reach</text>
<g>
<rect class="bx" x="30" y="40" width="18" height="18"/><rect class="bx" x="48" y="40" width="18" height="18"/><rect class="bx" x="66" y="40" width="18" height="18"/><rect class="bx" x="84" y="40" width="18" height="18"/><rect class="bx" x="102" y="40" width="18" height="18"/><rect class="bx" x="120" y="40" width="18" height="18"/><rect class="bx" x="138" y="40" width="18" height="18"/>
<rect class="bx" x="30" y="58" width="18" height="18"/><rect class="fa" x="48" y="58" width="18" height="18"/><rect class="bx" x="66" y="58" width="18" height="18"/><rect class="fa" x="84" y="58" width="18" height="18"/><rect class="bx" x="102" y="58" width="18" height="18"/><rect class="fa" x="120" y="58" width="18" height="18"/><rect class="bx" x="138" y="58" width="18" height="18"/>
<rect class="bx" x="30" y="76" width="18" height="18"/><rect class="bx" x="48" y="76" width="18" height="18"/><rect class="bx" x="66" y="76" width="18" height="18"/><rect class="bx" x="84" y="76" width="18" height="18"/><rect class="bx" x="102" y="76" width="18" height="18"/><rect class="bx" x="120" y="76" width="18" height="18"/><rect class="bx" x="138" y="76" width="18" height="18"/>
<rect class="bx" x="30" y="94" width="18" height="18"/><rect class="fa" x="48" y="94" width="18" height="18"/><rect class="bx" x="66" y="94" width="18" height="18"/><rect class="fa" x="84" y="94" width="18" height="18"/><rect class="bx" x="102" y="94" width="18" height="18"/><rect class="fa" x="120" y="94" width="18" height="18"/><rect class="bx" x="138" y="94" width="18" height="18"/>
<rect class="bx" x="30" y="112" width="18" height="18"/><rect class="bx" x="48" y="112" width="18" height="18"/><rect class="bx" x="66" y="112" width="18" height="18"/><rect class="bx" x="84" y="112" width="18" height="18"/><rect class="bx" x="102" y="112" width="18" height="18"/><rect class="bx" x="120" y="112" width="18" height="18"/><rect class="bx" x="138" y="112" width="18" height="18"/>
<rect class="bx" x="30" y="130" width="18" height="18"/><rect class="fa" x="48" y="130" width="18" height="18"/><rect class="bx" x="66" y="130" width="18" height="18"/><rect class="fa" x="84" y="130" width="18" height="18"/><rect class="bx" x="102" y="130" width="18" height="18"/><rect class="fa" x="120" y="130" width="18" height="18"/><rect class="bx" x="138" y="130" width="18" height="18"/>
<rect class="bx" x="30" y="148" width="18" height="18"/><rect class="bx" x="48" y="148" width="18" height="18"/><rect class="bx" x="66" y="148" width="18" height="18"/><rect class="bx" x="84" y="148" width="18" height="18"/><rect class="bx" x="102" y="148" width="18" height="18"/><rect class="bx" x="120" y="148" width="18" height="18"/><rect class="bx" x="138" y="148" width="18" height="18"/>
<rect class="ln dash" x="48" y="58" width="90" height="90"/>
</g>
<text class="s m" x="30" y="186">3×3 kernel, rate 2: 9 samples over 5×5</text>
<text class="h" x="190" y="55">rate → footprint</text>
<text class="s mono" x="190" y="78">r=1  → 3×3</text>
<text class="s mono" x="190" y="96">r=2  → 5×5</text>
<text class="s mono" x="190" y="114">r=6  → 13×13</text>
<text class="s mono" x="190" y="132">r=18 → 37×37</text>
<text class="s ok" x="190" y="156">no new weights</text>
<text class="h" x="20" y="215">ASPP: several rates in parallel</text>
<rect class="bxa" x="20" y="235" width="70" height="70" rx="5"/>
<text class="s" x="55" y="265" text-anchor="middle">1/16</text>
<text class="s" x="55" y="281" text-anchor="middle">features</text>
<rect class="bx" x="120" y="228" width="100" height="20" rx="4"/>
<text class="s" x="170" y="242" text-anchor="middle">1×1 conv</text>
<rect class="bx" x="120" y="252" width="100" height="20" rx="4"/>
<text class="s" x="170" y="266" text-anchor="middle">3×3 · r=6</text>
<rect class="bx" x="120" y="276" width="100" height="20" rx="4"/>
<text class="s" x="170" y="290" text-anchor="middle">3×3 · r=12</text>
<rect class="bx" x="120" y="300" width="100" height="20" rx="4"/>
<text class="s" x="170" y="314" text-anchor="middle">3×3 · r=18</text>
<rect class="bx" x="120" y="324" width="100" height="20" rx="4"/>
<text class="s" x="170" y="338" text-anchor="middle">image pool</text>
<path class="ln" d="M90,270 H120" marker-end="url(#r279d4a)"/>
<path class="ln" d="M220,238 H250"/>
<path class="ln" d="M220,262 H250"/>
<path class="ln" d="M220,286 H250"/>
<path class="ln" d="M220,310 H250"/>
<path class="ln" d="M220,334 H250"/>
<path class="ln" d="M250,238 V334"/>
<path class="ln" d="M250,286 H280" marker-end="url(#r279d4a)"/>
<rect class="bxo" x="280" y="250" width="60" height="70" rx="5"/>
<text class="s" x="310" y="278" text-anchor="middle">concat</text>
<text class="s" x="310" y="294" text-anchor="middle">5 × 256</text>
<path class="ln" d="M340,285 H380" marker-end="url(#r279d4a)"/>
<rect class="bxa" x="380" y="265" width="80" height="40" rx="5"/>
<text class="s" x="420" y="282" text-anchor="middle">1×1</text>
<text class="s" x="420" y="298" text-anchor="middle">logits</text>
</svg>
<figcaption>Atrous convolution spends the same weights over a wider span; ASPP runs several rates plus a global branch and fuses them.</figcaption>
</figure>

### 3.2 v1 (2015): stride 8 plus a CRF

VGG-16 backbone, scores at 1/8 resolution, bilinear upsample ×8, then a fully connected pairwise CRF to snap boundaries to edges. VOC 2012 test: **71.6% mIoU**, 7.2 points over the second best. Speed: **8 fps** for the dense CNN plus 0.5 s for mean-field CRF inference on a Titan X. Fine-tuning on VOC 2012 took about 10 hours (Chen et al., 2015, §3–4).

### 3.3 v2 (2016; TPAMI 2018): ASPP and ResNet-101

ASPP probes the feature map with several atrous rates in parallel, so objects and context at different scales enter the same representation. The large variant uses rates `{6, 12, 18, 24}`; ResNet-101 replaces VGG. VOC 2012 test: **79.7% mIoU** with CRF; Cityscapes: **70.4%** (Chen et al., 2018, Tables 5–7).

### 3.4 v3 (2017): the CRF is no longer needed

Two changes: apply atrous convolution in **cascade** (duplicate the last ResNet blocks, increasing rate), and improve ASPP with **image-level features** (global average pooling, 1×1 conv, upsampled and concatenated) plus batch normalization. Inference at output stride 8. No DenseCRF. VOC 2012 test: **85.7%**, or 86.9% with COCO/JFT pretraining (Chen et al., 2017, Table 7).

### 3.5 v3+ (2018): encoder-decoder and separable convolution

ASPP is a strong encoder but its output is coarse. v3+ adds a small decoder: take low-level features at 1/4, reduce them with a 1×1 convolution to 48 channels, concatenate with the upsampled encoder output, run a 3×3 convolution, and upsample. The backbone is a modified Xception using **depthwise separable** (atrous) convolutions, which cut computation while keeping accuracy. VOC 2012 test: **89.0%**; Cityscapes: **82.1%**; no post-processing (Chen et al., 2018b, Tables 6–7).

What DeepLab did not change: the output is still a fixed `C`-channel map, there is no instance notion, and high-resolution atrous feature maps are memory-hungry. Dilation also creates grid artifacts, which later work addresses with hybrid or learnable rates.

## Stage 4 — Universal (2021–2023): from per-pixel classes to a set of masks

The representation changes here. Instead of "each pixel gets one of `C` labels", predict a set of `N` binary masks and `N` class labels. `N` is fixed (100 by default), so a variable number of objects fits a fixed tensor. At training time a bipartite matching assigns predictions to ground-truth segments, so there are no anchors, no NMS, and no per-pixel softmax. The same head covers semantic, instance and panoptic: the task is only how the masks are interpreted and merged afterwards.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="Three panels over the same scene. Semantic gives one class colour to every pixel, so two objects of the same class merge. Instance gives each object its own mask. Panoptic labels stuff regions and separates thing instances, covering every pixel exactly once.">
<text class="h" x="15" y="20">Same pixels, three label semantics</text>
<rect class="bx" x="15" y="30" width="140" height="120" rx="5"/>
<rect class="fm" x="25" y="40" width="120" height="100"/>
<circle class="fa" cx="60" cy="72" r="14"/>
<circle class="fa" cx="105" cy="80" r="11"/>
<text class="s" x="85" y="168" text-anchor="middle">semantic</text>
<text class="s m" x="85" y="188" text-anchor="middle">class per pixel</text>
<text class="s m" x="85" y="206" text-anchor="middle">same class = one blob</text>
<rect class="bx" x="170" y="30" width="140" height="120" rx="5"/>
<rect class="fm" x="180" y="40" width="120" height="100"/>
<circle class="fa" cx="215" cy="72" r="14"/>
<circle class="fo" cx="260" cy="80" r="11"/>
<text class="s" x="240" y="168" text-anchor="middle">instance</text>
<text class="s m" x="240" y="188" text-anchor="middle">object id per pixel</text>
<text class="s m" x="240" y="206" text-anchor="middle">each object separate</text>
<rect class="bx" x="325" y="30" width="140" height="120" rx="5"/>
<rect class="fm" x="335" y="40" width="120" height="100"/>
<rect class="fb" x="335" y="104" width="120" height="36"/>
<text class="s" x="395" y="127" text-anchor="middle">road (stuff)</text>
<circle class="fa" cx="370" cy="72" r="14"/>
<circle class="fo" cx="415" cy="80" r="11"/>
<text class="s" x="395" y="168" text-anchor="middle">panoptic</text>
<text class="s m" x="395" y="188" text-anchor="middle">stuff + things</text>
<text class="s m" x="395" y="206" text-anchor="middle">every pixel once</text>
</svg>
<figcaption>Semantic merges by class, instance separates objects, panoptic does both and must cover every pixel exactly once.</figcaption>
</figure>

### 4.1 MaskFormer (2021): mask classification is enough

MaskFormer shows that the same model, loss and training procedure handle semantic and panoptic segmentation if every segment is a mask plus a global class label. It reaches **52.7 PQ on COCO panoptic** and **55.6 mIoU on ADE20K semantic** (Cheng et al., 2021). The remaining weakness was instance segmentation: universal models still trailed the specialized ones.

### 4.2 Mask2Former (2022): universal, and efficient

Mask2Former keeps the mask-classification meta-architecture (backbone → pixel decoder → Transformer decoder) and changes three things (Cheng et al., 2022, §3):

1. **Masked attention.** Cross-attention is restricted to the foreground of the previous decoder layer's predicted mask (thresholded at 0.5): attention logits get 0 inside the mask and −∞ outside. Global cross-attention is what made DETR-style models converge slowly; local features are enough to update a query, and self-attention carries context between queries.
2. **Multi-scale high-resolution features.** The pixel decoder produces 1/32, 1/16, 1/8 and 1/4 maps. Decoder layers consume them round-robin, so a layer that needs fine detail pays for 1/8 or 1/4 only there, not at every layer.
3. **Cheaper training.** Learnable query features, self-attention before cross-attention, no dropout, and the mask loss computed on `K = 12544` sampled points (112 × 112) instead of the full mask. That cuts training memory 3×, from 18 GB to 6 GB per image.

The loss is `λcls · CE + λce · BCE + λdice · Dice`, with `λce = λdice = 5`, `λcls = 2` for matched predictions and 0.1 for "no object".

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Mask2Former flow. An image goes through a backbone and pixel decoder, which produces one-eighth to one-thirty-second features fed round-robin to a masked-attention Transformer decoder. One hundred queries produce N mask logits and N class logits. Hungarian matching assigns them to ground truth, and the loss is cross-entropy plus five times BCE plus five times Dice. The same output is read as semantic, instance or panoptic. With a ResNet-50 it trains in 50 epochs versus 400 for Mask R-CNN.">
<defs><marker id="r279d5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="15" y="40" width="55" height="36" rx="5"/>
<text class="s" x="42" y="63" text-anchor="middle">image</text>
<rect class="bx" x="90" y="40" width="75" height="36" rx="5"/>
<text class="s" x="127" y="63" text-anchor="middle">backbone</text>
<rect class="bxa" x="185" y="40" width="100" height="36" rx="5"/>
<text class="s" x="235" y="63" text-anchor="middle">pixel decoder</text>
<rect class="bxo" x="305" y="40" width="145" height="36" rx="5"/>
<text class="s" x="377" y="63" text-anchor="middle">masked-attn decoder</text>
<path class="ln" d="M70,58 H90" marker-end="url(#r279d5a)"/>
<path class="ln" d="M165,58 H185" marker-end="url(#r279d5a)"/>
<path class="ln" d="M285,58 H305" marker-end="url(#r279d5a)"/>
<rect class="bx" x="185" y="95" width="100" height="20" rx="3"/>
<text class="s" x="235" y="109" text-anchor="middle">1/32 → 1/4</text>
<rect class="bx" x="305" y="95" width="145" height="20" rx="3"/>
<text class="s" x="377" y="109" text-anchor="middle">100 queries</text>
<path class="ln dash" d="M285,105 H298 V76 H320" marker-end="url(#r279d5a)"/>
<path class="ln" d="M377,95 V76" marker-end="url(#r279d5a)"/>
<text class="s m" x="185" y="132">round-robin into decoder layers</text>
<rect class="bx" x="305" y="145" width="145" height="34" rx="5"/>
<text class="s" x="377" y="167" text-anchor="middle">N masks + N classes</text>
<rect class="bx" x="185" y="205" width="140" height="34" rx="5"/>
<text class="s" x="255" y="227" text-anchor="middle">Hungarian matching</text>
<rect class="bx" x="340" y="205" width="125" height="34" rx="5"/>
<text class="s" x="402" y="220" text-anchor="middle">CE + 5·BCE</text>
<text class="s" x="402" y="234" text-anchor="middle">+ 5·Dice</text>
<path class="ln" d="M377,179 V205" marker-end="url(#r279d5a)"/>
<path class="ln" d="M325,222 H340" marker-end="url(#r279d5a)"/>
<rect class="bx" x="15" y="275" width="140" height="40" rx="5"/>
<text class="s" x="85" y="292" text-anchor="middle">semantic</text>
<text class="s mono ok" x="85" y="308" text-anchor="middle">57.7 mIoU</text>
<rect class="bx" x="165" y="275" width="140" height="40" rx="5"/>
<text class="s" x="235" y="292" text-anchor="middle">instance</text>
<text class="s mono ok" x="235" y="308" text-anchor="middle">50.1 AP</text>
<rect class="bx" x="315" y="275" width="140" height="40" rx="5"/>
<text class="s" x="385" y="292" text-anchor="middle">panoptic</text>
<text class="s mono ok" x="385" y="308" text-anchor="middle">57.8 PQ</text>
<path class="ln" d="M402,239 V260 H85 V275" marker-end="url(#r279d5a)"/>
<path class="ln" d="M235,260 V275" marker-end="url(#r279d5a)"/>
<path class="ln" d="M385,260 V275" marker-end="url(#r279d5a)"/>
<text class="s mono ac" x="15" y="340">50 epochs vs 400 for Mask R-CNN = 8× fewer</text>
</svg>
<figcaption>One mask-classification head, three readings: the task changes how masks are merged, not the architecture or the loss.</figcaption>
</figure>

The reported numbers: **57.8 PQ** on COCO panoptic, **50.1 AP** on COCO instance, **57.7 mIoU** on ADE20K semantic (Swin-L backbones; Cheng et al., 2022, abstract and Tables 1–3). Efficiency is the other half of the story:

- With ResNet-50, panoptic **51.9 PQ in 50 epochs**, against MaskFormer's 46.5 PQ in 300 epochs: 6× fewer epochs for +5.4 PQ.
- With ResNet-50, instance **43.7 AP in 50 epochs**, against a strongly trained Mask R-CNN at **42.5 AP in 400 epochs**: 8× fewer epochs, better AP (Table 2).
- Removing masked attention costs 5.9 AP, 4.8 PQ and 1.7 mIoU in ablation, the largest single drop.

A caution on the headline numbers: they come from different backbones and per-task training runs. "Universal" describes the architecture and loss, not one checkpoint. Mask2Former is still trained separately for each task/dataset.

### 4.3 OneFormer (2023): train once

OneFormer adds a task token and trains one model jointly on semantic, instance and panoptic annotations. A single checkpoint then beats per-task Mask2Former models on ADE20K, Cityscapes and COCO, despite the latter using three times the training resources (Jain et al., 2023). That is the endpoint of "universal": not just one architecture, but one set of weights.

### 4.4 What universal does and does not mean

- The same architecture and loss produce all three tasks; post-processing decides how masks are merged (semantic merges everything by class, instance keeps things only, panoptic merges stuff and keeps things separate).
- It does not mean the same metric: mIoU, AP and PQ measure different things, so compare within a column, never across.
- It does not mean solved: Mask2Former still lags on small objects (`AP_S`), the query count caps how many segments can be output, and training is heavy.

## The through-line

Four moves, each removing one constraint:

1. **FCN (2015):** remove the fully connected classifier. The net becomes a function on a grid, so arbitrary input size and whole-image dense loss come for free.
2. **U-Net (2015):** add symmetric skip concatenations. The decoder gets fine appearance back, so the net localizes precisely and learns from very few labels.
3. **DeepLab (2015–2018):** replace downsampling with dilation. Context grows without losing resolution; ASPP adds multiple scales; v3+ adds a decoder and separable convolution.
4. **Mask2Former (2022):** replace per-pixel labels with a set of masks. One architecture and loss cover semantic, instance and panoptic; the task becomes interpretation, not architecture.

What stayed constant: a backbone that builds a feature pyramid, a decoder that restores resolution, per-pixel embeddings, and a task loss. The lineage is not a replacement chain. FCN, U-Net and DeepLab still win when data or compute are small (U-Net in medical imaging, DeepLab in driving scenes); universal models win when the task varies and data is large.

## Recall

1. What does FCN change about a classification network, and why does that allow whole-image training?
2. Why does U-Net concatenate the skip instead of adding it?
3. What does atrous convolution do to the receptive field without adding parameters, and what does it cost?
4. How does ASPP differ from a single atrous convolution?
5. What makes Mask2Former "universal", and what does it still train separately?
6. Mask2Former trains 8× fewer epochs than which baseline, and what are the two numbers?

<details><summary>Answers</summary>

1. It replaces fully connected layers with convolutions (and adds a 1×1 class head plus learned upsampling). The network then maps an arbitrary-size image to a same-size score map, and the per-pixel loss is a sum over positions, so whole-image SGD equals SGD over all receptive fields (Long et al., 2015, §3).
2. Concatenation passes the actual high-resolution features to the decoder, which learns how to combine them with context; addition would force a fixed combination. It is also the reason the decoder can localize precisely with few training images (Ronneberger et al., 2015, §2).
3. Inserting `r − 1` zeros between kernel taps makes a 3×3 kernel cover `2r + 1` pixels (5×5 at r=2, 13×13 at r=6) with the same 9 weights. The cost is memory and compute for keeping high-resolution feature maps alive, not extra parameters (Chen et al., 2016, §2).
4. ASPP runs several atrous convolutions at different rates (plus a 1×1 and, in v3, an image-pooling branch) in parallel and concatenates their outputs, so objects and context at several scales are captured at once; a single atrous convolution has one scale (Chen et al., 2018, §3.1).
5. It predicts a set of `N` binary masks with `N` class labels, using mask classification instead of per-pixel softmax; the same architecture and loss handle semantic, instance and panoptic by how masks are interpreted. Mask2Former still trains a separate model per task and dataset; OneFormer is the train-once version (Cheng et al., 2022; Jain et al., 2023).
6. Against a Mask R-CNN baseline trained for 400 epochs (42.5 AP), Mask2Former reaches 43.7 AP in 50 epochs with ResNet-50: 8× fewer epochs (Cheng et al., 2022, Table 2).

</details>

## Sources

- Long, Shelhamer, Darrell. *Fully Convolutional Networks for Semantic Segmentation*. CVPR 2015. https://arxiv.org/abs/1411.4038
- Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. https://arxiv.org/abs/1505.04597
- Chen, Papandreou, Kokkinos, Murphy, Yuille. *Semantic Image Segmentation with Deep Convolutional Nets and Fully Connected CRFs*. ICLR 2015. https://arxiv.org/abs/1412.7062
- Chen, Papandreou, Kokkinos, Murphy, Yuille. *DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs*. TPAMI 2018. https://arxiv.org/abs/1606.00915
- Chen, Papandreou, Schroff, Adam. *Rethinking Atrous Convolution for Semantic Image Segmentation*. 2017. https://arxiv.org/abs/1706.05587
- Chen, Zhu, Papandreou, Schroff, Adam. *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation*. ECCV 2018. https://arxiv.org/abs/1802.02611
- Cheng, Schwing, Kirillov. *Per-Pixel Classification is Not All You Need for Semantic Segmentation*. NeurIPS 2021. https://arxiv.org/abs/2107.06278
- Cheng, Misra, Schwing, Kirillov, Girdhar. *Masked-attention Mask Transformer for Universal Image Segmentation*. CVPR 2022. https://arxiv.org/abs/2112.01527
- Jain, Li, Chiu, Hassani, Orlov, Shi. *OneFormer: One Transformer to Rule Universal Image Segmentation*. CVPR 2023. https://arxiv.org/abs/2211.06220
- He, Gkioxari, Dollár, Girshick. *Mask R-CNN*. ICCV 2017. https://arxiv.org/abs/1703.06870
- torchvision segmentation models (FCN, DeepLabV3): https://pytorch.org/vision/stable/models.html
- Hugging Face Transformers, Mask2Former docs: https://huggingface.co/docs/transformers/model_doc/mask2former
