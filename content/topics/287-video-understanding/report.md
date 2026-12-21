# 287 — Video understanding

**Part:** 07 Computer Vision > Beyond the Single Image — Motion, Video & 3D > Video understanding
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Most of the visual data in the world is video: phone cameras, security feeds, wildlife traps, surgery, robots, driving. A video is not a bag of images, though. It has a time axis, and that axis carries information no single frame has: what moved, in which direction, in what order, and what happened because of what.

**Video understanding** is the set of tasks that need that axis. The classic one is **action recognition**: given a short clip, name the action ("playing basketball", "frying something"). Around it sit detection and localisation in time (when did it happen), spatio-temporal localisation (who did it and where), captioning, retrieval, and today video question answering with multimodal LLMs.

This note follows the main lineage on action recognition, because that is where the ideas were tested:

1. Frames alone are not enough, and the field needed data that proved it.
2. **3D convolution** treats time as a third spatial axis (C3D).
3. **Inflation** reuses image weights in 3D nets (I3D), and **two-stream** splits appearance from motion.
4. Cheaper factorisations and pathways (R(2+1)D, SlowFast, X3D).
5. **Video transformers** replace convolution with space-time attention (TimeSformer, ViViT, Video Swin, MViT), and masked pre-training makes them data-efficient (VideoMAE).

The single thread: every step is a way to buy temporal reasoning at a price you can afford.

## A video is a tensor with a time axis

A clip is a 4-D block of numbers: `(T, H, W, C)` — frames, height, width, colour channels. A 10-second clip at 30 fps is 300 frames; at 720p that is 300 × 720 × 1280 × 3 numbers, about 830 million values, roughly 3 GB in float32. A model never sees all of it. It sees a sampled clip: a few frames, resized, maybe cropped.

<figure class="dg">
<svg viewBox="0 0 520 260" role="img" aria-label="A film strip of eight frames with four highlighted, arrow to a stack of frames labelled T, H, W, C. Below: a 10 second clip at 30 fps has 300 frames, a 16 frame clip at 112 by 112 has 200704 pixels, exactly four times a 224 by 224 image.">
<defs><marker id="r287a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">A clip is a 4-D tensor: T × H × W × C</text>
<rect class="bx" x="20" y="40" width="28" height="34"/>
<rect class="bxa" x="54" y="40" width="28" height="34"/>
<rect class="bx" x="88" y="40" width="28" height="34"/>
<rect class="bxa" x="122" y="40" width="28" height="34"/>
<rect class="bx" x="156" y="40" width="28" height="34"/>
<rect class="bxa" x="190" y="40" width="28" height="34"/>
<rect class="bx" x="224" y="40" width="28" height="34"/>
<rect class="bxa" x="258" y="40" width="28" height="34"/>
<text class="s m" x="153" y="92" text-anchor="middle">a 10 s clip at 30 fps: 300 frames</text>
<path class="ln" d="M296,57 H328" marker-end="url(#r287a)"/>
<rect class="bx" x="344" y="30" width="62" height="48"/>
<rect class="bx" x="352" y="38" width="62" height="48"/>
<rect class="bxa" x="360" y="46" width="62" height="48"/>
<text class="s mono" x="391" y="76" text-anchor="middle">T</text>
<text class="s m" x="436" y="44">T frames</text>
<text class="s m" x="436" y="62">H × W pixels</text>
<text class="s m" x="436" y="80">C = 3 channels</text>
<text class="s m" x="153" y="116" text-anchor="middle">sampled: 16 frames, stride 4 → covers 64 frames</text>
<text class="h" x="20" y="156">The cost is in T as well as H and W</text>
<text class="s" x="20" y="180">16 frames of 112×112 = 200,704 pixels</text>
<text class="s" x="20" y="198">= exactly 4× a 224×224 image</text>
<text class="s m" x="20" y="226">2D net: time folded into channels, or averaged at the end</text>
<text class="s m" x="20" y="244">3D net / video transformer: time is an axis all the way through</text>
</svg>
<figcaption>Sampling turns a long video into a fixed-size tensor; the time axis is what makes that tensor more expensive than an image of the same spatial size.</figcaption>
</figure>

There are two broad ways to consume the tensor:

- **Sparse frames + aggregation.** Run a 2D image model on K frames, then pool or attend over the K feature vectors (TSN, 2016, is the canonical version: segments across the clip, consensus on their scores).
- **Dense space-time volume.** Keep time as an axis inside the network: 3D convolution, or attention over all space-time tokens.

The first is cheap and inherits image pre-training perfectly, but the temporal model is shallow (only the aggregation sees time). The second learns motion features end-to-end but pays for it.

## Why frames are not enough: temporal reasoning

Take a clip of a hand pushing a cup left to right, and its mirror: the same frames, reversed. A per-frame classifier averaged over the clip gives **exactly the same answer** for both, because it sees the same multiset of frames. Order is invisible to it. That is the definition of order-blind.

Some actions are also nearly indistinguishable in a single frame: "opening" vs "closing" a door, "pouring" vs "filling", "taking something out" vs "putting something in". The object and scene look the same; only the direction of change differs.

**Optical flow** is the classic order-sensitive signal: for each pixel, the displacement to the next frame, `(dx, dy)`. If nothing moves, all vectors are zero; if the deer walks left, the deer's pixels point left; if the camera shakes, everything shifts uniformly. It is exactly the information the frame classifier throws away.

The dataset that made this measurable is **Something-Something** (2017): 174 classes of the form "something is moving something else", filmed so that appearance is deliberately uninformative and only motion decides the label. It is the anti-Kinetics: a model that leans on objects and scenes scores near chance, and a model that understands motion scores well. Modern numbers on Something-Something v2 show the gap between motion-blind and motion-aware models clearly: TimeSformer 59.5%, Video Swin 69.6%, VideoMAE 75.4% top-1.

Temporal reasoning is not only "what moved". It is also counting, ordering, causality ("did the bottle fall because of the bump?"), and long-horizon memory (did the person leave the room?). Short clips test the first; long-video QA tests the rest.

## The first answer: 3D convolution

A 2D convolution slides a `k_h × k_w` window over `(H, W)` and sums over input channels. A **3D convolution** slides a `k_t × k_h × k_w` window over `(T, H, W)`:

```
y[t, i, j, o] = b[o] + Σ_{d, u, v, c}  x[t+d, i+u, j+v, c] · w[o, c, d, u, v]
```

The kernel is a small cube. One output voxel sees a cube of the input, so the next layer already mixes neighbouring frames, and the receptive field in time grows with depth, exactly like it does in space.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Left: a 4 by 4 grid with a highlighted 3 by 3 window, 9 weights on one frame. Right: three offset 4 by 4 planes with a highlighted 3 by 3 window on each, 27 weights across three frames. Parameters and compute multiply by the temporal depth.">
<defs><marker id="r287b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One output value sees a 3-D neighbourhood</text>
<text class="s m" x="20" y="48">2D conv: 3×3 on one frame</text>
<rect class="bx" x="20" y="60" width="24" height="24"/>
<rect class="bx" x="44" y="60" width="24" height="24"/>
<rect class="bx" x="68" y="60" width="24" height="24"/>
<rect class="bx" x="92" y="60" width="24" height="24"/>
<rect class="bx" x="20" y="84" width="24" height="24"/>
<rect class="bxa" x="44" y="84" width="24" height="24"/>
<rect class="bxa" x="68" y="84" width="24" height="24"/>
<rect class="bxa" x="92" y="84" width="24" height="24"/>
<rect class="bx" x="20" y="108" width="24" height="24"/>
<rect class="bxa" x="44" y="108" width="24" height="24"/>
<rect class="bxa" x="68" y="108" width="24" height="24"/>
<rect class="bxa" x="92" y="108" width="24" height="24"/>
<rect class="bx" x="20" y="132" width="24" height="24"/>
<rect class="bxa" x="44" y="132" width="24" height="24"/>
<rect class="bxa" x="68" y="132" width="24" height="24"/>
<rect class="bxa" x="92" y="132" width="24" height="24"/>
<text class="s mono m" x="68" y="178" text-anchor="middle">9 weights</text>
<path class="ln" d="M126,108 H158" marker-end="url(#r287b)"/>
<text class="s m" x="278" y="48">3D conv: 3×3×3 over T frames</text>
<rect class="bx" x="278" y="62" width="96" height="96"/>
<rect class="bx" x="290" y="74" width="96" height="96"/>
<rect class="bx" x="302" y="86" width="96" height="96"/>
<rect class="bxa" x="290" y="74" width="72" height="72"/>
<rect class="bxa" x="302" y="86" width="72" height="72"/>
<rect class="bxa" x="314" y="98" width="72" height="72"/>
<text class="s mono m" x="326" y="206" text-anchor="middle">27 weights</text>
<text class="s wa" x="20" y="228">parameters and FLOPs × k_t versus the 2D version</text>
</svg>
<figcaption>A 3D kernel spans time as well as space, so its weight count and compute grow by the temporal depth, but its output still has a time axis.</figcaption>
</figure>

The price is explicit in the parameter count: `C_out · C_in · k_t · k_h · k_w`. Going from 2D to 3D multiplies weights by `k_t` (3 for a 3×3×3 kernel) and multiply-adds by roughly `k_t` as well, on top of the `T` output positions. Memory for activations also gains a factor `T`. That is why the history of video models is largely a history of making this cheaper.

## C3D: 3D ConvNets by experiment

Tran et al., *Learning Spatiotemporal Features with 3D Convolutional Networks* (arXiv:1412.0767, 2014/15), is the paper that established 3D convolution as a serious video feature learner. It is deliberately simple:

- **8 convolution layers, 5 max-pooling layers, 2 fully connected layers**, all kernels 3×3×3 (except the first, 3×3×3 with stride 1).
- Input clips of **16 frames at 112×112**, trained on Sports-1M (about 1.1M videos).
- The same net is then used as a feature extractor for UCF-101 and other small datasets.

Its findings are the ones still quoted:

- **3×3×3 everywhere is best**; a deeper net beats a shallower one; and 3D convolution beats a 2D net of the same depth, because the 2D net cannot model motion.
- **Kernel temporal depth 3** was the sweet spot in their sweep: depth 1 is just 2D, depth 3 captures short motion, larger depths add cost without accuracy.
- The features transfer: **82.3% on UCF-101 with one net, 85.2% with three nets, 90.4% combined with iDT** (hand-crafted improved dense trajectories).
- It is also **~90× faster at feature extraction**: 313.9 FPS versus 3.5 FPS for iDT.

That last number is the argument for learned features in one line: hand-crafted motion descriptors were accurate but slow and fixed; a 3D CNN was competitive and fast, and could be trained.

The weakness is equally clear: 16 frames is under a second of video, the net is large and trained from scratch on a video dataset, and there was no ImageNet-scale pre-training for video yet. The next two ideas attack exactly that.

## Inflation: I3D

Carreira and Zisserman, *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset* (arXiv:1705.07750, 2017), asked what happens if you take a very good image network and **inflate** it into 3D.

The recipe, for a 2D filter of size `N × N`:

1. Copy it `N` times along the time axis to get `N × N × N`.
2. Divide every weight by `N`.

Why divide? Consider a "boring video": every frame identical. A 3D convolution with the repeated weights sums the same 2D response `N` times; dividing by `N` gives back exactly the 2D response. The inflated network therefore starts as the image network on still frames, and ImageNet weights are a meaningful initialisation instead of a random cube.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="A 3 by 3 2D filter with 9 weights becomes three stacked 3 by 3 planes, 27 weights each equal to one third. A 2 by 2 pooling with stride 2 becomes a 2 by 2 by 2 pooling with stride 1 in time and 2 in space. A repeated still image gives the same response as the 2D network.">
<defs><marker id="r287c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Inflate a 2D network into 3D</text>
<rect class="bx" x="26" y="42" width="26" height="26"/>
<rect class="bx" x="52" y="42" width="26" height="26"/>
<rect class="bx" x="78" y="42" width="26" height="26"/>
<rect class="bx" x="26" y="68" width="26" height="26"/>
<rect class="bx" x="52" y="68" width="26" height="26"/>
<rect class="bx" x="78" y="68" width="26" height="26"/>
<rect class="bx" x="26" y="94" width="26" height="26"/>
<rect class="bx" x="52" y="94" width="26" height="26"/>
<rect class="bx" x="78" y="94" width="26" height="26"/>
<text class="s mono m" x="65" y="140" text-anchor="middle">9 weights</text>
<path class="ln" d="M112,80 H148" marker-end="url(#r287c)"/>
<rect class="bx" x="168" y="30" width="66" height="66"/>
<rect class="bx" x="180" y="42" width="66" height="66"/>
<rect class="bx" x="192" y="54" width="66" height="66"/>
<text class="s mono m" x="213" y="140" text-anchor="middle">27 weights</text>
<text class="s" x="276" y="66">each 3D weight</text>
<text class="s mono ac" x="276" y="86">= w / 3</text>
<text class="s m" x="276" y="106">so a still image</text>
<text class="s m" x="276" y="124">answers as before</text>
<text class="s m" x="20" y="176">Pooling is inflated too:</text>
<text class="s mono" x="20" y="196">maxpool 2×2, stride 2  →  2×2×2, stride 1×2×2</text>
<text class="s m" x="20" y="218">(stride 1 in time keeps temporal resolution)</text>
<text class="s ok" x="20" y="240">ImageNet weights become a valid starting point for video</text>
</svg>
<figcaption>Repeating each 2D filter along time and dividing by the depth keeps the still-image response unchanged, so an image-pretrained network can be inflated into a 3D one.</figcaption>
</figure>

The paper then inflates **both streams** of a two-stream network (RGB and optical flow) and trains on 64-frame snippets, averaging predictions over clips at test time. The result was a jump on the new **Kinetics** dataset and strong transfer:

| Setting | Kinetics top-1 | UCF-101 | HMDB-51 |
|---|---|---|---|
| I3D, RGB only | 71.1 | 95.6 | 74.8 |
| I3D, optical flow only | 63.4 | 96.7 | 75.7 |
| I3D, two-stream fused | 74.2 | 98.0 | 80.9 |

The exact transfer numbers are the point: Kinetics pre-training took UCF-101 to **98.0%** and HMDB-51 to **80.9%**, far above what the small datasets alone could support. I3D is about **25M parameters** and, for years, was the default video backbone.

The lesson of I3D is not "3D is better". It is "**3D plus transfer** is better". The time axis is expensive, so borrow everything you can from images.

## Two-stream: appearance and motion

Simonyan and Zisserman, *Two-Stream Convolutional Networks for Action Recognition in Videos* (arXiv:1406.2199, 2014), is the complementary idea, and it predates I3D by three years.

The observation: a video contains two kinds of information. **Appearance** (objects, scene, pose) is visible in a single frame. **Motion** (what moved where) is only visible across frames. So train two networks:

- **Spatial stream:** a normal image CNN on a single RGB frame.
- **Temporal stream:** the same CNN on a stack of optical-flow fields. 10 consecutive flows, each with `dx` and `dy`, gives 20 input channels.

They are trained separately and fused late: average the softmax scores, or train an SVM on the concatenated scores.

<figure class="dg">
<svg viewBox="0 0 520 300" role="img" aria-label="Top row: an RGB frame goes into a spatial CNN and gives appearance scores. Middle row: two frames go into optical flow, then a temporal CNN, giving motion scores. Both score vectors go into a late fusion step. UCF-101: spatial 73.0, motion 83.7, fused 88.0.">
<defs><marker id="r287d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Two streams: appearance and motion</text>
<rect class="bx" x="20" y="40" width="96" height="38"/>
<text class="s" x="68" y="63" text-anchor="middle">RGB frame</text>
<path class="ln" d="M116,59 H140" marker-end="url(#r287d)"/>
<rect class="bxa" x="144" y="40" width="120" height="38"/>
<text class="s" x="204" y="63" text-anchor="middle">spatial CNN</text>
<path class="ln" d="M264,59 H288" marker-end="url(#r287d)"/>
<rect class="bx" x="292" y="40" width="110" height="38"/>
<text class="s" x="347" y="56" text-anchor="middle">appearance</text>
<text class="s" x="347" y="71" text-anchor="middle">scores</text>
<rect class="bx" x="20" y="120" width="42" height="30"/>
<rect class="bx" x="66" y="120" width="42" height="30"/>
<text class="s m" x="64" y="166" text-anchor="middle">t, t+1</text>
<path class="ln" d="M112,135 H140" marker-end="url(#r287d)"/>
<rect class="bxa" x="144" y="116" width="120" height="38"/>
<text class="s" x="204" y="132" text-anchor="middle">optical flow</text>
<text class="s m" x="204" y="147" text-anchor="middle">(not learned)</text>
<path class="ln" d="M264,135 H288" marker-end="url(#r287d)"/>
<rect class="bxa" x="292" y="116" width="110" height="38"/>
<text class="s" x="347" y="139" text-anchor="middle">temporal CNN</text>
<path class="ln" d="M347,154 V206" marker-end="url(#r287d)"/>
<path class="ln" d="M347,78 V206" marker-end="url(#r287d)" stroke-dasharray="5 4"/>
<rect class="bxo" x="150" y="210" width="230" height="38"/>
<text class="s" x="265" y="234" text-anchor="middle">late fusion: average or SVM</text>
<text class="s m" x="265" y="270" text-anchor="middle">UCF-101: spatial 73.0 · motion 83.7 · fused 88.0</text>
</svg>
<figcaption>Appearance and motion are learned by separate networks and fused at the score level; on UCF-101 the motion stream alone beats the appearance stream, and the fusion beats both.</figcaption>
</figure>

The UCF-101 numbers (2014) are the clearest statement of complementarity: **spatial 73.0%, temporal 83.7%, averaged 86.9%, SVM fusion 88.0%**. Motion alone was stronger than appearance, and together they were stronger than either.

Two practical facts matter:

- **Optical flow is expensive to store.** UCF-101 as raw float flow is about **1.5 TB**; encoding the flow fields as JPEG brought it to about **27 GB**, with little accuracy loss. Flow is `(dx, dy)` per pixel per frame, and it does not compress like natural images unless you treat it as one.
- **Flow is a separate algorithm.** The temporal stream learns from the output of a hand-crafted method (TV-L1), not from pixels. Later work (and I3D's end-to-end inflation) tried to learn motion directly, but two-stream remained competitive for years because flow is such a strong motion prior.

The two-stream idea survives in modern form: SlowFast's two pathways are a learned version of the same split, and video transformers with separate spatial and temporal attention are another.

## Cheaper and better 3D: R(2+1)D, SlowFast, X3D

Once 3D convolution worked, the next years were about efficiency.

**R(2+1)D** (Tran et al., arXiv:1711.11248, 2018) factorises a 3D convolution into a 2D spatial convolution followed by a 1D temporal convolution:

```
k_t × k_h × k_w   →   (1 × k_h × k_w)  then  (k_t × 1 × 1)
```

with a nonlinearity in between. Two gains: the number of parameters and multiply-adds drops relative to a full 3D kernel of the same receptive field, and the extra nonlinearity makes the function easier to optimise. It is the same trick as separating a joint distribution into marginals, applied to a kernel.

**SlowFast** (Feichtenhofer et al., arXiv:1812.03982, 2018) goes back to the two-stream idea but learns both streams end-to-end:

- **Slow pathway:** few frames (every 16th, `τ = 16`), many channels. It sees spatial semantics: objects, scene, pose.
- **Fast pathway:** 8× more frames (`α = 8`), but only 1/8 of the channels (`β = 1/8`). It sees fine motion but does not need to represent appearance richly.
- **Lateral connections** inject fast-pathway features into the slow pathway at several depths, so the slow path gets motion information without processing every frame.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="A strip of 16 frames. The fast pathway samples every second frame and is drawn as a thin bar of many segments. The slow pathway samples every sixteenth frame and is drawn as a thick bar of few segments. Arrows go from fast to slow. Alpha 8, tau 16, beta one eighth, Kinetics-400 top-1 79.8.">
<defs><marker id="r287e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">SlowFast: two frame rates, two capacities</text>
<rect class="bx" x="20" y="38" width="18" height="18"/>
<rect class="bxo" x="40" y="38" width="18" height="18"/>
<rect class="bx" x="60" y="38" width="18" height="18"/>
<rect class="bxo" x="80" y="38" width="18" height="18"/>
<rect class="bx" x="100" y="38" width="18" height="18"/>
<rect class="bxo" x="120" y="38" width="18" height="18"/>
<rect class="bx" x="140" y="38" width="18" height="18"/>
<rect class="bxo" x="160" y="38" width="18" height="18"/>
<rect class="bx" x="180" y="38" width="18" height="18"/>
<rect class="bxo" x="200" y="38" width="18" height="18"/>
<rect class="bx" x="220" y="38" width="18" height="18"/>
<rect class="bxo" x="240" y="38" width="18" height="18"/>
<rect class="bx" x="260" y="38" width="18" height="18"/>
<rect class="bxo" x="280" y="38" width="18" height="18"/>
<rect class="bx" x="300" y="38" width="18" height="18"/>
<rect class="bxo" x="320" y="38" width="18" height="18"/>
<text class="s m" x="20" y="74">fast samples every 2nd frame (green) · slow every 16th</text>
<text class="s" x="20" y="112">Fast pathway · α = 8 · β = 1/8 channels</text>
<rect class="bx" x="20" y="120" width="36" height="18"/>
<rect class="bx" x="58" y="120" width="36" height="18"/>
<rect class="bx" x="96" y="120" width="36" height="18"/>
<rect class="bx" x="134" y="120" width="36" height="18"/>
<rect class="bx" x="172" y="120" width="36" height="18"/>
<rect class="bx" x="210" y="120" width="36" height="18"/>
<rect class="bx" x="248" y="120" width="36" height="18"/>
<rect class="bx" x="286" y="120" width="36" height="18"/>
<path class="lo" d="M38,140 V160" marker-end="url(#r287e)"/>
<path class="lo" d="M114,140 V160" marker-end="url(#r287e)"/>
<path class="lo" d="M190,140 V160" marker-end="url(#r287e)"/>
<path class="lo" d="M266,140 V160" marker-end="url(#r287e)"/>
<text class="s" x="20" y="190">Slow pathway · τ = 16 · full width</text>
<rect class="bxa" x="20" y="198" width="102" height="34"/>
<rect class="bxa" x="126" y="198" width="102" height="34"/>
<rect class="bxa" x="232" y="198" width="102" height="34"/>
<text class="s m" x="20" y="246">lateral connections: fast → slow at several depths</text>
<text class="s mono ac" x="360" y="214">Kinetics-400 top-1 79.8</text>
</svg>
<figcaption>The fast pathway spends its budget on temporal resolution and the slow pathway on spatial semantics, with lateral connections passing motion into the slow path.</figcaption>
</figure>

On Kinetics-400 SlowFast reached **79.8% top-1**, roughly 8 points above I3D. The framing is the useful part: temporal detail and spatial detail have different costs, so give them different budgets.

**X3D** (Feichtenhofer, arXiv:2004.04730, 2020) took the opposite, engineering-first route: start from a tiny 2D image net and expand one axis at a time (space, time, width, depth), then contract, to hit a target compute. It matches or beats much larger models with **4.8× and 5.5× fewer multiply-adds**. The lesson: architecture search over the axes is cheaper than a bigger cube.

## Video transformers

The transformer replaced convolution with attention over a set of tokens. For video, the tokens are space-time patches: split each frame into `N` patches, stack `F` frames, and you have `NF` tokens plus a class token. The question is which tokens attend to which, because full attention over `NF` tokens is quadratic and video makes `NF` large fast.

**TimeSformer** (Bertasius et al., arXiv:2102.05095, 2021), "Is Space-Time Attention All You Need for Video Understanding?", is the cleanest analysis of the choice. It compares:

- **Joint space-time attention:** every token attends to all `NF` tokens. Cost per token: `NF + 1` comparisons.
- **Divided space-time attention:** each token first attends to tokens in its own frame (space), then to the same patch in other frames (time). Cost per token: `N + F + 2`.
- **Sparse variants:** local, axial, etc.

<figure class="dg">
<svg viewBox="0 0 520 250" role="img" aria-label="Twelve tokens arranged as three frames of four patches. Top: joint attention, the query sees all twelve tokens, NF plus 1 equals 13. Bottom: divided attention, the query sees four tokens of its frame plus the same patch in the other two frames, N plus F plus 2 equals 9. For 196 patches and 8 frames that is 206 versus 1569 comparisons.">
<defs><marker id="r287f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Who does one token attend to?</text>
<text class="s m" x="20" y="48">joint: all NF tokens</text>
<rect class="bx" x="20" y="58" width="30" height="30"/>
<rect class="bx" x="56" y="58" width="30" height="30"/>
<rect class="bx" x="92" y="58" width="30" height="30"/>
<rect class="bx" x="128" y="58" width="30" height="30"/>
<rect class="bx" x="176" y="58" width="30" height="30"/>
<rect class="bx" x="212" y="58" width="30" height="30"/>
<rect class="bx" x="248" y="58" width="30" height="30"/>
<rect class="bx" x="284" y="58" width="30" height="30"/>
<rect class="bx" x="332" y="58" width="30" height="30"/>
<rect class="bx" x="368" y="58" width="30" height="30"/>
<rect class="bx" x="404" y="58" width="30" height="30"/>
<rect class="bx" x="440" y="58" width="30" height="30"/>
<path class="ln" d="M20,50 H470" marker-end="url(#r287f)"/>
<path class="ln" d="M20,50 V56"/>
<text class="s mono m" x="20" y="106">NF + 1 = 13</text>
<text class="s m" x="20" y="140">divided: same frame (space), then same patch (time)</text>
<rect class="bx" x="20" y="150" width="30" height="30"/>
<rect class="bx" x="56" y="150" width="30" height="30"/>
<rect class="bx" x="92" y="150" width="30" height="30"/>
<rect class="bx" x="128" y="150" width="30" height="30"/>
<rect class="bxa" x="176" y="150" width="30" height="30"/>
<rect class="bxa" x="212" y="150" width="30" height="30"/>
<rect class="bxa" x="248" y="150" width="30" height="30"/>
<rect class="bxa" x="284" y="150" width="30" height="30"/>
<rect class="bx" x="332" y="150" width="30" height="30"/>
<rect class="bx" x="368" y="150" width="30" height="30"/>
<rect class="bx" x="404" y="150" width="30" height="30"/>
<rect class="bx" x="440" y="150" width="30" height="30"/>
<path class="la" d="M176,142 H314" marker-end="url(#r287f)"/>
<path class="la" d="M227,180 V192 H71 V186" marker-end="url(#r287f)"/>
<path class="la" d="M227,180 V192 H383 V186" marker-end="url(#r287f)"/>
<text class="s mono m" x="20" y="214">N + F + 2 = 9</text>
<text class="s m" x="20" y="238">N = 196 patches, F = 8 frames → 206 vs 1569 comparisons per token</text>
</svg>
<figcaption>Divided attention compares a token only with its own frame and with the same patch in other frames, so the cost per token falls from NF+1 to N+F+2.</figcaption>
</figure>

The arithmetic is the whole argument. With `N = 196` patches (14×14 from a 224×224 frame) and `F = 8` frames:

- joint: `NF + 1 = 196 · 8 + 1 = 1569` comparisons per token;
- divided: `N + F + 2 = 196 + 8 + 2 = 206` comparisons per token.

That is **7.6× fewer** comparisons, and the gap grows linearly with the number of frames and quadratically with resolution. TimeSformer's accuracy confirmed the trade was good: **78.0% on Kinetics-400** (80.7% for the larger-resolution TimeSformer-L), and **59.5% on Something-Something v2** where motion matters most. It was also much cheaper to train than a comparable 3D CNN.

**ViViT** (Arnab et al., arXiv:2103.15691, 2021) generalised the design space. It introduced **tubelet embedding**: instead of embedding each 2D patch, embed a `t × h × w` tube in one linear projection, which is the transformer version of a 3D convolution's receptive field. Then it enumerated four factorisations:

1. **Spatio-temporal attention** (joint, all tokens) — best accuracy, most compute.
2. **Factorised encoder**: a spatial transformer per frame, then a temporal transformer over frame summaries.
3. **Factorised self-attention**: within each block, space attention then time attention.
4. **Factorised dot-product attention**: separate attention heads for space and time, merged afterwards.

All four beat the 3D CNN baselines at lower cost; Model 1 reached **80.0% on Kinetics-400**.

**Video Swin** (Liu et al., arXiv:2106.13230, 2021) brought the hierarchical, shifted-window design of Swin to 3D: attention inside local 3D windows, windows shifted between blocks so information crosses boundaries, and a pyramid that merges tokens as channels grow. It reached **84.9% on Kinetics-400** and **69.6% on Something-Something v2**.

**MViT** (Fan et al., arXiv:2104.11227, 2021) is the multiscale version: pooling attention shrinks the token count as channel width grows, like a CNN's spatial pyramid, which makes long clips affordable.

The transformer's advantage is not magic. It is that the space-time receptive field is a design choice (joint, divided, local, windowed) rather than a consequence of stacking cubes, and the choice can be tuned to the budget.

## Making transformers data-efficient: VideoMAE

Transformers want more data than Kinetics. **VideoMAE** (Tong et al., arXiv:2203.12602, 2022) adapted masked autoencoders to video: mask most of the input, reconstruct it, and the encoder must learn the structure of the data.

The video-specific idea is **tube masking**: the same mask is applied to every frame, so a masked tube hides a patch for its whole duration. If masks were independent per frame, the model could reconstruct a masked patch by copying the same location from a neighbouring frame, which is nearly free in video. Tube masking removes that shortcut and forces the model to use motion and context.

The masking ratio is extreme: **90–95%**, far above the 75% used for images, because video is even more redundant. Results (ViT-B/L, pretrained without extra data):

| Benchmark | VideoMAE top-1 |
|---|---|
| Kinetics-400 | 87.4 |
| Something-Something v2 | 75.4 |
| UCF-101 (transfer) | 91.3 |
| HMDB-51 (transfer) | 62.6 |

The Something-Something result is the interesting one: it is a motion benchmark, and a self-supervised objective that cannot cheat with neighbouring frames learns motion usefully. Masked video modelling is now a standard pre-training step for video transformers, just as MAE is for images.

## Benchmarks: what each number measures

Video numbers are only comparable within a benchmark, and each benchmark measures something different.

| Dataset | Classes | Size | What it tests |
|---|---|---|---|
| **UCF-101** (2012) | 101 | 13,320 videos, 3 splits | Simple actions in the wild; saturated (>98%) |
| **HMDB-51** (2011) | 51 | ~6.8K videos | Small, human actions; saturated-ish (~80%) |
| **Kinetics-400** (2017) | 400 | ~240K train / 20K val 10 s clips | Appearance + motion, real YouTube video; the main benchmark |
| **Something-Something v2** (2017) | 174 | ~169K train / 20K val | Fine motion with uninformative appearance |
| **AVA** (2017) | 80 atomic actions | 430 fifteen-minute clips, 1.58M labels, 211K train / 57K val segments | Spatio-temporal *localisation*, not clip classification |
| **Video-MME** (2024) | 30 subcategories | 900 videos, 254 hours, 2,700 questions | Video QA for multimodal LLMs, short/medium/long |

Two cautions:

- **Kinetics top-1 is not a clean leaderboard.** Models differ in pre-training data (ImageNet, Kinetics, extra data), test views (single crop vs multi-crop), and backbone size. The headline progression I3D 71.1 → SlowFast 79.8 → TimeSformer-L 80.7 → Video Swin 84.9 → VideoMAE 87.4 is real, but the last entries use self-supervised pre-training and heavier test-time views.
- **UCF-101 and HMDB-51 are done.** Above 98%, differences are noise. They survive as transfer probes, not as evidence of progress.

AVA is the one that quietly matters for production: classifying a clip is not the same as finding *when* and *where* an action happens in a long video, which is what a real camera stream needs.

## Beyond action recognition

The same temporal problem reappears in multimodal LLMs. A video QA model must fit many frames into a token budget, decide which frames matter, and reason across time in language. **Video-MME** (Fu et al., arXiv:2405.21075, 2024) is the benchmark built for that: 900 videos, 254 hours, 2,700 questions, grouped by duration (short, medium, long) and by domain, with and without subtitles. It measures a different thing from Kinetics: not "which of 400 actions", but "what happened, when, and why", answered in text.

The architecture lineage still applies: sampling frames, encoding them (now with a vision encoder into an LLM), and attending over the sequence. Long video is the same quadratic problem with a bigger `F`.

## The one fact to keep

A 16-frame 112×112 clip has **200,704 pixels, exactly 4× a 224×224 image** (16 · 112² = 200,704 = 4 · 224²). Video costs more than images because of that time axis, and every idea in this note is a different way of paying for it: 3D kernels pay in FLOPs and parameters, two-stream pays in a second network and precomputed flow, inflation pays almost nothing by borrowing image weights, factorisations split the bill, and attention lets you choose exactly which pairs of tokens you pay for.

## Sources

Primary papers, in the order they appear:

- Tran, Bourdev, Fergus, Torresani, Paluri. *Learning Spatiotemporal Features with 3D Convolutional Networks* (C3D). https://arxiv.org/abs/1412.0767
- Simonyan, Zisserman. *Two-Stream Convolutional Networks for Action Recognition in Videos*. https://arxiv.org/abs/1406.2199
- Kay et al. *The Kinetics Human Action Video Dataset*. https://arxiv.org/abs/1705.06950
- Carreira, Zisserman. *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset* (I3D). https://arxiv.org/abs/1705.07750
- Goyal et al. *The "Something Something" Video Database*. https://arxiv.org/abs/1706.04261
- Gu et al. *AVA: A Video Dataset of Spatio-temporally Localized Atomic Visual Actions*. https://arxiv.org/abs/1705.08421
- Wang et al. *Temporal Segment Networks* (TSN). https://arxiv.org/abs/1608.00859
- Tran et al. *A Closer Look at Spatiotemporal Convolutions for Action Recognition* (R(2+1)D). https://arxiv.org/abs/1711.11248
- Feichtenhofer, Fan, Malik, He. *SlowFast Networks for Video Recognition*. https://arxiv.org/abs/1812.03982
- Feichtenhofer. *X3D: Expanding Architectures for Efficient Video Recognition*. https://arxiv.org/abs/2004.04730
- Bertasius, Wang, Torresani. *Is Space-Time Attention All You Need for Video Understanding?* (TimeSformer). https://arxiv.org/abs/2102.05095
- Arnab et al. *ViViT: A Video Vision Transformer*. https://arxiv.org/abs/2103.15691
- Liu et al. *Video Swin Transformer*. https://arxiv.org/abs/2106.13230
- Fan et al. *Multiscale Vision Transformers* (MViT). https://arxiv.org/abs/2104.11227
- Tong, Song, Wang, Wang. *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*. https://arxiv.org/abs/2203.12602
- Fu et al. *Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis*. https://arxiv.org/abs/2405.21075
