# Architecture Evolution

*LeNet → AlexNet → VGG → GoogLeNet → ResNet → DenseNet → EfficientNet → ConvNeXt*

## Idea
Each famous vision architecture fixed one wall the previous one hit. Know *why* each jump happened, so you can design models instead of memorizing a timeline.

## Picture
```mermaid
flowchart LR
    accTitle: Architecture Evolution
    accDescr: Flowchart: LeNet-5 1998 Conv-Pool-FC template; AlexNet 2012 ReLU, GPU, dropout; VGG 2014 stacked 3×3 kernels; GoogLeNet 2014 Inception, 1×1 bottleneck; ResNet 2015 skip ...
  A["LeNet-5 1998<br/>Conv-Pool-FC template"] --> B["AlexNet 2012<br/>ReLU, GPU, dropout"]
  B --> C["VGG 2014<br/>stacked 3×3 kernels"]
  B --> D["GoogLeNet 2014<br/>Inception, 1×1 bottleneck"]
  C --> E["ResNet 2015<br/>skip connections"]
  D --> E
  E --> F["DenseNet 2017<br/>concat all features"]
  E --> G["MobileNet 2017<br/>depthwise separable"]
  G --> H["EfficientNet 2019<br/>compound scaling"]
  E --> I["ViT 2020<br/>image patches as tokens"]
  I --> J["Swin 2021<br/>shifted windows, hierarchy"]
  J --> K["ConvNeXt 2022<br/>modernized CNN"]
```

**TL;DR:** Vision architecture history = chain reaction. Each breakthrough fixed specific wall from previous generation. LeNet proved convolutions learn visual features. AlexNet proved GPUs let them scale. VGG proved small kernels beat large ones. GoogLeNet proved width can beat depth. ResNet broke depth barrier with skip connections — idea escaped CNNs into Transformers, diffusion models, everything. DenseNet pushed feature reuse harder. EfficientNet showed depth, width, resolution must scale together. ConvNeXt proved CNN not dead — just dressed wrong. Know *why* each jump happened. Then you design architectures, not memorize timeline.

Knew names — LeNet, AlexNet, ResNet — like capital cities. Enough for trivia. Not enough to explain *why* each exists. Motivation behind each jump separates timeline memorization from architecture design.

Story spans 1998 to 2022 — about 25 years. Field went from 60,000-parameter network reading handwritten digits to hundreds-of-millions-parameter systems that understand photos, generate images, and power multimodal AI. Each architecture fixed one frustration previous generation hit.

## The Running Thread: Building a Photo Organizer

Keep things concrete. Imagine building photo organizer that sorts camera-roll pictures into landscapes, pets, food, people. Start in 1998 with system that barely reads handwritten digits. Watch tech evolve until architecture can understand scenes with same kind of machinery that reads text. For each architecture, ask: how does this help photo organizer?

## LeNet-5 (1998) — Where the Template Was Born

Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner built LeNet-5 for one job: read handwritten digits on postal checks. Input tiny — 32×32 grayscale images. Architecture: two convolutional layers with 5×5 kernels, two subsampling layers (average pooling, not max — max pooling not standard yet), then three fully connected layers. About 60,000 parameters.

LeNet-5 novelty: no hand-engineered features. Earlier image systems relied on human-picked edges, corners, and textures, then classifier. LeNet-5 said: learn features end-to-end with backpropagation. Convolutional layers learn local patterns. Pooling layers add tolerance to small shifts and distortions. Fully connected layers make final decision.

Template still familiar: **convolution → pooling → convolution → pooling → flatten → fully connected → output**. Extract features at higher abstraction, shrink spatial dimensions, then classify.

<figure class="dg">
<svg viewBox="0 0 480 318" role="img" aria-label="LeNet-5 shapes from a 32 by 32 grayscale image through two conv and pool pairs to 5 by 5 by 16, then flatten to 400 and fully connected layers of 120, 84 and 10."><title>LeNet-5 shapes from a 32 by 32 grayscale image through two conv and pool pairs to 5 by 5 by 16, then flatten to 400 and fully connected layers of 120, 84 and 10.</title><desc>LeNet-5 shrinks space and adds channels with conv and pool, then flattens and classifies with three dense layers.</desc>
<defs><marker id="b0902am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="180" y="20" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="37" text-anchor="middle">32×32×1</text>
<text class="s" x="20" y="37">input</text>
<rect class="bxa" x="180" y="52" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="69" text-anchor="middle">28×28×6</text>
<text class="s" x="20" y="69">conv 5×5</text>
<rect class="bx" x="180" y="84" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="101" text-anchor="middle">14×14×6</text>
<text class="s" x="20" y="101">avg pool</text>
<rect class="bxa" x="180" y="116" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="133" text-anchor="middle">10×10×16</text>
<text class="s" x="20" y="133">conv 5×5</text>
<rect class="bx" x="180" y="148" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="165" text-anchor="middle">5×5×16</text>
<text class="s" x="20" y="165">avg pool</text>
<rect class="bx" x="180" y="180" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="197" text-anchor="middle">400</text>
<text class="s" x="20" y="197">flatten</text>
<rect class="bxo" x="180" y="212" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="229" text-anchor="middle">120</text>
<text class="s" x="20" y="229">FC</text>
<rect class="bxo" x="180" y="244" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="261" text-anchor="middle">84</text>
<text class="s" x="20" y="261">FC</text>
<rect class="bxo" x="180" y="276" width="120" height="24" rx="4"/>
<text class="mono s" x="240" y="293" text-anchor="middle">10 digits</text>
<text class="s" x="20" y="293">FC</text>
<path class="ln" d="M150,16 V300" marker-end="url(#b0902am)"/>
<path class="ln" d="M312,52 h8 V172 h-8"/>
<text class="s ac" x="328" y="116">features</text>
<path class="ln" d="M312,212 h8 V300 h-8"/>
<text class="s ok" x="328" y="260">classifier</text>
</svg>
<figcaption>LeNet-5 shrinks space and adds channels with conv and pool, then flattens and classifies with three dense layers.</figcaption>
</figure>

For photo organizer, LeNet-5 useless. Built for 32×32 grayscale digits. Give color dog photo, model lost. Hardware missing — even this small network took days to train. Datasets missing — ImageNet still decade away. Training tricks like ReLU, dropout, batch normalization did not exist.

After LeNet-5, CNNs sat mostly unused for fourteen years. Community moved to support vector machines and hand-engineered pipelines. Learning visual features from scratch looked interesting, not practical.

#### LeNet's Lasting Contribution

LeNet-5 gave no useful modern model. Gave *blueprint*. Conv-Pool-FC skeleton lasted almost two decades. Every later architecture answers: "What if this gets deeper, wider, or fundamentally different?" Understand LeNet structure. Understand template everything else edits.

## AlexNet (2012) — The Day Everything Changed

For fourteen years, pattern-recognition community ran harder image competitions. By 2012, ImageNet Large Scale Visual Recognition Challenge (ILSVRC) became benchmark: 1.2 million training images, 1,000 categories — dogs, cars, mushrooms, saxophones, everything. Best systems used SIFT, HOG, SVMs, shallow classifiers. Top-5 error sat near 26%. Progress moved in fractions of percent.

Then Alex Krizhevsky, Ilya Sutskever, and Geoffrey Hinton entered CNN. AlexNet hit 15.3% top-5 error. Not tiny gain. *Ten-percentage-point* jump in one year. Machine learning world pivoted overnight.

Years later, result looked obvious in hindsight. Wasn't. Community had mostly quit on neural networks for vision. Hinton group submitting CNN looked eccentric.

### What Actually Made It Work

AlexNet architecture — five convolutional layers, three fully connected layers, about 60 million parameters — was not elegant. It used oversized 11×11 and 5×5 kernels. Network split across two GTX 580 GPUs with 3GB each, with cross-GPU communication at specific layers. Engineering hack from memory limits, not design insight.

Four ingredients mattered. Timing mattered too.

**ReLU activation** was biggest piece. Earlier networks used sigmoid or tanh. Large inputs made them saturate, gradients collapse toward zero, learning stall. This *vanishing gradient problem* kept deep nets from working. ReLU — `max(0, x)` — stays unsaturated for positive values. Gradient becomes 0 or 1. Training ran about 6× faster than tanh. Without ReLU, gradients in this depth die before early layers.

**GPU training** cut weeks to days. Convolutions parallelize well — each filter application is independent — and GPUs fit that workload exactly. AlexNet showed GPUs were not toy graphics hardware. They were engine deep learning needed.

**Dropout** randomly zeroed neurons during training (probability 0.5 in fully connected layers). New trick then. Kept 60-million-parameter net from memorizing training set. Without dropout, training/test gap became huge.

**Data augmentation** — random crops, horizontal flips, PCA-based color jittering — enlarged effective training set. Routine now. New in 2012. Helped generalization measurably.

For photo organizer, AlexNet is first version that works on real photos. Not elegantly — 11×11 kernels waste compute, 1,000 classes stay coarse — but dogs and cats sort correctly more often than not. Bigger impact: signal. Deep learning for vision was not dead end. Beginning.

#### The Real Legacy

AlexNet legacy was not layer design. It was proof: CNNs + GPUs + large datasets = path toward superhuman performance. Every deep-learning paper, startup, and lab after 2012 traces back here. Architecture became artifact. Idea stayed.

## VGGNet (2014) — The Discipline of Small Kernels

After AlexNet, next question was simple: how do we do better? Oxford's Visual Geometry Group asked simplest version: keep what worked, remove complicated parts, stack small convolutions as deep as possible.

Simonyan and Zisserman insight: use 3×3 everywhere. AlexNet used 11×11 and 5×5 kernels — big filters over big image chunks. VGG replaced them with 3×3 convolutions, smallest kernel that still captures spatial patterns in all directions.

Not downgrade. Two stacked 3×3 convolutions give same **effective receptive field** as one 5×5 convolution. But parameters drop: 2 × (3 × 3) = 18 weights per channel pair, not 25. You save parameters *and* add extra ReLU between layers, making function more expressive. Three 3×3 layers match 7×7 receptive field with bigger savings.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One 5 by 5 kernel has 25 weights; two stacked 3 by 3 kernels with a ReLU between them see the same 5 by 5 area with 18 weights."><title>One 5 by 5 kernel has 25 weights; two stacked 3 by 3 kernels with a ReLU between them see the same 5 by 5 area with 18 weights.</title><desc>Two 3×3 layers see the same 5×5 area as one 5×5 layer, with fewer weights and one more ReLU.</desc>
<defs><marker id="b0902cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one 5×5</text>
<text class="h" x="220" y="22">two 3×3, ReLU between</text>
<rect class="bxw" x="30" y="38" width="20" height="20"/>
<rect class="bxw" x="30" y="58" width="20" height="20"/>
<rect class="bxw" x="30" y="78" width="20" height="20"/>
<rect class="bxw" x="30" y="98" width="20" height="20"/>
<rect class="bxw" x="30" y="118" width="20" height="20"/>
<rect class="bxw" x="50" y="38" width="20" height="20"/>
<rect class="bxw" x="50" y="58" width="20" height="20"/>
<rect class="bxw" x="50" y="78" width="20" height="20"/>
<rect class="bxw" x="50" y="98" width="20" height="20"/>
<rect class="bxw" x="50" y="118" width="20" height="20"/>
<rect class="bxw" x="70" y="38" width="20" height="20"/>
<rect class="bxw" x="70" y="58" width="20" height="20"/>
<rect class="bxw" x="70" y="78" width="20" height="20"/>
<rect class="bxw" x="70" y="98" width="20" height="20"/>
<rect class="bxw" x="70" y="118" width="20" height="20"/>
<rect class="bxw" x="90" y="38" width="20" height="20"/>
<rect class="bxw" x="90" y="58" width="20" height="20"/>
<rect class="bxw" x="90" y="78" width="20" height="20"/>
<rect class="bxw" x="90" y="98" width="20" height="20"/>
<rect class="bxw" x="90" y="118" width="20" height="20"/>
<rect class="bxw" x="110" y="38" width="20" height="20"/>
<rect class="bxw" x="110" y="58" width="20" height="20"/>
<rect class="bxw" x="110" y="78" width="20" height="20"/>
<rect class="bxw" x="110" y="98" width="20" height="20"/>
<rect class="bxw" x="110" y="118" width="20" height="20"/>
<text class="s wa" x="80" y="160" text-anchor="middle">25 weights</text>
<rect class="bxa" x="220" y="58" width="20" height="20"/>
<rect class="bxa" x="370" y="58" width="20" height="20"/>
<rect class="bxa" x="220" y="78" width="20" height="20"/>
<rect class="bxa" x="370" y="78" width="20" height="20"/>
<rect class="bxa" x="220" y="98" width="20" height="20"/>
<rect class="bxa" x="370" y="98" width="20" height="20"/>
<rect class="bxa" x="240" y="58" width="20" height="20"/>
<rect class="bxa" x="390" y="58" width="20" height="20"/>
<rect class="bxa" x="240" y="78" width="20" height="20"/>
<rect class="bxa" x="390" y="78" width="20" height="20"/>
<rect class="bxa" x="240" y="98" width="20" height="20"/>
<rect class="bxa" x="390" y="98" width="20" height="20"/>
<rect class="bxa" x="260" y="58" width="20" height="20"/>
<rect class="bxa" x="410" y="58" width="20" height="20"/>
<rect class="bxa" x="260" y="78" width="20" height="20"/>
<rect class="bxa" x="410" y="78" width="20" height="20"/>
<rect class="bxa" x="260" y="98" width="20" height="20"/>
<rect class="bxa" x="410" y="98" width="20" height="20"/>
<path class="la" d="M286,88 H360" marker-end="url(#b0902cam)"/>
<text class="s ac" x="323" y="80" text-anchor="middle">ReLU</text>
<text class="s" x="250" y="140" text-anchor="middle">9</text>
<text class="s" x="400" y="140" text-anchor="middle">9</text>
<text class="s ok" x="325" y="160" text-anchor="middle">9 + 9 = 18 weights</text>
<text class="mono s" x="20" y="200">view 5×5: 25 weights  vs  2 × 9 = 18</text>
<text class="mono s" x="20" y="222">view 7×7: 49 weights  vs  3 × 9 = 27</text>
<text class="s m" x="20" y="242">(per channel pair)</text>
</svg>
<figcaption>Two 3×3 layers see the same 5×5 area as one 5×5 layer, with fewer weights and one more ReLU.</figcaption>
</figure>

Stairs, not leap. Same distance. More control each step. Less effort per step. VGG small kernels work same way — same view of input through smaller, controlled transformations.

VGG-16 and VGG-19 worked very well on ImageNet. Architecture stayed simple: 3×3 conv with ReLU, double channels at each pooling stage, finish with three fully connected layers. But VGG was huge: 138 million parameters, mostly in final FC layers. Slow to train. Slow to run. Hungry for memory.

For photo organizer, VGG-16 is solid feature extractor — still useful for style transfer and perceptual loss. But phone deployment? No. Lesson: deeper helps, small kernels beat large ones, brute-force depth hits ceiling. Need smarter way to go deep.

## GoogLeNet / Inception (2014) — Going Wide Instead of Deep

Same year VGG went deep and simple, Google went wide and clever. Szegedy's team asked different question: why pick one filter size per layer? Use *all of them*. Let network choose what matters.

**Inception module** runs branches in parallel — 1×1 conv, 3×3 conv, 5×5 conv, 3×3 max pooling — then concatenates outputs along channels. Network sees each location through multiple lenses at once, capturing different scales in one layer.

Problem obvious: parallel 1×1, 3×3, 5×5 convolutions cost a lot. 5×5 conv on 256 input channels explodes compute. Fix: **1×1 convolution as a bottleneck**.

1×1 convolution looks odd — one-pixel kernel cannot capture spatial pattern. It mixes channels. Think linear transformation at each spatial position, creating compressed channel set. Put 1×1 conv before expensive 3×3 and 5×5 ops — cut channels from 256 to 64, for example — and later computation drops 4×. Then 3×3 does spatial work on 64 channels, not 256.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="Inception module: the input goes to four parallel branches, a 1 by 1 conv, a 1 by 1 then 3 by 3 conv, a 1 by 1 then 5 by 5 conv, and a 3 by 3 max pool then 1 by 1 conv, and their outputs are concatenated along channels."><title>Inception module: the input goes to four parallel branches, a 1 by 1 conv, a 1 by 1 then 3 by 3 conv, a 1 by 1 then 5 by 5 conv, and a 3 by 3 max pool then 1 by 1 conv, and their outputs are concatenated along channels.</title><desc>Four branches look at the same input at different scales; 1×1 convs shrink channels before the costly 3×3 and 5×5.</desc>
<defs><marker id="b0902dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="16" width="440" height="30" rx="5"/>
<text class="s" x="240" y="36" text-anchor="middle">previous layer</text>
<path class="ln" d="M72,46 V78" marker-end="url(#b0902dm)"/>
<path class="ln" d="M184,46 V78" marker-end="url(#b0902dm)"/>
<path class="ln" d="M296,46 V78" marker-end="url(#b0902dm)"/>
<path class="ln" d="M408,46 V78" marker-end="url(#b0902dm)"/>
<rect class="bxa" x="22" y="80" width="100" height="30" rx="4"/>
<text class="s" x="72" y="100" text-anchor="middle">1×1 conv</text>
<rect class="bxa" x="134" y="80" width="100" height="30" rx="4"/>
<text class="s" x="184" y="100" text-anchor="middle">1×1 conv</text>
<rect class="bxa" x="246" y="80" width="100" height="30" rx="4"/>
<text class="s" x="296" y="100" text-anchor="middle">1×1 conv</text>
<rect class="bx" x="358" y="80" width="100" height="30" rx="4"/>
<text class="s" x="408" y="100" text-anchor="middle">3×3 max pool</text>
<path class="ln" d="M72,110 V194" marker-end="url(#b0902dm)"/>
<path class="ln" d="M184,110 V134" marker-end="url(#b0902dm)"/>
<rect class="bx" x="134" y="136" width="100" height="30" rx="4"/>
<text class="s" x="184" y="156" text-anchor="middle">3×3 conv</text>
<path class="ln" d="M184,166 V194" marker-end="url(#b0902dm)"/>
<path class="ln" d="M296,110 V134" marker-end="url(#b0902dm)"/>
<rect class="bxw" x="246" y="136" width="100" height="30" rx="4"/>
<text class="s" x="296" y="156" text-anchor="middle">5×5 conv</text>
<path class="ln" d="M296,166 V194" marker-end="url(#b0902dm)"/>
<path class="ln" d="M408,110 V134" marker-end="url(#b0902dm)"/>
<rect class="bxa" x="358" y="136" width="100" height="30" rx="4"/>
<text class="s" x="408" y="156" text-anchor="middle">1×1 conv</text>
<path class="ln" d="M408,166 V194" marker-end="url(#b0902dm)"/>
<rect class="bxo" x="20" y="196" width="440" height="30" rx="5"/>
<text class="s" x="240" y="216" text-anchor="middle">concat along channels</text>
<text class="s ac" x="20" y="250">1×1 first: 256 → 64 channels, about 4× less work</text>
</svg>
<figcaption>Four branches look at the same input at different scales; 1×1 convs shrink channels before the costly 3×3 and 5×5.</figcaption>
</figure>

This bottleneck pattern lives everywhere now. Any 1×1 convolution reducing or expanding channels traces back to GoogLeNet.

GoogLeNet (Inception v1) had only 6.8 million parameters — 20× fewer than VGG — and won ImageNet 2014. It also used auxiliary classifiers in middle layers to help gradients during training, though later work showed they were not essential. Inception v2, v3, and v4 kept refining module design.

For photo organizer, GoogLeNet gives much better accuracy per compute than VGG. But multi-branch design stayed complex and hard to modify. Field still needed simpler path to much greater depth.

## ResNet (2015) — The Most Important Architecture Idea in Deep Learning

Remember one architecture from this chapter? Make it ResNet. Skip connection escaped CNNs and now lives in Transformers, diffusion models, U-Nets, and almost every deep architecture after 2015. Possibly most impactful architecture idea in deep learning.

### The Degradation Problem

By 2015, everyone agreed deeper networks should be stronger. More layers mean more capacity for complex functions. But past about 20 layers, researchers hit something bizarre: **network got worse**.

Not standard overfitting. Overfitting means high training accuracy, low test accuracy. Here, *training accuracy dropped* as layers increased. 56-layer network had higher training error than 20-layer network. More capacity hurt learning itself.

<figure class="dg">
<svg viewBox="0 0 500 236" role="img" aria-label="Sketch of training error over iterations for plain networks: the 56-layer curve stays above the 20-layer curve."><title>Sketch of training error over iterations for plain networks: the 56-layer curve stays above the 20-layer curve.</title><desc>Sketch: with plain stacks, the 56-layer net ends with higher training error than the 20-layer net.</desc>
<defs><marker id="b0902em" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">training error (plain nets)</text>
<path class="ln" d="M60,30 V190 H420" marker-end="url(#b0902em)"/>
<path class="lo" d="M62,50 C120,130 200,160 420,170"/>
<path class="lw" d="M62,44 C120,108 200,134 420,144"/>
<text class="s wa" x="426" y="148">56-layer</text>
<text class="s ok" x="426" y="174">20-layer</text>
<text class="s m" x="420" y="208" text-anchor="end">iterations</text>
<text class="s wa" x="20" y="228">more layers, worse on training data itself</text>
</svg>
<figcaption>Sketch: with plain stacks, the 56-layer net ends with higher training error than the 20-layer net.</figcaption>
</figure>

Strange for good reason. 56-layer network contains 20-layer network as subset. Worst case, extra 36 layers could do nothing — identity mapping — and pass input through unchanged. So 56-layer network should be *at least* as good. Why worse?

Because identity function is hard to learn. Randomly initialized convolution stacks trained with SGD find *some* transformation easier than *no* transformation. Exact pass-through needs optimizer to hit very specific point in parameter space. Like balancing pencil on tip. Possible. Not stable. Extra layers could not learn "do nothing" when that was best answer.

### The Residual Reframing

He's insight changed question. Do not force block to learn desired output H(x) directly. Force it to learn only *difference* between desired output and input: F(x) = H(x) − x. Then block outputs:

```python
output = F(x) + x    # the skip connection
```

That `+ x` is skip connection. Input bypasses layers and gets added to layer output. If best transformation is near identity — common in deep networks — then F(x) only needs to stay near zero. That is easy. Weight decay already pushes weights toward zero. Random initialization starts near zero too.

Back to pencil analogy. Without skip connection, each block balances pencil from scratch. With skip connection, pencil already stands. Block learns small nudges. If best nudge is zero, weights stay near zero. No balancing act.

This reframing changes optimization problem. Each block learns *modifications* to reasonable signal, not full transformation from nothing. If block adds nothing useful, weights go to zero and input passes unchanged. No damage. ResNet-152 trained smoothly and reached state-of-the-art accuracy. Depth barrier broke.

#### Residual Learning ≠ "Adding Connections for Gradient Flow"

Common oversimplification: skip connections "help gradients flow." True, gradient gets direct backward path through addition. But side effect, not main insight. Core shift: learning **residuals** — how to modify input — is easier than learning **full mappings** — how to transform input from scratch. ResNet works because network learns different objective, not merely better signal routing.

### Two Flavors of Residual Block

ResNet uses two block designs, based on depth.

**Basic Block** (ResNet-18 and ResNet-34): two 3×3 convolutions, each followed by batch normalization. Input skips both convolutions and gets added before final ReLU.

**Bottleneck Block** (ResNet-50, 101, 152): 1×1 → 3×3 → 1×1, borrowed from GoogLeNet bottleneck idea. First 1×1 reduces channels, say 256 → 64. 3×3 does spatial work at reduced width. Final 1×1 expands back to 256. Savings huge: full 3×3 on 256 channels needs about 590K parameters. Bottleneck version needs about 70K total. Roughly 8× less.

<figure class="dg">
<svg viewBox="0 0 480 282" role="img" aria-label="Basic block: two 3 by 3 convs with the input added back before the last ReLU. Bottleneck block: 1 by 1 conv 256 to 64, 3 by 3 conv 64 to 64, 1 by 1 conv 64 to 256, with the input added back."><title>Basic block: two 3 by 3 convs with the input added back before the last ReLU. Bottleneck block: 1 by 1 conv 256 to 64, 3 by 3 conv 64 to 64, 1 by 1 conv 64 to 256, with the input added back.</title><desc>Both blocks add the input x back to the branch output F(x); the bottleneck does its 3×3 work on only 64 channels.</desc>
<defs><marker id="b0902fm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0902fam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="120" y="18" text-anchor="middle">basic</text>
<text class="mono" x="120" y="38" text-anchor="middle">x</text>
<path class="ln" d="M120,42 V52" marker-end="url(#b0902fm)"/>
<rect class="bx" x="45" y="54" width="150" height="28" rx="4"/>
<text class="s" x="120" y="72" text-anchor="middle">3×3 conv, BN, ReLU</text>
<path class="ln" d="M120,82 V96" marker-end="url(#b0902fm)"/>
<rect class="bx" x="45" y="98" width="150" height="28" rx="4"/>
<text class="s" x="120" y="116" text-anchor="middle">3×3 conv, BN</text>
<path class="ln" d="M120,126 V187" marker-end="url(#b0902fm)"/>
<circle class="bxo" cx="120" cy="200" r="11"/>
<text x="120" y="205" text-anchor="middle">+</text>
<path class="la" d="M120,46 H32 V200 H107" marker-end="url(#b0902fam)"/>
<path class="ln" d="M120,211 V228" marker-end="url(#b0902fm)"/>
<text class="s" x="120" y="244" text-anchor="middle">ReLU → out</text>
<text class="h" x="350" y="18" text-anchor="middle">bottleneck</text>
<text class="mono" x="350" y="38" text-anchor="middle">x</text>
<path class="ln" d="M350,42 V52" marker-end="url(#b0902fm)"/>
<rect class="bxa" x="275" y="54" width="150" height="28" rx="4"/>
<text class="s" x="350" y="72" text-anchor="middle">1×1 conv 256→64</text>
<path class="ln" d="M350,82 V96" marker-end="url(#b0902fm)"/>
<rect class="bx" x="275" y="98" width="150" height="28" rx="4"/>
<text class="s" x="350" y="116" text-anchor="middle">3×3 conv 64→64</text>
<path class="ln" d="M350,126 V140" marker-end="url(#b0902fm)"/>
<rect class="bxa" x="275" y="142" width="150" height="28" rx="4"/>
<text class="s" x="350" y="160" text-anchor="middle">1×1 conv 64→256</text>
<path class="ln" d="M350,170 V187" marker-end="url(#b0902fm)"/>
<circle class="bxo" cx="350" cy="200" r="11"/>
<text x="350" y="205" text-anchor="middle">+</text>
<path class="la" d="M350,46 H262 V200 H337" marker-end="url(#b0902fam)"/>
<path class="ln" d="M350,211 V228" marker-end="url(#b0902fm)"/>
<text class="s" x="350" y="244" text-anchor="middle">ReLU → out</text>
<text class="s ok" x="136" y="196">F(x)+x</text>
<text class="s ok" x="366" y="196">F(x)+x</text>
<text class="s m" x="20" y="272">bottleneck ≈ 70K weights vs ≈ 590K for a 3×3 on 256</text>
</svg>
<figcaption>Both blocks add the input x back to the branch output F(x); the bottleneck does its 3×3 work on only 64 channels.</figcaption>
</figure>

```python
import torch.nn as nn
class BasicBlock(nn.Module):
    """Two 3×3 convs with a skip connection (ResNet-18/34)."""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.relu   = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity                      # the skip connection
        return self.relu(out)

class BottleneckBlock(nn.Module):
    """1×1 → 3×3 → 1×1 with a skip connection (ResNet-50/101/152)."""
    expansion = 4

    def __init__(self, in_ch, mid_ch, stride=1, downsample=None):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1, bias=False)       # reduce
        self.bn1   = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, 1, bias=False)      # expand
        self.bn3   = nn.BatchNorm2d(out_ch)
        self.relu   = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)
```

Skip connection adds F(x) + x, so both tensors need same shape. When stage changes spatial resolution (stride > 1) or channel count, identity shortcut must change too. ResNet uses **projection shortcut** — 1×1 convolution with right stride and output channels. That is `downsample` in code.

### Pre-Activation: Cleaning Up the Shortcut

Original ResNet (v1) puts batch normalization and ReLU *after* convolution, then adds skip connection before final ReLU. So shortcut path is not pure identity. He et al. later proposed **Pre-Activation ResNet** (v2): BN → ReLU → Conv. Now skip path stays clean identity mapping. Result: better gradient flow and smooth training even at 1,001 layers.

Why order matters: clean identity path lets gradients propagate without nonlinear distortion. In practice, v1-to-v2 gain is modest at normal depths and matters most at extreme depth.

#### Skip Connections Are Everywhere Now

ResNet skip connection left CNN world. U-Net uses skip connections between encoder and decoder for segmentation. Transformers wrap every self-attention and feed-forward sub-layer in residual connections. Diffusion models build noise predictors from residual blocks. Say "residual connection" anywhere — vision, language, audio — and you are using He et al.'s 2015 idea.

## DenseNet (2017) — What If Every Layer Talks to Every Other Layer?

ResNet showed skip connection from input to output matters. DenseNet asked: push idea to limit.

In DenseNet block, **every layer receives feature maps from all earlier layers and sends its own features to all later layers**. In 6-layer block, layer 6 gets concatenated features from layers 1 through 5 plus original input. This is not addition like ResNet. It is concatenation along channels. Every computed feature stays available.

**growth rate** k sets how many new feature maps each layer adds. With k=32, each layer adds 32 channels. In 6-layer block starting with k₀ channels, last layer sees k₀ + 32×5 = k₀ + 160 input channels. k stays small on purpose. Each layer does not need hundreds of new channels when it can reuse everything earlier layers made.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="DenseNet block with growth rate 32: layer 1 gets k0 channels, and each later layer gets 32 more, so layer 6 gets k0 plus 160."><title>DenseNet block with growth rate 32: layer 1 gets k0 channels, and each later layer gets 32 more, so layer 6 gets k0 plus 160.</title><desc>Every layer adds 32 new maps and keeps all old ones by concatenation, so the input to layer 6 is k₀ + 160 channels.</desc>
<text class="h" x="20" y="22">dense block, growth k = 32</text>
<text class="s" x="20" y="53">into layer 1</text>
<rect class="bx" x="120" y="38" width="60" height="20"/>
<text class="s" x="150" y="53" text-anchor="middle">k₀</text>
<text class="mono s" x="390" y="53">k₀</text>
<text class="s" x="20" y="81">into layer 2</text>
<rect class="bx" x="120" y="66" width="60" height="20"/>
<text class="s" x="150" y="81" text-anchor="middle">k₀</text>
<rect class="bxo" x="180" y="66" width="40" height="20"/>
<text class="s" x="200" y="81" text-anchor="middle">L1</text>
<text class="mono s" x="390" y="81">k₀+32</text>
<text class="s" x="20" y="109">into layer 3</text>
<rect class="bx" x="120" y="94" width="60" height="20"/>
<text class="s" x="150" y="109" text-anchor="middle">k₀</text>
<rect class="bxa" x="180" y="94" width="40" height="20"/>
<text class="s" x="200" y="109" text-anchor="middle">L1</text>
<rect class="bxo" x="220" y="94" width="40" height="20"/>
<text class="s" x="240" y="109" text-anchor="middle">L2</text>
<text class="mono s" x="390" y="109">k₀+64</text>
<text class="s" x="20" y="137">into layer 4</text>
<rect class="bx" x="120" y="122" width="60" height="20"/>
<text class="s" x="150" y="137" text-anchor="middle">k₀</text>
<rect class="bxa" x="180" y="122" width="40" height="20"/>
<text class="s" x="200" y="137" text-anchor="middle">L1</text>
<rect class="bxa" x="220" y="122" width="40" height="20"/>
<text class="s" x="240" y="137" text-anchor="middle">L2</text>
<rect class="bxo" x="260" y="122" width="40" height="20"/>
<text class="s" x="280" y="137" text-anchor="middle">L3</text>
<text class="mono s" x="390" y="137">k₀+96</text>
<text class="s" x="20" y="165">into layer 5</text>
<rect class="bx" x="120" y="150" width="60" height="20"/>
<text class="s" x="150" y="165" text-anchor="middle">k₀</text>
<rect class="bxa" x="180" y="150" width="40" height="20"/>
<text class="s" x="200" y="165" text-anchor="middle">L1</text>
<rect class="bxa" x="220" y="150" width="40" height="20"/>
<text class="s" x="240" y="165" text-anchor="middle">L2</text>
<rect class="bxa" x="260" y="150" width="40" height="20"/>
<text class="s" x="280" y="165" text-anchor="middle">L3</text>
<rect class="bxo" x="300" y="150" width="40" height="20"/>
<text class="s" x="320" y="165" text-anchor="middle">L4</text>
<text class="mono s" x="390" y="165">k₀+128</text>
<text class="s" x="20" y="193">into layer 6</text>
<rect class="bx" x="120" y="178" width="60" height="20"/>
<text class="s" x="150" y="193" text-anchor="middle">k₀</text>
<rect class="bxa" x="180" y="178" width="40" height="20"/>
<text class="s" x="200" y="193" text-anchor="middle">L1</text>
<rect class="bxa" x="220" y="178" width="40" height="20"/>
<text class="s" x="240" y="193" text-anchor="middle">L2</text>
<rect class="bxa" x="260" y="178" width="40" height="20"/>
<text class="s" x="280" y="193" text-anchor="middle">L3</text>
<rect class="bxa" x="300" y="178" width="40" height="20"/>
<text class="s" x="320" y="193" text-anchor="middle">L4</text>
<rect class="bxo" x="340" y="178" width="40" height="20"/>
<text class="s" x="360" y="193" text-anchor="middle">L5</text>
<text class="mono s" x="390" y="193">k₀+160</text>
<text class="s m" x="20" y="226">each new layer output is concatenated, never added</text>
</svg>
<figcaption>Every layer adds 32 new maps and keeps all old ones by concatenation, so the input to layer 6 is k₀ + 160 channels.</figcaption>
</figure>

Using stair analogy: ResNet passes next step a message — current state plus adjustment. DenseNet passes message to *every future step*. If step 3 learned something useful, step 6 does not rediscover it. Feature already sits in concatenated input. Extreme feature reuse.

Upsides real: strong gradient flow, because every layer has direct path to loss; strong parameter efficiency, because DenseNet-121 matches ResNet with fewer parameters; rich feature diversity. Downside equally real: memory. All concatenated feature maps stay in GPU memory together. DenseNet training becomes memory-hungry in ways ResNet avoids. Checkpoint-based memory-efficient implementations help, but memory cost stayed big enough to block default-backbone status.

For photo organizer, DenseNet makes sense in low-parameter regime — decent accuracy, tight parameter budget. In practice, ResNet-50 became default because it was simpler and cheaper on memory than DenseNet-121.

## MobileNet (2017) — Deep Learning on Your Phone

Earlier architectures targeted beefy GPUs. MobileNet targeted different pain: run on phone, in real time, on battery.

Key innovation: **depthwise separable convolution**. Math matters because savings are huge. Standard 3×3 convolution with 256 input and 256 output channels needs about 590,000 multiplications per spatial position. MobileNet splits work in two. First, **depthwise convolution**: one 3×3 filter per input channel, applied independently — 2,304 operations. Then **pointwise convolution**: 1×1 conv mixes channels — 65,536 operations. Total about 68,000, not 590,000. Roughly 8–9× less compute for similar representational power.

MobileNet-v2 pushed further with **inverted residual blocks**: expand channels with 1×1 conv, run depthwise 3×3 at wide dimension, then project back down with another 1×1 conv. "Inverted" means bottleneck sits at input/output and expansion happens in middle — opposite of ResNet bottleneck. These blocks power real-time vision in modern smartphone cameras.

## EfficientNet (2019) — Scaling All Dimensions Together

Before EfficientNet, improving network meant scaling one axis: more layers, more channels, or higher-resolution inputs. People picked whatever felt right. Results often disappointed — double compute, tiny accuracy gain.

Tan and Le insight: depth, width, resolution are not independent. Make network deeper and it can learn more complex hierarchies, but it also needs wider layers to store them and higher-resolution inputs to supply fine spatial detail. Scale depth alone and extra layers get nothing new. Scale resolution alone and model cannot exploit detail. All three must grow together.

### Compound Scaling

They formalized **compound scaling** with one coefficient φ that scales all three dimensions together:

```python
# depth:      d = α^φ       (more layers)
# width:      w = β^φ       (more channels)
# resolution: r = γ^φ       (bigger images)
# constraint: α · β² · γ² ≈ 2  (roughly doubles FLOPS per φ step)

# Values found via grid search on the baseline:
α = 1.2      # depth multiplier
β = 1.1      # width multiplier
γ = 1.15     # resolution multiplier
# EfficientNet-B0 (baseline):  224×224 input, 5.3M params, 77.1% top-1
# EfficientNet-B7 (φ=6):       600×600 input, 66M params, 84.3% top-1
```

Constraint α · β² · γ² ≈ 2 means each φ step roughly doubles compute budget. Width and resolution are squared because both affect two spatial dimensions.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One compound scaling step multiplies cost by 1.2 times 1.1 squared times 1.15 squared, about 2. EfficientNet-B0 at 224 pixels, 5.3M params, 77.1 percent grows at phi 6 to B7 at 600 pixels, 66M params, 84.3 percent."><title>One compound scaling step multiplies cost by 1.2 times 1.1 squared times 1.15 squared, about 2. EfficientNet-B0 at 224 pixels, 5.3M params, 77.1 percent grows at phi 6 to B7 at 600 pixels, 66M params, 84.3 percent.</title><desc>Depth, width and resolution grow together: one φ step costs about 2× compute, and φ = 6 turns B0 into B7.</desc>
<defs><marker id="b0902ham" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="30" width="100" height="44" rx="5"/>
<text class="s" x="70" y="48" text-anchor="middle">depth α</text>
<text class="mono s" x="70" y="66" text-anchor="middle">1.2</text>
<rect class="bxa" x="144" y="30" width="100" height="44" rx="5"/>
<text class="s" x="194" y="48" text-anchor="middle">width β²</text>
<text class="mono s" x="194" y="66" text-anchor="middle">1.21</text>
<rect class="bxa" x="268" y="30" width="100" height="44" rx="5"/>
<text class="s" x="318" y="48" text-anchor="middle">res γ²</text>
<text class="mono s" x="318" y="66" text-anchor="middle">1.32</text>
<text x="132" y="58" text-anchor="middle">×</text>
<text x="256" y="58" text-anchor="middle">×</text>
<text x="380" y="58" text-anchor="middle">=</text>
<rect class="bxo" x="392" y="30" width="68" height="44" rx="5"/>
<text class="mono s" x="426" y="48" text-anchor="middle">≈1.92</text>
<text class="s ok" x="426" y="66" text-anchor="middle">≈ 2</text>
<text class="s m" x="240" y="96" text-anchor="middle">each φ step ≈ doubles FLOPS</text>
<rect class="bxa" x="40" y="130" width="45" height="45"/>
<text class="h" x="62" y="196" text-anchor="middle">B0</text>
<text class="mono s" x="20" y="216">224×224 in</text>
<text class="mono s" x="20" y="234">5.3M params</text>
<text class="mono s" x="20" y="252">77.1% top-1</text>
<path class="la" d="M100,152 H250" marker-end="url(#b0902ham)"/>
<text class="s ac" x="175" y="144" text-anchor="middle">φ = 6</text>
<rect class="bxo" x="258" y="122" width="120" height="120"/>
<text class="h" x="318" y="188" text-anchor="middle">B7</text>
<text class="mono s" x="392" y="150">600×600 in</text>
<text class="mono s" x="392" y="170">66M params</text>
<text class="mono s" x="392" y="190">84.3% top-1</text>
</svg>
<figcaption>Depth, width and resolution grow together: one φ step costs about 2× compute, and φ = 6 turns B0 into B7.</figcaption>
</figure>

### Starting From a Strong Baseline

Compound scaling is not whole story. EfficientNet-B0 — baseline being scaled — came from **neural architecture search** (NAS). It used MobileNet-v2 inverted residual blocks plus squeeze-and-excitation modules for channel attention. Baseline already beat most hand-designed models at similar compute. Compound scaling amplified that edge.

EfficientNet-B7 reached 84.3% top-1 on ImageNet with 8.4× fewer parameters than previous state of art. Message: *how* you scale matters as much as *what* you scale.

For photo organizer, EfficientNet is practical sweet spot. EfficientNet-B0 through B3 give excellent accuracy per compute for transfer learning. Pick variant that fits latency or memory budget. Still one of best default CNN backbones when endless experimentation is not option.

## Vision Transformer — ViT (2020) — What If We Don't Use Convolutions at All?

Then Transformer people arrived.

Vision Transformer paper (Dosovitskiy et al., 2020) asked question that sounded absurd two years earlier: take standard Transformer — same architecture behind BERT and GPT — and apply it directly to images. No convolutions. No pooling. No built-in spatial-locality bias. Whole machine.

### The Core Idea

Take 224×224 image. Split into 16×16 patches. Result: 14 × 14 = 196 patches. Flatten each patch into vector (16 × 16 × 3 = 768 for RGB). Project linearly into **patch embedding**. Add learnable position embedding so model knows source location.

Prepend learnable [CLS] token from BERT. Feed full sequence — 197 tokens, each 768-dimensional — into standard Transformer encoder. Read class from final [CLS] token.

That is whole trick. Image becomes sequence of patch tokens. Transformer processes sequence. Same architecture that translates English to French now classifies photos.

```python
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_ch=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        # A single Conv2d with kernel=stride=patch_size splits + projects in one op
        self.proj = nn.Conv2d(in_ch, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # (B, 3, 224, 224) → (B, 768, 14, 14) → (B, 768, 196) → (B, 196, 768)
        return self.proj(x).flatten(2).transpose(1, 2)

class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_ch=3,
                 embed_dim=768, depth=12, num_heads=12, num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_ch, embed_dim)
        n = (img_size // patch_size) ** 2

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4, activation='gelu',
            batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        tokens = self.patch_embed(x)                        # (B, 196, 768)
        cls = self.cls_token.expand(B, -1, -1)              # (B, 1, 768)
        tokens = torch.cat([cls, tokens], dim=1)            # (B, 197, 768)
        tokens = tokens + self.pos_embed                    # add position info
        tokens = self.norm(self.encoder(tokens))
        return self.head(tokens[:, 0])                      # classify from [CLS]
```

<figure class="dg">
<svg viewBox="0 0 480 304" role="img" aria-label="A 224 by 224 image cut into a 14 by 14 grid of 16 by 16 patches. Shapes: B,3,224,224 to B,768,14,14 to B,196,768, plus CLS to B,197,768, through 12 encoder layers, CLS row B,768, head to B,1000."><title>A 224 by 224 image cut into a 14 by 14 grid of 16 by 16 patches. Shapes: B,3,224,224 to B,768,14,14 to B,196,768, plus CLS to B,197,768, through 12 encoder layers, CLS row B,768, head to B,1000.</title><desc>The image becomes 196 patch tokens plus one [CLS] token; the class is read from the [CLS] row after the encoder.</desc>
<defs><marker id="b0902im" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="140" height="140"/>
<path class="gr" d="M20,30 h140 M20,40 h140 M20,50 h140 M20,60 h140 M20,70 h140 M20,80 h140 M20,90 h140 M20,100 h140 M20,110 h140 M20,120 h140 M20,130 h140 M20,140 h140 M20,150 h140 M20,160 h140 M20,170 h140 M20,30 v140 M30,30 v140 M40,30 v140 M50,30 v140 M60,30 v140 M70,30 v140 M80,30 v140 M90,30 v140 M100,30 v140 M110,30 v140 M120,30 v140 M130,30 v140 M140,30 v140 M150,30 v140 M160,30 v140"/>
<rect class="bxa" x="20" y="30" width="10" height="10"/>
<text class="s" x="90" y="192" text-anchor="middle">14×14 = 196</text>
<text class="s m" x="90" y="210" text-anchor="middle">patches, 16×16 px</text>
<text class="s m" x="90" y="228" text-anchor="middle">16·16·3 = 768</text>
<rect class="bx" x="290" y="14" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="31" text-anchor="middle">(B,3,224,224)</text>
<path class="ln" d="M375,38 V60" marker-end="url(#b0902im)"/>
<text class="s m" x="366" y="54" text-anchor="end">conv 16×16, stride 16</text>
<rect class="bx" x="290" y="62" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="79" text-anchor="middle">(B,768,14,14)</text>
<path class="ln" d="M375,86 V108" marker-end="url(#b0902im)"/>
<text class="s m" x="366" y="102" text-anchor="end">flatten + transpose</text>
<rect class="bx" x="290" y="110" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="127" text-anchor="middle">(B,196,768)</text>
<path class="ln" d="M375,134 V156" marker-end="url(#b0902im)"/>
<text class="s m" x="366" y="150" text-anchor="end">prepend [CLS]</text>
<rect class="bxa" x="290" y="158" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="175" text-anchor="middle">(B,197,768)</text>
<path class="ln" d="M375,182 V204" marker-end="url(#b0902im)"/>
<text class="s m" x="366" y="198" text-anchor="end">+ pos_embed, 12 layers</text>
<rect class="bxa" x="290" y="206" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="223" text-anchor="middle">[CLS] row (B,768)</text>
<path class="ln" d="M375,230 V252" marker-end="url(#b0902im)"/>
<text class="s m" x="366" y="246" text-anchor="end">head: Linear 768→1000</text>
<rect class="bxo" x="290" y="254" width="170" height="24" rx="4"/>
<text class="mono s" x="375" y="271" text-anchor="middle">(B,1000)</text>
</svg>
<figcaption>The image becomes 196 patch tokens plus one [CLS] token; the class is read from the [CLS] row after the encoder.</figcaption>
</figure>

### Why Self-Attention Works for Vision

In CNN, receptive field starts small — layer-1 neuron sees 3×3 region — and grows slowly with depth. Many layers pass before any neuron sees whole image. Self-attention flips this. **Every patch attends to every other patch from layer 1.** Top-left patch can relate to bottom-right patch immediately. Receptive field is global from first layer.

This helps when long-range relationships matter — steering wheel and tires belonging to same car, even far apart in image. CNNs need many layers to move that information. Transformers get it immediately.

Cost is quadratic: self-attention is O(n²) in sequence length. For 196 patches, fine. For dense prediction with thousands of tokens, expensive. That limitation created whole subfield of efficient attention methods.

### The Data Hunger Problem

ViT gets theoretically interesting here. Trained on ImageNet alone (1.2 million images), ViT performed *worse* than ResNet. CNNs bake in assumptions about images — local connectivity processes nearby pixels together, weight sharing across positions gives translation equivariance. These **inductive biases** act like head start. Network does not need to *learn* that nearby pixels relate. Architecture already enforces it.

Transformers have almost none of these priors. Architecture treats patches almost like unordered set; position embeddings add some spatial signal, but learned signal, not structural bias. So network must learn from scratch what CNNs get free. Needs much more data.

ViT only beat CNNs after pre-training on huge datasets: **JFT-300M** or **ImageNet-21k**. With enough data, lack of inductive bias becomes *advantage* — model is not boxed in by locality assumptions and can learn whatever patterns data actually contains.

Facebook's **DeiT** (2021) later showed architecture was not problem. Training recipe was. Heavy augmentation (RandAugment, random erasing), regularization (stochastic depth), and distillation token learning from CNN teacher let ViT match CNNs using only ImageNet. No JFT-300M needed. Transformers need different regularization than CNNs. Once recipe is right, they train well on standard datasets.

### Why ViT Changed the Entire Field

Deep meaning of ViT is not merely "Transformers work for vision." It is that **same architecture now works for vision and language**. Patch embedding enters one side, token embedding enters other, same Transformer handles both. That unification enabled multimodal AI. CLIP, DALL-E, GPT-4V, LLaVA — all depend on vision and language sharing backbone. Maybe most consequential deep-learning shift since ResNet.

For photo organizer, ViT — especially DeiT or pre-trained variant — gives strongest visual features available. If later you want text search like "find photos of dogs on beaches," same Transformer backbone can handle both modalities.

#### ViT Naming Convention

**ViT-B/16** means ViT-Base (12 layers, 768-dim, ~86M params) with 16×16 patches. **ViT-L/14** means ViT-Large with 14×14 patches. Smaller patches mean more tokens, more compute, finer-grained features. Size names run from Tiny (Ti) to Small (S), Base (B), Large (L), Huge (H).

## Swin Transformer (2021) — Bringing Hierarchy Back

ViT keeps all patches at one resolution through every layer. Fine for classification. Awkward for dense prediction — detection and segmentation need multi-scale feature maps, not one-resolution sequence.

Swin Transformer (Liu et al., 2021) introduced **shifted window attention**. Instead of global attention across all patches, each layer attends within local windows, usually 7×7 patches. Windows shift by half window size between layers, so information crosses boundaries without full global attention. Complexity becomes linear in image size, not quadratic.

Architecture also brings back hierarchy CNNs naturally have. **Patch merging** layers, similar to pooling, produce feature maps at 4×, 8×, 16×, and 32× downsampling — exact multi-scale pyramid detection heads like FPN expect. Swin became default Transformer backbone for detection and segmentation, taking role ResNet held for years.

## ConvNeXt (2022) — The CNN Strikes Back

Favorite twist in story: field assumptions broke.

By 2022, narrative seemed settled: Transformers beat CNNs in vision. Attention captured global relationships convolutions missed. Future belonged to ViT and Swin. ConvNeXt (Liu et al., 2022) asked uncomfortable question: *was Transformer success really about attention?*

Authors started from plain ResNet-50 and applied every modern design change popularized by Transformers, while keeping network fully convolutional. They matched Swin stage ratios (3:3:9:3 instead of 3:4:6:3), replaced ResNet stem with 4×4 stride-4 patchify layer, used depthwise separable convolutions, inverted bottleneck design, enlarged kernel to 7×7, swapped ReLU for GELU, replaced BatchNorm with LayerNorm, and removed extra normalization and activation layers.

Each change looked small alone. Together, they turned ResNet into model that matched or beat Swin Transformer at every scale while staying pure CNN. ConvNeXt-T (28M parameters) reached 82.1% top-1 on ImageNet, versus Swin-T's 81.3% at similar size.

Field had credited Transformer gains to self-attention. ConvNeXt showed most gains came from better training and design updates that help convolutions too. "Architecture wars" were partly false dichotomy.

Post-ConvNeXt answer is simple: Transformer or CNN backbone depends more on deployment constraints than on huge capability gap. Principles — residual connections, careful scaling, modern normalization, strong augmentation — transfer across both families.

## The Full Timeline

| **Architecture** | **Year** | **Key Innovation** | **Top-1 ImageNet** | **Params** | **Practical Niche** |
|---|---|---|---|---|---|
| **LeNet-5** | 1998 | Conv-Pool-FC template, end-to-end learning | N/A (MNIST) | 60K | Historical blueprint |
| **AlexNet** | 2012 | ReLU, dropout, GPU training at scale | 63.3% | 60M | Historical — proved deep learning works |
| **VGG-16** | 2014 | Stacked 3×3 convolutions, depth through simplicity | 71.5% | 138M | Feature extraction, perceptual loss, style transfer |
| **GoogLeNet** | 2014 | Inception modules, 1×1 bottleneck convolutions | 69.8% | 6.8M | Parameter-efficient classification |
| **ResNet-50** | 2015 | Skip connections, residual learning | 76.1% | 25.6M | Default CNN backbone, universal building block |
| **DenseNet-121** | 2017 | Dense connectivity, feature concatenation | 74.4% | 8M | Low-parameter regimes |
| **MobileNet-v2** | 2018 | Depthwise separable convs, inverted residuals | 72.0% | 3.4M | Mobile and edge deployment |
| **EfficientNet-B0** | 2019 | Compound scaling (depth + width + resolution) | 77.1% | 5.3M | Best accuracy-per-FLOP CNN |
| **ViT-B/16** | 2020 | Pure Transformer on image patches | 77.9%\* | 86M | Large-data pre-training, multimodal backbone |
| **DeiT-B** | 2021 | Data-efficient ViT training recipe | 81.8% | 86M | ViT without massive pre-training data |
| **Swin-B** | 2021 | Shifted window attention, hierarchical features | 83.5% | 88M | Detection, segmentation backbone |
| **ConvNeXt-B** | 2022 | Modernized CNN matching Transformer accuracy | 83.8% | 89M | CNN simplicity + modern accuracy |

\*ViT-B/16 accuracy shown uses ImageNet-only training. With JFT-300M pre-training, ViT-L/16 reaches 87.8%.

## Recall
1. What were the four ingredients that made AlexNet work?
2. What is the degradation problem, and why is it not ordinary overfitting?
3. How does a residual block change what each block has to learn?
4. How does DenseNet differ from ResNet, and what is its main downside?
5. What does EfficientNet's compound scaling scale, and what does the constraint α · β² · γ² ≈ 2 mean?
6. Why did ViT trained on ImageNet alone lose to ResNet, and how did DeiT fix it?
7. What did ConvNeXt show about the "CNN vs Transformer" debate?

<details><summary>Answers</summary>

1. ReLU activation (no saturation, about 6× faster training than tanh), GPU training, dropout (0.5 in FC layers), and data augmentation (random crops, flips, PCA color jitter).
2. Past about 20 layers, deeper plain networks got *higher training error* (a 56-layer net was worse than a 20-layer net). Overfitting means high training accuracy and low test accuracy; here training accuracy itself dropped, because extra layers could not learn the identity function.
3. The block learns only the residual F(x) = H(x) − x and outputs F(x) + x. If the best change is near identity, F(x) only needs to stay near zero, which is easy.
4. DenseNet concatenates feature maps from all earlier layers (not addition), so every feature stays available and parameters are efficient. The downside is memory: all concatenated maps stay in GPU memory.
5. It scales depth (α^φ), width (β^φ) and resolution (γ^φ) together with one coefficient φ. The constraint means each φ step roughly doubles compute (FLOPS).
6. Transformers lack CNN inductive biases (locality, weight sharing), so they need much more data (JFT-300M, ImageNet-21k). DeiT used heavy augmentation, stochastic depth and a distillation token from a CNN teacher to match CNNs on ImageNet only.
7. A ResNet-50 updated with Transformer-era design choices (patchify stem, 7×7 depthwise kernels, GELU, LayerNorm, inverted bottleneck) matched or beat Swin. Most gains came from training and design updates, not from attention itself.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [056 — The GPU: A Factory Floor, Not an Office](../topics/056-the-gpu-a-factory-floor-not-an-office.html)
