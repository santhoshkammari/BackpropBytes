# CNN lineage (depth → width → shortcuts → efficiency → modernised)

**Idea.** A CNN backbone is the feature extractor that turns pixels into vectors a classifier or detector can use. The famous architectures are not a list of names to memorise: each one is a fix for the wall the previous one hit. Read them in order and the design space opens up: depth, then width, then shortcuts, then efficiency, then the modernised remix.

| Year | Model | The wall it hit | The fix it added |
|---|---|---|---|
| 1998 | LeNet-5 | features were hand-engineered | learn conv features end to end |
| 2012 | AlexNet | training was slow and overfit | ReLU, GPU, dropout, augmentation |
| 2014 | VGGNet | big kernels, ad-hoc layers | stack 3×3 kernels, keep it uniform |
| 2014 | GoogLeNet | one filter size per layer, compute blow-up | parallel branches + 1×1 bottleneck |
| 2015 | ResNet | deeper nets got worse on training error | identity shortcut, learn the residual |
| 2017 | DenseNet | each layer relearned old features | concatenate every earlier feature map |
| 2017 | MobileNet | a phone cannot afford a full conv | depthwise separable convolution |
| 2019 | EfficientNet | scaling one axis at a time gave diminishing returns | compound scaling of depth, width, resolution |
| 2022 | ConvNeXt | Transformers seemed to have taken over | modernise the ResNet recipe |

## LeNet-5 (1998) — where the template was born

Yann LeCun, Léon Bottou, Yoshua Bengio and Patrick Haffner built LeNet-5 to read handwritten digits on postal checks, and the paper is the founding document of applied CNNs ([LeCun et al., 1998](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf)). The input is a 32×32 grayscale image.

The layer sequence is the template every later model edits:

- C1: 6 filters of 5×5 → 6 maps of 28×28.
- S2: subsampling (average pooling with a trainable coefficient and bias) → 6 maps of 14×14.
- C3: 16 filters of 5×5 → 16 maps of 10×10.
- S4: subsampling → 16 maps of 5×5.
- C5: 120 filters of 5×5 → 120 vectors (a convolution that is effectively fully connected).
- F6: 84 units, then 10 output units (originally Euclidean RBF units; softmax became the standard reading).

That is about 60,000 trainable parameters. The activations were scaled tanh, not ReLU, and the pooling was average, not max: max pooling only became standard later. It trained on MNIST and real check digits and reached below 1% error on MNIST.

The important idea is not the layer list. It is that the features are learned by backpropagation instead of being picked by a human. Earlier pipelines extracted edges, corners or textures by hand and then trained a classifier on top. LeNet-5 made the feature extractor and the classifier one end-to-end network. Convolution shares weights across the image, pooling gives tolerance to small shifts, and the fully connected head makes the decision.

The template survived two decades: **convolution → pooling → convolution → pooling → flatten → fully connected → output**. Every later architecture in this lineage answers the same question: what if this part gets deeper, wider, or cheaper?

## AlexNet (2012) — the day everything changed

For fourteen years after LeNet, the pattern-recognition community kept improving hand-engineered pipelines. The benchmark was ImageNet: the ILSVRC 2012 set had 1.2 million training images and 1,000 categories. The best non-neural entries were around 26% top-5 error, and progress was measured in fractions of a percent.

AlexNet (Krizhevsky, Sutskever and Hinton, [NIPS 2012](https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)) reported 15.3% top-5 error, against 26.2% for the second-best entry. Top-5 error means the true class is not among the five highest scores.

The network itself was not elegant: five convolutional layers and three fully connected layers, 60 million parameters, 650,000 neurons, oversized 11×11 and 5×5 kernels. It was split across two GTX 580 GPUs with 3 GB each, with cross-GPU communication at specific layers because no single card had enough memory.

Four ingredients made it work, and timing made them matter:

- **ReLU.** `max(0, x)` does not saturate for positive inputs, so gradients do not collapse as they do with sigmoid or tanh. The paper measured training about six times faster than an equivalent tanh network.
- **GPUs.** Convolution is embarrassingly parallel across spatial positions and filters. Two gaming cards turned weeks into five or six days.
- **Dropout.** Randomly zeroing half of the fully connected units during training stopped a 60-million-parameter net from memorising the training set.
- **Data augmentation.** Random crops, horizontal flips and PCA colour jitter enlarged the effective dataset.

Local response normalisation (LRN) was also used, and later dropped: batch normalisation replaced it. The first layer learned 96 11×11×3 kernels: edge and colour detectors, exactly the kind of feature humans used to design by hand.

The legacy is not the layer design. It is the proof that a CNN plus a GPU plus a large labelled dataset beats every hand-engineered pipeline. After 2012, vision went all-in on learned representations.

## VGGNet (2014) — the discipline of small kernels

AlexNet had big kernels and an irregular layout. Simonyan and Zisserman asked the simplest question: what if we use one filter size everywhere and just go deeper? VGG uses 3×3 convolutions with stride 1 and padding 1, 2×2 max pooling with stride 2, and doubles the channel count after each pooling stage ([VGG, 2014](https://arxiv.org/abs/1409.1556)).

The argument for 3×3 is a parameter-count argument with a receptive-field picture:

- Two 3×3 convs see a 5×5 region. Weights per channel pair: `2 × 3² = 18`, versus `5² = 25` for one 5×5 conv.
- Three 3×3 convs see a 7×7 region: `3 × 9 = 27`, versus `49` for one 7×7 conv.

So you get the same view of the input with fewer weights, and you get an extra ReLU between the layers, which makes the function more expressive. The 3×3 is the smallest kernel that looks in all directions at once.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="A stack of two 3 by 3 convolutions sees the same 5 by 5 area as one 5 by 5 convolution. Two 3 by 3 layers have 18 weights and two ReLUs; one 5 by 5 layer has 25 weights and one ReLU. For a 7 by 7 view: three 3 by 3 layers have 27 weights versus 49.">
<defs><marker id="t264v1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">why small kernels win</text>
<text class="s m" x="42" y="48" text-anchor="middle">one 5×5</text>
<text class="s m" x="160" y="48" text-anchor="middle">two 3×3</text>
<rect class="bxw" x="20" y="58" width="18" height="18"/>
<rect class="bxw" x="38" y="58" width="18" height="18"/>
<rect class="bxw" x="56" y="58" width="18" height="18"/>
<rect class="bxw" x="74" y="58" width="18" height="18"/>
<rect class="bxw" x="92" y="58" width="18" height="18"/>
<rect class="bxw" x="20" y="76" width="18" height="18"/>
<rect class="bxw" x="38" y="76" width="18" height="18"/>
<rect class="bxw" x="56" y="76" width="18" height="18"/>
<rect class="bxw" x="74" y="76" width="18" height="18"/>
<rect class="bxw" x="92" y="76" width="18" height="18"/>
<rect class="bxw" x="20" y="94" width="18" height="18"/>
<rect class="bxw" x="38" y="94" width="18" height="18"/>
<rect class="bxw" x="56" y="94" width="18" height="18"/>
<rect class="bxw" x="74" y="94" width="18" height="18"/>
<rect class="bxw" x="92" y="94" width="18" height="18"/>
<rect class="bxw" x="20" y="112" width="18" height="18"/>
<rect class="bxw" x="38" y="112" width="18" height="18"/>
<rect class="bxw" x="56" y="112" width="18" height="18"/>
<rect class="bxw" x="74" y="112" width="18" height="18"/>
<rect class="bxw" x="92" y="112" width="18" height="18"/>
<rect class="bxw" x="20" y="130" width="18" height="18"/>
<rect class="bxw" x="38" y="130" width="18" height="18"/>
<rect class="bxw" x="56" y="130" width="18" height="18"/>
<rect class="bxw" x="74" y="130" width="18" height="18"/>
<rect class="bxw" x="92" y="130" width="18" height="18"/>
<text class="s wa" x="56" y="166" text-anchor="middle">25 weights</text>
<text class="s wa" x="56" y="184" text-anchor="middle">1 ReLU</text>
<path class="ln" d="M124,100 H146" marker-end="url(#t264v1)"/>
<text class="s m" x="135" y="90" text-anchor="middle">vs</text>
<rect class="bxa" x="160" y="58" width="18" height="18"/>
<rect class="bxa" x="178" y="58" width="18" height="18"/>
<rect class="bxa" x="196" y="58" width="18" height="18"/>
<rect class="bxa" x="160" y="76" width="18" height="18"/>
<rect class="bxa" x="178" y="76" width="18" height="18"/>
<rect class="bxa" x="196" y="76" width="18" height="18"/>
<rect class="bxa" x="160" y="94" width="18" height="18"/>
<rect class="bxa" x="178" y="94" width="18" height="18"/>
<rect class="bxa" x="196" y="94" width="18" height="18"/>
<path class="la" d="M188,112 V130" marker-end="url(#t264v1)"/>
<text class="s ac" x="214" y="126">ReLU</text>
<rect class="bxo" x="160" y="132" width="18" height="18"/>
<rect class="bxo" x="178" y="132" width="18" height="18"/>
<rect class="bxo" x="196" y="132" width="18" height="18"/>
<rect class="bxo" x="160" y="150" width="18" height="18"/>
<rect class="bxo" x="178" y="150" width="18" height="18"/>
<rect class="bxo" x="196" y="150" width="18" height="18"/>
<rect class="bxo" x="160" y="168" width="18" height="18"/>
<rect class="bxo" x="178" y="168" width="18" height="18"/>
<rect class="bxo" x="196" y="168" width="18" height="18"/>
<text class="s ok" x="188" y="206" text-anchor="middle">9 + 9 = 18 weights</text>
<text class="s ok" x="188" y="224" text-anchor="middle">2 ReLUs</text>
<text class="s mono" x="260" y="72">5×5 view:  25  vs  2 × 9 = 18</text>
<text class="s mono" x="260" y="100">7×7 view:  49  vs  3 × 9 = 27</text>
<text class="s m" x="260" y="134">same view, fewer weights,</text>
<text class="s m" x="260" y="152">one more nonlinearity</text>
</svg>
<figcaption>Two stacked 3×3 convolutions cover the same 5×5 area as one 5×5 convolution, with 18 weights instead of 25 and an extra ReLU.</figcaption>
</figure>

VGG-16 is 13 conv layers plus 3 fully connected layers, 138 million parameters; VGG-19 is 144 million. Most of those parameters sit in the first fully connected layer. It is also expensive to run: VGG-16 needs about 15.3 billion multiply-adds and VGG-19 about 19.6 billion, which is why ResNet later bragged about being deeper yet cheaper ([ResNet](https://arxiv.org/abs/1512.03385)).

VGG placed second in ILSVRC 2014 classification (7.32% top-5) and first in localisation. Its real afterlife is transfer learning: the features are so generic that VGG is still used for perceptual loss, style transfer and feature matching. The lesson is double-edged: depth plus small kernels works, but brute-force depth is expensive and hits a ceiling.

## GoogLeNet / Inception (2014) — going wide instead of deep

VGG went deep and simple. Google went wide and clever. The Inception module runs several branches in parallel on the same input and concatenates their outputs along channels ([GoogLeNet, 2014](https://arxiv.org/abs/1409.4842)):

- a 1×1 convolution;
- a 3×3 convolution;
- a 5×5 convolution;
- a 3×3 max pool.

One layer now sees each location through several lenses at once, capturing different scales without choosing a single kernel size. The network decides which scale matters by learning the branch weights.

The naive module is prohibitively expensive. A 5×5 convolution over 256 input channels with even a modest number of output channels multiplies work by 25 × 256. Stack a few modules and compute explodes. This is the wall Inception hit.

## Inception bottleneck optimisation

The fix is the **1×1 convolution as a bottleneck**. A 1×1 conv cannot see spatial structure; it mixes channels at each pixel, i.e. it applies a learned linear map to the channel vector. That is exactly what you need before an expensive spatial convolution: compress 256 channels to 64, run the 5×5 on 64, and the spatial work drops 4× for the same output channels. The 1×1 also gets a ReLU, so it is a real nonlinear layer, not just a reshape.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="One 5 by 5 convolution from 256 channels to 48 channels costs 25 times 256 times 48, which is 307,200 multiply-adds. With a 1 by 1 bottleneck to 64 channels first, the cost is 256 times 64 plus 25 times 64 times 48, which is 16,384 plus 76,800, about 93,184: roughly 3.3 times less.">
<defs><marker id="t264i1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">5×5 conv: 256 in → 48 out</text>
<text class="s" x="20" y="50">naive</text>
<rect class="bx" x="90" y="34" width="80" height="26" rx="4"/>
<text class="s mono" x="130" y="52" text-anchor="middle">256</text>
<path class="ln" d="M170,47 H200" marker-end="url(#t264i1)"/>
<rect class="bxw" x="202" y="34" width="110" height="26" rx="4"/>
<text class="s" x="257" y="52" text-anchor="middle">5×5 conv</text>
<path class="ln" d="M312,47 H342" marker-end="url(#t264i1)"/>
<rect class="bx" x="344" y="34" width="80" height="26" rx="4"/>
<text class="s mono" x="384" y="52" text-anchor="middle">48</text>
<text class="s mono wa" x="90" y="78">25 × 256 × 48 = 307,200</text>
<text class="s" x="20" y="116">with 1×1</text>
<rect class="bx" x="90" y="100" width="80" height="26" rx="4"/>
<text class="s mono" x="130" y="118" text-anchor="middle">256</text>
<path class="ln" d="M170,113 H200" marker-end="url(#t264i1)"/>
<rect class="bxa" x="202" y="100" width="110" height="26" rx="4"/>
<text class="s" x="257" y="118" text-anchor="middle">1×1 conv, 64</text>
<path class="ln" d="M312,113 H342" marker-end="url(#t264i1)"/>
<rect class="bxa" x="344" y="100" width="110" height="26" rx="4"/>
<text class="s" x="399" y="118" text-anchor="middle">5×5 conv, 48</text>
<text class="s mono ok" x="90" y="144">256 × 64 + 25 × 64 × 48</text>
<text class="s mono ok" x="90" y="162">= 16,384 + 76,800 = 93,184</text>
<text class="s m" x="20" y="196">cost, same scale</text>
<rect class="bxw" x="130" y="182" width="300" height="16" rx="3"/>
<text class="s mono wa" x="130" y="178">naive 307k</text>
<rect class="bxo" x="130" y="212" width="91" height="16" rx="3"/>
<text class="s mono ok" x="231" y="226">bottleneck 93k</text>
<text class="s ac" x="130" y="250">≈ 3.3× less work for this branch</text>
</svg>
<figcaption>The 1×1 conv compresses the channels before the 5×5 does its spatial work: 307,200 multiply-adds become 93,184.</figcaption>
</figure>

The bottleneck pattern then becomes universal. The pooling branch gets a 1×1 projection after the pool for the same reason. ResNet's bottleneck block is the same trick in a different order: 1×1 reduce, 3×3, 1×1 expand. MobileNet's pointwise convolution is a 1×1 conv. Any time a model changes channel counts cheaply, it is using the idea GoogLeNet popularised.

GoogLeNet (Inception v1) has 22 layers with parameters, about 6.8 million parameters, and a design budget of 1.5 billion multiply-adds at inference. It won ILSVRC 2014 with 6.67% top-5 error, versus 7.32% for VGG. It also replaced the giant fully connected head with global average pooling, and used two auxiliary classifiers in the middle of the network (at 4a and 4d) with a 0.3 loss weight to push gradients into lower layers; they were discarded at inference. Later work showed the aux heads were not essential.

Inception v2 and v3 factorised convolutions further (5×5 as two 3×3, n×n as 1×n then n×1), and v4 refined the module. The multi-branch design stayed harder to modify than a plain stack, which left room for ResNet.

## ResNet (2015) — the most important architecture idea in deep learning

By 2015 everyone agreed deeper should be better. Past about 20 layers it was not. The surprising part was the failure mode: **training error got worse as depth increased**. A 56-layer plain network had higher training error than a 20-layer one. That is not overfitting, where training error is low and test error is high. The optimisation itself was failing.

The argument for why this is strange: the 56-layer net contains the 20-layer net as a subset. The extra 36 layers could learn the identity and do nothing, so the deeper net should be at least as good. Identity, however, is hard for a randomly initialised stack to represent exactly. A stack of convolutions with nonlinearities finds *some* transformation more easily than *no* transformation.

The fix is the **residual block**. Instead of asking the block to learn the desired output `H(x)` directly, ask it to learn the difference `F(x) = H(x) − x`. The block output is then `F(x) + x`: the input is added back through a shortcut.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a residual block, x flows through two 3 by 3 convolutions with batch norm, and x is added back before the final ReLU. Right: ImageNet top-1 error bars, plain 34 layers at 28.5 percent versus ResNet 34 at 25.0 percent.">
<defs><marker id="t264r1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t264r2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">the residual block</text>
<text class="mono s" x="110" y="46" text-anchor="middle">x</text>
<path class="ln" d="M110,52 V64" marker-end="url(#t264r1)"/>
<rect class="bx" x="35" y="66" width="150" height="28" rx="4"/>
<text class="s" x="110" y="84" text-anchor="middle">3×3 conv, BN, ReLU</text>
<path class="ln" d="M110,94 V108" marker-end="url(#t264r1)"/>
<rect class="bx" x="35" y="110" width="150" height="28" rx="4"/>
<text class="s" x="110" y="128" text-anchor="middle">3×3 conv, BN</text>
<path class="ln" d="M110,138 V162" marker-end="url(#t264r1)"/>
<circle class="bxo" cx="110" cy="176" r="11"/>
<text x="110" y="181" text-anchor="middle">+</text>
<path class="la" d="M110,56 H16 V176 H97" marker-end="url(#t264r2)"/>
<text class="s ac" x="16" y="150">shortcut</text>
<path class="ln" d="M110,187 V204" marker-end="url(#t264r1)"/>
<rect class="bxo" x="35" y="206" width="150" height="28" rx="4"/>
<text class="s" x="110" y="224" text-anchor="middle">ReLU</text>
<text class="s ok" x="110" y="258" text-anchor="middle">F(x) + x</text>
<text class="h" x="300" y="22">ImageNet top-1 error</text>
<rect class="bxw" x="270" y="112" width="60" height="114"/>
<text class="s mono wa" x="300" y="104" text-anchor="middle">28.5</text>
<text class="s" x="300" y="246" text-anchor="middle">plain-34</text>
<rect class="bxo" x="370" y="126" width="60" height="100"/>
<text class="s mono ok" x="400" y="118" text-anchor="middle">25.0</text>
<text class="s" x="400" y="246" text-anchor="middle">ResNet-34</text>
<text class="s m" x="300" y="280" text-anchor="middle">same depth, same FLOPs:</text>
<text class="s m" x="300" y="296" text-anchor="middle">only the shortcut differs</text>
</svg>
<figcaption>The input is added back to the block's output; at the same depth, the residual net cuts ImageNet top-1 error from 28.5% to 25.0%.</figcaption>
</figure>

Why this works is an optimisation argument, not only a gradient-flow argument. If the best thing a block can do is nothing, `F(x)` only has to stay near zero, and weight decay plus small initial weights already push it there. Each block learns a small modification to an already reasonable signal instead of a full transformation from scratch. The gradient path through the addition is a welcome side effect; the main insight is the change of objective.

Common oversimplification: "skip connections help gradients flow." True, but that is not the whole reason ResNet works. Learning residuals is an easier problem than learning full mappings.

Details that matter in practice:

- When the shortcut changes shape (stride 2 or more channels), ResNet uses a **projection shortcut**: a 1×1 convolution with matching stride and channels. When shapes match, the shortcut is parameter-free.
- The **basic block** (ResNet-18/34) is two 3×3 convs. The **bottleneck block** (ResNet-50/101/152) is 1×1 reduce → 3×3 → 1×1 expand, borrowed from Inception. For 256 channels, a full 3×3 costs about 590K weights; the bottleneck version costs about 70K.
- The original ResNet (v1) places BN and ReLU after each conv, so the shortcut is not a pure identity. **Pre-activation ResNet** (v2) moves to BN → ReLU → conv inside the block, leaving the shortcut path clean. It helps most at extreme depth (1,001 layers).

ResNet-34 needs 3.6 billion multiply-adds, ResNet-50 about 3.8 billion, and ResNet-152 about 11.3 billion: deeper, yet still cheaper than VGG-19's 19.6 billion. The 152-layer ensemble reached 3.57% top-5 error and won ILSVRC 2015.

The idea escaped CNNs. U-Nets use shortcuts between encoder and decoder. Transformers wrap every attention and feed-forward sub-layer in a residual connection. Diffusion models use residual blocks. If you remember one architecture from this lineage, make it ResNet.

## DenseNet (2017) — what if every layer talks to every other layer?

ResNet adds earlier features to later ones. DenseNet pushes the idea to the limit: **every layer receives the feature maps of all earlier layers, and sends its own to all later layers** ([DenseNet, 2017](https://arxiv.org/abs/1608.06993)). The combination is concatenation along channels, not addition. Nothing is overwritten; every feature stays in the input of every later layer.

For L layers this gives `L(L+1)/2` direct connections instead of L. The **growth rate** k controls how many new channels each layer adds. With k = 32, layer 6 sees the original k₀ channels plus 32 × 5 = 160 channels from the five earlier layers.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Connection matrix for a dense block: layer 1 reads the input, layer 2 reads the input and layer 1, layer 3 reads input plus layers 1 and 2, layer 4 reads input plus layers 1 to 3. That is 10 paths for 4 layers. Column widths at the right grow k0, k0+32, k0+64, k0+96 with growth rate 32.">
<text class="h" x="20" y="22">dense block: who reads whom</text>
<text class="s m" x="180" y="54" text-anchor="middle">in</text>
<text class="s m" x="220" y="54" text-anchor="middle">L1</text>
<text class="s m" x="260" y="54" text-anchor="middle">L2</text>
<text class="s m" x="300" y="54" text-anchor="middle">L3</text>
<text class="s m" x="340" y="54" text-anchor="middle">L4</text>
<text class="s m" x="112" y="86" text-anchor="end">into L1</text>
<text class="s m" x="112" y="122" text-anchor="end">into L2</text>
<text class="s m" x="112" y="158" text-anchor="end">into L3</text>
<text class="s m" x="112" y="194" text-anchor="end">into L4</text>
<rect class="bx" x="160" y="68" width="40" height="26"/>
<circle class="fo" cx="180" cy="81" r="5"/>
<rect class="bx" x="200" y="68" width="40" height="26"/>
<rect class="bx" x="240" y="68" width="40" height="26"/>
<rect class="bx" x="280" y="68" width="40" height="26"/>
<rect class="bx" x="320" y="68" width="40" height="26"/>
<rect class="bx" x="160" y="104" width="40" height="26"/>
<circle class="fo" cx="180" cy="117" r="5"/>
<rect class="bx" x="200" y="104" width="40" height="26"/>
<circle class="fo" cx="220" cy="117" r="5"/>
<rect class="bx" x="240" y="104" width="40" height="26"/>
<rect class="bx" x="280" y="104" width="40" height="26"/>
<rect class="bx" x="320" y="104" width="40" height="26"/>
<rect class="bx" x="160" y="140" width="40" height="26"/>
<circle class="fo" cx="180" cy="153" r="5"/>
<rect class="bx" x="200" y="140" width="40" height="26"/>
<circle class="fo" cx="220" cy="153" r="5"/>
<rect class="bx" x="240" y="140" width="40" height="26"/>
<circle class="fo" cx="260" cy="153" r="5"/>
<rect class="bx" x="280" y="140" width="40" height="26"/>
<rect class="bx" x="320" y="140" width="40" height="26"/>
<rect class="bx" x="160" y="176" width="40" height="26"/>
<circle class="fo" cx="180" cy="189" r="5"/>
<rect class="bx" x="200" y="176" width="40" height="26"/>
<circle class="fo" cx="220" cy="189" r="5"/>
<rect class="bx" x="240" y="176" width="40" height="26"/>
<circle class="fo" cx="260" cy="189" r="5"/>
<rect class="bx" x="280" y="176" width="40" height="26"/>
<circle class="fo" cx="300" cy="189" r="5"/>
<rect class="bx" x="320" y="176" width="40" height="26"/>
<text class="s mono" x="380" y="86">k₀</text>
<text class="s mono" x="380" y="122">k₀+32</text>
<text class="s mono" x="380" y="158">k₀+64</text>
<text class="s mono" x="380" y="194">k₀+96</text>
<text class="s ok" x="20" y="240">4 layers → 1+2+3+4 = 10 paths</text>
<text class="s m" x="20" y="262">growth rate k = 32: each layer adds 32 channels</text>
</svg>
<figcaption>Each layer reads everything before it; with growth rate 32 the input width grows by 32 channels per layer, and a 4-layer block has 10 direct paths.</figcaption>
</figure>

The benefits are real: strong gradient flow because every layer has a short path to the loss, strong feature reuse because nothing has to be relearned, and strong parameter efficiency. DenseNet-BC needs about one third of ResNet's parameters for comparable accuracy, and a DenseNet-201 with 20M parameters matches a ResNet-101 with more than 40M. DenseNet-121 itself has about 8M parameters.

The cost is memory. All those concatenated feature maps stay alive for the backward pass, so training is memory-hungry in a way ResNet is not. Checkpointing helps but does not remove the cost. That is a big part of why ResNet-50 stayed the default backbone and DenseNet stayed a specialist choice.

## MobileNet (2017) — deep learning on your phone

Every architecture so far targeted a beefy GPU. MobileNet targeted latency, memory and battery ([MobileNet, 2017](https://arxiv.org/abs/1704.04861)).

The core is the **depthwise separable convolution**, which factorises a standard convolution into two cheaper steps:

1. **Depthwise convolution**: one 3×3 filter per input channel, applied independently. It does spatial work but never mixes channels.
2. **Pointwise convolution**: a 1×1 convolution that mixes the channels.

The arithmetic for a 3×3 conv with C_in input and C_out output channels, per spatial position:

- Standard: `9 × C_in × C_out`.
- Separable: `9 × C_in` (depthwise) + `C_in × C_out` (pointwise).

For C_in = C_out = 256: standard is 589,824; separable is 2,304 + 65,536 = 67,840. That is 8.7× fewer multiply-adds for a small accuracy cost.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="A standard 3 by 3 convolution from 256 to 256 channels costs 589,824 multiply-adds. A depthwise 3 by 3 convolution keeps 256 channels for 2,304 multiply-adds, then a 1 by 1 pointwise convolution mixes to 256 output channels for 65,536. Total 67,840, about 8.7 times less.">
<defs><marker id="t264m1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one 3×3 conv, 256 → 256</text>
<rect class="bxw" x="40" y="38" width="180" height="32" rx="4"/>
<text class="s" x="130" y="58" text-anchor="middle">3×3 conv, 256 → 256</text>
<text class="s mono wa" x="240" y="58">9 × 256 × 256 = 589,824</text>
<path class="gr" d="M20,92 H460"/>
<text class="h" x="20" y="118">depthwise separable</text>
<rect class="bxa" x="40" y="132" width="170" height="32" rx="4"/>
<text class="s" x="125" y="152" text-anchor="middle">3×3 depthwise, 256</text>
<path class="ln" d="M210,148 H240" marker-end="url(#t264m1)"/>
<rect class="bxa" x="242" y="132" width="170" height="32" rx="4"/>
<text class="s" x="327" y="152" text-anchor="middle">1×1 pointwise, 256</text>
<text class="s mono ok" x="40" y="186">9 × 256 = 2,304</text>
<text class="s mono ok" x="242" y="186">256 × 256 = 65,536</text>
<text class="s mono ok" x="40" y="210">total 67,840 vs 589,824</text>
<rect class="bxw" x="130" y="226" width="300" height="14" rx="3"/>
<text class="s mono wa" x="20" y="238">standard</text>
<text class="s mono wa" x="434" y="237">590k</text>
<rect class="bxo" x="130" y="252" width="34" height="14" rx="3"/>
<text class="s mono ok" x="20" y="264">separable</text>
<text class="s mono ok" x="174" y="263">68k</text>
<text class="s ac" x="130" y="284">≈ 8.7× fewer multiply-adds</text>
</svg>
<figcaption>A full 3×3 convolution mixes space and channels at once; splitting it into depthwise spatial work plus a 1×1 channel mix cuts the cost about 8.7×.</figcaption>
</figure>

The paper's MobileNet-224 with width multiplier 1.0 has 4.2M parameters and 569M multiply-adds, and reaches 70.6% top-1 on ImageNet. The equivalent full-convolution version has 29.3M parameters and 4.9B multiply-adds for 71.7%: the factorisation gives up about one point of accuracy for roughly 9× less compute and 7× fewer parameters.

Two global knobs scale the model: the **width multiplier** α (thin every layer) and the **resolution multiplier** ρ (smaller input). Cost scales roughly as α²·ρ². MobileNetV2 added **inverted residual blocks** with linear bottlenecks: expand with 1×1, do depthwise at the wide size, project back with 1×1, and skip-connect the thin ends. MobileNetV3 added squeeze-and-excitation and hardware-aware search. This is the family that put real-time vision on phones.

## Modernised: EfficientNet and ConvNeXt

Two later models show where the lineage settled.

**EfficientNet (2019)** asked how to scale. Before it, people scaled depth, or width, or resolution, one at a time, and the gains flattened. Tan and Le argued the three are coupled: deeper layers need more channels to store what they learn, and higher resolution needs both. They introduced compound scaling with one coefficient φ:

```python
# depth      d = α**φ
# width      w = β**φ
# resolution r = γ**φ
# constraint α · β² · γ² ≈ 2   (≈ doubles FLOPS per φ step)
# EfficientNet-B0 finds α = 1.2, β = 1.1, γ = 1.15
```

The B0 baseline was found by neural architecture search and used MobileNetV2-style inverted residuals plus squeeze-and-excitation. B0 has 5.3M parameters and 77.1% top-1; B7 has 66M parameters, 84.3% top-1, and 37B FLOPs, beating GPipe's accuracy with 8.4× fewer parameters.

**ConvNeXt (2022)** asked whether Transformers were really better or just trained better. Starting from ResNet-50 and applying Transformer-era choices one at a time (7×7 depthwise conv, inverted bottleneck, fewer but wider stages, LayerNorm instead of BatchNorm, GELU instead of ReLU, fewer activations and norms), it matched Swin Transformer accuracy at the same FLOPs. ConvNeXt-B reaches 83.8% top-1 on ImageNet-1K, and ImageNet-22K pretraining takes the family to 87.8%.

The modern picture: the CNN and Transformer design spaces converged. A backbone today is a stack of residual blocks with normalisation, a channel-mixing MLP or 1×1 conv, and some local operator (3×3 conv, depthwise conv, or attention) between them. The lineage's four moves are all still in the mix.

## What to take away

- **Depth needs a shortcut.** A plain stack degrades; a residual stack does not. `F(x) + x` is the single most reused idea here.
- **Width needs a bottleneck.** Branches and wider layers are only affordable because a 1×1 conv compresses channels first.
- **Small kernels beat large ones** for the same receptive field: 18 weights versus 25, plus an extra nonlinearity.
- **Efficiency comes from factorising.** Split a convolution into spatial and channel parts (depthwise + pointwise), then scale depth, width and resolution together.
- **Every "new" backbone is a remix.** VGG is LeNet with more of the same block. GoogLeNet is a branching VGG. ResNet is GoogLeNet's bottleneck plus a shortcut. DenseNet is ResNet with concatenation. MobileNet is a factorised ResNet. ConvNeXt is a ResNet trained with Transformer recipes.

## Sources

1. LeCun, Bottou, Bengio, Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE, 1998. <http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf>
2. Krizhevsky, Sutskever, Hinton. *ImageNet Classification with Deep Convolutional Neural Networks.* NIPS 2012. <https://papers.nips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf>
3. Simonyan, Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* <https://arxiv.org/abs/1409.1556>
4. Szegedy et al. *Going Deeper with Convolutions.* <https://arxiv.org/abs/1409.4842>
5. Szegedy et al. *Rethinking the Inception Architecture for Computer Vision.* <https://arxiv.org/abs/1512.00567>
6. He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* <https://arxiv.org/abs/1512.03385>
7. He, Zhang, Ren, Sun. *Identity Mappings in Deep Residual Networks.* <https://arxiv.org/abs/1603.05027>
8. Huang, Liu, van der Maaten, Weinberger. *Densely Connected Convolutional Networks.* <https://arxiv.org/abs/1608.06993>
9. Howard et al. *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* <https://arxiv.org/abs/1704.04861>
10. Sandler et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* <https://arxiv.org/abs/1801.04381>
11. Tan, Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* <https://arxiv.org/abs/1905.11946>
12. Liu et al. *A ConvNet for the 2020s.* <https://arxiv.org/abs/2201.03545>
