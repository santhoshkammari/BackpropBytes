# 263 — The Full Timeline

**Part:** 07 Computer Vision > Backbones — the Architecture Lineage
**Status:** done
**Method:** read the primary papers, cross-check dates and numbers against the ILSVRC report and the torchvision reference implementations, then draw the relationships.

## Idea

The history of vision backbones is a causal chain, not a list of names. Every famous architecture kept most of the previous skeleton and removed one specific wall: too shallow, too expensive, too hard to optimize, too heavy for a phone, too hungry for labels. Once you see the walls, a new model takes seconds to place: what did it keep, what did it fix, and which older idea did it borrow?

Two consequences follow.

- **Architectures are less original than their names suggest.** The same three or four ideas (channel mixing, residual addition, multi-scale features, cheap spatial filters) keep reappearing in new combinations across the CNN and Transformer families.
- **The numbers are not a leaderboard.** ImageNet results depend on extra data, ensembles, crop size, epochs and augmentation. A 2016 model with a 2024 recipe can beat a 2024 model with a 2016 recipe. Compare within a paper, not across a decade.

## The timeline in one picture

<figure class="dg">
<svg viewBox="0 0 480 356" role="img" aria-label="Timeline from LeNet-5 in 1998 to ConvNeXt-B in 2022, each model labelled with the one idea it added: template, scale, depth, width, skip connections, feature reuse, efficiency, compound scaling, patch tokens, shifted windows and modernization.">
<text class="h" x="20" y="20">Vision backbones, 1998 → 2022</text>
<path class="gr" d="M64,30 V348"/>
<circle class="fa" cx="64" cy="50" r="4"/>
<rect class="bx" x="78" y="34" width="392" height="22" rx="4"/>
<text class="s" x="86" y="49">LeNet-5</text>
<text class="s m" x="205" y="49">conv → pool → fc template</text>
<text class="s m" x="52" y="49" text-anchor="end">1998</text>
<circle class="fa" cx="64" cy="79" r="4"/>
<rect class="bxa" x="78" y="63" width="392" height="22" rx="4"/>
<text class="s" x="86" y="78">AlexNet</text>
<text class="s m" x="205" y="78">ReLU + GPU + dropout</text>
<text class="s m" x="52" y="78" text-anchor="end">2012</text>
<circle class="fa" cx="64" cy="108" r="4"/>
<rect class="bx" x="78" y="92" width="392" height="22" rx="4"/>
<text class="s" x="86" y="107">VGG-16</text>
<text class="s m" x="205" y="107">stack 3×3 kernels</text>
<text class="s m" x="52" y="107" text-anchor="end">2014</text>
<circle class="fa" cx="64" cy="137" r="4"/>
<rect class="bx" x="78" y="121" width="392" height="22" rx="4"/>
<text class="s" x="86" y="136">GoogLeNet</text>
<text class="s m" x="205" y="136">1×1 bottleneck, parallel branches</text>
<text class="s m" x="52" y="136" text-anchor="end">2014</text>
<circle class="fa" cx="64" cy="166" r="4"/>
<rect class="bxo" x="78" y="150" width="392" height="22" rx="4"/>
<text class="s" x="86" y="165">ResNet-50</text>
<text class="s m" x="205" y="165">skip connection</text>
<text class="s m" x="52" y="165" text-anchor="end">2015</text>
<circle class="fa" cx="64" cy="195" r="4"/>
<rect class="bx" x="78" y="179" width="392" height="22" rx="4"/>
<text class="s" x="86" y="194">DenseNet-121</text>
<text class="s m" x="205" y="194">concatenate every earlier feature</text>
<text class="s m" x="52" y="194" text-anchor="end">2017</text>
<circle class="fa" cx="64" cy="224" r="4"/>
<rect class="bx" x="78" y="208" width="392" height="22" rx="4"/>
<text class="s" x="86" y="223">MobileNetV2</text>
<text class="s m" x="205" y="223">depthwise separable, inverted residual</text>
<text class="s m" x="52" y="223" text-anchor="end">2018</text>
<circle class="fa" cx="64" cy="253" r="4"/>
<rect class="bx" x="78" y="237" width="392" height="22" rx="4"/>
<text class="s" x="86" y="252">EfficientNet-B0</text>
<text class="s m" x="205" y="252">compound scaling</text>
<text class="s m" x="52" y="252" text-anchor="end">2019</text>
<circle class="fa" cx="64" cy="282" r="4"/>
<rect class="bxa" x="78" y="266" width="392" height="22" rx="4"/>
<text class="s" x="86" y="281">ViT-B/16</text>
<text class="s m" x="205" y="281">patches as tokens</text>
<text class="s m" x="52" y="281" text-anchor="end">2020</text>
<circle class="fa" cx="64" cy="311" r="4"/>
<rect class="bx" x="78" y="295" width="392" height="22" rx="4"/>
<text class="s" x="86" y="310">Swin-B</text>
<text class="s m" x="205" y="310">shifted windows, hierarchy</text>
<text class="s m" x="52" y="310" text-anchor="end">2021</text>
<circle class="fo" cx="64" cy="340" r="4"/>
<rect class="bxo" x="78" y="324" width="392" height="22" rx="4"/>
<text class="s" x="86" y="339">ConvNeXt-B</text>
<text class="s m" x="205" y="339">modernized CNN</text>
<text class="s m" x="52" y="339" text-anchor="end">2022</text>
</svg>
<figcaption>Each date marks one idea, not one winner: template, then scale, depth, width, residuals, efficiency, attention and modernization.</figcaption>
</figure>

## Before 2012: the template era

The prehistory is a single idea: build a hierarchy of local feature detectors.

- **Hubel and Wiesel (1959/1962)** found simple cells that respond to oriented edges and complex cells that respond to the same pattern over a small region. That is already a two-layer feature hierarchy.
- **Fukushima's Neocognitron (1979/1980)** turned it into a trainable network with alternating S-layers (feature detection) and C-layers (pooling), plus shared weights. It learned without a teacher, layer by layer (Fukushima, *Biological Cybernetics* 36, 1980).
- **LeNet-5 (1998)** kept the S/C skeleton but trained the whole thing end to end with backpropagation: 32×32 input, two 5×5 convolutions, two average-pooling layers, then three fully connected layers, about 60,000 trainable parameters (LeCun, Bottou, Bengio & Haffner, *Proc. IEEE* 86(11), 1998).

LeNet-5 was a real product: it read handwritten digits on cheques. It was not a general vision system. It had no ReLU, no dropout, no batch normalization, no GPU, and ImageNet did not exist. The template was right; the training stack was missing.

## 2012: the scale break

AlexNet is the hinge of the whole story. Its architecture is LeNet's template scaled up: five convolutional layers and three fully connected layers, 60 million parameters, 650,000 neurons. What changed was everything around the layers (Krizhevsky, Sutskever & Hinton, NeurIPS 2012).

- **Data:** ImageNet, about 1.2 million labelled training images across 1,000 classes.
- **Hardware:** two GTX 580 GPUs with 3 GB each, because the model did not fit on one.
- **ReLU:** `max(0, x)` did not saturate for positive inputs, so gradients survived; the paper reports several times faster training than tanh.
- **Dropout:** randomly zeroing half the units in the fully connected layers kept a 60M-parameter model from memorizing.
- **Augmentation:** random crops, horizontal flips and PCA color jitter.

Its ILSVRC-2012 top-5 error was **15.3%** with extra data, against 26.2% for the runner-up (AlexNet paper). The ILSVRC report lists 15.32% with outside data and 16.42% without (Russakovsky et al., *IJCV* 2015). That gap is worth remembering: even AlexNet's headline number depended on the data and the recipe.

## 2014: depth versus width

Two papers in the same year asked opposite questions.

**VGG-16 (Simonyan & Zisserman, arXiv:1409.1556)** asked how deep a plain stack can go if every kernel is 3×3. Two 3×3 convolutions cover the same 5×5 receptive field with 18 weights instead of 25 (per channel pair), and add an extra ReLU in between; three cover 7×7 with 27 instead of 49. The VGG family spans 16–19 weight layers; VGG-16 has **138M parameters**, almost all in the final fully connected layers. It won the ILSVRC 2014 localization track and placed second in classification.

**GoogLeNet / Inception v1 (Szegedy et al., arXiv:1409.4842)** asked why pick one filter size at all. An Inception module runs 1×1, 3×3, 5×5 convolutions and 3×3 max pooling in parallel, then concatenates the outputs along channels. The expensive branches are preceded by **1×1 convolutions** that reduce channels first, so a 5×5 convolution works on 64 channels instead of 256. The 1×1 convolution is the important artifact: it does no spatial work, it mixes channels at each position, which is exactly a per-pixel linear layer.

GoogLeNet has 22 layers and roughly 6.6M parameters in the torchvision implementation (the paper says 12× fewer than AlexNet). It won ILSVRC 2014 classification with **6.66% top-5 error**, versus VGG's 7.32% (Russakovsky et al., 2015).

The fork matters: VGG is the clean, reusable feature extractor; GoogLeNet is the compute-efficient multi-scale machine. Later architectures take from both.

## 2015: residuals

By 2015 the field believed deeper should be better, but plain stacks past ~20 layers got *worse training error*, not just worse test error. The 56-layer plain network had higher training error than the 20-layer one (He et al., arXiv:1512.03385, Figure 1). This is the **degradation problem**: it is not overfitting, because the training loss itself is higher.

The explanation is that the identity mapping is hard to learn. A stack of convolutions with random initialization would rather apply *some* transformation than pass the input through untouched. So extra layers add damage even when they should be able to do nothing.

ResNet changes the objective. Instead of learning `H(x)` directly, a block learns the residual `F(x) = H(x) − x` and outputs `F(x) + x`. If the best thing is to do nothing, `F(x)` only has to be zero, which weight decay and random initialization already favor. The skip connection is the implementation of that reframing, not merely a gradient highway.

- Highway Networks (Srivastava et al., arXiv:1507.06228) had gated skip paths earlier in 2015, but the gates are learned and the path is not a pure identity.
- ResNet v1 used post-activation blocks; **pre-activation ResNet v2** (He et al., arXiv:1603.05027) put BN and ReLU before the convolutions so the shortcut stays a clean identity, and trained 1,001 layers.
- Inception-ResNet (Szegedy et al., arXiv:1602.07261) combined the two 2014–15 threads.
- An ensemble of ResNets (the deepest was 152 layers) won ILSVRC 2015 with **3.57% top-5 error**.

The residual idea escaped vision. U-Net (2015) uses skip paths between encoder and decoder; FPN (2017) adds lateral connections for multi-scale detection; the Transformer (2017) wraps every sublayer in a residual; diffusion U-Nets are residual stacks. This is the single most reused idea on the timeline.

## 2017–2019: efficiency, connectivity, scaling

Once depth was trainable, the next walls were cost and data efficiency.

- **DenseNet (Huang et al., arXiv:1608.06993)** pushes feature reuse to the limit: each layer receives every earlier feature map, concatenated rather than added, so an L-layer block has L(L+1)/2 direct connections. The growth rate k (32 for the ImageNet models) is how many new channels each layer adds. Upside: strong gradient flow and parameter efficiency. Downside: all those concatenated maps live in memory at once.
- **MobileNet (Howard et al., arXiv:1704.04861)** factorizes a standard 3×3 convolution into a depthwise 3×3 (one filter per input channel) followed by a 1×1 pointwise convolution. The paper measures **8–9× less computation** for the same 3×3 at only a small accuracy drop, plus width and resolution multipliers to trade accuracy for latency.
- **MobileNetV2 (Sandler et al., arXiv:1801.04381)** flips the residual block: expand with 1×1, filter with depthwise 3×3 at the wide dimension, project back with 1×1, and put the skip connection between the *thin* ends. That is the **inverted residual with linear bottleneck**.
- **ShuffleNet (Zhang et al., arXiv:1707.01083)** uses pointwise group convolutions plus a channel shuffle to mix groups cheaply; it reports ~13× actual speedup over AlexNet on an ARM core.
- **Xception (Chollet, arXiv:1610.02357)** makes the relationship explicit: an Inception module is an intermediate point between a regular convolution and a depthwise separable one; push the number of branches to the maximum and you get depthwise separable.
- **SENet (Hu et al., arXiv:1709.01507)** adds channel attention: global-average each channel, learn a small gate, rescale. It won ILSVRC 2017 classification with **2.251% top-5 error**.
- **EfficientNet (Tan & Le, arXiv:1905.11946)** asks how to spend a fixed compute budget. Compound scaling multiplies depth by α^φ, width by β^φ and resolution by γ^φ, with α=1.2, β=1.1, γ=1.15 and α·β²·γ²≈2 so each φ step roughly doubles FLOPs. EfficientNet-B0 (found partly by NAS) reaches **77.1% top-1 with 5.3M parameters**; B7 reaches 84.3% with 66M at 600×600.
- **RegNet (Radosavovic et al., arXiv:2003.13678)** shifts the question from one architecture to a design space: sample many nets, fit the population, keep the principles that generalize.

## 2020–2022: attention, hierarchy, convergence

**ViT (Dosovitskiy et al., arXiv:2010.11929)** removes the convolution entirely. Cut a 224×224 image into 16×16 patches (14×14 = 196), flatten each to 768 numbers, project linearly, add position embeddings and a [CLS] token, and feed the 197-token sequence to a standard Transformer encoder. ViT-Base is 12 layers, 768 wide, 86M parameters.

The catch is inductive bias. Convolutions hard-code locality and translation equivariance; a Transformer has to learn them. Trained on ImageNet-1k alone, ViT-B/16 reached **77.91% top-1**, no better than a ResNet. Pretrained on JFT-300M it reached **84.15%** (ViT paper). With enough data, the lack of bias becomes flexibility.

**DeiT (Touvron et al., arXiv:2012.12877)** showed the data was not the whole problem: heavy augmentation (RandAugment, random erasing), regularization (stochastic depth), and a distillation token from a CNN teacher let an 86M Transformer reach **83.1% top-1 single-crop using ImageNet only**. The plain DeiT-B baseline was 81.8%; the distilled model 83.1%. Same architecture, different recipe, a 1.3-point swing.

**Swin Transformer (Liu et al., arXiv:2103.14030)** brings back the CNN prior that ViT threw away: hierarchy. It attends inside local 7×7 windows, shifts the windows by half a window between blocks so information crosses boundaries, and merges 2×2 patches between stages to build a 4×/8×/16×/32× feature pyramid. Attention cost becomes linear in image size, and the multi-scale output plugs straight into detection and segmentation heads. Swin became the default Transformer backbone for dense prediction, the role ResNet had held.

**ConvNeXt (Liu et al., arXiv:2201.03545)** asks the uncomfortable question: was the Transformer's win actually about attention? Starting from ResNet-50, the authors apply Transformer-era choices while staying fully convolutional:

- a 4×4 stride-4 patchify stem instead of a 7×7 stem;
- stage ratio 3:3:9:3 (Swin) instead of 3:4:6:3;
- depthwise 7×7 convolutions instead of 3×3;
- an inverted bottleneck (4× expansion);
- GELU instead of ReLU, LayerNorm instead of BatchNorm;
- fewer normalization and activation layers;
- the DeiT training recipe (300 epochs, AdamW, Mixup, CutMix, RandAugment, random erasing, stochastic depth, label smoothing).

The result: **ConvNeXt-T 82.1% vs Swin-T 81.3%**, and **ConvNeXt-B 83.8% vs Swin-B 83.5%** at 224 px (89M vs 88M parameters). The paper also notes that the recipe alone lifted ResNet-50 from 76.1% to 78.8%. Most of the apparent architecture gap was design and training, not attention.

## Architecture relationships

The inheritance graph is more useful than the chronology.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="Lineage graph. LeNet goes to AlexNet, which branches to VGG and GoogLeNet; both lead to ResNet, which branches to DenseNet, MobileNetV2 and ViT; MobileNetV2 leads to EfficientNet, ViT to Swin, and Swin and ResNet both lead to ConvNeXt.">
<defs><marker id="t263b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="14">arrows = idea inherited, not “only parent”</text>
<rect class="bx" x="55" y="20" width="130" height="26" rx="4"/><text class="s" x="120" y="37" text-anchor="middle">LeNet-5</text>
<rect class="bxa" x="55" y="57" width="130" height="26" rx="4"/><text class="s" x="120" y="74" text-anchor="middle">AlexNet</text>
<rect class="bx" x="10" y="107" width="130" height="26" rx="4"/><text class="s" x="75" y="124" text-anchor="middle">VGG-16</text>
<rect class="bx" x="190" y="107" width="130" height="26" rx="4"/><text class="s" x="255" y="124" text-anchor="middle">GoogLeNet</text>
<rect class="bxo" x="95" y="157" width="130" height="26" rx="4"/><text class="s" x="160" y="174" text-anchor="middle">ResNet-50</text>
<rect class="bx" x="25" y="207" width="130" height="26" rx="4"/><text class="s" x="90" y="224" text-anchor="middle">DenseNet-121</text>
<rect class="bx" x="115" y="207" width="130" height="26" rx="4"/><text class="s" x="180" y="224" text-anchor="middle">MobileNetV2</text>
<rect class="bx" x="265" y="207" width="130" height="26" rx="4"/><text class="s" x="330" y="224" text-anchor="middle">ViT-B/16</text>
<rect class="bx" x="25" y="257" width="130" height="26" rx="4"/><text class="s" x="90" y="274" text-anchor="middle">EfficientNet-B0</text>
<rect class="bx" x="265" y="257" width="130" height="26" rx="4"/><text class="s" x="330" y="274" text-anchor="middle">Swin-B</text>
<rect class="bxo" x="145" y="302" width="130" height="26" rx="4"/><text class="s" x="210" y="319" text-anchor="middle">ConvNeXt-B</text>
<path class="ln" d="M120,46 V55" marker-end="url(#t263b)"/>
<path class="ln" d="M120,83 V95 H75 V105" marker-end="url(#t263b)"/>
<path class="ln" d="M120,83 V95 H255 V105" marker-end="url(#t263b)"/>
<path class="ln" d="M75,133 V145 H160 V155" marker-end="url(#t263b)"/>
<path class="ln" d="M255,133 V145 H160 V155" marker-end="url(#t263b)"/>
<path class="ln" d="M160,183 V195 H90 V205" marker-end="url(#t263b)"/>
<path class="ln" d="M160,183 V205" marker-end="url(#t263b)"/>
<path class="ln" d="M160,183 V195 H330 V205" marker-end="url(#t263b)"/>
<path class="ln" d="M180,233 V245 H90 V255" marker-end="url(#t263b)"/>
<path class="ln" d="M330,233 V255" marker-end="url(#t263b)"/>
<path class="ln" d="M330,283 V293 H210 V300" marker-end="url(#t263b)"/>
<path class="la dash" d="M160,183 H12 V315 H143" marker-end="url(#t263b)"/>
<text class="s m" x="20" y="350">solid: direct design step · dashed: idea reused</text>
</svg>
<figcaption>Ideas travel sideways: ResNet's skip becomes the Transformer's residual, and Swin's hierarchy returns to ConvNeXt.</figcaption>
</figure>

| Idea | First strong use | Carried into | What later models changed |
|---|---|---|---|
| 1×1 channel mixing | Network in Network (2013) | GoogLeNet (2014), ResNet bottleneck (2015), MobileNetV2 inverted residual (2018), ConvNeXt (2022) | From pure channel mixing to a cheap expansion/reduction step around expensive spatial filters |
| Residual addition | Highway Networks and ResNet (2015) | Inception-ResNet (2016), U-Net/diffusion, Transformer (2017), ConvNeXt | From gated paths to clean identity paths |
| Multi-branch / multi-scale | Inception (2014) | ResNeXt cardinality (2017), FPN (2017), Swin windows (2021) | From parallel kernels to grouped convolutions to hierarchical attention windows |
| Depthwise separable convolution | Xception / MobileNet (2017) | MobileNetV2, EfficientNet, ConvNeXt (7×7) | From mobile-only to a default block in modern CNNs |
| Hierarchical stages | LeNet, VGG, ResNet | FPN (2017), Swin patch merging (2021), ConvNeXt | From convolution/pooling stages to token-merging stages and back |
| BatchNorm → LayerNorm | BatchNorm (2015) | Transformer (LayerNorm), ConvNeXt (LayerNorm) | Normalization moved from batch axis to feature axis as models became sequence-like |
| ReLU → GELU | ReLU (2012) | ViT, ConvNeXt | Smoother activation became standard with Transformer recipes |
| Compound scaling | EfficientNet (2019) | RegNet design spaces, later scaling laws | From hand-tuned multipliers to searched design spaces |

The pattern in one diagram:

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Seven rows pairing a wall with the fix that removed it and the model that proved it: depth with small 3 by 3 kernels in VGG-16, compute with a 1 by 1 bottleneck in GoogLeNet, optimization with a skip connection in ResNet-50, reuse with concatenation in DenseNet-121, phone cost with depthwise separable convolutions in MobileNetV2, scaling budget with compound scaling in EfficientNet-B0, and priors with patch tokens in ViT-B/16.">
<defs><marker id="t263c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Every jump: name the wall, steal the fix</text>
<text class="s m" x="10" y="44">wall</text>
<text class="s m" x="162" y="44">fix</text>
<text class="s m" x="352" y="44">proof</text>
<rect class="bxw" x="10" y="56" width="120" height="26" rx="4"/><text class="s" x="70" y="73" text-anchor="middle">depth</text>
<rect class="bxa" x="160" y="56" width="170" height="26" rx="4"/><text class="s" x="245" y="73" text-anchor="middle">small 3×3 kernels</text>
<rect class="bxo" x="350" y="56" width="120" height="26" rx="4"/><text class="s" x="410" y="73" text-anchor="middle">VGG-16</text>
<path class="la" d="M130,69 H158" marker-end="url(#t263c)"/><path class="la" d="M330,69 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="94" width="120" height="26" rx="4"/><text class="s" x="70" y="111" text-anchor="middle">compute</text>
<rect class="bxa" x="160" y="94" width="170" height="26" rx="4"/><text class="s" x="245" y="111" text-anchor="middle">1×1 bottleneck</text>
<rect class="bxo" x="350" y="94" width="120" height="26" rx="4"/><text class="s" x="410" y="111" text-anchor="middle">GoogLeNet</text>
<path class="la" d="M130,107 H158" marker-end="url(#t263c)"/><path class="la" d="M330,107 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="132" width="120" height="26" rx="4"/><text class="s" x="70" y="149" text-anchor="middle">optimization</text>
<rect class="bxa" x="160" y="132" width="170" height="26" rx="4"/><text class="s" x="245" y="149" text-anchor="middle">skip connection</text>
<rect class="bxo" x="350" y="132" width="120" height="26" rx="4"/><text class="s" x="410" y="149" text-anchor="middle">ResNet-50</text>
<path class="la" d="M130,145 H158" marker-end="url(#t263c)"/><path class="la" d="M330,145 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="170" width="120" height="26" rx="4"/><text class="s" x="70" y="187" text-anchor="middle">reuse</text>
<rect class="bxa" x="160" y="170" width="170" height="26" rx="4"/><text class="s" x="245" y="187" text-anchor="middle">concatenate</text>
<rect class="bxo" x="350" y="170" width="120" height="26" rx="4"/><text class="s" x="410" y="187" text-anchor="middle">DenseNet-121</text>
<path class="la" d="M130,183 H158" marker-end="url(#t263c)"/><path class="la" d="M330,183 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="208" width="120" height="26" rx="4"/><text class="s" x="70" y="225" text-anchor="middle">phone cost</text>
<rect class="bxa" x="160" y="208" width="170" height="26" rx="4"/><text class="s" x="245" y="225" text-anchor="middle">depthwise separable</text>
<rect class="bxo" x="350" y="208" width="120" height="26" rx="4"/><text class="s" x="410" y="225" text-anchor="middle">MobileNetV2</text>
<path class="la" d="M130,221 H158" marker-end="url(#t263c)"/><path class="la" d="M330,221 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="246" width="120" height="26" rx="4"/><text class="s" x="70" y="263" text-anchor="middle">scaling budget</text>
<rect class="bxa" x="160" y="246" width="170" height="26" rx="4"/><text class="s" x="245" y="263" text-anchor="middle">compound scaling</text>
<rect class="bxo" x="350" y="246" width="120" height="26" rx="4"/><text class="s" x="410" y="263" text-anchor="middle">EfficientNet-B0</text>
<path class="la" d="M130,259 H158" marker-end="url(#t263c)"/><path class="la" d="M330,259 H348" marker-end="url(#t263c)"/>
<rect class="bxw" x="10" y="284" width="120" height="26" rx="4"/><text class="s" x="70" y="301" text-anchor="middle">priors</text>
<rect class="bxa" x="160" y="284" width="170" height="26" rx="4"/><text class="s" x="245" y="301" text-anchor="middle">patch tokens</text>
<rect class="bxo" x="350" y="284" width="120" height="26" rx="4"/><text class="s" x="410" y="301" text-anchor="middle">ViT-B/16</text>
<path class="la" d="M130,297 H158" marker-end="url(#t263c)"/><path class="la" d="M330,297 H348" marker-end="url(#t263c)"/>
<text class="s m" x="20" y="332">…then the fix becomes the next wall.</text>
</svg>
<figcaption>Same move every time: name the wall, steal the fix from wherever it exists, keep the rest of the skeleton.</figcaption>
</figure>

## The timeline as a table

ImageNet numbers are single-model unless noted; "top-5" and "top-1" are different metrics and are labelled.

| Year | Model | One idea it added | Params | Reported ImageNet | Primary source |
|---:|---|---|---:|---|---|
| 1998 | LeNet-5 | conv → pool → fc, trained end to end | ~60K | ~1% error on USPS digits, not ImageNet | LeCun et al., Proc. IEEE 1998 |
| 2012 | AlexNet | ReLU, dropout, GPU scale | 60M | 15.3% top-5 (ILSVRC, extra data) | Krizhevsky et al., NeurIPS 2012 |
| 2014 | VGG-16 | stacked 3×3 kernels | 138M | 7.32% top-5 (ILSVRC 2014) | Simonyan & Zisserman, arXiv:1409.1556 |
| 2014 | GoogLeNet | Inception, 1×1 bottleneck | ~6.6M | 6.66% top-5 (ILSVRC 2014 winner) | Szegedy et al., arXiv:1409.4842 |
| 2015 | ResNet ensemble (152-deep) | identity skip connection | ~60M | 3.57% top-5 (ensemble, ILSVRC 2015) | He et al., arXiv:1512.03385 |
| 2017 | DenseNet-121 | dense concatenation | 8M | 74.4% top-1 (torchvision weights) | Huang et al., arXiv:1608.06993 |
| 2017 | SENet | channel attention | varies | 2.251% top-5 (ILSVRC 2017 winner) | Hu et al., arXiv:1709.01507 |
| 2018 | MobileNetV2 | inverted residual, linear bottleneck | 3.4M | 72.0% top-1 | Sandler et al., arXiv:1801.04381 |
| 2019 | EfficientNet-B0 | compound scaling | 5.3M | 77.1% top-1 | Tan & Le, arXiv:1905.11946 |
| 2020 | ViT-B/16 | patches as tokens | 86M | 77.91% top-1 (ImageNet only), 84.15% (JFT) | Dosovitskiy et al., arXiv:2010.11929 |
| 2021 | DeiT-B | ImageNet-only Transformer recipe | 86M | 83.1% top-1 (distilled), 81.8% (baseline) | Touvron et al., arXiv:2012.12877 |
| 2021 | Swin-B | shifted windows, hierarchy | 88M | 83.5% top-1 | Liu et al., arXiv:2103.14030 |
| 2022 | ConvNeXt-B | modernized CNN | 89M | 83.8% top-1 | Liu et al., arXiv:2201.03545 |

## Why the numbers do not line up

A timeline table invites false comparisons. Three traps:

1. **Metric.** ILSVRC reports top-5 error; most modern papers report top-1 accuracy. Top-5 is always flattering.
2. **Data.** ViT-B/16 is 77.91% on ImageNet only and 84.15% after JFT pretraining. AlexNet is 15.3% top-5 with extra data and 16.42% without.
3. **Recipe.** DeiT-B is 81.8% baseline and 83.1% distilled. ConvNeXt lifted ResNet-50 from 76.1% to 78.8% with training changes alone. Parameters also depend on whether you count the classifier head and auxiliary branches (GoogLeNet is ~5M in the paper's count and ~6.6M in torchvision).

The honest comparison is always within one paper: same data, same epochs, same augmentation, same evaluation.

## What the timeline teaches

- **Every era is a bottleneck moved, not a problem solved.** Depth became trainable, then expensive; efficiency became good, then data-hungry; attention became accurate, then needed priors again.
- **Ideas cross families faster than architectures win.** Residual connections went CNN → Transformer → diffusion. 1×1 bottlenecks went Inception → ResNet → MobileNet → ConvNeXt. Depthwise separable went mobile → EfficientNet → ConvNeXt.
- **The CNN-vs-Transformer war was mostly a design-space convergence.** Swin added CNN priors (hierarchy, locality) to Transformers; ConvNeXt added Transformer design choices to CNNs. By 2022 the two families were the same block diagram with different token mixers.
- **Recipe is part of the architecture.** Augmentation, regularization, optimizer and epochs explain multi-point gaps that get attributed to blocks.

## Recall

1. Why did deeper plain networks get worse *training* error, and what did ResNet change about the objective?
2. What does GoogLeNet's 1×1 convolution do, and where does that idea reappear?
3. Why is DenseNet memory-hungry even though it is parameter-efficient?
4. What does EfficientNet's compound scaling scale, and what does α·β²·γ²≈2 mean?
5. Why did ViT trained on ImageNet alone lose to ResNet, and how did DeiT change that?
6. What did ConvNeXt demonstrate about the CNN-vs-Transformer debate?

<details><summary>Answers</summary>

1. Extra layers could not learn the identity mapping, so they added error. ResNet learns the residual F(x) = H(x) − x and outputs F(x) + x, so a block only has to learn the change; if none is useful, F(x) stays near zero.
2. It mixes channels at each position and shrinks them before the expensive 3×3 and 5×5 work. It reappears as ResNet's bottleneck and as MobileNetV2's inverted residual.
3. Every layer concatenates all earlier feature maps, so all of them must stay in memory for the backward pass; the parameter count is small but the activation memory is large.
4. Depth (α^φ), width (β^φ) and resolution (γ^φ), scaled together. The constraint α·β²·γ²≈2 makes each φ step roughly double FLOPs, because width and resolution each affect two spatial dimensions.
5. Transformers lack the locality and weight-sharing priors of convolutions, so they need much more data to learn them. DeiT used heavy augmentation, stochastic depth and a distillation token from a CNN teacher to reach 83.1% on ImageNet only.
6. That a ResNet modernized with Transformer-era choices (patchify stem, 7×7 depthwise conv, GELU, LayerNorm, inverted bottleneck) matched or beat Swin at equal size; most of the gain came from design and training recipe, not attention.

</details>

## Sources

Primary papers (arXiv where available):

- LeCun, Bottou, Bengio, Haffner. *Gradient-Based Learning Applied to Document Recognition.* Proc. IEEE 86(11), 1998. LeNet-5.
- Krizhevsky, Sutskever, Hinton. *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS 2012. AlexNet.
- Fukushima. *Neocognitron: A self-organizing neural network model for a mechanism of pattern recognition unaffected by shift in position.* Biological Cybernetics 36, 1980.
- Simonyan, Zisserman. *Very Deep Convolutional Networks for Large-Scale Image Recognition.* arXiv:1409.1556. VGG.
- Szegedy et al. *Going Deeper with Convolutions.* arXiv:1409.4842. GoogLeNet/Inception.
- He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* arXiv:1512.03385. ResNet.
- He et al. *Identity Mappings in Deep Residual Networks.* arXiv:1603.05027. Pre-activation ResNet.
- Srivastava, Greff, Schmidhuber. *Training Very Deep Networks.* arXiv:1507.06228. Highway Networks.
- Huang et al. *Densely Connected Convolutional Networks.* arXiv:1608.06993. DenseNet.
- Howard et al. *MobileNets.* arXiv:1704.04861.
- Sandler et al. *MobileNetV2.* arXiv:1801.04381.
- Zhang et al. *ShuffleNet.* arXiv:1707.01083.
- Chollet. *Xception.* arXiv:1610.02357.
- Hu, Shen, Sun. *Squeeze-and-Excitation Networks.* arXiv:1709.01507.
- Tan, Le. *EfficientNet.* arXiv:1905.11946.
- Radosavovic et al. *Designing Network Design Spaces.* arXiv:2003.13678. RegNet.
- Dosovitskiy et al. *An Image is Worth 16x16 Words.* arXiv:2010.11929. ViT.
- Touvron et al. *Training data-efficient image transformers & distillation through attention.* arXiv:2012.12877. DeiT.
- Liu et al. *Swin Transformer.* arXiv:2103.14030.
- Liu et al. *A ConvNet for the 2020s.* arXiv:2201.03545. ConvNeXt.
- Lin et al. *Network In Network.* arXiv:1312.4400. The 1×1 convolution.
- Lin et al. *Feature Pyramid Networks for Object Detection.* arXiv:1612.03144. FPN.
- Xie et al. *Aggregated Residual Transformations for Deep Neural Networks.* arXiv:1611.05431. ResNeXt.

Secondary checks:

- Russakovsky et al. *ImageNet Large Scale Visual Recognition Challenge.* arXiv:1409.0575 / IJCV 2015. ILSVRC winners and top-5 errors for 2012–2014.
- Khan et al. *Transformers in Vision: A Survey.* arXiv:2101.01169.
- Li et al. *A Survey of Convolutional Neural Networks.* arXiv:2004.02806.
- torchvision model metadata (`acc@1`, `num_params`) for the reference implementations: https://github.com/pytorch/vision/tree/main/torchvision/models
- Wikipedia articles on LeNet, AlexNet, VGGNet, Inception, ResNet, MobileNet, EfficientNet, ViT, Neocognitron and ImageNet, used only to find and cross-check the primary sources.

## Related on BackpropBytes

- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [Architecture Evolution](../notes/architecture-evolution.html) — the long read for this section.
