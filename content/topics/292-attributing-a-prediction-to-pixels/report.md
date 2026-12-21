# 292 — Attributing a prediction to pixels

**Part:** 07 Computer Vision > Interpretability & Robustness > Attributing a prediction to pixels
**Status:** done
**Method:** Search → deep-read the primary papers → source notes → report

## The question

A classifier gives you one number per class. Attribution asks the next question: *which part of the input produced that number?* For an image the answer can live at several levels:

- **Pixel** level: a heat map the same size as the image (saliency, Integrated Gradients).
- **Region** level: a coarse map over the last feature grid (CAM, Grad-CAM).
- **Perturbation** level: how much the score drops when a patch is hidden (occlusion).
- **Token** level: where a transformer's attention flows (attention maps).
- **Concept** level: how much a human idea such as "irregular border" matters (TCAV).

All of them are *explanations of one prediction*, not proof of how the model works. They disagree with each other all the time, which is why the evaluation section at the end matters as much as the methods.

## 1. Saliency maps: the gradient of the score

The oldest and simplest answer is the input gradient. For an image `I` and class `c` with score `S_c(I)`, Simonyan, Vedaldi and Zisserman ([Deep Inside Convolutional Networks, arXiv:1312.6034](https://arxiv.org/abs/1312.6034)) define the saliency map as

```
M_ij = max_k | ∂S_c(I) / ∂I_ijk |
```

i.e. take the absolute gradient for each channel and keep the strongest one per pixel. For a linear model `S_c = w_cᵀ I + b_c` this reduces to `|w_c|`: the map *is* the model's weights. For a deep net it is the first-order Taylor approximation

```
S_c(I + Δ) ≈ S_c(I) + gᵀ Δ
```

so a pixel is bright when a tiny change to it would move the score a lot. The paper also shows the other direction: *class model visualization* does gradient ascent on the image itself to maximise `S_c`, which is the ancestor of feature visualization. Their third result is that thresholding the saliency map gives decent weakly supervised segmentation, since the map already concentrates on the object.

Two known failure modes:

- **Saturation.** If a pixel is already enough to produce the score, the gradient there can be zero even though the pixel is decisive. A very confident model can have a nearly empty saliency map.
- **Noise.** The gradient is a local, per-pixel quantity, so a real object made of thousands of correlated pixels comes out as speckle.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Forward pass: an image of shape 1 by 3 by 224 by 224 goes through the network to a melanoma score. Backward from that score gives a gradient of shape 1 by 3 by 224 by 224; absolute value and max over RGB collapse it to a 224 by 224 saliency map, drawn as a grid with a few isolated bright cells.">
<defs><marker id="t292f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t292f1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">forward</text>
<rect class="bx" x="20" y="30" width="112" height="40" rx="4"/><text class="s" x="76" y="47" text-anchor="middle">image x</text><text class="mono s m" x="76" y="63" text-anchor="middle">(1,3,224,224)</text>
<path class="ln" d="M134,50 H158" marker-end="url(#t292f1a)"/>
<rect class="bx" x="160" y="30" width="96" height="40" rx="4"/><text class="s" x="208" y="47" text-anchor="middle">network</text><text class="mono s m" x="208" y="63" text-anchor="middle">7 classes</text>
<path class="ln" d="M258,50 H282" marker-end="url(#t292f1a)"/>
<rect class="bxa" x="284" y="30" width="176" height="40" rx="4"/><text class="s" x="372" y="47" text-anchor="middle">melanoma score</text><text class="mono s m" x="372" y="63" text-anchor="middle">S_c(x): one number</text>
<path class="la dash" d="M372,72 V98" marker-end="url(#t292f1b)"/>
<text class="s ac" x="380" y="90">backward()</text>
<rect class="bxa" x="284" y="100" width="176" height="40" rx="4"/><text class="s" x="372" y="117" text-anchor="middle">gradient of the score</text><text class="mono s m" x="372" y="133" text-anchor="middle">(1,3,224,224)</text>
<path class="la" d="M282,120 H258" marker-end="url(#t292f1b)"/>
<rect class="bx" x="160" y="100" width="96" height="40" rx="4"/><text class="s" x="208" y="117" text-anchor="middle">abs, max RGB</text><text class="mono s m" x="208" y="133" text-anchor="middle">3 → 1</text>
<path class="la" d="M158,120 H134" marker-end="url(#t292f1b)"/>
<rect class="bxw" x="20" y="100" width="112" height="40" rx="4"/><text class="s" x="76" y="117" text-anchor="middle">saliency map</text><text class="mono s m" x="76" y="133" text-anchor="middle">(224,224)</text>
<text class="s m" x="20" y="170">the map, one cell per pixel</text>
<rect class="bx" x="20" y="180" width="16" height="16"/><rect class="bx" x="36" y="180" width="16" height="16"/><rect class="bxa" x="52" y="180" width="16" height="16"/><rect class="bx" x="68" y="180" width="16" height="16"/><rect class="bx" x="84" y="180" width="16" height="16"/><rect class="bx" x="100" y="180" width="16" height="16"/><rect class="bx" x="116" y="180" width="16" height="16"/><rect class="bx" x="132" y="180" width="16" height="16"/>
<rect class="bx" x="20" y="196" width="16" height="16"/><rect class="bx" x="36" y="196" width="16" height="16"/><rect class="bx" x="52" y="196" width="16" height="16"/><rect class="bx" x="68" y="196" width="16" height="16"/><rect class="bxa" x="84" y="196" width="16" height="16"/><rect class="bx" x="100" y="196" width="16" height="16"/><rect class="bx" x="116" y="196" width="16" height="16"/><rect class="bx" x="132" y="196" width="16" height="16"/>
<rect class="bx" x="20" y="212" width="16" height="16"/><rect class="bxa" x="36" y="212" width="16" height="16"/><rect class="bx" x="52" y="212" width="16" height="16"/><rect class="bx" x="68" y="212" width="16" height="16"/><rect class="bx" x="84" y="212" width="16" height="16"/><rect class="bx" x="100" y="212" width="16" height="16"/><rect class="bx" x="116" y="212" width="16" height="16"/><rect class="bx" x="132" y="212" width="16" height="16"/>
<rect class="bx" x="20" y="228" width="16" height="16"/><rect class="bx" x="36" y="228" width="16" height="16"/><rect class="bx" x="52" y="228" width="16" height="16"/><rect class="bx" x="68" y="228" width="16" height="16"/><rect class="bx" x="84" y="228" width="16" height="16"/><rect class="bx" x="100" y="228" width="16" height="16"/><rect class="bxa" x="116" y="228" width="16" height="16"/><rect class="bx" x="132" y="228" width="16" height="16"/>
<rect class="bx" x="20" y="244" width="16" height="16"/><rect class="bx" x="36" y="244" width="16" height="16"/><rect class="bx" x="52" y="244" width="16" height="16"/><rect class="bx" x="68" y="244" width="16" height="16"/><rect class="bx" x="84" y="244" width="16" height="16"/><rect class="bxa" x="100" y="244" width="16" height="16"/><rect class="bx" x="116" y="244" width="16" height="16"/><rect class="bx" x="132" y="244" width="16" height="16"/>
<text class="s m" x="180" y="190">One backward pass gives every</text>
<text class="s m" x="180" y="208">input value its own gradient.</text>
<text class="s m" x="180" y="232">Gradients are local: each cell</text>
<text class="s m" x="180" y="250">is noisy on its own.</text>
<text class="s wa" x="180" y="274">bright specks, not regions</text>
</svg>
<figcaption>One forward and one backward pass give a gradient for every input value; collapsing RGB leaves a 224×224 map that looks like static.</figcaption>
</figure>

## 2. Gradient-based visualization: deconvnet, guided backprop, LRP, DeepLIFT

Saliency uses the plain gradient. A family of methods changes what is propagated backward, and the differences are small enough to fit in a table.

| Method | Backward rule at a ReLU | What it adds |
|---|---|---|
| Vanilla gradient | pass `g` where `x > 0` | the Taylor view |
| Deconvnet ([Zeiler & Fergus, arXiv:1311.2901](https://arxiv.org/abs/1311.2901)) | pass `g` where `g > 0` | transposed conv, "what would excite this unit" |
| Guided backprop ([Springenberg et al., arXiv:1412.6806](https://arxiv.org/abs/1412.6806)) | pass `g` where `g > 0` and `x > 0` | sharper, object-like maps |
| LRP ([Bach et al., PLOS ONE 2015](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0130140)) | redistribute relevance with conservation | per-pixel relevance, not gradient |
| DeepLIFT ([Shrikumar et al., PMLR 2017](http://proceedings.mlr.press/v70/shrikumar17a/shrikumar17a.pdf)) | differences from a reference | saturation-aware multipliers |

The deconvnet reverses pooling, convolution and ReLU to project an activation back to pixels; guided backprop keeps only the parts of that signal that the forward pass actually let through. **Guided Grad-CAM** is the element-wise product of guided backprop and an upsampled Grad-CAM map: the fine detail of one, the class specificity of the other.

LRP starts from the output as relevance and pushes it down layer by layer so that nothing is created or lost, `Σ_i R_i = Σ_j R_j`; a common rule for a dense layer is `R_i = Σ_j (x_i w_ij / Σ_i x_i w_ij) R_j`. DeepLIFT does the same in difference space against a reference input, using *multipliers* `Δy = m · Δx`, and `RevealCancel` splits positive and negative contributions to handle saturation.

The uncomfortable part came from [Adebayo et al., Sanity Checks for Saliency Maps (NeurIPS 2018)](https://papers.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf). They randomize the trained model's weights layer by layer and compare the explanation with the one from the trained model. A method that genuinely explains the model must change. Guided backprop (and Guided Grad-CAM) barely changed: it was mostly computing edges of the input image, independent of the learned parameters. Their second test randomizes the labels and retrains; again some methods are insensitive to what the model learned. The practical rule is blunt: *an explanation that survives destroying the model is not an explanation of the model.*

## 3. SmoothGrad and Integrated Gradients

Both methods keep the gradient idea and fix the estimator.

**SmoothGrad** ([Smilkov et al., arXiv:1706.03825](https://arxiv.org/abs/1706.03825)) is the brute-force fix: average the saliency map over many noisy copies of the input,

```
M̂(x) = (1/n) Σ_i M(x + δ_i),   δ_i ~ N(0, σ²)
```

with `σ` usually set as a fraction (10–20%) of `max(x) − min(x)` and `n` around 50. The noise differs every time, so the unstable speckle averages out while the regions the model consistently depends on survive. The title is literal: *removing noise by adding noise*. A useful by-product is the variance across the samples, which flags pixels whose importance is unstable.

**Integrated Gradients** ([Sundararajan et al., PMLR 2017](https://proceedings.mlr.press/v70/sundararajan17a/sundararajan17a.pdf)) is the principled fix. Pick a baseline `x'` that represents "absence", interpolate to the input along a straight path `x' + α(x − x')`, and integrate the gradient along it:

```
A_i(x) = (x_i − x'_i) · ∫_0^1 ∂F(x' + α(x − x')) / ∂x_i dα
```

The definition is chosen for its axioms:

- **Completeness** (from Sensitivity): `Σ_i A_i(x) = F(x) − F(x')`. The attributions add up to the actual output difference, no leftover.
- **Sensitivity**: if one feature differs from the baseline and the output changes, that feature gets non-zero attribution. Plain gradients can give it zero because of saturation.
- **Implementation invariance**: two networks with the same input-output function get the same attributions, no matter how they are wired. Gradient-based methods satisfy this; LRP-style propagation does not always.

The integral is approximated with a Riemann sum over `m` steps (20–300 is typical, 50 a common default) and can be checked with the convergence delta `|Σ A_i − (F(x) − F(x'))|`. The catch is the baseline. The [Distill article on baselines](https://distill.pub/2020/attribution-baselines) shows that black, random noise, blurred and dataset-mean baselines encode different assumptions about what "missing" means. A black baseline on an X-ray, where black is the background, attributes importance to the background. For natural images the mean image or a blurred version is often a better "nothing".

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left, SmoothGrad: 50 noisy copies of the input give 50 gradient maps, and their mean is a clean map. Right, Integrated Gradients: images step from a baseline at alpha 0 to the input at alpha 1, a gradient is taken at each step, and the mean gradient times input minus baseline gives attributions that sum to the score difference.">
<defs><marker id="t292f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t292f2b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">SmoothGrad</text>
<rect class="bx" x="44" y="58" width="48" height="48"/><rect class="bx" x="36" y="50" width="48" height="48"/><rect class="bx" x="28" y="42" width="48" height="48"/>
<text class="s" x="100" y="62">x + noise</text><text class="s m" x="100" y="80">many copies</text>
<path class="ln" d="M64,108 V128" marker-end="url(#t292f2a)"/>
<rect class="bxw" x="44" y="144" width="48" height="48"/><rect class="bxw" x="36" y="136" width="48" height="48"/><rect class="bxw" x="28" y="128" width="48" height="48"/>
<text class="s" x="100" y="150">gradient</text><text class="s" x="100" y="168">of each copy</text><text class="s wa" x="100" y="186">noisy</text>
<path class="lo" d="M64,196 V216" marker-end="url(#t292f2b)"/>
<rect class="bxo" x="20" y="220" width="196" height="38" rx="4"/><text class="s" x="118" y="244" text-anchor="middle">mean of the maps</text>
<text class="s m" x="20" y="282">speckle cancels, signal stays</text>
<line class="gr" x1="236" y1="12" x2="236" y2="290"/>
<text class="h" x="250" y="24">Integrated Gradients</text>
<text class="s m" x="250" y="46">baseline x′</text><text class="s m" x="466" y="46" text-anchor="end">input x</text>
<rect class="bx" x="256" y="56" width="30" height="30"/>
<rect class="fm" x="298" y="56" width="30" height="30" fill-opacity="0.25"/>
<rect class="fm" x="340" y="56" width="30" height="30" fill-opacity="0.5"/>
<rect class="fm" x="382" y="56" width="30" height="30" fill-opacity="0.75"/>
<rect class="fm" x="424" y="56" width="30" height="30"/>
<text class="s m" x="271" y="104" text-anchor="middle">0</text>
<text class="s m" x="313" y="104" text-anchor="middle">.25</text>
<text class="s m" x="355" y="104" text-anchor="middle">.5</text>
<text class="s m" x="397" y="104" text-anchor="middle">.75</text>
<text class="s m" x="439" y="104" text-anchor="middle">1</text>
<text class="s" x="250" y="126">α: step along the path</text>
<path class="ln" d="M271,134 V150 M313,134 V150 M355,134 V150 M397,134 V150 M439,134 V150"/>
<path class="ln" d="M256,150 H454"/>
<path class="ln" d="M355,150 V168" marker-end="url(#t292f2a)"/>
<rect class="bx" x="256" y="170" width="198" height="32" rx="4"/><text class="s" x="355" y="191" text-anchor="middle">gradient at each step</text>
<path class="lo" d="M355,202 V216" marker-end="url(#t292f2b)"/>
<rect class="bxo" x="250" y="220" width="216" height="38" rx="4"/><text class="mono s" x="358" y="244" text-anchor="middle">mean grad × (x − x′)</text>
<text class="s ok" x="250" y="282">Σ attributions = F(x) − F(x′)</text>
</svg>
<figcaption>SmoothGrad averages maps over noisy copies; Integrated Gradients averages gradients along a path from a baseline and scales by the input difference.</figcaption>
</figure>

## 4. Grad-CAM: from pixels to regions

Pixel maps are the wrong resolution for "which region?" **CAM** ([Zhou et al., CVPR 2016](http://cnnlocalization.csail.mit.edu/Zhou_Learning_Deep_Features_CVPR_2016_paper.pdf)) showed that a classifier with global average pooling has a free localization map: the class score is `Σ_k w_k^c · (1/Z) Σ_ij A^k_ij`, so the weights of the final linear layer can be applied directly to the feature maps. Its limitation is architectural: no GAP, no CAM.

**Grad-CAM** ([Selvaraju et al., arXiv:1610.02391](https://arxiv.org/abs/1610.02391), IJCV 2019) removes that requirement by using gradients as the weights:

```
α_k^c = (1/Z) Σ_ij ∂y^c / ∂A^k_ij          one weight per channel
L^c   = ReLU( Σ_k α_k^c · A^k )             the heat map
```

Three steps: globally average-pool the gradient of the class score over each feature map, take the weighted sum of the maps, apply ReLU (only features that positively support the class), then upsample. When the model is GAP plus a linear layer, `α_k` equals the classifier weight `w_k`, so Grad-CAM generalises CAM. It needs one forward and one backward pass and works for any differentiable model, including captioning and VQA, and for ViT patch tokens.

The main limitation is resolution. ResNet-50 at 224×224 has a 7×7 final grid, so the explanation is a 7×7 region map, not a pixel map.

Variants worth knowing:

- **Grad-CAM++** ([Chattopadhyay et al., arXiv:1710.11063](https://arxiv.org/abs/1710.11063)): uses higher-order derivatives of the score to weight the maps, which helps when several instances of a class appear or the object is small.
- **Score-CAM** ([Wang et al., CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w1/Wang_Score-CAM_Score-Weighted_Visual_Explanations_for_Convolutional_Neural_Networks_CVPRW_2020_paper.pdf)): gradient-free. Upsample each activation map to input size, use it as a mask, and weight the map by the confidence it produces. More forward passes, but it avoids gradients entirely.
- **HiResCAM** ([Draelos & Carin, arXiv:2011.08891](https://arxiv.org/abs/2011.08891)): replaces `Σ α_k A^k` with the element-wise `Σ (grad ⊙ A)`. The authors show Grad-CAM's spatial averaging can highlight locations the model did not actually use, and prove HiResCAM generalises CAM without that leak.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Grad-CAM shapes for ResNet-50: activations and gradients at layer4 are both 2048 by 7 by 7. Averaging the gradient over the 7 by 7 grid gives 2048 weights. The weighted sum over channels is one 7 by 7 map, then ReLU, then upscale to 224 by 224. Score-CAM replaces the weights with confidence gains; HiResCAM keeps the element-wise product.">
<defs><marker id="t292f3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t292f3b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">hooks on the last conv layer</text>
<rect class="bx" x="20" y="34" width="200" height="40" rx="4"/><text class="s" x="120" y="51" text-anchor="middle">activations A</text><text class="mono s m" x="120" y="67" text-anchor="middle">(2048, 7, 7)</text>
<rect class="bx" x="260" y="34" width="200" height="40" rx="4"/><text class="s" x="360" y="51" text-anchor="middle">gradients ∂y / ∂A</text><text class="mono s m" x="360" y="67" text-anchor="middle">(2048, 7, 7)</text>
<path class="ln" d="M360,74 V94" marker-end="url(#t292f3a)"/>
<rect class="bxa" x="260" y="96" width="200" height="40" rx="4"/><text class="s" x="360" y="113" text-anchor="middle">mean over 7×7</text><text class="mono s m" x="360" y="129" text-anchor="middle">α: (2048, 1, 1)</text>
<path class="la" d="M120,74 V160 H178" marker-end="url(#t292f3b)"/>
<path class="la" d="M360,136 V160 H302" marker-end="url(#t292f3b)"/>
<rect class="bxa" x="180" y="144" width="120" height="40" rx="4"/><text class="s" x="240" y="161" text-anchor="middle">Σ α × A</text><text class="mono s m" x="240" y="177" text-anchor="middle">(1, 7, 7)</text>
<path class="la" d="M240,184 V200" marker-end="url(#t292f3b)"/>
<rect class="bx" x="180" y="202" width="120" height="28" rx="4"/><text class="s" x="240" y="221" text-anchor="middle">ReLU</text>
<path class="la" d="M240,230 V246" marker-end="url(#t292f3b)"/>
<rect class="bxo" x="150" y="248" width="180" height="40" rx="4"/><text class="s" x="240" y="265" text-anchor="middle">upscale, overlay</text><text class="mono s m" x="240" y="281" text-anchor="middle">(224, 224)</text>
<text class="s m" x="20" y="200">one weight per</text>
<text class="s m" x="20" y="216">channel: how much</text>
<text class="s m" x="20" y="232">it helps the class</text>
<text class="s wa" x="350" y="204">only 7×7:</text>
<text class="s wa" x="350" y="220">coarse regions</text>
<text class="s m" x="350" y="244">HiResCAM:</text>
<text class="s m" x="350" y="260">grad ⊙ A</text>
<text class="s m" x="350" y="276">element-wise</text>
</svg>
<figcaption>Gradients say how much each of the 2,048 channels helps the class; the weighted sum of the 7×7 maps is the heat map, then it is upscaled.</figcaption>
</figure>

## 5. Occlusion sensitivity

**Occlusion** ([Zeiler & Fergus, arXiv:1311.2901](https://arxiv.org/abs/1311.2901)) does the obvious thing: cover a patch, rerun the model, record how much the class probability drops, and assign that drop to the covered patch. Slide the patch over the image and average where patches overlap.

```
heat[patch] += p(class | image) − p(class | image with patch hidden)
```

Why it is still worth the compute:

- It is **model-agnostic**. No weights, no hooks, no gradients: it works on a model behind an API.
- It cannot lie about which region carries signal. If covering a region destroys the prediction, that region was used, whatever the gradient says.

The cost is the problem. For a 224×224 image with a 32×32 patch and stride 8 there are 25 positions per side, so 625 forward passes per image, against one forward and one backward for Grad-CAM. The patch value matters too: gray, black, blur and random noise give different maps, because each is a different "missing" input (the same baseline problem as Integrated Gradients). RISE and the insertion/deletion curves generalise the idea with random masks.

The best use is as an independent check: when Grad-CAM and occlusion agree on a region, confidence rises; when they disagree, investigate before trusting either.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A grey 32 by 32 patch slides over the 224 by 224 image in steps of 8 pixels. At each position the model runs again and the drop in confidence is recorded. The resulting map is high where covering hurts, over the lesion. Grad-CAM needs one forward and one backward pass; occlusion needs one forward pass per position, 625 in all.">
<defs><marker id="t292f4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Slide a patch</text>
<rect class="bx" x="20" y="40" width="140" height="140"/>
<ellipse class="bx" cx="100" cy="116" rx="34" ry="26"/>
<text class="s m" x="100" y="120" text-anchor="middle">lesion</text>
<rect class="fm" x="20" y="40" width="20" height="20"/>
<rect class="ln dash" x="25" y="40" width="20" height="20"/>
<path class="ln" d="M40,70 H58" marker-end="url(#t292f4a)"/>
<text class="s m" x="62" y="74">stride 8</text>
<text class="s" x="20" y="200">patch 32×32</text>
<text class="s m" x="20" y="216">image 224×224</text>
<path class="ln" d="M166,110 H198" marker-end="url(#t292f4a)"/>
<rect class="bx" x="200" y="88" width="96" height="44" rx="4"/><text class="s" x="248" y="105" text-anchor="middle">model</text><text class="s m" x="248" y="123" text-anchor="middle">each step</text>
<path class="ln" d="M296,110 H318" marker-end="url(#t292f4a)"/>
<text class="h" x="320" y="24">Confidence drop</text>
<rect class="bx" x="320" y="40" width="140" height="140"/>
<ellipse class="fw" cx="400" cy="116" rx="40" ry="32" fill-opacity="0.25"/>
<ellipse class="fw" cx="400" cy="116" rx="24" ry="18" fill-opacity="0.5"/>
<text class="s wa" x="400" y="120" text-anchor="middle">big</text>
<text class="s m" x="330" y="60">~0</text>
<text class="s" x="320" y="200">high = covering</text>
<text class="s" x="320" y="216">it hurts the score</text>
<line class="gr" x1="20" y1="228" x2="460" y2="228"/>
<text class="s" x="20" y="248">Grad-CAM</text>
<rect class="bxa" x="150" y="236" width="6" height="14"/><rect class="bxa" x="159" y="236" width="6" height="14"/>
<text class="s ac" x="174" y="248">1 forward + 1 backward</text>
<text class="s" x="20" y="272">Occlusion</text>
<rect class="bxw" x="150" y="260" width="6" height="14"/>
<rect class="bxw" x="159" y="260" width="6" height="14"/>
<rect class="bxw" x="168" y="260" width="6" height="14"/>
<rect class="bxw" x="177" y="260" width="6" height="14"/>
<rect class="bxw" x="186" y="260" width="6" height="14"/>
<rect class="bxw" x="195" y="260" width="6" height="14"/>
<rect class="bxw" x="204" y="260" width="6" height="14"/>
<rect class="bxw" x="213" y="260" width="6" height="14"/>
<rect class="bxw" x="222" y="260" width="6" height="14"/>
<rect class="bxw" x="231" y="260" width="6" height="14"/>
<rect class="bxw" x="240" y="260" width="6" height="14"/>
<rect class="bxw" x="249" y="260" width="6" height="14"/>
<rect class="bxw" x="258" y="260" width="6" height="14"/>
<rect class="bxw" x="267" y="260" width="6" height="14"/>
<rect class="bxw" x="276" y="260" width="6" height="14"/>
<rect class="bxw" x="285" y="260" width="6" height="14"/>
<rect class="bxw" x="294" y="260" width="6" height="14"/>
<rect class="bxw" x="303" y="260" width="6" height="14"/>
<rect class="bxw" x="312" y="260" width="6" height="14"/>
<rect class="bxw" x="321" y="260" width="6" height="14"/>
<rect class="bxw" x="330" y="260" width="6" height="14"/>
<rect class="bxw" x="339" y="260" width="6" height="14"/>
<rect class="bxw" x="348" y="260" width="6" height="14"/>
<rect class="bxw" x="357" y="260" width="6" height="14"/>
<rect class="bxw" x="366" y="260" width="6" height="14"/>
<rect class="bxw" x="375" y="260" width="6" height="14"/>
<text class="s wa" x="20" y="292">one forward pass per position: 625 per image</text>
</svg>
<figcaption>Occlusion needs no gradients: cover a spot, rerun, and see how much the score falls, at the cost of hundreds of forward passes.</figcaption>
</figure>

## 6. Attention maps in Vision Transformers

A ViT ([Dosovitskiy et al., arXiv:2010.11929](https://arxiv.org/abs/2010.11929)) cuts the image into 16×16 patches, embeds each one, prepends a `[CLS]` token, and runs transformer blocks. Each block's multi-head self-attention is

```
Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V
```

so the attention matrix is a set of rows that sum to 1: row `i` says how token `i` mixes information from all tokens. For a 224×224 image there are 196 patches plus the CLS token, so 197 tokens and a 197×197 matrix per head. The CLS row, dropping its own entry, reshaped to 14×14, is the naive attention map.

It is cheap and it often looks right, but it is not an attribution:

- Attention weights are *mixing proportions*, not contributions to the output. A head can attend to a region whose information the next layer throws away.
- In NLP, [Jain & Wallace (NAACL 2019)](https://aclanthology.org/N19-1357.pdf) showed attention distributions can be uncorrelated with gradient-based attributions, and that different attention patterns can give the same prediction.
- [Raghu et al. (NeurIPS 2021)](https://proceedings.neurips.cc/paper_files/paper/2021/file/652cf38361a209088302ba2b8b7f51e0-Paper.pdf) found ViTs mix information globally from the earliest layers, unlike CNNs, so a single head's map says little about the final prediction.

Better options keep attention in the loop but propagate through it:

- **Attention Rollout** ([Abnar & Zuidema, arXiv:2005.00928](https://arxiv.org/abs/2005.00928)): add the identity to each attention matrix (for the residual connection), renormalise rows, multiply the matrices across layers, average heads. The result tracks how much of each input token reaches the output.
- **Generic relevance for transformers** ([Chefer et al., arXiv:2103.15679](https://arxiv.org/abs/2103.15679)): start from the class score, assign local relevance with Deep Taylor Decomposition, and propagate it backward through attention and skip connections while keeping total relevance. It consistently beats raw attention on ViT and text classification.
- **Grad-CAM on patch embeddings**: treat the patch tokens as the final feature map and run the same recipe as section 4.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Last-layer attention has shape batch, heads, tokens, tokens; for a 224 image with 16-pixel patches there are 197 tokens. Take image 0, all heads, the CLS row, and patch columns 1 onward to get heads by 196. Average over heads to get 196 values and reshape to a 14 by 14 map. Rollout instead multiplies attention across layers.">
<defs><marker id="t292f5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">224 image, 16×16 patches: 1 CLS + 196 = 197 tokens</text>
<rect class="bx" x="20" y="36" width="260" height="40" rx="4"/><text class="mono s" x="30" y="53">attentions[-1]</text><text class="mono s m" x="30" y="69">(B, heads, 197, 197)</text>
<path class="la" d="M150,76 V94" marker-end="url(#t292f5a)"/>
<rect class="bxa" x="20" y="96" width="260" height="40" rx="4"/><text class="mono s" x="30" y="113">[0, :, 0, 1:]</text><text class="mono s m" x="30" y="129">(heads, 196)  CLS row</text>
<path class="la" d="M150,136 V154" marker-end="url(#t292f5a)"/>
<rect class="bx" x="20" y="156" width="260" height="40" rx="4"/><text class="mono s" x="30" y="173">.mean(dim=0)</text><text class="mono s m" x="30" y="189">(196,)  average heads</text>
<path class="la" d="M150,196 V214" marker-end="url(#t292f5a)"/>
<rect class="bxo" x="20" y="216" width="260" height="40" rx="4"/><text class="mono s" x="30" y="233">.reshape(14, 14)</text><text class="mono s m" x="30" y="249">map over patches</text>
<path class="la" d="M280,236 H316 V210 H328" marker-end="url(#t292f5a)"/>
<text class="h" x="330" y="54">CLS row</text>
<rect class="bx" x="330" y="64" width="130" height="14"/>
<rect class="bxa" x="330" y="64" width="10" height="14"/>
<text class="s m" x="330" y="96">entry 0 is CLS→CLS;</text>
<text class="s m" x="330" y="112">slice 1: drops it</text>
<rect class="bx" x="330" y="150" width="112" height="112"/>
<line class="gr" x1="338" y1="150" x2="338" y2="262"/>
<line class="gr" x1="330" y1="158" x2="442" y2="158"/>
<line class="gr" x1="346" y1="150" x2="346" y2="262"/>
<line class="gr" x1="330" y1="166" x2="442" y2="166"/>
<line class="gr" x1="354" y1="150" x2="354" y2="262"/>
<line class="gr" x1="330" y1="174" x2="442" y2="174"/>
<line class="gr" x1="362" y1="150" x2="362" y2="262"/>
<line class="gr" x1="330" y1="182" x2="442" y2="182"/>
<line class="gr" x1="370" y1="150" x2="370" y2="262"/>
<line class="gr" x1="330" y1="190" x2="442" y2="190"/>
<line class="gr" x1="378" y1="150" x2="378" y2="262"/>
<line class="gr" x1="330" y1="198" x2="442" y2="198"/>
<line class="gr" x1="386" y1="150" x2="386" y2="262"/>
<line class="gr" x1="330" y1="206" x2="442" y2="206"/>
<line class="gr" x1="394" y1="150" x2="394" y2="262"/>
<line class="gr" x1="330" y1="214" x2="442" y2="214"/>
<line class="gr" x1="402" y1="150" x2="402" y2="262"/>
<line class="gr" x1="330" y1="222" x2="442" y2="222"/>
<line class="gr" x1="410" y1="150" x2="410" y2="262"/>
<line class="gr" x1="330" y1="230" x2="442" y2="230"/>
<line class="gr" x1="418" y1="150" x2="418" y2="262"/>
<line class="gr" x1="330" y1="238" x2="442" y2="238"/>
<line class="gr" x1="426" y1="150" x2="426" y2="262"/>
<line class="gr" x1="330" y1="246" x2="442" y2="246"/>
<line class="gr" x1="434" y1="150" x2="434" y2="262"/>
<line class="gr" x1="330" y1="254" x2="442" y2="254"/>
<rect class="fo" x="370" y="190" width="24" height="24" fill-opacity="0.6"/>
<text class="s ok" x="330" y="282">14 × 14</text>
<text class="s wa" x="20" y="282">where it looks, not a cause</text>
</svg>
<figcaption>The [CLS] row of the last attention layer, minus its self entry, averaged over heads and reshaped to 14×14, is the attention map.</figcaption>
</figure>

## 7. Concept Activation Vectors and TCAV

Everything above explains an image. **TCAV** ([Kim et al., ICML 2018](https://proceedings.mlr.press/v80/kim18d.html)) explains a *concept* for a whole class, in the language of a domain expert.

1. Pick a concept a human can label, e.g. "irregular border". Collect images that show it and images that do not.
2. Run both sets through the model and take activations at one layer `l`.
3. Train a linear classifier to separate concept from non-concept. Its normal vector is the **Concept Activation Vector** `v_C`.
4. For each image of class `k`, compute the directional derivative `S_{C,k,l}(x) = ∇ h_{l,k}(x) · v_C`, and report the fraction where it is positive:

```
TCAV_{C,k,l} = | { x ∈ X_k : S_{C,k,l}(x) > 0 } | / | X_k |
```

A score of 0.5 means the concept is irrelevant (the direction is as likely to help as hurt); 0.85 means it pushes 85% of the class images toward the class. The paper also insists on a significance test: train several CAVs on random concept sets and compare, since a linear classifier will separate almost anything in a high-dimensional space.

Strengths: it answers fairness and shortcut questions ("how much is skin tone or a ruler driving melanoma?"), it is global rather than per-image, and the output is a sentence a clinician can argue with. Weaknesses: concepts must be labeled, the linear CAV is an assumption, the layer matters a lot, and correlated concepts (border irregularity and lesion diameter) can leak into each other's scores.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Top: in activation space, images with the concept and images without it are split by a linear boundary; the concept activation vector points across it toward the concept. Bottom: example TCAV scores for melanoma, irregular border 0.79 and color variegation 0.68, against 0.22 for ruler present and a random level of 0.5.">
<defs><marker id="t292f6a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="200" height="166"/>
<line class="ln dash" x1="50" y1="30" x2="216" y2="196"/>
<circle class="fo" cx="180" cy="50" r="4"/><circle class="fo" cx="200" cy="70" r="4"/><circle class="fo" cx="150" cy="60" r="4"/><circle class="fo" cx="205" cy="110" r="4"/><circle class="fo" cx="190" cy="90" r="4"/><circle class="fo" cx="175" cy="125" r="4"/>
<circle class="fm" cx="40" cy="180" r="4"/><circle class="fm" cx="60" cy="120" r="4"/><circle class="fm" cx="70" cy="170" r="4"/><circle class="fm" cx="90" cy="140" r="4"/><circle class="fm" cx="100" cy="175" r="4"/><circle class="fm" cx="130" cy="182" r="4"/><circle class="fm" cx="45" cy="80" r="4"/>
<path class="la" d="M100,80 L126,54" marker-end="url(#t292f6a)"/>
<text class="s ac" x="98" y="50">CAV</text>
<circle class="fo" cx="244" cy="40" r="4"/><text class="s" x="254" y="44">has concept</text>
<circle class="fm" cx="244" cy="60" r="4"/><text class="s" x="254" y="64">does not</text>
<text class="s" x="238" y="94">1 activations at a layer</text>
<text class="s" x="238" y="114">2 fit a linear boundary</text>
<text class="s" x="238" y="134">3 CAV = its normal</text>
<text class="s" x="238" y="154">4 TCAV = share of class images</text>
<text class="s" x="238" y="170">  with a positive derivative</text>
<text class="s m" x="238" y="190">0.5 = no effect</text>
<line class="gr" x1="20" y1="208" x2="460" y2="208"/>
<text class="s" x="20" y="238">irregular border</text>
<rect class="bxo" x="150" y="226" width="237" height="16"/><text class="mono s ok" x="393" y="238">0.79</text>
<text class="s" x="20" y="264">color variation</text>
<rect class="bxo" x="150" y="252" width="204" height="16"/><text class="mono s ok" x="360" y="264">0.68</text>
<text class="s" x="20" y="290">ruler present</text>
<rect class="bx" x="150" y="278" width="66" height="16"/><text class="mono s m" x="222" y="290">0.22</text>
<line class="lw dash" x1="300" y1="216" x2="300" y2="300"/>
<text class="s wa" x="306" y="304">0.5 = random</text>
</svg>
<figcaption>A CAV is the direction separating concept images from others; the TCAV score is the share of class images whose score rises along it (example numbers shown).</figcaption>
</figure>

## 8. Which map can you trust? Evaluation

An attribution is a claim, so it needs a test. The ones that matter in practice:

- **Sanity checks** ([Adebayo et al. 2018](https://papers.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf)): model-parameter randomization and data randomization. If the map does not change, the method is not explaining the model.
- **Faithfulness by deletion**: AOPC ([Samek et al., arXiv:1509.06321](https://arxiv.org/abs/1509.06321)) perturbs the highest-attributed pixels first and measures the drop in confidence, then integrates the curve. ROAR ([Hooker et al., NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Paper.pdf)) removes the top-k features, *retrains*, and measures the accuracy drop. Its finding is sobering: many popular methods are no better than random attribution, and only ensemble-style methods such as VarGrad and SmoothGrad-Squared clearly beat it.
- **Localization**: the pointing game (does the maximum of the map fall inside the annotated box?) measures agreement with where the object is, not with what the model used.
- **Agreement between methods**: Grad-CAM plus occlusion, or Grad-CAM plus Integrated Gradients. Two independent methods pointing at the same region is much stronger evidence than one beautiful heat map.

The practical checklist before showing a map to anyone:

1. Name the method, the layer, the baseline or patch size, and whether it is class-specific.
2. Run it on a batch, not one image, and look at the distribution of where the mass lands.
3. Run the weight-randomization check for any new method.
4. Cross-check with a second method before drawing a conclusion.

## 9. Debugging playbook

- **Accuracy suspiciously high** → Grad-CAM a batch of correct predictions. If the heat maps cluster on rulers, watermarks or the dermoscope vignette, the model learned a shortcut, and the fix is data-side (crop, diversify, augment).
- **Wrong prediction on an image you expected right** → compare Grad-CAM with occlusion. Both on the background means a shortcut; both on the lesion means the model looked right and still erred, which is a different bug.
- **One class underperforms** → feature visualization or nearest training images for the units that fire most for that class; if two classes look the same to the model, it needs harder negatives or more data.
- **"Can you prove it is not using skin tone / the ruler?"** → TCAV with that concept, plus a random-CAV significance test.
- **Stakeholder asks why** → a Grad-CAM overlay and a TCAV sentence, never a pixel map alone.

The Clever Hans story is the cautionary tale: the wolf/husky classifier that learned snow. A region map would have caught it in minutes; accuracy never would.

## Recall

1. What does a saliency map compute, and why is it noisy?
2. How do deconvnet, guided backprop and plain gradient differ at a ReLU?
3. How do SmoothGrad and Integrated Gradients each reduce noise, and what axiom does IG add?
4. What are the three steps of the Grad-CAM recipe, and what is its resolution limitation?
5. Why is occlusion a good sanity check, and what does it cost?
6. Why is a ViT attention map not an attribution, and what should you use instead?
7. How is a CAV built, and what does a TCAV score of 0.79 mean?
8. What did the sanity-check paper show about guided backprop?

<details><summary>Answers</summary>

1. The absolute gradient of the class score with respect to each input pixel, maxed over RGB channels. Gradients are local first-order quantities, so each pixel is a noisy estimate of a broader, correlated pattern.
2. Plain gradient passes `g` where the input is positive. Deconvnet passes `g` where the incoming gradient is positive, ignoring the input. Guided backprop requires both `g > 0` and `x > 0`.
3. SmoothGrad averages maps over many noisy copies so speckle cancels. IG averages gradients along a path from a baseline to the input and multiplies by `(x − baseline)`; it satisfies completeness/sensitivity and implementation invariance.
4. (1) Global-average-pool the class gradient over each feature map to get one weight per channel; (2) weighted sum of the maps, then ReLU; (3) upscale and overlay. The 7×7 grid of the last layer makes it coarse.
5. It needs no gradients or internals, so it cannot be fooled by a misleading backward pass: if covering a region destroys the score, the region was used. It costs one forward pass per patch position, 625 for a 224 image with a 32 patch and stride 8.
6. Attention rows are mixing proportions; later layers can discard what a head attended to. Use Attention Rollout, transformer relevance propagation, or Grad-CAM on the patch tokens.
7. Collect images with and without the concept, take activations at a layer, fit a linear classifier; the normal vector of its boundary is the CAV. A TCAV score of 0.79 means 79% of the class images get a positive directional derivative along that direction (0.5 is random).
8. Guided backprop's maps barely changed when the trained weights were randomized, so they mostly reflect edges of the input, not the model's learned reasoning.

</details>

## Sources

- Simonyan, Vedaldi, Zisserman. *Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps.* arXiv:1312.6034. https://arxiv.org/abs/1312.6034
- Zeiler, Fergus. *Visualizing and Understanding Convolutional Networks.* arXiv:1311.2901. https://arxiv.org/abs/1311.2901
- Springenberg et al. *Striving for Simplicity: The All Convolutional Net.* arXiv:1412.6806. https://arxiv.org/abs/1412.6806
- Bach et al. *On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation.* PLOS ONE 2015. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0130140
- Shrikumar et al. *Learning Important Features Through Propagating Activation Differences.* PMLR 2017. http://proceedings.mlr.press/v70/shrikumar17a/shrikumar17a.pdf
- Smilkov et al. *SmoothGrad: removing noise by adding noise.* arXiv:1706.03825. https://arxiv.org/abs/1706.03825
- Sundararajan et al. *Axiomatic Attribution for Deep Networks.* PMLR 2017. https://proceedings.mlr.press/v70/sundararajan17a/sundararajan17a.pdf
- Sturmfels et al. *Visualizing the Impact of Feature Attribution Baselines.* Distill 2020. https://distill.pub/2020/attribution-baselines
- Zhou et al. *Learning Deep Features for Discriminative Localization.* CVPR 2016. http://cnnlocalization.csail.mit.edu/Zhou_Learning_Deep_Features_CVPR_2016_paper.pdf
- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* arXiv:1610.02391. https://arxiv.org/abs/1610.02391
- Chattopadhyay et al. *Grad-CAM++.* arXiv:1710.11063. https://arxiv.org/abs/1710.11063
- Wang et al. *Score-CAM.* CVPRW 2020. https://openaccess.thecvf.com/content_CVPRW_2020/papers/w1/Wang_Score-CAM_Score-Weighted_Visual_Explanations_for_Convolutional_Neural_Networks_CVPRW_2020_paper.pdf
- Draelos, Carin. *Use HiResCAM instead of Grad-CAM for faithful explanations.* arXiv:2011.08891. https://arxiv.org/abs/2011.08891
- Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018. https://papers.neurips.cc/paper_files/paper/2018/file/294a8ed24b1ad22ec2e7efea049b8737-Paper.pdf
- Samek et al. *Evaluating the Visualization of What a Deep Neural Network Has Learned.* arXiv:1509.06321. https://arxiv.org/abs/1509.06321
- Hooker et al. *A Benchmark for Interpretability Methods in Deep Neural Networks.* NeurIPS 2019. https://proceedings.neurips.cc/paper_files/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Paper.pdf
- Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* arXiv:2010.11929. https://arxiv.org/abs/2010.11929
- Abnar, Zuidema. *Quantifying Attention Flow in Transformers.* arXiv:2005.00928. https://arxiv.org/abs/2005.00928
- Chefer et al. *Transformer Interpretability Beyond Attention Visualization.* arXiv:2103.15679. https://arxiv.org/abs/2103.15679
- Raghu et al. *Do Vision Transformers See Like Convolutional Neural Networks?* NeurIPS 2021. https://proceedings.neurips.cc/paper_files/paper/2021/file/652cf38361a209088302ba2b8b7f51e0-Paper.pdf
- Jain, Wallace. *Attention is not Explanation.* NAACL 2019. https://aclanthology.org/N19-1357.pdf
- Kim et al. *Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV).* ICML 2018. https://proceedings.mlr.press/v80/kim18d.html
- Olah et al. *Feature Visualization.* Distill 2017. https://distill.pub/2017/feature-visualization
- Ribeiro et al. *"Why Should I Trust You?": LIME.* KDD 2016. https://dl.acm.org/doi/10.1145/2939672.2939778
- Lundberg, Lee. *A Unified Approach to Interpreting Model Predictions (SHAP).* NeurIPS 2017. https://papers.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf
