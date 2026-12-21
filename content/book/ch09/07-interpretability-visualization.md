# Interpretability & Visualization

*Grad-CAM · Saliency · Feature Viz · TCAV · Attention Maps*

## Idea
A model can be right for the wrong reason (a ruler, not the lesion). Interpretability tools show what the model actually looks at, so you can trust it or catch it cheating.

## Picture
```mermaid
flowchart TD
    accTitle: Interpretability & Visualization
    accDescr: Flowchart: Prediction: melanoma 0.94 but what did it look at?; Saliency map input gradient, noisy; SmoothGrad, Integrated Gradients cleaner pixel attribution; Grad-CAM weighted ...
  A["Prediction: melanoma 0.94<br/>but what did it look at?"] --> B["Saliency map<br/>input gradient, noisy"]
  B --> C["SmoothGrad, Integrated Gradients<br/>cleaner pixel attribution"]
  A --> D["Grad-CAM<br/>weighted last conv maps, regions"]
  A --> E["Occlusion<br/>cover patches, watch confidence"]
  A --> F["Feature visualization<br/>what a neuron wants to see"]
  A --> G["TCAV<br/>human concept importance"]
  A --> H["ViT attention maps"]
  D --> I["Cross-check two methods<br/>sanity checks"]
  E --> I
  I --> J["Trust the model or fix the data"]
```

**TL;DR:** CNN makes prediction — but *what did it look at?* Build interpretability from scratch: start with single pixel's gradient, construct saliency maps, discover why they're noisy, fix with SmoothGrad and Integrated Gradients, graduate to Grad-CAM spatial heatmaps. Use occlusion sensitivity as brute-force sanity check, peer inside neurons with feature visualization, test human-defined concepts with TCAV, examine attention maps in Vision Transformers. Running example: debugging skin-lesion classifier that's suspiciously good — because interpretability isn't decoration. It's difference between model that works and model that *cheats*. For model-agnostic methods (SHAP, LIME, counterfactuals), see Chapter 18.

Treated interpretability as afterthought for too long. Train model, check accuracy, glance at confusion matrix, move on. Model said "malignant." Score 0.94. Good enough? Then saw Grad-CAM heatmap of one "best" model — hotspot was on ruler in corner of dermoscopy image. Not lesion. Ruler. Model learned rulers appear more often in images dermatologists thought worth measuring — measuring correlates with malignancy. 94% accuracy was a lie.

Changed how I think about every model. Interpretability isn't nice-to-have academic exercise. Only way to know whether model learned right thing or convenient thing. Tools in this section = X-ray machine for X-ray machines — look inside network, see what it actually learned.

## The Question Every Model Must Answer

Trained CNN to classify skin lesions from dermoscopy images. Hits 96% accuracy on test set. Stakeholder — dermatologist with 20 years experience — asks one question: *"What is model looking at when it says melanoma?"* Can't answer that → model doesn't ship. Not because dermatologist is difficult — model achieving 96% by detecting rulers, color cards, or ink marks is *worse* than no model. Gives confident wrong answers on images without those artifacts. In medicine, confident wrong answers kill people.

Problem interpretability tools solve: take billions of multiplications inside network, produce something human can look at and say "Yes, focusing on lesion border irregularity" or "No, focusing on hair follicles."

Call our skin-lesion classifier **DermNet** throughout — ResNet-50 fine-tuned on 25,000 dermoscopy images across 7 lesion types. Every technique applied to DermNet, so you see each tool doing real work on same model.

## Saliency Maps — The Simplest Window

Most basic question about neural network's decision: *"Which input pixels, if wiggled slightly, would change output most?"* Precise mathematical answer — gradient of output with respect to input.

Concrete with DermNet: feed dermoscopy image. Network outputs score for each of 7 lesion classes. Pick predicted class — say, melanoma — ask PyTorch to compute how score changes if we nudge each of 224×224×3 = 150,528 input values by tiny amount. Gradient magnitude tells sensitivity to that pixel.

```python
tensor.requires_grad_(True)
output = model(tensor)
score = output[0, predicted_class]
score.backward()

# Each pixel now has a gradient — take absolute value, collapse RGB channels
saliency = tensor.grad.data.abs().squeeze()   # [3, 224, 224]
saliency, _ = saliency.max(dim=0)             # [224, 224]
```

Gives us **saliency map** — pixel-level heat map of sensitivity. Term introduced by Simonyan et al. (2013), one of oldest neural network visualization techniques still in use. Idea: pixels with large gradients = ones model "cares about" most.

Catch: raw saliency map is noisy. Speckled. Individual pixels light up like static on old TV. Map doesn't show clean regions — scattered bright dots everywhere. Hard to tell if model looks at lesion or at image sensor noise.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Forward pass: input image of shape 1 by 3 by 224 by 224 goes through DermNet to 7 class scores; pick the melanoma score. Backward pass gives a gradient of shape 3 by 224 by 224; take absolute value and max over RGB to get a 224 by 224 saliency map, which is noisy."><title>Forward pass: input image of shape 1 by 3 by 224 by 224 goes through DermNet to 7 class scores; pick the melanoma score. Backward pass gives a gradient of shape 3 by 224 by 224; take absolute value and max over RGB to get a 224 by 224 saliency map, which is noisy.</title><desc>One forward and one backward pass give a gradient for every input value; collapsing RGB gives a 224×224 map, but it looks like static.</desc>
<defs><marker id="b0907a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0907b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">forward</text>
<rect class="bx" x="20" y="30" width="130" height="36" rx="4"/><text class="s" x="85" y="53" text-anchor="middle">input image</text>
<rect class="bx" x="175" y="30" width="130" height="36" rx="4"/><text class="s" x="240" y="53" text-anchor="middle">DermNet</text>
<rect class="bxa" x="330" y="30" width="130" height="36" rx="4"/><text class="s" x="395" y="53" text-anchor="middle">melanoma score</text>
<path class="ln" d="M150,48 H173" marker-end="url(#b0907a)"/>
<path class="ln" d="M305,48 H328" marker-end="url(#b0907a)"/>
<text class="mono s m" x="85" y="84" text-anchor="middle">(1,3,224,224)</text>
<text class="mono s m" x="240" y="84" text-anchor="middle">(1, 7) scores</text>
<text class="mono s m" x="395" y="84" text-anchor="middle">one number</text>
<path class="la dash" d="M395,92 V140" marker-end="url(#b0907b)"/>
<text class="s ac" x="403" y="120">backward()</text>
<rect class="bxa" x="330" y="142" width="130" height="36" rx="4"/><text class="s" x="395" y="165" text-anchor="middle">input grad</text>
<rect class="bx" x="175" y="142" width="130" height="36" rx="4"/><text class="s" x="240" y="165" text-anchor="middle">abs, max RGB</text>
<rect class="bxw" x="20" y="142" width="130" height="36" rx="4"/><text class="s" x="85" y="165" text-anchor="middle">saliency map</text>
<path class="la" d="M330,160 H307" marker-end="url(#b0907b)"/>
<path class="la" d="M175,160 H152" marker-end="url(#b0907b)"/>
<text class="mono s m" x="395" y="196" text-anchor="middle">(3,224,224)</text>
<text class="mono s m" x="240" y="196" text-anchor="middle">3 → 1 channel</text>
<text class="mono s m" x="85" y="196" text-anchor="middle">(224,224)</text>
<text class="s wa" x="85" y="222" text-anchor="middle">noisy specks</text>
<text class="s m" x="175" y="222">150,528 input values, one grad each</text>
</svg>
<figcaption>One forward and one backward pass give a gradient for every input value; collapsing RGB gives a 224×224 map, but it looks like static.</figcaption>
</figure>

Not a bug. Fundamental limitation. Gradients are *local* — tell what happens if you move single pixel by infinitesimal amount, holding everything else fixed. Real features span many pixels; gradient at any one pixel = noisy estimate of broader pattern.

## Fixing the Noise — SmoothGrad and Integrated Gradients

Noisy saliency map frustrating, but underlying idea — use gradients to measure importance — is sound. Noise is problem, not principle. Two techniques fix it differently; understanding both matters because they reveal different things about model.

**SmoothGrad** takes brute-force approach. Instead of one saliency map, compute fifty. Each time, add small random Gaussian noise to input before computing gradients. Average all fifty maps. Noise differs each time so speckle averages out, but consistent signal — regions model truly depends on — survives.

```python
import torch

def smooth_grad(model, tensor, target_class, n_samples=50, noise_level=0.15):
    mean_grad = torch.zeros_like(tensor)
    for _ in range(n_samples):
        noisy = tensor + noise_level * torch.randn_like(tensor)
        noisy.requires_grad_(True)
        score = model(noisy)[0, target_class]
        score.backward()
        mean_grad += noisy.grad.data.abs()
    return (mean_grad / n_samples).squeeze().max(dim=0).values
```

Improvement dramatic. Where vanilla map was speckled static, SmoothGrad produces coherent interpretable regions. For DermNet, smoothed map clearly highlights lesion boundary — exactly where dermatologists look for irregularity.

**Integrated Gradients** (Sundararajan et al., 2017) takes more principled approach. Instead of adding noise, asks: "What's path from nothing to this image, how much does each pixel contribute along that path?" Starts with **baseline** — typically black image (all zeros) — interpolates in small steps toward actual input. At each step, computes gradient. Final attribution per pixel = average gradient across all steps × difference between input and baseline.

Why bother? Integrated Gradients satisfies two axioms raw gradients don't. **Sensitivity**: if feature matters to prediction, gets non-zero attribution. **Implementation invariance**: two networks with identical outputs always get identical attributions, regardless of internal architecture. These properties matter when you need to trust explanations, not approximate them.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left, SmoothGrad: 50 noisy copies of the input give 50 gradient maps, and their mean is a clean map. Right, Integrated Gradients: images step from a baseline at alpha 0 to the input at alpha 1, a gradient is taken at each step, and the mean gradient times input minus baseline is the attribution."><title>Left, SmoothGrad: 50 noisy copies of the input give 50 gradient maps, and their mean is a clean map. Right, Integrated Gradients: images step from a baseline at alpha 0 to the input at alpha 1, a gradient is taken at each step, and the mean gradient times input minus baseline is the attribution.</title><desc>SmoothGrad averages over noisy copies; Integrated Gradients averages gradients along a path from a baseline to the input.</desc>
<defs><marker id="b0907c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0907d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">SmoothGrad</text>
<rect class="bx" x="42" y="54" width="50" height="50"/><rect class="bx" x="36" y="48" width="50" height="50"/><rect class="bx" x="30" y="42" width="50" height="50"/>
<text class="s" x="104" y="66">x + noise</text><text class="s m" x="104" y="84">× 50 copies</text>
<path class="ln" d="M60,108 V128" marker-end="url(#b0907c)"/>
<rect class="bxw" x="42" y="144" width="50" height="50"/><rect class="bxw" x="36" y="138" width="50" height="50"/><rect class="bxw" x="30" y="132" width="50" height="50"/>
<text class="s" x="104" y="156">50 grad maps</text><text class="s wa" x="104" y="174">each noisy</text>
<path class="lo" d="M60,198 V218" marker-end="url(#b0907d)"/>
<rect class="bxo" x="20" y="222" width="200" height="36" rx="4"/><text class="s" x="120" y="245" text-anchor="middle">mean → clean map</text>
<text class="s m" x="20" y="280">speckle cancels, signal stays</text>
<line class="gr" x1="236" y1="12" x2="236" y2="290"/>
<text class="h" x="250" y="24">Integrated Gradients</text>
<text class="s m" x="250" y="46">baseline</text><text class="s m" x="466" y="46" text-anchor="end">input</text>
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
<text class="s" x="250" y="128">α steps along the path</text>
<path class="ln" d="M271,134 V150 M313,134 V150 M355,134 V150 M397,134 V150 M439,134 V150"/>
<path class="ln" d="M256,150 H454"/>
<path class="ln" d="M355,150 V168" marker-end="url(#b0907c)"/>
<rect class="bx" x="256" y="170" width="198" height="30" rx="4"/><text class="s" x="355" y="190" text-anchor="middle">gradient at each step</text>
<path class="lo" d="M355,200 V218" marker-end="url(#b0907d)"/>
<rect class="bxo" x="250" y="222" width="216" height="36" rx="4"/><text class="mono s" x="358" y="245" text-anchor="middle">mean × (x − base)</text>
<text class="s wa" x="250" y="280">baseline choice changes it</text>
</svg>
<figcaption>SmoothGrad averages over noisy copies; Integrated Gradients averages gradients along a path from a baseline to the input.</figcaption>
</figure>

#### The Baseline Trap

Integrated Gradients requires baseline — "nothing" you interpolate from. Black image works for natural photos, but medical imaging where black regions carry meaning (dark background in X-rays) → black baseline produces misleading attributions. For dermoscopy, per-channel dataset mean as baseline gives more reliable results. Baseline choice not minor detail — can completely change explanation.

## Grad-CAM — From Pixels to Regions

Saliency maps, even smoothed varieties, answer at pixel level. But dermatologist asking "what is model looking at?" doesn't want to hear about pixel (147, 203). Wants "irregular border in upper-left quadrant." Need to zoom out from pixels to regions.

**Gradient-weighted Class Activation Mapping** — Grad-CAM — single most important interpretability tool in CNN practitioner's toolkit. Selvaraju et al. (2017), became default visualization method for good reason: fast, works on any CNN without modification, produces class-specific heatmaps matching human intuition about what model should look at.

Core insight: deep inside CNN, last convolutional layer produces stack of **feature maps** — 2,048 in ResNet-50, each a 7×7 spatial grid. Each feature map responds to different learned pattern: one fires on irregular borders, another on brown pigment, another on particular texture. Maps still carry spatial information — know *where* pattern occurred — but semantically rich enough to relate to specific classes.

Grad-CAM figures out which of those 2,048 feature maps matter for target class via gradients. Backpropagate target class score; for each feature map, compute average gradient across all spatial positions. Average becomes **importance weight** for that channel. Multiply each feature map by weight, sum all up, pass through ReLU (only care about features that *positively* influence class) → 7×7 heatmap of which spatial regions mattered most. Upscale to 224×224, overlay on original image → see exactly where model was looking.

```python
import torch
import torch.nn.functional as F

# Hook into the last conv layer to capture activations and gradients
activations, gradients = {}, {}

def save_act(module, inp, out):
    activations['val'] = out.detach()

def save_grad(module, grad_in, grad_out):
    gradients['val'] = grad_out[0].detach()

target_layer = model.layer4[-1]
target_layer.register_forward_hook(save_act)
target_layer.register_full_backward_hook(save_grad)

# Forward pass, then backprop the target class
output = model(tensor)
model.zero_grad()
output[0, target_class].backward()

# The Grad-CAM recipe:
# 1) Global average pool the gradients → one weight per channel
weights = gradients['val'].mean(dim=[2, 3], keepdim=True)

# 2) Weighted sum of feature maps, then ReLU
cam = (weights * activations['val']).sum(dim=1, keepdim=True)
cam = F.relu(cam)

# 3) Upscale to input size
cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
cam = cam.squeeze().numpy()
cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Grad-CAM shapes for ResNet-50. Activations and gradients from layer4 are both 2048 by 7 by 7. Mean of gradients over the 7 by 7 grid gives 2048 weights. Weighted sum over channels gives one 7 by 7 map, then ReLU, then upscale to 224 by 224."><title>Grad-CAM shapes for ResNet-50. Activations and gradients from layer4 are both 2048 by 7 by 7. Mean of gradients over the 7 by 7 grid gives 2048 weights. Weighted sum over channels gives one 7 by 7 map, then ReLU, then upscale to 224 by 224.</title><desc>Gradients say how much each of the 2,048 channels helps the class; the weighted sum of the 7×7 maps is the heatmap, then it is upscaled.</desc>
<defs><marker id="b0907e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0907f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">hooks on model.layer4[-1]</text>
<rect class="bx" x="20" y="34" width="200" height="40" rx="4"/><text class="s" x="120" y="52" text-anchor="middle">activations A</text><text class="mono s m" x="120" y="68" text-anchor="middle">(2048, 7, 7)</text>
<rect class="bx" x="260" y="34" width="200" height="40" rx="4"/><text class="s" x="360" y="52" text-anchor="middle">gradients of score</text><text class="mono s m" x="360" y="68" text-anchor="middle">(2048, 7, 7)</text>
<path class="ln" d="M360,74 V94" marker-end="url(#b0907e)"/>
<rect class="bxa" x="260" y="96" width="200" height="40" rx="4"/><text class="s" x="360" y="114" text-anchor="middle">mean over 7×7</text><text class="mono s m" x="360" y="130" text-anchor="middle">w: (2048, 1, 1)</text>
<path class="la" d="M120,74 V160 H178" marker-end="url(#b0907f)"/>
<path class="la" d="M360,136 V160 H302" marker-end="url(#b0907f)"/>
<rect class="bxa" x="180" y="144" width="120" height="40" rx="4"/><text class="s" x="240" y="162" text-anchor="middle">Σ w × A</text><text class="mono s m" x="240" y="178" text-anchor="middle">(1, 7, 7)</text>
<path class="la" d="M240,184 V202" marker-end="url(#b0907f)"/>
<rect class="bx" x="180" y="204" width="120" height="30" rx="4"/><text class="s" x="240" y="224" text-anchor="middle">ReLU</text>
<path class="la" d="M240,234 V250" marker-end="url(#b0907f)"/>
<rect class="bxo" x="140" y="252" width="200" height="40" rx="4"/><text class="s" x="240" y="270" text-anchor="middle">upscale, overlay</text><text class="mono s m" x="240" y="286" text-anchor="middle">(224, 224)</text>
<text class="s m" x="20" y="200">one weight per</text>
<text class="s m" x="20" y="216">channel: how much</text>
<text class="s m" x="20" y="232">it helps the class</text>
<text class="s wa" x="356" y="220">only 7×7:</text>
<text class="s wa" x="356" y="236">coarse regions</text>
</svg>
<figcaption>Gradients say how much each of the 2,048 channels helps the class; the weighted sum of the 7×7 maps is the heatmap, then it is upscaled.</figcaption>
</figure>

Ran this on DermNet's melanoma predictions — story immediately clear. Correctly diagnosed images: heatmap over lesion, specifically over asymmetric borders and color variegation (textbook dermoscopic features). "Ruler images" that fooled me: heatmap firmly on measurement artifact. Two minutes of Grad-CAM revealed what week of metric-staring missed.

Variant: **Grad-CAM++** uses second-order gradients for better localization when multiple instances of same object in one image. In practice, vanilla Grad-CAM sufficient for most debugging workflows.

Grad-CAM limitation: resolution. 7×7 grid means heatmap inherently coarse — can tell "upper-left quadrant" but not "this specific cluster of 20 pixels." Need pixel-level attribution? Back to Integrated Gradients or methods below.

## Occlusion Sensitivity — The Brute-Force Sanity Check

All methods so far rely on gradients — peek inside model's computational graph. Occlusion sensitivity does something refreshingly dumb: cover up part of image, check if model's confidence drops.

Slide grey square across DermNet's input, one position at a time. Each position: run partially occluded image through network, record confidence for target class. Where confidence drops most = region carrying most important information. No hooks, no gradients, no assumptions about model internals.

```python
import numpy as np

def occlusion_map(model, img_tensor, target_class, patch=32, stride=8):
    _, _, H, W = img_tensor.shape
    base = model(img_tensor).softmax(1)[0, target_class].item()
    heatmap = np.zeros((H, W))
    count = np.zeros((H, W))

    for y in range(0, H - patch + 1, stride):
        for x in range(0, W - patch + 1, stride):
            masked = img_tensor.clone()
            masked[:, :, y:y+patch, x:x+patch] = 0.5
            score = model(masked).softmax(1)[0, target_class].item()
            heatmap[y:y+patch, x:x+patch] += (base - score)
            count[y:y+patch, x:x+patch] += 1
    return heatmap / np.maximum(count, 1)
```

Appeal: method is **model-agnostic**. Works on CNNs, transformers, even model behind API where you only get predictions. No weight access needed — model treated as pure black box.

Cost: speed. 224×224 image with 32×32 patch, stride 8 → 625 forward passes per image. Fine for inspecting handful of suspicious predictions. Impractical for large-scale analysis — why Grad-CAM (one forward + one backward pass) remains default for routine work.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A grey 32 by 32 patch slides over the 224 by 224 image in steps of 8 pixels. At each position the model runs again and the drop in confidence is recorded. The map is high where covering hurts, over the lesion. Grad-CAM needs one forward and one backward pass; occlusion needs one forward pass per position, hundreds in all."><title>A grey 32 by 32 patch slides over the 224 by 224 image in steps of 8 pixels. At each position the model runs again and the drop in confidence is recorded. The map is high where covering hurts, over the lesion. Grad-CAM needs one forward and one backward pass; occlusion needs one forward pass per position, hundreds in all.</title><desc>Occlusion needs no gradients: cover a spot, rerun, and see how much the score falls, at the cost of hundreds of forward passes.</desc>
<defs><marker id="b0907g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Slide a patch</text>
<rect class="bx" x="20" y="40" width="140" height="140"/>
<ellipse class="bx" cx="100" cy="116" rx="34" ry="26"/>
<text class="s m" x="100" y="120" text-anchor="middle">lesion</text>
<rect class="fm" x="20" y="40" width="20" height="20"/>
<rect class="ln dash" x="25" y="40" width="20" height="20"/>
<path class="ln" d="M40,70 H58" marker-end="url(#b0907g)"/>
<text class="s m" x="62" y="74">stride 8</text>
<text class="s" x="20" y="200">patch 32×32</text>
<text class="s m" x="20" y="216">image 224×224</text>
<path class="ln" d="M166,110 H198" marker-end="url(#b0907g)"/>
<rect class="bx" x="200" y="88" width="96" height="44" rx="4"/><text class="s" x="248" y="106" text-anchor="middle">model</text><text class="s m" x="248" y="124" text-anchor="middle">each step</text>
<path class="ln" d="M296,110 H318" marker-end="url(#b0907g)"/>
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
<rect class="bxw" x="384" y="260" width="6" height="14"/>
<rect class="bxw" x="393" y="260" width="6" height="14"/>
<rect class="bxw" x="402" y="260" width="6" height="14"/>
<rect class="bxw" x="411" y="260" width="6" height="14"/>
<text class="s wa" x="20" y="292">one forward pass per position: hundreds per image</text>
</svg>
<figcaption>Occlusion needs no gradients: cover a spot, rerun, and see how much the score falls, at the cost of hundreds of forward passes.</figcaption>
</figure>

Why occlusion still matters: when Grad-CAM and occlusion agree — both highlight same region — confidence that model genuinely uses that region goes way up. Gradient-based methods can sometimes mislead (more later), but occlusion can't lie. Covering region tanks prediction → that region *was* carrying signal. Period.

#### Cross-Reference

For model-agnostic explanation methods (SHAP, LIME, PDP, counterfactuals), see Chapter 18: DL Interpretability Methods — covers these techniques comprehensively across all model types.

## Feature Visualization — What Neurons Dream About

Everything so far: explaining specific prediction ("Why melanoma for *this* image?"). Feature visualization asks different question: "What has this neuron *learned to recognize*, across all images?"

Technique, popularized by Chris Olah (2017 Distill article), is **activation maximization**. Pick neuron — say, channel 137 in ResNet-50's layer3. Start with random noise image. Use gradient ascent (maximizing, not minimizing) to iteratively modify image so neuron fires as strongly as possible. After few hundred iterations, resulting image shows what neuron "wants to see."

Results striking. Early-layer neurons dream of edges and color gradients — expected from Gabor-like filters. Mid-layer neurons produce textures: honeycomb, fur, scales, repeating geometric motifs. Deep-layer neurons produce recognizable objects/parts — eyes, wheels, dog faces — though often surreal, like hallucination. Not coincidence:

Google's **DeepDream** built on exactly this technique — run activation maximization on entire image rather than noise, network's learned features amplified into psychedelic eye-covered landscapes that went viral in 2015.

Without regularization, activation-maximized images look like high-frequency noise that happens to excite neuron. Adding jitter (random shift by few pixels each step), small rotations, and penalizing high-frequency patterns produces more natural, interpretable images. Regularization isn't cosmetic — acts as prior for "images that actually occur in real world."

For DermNet, feature visualization revealed something interesting. Several deep neurons learned to respond to specific dermoscopic patterns — blue-white structures, pigment network, regression areas — corresponding almost exactly to features dermatologists trained to look for. Reassuring. But other neurons clearly learned to respond to circular border of dermoscope itself — fire whenever they see characteristic dark vignette, regardless of lesion inside. Kind of insight no accuracy metric would reveal.

## Concept Activation Vectors — Thinking in Human Terms

Feature visualization shows what neurons respond to, but interpreting dream-like images requires guesswork. **Testing with Concept Activation Vectors** — TCAV (Kim et al., 2018) — flips script. Instead of "what does this neuron represent?", asks "how important is *this human-defined concept* to model's prediction?"

Mechanism: pick concept — say, "irregular border." Collect images that exhibit irregular borders and set that don't. Pass both through network, extract activations from chosen layer. Train simple linear classifier (logistic regression or linear SVM) to separate "has irregular border" from "doesn't." Normal vector of classifier's decision boundary becomes **Concept Activation Vector** — direction in activation space corresponding to your concept.

TCAV score answers: "For images model classifies as melanoma, what fraction get *higher* melanoma score when activations nudged in 'irregular border' direction?" Score 0.85 → model strongly influenced by border irregularity for melanoma. Score 0.50 (random) → concept doesn't matter. Test "ruler present" and get high TCAV score → caught model using shortcut.

TCAV's power: speaks language of domain experts. Instead of showing dermatologist heatmap asking "does this look right?", say: "Model's melanoma predictions 82% influenced by border irregularity, 74% by color variegation, 15% by ruler presence." Conversation clinician can engage with.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Top: in activation space, images with the concept and images without it are split by a linear boundary; the concept activation vector points across it toward the concept. Bottom: TCAV scores for melanoma: irregular border 0.82, color variegation 0.74, ruler present 0.15, against a random level of 0.5."><title>Top: in activation space, images with the concept and images without it are split by a linear boundary; the concept activation vector points across it toward the concept. Bottom: TCAV scores for melanoma: irregular border 0.82, color variegation 0.74, ruler present 0.15, against a random level of 0.5.</title><desc>A CAV is the direction that separates concept images from others; the TCAV score says how often moving along it raises the class score.</desc>
<defs><marker id="b0907h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="200" height="166"/>
<line class="ln dash" x1="50" y1="30" x2="216" y2="196"/>
<circle class="fo" cx="180" cy="50" r="4"/><circle class="fo" cx="200" cy="70" r="4"/><circle class="fo" cx="150" cy="60" r="4"/><circle class="fo" cx="205" cy="110" r="4"/><circle class="fo" cx="190" cy="90" r="4"/><circle class="fo" cx="175" cy="125" r="4"/>
<circle class="fm" cx="40" cy="180" r="4"/><circle class="fm" cx="60" cy="120" r="4"/><circle class="fm" cx="70" cy="170" r="4"/><circle class="fm" cx="90" cy="140" r="4"/><circle class="fm" cx="100" cy="175" r="4"/><circle class="fm" cx="130" cy="182" r="4"/><circle class="fm" cx="45" cy="80" r="4"/>
<path class="la" d="M100,80 L126,54" marker-end="url(#b0907h)"/>
<text class="s ac" x="98" y="50">CAV</text>
<circle class="fo" cx="244" cy="40" r="4"/><text class="s" x="254" y="44">has concept</text>
<circle class="fm" cx="244" cy="60" r="4"/><text class="s" x="254" y="64">does not</text>
<text class="s" x="238" y="94">1 take layer activations</text>
<text class="s" x="238" y="114">2 fit a linear boundary</text>
<text class="s" x="238" y="134">3 CAV = its normal</text>
<text class="s" x="238" y="154">4 TCAV = share of melanoma</text>
<text class="s" x="238" y="170">  images whose score rises</text>
<text class="s" x="238" y="186">  along the CAV</text>
<line class="gr" x1="20" y1="208" x2="460" y2="208"/>
<text class="s" x="20" y="238">irregular border</text>
<rect class="bxo" x="150" y="226" width="246" height="16"/><text class="mono s ok" x="402" y="238">0.82</text>
<text class="s" x="20" y="264">color variety</text>
<rect class="bxo" x="150" y="252" width="222" height="16"/><text class="mono s ok" x="378" y="264">0.74</text>
<text class="s" x="20" y="290">ruler present</text>
<rect class="bx" x="150" y="278" width="45" height="16"/><text class="mono s m" x="201" y="290">0.15</text>
<line class="lw dash" x1="300" y1="216" x2="300" y2="300"/>
<text class="s wa" x="306" y="304">0.5 = random</text>
</svg>
<figcaption>A CAV is the direction that separates concept images from others; the TCAV score says how often moving along it raises the class score.</figcaption>
</figure>

## Attention Maps in Vision Transformers

Vision Transformers (ViTs) split images into patches — typically 16×16 pixels — process as sequence with self-attention. Architecture gives interpretability almost free: attention weights right there, telling which patches model attends to.

```python
with torch.no_grad():
    out = vit_model(tensor, output_attentions=True)

# Last layer, all heads, CLS token attending to image patches
attn = out.attentions[-1]               # [batch, heads, patches, patches]
cls_attn = attn[0, :, 0, 1:]           # CLS → image patches, all heads
cls_attn = cls_attn.mean(dim=0)        # average across heads
grid = int(cls_attn.shape[0] ** 0.5)
attn_map = cls_attn.reshape(grid, grid) # spatial map
```

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Last-layer attention has shape batch, heads, tokens, tokens; for a 224 image with 16 pixel patches there are 197 tokens. Take image 0, all heads, the CLS row, and patch columns 1 onward to get heads by 196. Average over heads to get 196 values, reshape to a 14 by 14 map."><title>Last-layer attention has shape batch, heads, tokens, tokens; for a 224 image with 16 pixel patches there are 197 tokens. Take image 0, all heads, the CLS row, and patch columns 1 onward to get heads by 196. Average over heads to get 196 values, reshape to a 14 by 14 map.</title><desc>The [CLS] row of the last attention layer, minus its self entry, averaged over heads and reshaped to 14×14, is the attention map.</desc>
<defs><marker id="b0907i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">224 image, 16×16 patches: 1 CLS + 196 = 197 tokens</text>
<rect class="bx" x="20" y="36" width="260" height="40" rx="4"/><text class="mono s" x="30" y="54">attentions[-1]</text><text class="mono s m" x="30" y="70">(B, heads, 197, 197)</text>
<path class="la" d="M150,76 V94" marker-end="url(#b0907i)"/>
<rect class="bxa" x="20" y="96" width="260" height="40" rx="4"/><text class="mono s" x="30" y="114">[0, :, 0, 1:]</text><text class="mono s m" x="30" y="130">(heads, 196)  CLS row</text>
<path class="la" d="M150,136 V154" marker-end="url(#b0907i)"/>
<rect class="bx" x="20" y="156" width="260" height="40" rx="4"/><text class="mono s" x="30" y="174">.mean(dim=0)</text><text class="mono s m" x="30" y="190">(196,)  avg heads</text>
<path class="la" d="M150,196 V214" marker-end="url(#b0907i)"/>
<rect class="bxo" x="20" y="216" width="260" height="40" rx="4"/><text class="mono s" x="30" y="234">.reshape(14, 14)</text><text class="mono s m" x="30" y="250">map over patches</text>
<path class="la" d="M280,236 H316 V210 H328" marker-end="url(#b0907i)"/>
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

Individual attention heads often show surprisingly clean specialization. In ViT models trained on dermoscopy: heads that consistently attend to lesion borders, heads attending to color patches, heads attending to image center regardless of content. Visualizing heads separately more informative than averaging.

#### Attention ≠ Attribution

Trap worth flagging — comes up in interviews. Attention maps show where model *looks*, not what *causes* prediction. Head might attend strongly to region, but downstream layers might completely ignore that information. For rigorous causal attribution in ViTs, use **Attention Rollout** (multiply attention matrices across all layers to trace information flow from input to output) or apply Grad-CAM to ViT's patch embeddings. Raw single-layer attention is suggestive, not conclusive.

## The Sanity Check That Shook the Field

In 2018, Adebayo et al. published "Sanity Checks for Saliency Maps" — made many people uncomfortable. Experiment devastatingly simple: take trained model, *randomize its weights* (destroying everything learned), re-run saliency method. If explanation changes dramatically → method sensitive to what model learned. If looks roughly same → method showing input image structure, not model's reasoning.

Several popular methods failed. **Guided Backpropagation** — produces visually stunning, sharp explanations — produced nearly identical outputs before and after weight randomization. Effectively performing edge detection on input, no connection to model's decision process. Pretty, but meaningless.

Grad-CAM fared better but not perfectly. Changes when weights randomized (good), but some cases changes smaller than expected. Takeaway: Grad-CAM isn't useless, but **no single attribution method should be trusted in isolation**. Grad-CAM + occlusion agree → confident. Disagree → investigate further.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="Sanity check: run the method on the trained model and on a copy with random weights. A trustworthy method gives a different map for the random model. Guided Backpropagation gives almost the same map, so it only shows edges of the input. Grad-CAM changes, but less than expected."><title>Sanity check: run the method on the trained model and on a copy with random weights. A trustworthy method gives a different map for the random model. Guided Backpropagation gives almost the same map, so it only shows edges of the input. Grad-CAM changes, but less than expected.</title><desc>If randomizing the weights leaves a map unchanged, the map shows the input image, not the model's reasoning.</desc>
<defs><marker id="b0907j" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="150" y="24" text-anchor="middle">trained model</text>
<text class="s m" x="330" y="24" text-anchor="middle">random weights</text>
<text class="s" x="20" y="64">Guided</text><text class="s" x="20" y="80">Backprop</text>
<rect class="bx" x="105" y="36" width="90" height="64"/>
<path class="ln" d="M115,90 Q150,40 185,90 M125,90 Q150,56 175,90"/>
<rect class="bx" x="285" y="36" width="90" height="64"/>
<path class="ln" d="M295,90 Q330,40 365,90 M305,90 Q330,56 355,90"/>
<path class="ln" d="M197,68 H283" marker-end="url(#b0907j)"/>
<text class="s wa" x="392" y="64">same map:</text><text class="s wa" x="392" y="80">just edges</text>
<text class="s" x="20" y="150">Grad-CAM</text>
<rect class="bx" x="105" y="116" width="90" height="64"/>
<ellipse class="fo" cx="150" cy="148" rx="26" ry="18" fill-opacity="0.6"/>
<rect class="bx" x="285" y="116" width="90" height="64"/>
<ellipse class="fm" cx="310" cy="134" rx="14" ry="10" fill-opacity="0.5"/>
<ellipse class="fm" cx="356" cy="164" rx="12" ry="9" fill-opacity="0.5"/>
<path class="ln" d="M197,148 H283" marker-end="url(#b0907j)"/>
<text class="s ok" x="392" y="144">changes:</text><text class="s ok" x="392" y="160">uses model</text>
<line class="gr" x1="20" y1="198" x2="460" y2="198"/>
<text class="s" x="20" y="222">Rule: map must change when weights are random.</text>
<text class="s ac" x="20" y="246">Then cross-check two methods (Grad-CAM +</text>
<text class="s ac" x="20" y="264">occlusion) before you trust either.</text>
</svg>
<figcaption>If randomizing the weights leaves a map unchanged, the map shows the input image, not the model's reasoning.</figcaption>
</figure>

Still use Grad-CAM as first tool. But after Adebayo paper, always corroborate with at least one other method before claiming what model "learned." Extra five minutes has caught problems more than once.

## The Debugging Playbook

These tools aren't decorations for paper figures. Diagnostic instruments. Here's how they fit into real debugging workflow, DermNet as running example.

**Model predicts wrong on image you expected right.** Start with Grad-CAM. Heatmap highlights background instead of lesion → model learned shortcut. Maybe all melanoma training images from one hospital with distinctive skin marker → model learned "skin marker = melanoma." Fix: data-side — diversify sources, augment aggressively, crop irrelevant regions.

**Accuracy suspiciously high.** DermNet hitting 99% should trigger alarm bells, not celebration. Run Grad-CAM on batch of 50–100 correctly classified images. Heatmaps cluster on watermarks, ruler marks, or dermoscope vignette rather than lesion → data leakage. Strip metadata, crop margins, re-evaluate on images from hospital not in training set.

**One class consistently underperforms.** Overall accuracy fine, but "dermatofibroma" keeps confused with "benign keratosis." Run feature visualization on neurons most active for each class. Look similar → model hasn't found discriminative features. Need more training examples of underperforming class, or harder negative mining to force learning subtle differences.

**Stakeholder asks "can you prove it's not using race/skin-tone?"** TCAV question. Define concept "dark skin tone" with example images, compute concept activation vector, check TCAV score for each diagnosis class. Score significantly above 0.5 → model's predictions influenced by skin tone — fairness problem needing fix before deployment.

#### The Clever Hans Problem

Named after horse in 1900s Berlin that appeared to do arithmetic but read trainer's unconscious body language. CNNs do same thing. Famous example: model trained to distinguish wolves from huskies learned to detect *snow in background* — wolves photographed in snow, huskies on grass. Model never learned what wolf looks like. Learned what snow looks like. Grad-CAM would've caught this in minutes. Lesson: never deploy model whose Grad-CAM you haven't checked.

## The Toolbox — Libraries and Practicalities

Don't need to implement Grad-CAM from scratch for production. Ecosystem matured significantly.

**Captum** (Meta) — most comprehensive PyTorch library. Implements Integrated Gradients, Layer Conductance, Grad-CAM, SHAP, dozens more — consistent API where you pass model and input, specify target layer, get attributions back. Includes visualization utilities for publication-quality overlays.

**pytorch-grad-cam** — laser-focused on CAM variants. Only need Grad-CAM, Grad-CAM++, Score-CAM and relatives? Smaller, faster to start. Handles multi-GPU models, works with CNNs and ViTs.

**SHAP and LIME** — model-agnostic explanation libraries covered in Chapter 18. Both work with image models — SHAP via DeepExplainer and superpixel segmentation, LIME via local perturbation — but scope extends beyond vision.

Practical tip: **always run at least two methods on same image before drawing conclusions.** Grad-CAM says "model looking at lesion" but occlusion says "confidence doesn't change when covering lesion" → something wrong. Gradient-based method more likely misleading than brute-force one.

Started with simplest question — "which pixels have largest gradients?" — discovered answer was noisy. Smoothed with SmoothGrad, built principled version with Integrated Gradients. Zoomed out pixels→regions with Grad-CAM, verified trust with brute-force occlusion. Went deeper: peering inside neurons with feature visualization, bridging human concepts to model internals with TCAV, watching ViT attention, learning from Adebayo sanity checks that some explanations less trustworthy than they look.

Next time model hits impressive accuracy, instead of celebrating and shipping — open Grad-CAM, run across batch of predictions, and *look*. Model right for right reasons worth ten models right by accident — only way to tell difference is look under hood.

## Recall
1. What does a saliency map compute, and why is it noisy?
2. How do SmoothGrad and Integrated Gradients each reduce the noise?
3. What are the three steps of the Grad-CAM recipe, and what is its main limitation?
4. Why is occlusion sensitivity a good sanity check, and what does it cost?
5. How does TCAV build a Concept Activation Vector, and what does a TCAV score mean?
6. Why is a ViT attention map not the same as an attribution?
7. What did Adebayo et al.'s "Sanity Checks for Saliency Maps" show?

<details><summary>Answers</summary>

1. The gradient of the class score with respect to each input pixel (absolute value, max over RGB). Gradients are local: they show the effect of moving one pixel by a tiny amount, so each pixel is a noisy estimate of a broader pattern.
2. SmoothGrad averages saliency maps over many noisy copies of the input (e.g. 50), so speckle cancels out. Integrated Gradients averages gradients along a path from a baseline (often black, or the dataset mean) to the input and multiplies by (input − baseline); it satisfies sensitivity and implementation invariance.
3. (1) Global-average-pool the gradients of the target class over each feature map to get one weight per channel; (2) take the weighted sum of feature maps and apply ReLU; (3) upscale to input size. Limitation: the 7×7 grid makes the heatmap coarse.
4. It covers parts of the image and measures the confidence drop, with no gradients or model internals, so it cannot lie about which region carries signal. It needs many forward passes (625 for a 224×224 image, 32×32 patch, stride 8).
5. Collect images with and without a concept, take activations at a layer, and train a linear classifier; the normal vector of its boundary is the CAV. The TCAV score is the fraction of class images whose score rises when activations move in that direction (0.5 means random, high means the concept matters).
6. Attention shows where the model looks, not what causes the prediction; later layers may ignore that information. Use Attention Rollout or Grad-CAM on patch embeddings for causal attribution.
7. Randomizing a trained model's weights barely changed some methods' outputs (e.g. Guided Backpropagation), so those methods showed input structure, not the model's reasoning. No single method should be trusted alone.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [045 — Context Managers — PyTorch's Train, Eval, and No-Grad](../topics/045-context-managers-pytorchs-train-eval-and-no-grad.html)
- [051 — Gradient checking](../topics/051-gradient-checking.html)
- [Plotting: matplotlib → seaborn → plotly](../learn/35-plotting-matplotlib-seaborn-plotly.html)
