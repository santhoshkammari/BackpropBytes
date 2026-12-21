# Image Augmentation

*Invariances · Geometric · Color · CutMix · MixUp · RandAugment · TTA*

## Idea
Augmentation tells the model what should *not* matter. Each transform is a claim that the label survives it, so pick transforms that match your task and your deployment.

## Picture
```mermaid
flowchart LR
    accTitle: Image Augmentation
    accDescr: Flowchart: Training image; Geometric flip, crop, rotate, affine; Color jitter, grayscale; Mixing Cutout, MixUp, CutMix; Normalize, to tensor always last; Model learns invariances; ...
  A["Training image"] --> B["Geometric<br/>flip, crop, rotate, affine"]
  B --> C["Color<br/>jitter, grayscale"]
  C --> D["Mixing<br/>Cutout, MixUp, CutMix"]
  D --> E["Normalize, to tensor<br/>always last"]
  E --> F["Model learns invariances"]
  G["RandAugment N=2, M=9<br/>or TrivialAugment"] -.->|"replaces hand tuning"| C
  H["Detection, segmentation"] -.->|"move boxes and masks too"| B
  F --> I["Test-time augmentation<br/>average several views"]
```

**TL;DR:** Augmentation tells model what *shouldn't* matter. Geometric transforms (flips, crops, rotations) teach spatial invariances. Color transforms handle lighting/camera variation. Real leap: mixing-based methods — Cutout forces redundant features, MixUp smooths decision boundaries by blending images+labels, CutMix gets both benefits by pasting patches. RandAugment replaced expensive policy search with two hyperparameters (N=2, M=9) matching results. Test-Time Augmentation squeezes free accuracy at inference by averaging predictions over multiple views. Single governing question: "Does label survive this transform?"

Treated image augmentation as plumbing for years — throw in random flips, copy-paste pipeline from tutorial, move on. Then spent two weeks debugging medical imaging classifier confidently wrong on every left-right ambiguous case. Culprit? Horizontal flip on chest X-rays, where heart belongs on specific side. Was actively teaching model to ignore most important spatial cue in data.

Data augmentation = applying random transformations to training images so model sees more variation without collecting more data. Idea dates back to LeNet-era handwriting recognition (1990s), but techniques evolved dramatically — from basic flips and rotations to learned augmentation policies and sophisticated image-mixing strategies that sound absurd until you see accuracy gains.

## What Augmentation Actually Teaches a Model

Question seems obvious but has subtlety most miss. Flip cat image horizontally, feed to neural network alongside original — what are you doing? Not creating "new" cat. No additional information in flipped version. You're making statement: *this transformation does not change the label.* Cat facing left and cat facing right = both cats. Encoding **invariance** — symmetry of problem — directly into training process.

Invariance = key to everything that follows. Formally: for some transformation T, you want f(T(x)) = f(x) — output shouldn't change when input is transformed. Flipped cat still cat. Darker stop sign still stop sign. Rotated pathology slide still shows same tissue. Every augmentation = claim about what model should ignore.

Subtlety worth flagging. In classification, want invariance — label shouldn't change. In object detection or segmentation, want something different: **equivariance**. Input shifts right → bounding box shifts right too. Output transforms *predictably* alongside input, not stays fixed. Distinction becomes critical for task-specific pipelines. Conflated these two concepts for years — caused real grief in detection tasks where augmentation pipeline was silently breaking bounding box alignment.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Left: flipping an image does not change the class label. Right: shifting an object moves its bounding box the same way."><title>Left: flipping an image does not change the class label. Right: shifting an object moves its bounding box the same way.</title><desc>Classification wants the output to stay the same; detection wants the box to move with the object.</desc>
<defs><marker id="b0904am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">classify: invariant</text>
<text class="h" x="250" y="22">detect: equivariant</text>
<rect class="bx" x="20" y="40" width="70" height="70"/>
<circle class="bxa" cx="42" cy="75" r="14"/>
<rect class="bx" x="130" y="40" width="70" height="70"/>
<circle class="bxa" cx="178" cy="75" r="14"/>
<path class="ln" d="M94,80 H126" marker-end="url(#b0904am)"/>
<text class="s" x="110" y="70" text-anchor="middle">flip</text>
<text class="s ok" x="55" y="132" text-anchor="middle">apple</text>
<text class="s ok" x="165" y="132" text-anchor="middle">apple</text>
<text class="mono s" x="20" y="170">f(T(x)) = f(x)</text>
<rect class="bx" x="250" y="40" width="70" height="70"/>
<circle class="bxa" cx="272" cy="75" r="14"/>
<rect class="lo dash" x="254" y="57" width="36" height="36"/>
<rect class="bx" x="360" y="40" width="70" height="70"/>
<circle class="bxa" cx="408" cy="75" r="14"/>
<rect class="lo dash" x="390" y="57" width="36" height="36"/>
<path class="ln" d="M324,80 H356" marker-end="url(#b0904am)"/>
<text class="s" x="340" y="70" text-anchor="middle">shift</text>
<text class="s ok" x="250" y="132">box moves too</text>
<text class="mono s" x="250" y="170">f(T(x)) = T(f(x))</text>
<text class="s m" x="20" y="204">each augmentation is a claim the label survives it</text>
</svg>
<figcaption>Classification wants the output to stay the same; detection wants the box to move with the object.</figcaption>
</figure>

Other way to think about it: training set = tiny sample from vast distribution of images model encounters in real world. Studio-lit product photos don't prepare model for dimly-lit warehouse shelves. Augmentation stretches/warps training distribution to better cover deployment distribution. It's regularization, but instead of generic "make weights smaller" approach of weight decay, augmentation injects specific domain knowledge about what shouldn't matter.

## The Running Example: A Tiny Fruit Classifier

Concrete example: building classifier that distinguishes three fruit types: apples, bananas, grapes. Have exactly 30 training images — 10 per class, all shot on white background under studio lighting. Model needs to work in grocery store where lighting varies, fruit at different angles, sometimes objects partially block view.

With 30 images, ResNet memorizes training set in minutes, generalizes terribly. Learns "apple" = "red blob in center of white image" rather than anything about apple-ness. Job: break those shortcuts, one augmentation at a time.

```python
# Our starting point — 30 images, no augmentation
# The model memorizes exact pixel patterns
# Training accuracy: 100%  |  Test accuracy: 42%
# That gap is the problem augmentation solves
```

We'll return to this fruit classifier throughout, adding augmentations one by one, watching what changes.

## Geometric Transforms — Rearranging Where Pixels Live

Geometric transforms modify spatial layout of image. Oldest augmentations, dating back to earliest days of convolutional networks, remain most universally useful. Reason: real world doesn't frame objects same way twice.

### Horizontal Flipping

Simplest augmentation: mirror image left to right. For fruit classifier, apple from left side looks same as from right. Horizontal flip with p=0.5 instantly doubles effective dataset. Every natural image classification pipeline uses this. Costs almost nothing, model sees every training example from new perspective.

Vertical flipping less common — gravity gives most objects definite "up" and "down." But for aerial imagery, microscopy, satellite photos — no preferred orientation — vertical flips fair game. For fruit, horizontal flips work perfectly. Vertical flips maybe fine for apples/grapes, but banana flipped upside down looks weird. Point: think about each augmentation in context of your specific domain.

#### The Flip That Broke My Model

Horizontal flipping safe for most natural images but dangerous for specific domains. Flipped 6 becomes 9. Flipped chest X-ray puts heart on wrong side. Flipped text unreadable. Satellite image with flipped compass orientation → wrong geospatial predictions. Question before every augmentation: *does label survive this transform?* If flip changes correct answer, you're injecting label noise, not data.

### Random Crop and Resize

If forced to pick single augmentation, this is it. `RandomResizedCrop` selects random rectangular patch — typically 8%–100% of original image area, aspect ratio between 3/4 and 4/3 — resizes to network's input resolution.

<figure class="dg">
<svg viewBox="0 0 480 224" role="img" aria-label="RandomResizedCrop picks a random patch covering 8 to 100 percent of the image area with aspect ratio between 3/4 and 4/3, then resizes it to 224 by 224."><title>RandomResizedCrop picks a random patch covering 8 to 100 percent of the image area with aspect ratio between 3/4 and 4/3, then resizes it to 224 by 224.</title><desc>Each time, a random patch of 8–100% of the area is cut out and resized to the network input size.</desc>
<defs><marker id="b0904cam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">original image</text>
<rect class="bx" x="20" y="30" width="150" height="150"/>
<rect class="lw dash" x="28" y="38" width="42" height="42"/>
<text class="s wa" x="49" y="64" text-anchor="middle">8%</text>
<rect class="la" x="52" y="86" width="109" height="82"/>
<text class="s ac" x="106" y="132" text-anchor="middle">4/3 patch</text>
<path class="la" d="M174,120 H318" marker-end="url(#b0904cam)"/>
<text class="s ac" x="246" y="110" text-anchor="middle">resize</text>
<rect class="bxa" x="330" y="60" width="110" height="110"/>
<text class="mono s" x="385" y="120" text-anchor="middle">224×224</text>
<text class="s m" x="330" y="192">new patch</text>
<text class="s m" x="330" y="208">every epoch</text>
<text class="s" x="20" y="198">area 8%–100%</text>
<text class="s" x="20" y="214">aspect 3/4 to 4/3</text>
</svg>
<figcaption>Each time, a random patch of 8–100% of the area is cut out and resized to the network input size.</figcaption>
</figure>

For fruit classifier, transformative. Model no longer assumes apple is centered. Sometimes sees entire apple, sometimes tight crop of skin texture, sometimes just stem. Learns all partial views belong to same class. Every modern ImageNet recipe — ResNet, EfficientNet, ConvNeXt, DeiT — uses this as primary augmentation. Not glamorous, but responsible for more accuracy than any single architectural innovation.

### Random Rotation

Rotate image by random angle, typically ±15° for natural images. Small rotations simulate natural variation in object orientation — nobody holds phone perfectly level when photographing fruit. Larger rotations (up to 360°) make sense for pathology slides and satellite imagery where orientation is arbitrary.

Watch borders. Rotating creates blank triangular regions at corners. Most libraries fill with black pixels, reflected padding, or nearest-pixel interpolation. On small images (32×32 CIFAR), border artifacts occupy meaningful fraction of image. On larger images (224×224 ImageNet), rarely matters.

### Affine and Perspective Transforms

Affine transforms bundle rotation, scaling, translation, and shearing into single operation. **Shearing** slants image along axis — grab top edge of photo, slide sideways while bottom stays fixed. Perspective transforms go further, simulating viewing object from different angle.

More aggressive than simple rotations, can produce unrealistic distortions if overdone. Keep shear below 10°, perspective distortion below 5%. For fruit classifier, small shear simulates photographing fruit from slightly off-center. Push too far and banana looks like it's melting.

```python
import torchvision.transforms as T

# Geometric pipeline for our fruit classifier
geometric = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(0.75, 1.33)),
    T.RandomRotation(degrees=15),
    T.RandomAffine(degrees=0, shear=10),
])

# With these four transforms, our 30 training images
# become an effectively infinite stream of spatial variations
# Training accuracy: 95%  |  Test accuracy: 61%
# Better, but the model still clings to color cues
```

## Color and Intensity Transforms

Geometric transforms handle *where* things are. Color transforms handle *how they look*. Fruit classifier's studio photos all shot under identical lighting — same white balance, same exposure, same everything. In grocery store, fluorescent tubes cast greenish tint in morning, afternoon sunlight floods through windows, produce section has own warm spotlights. Model only seen fruit under studio lighting → struggles moment lighting changes.

### Color Jitter

**Color jitter** randomly adjusts brightness, contrast, saturation, and hue. Like randomly changing camera settings between shots. Brightness and contrast shifts of ±20% = sensible starting point. Saturation can go similarly wide. Careful with hue — shifts above ±10% produce genuinely unnatural colors. Slightly bluer apple = plausible. Green apple with 30% hue shift turning purple = not.

For fruit classifier, color jitter critical — color is main distinguishing feature. Apple = red, banana = yellow, grape cluster = purple. Jittering color modestly teaches model "red" exists on spectrum — dark red, bright red, slightly orangeish red — not one specific shade. Push jitter too hard → erase color signal entirely, hurts rather than helps.

### Random Grayscale

Converting to grayscale with small probability (0.1–0.2) forces model to learn shape-based features rather than relying entirely on color. Powerful when color is spurious correlation. Scene classifier learns "green = outdoor" instead of recognizing actual scene structure. Random grayscale forces looking at edges, textures, spatial patterns.

For fruit, grayscale tricky — color genuinely informative, not spurious. Grayscale banana and grayscale cucumber = confusable. Use low probability (0.05) to gently encourage shape awareness without destroying color signal.

### The Pipeline Order Matters

Subtle but critical rule: color augmentations must happen **before** pixel normalization. Standard ordering: spatial transforms → color transforms → convert to tensor → normalize with ImageNet mean/std. Normalize first then jitter brightness → pixel values outside distribution model expects. This bug hides for weeks — model still "kind of works," learns to compensate for weird inputs, but accuracy takes unexplained hit nobody can diagnose until someone looks at actual pixel values.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Right order: flip and crop, color jitter, ToTensor, Normalize. Bug: ToTensor, Normalize, then color jitter, which pushes values off the range the model expects."><title>Right order: flip and crop, color jitter, ToTensor, Normalize. Bug: ToTensor, Normalize, then color jitter, which pushes values off the range the model expects.</title><desc>Color jitter must run before Normalize; after it, pixel values land outside the range the pretrained model expects.</desc>
<defs><marker id="b0904dm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0904dwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h ok" x="20" y="22">right order</text>
<rect class="bx" x="20" y="32" width="100" height="34" rx="4"/>
<text class="s" x="70" y="54" text-anchor="middle">flip, crop</text>
<path class="ln" d="M120,49 H132" marker-end="url(#b0904dm)"/>
<rect class="bx" x="134" y="32" width="100" height="34" rx="4"/>
<text class="s" x="184" y="54" text-anchor="middle">color jitter</text>
<path class="ln" d="M234,49 H246" marker-end="url(#b0904dm)"/>
<rect class="bx" x="248" y="32" width="100" height="34" rx="4"/>
<text class="s" x="298" y="54" text-anchor="middle">ToTensor</text>
<path class="ln" d="M348,49 H360" marker-end="url(#b0904dm)"/>
<rect class="bxo" x="362" y="32" width="100" height="34" rx="4"/>
<text class="s" x="412" y="54" text-anchor="middle">Normalize</text>
<text class="h wa" x="20" y="106">bug</text>
<rect class="bx" x="20" y="116" width="100" height="34" rx="4"/>
<text class="s" x="70" y="138" text-anchor="middle">ToTensor</text>
<path class="ln" d="M120,133 H132" marker-end="url(#b0904dm)"/>
<rect class="bx" x="134" y="116" width="100" height="34" rx="4"/>
<text class="s" x="184" y="138" text-anchor="middle">Normalize</text>
<path class="ln" d="M234,133 H246" marker-end="url(#b0904dm)"/>
<rect class="bxw" x="248" y="116" width="100" height="34" rx="4"/>
<text class="s" x="298" y="138" text-anchor="middle">color jitter</text>
<path class="lw" d="M348,133 H360" marker-end="url(#b0904dwm)"/>
<rect class="bxw" x="362" y="116" width="100" height="34" rx="4"/>
<text class="s" x="412" y="138" text-anchor="middle">off range</text>
<text class="s m" x="20" y="182">model still "kind of works", accuracy drops</text>
<text class="s m" x="20" y="200">and nobody sees why</text>
</svg>
<figcaption>Color jitter must run before Normalize; after it, pixel values land outside the range the pretrained model expects.</figcaption>
</figure>

```python
# Adding color transforms to our fruit pipeline
color_augmented = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomResizedCrop(224, scale=(0.08, 1.0)),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    T.RandomGrayscale(p=0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Training accuracy: 91%  |  Test accuracy: 68%
# The gap is shrinking — the model generalizes better under lighting variation
```

#### Match Augmentation to Deployment

Best augmentation pipeline mirrors real-world variations model will encounter. Security cameras with low light/motion blur → brightness reduction + Gaussian blur. Scanned documents with varying quality → contrast changes + slight rotations. Outdoor photos → color jitter + weather effects. Don't apply augmentations simulating conditions model will never see. Wasted capacity learning invariances it doesn't need.

## Cutout — Learning to See Without the Whole Picture

Everything so far modifies image globally — every pixel gets transformed. **Cutout** (DeVries & Taylor, 2017) does something different. Picks random square region, blacks it out entirely. That's it. Label stays same.

Back to fruit classifier. Black out 32×32 patch of 224×224 apple image. Patch covers apple's stem → model must recognize from red skin and rounded shape. Covers center of apple → model relies on stem, background context, edge curvature. Model can no longer bet everything on single discriminative region. Forced to develop redundant features — multiple independent paths to correct answer.

Essentially dropout applied at input level. Dropout randomly disables neurons inside network. Cutout randomly disables regions of input image. Both prevent model from building fragile dependencies on single piece of evidence. **Random Erasing** (Zhong et al., 2020) = same idea but fills region with random noise instead of zeros, uses random aspect ratios. Effect nearly identical.

Key observation: Cutout doesn't touch label. Apple with stem blacked out = still apple. Both strength and limitation. Label always fully correct — no noise introduced. But blacked-out region contains zero useful information. Wasted pixels. This observation motivated next technique.

```python
import albumentations as A

# Cutout via Albumentations' CoarseDropout
cutout = A.CoarseDropout(
    max_holes=1, max_height=32, max_width=32,
    min_holes=1, min_height=16, min_width=16,
    fill_value=0,  # black fill — could also use mean pixel value
    p=0.5
)

# With Cutout added to our fruit pipeline:
# Training accuracy: 88%  |  Test accuracy: 72%
# The model now recognizes fruit even when partially occluded
# That 88% training accuracy is a good sign — it's not memorizing anymore
```

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Fruit classifier accuracy as augmentations are added: train 100, 95, 91, 88 percent; test 42, 61, 68, 72 percent for none, geometric, color and cutout."><title>Fruit classifier accuracy as augmentations are added: train 100, 95, 91, 88 percent; test 42, 61, 68, 72 percent for none, geometric, color and cutout.</title><desc>Each added augmentation lowers train accuracy a little and lifts test accuracy, so the gap shrinks from 58 to 16 points.</desc>
<text class="s wa" x="20" y="20">train acc</text>
<text class="s ok" x="120" y="20">test acc</text>
<path class="ln" d="M70,30 V200 H460"/>
<text class="s m" x="64" y="44" text-anchor="end">100%</text>
<text class="s m" x="64" y="204" text-anchor="end">40%</text>
<path class="lw" d="M100,40.0 L210,53.3 L320,64.0 L430,72.0"/>
<path class="lo" d="M100,194.7 L210,144.0 L320,125.3 L430,114.7"/>
<circle class="fw" cx="100" cy="40.0" r="3.5"/>
<circle class="fo" cx="100" cy="194.7" r="3.5"/>
<text class="s" x="100" y="32" text-anchor="middle">100%</text>
<text class="s" x="94" y="188.667" text-anchor="end">42%</text>
<circle class="fw" cx="210" cy="53.3" r="3.5"/>
<circle class="fo" cx="210" cy="144.0" r="3.5"/>
<text class="s" x="210" y="45.3333" text-anchor="middle">95%</text>
<text class="s" x="210" y="162" text-anchor="middle">61%</text>
<circle class="fw" cx="320" cy="64.0" r="3.5"/>
<circle class="fo" cx="320" cy="125.3" r="3.5"/>
<text class="s" x="320" y="56" text-anchor="middle">91%</text>
<text class="s" x="320" y="143.333" text-anchor="middle">68%</text>
<circle class="fw" cx="430" cy="72.0" r="3.5"/>
<circle class="fo" cx="430" cy="114.7" r="3.5"/>
<text class="s" x="430" y="64" text-anchor="middle">88%</text>
<text class="s" x="430" y="132.667" text-anchor="middle">72%</text>
<path class="ln dash" d="M100,46.0 V188.7"/>
<text class="s m" x="108" y="120">gap 58</text>
<path class="ln dash" d="M430,78.0 V108.7"/>
<text class="s m" x="424" y="98" text-anchor="end">gap 16</text>
<text class="s" x="100" y="222" text-anchor="middle">none</text>
<text class="s" x="210" y="222" text-anchor="middle">+geometric</text>
<text class="s" x="320" y="222" text-anchor="middle">+color</text>
<text class="s" x="430" y="222" text-anchor="middle">+cutout</text>
</svg>
<figcaption>Each added augmentation lowers train accuracy a little and lifts test accuracy, so the gap shrinks from 58 to 16 points.</figcaption>
</figure>

## MixUp — The Insanity of Blending Images

**MixUp** (Zhang et al., 2018) sounds like joke first time. Take two training images — apple and banana. Pick random blending weight λ from Beta distribution (typically α=0.2). Create new image: λ × apple + (1-λ) × banana. Same for labels: target becomes λ × "apple" + (1-λ) × "banana." Feed this ghostly double-exposure to model, ask it to predict soft label.

First reading MixUp paper, thought it was ridiculous. Translucent banana superimposed on apple doesn't exist in nature. Why would training on hallucinated chimeras help?

Key insight: MixUp doesn't create realistic images. Creates *training signals*. Presenting model with convex combinations of examples, asking it to produce convex combinations of labels → enforcing specific behavior: predictions should change *linearly* as you move between training examples in input space. Called **Vicinal Risk Minimization**. Instead of hard, overconfident predictions at each training point with sharp cliffs between classes, model develops smoother decision boundaries. Smoothness translates directly to better calibration (confidence reflects actual accuracy) and improved adversarial robustness.

```python
# MixUp — λ sampled from Beta(α, α)
def mixup(x_a, y_a, x_b, y_b, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    x_mixed = lam * x_a + (1 - lam) * x_b
    y_mixed = lam * y_a + (1 - lam) * y_b
    return x_mixed, y_mixed

# With α=0.2, most samples look like "90% apple, 10% banana"
# — still clearly an apple with a faint banana ghost
# With α=1.0, you get uniform 50/50 blends — much more aggressive
# The sweet spot for most tasks: α between 0.2 and 0.4
```

α parameter deserves attention. At α=0.2, Beta distribution heavily concentrated near 0 and 1 — most blends are "mostly one image with hint of other." At α=1.0, distribution becomes uniform — equal probability of any blend ratio. Larger α → more aggressive mixing, stronger regularization, slower convergence. For fruit classifier with 30 images, α=0.2 gives nice boost without making training unstable.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Sketch of the Beta distribution for the MixUp weight lambda from 0 to 1: with alpha 0.2 it is high near 0 and 1 and low in the middle; with alpha 1 it is flat."><title>Sketch of the Beta distribution for the MixUp weight lambda from 0 to 1: with alpha 0.2 it is high near 0 and 1 and low in the middle; with alpha 1 it is flat.</title><desc>With α = 0.2 most draws are near 0 or 1 (mostly one image); with α = 1 every blend ratio is equally likely.</desc>
<defs><marker id="b0904fm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="20">how often each λ is drawn</text>
<path class="ln" d="M60,30 V190 H456" marker-end="url(#b0904fm)"/>
<path class="lw" d="M61.9,36.0 L63.8,36.0 L65.7,36.0 L67.6,43.3 L69.5,66.7 L71.4,83.0 L73.3,95.1 L75.2,104.3 L77.1,111.7 L79.0,117.7 L80.9,122.7 L82.8,127.0 L84.7,130.7 L86.6,133.8 L88.5,136.6 L90.4,139.1 L92.3,141.3 L94.2,143.3 L96.1,145.0 L98.0,146.7 L99.9,148.1 L101.8,149.5 L103.7,150.7 L105.6,151.9 L107.5,152.9 L109.4,153.9 L111.3,154.8 L113.2,155.7 L115.1,156.5 L117.0,157.2 L118.9,157.9 L120.8,158.5 L122.7,159.2 L124.6,159.7 L126.5,160.3 L128.4,160.8 L130.3,161.3 L132.2,161.8 L134.1,162.2 L136.0,162.6 L137.9,163.0 L139.8,163.4 L141.7,163.8 L143.6,164.1 L145.5,164.5 L147.4,164.8 L149.3,165.1 L151.2,165.4 L153.1,165.6 L155.0,165.9 L156.9,166.2 L158.8,166.4 L160.7,166.6 L162.6,166.8 L164.5,167.1 L166.4,167.3 L168.3,167.5 L170.2,167.6 L172.1,167.8 L174.0,168.0 L175.9,168.2 L177.8,168.3 L179.7,168.5 L181.6,168.6 L183.5,168.7 L185.4,168.9 L187.3,169.0 L189.2,169.1 L191.1,169.2 L193.0,169.4 L194.9,169.5 L196.8,169.6 L198.7,169.7 L200.6,169.8 L202.5,169.8 L204.4,169.9 L206.3,170.0 L208.2,170.1 L210.1,170.2 L212.0,170.2 L213.9,170.3 L215.8,170.3 L217.7,170.4 L219.6,170.5 L221.5,170.5 L223.4,170.6 L225.3,170.6 L227.2,170.6 L229.1,170.7 L231.0,170.7 L232.9,170.7 L234.8,170.8 L236.7,170.8 L238.6,170.8 L240.5,170.8 L242.4,170.8 L244.3,170.8 L246.2,170.9 L248.1,170.9 L250.0,170.9 L251.9,170.9 L253.8,170.9 L255.7,170.8 L257.6,170.8 L259.5,170.8 L261.4,170.8 L263.3,170.8 L265.2,170.8 L267.1,170.7 L269.0,170.7 L270.9,170.7 L272.8,170.6 L274.7,170.6 L276.6,170.6 L278.5,170.5 L280.4,170.5 L282.3,170.4 L284.2,170.3 L286.1,170.3 L288.0,170.2 L289.9,170.2 L291.8,170.1 L293.7,170.0 L295.6,169.9 L297.5,169.8 L299.4,169.8 L301.3,169.7 L303.2,169.6 L305.1,169.5 L307.0,169.4 L308.9,169.2 L310.8,169.1 L312.7,169.0 L314.6,168.9 L316.5,168.7 L318.4,168.6 L320.3,168.5 L322.2,168.3 L324.1,168.2 L326.0,168.0 L327.9,167.8 L329.8,167.6 L331.7,167.5 L333.6,167.3 L335.5,167.1 L337.4,166.8 L339.3,166.6 L341.2,166.4 L343.1,166.2 L345.0,165.9 L346.9,165.6 L348.8,165.4 L350.7,165.1 L352.6,164.8 L354.5,164.5 L356.4,164.1 L358.3,163.8 L360.2,163.4 L362.1,163.0 L364.0,162.6 L365.9,162.2 L367.8,161.8 L369.7,161.3 L371.6,160.8 L373.5,160.3 L375.4,159.7 L377.3,159.2 L379.2,158.5 L381.1,157.9 L383.0,157.2 L384.9,156.5 L386.8,155.7 L388.7,154.8 L390.6,153.9 L392.5,152.9 L394.4,151.9 L396.3,150.7 L398.2,149.5 L400.1,148.1 L402.0,146.7 L403.9,145.0 L405.8,143.3 L407.7,141.3 L409.6,139.1 L411.5,136.6 L413.4,133.8 L415.3,130.7 L417.2,127.0 L419.1,122.7 L421.0,117.7 L422.9,111.7 L424.8,104.3 L426.7,95.1 L428.6,83.0 L430.5,66.7 L432.4,43.3 L434.3,36.0 L436.2,36.0 L438.1,36.0"/>
<path class="lo" d="M60,130 H440"/>
<text class="s ok" x="250" y="122" text-anchor="middle">α = 1.0: flat</text>
<text class="s wa" x="250" y="160" text-anchor="middle">α = 0.2</text>
<text class="s" x="60" y="208" text-anchor="middle">λ=0</text>
<text class="s" x="250" y="208" text-anchor="middle">0.5</text>
<text class="s" x="440" y="208" text-anchor="middle">1</text>
<text class="mono s" x="20" y="228">x = λ·a + (1−λ)·b</text>
</svg>
<figcaption>With α = 0.2 most draws are near 0 or 1 (mostly one image); with α = 1 every blend ratio is equally likely.</figcaption>
</figure>

MixUp limitation: blended images globally mixed — every pixel is weighted average. Produces unnatural, ghostly images hard to localize objects in. For classification, fine. For detection/segmentation where spatial coherence matters, MixUp less useful. This limitation led directly to next idea.

## CutMix — The Best of Both Worlds

**CutMix** (Yun et al., 2019) = what happens when you notice Cutout wastes masked region (filling with zeros) and MixUp destroys spatial coherence (blending everywhere). Fix: cut rectangular patch from one training image, paste onto another, mix labels proportional to area of each image visible in result.

For fruit classifier, CutMix might paste 64×64 patch of banana texture onto apple image. Result locally coherent — apple region looks like real apple, banana patch looks like real banana. Label becomes 0.92 × apple + 0.08 × banana, reflecting most visible area is apple. Model must recognize both objects and their relative proportions.

```python
# CutMix — cut a patch from one image, paste onto another
def cutmix(x_a, y_a, x_b, y_b, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    _, H, W = x_a.shape

    # Box size proportional to sqrt(1 - λ) of each dimension
    cut_ratio = np.sqrt(1 - lam)
    cut_h, cut_w = int(H * cut_ratio), int(W * cut_ratio)

    # Random center point, then clip to image bounds
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)

    x_mixed = x_a.clone()
    x_mixed[:, y1:y2, x1:x2] = x_b[:, y1:y2, x1:x2]

    # Actual λ based on pasted area (edges might clip)
    lam_actual = 1 - (y2 - y1) * (x2 - x1) / (H * W)
    y_mixed = lam_actual * y_a + (1 - lam_actual) * y_b
    return x_mixed, y_mixed
```

Why CutMix better? vs. Cutout: masked region now contains useful training signal from another image instead of dead zeros. Model learns from every pixel. vs. MixUp: image locally coherent — each patch is real image, not ghostly blend — spatial features preserved. In practice, CutMix consistently adds 1–2% top-1 accuracy on ImageNet over baseline. Standard ingredient in modern training recipes: DeiT, ConvNeXt, Swin Transformer, others.

Relationship between these three methods:

```text
The Evolution of "Let's Mess With the Image"
═════════════════════════════════════════════

Cutout:   Erase a patch → fill with ZEROS → keep original label
          Strength: forces redundant features
          Weakness: wasted pixels (zeros carry no information)

MixUp:    Blend TWO ENTIRE images → blend labels proportionally
          Strength: smoother decision boundaries, better calibration
          Weakness: ghostly blends destroy spatial coherence

CutMix:   Paste a patch from image B onto image A → blend labels by area
          Strength: locally coherent patches + label mixing
          Gets both benefits, avoids both weaknesses
```

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Three panels. Cutout: an apple image with a 32 by 32 black patch, label 1.0 apple. MixUp: apple and banana blended over the whole image, label mixed by lambda. CutMix: a 64 by 64 banana patch pasted on the apple, label 0.92 apple and 0.08 banana."><title>Three panels. Cutout: an apple image with a 32 by 32 black patch, label 1.0 apple. MixUp: apple and banana blended over the whole image, label mixed by lambda. CutMix: a 64 by 64 banana patch pasted on the apple, label 0.92 apple and 0.08 banana.</title><desc>Cutout wastes the erased pixels, MixUp blurs the whole image, CutMix keeps every patch real and mixes labels by area.</desc>
<text class="h" x="80" y="24" text-anchor="middle">Cutout</text>
<text class="h" x="240" y="24" text-anchor="middle">MixUp</text>
<text class="h" x="400" y="24" text-anchor="middle">CutMix</text>
<rect class="bx" x="20" y="38" width="120" height="120"/>
<text x="80" y="104" text-anchor="middle">apple</text>
<rect class="fb" x="105" y="48" width="17" height="17"/>
<rect class="ln" x="105" y="48" width="17" height="17"/>
<rect class="bx" x="180" y="38" width="120" height="120"/>
<rect class="bxa dash" x="188" y="46" width="104" height="104"/>
<text x="240" y="96" text-anchor="middle">apple</text>
<text class="m" x="240" y="122" text-anchor="middle">banana</text>
<rect class="bx" x="340" y="38" width="120" height="120"/>
<text x="400" y="104" text-anchor="middle">apple</text>
<rect class="bxw" x="412" y="48" width="34" height="34"/>
<text class="s" x="80" y="182" text-anchor="middle">1.0 apple</text>
<text class="s" x="240" y="182" text-anchor="middle">λ·apple +</text>
<text class="s" x="400" y="182" text-anchor="middle">0.92 apple +</text>
<text class="s" x="240" y="198" text-anchor="middle">(1−λ)·banana</text>
<text class="s" x="400" y="198" text-anchor="middle">0.08 banana</text>
<text class="s wa" x="80" y="226" text-anchor="middle">zeros: wasted</text>
<text class="s wa" x="240" y="226" text-anchor="middle">ghostly blend</text>
<text class="s ok" x="400" y="226" text-anchor="middle">every pixel used</text>
</svg>
<figcaption>Cutout wastes the erased pixels, MixUp blurs the whole image, CutMix keeps every patch real and mixes labels by area.</figcaption>
</figure>

## Mosaic and Detection-Specific Augmentation

**Mosaic** augmentation (YOLOv4/YOLOv5) takes different approach entirely. Instead of mixing two images, combines four training images into single composite, each in one quadrant. Images resized and positioned with randomness, all four sets of bounding box annotations adjusted to match new positions.

Mosaic power: context diversity. Single training step → model sees four different scenes, objects at multiple scales, varied backgrounds. Particularly effective for detecting small objects — resizing naturally produces objects at scales model wouldn't otherwise encounter. Largely eliminates need for separate multi-scale training strategy.

```text
Mosaic Augmentation (YOLOv4 / YOLOv5)
════════════════════════════════════════

┌──────────────┬──────────────┐
│   Image A    │   Image B    │
│ (with boxes) │ (with boxes) │
├──────────────┼──────────────┤
│   Image C    │   Image D    │
│ (with boxes) │ (with boxes) │
└──────────────┴──────────────┘
  → One composite training image with all 4 sets of annotations

Each forward pass gives the model:
  • 4 different scenes worth of context
  • Objects at multiple scales (due to resizing)
  • Varied backgrounds and spatial arrangements
  • Particularly strong for small object detection
```

Mosaic mostly used in object detection. For plain classification, adds unnecessary complexity. Key principle: best augmentation depends on task. Detection wants multi-scale exposure + bounding box diversity. Classification wants invariance. Segmentation wants pixel-level consistency.

## The Automation Problem: AutoAugment to TrivialAugment

Up to this point, every augmentation choice manual. Flip or not? Rotate how much? How aggressive should color jitter be? In 2019, Google asked: what if algorithm *search* for best augmentation policy?

### AutoAugment — Impressive but Impractical

**AutoAugment** (Cubuk et al., 2019) treated augmentation policy design as RL problem. RL controller proposes policies — each a sequence of augmentation operations with specific magnitudes and probabilities. Child network trained with each proposed policy, validation accuracy = reward signal. Over thousands of iterations, controller learns which augmentation combinations work best.

Results stunning. AutoAugment found policies setting new SOTA on CIFAR-10, CIFAR-100, ImageNet. Some discovered policies genuinely surprising — combinations no human would think to try. But cost staggering: ~**15,000 GPU hours** on NVIDIA P100s, ~$50,000 in cloud compute. For most teams: fascinating paper, completely impractical tool.

### RandAugment — Two Numbers That Changed Everything

Following year, same authors published **RandAugment** (Cubuk et al., 2020). Punchline almost embarrassing for RL community. Instead of learning which augmentation to apply at each step, RandAugment picks **N** random augmentations from fixed pool, applies each at magnitude **M**. That's it. Two hyperparameters instead of thousands AutoAugment searched over.

Pool includes AutoContrast, Equalize, Rotate, Posterize, Solarize, Color, Contrast, Brightness, Sharpness, ShearX, ShearY, TranslateX, TranslateY. Starting point — N=2, M=9 — matches or beats AutoAugment on most benchmarks. Total search cost: few training runs to tune M on validation set. Maybe hour of GPU time. Reduction from $50,000 to essentially zero.

```python
from torchvision.transforms import RandAugment
import torchvision.transforms as T

# RandAugment: the practical default for 2024
transform = T.Compose([
    T.RandomResizedCrop(224),
    T.RandomHorizontalFlip(),
    RandAugment(num_ops=2, magnitude=9),  # N=2, M=9 — the magic numbers
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# That's a complete, competitive augmentation pipeline
# It matches hand-tuned policies and learned policies alike
# If you're unsure what augmentations to use, start here
```

RandAugment exposed deeper truth: specific combination of augmentations matters less than diversity and magnitude. AutoAugment spent thousands of GPU hours finding "optimal" sequence — RandAugment showed random sequences at right strength work nearly as well. Augmentation landscape surprisingly flat — many different policies achieve similar results.

### TrivialAugment — Zero Hyperparameters

**TrivialAugment** (Müller & Hutter, 2021) pushed simplicity further. Apply *single* random augmentation per image, random magnitude. No N. No M. Zero hyperparameters. Matches RandAugment on most benchmarks. Theoretical justification: "stochastic exploration of augmentation space provides sufficient regularization" — empirical results hard to argue with. Sometimes simplest approach wins.

**AugMix** deserves mention too. Applies multiple augmentations in parallel branches, mixes augmented versions, adds Jensen-Shannon consistency loss for stable predictions. More complex than RandAugment but excels at robustness to distribution shift — corruption and noise model encounters in wild that didn't exist in training set. If robustness to unseen corruptions is primary concern, AugMix worth extra complexity.

```text
The Automation Spectrum
═══════════════════════

AutoAugment     → RL search, ~15,000 GPU hours, best policies
Fast AutoAugment → Density matching, ~3 GPU hours
RandAugment     → Random N ops at magnitude M, ~0 search cost
TrivialAugment  → 1 random op, random magnitude, 0 hyperparameters
AugMix          → Parallel branches + consistency loss, robustness focus

The trend is clear: simpler methods match expensive search.
For most projects, RandAugment(N=2, M=9) is the answer.
```

## Task-Specific Augmentation: What Changes Between Tasks

Where many engineers stumble: copying augmentation pipeline designed for classification into detection/segmentation project. Augmentations might be same transforms, but how they interact with annotations is fundamentally different.

In **classification**, annotation = single label for whole image. Any transform preserving label is safe. Flip image → label stays "apple." No coordinates to update. Nothing to align.

In **object detection**, each annotation includes bounding box coordinates. Every spatial transform — flip, rotation, crop, resize, affine — must also transform bounding boxes. Flip image horizontally → every bbox x-coordinate must mirror around image center. Crop image → bboxes outside crop removed or clipped. Forget to transform boxes = silently misaligned labels. Model trains on images where box says "dog" but points at empty sky. Debugged this exact problem twice — production systems training for days before anyone noticed mAP wasn't improving.

<figure class="dg">
<svg viewBox="0 0 480 276" role="img" aria-label="Flipping a detection image must also mirror each box. Correct: the box moves with the object. Bug: the image is flipped but the box stays and points at empty background."><title>Flipping a detection image must also mirror each box. Correct: the box moves with the object. Bug: the image is flipped but the box stays and points at empty background.</title><desc>A flip must mirror every box too; a box left behind points at empty background.</desc>
<defs><marker id="b0904hm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="26">original</text>
<text class="s ok" x="280" y="26">flip image + boxes</text>
<rect class="bx" x="20" y="36" width="180" height="90"/>
<circle class="bxa" cx="60" cy="81" r="18"/>
<rect class="lo" x="36" y="57" width="48" height="48"/>
<path class="ln" d="M204,81 H274" marker-end="url(#b0904hm)"/>
<text class="s" x="240" y="72" text-anchor="middle">flip</text>
<rect class="bx" x="280" y="36" width="180" height="90"/>
<circle class="bxa" cx="420" cy="81" r="18"/>
<rect class="lo" x="396" y="57" width="48" height="48"/>
<text class="mono s" x="20" y="150">box: x_min′ = W − x_max</text>
<text class="s wa" x="280" y="164">bug: box not moved</text>
<rect class="bx" x="280" y="174" width="180" height="90"/>
<circle class="bxa" cx="420" cy="219" r="18"/>
<rect class="lw dash" x="316" y="195" width="48" height="48"/>
<text class="s wa" x="20" y="206">box says "dog"</text>
<text class="s wa" x="20" y="224">but points at sky</text>
<text class="s m" x="20" y="250">trains for days, mAP stuck</text>
</svg>
<figcaption>A flip must mirror every box too; a box left behind points at empty background.</figcaption>
</figure>

In **segmentation**, annotation = pixel-level mask same size as image. Every spatial transform applied to image must apply identically to mask. Flip image → flip mask. Rotate image → rotate mask with same angle and interpolation. Use nearest-neighbor interpolation for masks (not bilinear) to avoid creating spurious fractional class labels.

```python
# Albumentations handles all three cases seamlessly
import albumentations as A

# Detection pipeline — transforms image AND bounding boxes
detection_transform = A.Compose([
    A.RandomResizedCrop(640, 640, scale=(0.5, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
], bbox_params=A.BboxParams(
    format='pascal_voc',      # [x_min, y_min, x_max, y_max]
    min_visibility=0.3,       # drop boxes that are mostly cropped out
    label_fields=['labels']
))

# Segmentation pipeline — transforms image AND mask together
segmentation_transform = A.Compose([
    A.RandomResizedCrop(512, 512, scale=(0.5, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ElasticTransform(alpha=120, sigma=6, p=0.3),
])
# Usage: result = segmentation_transform(image=img, mask=mask)
# Both image and mask are transformed identically
```

#### The Annotation Alignment Trap

Most insidious augmentation bug: misaligned annotations. In detection, forgotten coordinate flip causes bboxes pointing at wrong part of image. In segmentation, different interpolation for image vs. mask creates soft boundaries confusing loss function. These bugs don't crash program. Silently produce bad models that train normally but never reach expected accuracy. Always visualize augmented samples *with their annotations* before committing to pipeline.

## Building a Real Pipeline with Albumentations

**Albumentations** = library of choice for most vision practitioners. Built on OpenCV (not PIL), 2–10× faster than torchvision transforms for complex augmentations. Natively handles bounding boxes and segmentation masks. API composes cleanly.

Production-quality classification pipeline bringing together everything covered:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    # Spatial — these change where pixels live
    A.RandomResizedCrop(height=224, width=224, scale=(0.08, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                       rotate_limit=15, p=0.5),

    # Color — these change how pixels look
    A.RandomBrightnessContrast(brightness_limit=0.2,
                               contrast_limit=0.2, p=0.3),
    A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                         val_shift_limit=20, p=0.3),
    # Regularization — these force robust feature learning
    A.CoarseDropout(max_holes=1, max_height=32, max_width=32,
                    min_holes=1, min_height=16, min_width=16,
                    fill_value=0, p=0.3),

    # Final conversion — always last
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# Validation pipeline — deterministic, no randomness
val_transform = A.Compose([
    A.Resize(256, 256),
    A.CenterCrop(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])
```

Notice validation pipeline. No augmentation — resize, center crop, normalize, done. Apply random transforms to validation data → metrics become noisy/unreliable. Entire purpose of validation: measure performance on fixed, representative sample. Still see this mistake in production — someone adds augmentation to "make validation set harder." Not what validation is for.

Alternatives: **Kornia** runs augmentations on GPU as pure PyTorch tensor operations — useful when CPU data loading is bottleneck. **NVIDIA DALI** handles entire pipeline on GPU including JPEG decoding — matters at scale. For most projects, Albumentations on CPU fast enough and much easier to set up.

## Test-Time Augmentation — Free Accuracy at Inference

Trick that feels like it shouldn't work: at inference time, instead of predicting on single image, create several augmented versions — original, horizontal flip, few slightly different crops — run each through model, average predictions. Result almost always more accurate than any single prediction.

Same reason ensembles work. Different augmented views trigger slightly different internal representations. Some views → more confident about correct class, others less so. But errors tend to be *uncorrelated* across views — model doesn't make same mistake on horizontally flipped image as on slightly cropped one. Averaging reduces prediction variance without increasing bias. Ensemble where "different models" = same model seeing different perspectives of same input.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Test-time augmentation: one image becomes 5 views, original, horizontal flip and 3 random crops; the same model predicts on each and the predictions are averaged."><title>Test-time augmentation: one image becomes 5 views, original, horizontal flip and 3 random crops; the same model predicts on each and the predictions are averaged.</title><desc>TTA runs the same model on 5 views of one image and averages the outputs, at 5× the cost.</desc>
<defs><marker id="b0904im" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0904iam" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="98" width="70" height="40" rx="4"/>
<text class="s" x="55" y="122" text-anchor="middle">image</text>
<rect class="bxa" x="130" y="24" width="110" height="28" rx="4"/>
<text class="s" x="185" y="42" text-anchor="middle">original</text>
<path class="ln" d="M90,118 L126,38" marker-end="url(#b0904im)"/>
<path class="ln" d="M240,38 H276" marker-end="url(#b0904im)"/>
<rect class="bxa" x="130" y="64" width="110" height="28" rx="4"/>
<text class="s" x="185" y="82" text-anchor="middle">h-flip</text>
<path class="ln" d="M90,118 L126,78" marker-end="url(#b0904im)"/>
<path class="ln" d="M240,78 H276" marker-end="url(#b0904im)"/>
<rect class="bx" x="130" y="104" width="110" height="28" rx="4"/>
<text class="s" x="185" y="122" text-anchor="middle">random crop</text>
<path class="ln" d="M90,118 L126,118" marker-end="url(#b0904im)"/>
<path class="ln" d="M240,118 H276" marker-end="url(#b0904im)"/>
<rect class="bx" x="130" y="144" width="110" height="28" rx="4"/>
<text class="s" x="185" y="162" text-anchor="middle">random crop</text>
<path class="ln" d="M90,118 L126,158" marker-end="url(#b0904im)"/>
<path class="ln" d="M240,158 H276" marker-end="url(#b0904im)"/>
<rect class="bx" x="130" y="184" width="110" height="28" rx="4"/>
<text class="s" x="185" y="202" text-anchor="middle">random crop</text>
<path class="ln" d="M90,118 L126,198" marker-end="url(#b0904im)"/>
<path class="ln" d="M240,198 H276" marker-end="url(#b0904im)"/>
<rect class="bx" x="280" y="24" width="70" height="188" rx="4"/>
<text class="s" x="315" y="122" text-anchor="middle">model</text>
<path class="la" d="M350,118 H376" marker-end="url(#b0904iam)"/>
<rect class="bxo" x="380" y="98" width="80" height="40" rx="4"/>
<text class="s" x="420" y="122" text-anchor="middle">average</text>
<text class="s wa" x="20" y="240">5 views → 5 forward passes → 5× time</text>
</svg>
<figcaption>TTA runs the same model on 5 views of one image and averages the outputs, at 5× the cost.</figcaption>
</figure>

```python
def predict_with_tta(model, image, n_augments=5):
    """Average predictions over augmented views for more stable output."""
    model.eval()
    predictions = []
    crop = transforms.RandomResizedCrop(size=image.shape[-1], scale=(0.85, 0.95))

    with torch.no_grad():
        # Original image
        predictions.append(model(image.unsqueeze(0)))

        # Horizontal flip
        flipped = torch.flip(image, dims=[2])
        predictions.append(model(flipped.unsqueeze(0)))

        # Several random crops at slightly different scales
        for _ in range(n_augments - 2):
            cropped = crop(image)
            predictions.append(model(cropped.unsqueeze(0)))

    return torch.stack(predictions).mean(dim=0)

# TTA multiplies inference time by n_augments
# Competition setting: 10–20 augmentations, squeeze every fraction of a %
# Production setting: 2–5 augmentations, when accuracy matters more than latency
# Medical diagnosis, rare-event detection, high-stakes decisions — TTA is worth it
```

Trade-off straightforward: each additional augmentation = one more forward pass. TTA with 5 views takes 5× longer than single prediction. Kaggle competitions: top solutions use 10–20 TTA passes (tiny leaderboard margins). Production: 2–5 passes = sweet spot — gains diminish beyond that. Use TTA when accuracy matters and latency negotiable: medical diagnosis, rare-event detection, batch predictions not needing real-time response.

## The Mistakes That Cost Real Teams Real Time

Worked on enough vision pipelines — and broken enough — to spot recurring patterns. Not hypothetical; problems either caused or debugged in production systems.

**Over-augmenting small datasets.** Team with 500 training images applied MixUp, CutMix, aggressive rotation, heavy color jitter, RandAugment simultaneously. Model couldn't overfit training set even after 200 epochs. Wasn't learning invariances — drowning in distortion. Fix (counterintuitive): start with no augmentation, verify model can memorize small batch, add augmentations one at a time, validate each addition. Augmentation should improve test accuracy without destroying training convergence.

**Copying pipelines across tasks.** ImageNet classification pipeline pasted into radiology project. Model trained fine on metrics, but clinically significant findings near image edges cropped out by aggressive RandomResizedCrop with scale=(0.08, 1.0). In medical imaging, 8% crop = discarded 92% of diagnostic information. Domain expertise must govern augmentation choices. No universal recipe exists.

**Not turning off augmentation during debugging.** Model isn't learning → first try: disable all augmentation. If model still can't overfit tiny batch of 8 images, problem is elsewhere — wrong learning rate, architecture bug, data loading error. Augmentation = regularizer; makes learning harder on purpose. Don't add until basic pipeline works without it.

**Forgetting stronger augmentation needs more epochs.** Each augmentation makes training distribution wider/noisier. Model needs more passes through data to see enough representative examples from wider distribution. Add heavy augmentation but keep same training schedule → underfit. Modern recipes like DeiT train 300 epochs partly because of aggressive augmentation (RandAugment + MixUp + CutMix + Random Erasing). Cut augmentation → cut epochs proportionally.

**Augmenting wrong thing.** Segmentation task: someone applied color jitter to image but forgot to leave mask untouched. Mask pixels got jittered, turning clean class boundaries into soft, ambiguous zones. Detection task: someone applied random cropping but forgot to adjust bounding boxes. Annotations pointed at empty regions while actual objects moved. Always visualize batch of augmented samples with annotations before committing to pipeline.

## Quick-Reference Decision Table

| **Augmentation** | **When It Helps** | **When It Hurts** | **Typical Boost** |
|---|---|---|---|
| **Horizontal Flip** | Almost always (natural images) | Text, digits 6/9, medical L/R | +0.5–1% |
| **RandomResizedCrop** | Classification — the single biggest lever | When exact position matters (detection bbox) | +1–3% |
| **Rotation (±15°)** | Natural images, medical scans | Document scanning, OCR | +0.3–1% |
| **Color Jitter** | Varying lighting in deployment | Color-critical tasks (dermatology, quality inspection) | +0.5–1.5% |
| **Cutout** | Occlusion robustness, reducing overfitting | Very small datasets (&lt;1k) where every pixel matters | +0.5–1.5% |
| **MixUp** | Better calibration, adversarial robustness | Fine-grained classification with subtle differences | +0.5–1.5% |
| **CutMix** | General classification — safe default | Tasks needing strict spatial coherence | +1–2% |
| **Mosaic** | Object detection, especially small objects | Classification (unnecessary complexity) | +1–3% mAP |
| **RandAugment** | When unsure — the universal starting point | Highly constrained domains (medical, satellite) | +1–2% |
| **TTA (Test-Time)** | When accuracy > latency at inference | Real-time applications, resource-constrained | +0.5–2% |

## Recall
1. What is the single question to ask before using any augmentation?
2. What is the difference between invariance and equivariance, and which tasks need which?
3. Why must color augmentation happen before normalization?
4. How do Cutout, MixUp and CutMix differ, and why is CutMix "the best of both worlds"?
5. How does RandAugment work, and why did it replace AutoAugment?
6. What must change in an augmentation pipeline for detection and for segmentation?
7. Why does test-time augmentation improve accuracy, and what does it cost?

<details><summary>Answers</summary>

1. "Does the label survive this transform?" If not (e.g. flipping a 6 into a 9, or a chest X-ray), you inject label noise.
2. Invariance: f(T(x)) = f(x), the output does not change (classification). Equivariance: the output transforms predictably with the input, e.g. a box shifts right when the image shifts right (detection, segmentation).
3. If you normalize first and then jitter brightness, pixel values land outside the distribution the model expects. The order is spatial → color → to tensor → normalize.
4. Cutout blacks out a patch and keeps the label (forces redundant features, but wastes pixels). MixUp blends two whole images and their labels (smoother boundaries, better calibration, but ghostly images). CutMix pastes a patch from one image onto another and mixes labels by area, so every pixel is useful and images stay locally coherent.
5. It picks N random operations from a fixed pool and applies each at magnitude M (start with N=2, M=9). It matches AutoAugment, which cost about 15,000 GPU hours, with almost no search cost.
6. Detection: every spatial transform must also move, clip or drop the bounding boxes. Segmentation: every spatial transform must apply identically to the mask, using nearest-neighbor interpolation for the mask.
7. Different augmented views give errors that are mostly uncorrelated, so averaging reduces variance, like an ensemble. Each view is one more forward pass, so 5 views take 5× longer.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [038 — Loss functions, callbacks, transforms, data pipelines](../topics/038-loss-functions-callbacks-transforms-data-pipelines.html)
- [087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data](../topics/087-pytorch-dataloader-how-your-training-loop-actually-loads-data.html)
- [Applied: feeding the training loop](../learn/19-applied-feeding-the-training-loop.html)
