# 267 — Data Augmentation

**Part:** 07 Computer Vision
**Section:** Training With Limited Data — Augmentation & Transfer
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt goldmines -> deep-read primary papers -> point notes -> grow report

## What we are looking at

Data augmentation is training on transformed copies of the data whose labels do not change: flips, crops, rotations, color shifts, erasing, mixing. The section's long read reduces the whole design to one question: *does the label survive this transform?* A horizontal flip of a "6" gives a "9"; a flipped chest X-ray puts the heart on the wrong side; flipped text is unreadable. When the answer is no, the transform is not augmentation, it is label noise.

The same idea has two different formal targets. For classification we want **invariance**: `f(T(x)) = f(x)` — the prediction does not change when the input is transformed. For dense prediction (detection, segmentation, keypoints) we want **equivariance**: `f(T(x)) = T(f(x))` — the output transforms predictably along with the input, so a box shifts right when the object shifts right. Conflating the two is a classic source of silent bugs: an augmentation pipeline that is perfectly fine for a classifier will misalign boxes for a detector unless the annotations are transformed too (Detectron2's augmentation system exists precisely to transform "multiple data types together (e.g., images together with their bounding boxes and masks)").

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Left, for classification: flipping an apple image gives another apple image, so the label is invariant. Right, for detection: shifting an object moves its bounding box with it, so the output is equivariant.">
<defs><marker id="p267r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">classify: invariant</text>
<text class="h" x="250" y="22">detect: equivariant</text>
<rect class="bx" x="20" y="38" width="80" height="80"/>
<circle class="bxa" cx="52" cy="78" r="16"/>
<rect class="bx" x="130" y="38" width="80" height="80"/>
<circle class="bxa" cx="178" cy="78" r="16"/>
<path class="ln" d="M104,78 H126" marker-end="url(#p267r1a)"/>
<text class="s" x="115" y="68" text-anchor="middle">flip</text>
<text class="s ok" x="60" y="140" text-anchor="middle">apple</text>
<text class="s ok" x="170" y="140" text-anchor="middle">apple</text>
<text class="mono s" x="20" y="172">f(T(x)) = f(x)</text>
<rect class="bx" x="250" y="38" width="80" height="80"/>
<circle class="bxa" cx="282" cy="78" r="16"/>
<rect class="lo dash" x="256" y="52" width="52" height="52"/>
<rect class="bx" x="360" y="38" width="80" height="80"/>
<circle class="bxa" cx="408" cy="78" r="16"/>
<rect class="lo dash" x="382" y="52" width="52" height="52"/>
<path class="ln" d="M334,78 H356" marker-end="url(#p267r1a)"/>
<text class="s" x="345" y="68" text-anchor="middle">shift</text>
<text class="s ok" x="250" y="140">the box moves too</text>
<text class="mono s" x="250" y="172">f(T(x)) = T(f(x))</text>
<text class="s m" x="20" y="208">each augmentation is a claim: the label survives T</text>
</svg>
<figcaption>Classification wants the output to stay the same; detection and segmentation want the annotation to move with the pixels.</figcaption>
</figure>

## What Augmentation Actually Teaches a Model

Flipping a cat does not create a new cat, and it adds no information: the flipped image is a deterministic function of the original. What it adds is a *constraint*. By showing the model many pairs `(x, T(x))` with the same label, we tell it that the direction of variation `T` is irrelevant to the answer. The model is being taught a symmetry of the task, not new facts about cats.

That gives three complementary readings, and they are all true at once:

- **A prior over invariances.** Augmentation encodes "task-specific invariances" and prior knowledge directly into the training distribution (Dao et al., 2019). It is often easier than hard-coding the symmetry into the architecture, which is the other road (Cohen & Welling's group-equivariant CNNs bake rotations and reflections into the layers and "reduce sample complexity by exploiting symmetries").
- **A wider training distribution.** The training set is a small sample of the world; deployment contains lighting, poses, occlusion and camera variation the sample does not. Augmentation stretches the sample toward deployment. The cost of getting this wrong is measurable: CIFAR-10 classifiers that look near-perfect lose 4 to 10 accuracy points on a fresh test set drawn from the *same* distribution (Recht et al., 2018), and ImageNet classifiers degrade badly under 15 ordinary corruption types — noise, blur, weather, digital artifacts (Hendrycks & Dietterich, 2019).
- **A regularizer.** Augmented examples are harder to memorize, so the model is pushed toward smoother, more redundant solutions. This is the lens the next section takes apart.

One honest caveat belongs here. Azulay & Weiss (2019) measured how CNNs respond to tiny translations and rescalings and found that "data augmentation does not give invariance because the CNNs learn to be invariant to transformations only for images that are very similar to typical images from the training set". Augmentation teaches invariance *near the data it saw*, not everywhere. They also show that the convolutional architecture alone is not invariant (it ignores the sampling theorem), and that antialiasing or simply increasing augmentation gives only partial fixes.

## Augmentation motivation

The practical reasons, in rough order of how often they decide a project:

1. **Labels are the expensive resource.** Thirty fruit photos with labels cost minutes; thirty thousand cost weeks. Augmentation multiplies what a small labeled set can teach. AlexNet made the point at scale: random 224×224 crops and their horizontal reflections from 256×256 images "increases the size of our training set by a factor of 2048", and without it the network "suffers from substantial overfitting" and would have had to be much smaller.
2. **Deployment is not the training set.** Studio-lit fruit has to be recognized on a grocery shelf. The gap is the whole problem in "Training With Limited Data".
3. **Models are data-hungry and memorize.** With few examples, a ResNet reaches 100% train accuracy in minutes and learns shortcuts ("apple = red blob in the center") instead of the concept.
4. **Rare classes and small objects.** Detection datasets are long-tailed, and small objects are few; copy-pasting objects and oversampling helps (Kisantal et al., 2019).
5. **It is cheap.** In AlexNet, augmentation ran on CPU while the GPU trained the previous batch, so the schemes were "in effect, computationally free". Modern data loaders keep that property.
6. **The idea generalizes beyond images.** Speech hides time and frequency spans (SpecAugment), text drops/swaps/inserts synonyms (EDA), imbalanced tabular data gets synthetic minority points (SMOTE), and self-supervised learning uses augmentations to *define* its pretext task.

## Augmentation as regularization

The empirical signature of augmentation is easy to see: training accuracy goes *down*, validation accuracy goes *up*, and the gap between them shrinks. If training accuracy is still 100% after adding augmentation, the augmentation is not doing anything.

Three theoretical lenses explain the effect.

**Vicinal risk minimization (mixup, Zhang et al., 2018).** Instead of minimizing risk on the empirical points, minimize it on a *vicinity distribution* around them. Mixup builds virtual examples `x̃ = λx_i + (1−λ)x_j`, `ỹ = λy_i + (1−λ)y_j` with `λ ~ Beta(α, α)`. This "encourages the model to behave linearly in-between training examples", which reduces the oscillations a network makes when extrapolating. ERM is the `α → 0` limit.

**The kernel view (Dao et al., 2019).** Data augmentation can be modeled as a Markov process over transformations; the augmented dataset then behaves like a kernel method, and "data augmentation can be approximated by first-order feature averaging and second-order variance regularization components". In plain words: augmentation makes the learned function average over the orbit of each example (smoothing it along the symmetry), and independently shrinks the variance of the estimator. This is a sharper claim than "it's a regularizer" — regularization is only part of the story.

**The linear-model view (Wu et al., 2020).** For ridge regression with linear transformations: label-preserving transforms "improve estimation by enlarging the span of the training data", while transforms that mix data "improve estimation by playing a regularization effect". Mixing is not just more data; it is a penalty in disguise.

Everything else about augmentation as a regularizer follows from the strength knob: Cutout patch size, mixup's `α`, RandAugment's `M`, the number of TrivialAugment operations. Too weak does nothing, too strong underfits. Mixup with large `α` "leads to underfitting" (Zhang et al.), and heavy augmentation needs longer schedules to converge (DeiT trains 300 epochs with RandAugment + Mixup + CutMix + random erasing, and notes that "transformers require a strong data augmentation"). There is also a distinction from real data: augmented examples are "highly interdependent" (AlexNet), so the *effective* sample size grows much less than the raw multiplier suggests.

## The Running Example: A Tiny Fruit Classifier

A three-class classifier (apple, banana, grape) with 30 training images, 10 per class, all shot on a white studio background. Deployment is a grocery store: fluorescent light, fruit at odd angles, partial occlusion. The model will memorize 30 images quickly and generalize badly.

The numbers below are *illustrative* (they come from the section's long read, not from a benchmark run), but the qualitative pattern is what every augmentation ablation shows:

| pipeline | train acc | test acc |
|---|---|---|
| none | 100% | 42% |
| + geometric (flip, crop, rotate) | 95% | 61% |
| + color (jitter, grayscale) | 91% | 68% |
| + cutout | 88% | 72% |

Each step trades training accuracy for test accuracy. That trade is the signature from the previous section: the model can no longer memorize the exact 30 images, so it has to use features that survive the transforms. The final 88% training accuracy is not a failure; it is evidence that the model stopped fitting noise.

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="Line chart of the fruit classifier: training accuracy falls from 100 to 95, 91 and 88 percent as geometric, color and cutout augmentation are added, while test accuracy rises from 42 to 61, 68 and 72 percent. The gap shrinks from 58 to 16 points.">
<text class="s wa" x="20" y="18">train acc</text>
<text class="s ok" x="110" y="18">test acc</text>
<path class="ln" d="M70,32 V190 H462"/>
<text class="s m" x="64" y="44" text-anchor="end">100%</text>
<text class="s m" x="64" y="194" text-anchor="end">40%</text>
<path class="lw" d="M110,40 L215,52.5 L320,62.5 L425,70"/>
<path class="lo" d="M110,185 L215,137.5 L320,120 L425,110"/>
<circle class="fw" cx="110" cy="40" r="3.5"/>
<circle class="fo" cx="110" cy="185" r="3.5"/>
<text class="s" x="110" y="32" text-anchor="middle">100</text>
<text class="s" x="104" y="200" text-anchor="end">42</text>
<circle class="fw" cx="215" cy="52.5" r="3.5"/>
<circle class="fo" cx="215" cy="137.5" r="3.5"/>
<text class="s" x="215" y="44.5" text-anchor="middle">95</text>
<text class="s" x="215" y="130" text-anchor="middle">61</text>
<circle class="fw" cx="320" cy="62.5" r="3.5"/>
<circle class="fo" cx="320" cy="120" r="3.5"/>
<text class="s" x="320" y="54.5" text-anchor="middle">91</text>
<text class="s" x="320" y="112.5" text-anchor="middle">68</text>
<circle class="fw" cx="425" cy="70" r="3.5"/>
<circle class="fo" cx="425" cy="110" r="3.5"/>
<text class="s" x="425" y="62" text-anchor="middle">88</text>
<text class="s" x="425" y="102.5" text-anchor="middle">72</text>
<path class="ln dash" d="M110,46 V179"/>
<text class="s m" x="118" y="116">gap 58</text>
<path class="ln dash" d="M425,76 V104"/>
<text class="s m" x="419" y="94" text-anchor="end">gap 16</text>
<text class="s" x="110" y="216" text-anchor="middle">none</text>
<text class="s" x="215" y="216" text-anchor="middle">+geometric</text>
<text class="s" x="320" y="216" text-anchor="middle">+color</text>
<text class="s" x="425" y="216" text-anchor="middle">+cutout</text>
</svg>
<figcaption>Illustrative: each augmentation lowers train accuracy a little and lifts test accuracy, shrinking the gap from 58 to 16 points.</figcaption>
</figure>

## Geometric Transforms — Rearranging Where Pixels Live

Geometric transforms move pixels; they are the oldest family and still the most useful, because the world rarely frames an object the same way twice.

**Horizontal flip** (p = 0.5) is the default for natural images: it doubles the effective dataset for free. **Vertical flip** is only safe when gravity is irrelevant (aerial, satellite, microscopy, pathology). Think per domain: a flipped banana is odd but still a banana; a flipped chest X-ray is a lie about anatomy.

**Random crop + resize** is the single strongest classification augmentation. `RandomResizedCrop` in torchvision defaults to `scale=(0.08, 1.0)` and `ratio=(0.75, 1.333)`, which is literally the recipe reported for GoogLeNet: patches "whose size is distributed evenly between 8% and 100% of the image area and whose aspect ratio is chosen randomly between 3/4 and 4/3". It teaches that an object is still itself when only part of it is visible, and when it appears at different scales. It is also the augmentation that most needs domain review: an 8% crop of a 2000×2000 medical image throws away 92% of the diagnostic content.

**Rotation** (±15° for natural photos) handles the fact that nobody holds a camera level. Larger rotations (90/180/270, full 360 sampling) are fair for pathology, satellite and microscopy, where orientation carries no meaning.

**Affine and perspective** bundle rotation, scale, translation and shear; small amounts simulate a slightly off-center camera. As a rule of thumb from the long read, keep shear below 10° and perspective below 5%, or a banana starts to look melted.

**Elastic distortions** apply smooth random displacement fields; they were the classic trick for handwritten digits and remain common in medical imaging, where tissue deforms. The survey lists "elastic" among the standard geometric augmentations alongside rotation, shearing, scaling, flipping and cropping.

The annotation trap lives here. For a detector, every spatial transform must transform the boxes: mirror the x coordinates, clip boxes to the crop, and drop boxes whose visible fraction falls below a threshold. For segmentation, the mask must get the same transform with *nearest-neighbor* interpolation, or boundaries become fractional classes. Albumentations makes this explicit with `bbox_params` (`min_visibility`, label fields) and by passing `image=..., mask=...` through the same `Compose`; Detectron2's docs make the same point.

## Color and Intensity Transforms

Geometric transforms change *where* pixels are; photometric transforms change *what they look like*. Lighting is the most common nuisance factor in deployment: fluorescent tubes, windows, spotlights, cheap cameras.

**Color jitter** perturbs brightness, contrast, saturation and hue. Brightness/contrast/saturation of ±0.2 are a sane start; keep hue small (±0.05 to 0.1) because large hue shifts produce colors that do not exist under any real light. torchvision's `ColorJitter` accepts factors for all four.

**Grayscale** (p = 0.05–0.1) forces shape and texture features and breaks the "green means outdoor" kind of shortcut. It is a bad idea when color is the label (ripeness, skin lesions, traffic lights).

**PCA color augmentation** (AlexNet) is the classic principled version: compute the 3×3 covariance of RGB pixels over the dataset, then add multiples of the principal components with magnitudes `α_i λ_i`, where `α_i ~ N(0, 0.1)`. It changes brightness and color along the directions real images actually vary.

**The order matters.** The standard pipeline is spatial → color → tensor → normalize. Color-jittering *after* normalization pushes pixels outside the range the pretrained weights expect; the model still "kind of works" and the accuracy hit is hard to diagnose. torchvision's own recommended pipeline ends with `Normalize` for exactly this reason, and d2l describes brightness changes as scaling the image before it becomes a normalized tensor.

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="Top row, the correct order: geometric transform, color jitter, convert to tensor, normalize. Bottom row, the bug: convert to tensor and normalize first, then color jitter, which leaves pixel values outside the expected range.">
<defs><marker id="p267r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p267r2w" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h ok" x="20" y="20">right order</text>
<rect class="bx" x="20" y="30" width="100" height="34" rx="4"/>
<text class="s" x="70" y="51" text-anchor="middle">crop, flip</text>
<path class="ln" d="M120,47 H133" marker-end="url(#p267r2a)"/>
<rect class="bx" x="135" y="30" width="100" height="34" rx="4"/>
<text class="s" x="185" y="51" text-anchor="middle">color jitter</text>
<path class="ln" d="M235,47 H248" marker-end="url(#p267r2a)"/>
<rect class="bx" x="250" y="30" width="100" height="34" rx="4"/>
<text class="s" x="300" y="51" text-anchor="middle">to tensor</text>
<path class="ln" d="M350,47 H363" marker-end="url(#p267r2a)"/>
<rect class="bxo" x="365" y="30" width="95" height="34" rx="4"/>
<text class="s" x="412" y="51" text-anchor="middle">normalize</text>
<text class="h wa" x="20" y="96">the bug</text>
<rect class="bx" x="20" y="106" width="100" height="34" rx="4"/>
<text class="s" x="70" y="127" text-anchor="middle">to tensor</text>
<path class="ln" d="M120,123 H133" marker-end="url(#p267r2a)"/>
<rect class="bx" x="135" y="106" width="100" height="34" rx="4"/>
<text class="s" x="185" y="127" text-anchor="middle">normalize</text>
<path class="ln" d="M235,123 H248" marker-end="url(#p267r2a)"/>
<rect class="bxw" x="250" y="106" width="100" height="34" rx="4"/>
<text class="s" x="300" y="127" text-anchor="middle">color jitter</text>
<path class="lw" d="M350,123 H363" marker-end="url(#p267r2w)"/>
<rect class="bxw" x="365" y="106" width="95" height="34" rx="4"/>
<text class="s" x="412" y="127" text-anchor="middle">off range</text>
<text class="s m" x="20" y="166">after normalize, jitter lands outside the expected range</text>
<text class="s m" x="20" y="184">the model still "kind of works", accuracy just drops</text>
</svg>
<figcaption>Color transforms must run before Normalize; afterwards they move pixels outside the distribution the model expects.</figcaption>
</figure>

## Cutout — Learning to See Without the Whole Picture

Cutout (DeVries & Taylor, 2017) is the simplest possible structural augmentation: pick a random square region of the image and mask it out (zero or mean value), keeping the label. On CIFAR-10 with a 16×16 patch and on SVHN with a 20×20 patch it set new state of the art at the time: 2.56%, 15.20% and 1.30% test error on CIFAR-10, CIFAR-100 and SVHN. Two implementation details from the paper matter: the patch is centered on a random pixel and *is allowed to extend past the image border*, which the authors found "critical to achieving good performance" (it keeps some examples nearly whole); and the patch size matters more than its shape.

The mechanism is dropout at the input. A model that can always rely on the stem of the apple learns a brittle single-feature rule; when the stem is sometimes gone, it must build redundant evidence (shape, skin texture, color). The same logic explains why Cutout helps robust recognition under occlusion.

**Random Erasing** (Zhong et al., 2020) generalizes it: erase a rectangle with random values instead of zeros, with random aspect ratio. In the paper's experiments `p = 0.5`, erased area 2%–40% of the image, aspect ratio 0.3–3.3; torchvision's `RandomErasing` defaults to `p=0.5`, `scale=(0.02, 0.33)`, `ratio=(0.3, 3.3)`.

Cutout's limitation motivates what comes next: the erased region carries no information at all. Mixing methods fix that.

## Advanced augmentation methods

**Mixing images and labels.** The family is best understood as a progression:

- **Cutout / Random Erasing**: delete a region, keep the hard label. Strength: forces redundancy. Weakness: wasted pixels.
- **mixup** (Zhang et al., 2018): convex-combine two images and their labels, `λ ~ Beta(α,α)`. Strength: smoother boundaries, better calibration, adversarial robustness. Weakness: ghostly, spatially incoherent images. `α ∈ [0.1, 0.4]` improved over ERM in the paper; large `α` underfits.
- **CutMix** (Yun et al., 2019): paste a patch from image B onto image A and mix labels by the *area* of each, `x̃ = M ⊙ x_A + (1−M) ⊙ x_B`, `ỹ = λy_A + (1−λ)y_B`. With `α = 1` (uniform λ) it gave +2.28% top-1 on ResNet-50 and +1.70% on ResNet-101 on ImageNet, and it also improved weakly supervised localization and transfer to detection.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="Three panels. Cutout: an apple with a black patch, label apple. MixUp: a whole-image blend of apple and banana, label 0.7 apple plus 0.3 banana. CutMix: an apple with a banana patch pasted in, label 0.9 apple plus 0.1 banana.">
<text class="h" x="80" y="22" text-anchor="middle">Cutout</text>
<text class="h" x="240" y="22" text-anchor="middle">MixUp</text>
<text class="h" x="400" y="22" text-anchor="middle">CutMix</text>
<rect class="bx" x="20" y="36" width="120" height="120"/>
<text x="80" y="102" text-anchor="middle">apple</text>
<rect class="fb" x="104" y="46" width="26" height="26"/>
<rect class="ln" x="104" y="46" width="26" height="26"/>
<rect class="bx" x="180" y="36" width="120" height="120"/>
<rect class="bxa dash" x="188" y="44" width="104" height="104"/>
<text x="240" y="94" text-anchor="middle">apple</text>
<text class="m" x="240" y="118" text-anchor="middle">banana</text>
<rect class="bx" x="340" y="36" width="120" height="120"/>
<text x="400" y="102" text-anchor="middle">apple</text>
<rect class="bxw" x="416" y="46" width="34" height="34"/>
<text class="s" x="80" y="180" text-anchor="middle">apple</text>
<text class="s" x="240" y="180" text-anchor="middle">0.7 apple +</text>
<text class="s" x="240" y="196" text-anchor="middle">0.3 banana</text>
<text class="s" x="400" y="180" text-anchor="middle">0.9 apple +</text>
<text class="s" x="400" y="196" text-anchor="middle">0.1 banana</text>
<text class="s wa" x="80" y="224" text-anchor="middle">zeros: wasted</text>
<text class="s wa" x="240" y="224" text-anchor="middle">ghostly blend</text>
<text class="s ok" x="400" y="224" text-anchor="middle">every pixel real</text>
</svg>
<figcaption>The three ways to mess with an image: erase, blend, paste. CutMix keeps local realism and uses every pixel.</figcaption>
</figure>

**Learning the policy.** Hand-tuning "which op, how strong" is itself a search problem:

- **AutoAugment** (Cubuk et al., 2019) treats the policy as a reinforcement-learning problem: a controller proposes sub-policies (two ops with probability and magnitude), the child model is trained, validation accuracy is the reward. It reached 1.5% error on CIFAR-10 and 83.5% top-1 on ImageNet. It also cost an enormous amount: the paper's Table 1 lists GPU hours per dataset (5,000 for CIFAR-10, 15,000 for ImageNet) estimated on Tesla P100s.
- **RandAugment** (Cubuk et al., 2020) collapses the search space to two interpretable numbers: `N` operations, each at magnitude `M`. No proxy task, no controller, "simple grid search" is enough; torchvision defaults to `N=2, M=9`. The paper's deeper finding is that the *optimal strength depends on model and dataset size*: larger networks want larger distortions, which is why a policy searched on a small proxy is suboptimal.
- **TrivialAugment** (Müller & Hutter, 2021) goes further: one randomly chosen augmentation per image, with a uniformly random magnitude. Zero hyperparameters, and the paper reports it outperforming previous methods on most benchmarks.
- **AugMix** (Hendrycks et al., 2020) mixes several augmented views and adds a Jensen–Shannon-divergence consistency loss between their predictions. It roughly halved CIFAR-10 corruption error, 28.4% → 12.4%, and 54.3% → 37.8% on CIFAR-100.

**Detection and segmentation.** Spatial coherence changes the game. **Mosaic** (YOLOv4, Bochkovskiy et al., 2020) composes four training images into one, adjusting all four sets of boxes; the paper notes it lets the model see four different contexts and that batch normalization computes statistics over four images per layer, "significantly reducing the need for a large mini-batch size". **Copy-paste** (Ghiasi et al., 2021) pastes object instances between images for instance segmentation and is especially strong for rare classes. **Small-object augmentation** (Kisantal et al., 2019) oversamples images containing small objects and copy-pastes small objects at higher resolution. Zoph et al. (2020) studied augmentation for detection directly: classification-style operations help detectors only a little, but a policy learned for detection added more than +2.3 mAP on COCO, and the best COCO policy transferred to other detection datasets.

**Generative and learned augmentation.** The survey covers the rest of the zoo: GAN-generated images, neural style transfer, feature-space augmentation (interpolating in embedding space), adversarial training, and meta-learning of augmentation policies. These are powerful but heavier than the geometric/mixing staples, and generative ones can add artifacts that the model learns.

**Test-time augmentation (TTA).** At inference, predict on several transformed versions and average. AlexNet already did this: 5 patches × 2 reflections = 10 predictions averaged at test time. The justification is the ensemble argument: different views make partly uncorrelated errors, so averaging cuts variance. It is not free: `k` views cost `k` forward passes. And the aggregation matters: a better aggregation than the plain average can be learned, and TTA can even flip correct predictions to incorrect ones on individual examples (Shanmugam et al., 2021).

**Modern recipes.** DeiT (Touvron et al., 2021) is a useful snapshot of where the defaults landed: RandAugment (chosen over AutoAugment after ablation), Mixup, CutMix, random erasing, and the conclusion that transformers need strong augmentation. SimCLR (Chen et al., 2020) makes the point for self-supervision: "no single transformation suffices to learn good representations"; the best pair is random crop + color distortion, partly because color histograms alone are enough to solve the pretext task without them.

**Other modalities, same idea.** SpecAugment (Park et al., 2019) warps the time axis and masks blocks of frequency channels and time steps on a spectrogram; EDA (Wei & Zou, 2019) does synonym replacement, random insertion, swap and deletion for text; SMOTE (Chawla et al., 2002) interpolates between minority-class points for imbalanced tabular data.

## What goes wrong

- **The label does not survive.** Flip on 6/9, chest X-rays, text, maps. Injecting label noise is worse than not augmenting.
- **Annotations and pixels drift apart.** Boxes not mirrored, masks jittered with the image, masks resized with bilinear interpolation. Nothing crashes; mAP just never improves.
- **Augmenting the validation set.** Random transforms make the metric noisy and incomparable across runs. Resize, center-crop, normalize is the validation pipeline.
- **Color after normalize.** The "off range" bug above.
- **Over-augmenting a small dataset.** Training loss never goes down, so the model underfits. Start with none, verify the model can memorize a tiny batch, then add one augmentation at a time.
- **Adding augmentation but keeping the old training schedule.** Wider distribution needs more epochs.
- **Applying a classification pipeline to detection/segmentation.** The transforms may look the same; the annotation handling is not.
- **Augmenting during debugging.** When the model isn't learning, turn augmentation off first; it is designed to make learning harder.

## The single fact

**Data augmentation is a prior expressed through data: each label-preserving transform teaches the model that a direction of variation is irrelevant (invariance) or must move the output predictably (equivariance), which both widens the training distribution toward deployment and regularizes the estimator (feature averaging, variance reduction, span enlargement). Pick transforms whose label survives, keep strength in the sweet spot, transform the annotations too, and never apply randomness at evaluation.**

## Sources

Primary papers read for this note (abstracts and full text):
- Dao, Gu, Ratner, Smith, De Sa, Ré, *A Kernel Theory of Modern Data Augmentation*, 2019. [arXiv:1803.06084](https://arxiv.org/abs/1803.06084)
- Wu, Zhang, Valiant, Ré, *On the Generalization Effects of Linear Transformations in Data Augmentation*, 2020. [arXiv:2005.00695](https://arxiv.org/abs/2005.00695)
- Azulay & Weiss, *Why do deep convolutional networks generalize so poorly to small image transformations?*, 2019. [arXiv:1805.12177](https://arxiv.org/abs/1805.12177)
- Cohen & Welling, *Group Equivariant Convolutional Networks*, 2016. [arXiv:1602.07576](https://arxiv.org/abs/1602.07576)
- Zhang, Cisse, Dauphin, Lopez-Paz, *mixup: Beyond Empirical Risk Minimization*, 2018. [arXiv:1710.09412](https://arxiv.org/abs/1710.09412)
- Yun et al., *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*, 2019. [arXiv:1905.04899](https://arxiv.org/abs/1905.04899)
- DeVries & Taylor, *Improved Regularization of Convolutional Neural Networks with Cutout*, 2017. [arXiv:1708.04552](https://arxiv.org/abs/1708.04552)
- Zhong, Zheng, Kang, Li, Yang, *Random Erasing Data Augmentation*, 2020. [arXiv:1708.04896](https://arxiv.org/abs/1708.04896)
- Cubuk, Zoph, Mane, Vasudevan, Le, *AutoAugment: Learning Augmentation Policies from Data*, 2019. [arXiv:1805.09501](https://arxiv.org/abs/1805.09501)
- Cubuk, Zoph, Shlens, Le, *RandAugment: Practical automated data augmentation with a reduced search space*, 2020. [arXiv:1909.13719](https://arxiv.org/abs/1909.13719)
- Müller & Hutter, *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation*, 2021. [arXiv:2103.10158](https://arxiv.org/abs/2103.10158)
- Hendrycks, Mu, Cubuk, Zoph, Gilmer, Lake, *AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty*, 2020. [arXiv:1912.02781](https://arxiv.org/abs/1912.02781)
- Krizhevsky, Sutskever, Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, 2012. [NIPS PDF](https://proceedings.neurips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)
- Szegedy et al., *Going Deeper with Convolutions*, 2015. [arXiv:1409.4842](https://arxiv.org/abs/1409.4842)
- He, Zhang, Ren, Sun, *Deep Residual Learning for Image Recognition*, 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Touvron et al., *Training data-efficient image transformers & distillation through attention* (DeiT), 2021. [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
- Chen, Kornblith, Norouzi, Hinton, *A Simple Framework for Contrastive Learning of Visual Representations* (SimCLR), 2020. [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- Bochkovskiy, Wang, Liao, *YOLOv4: Optimal Speed and Accuracy of Object Detection*, 2020. [arXiv:2004.10934](https://arxiv.org/abs/2004.10934)
- Ghiasi et al., *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*, 2021. [arXiv:2012.07177](https://arxiv.org/abs/2012.07177)
- Kisantal, Wojna, Murawski, Naruniec, Cho, *Augmentation for small object detection*, 2019. [arXiv:1902.07296](https://arxiv.org/abs/1902.07296)
- Zoph et al., *Learning Data Augmentation Strategies for Object Detection*, 2020. [arXiv:1906.11172](https://arxiv.org/abs/1906.11172)
- Recht, Roelofs, Schmidt, Shankar, *Do CIFAR-10 Classifiers Generalize to CIFAR-10?*, 2018. [arXiv:1806.00451](https://arxiv.org/abs/1806.00451)
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- Park et al., *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*, 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
- Wei & Zou, *EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks*, 2019. [arXiv:1901.11196](https://arxiv.org/abs/1901.11196)
- Chawla, Bowyer, Hall, Kegelmeyer, *SMOTE: Synthetic Minority Over-sampling Technique*, 2002. [arXiv:1106.1813](https://arxiv.org/abs/1106.1813)
- Shanmugam, Blalock, Balakrishnan, Guttag, *Better Aggregation in Test-Time Augmentation*, 2021. [arXiv:2011.11156](https://arxiv.org/abs/2011.11156)
- Shorten & Khoshgoftaar, *A survey on Image Data Augmentation for Deep Learning*, Journal of Big Data, 2019. [Open access](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-019-0197-0)

Libraries and docs:
- [torchvision transforms v2](https://pytorch.org/vision/stable/transforms.html) (defaults for `RandomResizedCrop`, `RandAugment`, `MixUp`, `CutMix`, `RandomErasing`, `ColorJitter`, `AutoAugment`, `TrivialAugmentWide`, `AugMix`)
- [d2l.ai, Image Augmentation](https://d2l.ai/chapter_computer-vision/image-augmentation.html)
- [Detectron2, Data Augmentation](https://detectron2.readthedocs.io/en/latest/tutorials/augmentation.html)
- [Ultralytics, YOLO data augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation/)
- [Albumentations API](https://albumentations.ai/docs/)
- [Kornia augmentation](https://kornia.readthedocs.io/en/latest/augmentation.html)
- [NVIDIA DALI](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/)

Internal starting point:
- The section long reads [ch09/03 Transfer Learning](../../book/ch09/03-transfer-learning.md) and [ch09/04 Image Augmentation](../../book/ch09/04-image-augmentation.md).
