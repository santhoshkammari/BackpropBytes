# Evaluating Generative Models

## Idea
A generated image has no single right answer, so we judge quality, diversity and faithfulness. This section explains the main metrics (FID, IS, CLIP Score, LPIPS, precision/recall), their traps, and how to use humans well.

## Picture
```mermaid
flowchart TD
    accTitle: Evaluating Generative Models
    accDescr: Flowchart: Is this generator good?; Quality; Diversity; Faithfulness to prompt; Precision; Recall and coverage; ...
  A["Is this generator good?"] --> B["Quality"]
  A --> C["Diversity"]
  A --> D["Faithfulness to prompt"]
  B --> E["Precision"]
  C --> F["Recall and coverage"]
  B --> G["FID: compare feature distributions"]
  C --> G
  D --> H["CLIP Score"]
  A --> I["LPIPS: paired perceptual distance"]
  A --> J["Human eval: MOS, 2AFC, Elo"]
  G --> K["Goodhart's Law: use many metrics"]
  H --> K
```

Generative model papers love "FID = 3.5." Number alone settles nothing. What does number mean? If two models make different images from same prompt, which is *better*? What does "better" mean with no single right answer? Evaluating generative models has been hard ML problem since image generation took off around 2014.

## The Problem No One Warned You About

Classifier evaluation easy. Model predicts "cat." Label says "dog." Model wrong. Count right and wrong. Get accuracy. Straight path.

Generative models break this. Ask for "a watercolor painting of a lighthouse at sunset." Model makes image. Is it correct? Infinitely many valid watercolor lighthouses at sunset exist. No ground truth for comparison. Question not "is this right?" Question is "is this *good*?"

"Good" has at least three fighting dimensions. **Quality**: does each sample look crisp, coherent, realistic? **Diversity**: does model make wide variety, or same lighthouse again and again? **Faithfulness**: does image show what you asked for?

Tension lives here. Memorize ten beautiful lighthouse paintings, replay them: perfect quality, zero diversity. Output random noise: perfect diversity, zero quality. Make stunning photorealistic horse at dawn: high quality, strong diversity, zero faithfulness to lighthouse prompt. Any metric for "how good is this generator?" must balance all three forces. Hard problem.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A triangle with corners quality, diversity and faithfulness. Replaying ten memorized paintings sits away from diversity, random noise sits away from quality, and a perfect horse for a lighthouse prompt sits away from faithfulness. A good generator balances all three in the middle."><title>A triangle with corners quality, diversity and faithfulness. Replaying ten memorized paintings sits away from diversity, random noise sits away from quality, and a perfect horse for a lighthouse prompt sits away from faithfulness. A good generator balances all three in the middle.</title><desc>Each cheap trick wins two corners and loses the third; a good generator has to hold all three.</desc>
<text class="h" x="240" y="40" text-anchor="middle">Quality</text>
<text class="h" x="80" y="232" text-anchor="middle">Diversity</text>
<text class="h" x="400" y="232" text-anchor="middle">Faithfulness</text>
<path class="ln" d="M240,50 L400,210 L80,210 Z"/>
<circle class="fw" cx="320" cy="130" r="5"/>
<text class="s wa" x="330" y="126">replay 10 paintings</text>
<text class="s m" x="344" y="142">no diversity</text>
<circle class="fw" cx="160" cy="130" r="5"/>
<text class="s wa" x="150" y="126" text-anchor="end">horse at dawn</text>
<text class="s m" x="136" y="142" text-anchor="end">not faithful</text>
<circle class="fw" cx="92" cy="204" r="5"/>
<text class="s wa" x="20" y="254">random noise: no quality</text>
<circle class="fo" cx="240" cy="160" r="6"/>
<text class="s ok" x="240" y="184" text-anchor="middle">balance</text>
</svg>
<figcaption>Each cheap trick wins two corners and loses the third; a good generator has to hold all three.</figcaption>
</figure>

## A Tiny Art Gallery

Make this concrete. Build running example, return to it often. You run tiny art gallery commissioning AI-generated paintings. You have five real paintings — your "ground truth" for good art. You test three AI artists (generative models). Each makes five paintings.

**Artist A** makes five paintings. Stunning detail. Technical perfection. But all nearly identical — same landscape, same color palette, same composition. Visitors say "wow, beautiful" and "didn't I already see this one?"

**Artist B** makes five wildly different paintings — different styles, subjects, moods. But each messy: blurry edges, inconsistent lighting, visible artifacts. Visitors say "interesting variety" but buy none.

**Artist C** makes five paintings. Reasonably good-looking. Reasonably diverse. None beat Artist A's best. None match Artist B's range. Visitors find them... satisfying.

Which artist wins? Depends what you value. That is whole generative model evaluation problem in miniature. We return to these three artists for each metric. Different metrics crown different winners.

## Comparing Distributions, Not Images

Key insight makes automatic evaluation possible: stop comparing individual images. Compare *collections* of images instead. More precisely, compare statistical distribution of generated images against statistical distribution of real images.

Raw pixel distributions useless. Two photos of same cat, shifted one pixel right, look statistically different in pixel space but perceptually same. Need feature space matching human perception — "this is face," "this has fur texture," not "pixel (127, 42) has value 0.73."

Pretrained neural network helps here. Take InceptionV3, trained to classify ImageNet into 1,000 categories. Along way, network learns rich hierarchical features — edges in early layers, textures in middle layers, objects and scenes in later layers. Remove final classification layer. What remains: 2,048-dimensional feature vector for each image — perceptual fingerprint capturing what image *is about*, not what pixels happen to be.

Now feed real images through Inception. Get cloud of 2,048-dimensional points. Feed generated images through. Get another cloud. Ask: how similar are these two clouds? Clear statistical question. FID answers it.

<figure class="dg">
<svg viewBox="0 0 480 214" role="img" aria-label="Real images and generated images go through InceptionV3 with the final layer removed. Each image becomes a 2048-dimensional vector. Each cloud of vectors is fitted with a Gaussian, mean and covariance, and FID compares the two Gaussians."><title>Real images and generated images go through InceptionV3 with the final layer removed. Each image becomes a 2048-dimensional vector. Each cloud of vectors is fitted with a Gaussian, mean and covariance, and FID compares the two Gaussians.</title><desc>FID never compares pixels: both image sets become clouds of Inception features, and only the two fitted Gaussians are compared.</desc>
<defs><marker id="b1404a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="30" width="110" height="36" rx="5"/><text class="s" x="75" y="52" text-anchor="middle">real images</text>
<rect class="bxa" x="20" y="104" width="110" height="36" rx="5"/><text class="s" x="75" y="126" text-anchor="middle">generated</text>
<path class="ln" d="M130,48 H158" marker-end="url(#b1404a)"/><path class="ln" d="M130,122 H158" marker-end="url(#b1404a)"/>
<rect class="bx" x="160" y="30" width="120" height="110" rx="5"/><text x="220" y="78" text-anchor="middle">InceptionV3</text><text class="s m" x="220" y="96" text-anchor="middle">last layer cut</text>
<path class="ln" d="M280,48 H298" marker-end="url(#b1404a)"/><path class="ln" d="M280,122 H298" marker-end="url(#b1404a)"/>
<ellipse class="bxo" cx="340" cy="48" rx="40" ry="20"/><text class="s mono" x="340" y="52" text-anchor="middle">μ_r, Σ_r</text>
<ellipse class="bxa" cx="340" cy="122" rx="40" ry="20"/><text class="s mono" x="340" y="126" text-anchor="middle">μ_g, Σ_g</text>
<text class="s m" x="340" y="90" text-anchor="middle">2048-d each</text>
<path class="ln" d="M380,52 L408,72" marker-end="url(#b1404a)"/><path class="ln" d="M380,118 L408,98" marker-end="url(#b1404a)"/>
<rect class="bxa" x="410" y="62" width="56" height="46" rx="5"/><text class="h" x="438" y="90" text-anchor="middle">FID</text>
<text class="s m" x="20" y="176">fit each cloud with a Gaussian: mean μ, covariance Σ</text>
<text class="s wa" x="20" y="198">need ≈ 50,000 images for a stable score</text>
</svg>
<figcaption>FID never compares pixels: both image sets become clouds of Inception features, and only the two fitted Gaussians are compared.</figcaption>
</figure>

## FID: The Math, the Intuition, the Flaws

First time I saw FID formula, I thought: too complicated. Then I saw what it does. Opposite feeling. Elegant compression of hard problem into something computable in few lines of code. Let me show shift.

We have two clouds of feature vectors — real and generated. FID makes one big simplifying assumption: each cloud roughly looks like **multivariate Gaussian** — bell curve in 2,048 dimensions. Gaussian is fully described by mean (cloud center) and covariance matrix (cloud shape and spread). So for each image set, compute:

μ_real and Σ_real — mean vector and covariance matrix for real image features.

μ_gen and Σ_gen — same for generated image features.

**Fréchet distance** — also called Wasserstein-2 distance for Gaussians — between these two distributions is:

```text
FID = ||μ_real - μ_gen||² + Tr(Σ_real + Σ_gen - 2·(Σ_real · Σ_gen)^(1/2))
```

Two parts. Each tells different story. First part, `||μ_real - μ_gen||²`, is squared distance between cloud centers. If generated images are "about different things" than real images — faces training set, landscapes output — centers sit far apart. Term explodes. Think: "are you even in right ballpark?"

Second part uses covariance matrices. Harder to picture, but intuition helps. Imagine both clouds as 2D ellipses, not 2,048-dimensional blobs. Covariance matrix describes size, shape, orientation of each ellipse. If generated ellipse matches real one, term goes to zero. If generated ellipse too small (mode collapse — generator explores narrow region), too big (generator sprays features everywhere), or tilted wrong (generator learned wrong feature correlations), term grows.

<figure class="dg">
<svg viewBox="0 0 480 216" role="img" aria-label="Four ways the generated cloud can differ from the real cloud: the centers are apart, which the mean term catches; the cloud is too small, as in mode collapse; it is too spread out; or it is tilted, meaning wrong feature correlations. The last three raise the covariance term."><title>Four ways the generated cloud can differ from the real cloud: the centers are apart, which the mean term catches; the cloud is too small, as in mode collapse; it is too spread out; or it is tilted, meaning wrong feature correlations. The last three raise the covariance term.</title><desc>The mean term catches clouds in the wrong place; the covariance term catches clouds of the wrong size, spread or tilt.</desc>
<defs><marker id="b1404b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="65" y="26" text-anchor="middle">term 1: means</text>
<text class="s ac" x="297" y="26" text-anchor="middle">term 2: covariance shape</text>
<path class="gr" d="M14,34 H116 M128,34 H466"/>
<ellipse class="ln dash" cx="53" cy="108" rx="28" ry="16"/>
<ellipse class="bxa" cx="79" cy="90" rx="28" ry="16"/>
<path class="la" d="M53,108 L75,93" marker-end="url(#b1404b)"/>
<ellipse class="ln dash" cx="180" cy="100" rx="40" ry="22"/>
<ellipse class="bxw" cx="180" cy="100" rx="12" ry="7"/>
<ellipse class="ln dash" cx="295" cy="100" rx="26" ry="14"/>
<ellipse class="bxa" cx="295" cy="100" rx="46" ry="30"/>
<ellipse class="ln dash" cx="410" cy="100" rx="40" ry="16"/>
<ellipse class="bxa" cx="410" cy="100" rx="40" ry="16" transform="rotate(40 410 100)"/>
<text class="s" x="65" y="160" text-anchor="middle">means apart</text>
<text class="s" x="180" y="160" text-anchor="middle">too small</text>
<text class="s wa" x="180" y="176" text-anchor="middle">mode collapse</text>
<text class="s" x="295" y="160" text-anchor="middle">too big</text>
<text class="s m" x="295" y="176" text-anchor="middle">spread out</text>
<text class="s" x="410" y="160" text-anchor="middle">tilted</text>
<text class="s m" x="410" y="176" text-anchor="middle">wrong correlation</text>
<text class="s m" x="20" y="206">dashed: real cloud · solid: generated cloud</text>
</svg>
<figcaption>The mean term catches clouds in the wrong place; the covariance term catches clouds of the wrong size, spread or tilt.</figcaption>
</figure>

Lower FID is better. FID = 0 means two Gaussians are identical — generated distribution is indistinguishable from real one in Inception feature space. State-of-the-art ImageNet 256×256 models now reach FID around 1.5–2.0. FID of 50 means visibly poor samples.

Back to art gallery. Artist A — beautiful but identical paintings — would have low mean distance because paintings look "real" in feature space, but large covariance term because generated cloud is tiny versus real one. All five feature vectors cluster tight. Artist B — diverse but messy — might have large mean distance because blurry artifact-ridden images land in different feature regions than clean ones. Artist C — balanced — likely gets best FID. Not perfect on either axis. Best compromise.

<figure class="dg">
<svg viewBox="0 0 480 232" role="img" aria-label="Three panels in feature space, each with the real cloud and five real paintings. Artist A's five paintings sit in one tight spot inside the real cloud. Artist B's are spread out and mostly outside it. Artist C's spread like the real ones, which gives the best FID."><title>Three panels in feature space, each with the real cloud and five real paintings. Artist A's five paintings sit in one tight spot inside the real cloud. Artist B's are spread out and mostly outside it. Artist C's spread like the real ones, which gives the best FID.</title><desc>FID punishes A for a cloud that is too tight and B for a cloud in the wrong place; C wins by being close on both.</desc>
<text class="h" x="85" y="24" text-anchor="middle">Artist A</text>
<text class="h" x="240" y="24" text-anchor="middle">Artist B</text>
<text class="h" x="395" y="24" text-anchor="middle">Artist C</text>
<ellipse class="ln dash" cx="85" cy="100" rx="56" ry="34"/>
<ellipse class="ln dash" cx="240" cy="100" rx="56" ry="34"/>
<ellipse class="ln dash" cx="395" cy="100" rx="56" ry="34"/>
<circle class="fm" cx="50" cy="90" r="3"/><circle class="fm" cx="75" cy="118" r="3"/><circle class="fm" cx="100" cy="80" r="3"/><circle class="fm" cx="115" cy="108" r="3"/><circle class="fm" cx="85" cy="100" r="3"/>
<circle class="fm" cx="205" cy="90" r="3"/><circle class="fm" cx="230" cy="118" r="3"/><circle class="fm" cx="255" cy="80" r="3"/><circle class="fm" cx="270" cy="108" r="3"/><circle class="fm" cx="240" cy="100" r="3"/>
<circle class="fm" cx="360" cy="90" r="3"/><circle class="fm" cx="385" cy="118" r="3"/><circle class="fm" cx="410" cy="80" r="3"/><circle class="fm" cx="425" cy="108" r="3"/><circle class="fm" cx="395" cy="100" r="3"/>
<circle class="fa" cx="97" cy="92" r="4"/><circle class="fa" cx="101" cy="96" r="4"/><circle class="fa" cx="95" cy="98" r="4"/><circle class="fa" cx="99" cy="88" r="4"/><circle class="fa" cx="103" cy="94" r="4"/>
<circle class="fw" cx="262" cy="138" r="4"/><circle class="fw" cx="296" cy="112" r="4"/><circle class="fw" cx="306" cy="146" r="4"/><circle class="fw" cx="228" cy="150" r="4"/><circle class="fw" cx="298" cy="80" r="4"/>
<circle class="fo" cx="365" cy="88" r="4"/><circle class="fo" cx="387" cy="116" r="4"/><circle class="fo" cx="413" cy="84" r="4"/><circle class="fo" cx="427" cy="110" r="4"/><circle class="fo" cx="397" cy="102" r="4"/>
<text class="s" x="85" y="164" text-anchor="middle">tight cluster</text>
<text class="s wa" x="85" y="180" text-anchor="middle">covariance term big</text>
<text class="s" x="240" y="164" text-anchor="middle">spread, off-region</text>
<text class="s wa" x="240" y="180" text-anchor="middle">mean term big</text>
<text class="s" x="395" y="164" text-anchor="middle">matches spread</text>
<text class="s ok" x="395" y="180" text-anchor="middle">best FID</text>
<text class="s m" x="20" y="218">dashed ring + small dots: 5 real paintings</text>
</svg>
<figcaption>FID punishes A for a cloud that is too tight and B for a cloud in the wrong place; C wins by being close on both.</figcaption>
</figure>

That is FID: compromise metric. It captures quality and diversity in one number. Big strength. Fundamental limit. It cannot tell *which* problem you have — "images are ugly" and "images not varied enough" collapse into same big number.

#### ⚠️ FID's Practical Gotchas

Gaussian assumption matters. Inception features are not truly Gaussian, so FID is approximation of approximation. You need roughly 50,000 generated images for stable estimate — with 1,000 images, score can swing by ±10 between runs. Preprocessing pipeline matters more than expected: bilinear vs. bicubic resize before Inception can shift FID by several points. `clean-fid` exists to standardize all this. Use it.

## Inception Score — The Metric That Came First and Aged Worst

Before FID came **Inception Score** (IS), introduced by Salimans et al. in 2016. Idea sounds clever first time. Then you think harder. It unravels.

Idea has two halves. First, feed each generated image through InceptionV3. It outputs probability distribution over 1,000 ImageNet classes. If image is clear and recognizable — sharp dog photo — classifier should be *confident*: p(y|x) should be peaked, with most mass on one class. Low entropy means image "looks like something." Quality signal.

Second, look at *marginal* distribution p(y) across all generated images — average of per-image predictions. If model generates diverse images, this marginal should spread across many classes. High entropy means variety. Diversity signal.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Left: for one clear generated image, the class probabilities p(y given x) have one tall bar, low entropy. Right: averaged over all generated images, p(y) is spread flat over many classes, high entropy. Inception Score is exp of the average KL divergence between the two."><title>Left: for one clear generated image, the class probabilities p(y given x) have one tall bar, low entropy. Right: averaged over all generated images, p(y) is spread flat over many classes, high entropy. Inception Score is exp of the average KL divergence between the two.</title><desc>IS rewards sharp per-image predictions and a spread-out average, but it never checks the images against real data.</desc>
<text class="h" x="20" y="24">p(y | x): one image</text>
<text class="h" x="260" y="24">p(y): all images</text>
<path class="ln" d="M20,160 H220 M260,160 H460"/>
<rect class="bx" x="22" y="154" width="16" height="6"/><rect class="bx" x="42" y="156" width="16" height="4"/><rect class="bx" x="62" y="152" width="16" height="8"/><rect class="bxa" x="82" y="50" width="16" height="110"/><rect class="bx" x="102" y="155" width="16" height="5"/><rect class="bx" x="122" y="157" width="16" height="3"/><rect class="bx" x="142" y="153" width="16" height="7"/><rect class="bx" x="162" y="156" width="16" height="4"/><rect class="bx" x="182" y="154" width="16" height="6"/><rect class="bx" x="202" y="155" width="16" height="5"/>
<rect class="bxo" x="262" y="120" width="16" height="40"/><rect class="bxo" x="282" y="116" width="16" height="44"/><rect class="bxo" x="302" y="122" width="16" height="38"/><rect class="bxo" x="322" y="118" width="16" height="42"/><rect class="bxo" x="342" y="114" width="16" height="46"/><rect class="bxo" x="362" y="120" width="16" height="40"/><rect class="bxo" x="382" y="117" width="16" height="43"/><rect class="bxo" x="402" y="121" width="16" height="39"/><rect class="bxo" x="422" y="115" width="16" height="45"/><rect class="bxo" x="442" y="119" width="16" height="41"/>
<text class="s m" x="120" y="176" text-anchor="middle">classes</text>
<text class="s m" x="360" y="176" text-anchor="middle">classes</text>
<text class="s ac" x="20" y="196">peaked: clear image</text>
<text class="s ok" x="260" y="196">flat: many classes</text>
<text class="s mono" x="20" y="214">IS = exp(E_x[KL(p(y|x) ‖ p(y))])</text>
<text class="s wa" x="20" y="232">never looks at real images</text>
</svg>
<figcaption>IS rewards sharp per-image predictions and a spread-out average, but it never checks the images against real data.</figcaption>
</figure>

IS combines both with KL divergence:

```text
IS = exp(E_x[KL(p(y|x) || p(y))])
```

Higher is better. Real ImageNet images score around 250. Good GAN circa 2018 scored 50–100.

Here system breaks. IS never compares against real images. It looks only at generated images in isolation. Model producing perfect, diverse ImageNet images with nothing to do with your training data would still score beautifully. Like restaurant critic rating food without checking what was ordered.

Worse: Inception classifier was trained on ImageNet's 1,000 specific classes. If you generate faces, medical scans, satellite imagery, or anything outside those categories, classifier has no idea what it sees. Asking it to judge face generator is like asking sommelier to judge cocktail competition.

Subtler problem too. If model generates 50,000 different-looking dogs — golden retrievers, poodles, huskies — and nothing else, IS may still look decent. Each dog image is confidently classified (quality ✓), and marginal may still spread across several dog-related classes (partial diversity ✓). Complete absence of cats, cars, everything else goes unpunished.

I still see IS in new papers sometimes. Historical convention keeps it alive. Fast to compute. Treat it as quick sanity check, never primary metric.

## CLIP Score — When Faithfulness Matters

FID and IS both miss something critical for modern text-to-image models like Stable Diffusion and DALL·E: they do not measure whether generated image matches text prompt. You can make world's most photorealistic image and score well on FID. But if prompt says "a cat sitting on the moon" and output is horse on beach, model failed.

CLIP Score attacks this directly. CLIP (Contrastive Language-Image Pre-training, from OpenAI) was trained on hundreds of millions of text-image pairs. It maps text and images into shared embedding space where related concepts land near each other. To compute CLIP Score, encode prompt and generated image separately, then measure cosine similarity between vectors:

```text
CLIP Score = cosine_similarity(CLIP_image(generated_image), CLIP_text(prompt))
```

Higher means better alignment. Above 0.30 usually means strong text-image correspondence. Below 0.20 means image probably ignores prompt.

Back to art gallery. You asked all three artists for "a stormy sea crashing against a red lighthouse." Artist A may make five identical but perfectly rendered lighthouses — high CLIP Score each time because images clearly match description. Artist B may make wildly varied scenes, but one is desert and another abstract splatter — low CLIP Scores for misses. Artist C may hit prompt reasonably well each time, with moderate CLIP Scores across board.

Catch: CLIP Score measures semantic alignment but is blind to image quality. Blurry low-resolution blob vaguely resembling lighthouse in storm can outscore photorealistic painting with lighthouse slightly pink instead of red. CLIP was trained on internet data with all its biases — some demographics, cultures, visual styles may score differently. Worst part: if generation model used CLIP-guided optimization during sampling, as many early diffusion models did, CLIP Score becomes circular. Model was trained to maximize same metric now used for evaluation. Like grading student with practice test.

## LPIPS — Measuring What Your Eyes Measure

Sometimes distribution comparison is not what you need. Simpler question: how different do these two specific images *look*?

This shows up constantly in image-to-image tasks: super-resolution (does upscaled image look like original?), inpainting (does filled region match surrounding context?), style transfer (is content preserved?). Traditional pixel metrics like PSNR and SSIM are bad at perceptual similarity. Two images can share identical PSNR but look wildly different to human because PSNR treats every pixel error equally — critical facial feature and irrelevant background texture count same.

**LPIPS** (Learned Perceptual Image Patch Similarity), introduced by Zhang et al. in 2018, uses same core insight as FID: deep network features capture what humans perceive. Feed both images through pretrained network (VGG, AlexNet), extract feature maps at several layers, compute channel-wise L2 distance at each layer, weight distances with learned coefficients, sum everything. Weights were calibrated against human perceptual judgments — real people saying "these two images look same" or "these look different."

Lower LPIPS means more perceptually similar. Paper title — "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" — sounds bold, but result holds up. LPIPS matches human similarity judgments far better than PSNR or SSIM. Default perceptual distance metric for paired image comparisons.

Limit is "paired." LPIPS compares two specific images — not distributions. You cannot use it for unconditional image generator producing images from scratch with no reference. For that, you still need FID or cousins.

## Precision and Recall for Generators

FID gives one number. Convenient. Frustrating. When FID rises, did quality drop or diversity collapse? You cannot tell. In 2019, Kynkäänniemi et al. proposed fix: split evaluation into two numbers, borrowing **precision** and **recall** from classification but giving them new meanings for generative models.

Ideas map cleanly onto art gallery. **Precision** asks: of generated paintings, what fraction look like plausible real paintings? Quality measurement. If Artist A makes five paintings and all five could fool gallery visitor, precision is 1.0. If Artist B makes five and only two look real, precision is 0.4.

**Recall** asks opposite: of real paintings in gallery collection, what fraction are "covered" by generated set? Diversity measurement. If gallery has landscapes, portraits, abstracts, and generator makes only landscapes, recall is low — whole categories missing. Artist A, with five identical landscapes, has low recall. Artist B, despite messiness, may cover more ground.

In practice, both are computed in Inception feature space with nearest-neighbor distances. Technical details build manifold estimate around each point set and measure overlap, but intuition matters most: precision catches quality failures, recall catches diversity failures. FID mixes both into one number; precision and recall separate them.

<figure class="dg">
<svg viewBox="0 0 480 266" role="img" aria-label="Two panels with the same real region and five real paintings. Artist A: five generated paintings sit inside the real region, precision 5 of 5, but their small neighbourhoods cover only 1 of 5 real paintings, low recall. Artist B: only 2 of 5 generated paintings fall inside, precision 0.4, but they cover 2 of 5 real paintings."><title>Two panels with the same real region and five real paintings. Artist A: five generated paintings sit inside the real region, precision 5 of 5, but their small neighbourhoods cover only 1 of 5 real paintings, low recall. Artist B: only 2 of 5 generated paintings fall inside, precision 0.4, but they cover 2 of 5 real paintings.</title><desc>Precision counts generated samples that land in the real region; recall counts real samples that some generated sample covers.</desc>
<text class="h" x="20" y="24">Artist A</text>
<text class="h" x="260" y="24">Artist B</text>
<ellipse class="ln dash" cx="120" cy="110" rx="90" ry="50"/>
<ellipse class="ln dash" cx="360" cy="110" rx="90" ry="50"/>
<circle class="fm" cx="60" cy="95" r="4"/><circle class="fm" cx="95" cy="135" r="4"/><circle class="fm" cx="125" cy="80" r="4"/><circle class="fm" cx="160" cy="125" r="4"/><circle class="fm" cx="190" cy="105" r="4"/>
<circle class="fm" cx="300" cy="95" r="4"/><circle class="fm" cx="335" cy="135" r="4"/><circle class="fm" cx="365" cy="80" r="4"/><circle class="fm" cx="400" cy="125" r="4"/><circle class="fm" cx="430" cy="105" r="4"/>
<circle class="bxa" cx="54" cy="102" r="14"/><circle class="bxa" cx="62" cy="88" r="14"/><circle class="bxa" cx="68" cy="100" r="14"/><circle class="bxa" cx="56" cy="92" r="14"/><circle class="bxa" cx="64" cy="106" r="14"/>
<circle class="fa" cx="54" cy="102" r="3"/><circle class="fa" cx="62" cy="88" r="3"/><circle class="fa" cx="68" cy="100" r="3"/><circle class="fa" cx="56" cy="92" r="3"/><circle class="fa" cx="64" cy="106" r="3"/>
<circle class="bxa" cx="340" cy="125" r="22"/><circle class="bxa" cx="395" cy="115" r="22"/><circle class="bxw" cx="290" cy="70" r="22"/><circle class="bxw" cx="455" cy="150" r="22"/><circle class="bxw" cx="360" cy="172" r="22"/>
<circle class="fa" cx="340" cy="125" r="3"/><circle class="fa" cx="395" cy="115" r="3"/><circle class="fw" cx="290" cy="70" r="3"/><circle class="fw" cx="455" cy="150" r="3"/><circle class="fw" cx="360" cy="172" r="3"/>
<text class="s ok" x="20" y="216">precision 5/5 = 1.0</text>
<text class="s wa" x="20" y="234">recall 1/5: low</text>
<text class="s wa" x="260" y="216">precision 2/5 = 0.4</text>
<text class="s ok" x="260" y="234">recall 2/5: wider</text>
<line class="gr" x1="240" y1="10" x2="240" y2="200"/>
<text class="s m" x="20" y="258">dashed: real region · grey dots: real · rings: generated</text>
</svg>
<figcaption>Precision counts generated samples that land in the real region; recall counts real samples that some generated sample covers.</figcaption>
</figure>

Naeem et al. refined this in 2020 with **density** and **coverage** as sturdier alternatives. Density measures how many generated samples cluster near each real sample — smoother precision. Coverage measures fraction of real samples with at least one generated neighbor — more stable recall. Less sensitive to outliers. More reliable with small sample sizes.

Precision/recall framing is useful because it forces you to name *which* failure mode worries you. When stakeholder says "model got worse," precision/recall lets you answer "quality is fine, diversity dropped" — much more actionable than "FID went up by 3 points."

## The Likelihood Trap

Tempting alternative exists. If generative model assigns probabilities to data — as VAEs, normalizing flows, and autoregressive models do — why not evaluate by likelihood on real test data? Model assigning higher probability to real images should be better. Right?

Sounds logical. Mostly wrong. Theis, van den Oord, and Bethge showed this in influential 2016 paper, "A Note on the Evaluation of Generative Models." Result still gives newcomers headaches.

Core problem: **high likelihood does not imply good samples, and good samples do not imply high likelihood**. These properties are independent. Model can assign high likelihood to real test images yet generate terrible samples. How? By smearing probability mass broadly across image space. It covers everything, gives real images reasonable probability, but samples come out blurry nonsense because mass is spread too thin.

Reverse case also happens. Model memorizing 100 training images and placing all probability on exact copies of those images will generate stunning samples — literal photographs — but assign near-zero likelihood to any test image outside memorized set.

<figure class="dg">
<svg viewBox="0 0 480 242" role="img" aria-label="Model 1 spreads a low, wide density over the whole space: real test images all get some probability, but samples are blurry. Model 2 puts sharp spikes on memorized training images: samples look perfect, but test images that fall between spikes get almost zero probability."><title>Model 1 spreads a low, wide density over the whole space: real test images all get some probability, but samples are blurry. Model 2 puts sharp spikes on memorized training images: samples look perfect, but test images that fall between spikes get almost zero probability.</title><desc>Likelihood and sample quality can point in opposite directions, so neither one stands in for the other.</desc>
<text class="h" x="20" y="22">Model 1: spread thin</text>
<text class="s ok" x="300" y="22">dots: real test images</text>
<path class="ln" d="M40,100 H440"/>
<path class="bxa" d="M40,100 C120,58 360,58 440,100 Z"/>
<circle class="fo" cx="120" cy="100" r="5"/><circle class="fo" cx="200" cy="100" r="5"/><circle class="fo" cx="280" cy="100" r="5"/><circle class="fo" cx="360" cy="100" r="5"/>
<text class="s wa" x="20" y="122">test p fine, but samples are blurry</text>
<text class="h" x="20" y="150">Model 2: memorized</text>
<path class="ln" d="M40,210 H440"/>
<path class="bxa" d="M144,210 L150,160 L156,210 Z"/><path class="bxa" d="M244,210 L250,160 L256,210 Z"/><path class="bxa" d="M324,210 L330,160 L336,210 Z"/>
<circle class="fo" cx="120" cy="210" r="5"/><circle class="fo" cx="200" cy="210" r="5"/><circle class="fo" cx="280" cy="210" r="5"/><circle class="fo" cx="360" cy="210" r="5"/>
<text class="s wa" x="20" y="232">sharp samples, but test p ≈ 0</text>
</svg>
<figcaption>Likelihood and sample quality can point in opposite directions, so neither one stands in for the other.</figcaption>
</figure>

Standard image likelihood metric is **bits per dimension**: negative log-likelihood in base 2, divided by pixel count. Lower is better. 3.5 bits per dimension on CIFAR-10 is decent; 3.0 is strong. But model with 3.0 can make worse-looking samples than model with 3.5. Feels wrong every time.

Information-theoretic explanation involves **typical set** — narrow band of probability where real data overwhelmingly lives in high-dimensional spaces. Practical lesson simple: never use likelihood alone for evaluation. It measures something real. Not thing you care about when sample quality matters.

## Mode Collapse — How to Catch a Generator Cheating

Mode collapse happens when generator decides variety is for other models. Instead of learning full training-data diversity, it grabs few outputs that satisfy training objective and repeats them again and again.

In GAN training, this is famous failure mode: generator finds few outputs that fool discriminator and replays them. In diffusion models, rarer but possible — can appear when model is undertrained, dataset has severe class imbalance, or guidance scale is too high.

Symptoms are easy if you know where to look. Generate grid of 64 images from different random seeds. If all look suspiciously similar — same pose, composition, color palette — you have mode collapse. Crude method. Works often. Visual inspection at fixed training intervals catches most mode collapse events in practice.

For quantitative diagnosis, recall and coverage from precision/recall framework help most. Mode-collapsed generator can have decent precision — few generated things look real — but terrible recall because it covers tiny slice of real data variety. FID will rise too, but as discussed, it will not tell you *why*. Recall will.

Another method: compute pairwise distances between generated samples in feature space. If distance distribution peaks tightly near zero, samples are suspiciously similar. You can also run pretrained classifier on generated images and inspect class distribution — if 90% of outputs are "golden retriever," something broke.

For GANs specifically, **latent interpolation** reveals much. Take two random latent codes z₁ and z₂. Generate images at evenly spaced points between them. If model learned smooth diverse manifold, interpolated images should change gradually. If model collapsed, interpolation gets jerky — abrupt jumps between few known modes, nothing between.

## The Diversity–Quality Tradeoff

Here is surprising part: in every deployed generative system I know, quality knob and diversity knob are same knob. Turn one way: quality rises, diversity falls. Turn other way: opposite. Every shipped model picks some compromise setting.

In GANs, this knob is **truncation trick**. StyleGAN samples latent codes from normal distribution. Truncation parameter ψ scales codes toward mean: z\_truncated = ψ · z. At ψ = 1.0, you get full untruncated distribution — maximum diversity but occasional ugly tail samples. At ψ = 0.5, images stay attractive but variety drops hard. At ψ = 0.0, every image is identical — average face. Picture normal distribution as landscape. Truncation builds fence closer and closer to center, keeping only safe territory.

In diffusion models, same knob is **classifier-free guidance** (CFG). During sampling, compute conditional prediction — what matches prompt — and unconditional prediction, then amplify difference:

```text
noise_pred = unconditional + guidance_scale × (conditional - unconditional)
```

At guidance\_scale = 1.0, you get raw model — diverse but sometimes ignores prompt. At 7.5 (Stable Diffusion default), images are sharp and prompt-faithful but less varied. At 20+, outputs become oversaturated and repetitive — model pushes every image toward most stereotypical interpretation of prompt.

This matters directly for evaluation. Plot FID against guidance scale and you get U-shaped curve: too low, images are poor quality (high FID); too high, diversity collapses (also high FID). Sweet spot sits in middle where FID is minimized. So always report guidance scale — or truncation ψ — alongside FID. Model bragging about FID = 2.0 at guidance\_scale = 30 is hiding diversity loss behind cherry-picked settings. Not better model. More aggressively truncated model.

Precision and recall make this tradeoff visible in way FID alone cannot. As guidance scale rises, precision goes up — each image looks better — and recall goes down — generator covers less of real distribution. Watching both numbers move while you turn knob says far more than watching one FID number bounce around.

<figure class="dg">
<svg viewBox="0 0 480 296" role="img" aria-label="Top: FID against guidance scale is U-shaped, high when guidance is too low (poor quality) and high when it is too high (diversity lost), with a sweet spot between. Bottom: as guidance rises, precision goes up and recall goes down. The Stable Diffusion default 7.5 and the distortion zone past 20 are marked."><title>Top: FID against guidance scale is U-shaped, high when guidance is too low (poor quality) and high when it is too high (diversity lost), with a sweet spot between. Bottom: as guidance rises, precision goes up and recall goes down. The Stable Diffusion default 7.5 and the distortion zone past 20 are marked.</title><desc>One knob trades quality for diversity, so FID alone hides which way a model was pushed; report the guidance scale with it.</desc>
<path class="gr dash" d="M170,30 V250 M363,30 V250"/>
<text class="s m" x="62" y="44" text-anchor="end">FID</text>
<path class="ln" d="M70,30 V125 H440"/>
<path class="lw" d="M70,45 C90,105 120,112 140,110 C220,104 320,80 440,40"/>
<circle class="fo" cx="130" cy="110" r="4"/>
<text class="s ok" x="130" y="94" text-anchor="middle">sweet spot</text>
<text class="s wa" x="84" y="40">too low: poor quality</text>
<text class="s wa" x="430" y="114" text-anchor="end">too high: diversity lost</text>
<text class="s m" x="176" y="142">SD default</text>
<path class="ln" d="M70,150 V250 H440"/>
<path class="lo" d="M70,230 C150,190 300,165 440,160"/>
<path class="lw" d="M70,165 C150,180 300,225 440,240"/>
<text class="s ok" x="380" y="152">precision ↑</text>
<text class="s wa" x="380" y="222">recall ↓</text>
<text class="s m" x="70" y="268" text-anchor="middle">1</text>
<text class="s m" x="170" y="268" text-anchor="middle">7.5</text>
<text class="s m" x="363" y="268" text-anchor="middle">20</text>
<text class="s m" x="255" y="288" text-anchor="middle">guidance scale w</text>
</svg>
<figcaption>One knob trades quality for diversity, so FID alone hides which way a model was pushed; report the guidance scale with it.</figcaption>
</figure>

## Asking Humans (And Doing It Right)

Every automatic metric here is proxy for real question: would human look at output and think it is good? FID cannot tell you model makes hands with six fingers. CLIP Score cannot tell you colors feel muddy. Precision/recall cannot tell you image is technically correct but aesthetically lifeless. Anything headed to production needs humans in loop.

Three main protocols exist. Each has different strength.

**Mean Opinion Score (MOS)** is simplest: show evaluator one image, ask for quality rating from 1 to 5. Problem is calibration — people use wildly different standards. Your 4 may be my 2. MOS works for rough absolute quality measurement but needs many ratings to average out noise.

**Two-Alternative Forced Choice (2AFC)** is what most serious evaluations use. Show two images side by side — one from model A, one from model B — and ask: "which is better?" Humans are much better at relative comparisons than absolute ratings. No need to agree on what "4" means; only which image is preferred. Randomize left/right positions, blind evaluators to model identity, get surprisingly consistent results.

**Elo ratings** extend 2AFC to many models. Run many pairwise comparisons, then use Elo algorithm — same one chess uses — to compute rating for each model. Every comparison updates ratings: beat higher-rated opponent, gain more points. After few hundred comparisons per model, rankings stabilize. Chatbot Arena uses this for LLM evaluation. Image generation leaderboards increasingly do same.

Practical guideline: 200 to 500 comparisons with 3 raters each is usually enough to detect statistically significant differences between two models. Always measure inter-rater agreement — Fleiss' kappa or Krippendorff's alpha — to find and remove unreliable annotators. Design prompt set carefully. Do not evaluate on random prompts. Target known failure modes: complex scenes, text rendering, human hands, unusual objects. Model doing well on "a photo of a dog" but failing on "a left hand holding a clock that reads 3:15" has not been evaluated hard enough.

## Goodhart's Law, or: When the Metric Becomes the Enemy

Economics gives one principle that haunts evaluation across machine learning, especially generative modeling. **Goodhart's Law**: "When a measure becomes a target, it ceases to be a good measure."

This is not abstract philosophy. Concrete practical problem. Once field decided FID was number to minimize, models started getting optimized — directly or indirectly — to produce images matching Inception feature statistics, whether or not humans actually like images.

FID can be gamed many ways. I have seen each one. Tune guidance scale or truncation to hit exact FID sweet spot and hide diversity loss behind shiny number. Adjust preprocessing pipeline to match reference pipeline and steal several FID points from implementation detail, not model improvement. Generate at resolution Inception likes, not resolution model targets. Report FID on convenient test subset, not full distribution.

CLIP Score is even more vulnerable. If generation pipeline includes CLIP-guided optimization — many early text-to-image systems did — then optimizing CLIP Score is circular. Model was trained to maximize same metric now reported as evidence of quality. Like measuring student learning with exact practice problems used in drilling.

Defense against Goodhart's Law is not one better metric. Defense is *collection* of metrics, measured by *different* underlying models, backed by human evaluation, and reported with full methodological transparency. Report FID *and* CLIP Score *and* precision/recall *and* guidance scale *and* sample size *and* preprocessing pipeline. Model improving on all fronts is genuinely better. Model improving on one while others regress is probably gaming system.

Most important lesson in this section: metrics are tools, not goals. Goal is model producing outputs humans actually want. Any single number claiming to capture that is lying to you, or to itself.

## Recall
1. What three dimensions of "good" fight each other when we judge a generator?
2. What do the two parts of the FID formula measure?
3. Why is Inception Score a weak metric?
4. What does CLIP Score measure, and what is it blind to?
5. What do precision and recall mean for a generator?
6. Why is likelihood a trap for evaluating sample quality?
7. Why must you report guidance scale (or truncation ψ) with FID?

<details><summary>Answers</summary>

1. Quality (crisp, coherent samples), diversity (wide variety), and faithfulness (shows what you asked for).
2. The first part, ||μ_real − μ_gen||², is the squared distance between the cloud centers. The second part, built from the covariance matrices, compares size, shape and orientation of the two clouds.
3. It never compares against real images, it only knows ImageNet's 1,000 classes, and it does not punish missing categories. Use it only as a quick sanity check.
4. Cosine similarity between CLIP embeddings of the prompt and the image, so it measures semantic alignment. It is blind to image quality, carries internet biases, and becomes circular if the generator used CLIP-guided optimization.
5. Precision: what fraction of generated samples look like plausible real data (quality). Recall: what fraction of real data is covered by the generated set (diversity).
6. High likelihood does not imply good samples, and good samples do not imply high likelihood. A model can smear probability broadly and make blurry samples, or memorize images and give test images near-zero likelihood.
7. The quality and diversity knob is the same knob. FID against guidance scale is U-shaped, so a good FID at an extreme setting can hide diversity loss.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [062 — Statistical Testing — Is Your Model Improvement Real?](../topics/062-statistical-testing-is-your-model-improvement-real.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [12 MLOps](../parts/12-mlops.html)
