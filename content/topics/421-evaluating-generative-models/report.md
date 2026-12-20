# 421 — Evaluating Generative Models

**Part:** 11 Retrieval, Search & Generative Models > Generative Model Families & Their Evaluation > Evaluating generative models
**Status:** done
**Method:** primary papers → notes → report

A classifier has a label to be right or wrong about. A generator does not. The whole field of
generative evaluation is a set of proxies for a question with no single answer: would a person
who asked for this be happy with what came out? This note goes through the proxies, what each
one actually measures, and where each one lies.

## The Problem No One Warned You About

Ask for "a watercolor lighthouse at sunset" and infinitely many correct answers exist. The
question is not *is this right?* but *is this good?* And "good" is at least three things that
fight each other:

- **Quality** (fidelity): does each sample look crisp, coherent, real?
- **Diversity** (coverage): does the model produce the full variety of the data, or one
  favourite sample again and again?
- **Faithfulness** (alignment): does the sample match the prompt or condition?

The tension is the point. Memorize ten beautiful paintings and replay them: quality is perfect,
diversity zero. Emit noise: diversity perfect, quality zero. Paint a gorgeous horse for a
lighthouse prompt: quality and diversity high, faithfulness zero. Any scalar metric is a
compromise between these axes, and a good evaluation reports which compromise it made.

```mermaid
flowchart TD
  G["Generated samples"] --> Q["Quality: do they look real?"]
  G --> D["Diversity: do they cover the data?"]
  G --> F["Faithfulness: do they match the prompt?"]
  Q --> IS["Inception Score"]
  Q --> FID["FID"]
  D --> FID
  D --> PR["Precision / Recall"]
  F --> CS["CLIP Score"]
  Q --> LP["LPIPS (paired images only)"]
  Q --> H["Humans: MOS, 2AFC, Elo"]
  FID --> GH["Goodhart: never one number"]
  CS --> GH
  PR --> GH
```

## A Tiny Art Gallery

A running example makes every metric concrete. You run a tiny gallery with five real paintings
(the reference set). Three AI artists each submit five paintings:

| Artist | What they make | Quality | Diversity | Faithfulness |
|---|---|---|---|---|
| **A** | five nearly identical, stunning landscapes | high | very low | high for one prompt |
| **B** | five wildly different, messy paintings | low | high | hit or miss |
| **C** | five decent, varied paintings | medium | medium | mostly on prompt |

Which artist wins? Every metric below crowns a different one, and that is the honest answer:
the metric encodes what you chose to value. Keep the three artists in mind.

## Comparing Distributions, Not Images

The key move that makes automatic evaluation possible: stop comparing individual images and
compare *distributions of images*. Two photos of the same cat shifted by one pixel are nearly
identical perceptually but far apart in raw pixel space, so pixel statistics are the wrong
space. Use features from a pretrained network instead.

The standard choice is InceptionV3, trained on ImageNet's 1,000 classes. Its early layers see
edges, middle layers textures, late layers objects. Cut the classification head and each image
becomes a 2,048-dimensional vector: a perceptual fingerprint of *what the image is about*
(Heusel et al., 2017, [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)). Feed the real set
and the generated set through it and you get two point clouds. Evaluation becomes a
two-sample test: how far apart are these clouds?

That reframing is powerful and also the source of most later trouble: every metric built on it
inherits the biases of the feature extractor.

## Inception Score — The Metric That Came First and Aged Worst

Inception Score (IS) is from Salimans et al., 2016, *Improved Techniques for Training GANs*
([arXiv:1606.03498](https://arxiv.org/abs/1606.03498)). Feed each generated image to
InceptionV3, get a class distribution `p(y|x)`, average over images to get the marginal `p(y)`,
then:

```text
IS = exp( E_x [ KL( p(y|x) || p(y) ) ] )
   = exp( H(p(y)) - E_x[ H(p(y|x)) ] )
```

The second form is the whole story. It rewards a **high-entropy marginal** (samples spread over
many classes: diversity) and **low-entropy conditionals** (each image confidently classified:
"objectness", read as quality). Higher is better. The authors used 50,000 samples because the
diversity half of the score needs enough samples to estimate (`50k` is stated in a footnote of
the paper).

Why it aged badly:

- **It never looks at real data.** It scores generated images in isolation. A model that makes
  perfect, diverse ImageNet images unrelated to your dataset still scores well.
- **It only knows ImageNet's 1,000 classes.** Faces, medical scans, satellite imagery, text
  rendering: the classifier has no honest opinion, and its confidence is not quality.
- **Confidently wrong counts as good.** Adversarial or oversaturated images can raise IS; the
  original paper itself warns that directly optimizing IS produces adversarial examples.
- **Mode dropping inside a class is invisible.** Fifty thousand different dogs and nothing else
  can still look diverse to the marginal.
- **Implementation and splits matter.** Different Inception weights and sample counts give
  different numbers, so cross-paper comparisons are shaky (Barratt & Sharma, 2018,
  [arXiv:1801.01973](https://arxiv.org/abs/1801.01973), show it fails to give useful guidance
  when comparing models).

In the gallery: Artist A, with five beautiful near-copies, gets high confidence per image but a
narrow marginal; Artist B gets a wide marginal with low confidence. IS is a quick sanity check
at best, never a primary metric.

## FID: The Math, the Intuition, the Flaws

Fréchet Inception Distance (FID) is also from Heusel et al., 2017
([arXiv:1706.08500](https://arxiv.org/abs/1706.08500)). Take the Inception feature clouds for
real and generated data, assume each is a multivariate Gaussian (the maximum-entropy
distribution for a given mean and covariance, as the paper notes), fit `(μ_r, Σ_r)` and
`(μ_g, Σ_g)`, and measure the Fréchet distance between them, which for Gaussians equals the
squared 2-Wasserstein distance:

```text
FID = || μ_r − μ_g ||²  +  Tr( Σ_r + Σ_g − 2 (Σ_r Σ_g)^(1/2) )
```

Lower is better; 0 means the two Gaussians coincide. The two terms tell different stories:

- **Mean term** `||μ_r − μ_g||²`: are the clouds in the same place? Faces vs landscapes blow
  this up. "Are you even in the right ballpark?"
- **Covariance term**: do the clouds have the same size, spread and tilt? Too small =
  mode collapse. Too big = spraying mass everywhere. Wrong tilt = learned wrong feature
  correlations.

In the gallery: A's tight cluster has a big covariance term, B's off-region cluster has a big
mean term, C wins on the compromise.

The flaws are equally important:

- **Gaussian assumption is false.** Inception features are not Gaussian; FID is an
  approximation of an approximation.
- **It inherits Inception's ImageNet bias.** Kynkäänniemi et al., 2022
  ([arXiv:2203.06026](https://arxiv.org/abs/2203.06026)) show FID's feature space is so close to
  ImageNet classification that simply aligning the top-N class histograms between generated
  and real sets lowers FID substantially *without improving the images*.
- **Sample-size bias.** FID is a biased estimator. The KID paper (Bińkowski et al., 2018,
  [arXiv:1801.01401](https://arxiv.org/abs/1801.01401)) shows FID estimates still carry strong
  bias at n = 10,000; the original FID paper itself used 50,000 generated images. CMMD
  (Jayasumana et al., 2023, [arXiv:2401.09603](https://arxiv.org/abs/2401.09603)) lists FID's
  poor sample complexity and inconsistent results across sample sizes among its core
  drawbacks, and shows FID can contradict human raters.
- **Preprocessing leaks points.** Bilinear vs bicubic resize, antialiasing and JPEG compression
  move FID by several points. The clean-fid library (Parmar et al.,
  [github.com/GaParmar/clean-fid](https://github.com/GaParmar/clean-fid)) exists because FFHQ
  images resized with other libraries' bicubic can differ by FID ≥ 6 from PIL's correct bicubic.
- **One number, two failures.** It cannot tell you whether quality fell or diversity collapsed.
- **It says nothing about the prompt.** For text-to-image, a good FID can hide total
  prompt mismatch.

Modern replacements worth knowing: **KID** (unbiased MMD² with a polynomial kernel on Inception
features, Bińkowski et al., 2018) and **CMMD** (unbiased MMD with an RBF kernel on richer CLIP
embeddings, Jayasumana et al., 2023), plus `clean-fid` for reproducibility.

## CLIP Score — When Faithfulness Matters

FID and IS never read the prompt. CLIP Score does. CLIP (Radford et al., 2021,
[arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) is trained contrastively on 400 million
image-text pairs, so its image and text encoders map both modalities into one shared space
where matching pairs land close together. The score is the cosine similarity between the
prompt embedding and the generated image embedding: higher = more aligned.

The CLIPScore paper (Hessel et al., 2021,
[arXiv:2104.08718](https://arxiv.org/abs/2104.08718)) is about image captioning and introduces
the reference-free caption metric. Its exact form is worth knowing because people quote
thresholds without it:

```text
CLIP-S(c, v) = 2.5 · max( cos(c, v), 0 )
```

With CLIP ViT-B/32, raw image-text cosines run roughly 0 to 0.4, so the 2.5 factor stretches
them toward [0, 1]; the score can exceed 1. A reference-augmented version, RefCLIP-S, takes a
harmonic mean with the best reference-caption similarity.

What it is blind to:

- **Image quality.** A blurry blob that CLIP reads as "lighthouse" can outscore a crisp painting
  whose lighthouse is slightly pink.
- **Compositionality.** CLIP is weak on counts, spatial relations, negation and text rendering.
  "a left hand holding a clock that reads 3:15" is exactly where it fails.
- **Bias.** CLIP learned from internet data; demographics, cultures and styles are not scored
  equally.
- **Circularity.** If the generator was guided or filtered by CLIP during sampling, you are
  grading it with the same metric you trained it on.
- **Backbone and prompt sensitivity.** CLIP-B/32, B/16 and L/14 give different numbers; the
  caption template ("a photo of …") changes the text embedding.

For the gallery: A scores high CLIP on its one prompt, B scores low on its misses, C is
moderately aligned across the board. CLIP is the faithfulness axis of the triangle, not a
quality metric.

## LPIPS — Measuring What Your Eyes Measure

Sometimes distribution comparison is not the question. In super-resolution, inpainting, style
transfer or compression you have a pair: reference image and output. How different do these two
specific images *look*?

PSNR treats every pixel error equally and SSIM is a shallow hand-designed function; both miss
what people notice. **LPIPS** (Learned Perceptual Image Patch Similarity), from Zhang et al.,
2018, *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*
([arXiv:1801.03924](https://arxiv.org/abs/1801.03924)), pushes both images through a pretrained
network (AlexNet or VGG), extracts features at several layers, normalizes and compares them
channel-wise with L2 distance, then weights channels with learned linear coefficients. The
weights are calibrated on human 2AFC similarity judgments collected in their BAPPS dataset; for
VGG the linear calibration learns only ~1,472 parameters on top of frozen features. Lower = more
perceptually similar.

The paper's real finding is that this works across architectures and even supervision types:
deep features are an emergent perceptual embedding, and they beat PSNR/SSIM by large margins on
human judgments.

Limits:

- **Paired only.** LPIPS compares two images; it cannot score an unconditional generator that
  has no reference.
- **It is a distance, not a quality score.** A blurry output can have a small LPIPS to a blurry
  reference.
- **Backbone-dependent.** AlexNet vs VGG vs a different layer set give different rankings.

Use it for image-to-image work, not for "is this generator good".

## Precision and Recall for Generators

FID is one number, which is convenient and frustrating: when it rises, did quality drop or
did diversity? Sajjadi et al., 2018
([arXiv:1806.00035](https://arxiv.org/abs/1806.00035)) borrowed classification's precision and
recall and gave them distributional meanings:

- **Precision**: what fraction of generated samples look like plausible real data? (quality)
- **Recall**: what fraction of the real distribution is covered by generated samples? (diversity)

The improved practical version (Kynkäänniemi et al., 2019,
[arXiv:1904.06991](https://arxiv.org/abs/1904.06991)) estimates each manifold non-parametrically:
for every sample, find its distance to the k-th nearest neighbour (they use k = 3, VGG-16
features, 50,000 samples); a sample is "inside" the other set's manifold if it falls within at
least one of those balls. Precision is the fraction of generated samples inside the real
manifold; recall is the fraction of real samples inside the generated manifold.

Naeem et al., 2020 ([arXiv:2002.09797](https://arxiv.org/abs/2002.09797)) showed this is still
unreliable: identical distributions do not score perfectly, outliers inflate the manifold, and
k is arbitrary. They replaced the counts with **density** (average number of real-sample balls
containing each generated sample: a smoother precision) and **coverage** (fraction of real
samples covered by at least one generated sample: a more stable recall).

In the gallery: A has precision 1.0 and terrible recall; B has low precision and better recall.
This is the pair that lets you answer "model got worse" with "quality is fine, diversity
dropped".

## The Likelihood Trap

If a model assigns probabilities, why not evaluate it by likelihood on held-out data? Theis,
van den Oord and Bethge, 2016 ([arXiv:1511.01844](https://arxiv.org/abs/1511.01844)) showed why
this is a trap: average log-likelihood, Parzen-window estimates and visual sample quality are
largely *independent* in high dimensions. High likelihood does not imply good samples, and good
samples do not imply high likelihood.

Two concrete failures:

- **Smearing**: spread probability mass thinly over the whole space. Every real test image gets
  a decent probability, but samples are blurry because no region gets enough mass.
- **Memorization**: put sharp spikes on a hundred training images. Samples look perfect, test
  images between spikes get near-zero likelihood.

The standard image likelihood number is **bits per dimension** (negative log-likelihood in base
2 divided by the number of pixels); lower is better. It measures something real, but not what
you care about when sample quality matters. The information-theoretic explanation is the
typical set: in high dimensions, the region where the data actually lives carries almost none
of the probability mass of a broad model.

## Mode Collapse and the Diversity-Quality Tradeoff

Mode collapse is a generator deciding variety is for other models: it finds a few outputs that
satisfy the objective and repeats them. It is famous in GANs and rarer but possible in
diffusion models (undertraining, class imbalance, very high guidance).

Ways to catch it:

- Generate a 64-image grid from different seeds and look: same pose, palette, composition?
- Compute pairwise feature distances between generated samples; a tight spike near zero is
  suspicious.
- Classify generated images and inspect the class histogram; 90% golden retriever is a red
  flag.
- Interpolate between two latent codes: a collapsed model jumps between modes, a healthy one
  changes gradually.
- Look at **recall/coverage**: collapsed generators keep decent precision and lose recall.

The tradeoff is not a bug, it is one knob. In GANs it is the **truncation trick** (BigGAN,
Brock et al., 2019, [arXiv:1809.11096](https://arxiv.org/abs/1809.11096)): scale latent codes
toward the mean, ψ < 1 gives prettier but less varied samples. In diffusion it is
**classifier-free guidance** (Ho & Salimans, 2022,
[arXiv:2207.12598](https://arxiv.org/abs/2207.12598)):

```text
noise_pred = unconditional + w · (conditional − unconditional)
```

At w = 1 you get the raw model (diverse, sometimes off-prompt); at w = 7.5 (a common Stable
Diffusion default) you get sharp, prompt-faithful, less varied images; past 20 you get
oversaturated repeats. As w rises, precision goes up and recall goes down.

This is why **FID without the guidance scale is not a result**. FID against w is U-shaped:
too low means poor quality, too high means collapsed diversity, and the minimum sits in
between. A model bragging about FID at an extreme setting is not better, just more truncated.
BigGAN at 128×128 ImageNet reported IS 166.5 and FID 7.4 with its truncation setup
([arXiv:1809.11096](https://arxiv.org/abs/1809.11096)): great numbers, but only meaningful with
the setting attached.

## Asking Humans (And Doing It Right)

Every automatic metric is a proxy for "would a human like this?" FID cannot see six fingers;
CLIP cannot see muddy colors; precision/recall cannot see lifelessness. Anything shipping to
production needs humans.

Three protocols:

- **MOS (mean opinion score)**: rate one image 1–5. Simple, but calibration differs wildly
  between raters.
- **2AFC (two-alternative forced choice)**: show two images, ask which is better. People are far
  better at relative judgments; randomize sides and blind the rater.
- **Elo**: many pairwise comparisons turned into a ranking, as in chess or Chatbot Arena.

Practical points: a few hundred comparisons per model pair is usually enough to see a real
difference; always report inter-rater agreement (Fleiss' kappa, Krippendorff's alpha); design
the prompt set around known failure modes (text, hands, counts, rare objects), not random
prompts. A model that aces "a photo of a dog" has not been evaluated.

## Goodhart's Law

"When a measure becomes a target, it ceases to be a good measure." The line is usually
attributed to Goodhart via Marilyn Strathern's 1997 paraphrase, and generative evaluation is a
textbook case. Once FID became the number to minimize:

- tune guidance/truncation until FID hits its sweet spot, hiding the diversity loss;
- match the reference preprocessing pipeline and gain points from resize/JPEG details;
- generate at the resolution Inception likes, not the model's target resolution;
- report on a convenient subset with a convenient reference set.

CLIP Score is more vulnerable still, because a generator can be optimized *against CLIP* and
then evaluated with it. The defense is not one better metric. It is a portfolio from different
underlying models, plus human evaluation, plus methodological transparency: FID, CLIP Score,
precision/recall, guidance scale, sample size, reference split, resize pipeline. A model that
improves on all fronts is probably better; a model that improves one while regressing others
is probably gaming the number.

## Practical Checklist

- **Unconditional image generation**: FID@50k (clean-fid), precision/recall or density/coverage,
  KID or CMMD as unbiased companions, sample grid.
- **Text-to-image**: FID, CLIP Score, a compositional benchmark, and human 2AFC. Report the
  guidance scale.
- **Paired restoration (SR, inpainting, style)**: LPIPS, plus PSNR/SSIM as references, plus human
  preference.
- **Likelihood models**: bits/dim for density work, but never as the only evidence of sample
  quality.
- **Anything shipped**: human evaluation, with agreement numbers, on prompts built from failure
  modes.

## Recall

1. What three dimensions of "good" fight each other?
2. What do the two terms of FID measure?
3. Why can Inception Score be high for a model that ignores your dataset?
4. What does CLIP Score measure, and what is it blind to?
5. What do precision and recall mean for a generator?
6. Why is likelihood a trap?
7. Why must you report the guidance scale with FID?

<details><summary>Answers</summary>

1. Quality (crisp, coherent samples), diversity (coverage of the data), faithfulness (matches
   the prompt).
2. Mean term: distance between cloud centers. Covariance term: difference in size, spread and
   tilt of the clouds.
3. It only looks at generated images through an ImageNet classifier: it never compares to real
   data, and it rewards confident predictions plus a spread-out marginal, which a different
   dataset's images can satisfy.
4. Cosine similarity between CLIP embeddings of prompt and image: semantic alignment. It is
   blind to image quality, compositionality and bias, and it is circular if the generator was
   CLIP-guided.
5. Precision: fraction of generated samples that look like real data (quality). Recall:
   fraction of the real distribution covered by generated samples (diversity).
6. High likelihood can come from smearing mass (blurry samples) or memorization (perfect
   samples, near-zero test likelihood); likelihood and sample quality are largely independent
   in high dimensions.
7. Guidance trades quality against diversity, so a good FID at an extreme setting may just be
   a truncated model; the FID-vs-guidance curve is U-shaped and only meaningful with the
   setting attached.

</details>

## Sources

Primary papers read for this note:

- Salimans et al., *Improved Techniques for Training GANs* (IS), 2016:
  [arXiv:1606.03498](https://arxiv.org/abs/1606.03498)
- Heusel et al., *GANs Trained by a Two Time-Scale Update Rule…* (FID), 2017:
  [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
- Barratt & Sharma, *A Note on the Inception Score*, 2018:
  [arXiv:1801.01973](https://arxiv.org/abs/1801.01973)
- Theis et al., *A Note on the Evaluation of Generative Models*, 2016:
  [arXiv:1511.01844](https://arxiv.org/abs/1511.01844)
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*
  (CLIP), 2021: [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Hessel et al., *CLIPScore: A Reference-free Evaluation Metric for Image Captioning*, 2021:
  [arXiv:2104.08718](https://arxiv.org/abs/2104.08718)
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*
  (LPIPS), 2018: [arXiv:1801.03924](https://arxiv.org/abs/1801.03924)
- Sajjadi et al., *Assessing Generative Models via Precision and Recall*, 2018:
  [arXiv:1806.00035](https://arxiv.org/abs/1806.00035)
- Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing Generative Models*,
  2019: [arXiv:1904.06991](https://arxiv.org/abs/1904.06991)
- Naeem et al., *Reliable Fidelity and Diversity Metrics for Generative Models*, 2020:
  [arXiv:2002.09797](https://arxiv.org/abs/2002.09797)
- Bińkowski et al., *Demystifying MMD GANs* (KID), 2018:
  [arXiv:1801.01401](https://arxiv.org/abs/1801.01401)
- Kynkäänniemi et al., *The Role of ImageNet Classes in Fréchet Inception Distance*, 2022:
  [arXiv:2203.06026](https://arxiv.org/abs/2203.06026)
- Jayasumana et al., *Rethinking FID: Towards a Better Evaluation Metric for Image Generation*
  (CMMD), 2023: [arXiv:2401.09603](https://arxiv.org/abs/2401.09603)
- Brock et al., *Large Scale GAN Training for High Fidelity Natural Image Synthesis*
  (BigGAN), 2019: [arXiv:1809.11096](https://arxiv.org/abs/1809.11096)
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022:
  [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- clean-fid (reproducible FID preprocessing): [github.com/GaParmar/clean-fid](https://github.com/GaParmar/clean-fid)
