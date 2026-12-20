# 425 — Controllable text-to-image & editing

**Part:** 11 Retrieval, Search & Generative Models > Diffusion → Flow Matching & Generative Applications > Controllable text-to-image & editing
**Status:** done
**Started:** 2026-12-21
**Method:** arXiv sweep (56 topic queries, 167 abstracts) → primary papers read in full → report

## What this note covers

Text-to-image went from a research demo to a commodity in about three years. The interesting part
for an engineer is what came after "type a prompt, get a picture": ways to say *where* things go,
*what* to change, and *how much* to change. This note follows that arc:

1. the conditional-diffusion frame every method shares,
2. the text-to-image revolution and its milestones (GLIDE, DALL-E 2, Imagen, SDXL),
3. grounding and ControlNet for spatial control,
4. editing: inpainting, outpainting, img2img,
5. inpainting and super-resolution as their own problems,
6. a cheat sheet for choosing a method.

Every claim with a number comes from the primary paper, linked inline. Sources are collected at the end.

## 1. The frame: a text-to-image model is a conditional denoiser

All the models below are the same object with different clothes. A diffusion model learns
`p(x)` by reversing a noise process: corrupt a clean image `x0` to `xt` with Gaussian noise, and
train a network `εθ(xt, t)` to predict the noise that was added (Ho et al., 2020:
https://arxiv.org/abs/2006.11239). Text-to-image makes it conditional, `p(x | c)`, by feeding a
text embedding into the denoiser.

The two mechanisms that matter for everything later:

**Cross-attention.** In latent diffusion the text is a sequence of embeddings and the image is a
sequence of latent patches. In every cross-attention layer the image features are queries and the
text features are keys and values (Rombach et al., 2022: https://arxiv.org/abs/2112.10752). That is
the only place text touches the image, which is why editing methods can reach in and reweight or
replace those attention maps.

**Classifier-free guidance (CFG).** During training, drop the caption some of the time and let the
model learn both `ε(xt, t, c)` and `ε(xt, t, ∅)`. At sampling, extrapolate away from the
unconditional prediction (Ho & Salimans, 2022: https://arxiv.org/abs/2207.12598):

```text
ε_guided = ε_uncond + s · (ε_cond − ε_uncond)
```

With `s = 1` this is plain conditional sampling. Stable Diffusion defaults around `s = 7.5`.
Larger `s` sharpens the image and follows the prompt harder, at the cost of diversity and, past
about 20, saturation and artifacts. The paper writes the same formula as `(1 + w)`, which is why
"guidance weight" and "guidance scale" differ by one across codebases. Negative prompts fall out of
the same arithmetic: use the embedding of what you want to avoid in place of `∅`.

One more shared fact: modern systems diffuse in a compressed latent space. A VAE turns a
`512×512×3` image into a `64×64×4` latent, 16,384 numbers instead of 786,432, a 48× reduction, and
the decoder turns the denoised latent back into pixels (Rombach et al., 2022). Editing and control
methods mostly operate on that latent.

## 2. The Text-to-Image Revolution

### Before 2021

Text-to-image existed, but it was either small or slow. GAN stacks such as StackGAN and AttnGAN
(2016–2018) produced `256×256` images that matched simple captions. DALL-E 1 (January 2021) showed
the autoregressive route: a discrete VAE compresses a `256×256` image to a `32×32` grid of tokens
from an 8192-word codebook, and a 12-billion-parameter transformer models text and image tokens as
one stream, trained on 250 million image-text pairs (Ramesh et al., 2021:
https://arxiv.org/abs/2102.12092). It worked, but sampling was one token at a time and resolution
was capped by the token grid.

Two 2021 results set up the explosion. CLIP trained a contrastive text-image embedding on 400M
pairs, giving a shared space where "a photo of a dog" lands near dog images. And DDPM showed that a
diffusion model trains with a plain MSE objective and beats GANs on likelihood-based image
quality (Ho et al., 2020). Diffusion was stable, covered the data distribution, and, crucially, was
*iterative*: every denoising step is a place where you can intervene. Control and editing are
built on that property.

### 2022: the year it clicked

- **GLIDE** (arXiv December 2021): a 3.5B text-conditional diffusion model at `64×64` plus a 1.5B
  upsampler to `256×256`. It compared CLIP guidance with classifier-free guidance and found humans
  preferred CFG (Nichol et al., 2022: https://arxiv.org/abs/2112.10741).
- **DALL-E 2** (April 6, 2022): generate a CLIP image embedding from text, then decode the image.
- **Imagen** (May 2022): a frozen T5-XXL text encoder plus a `64→256→1024` cascade.
- **Midjourney** (open beta July 12, 2022) and **Stable Diffusion** (public release August 22,
  2022): the second one with open weights.

Stable Diffusion is the hinge. Its U-Net had 860M parameters and its CLIP text encoder 123M, and
it ran at `512×512` on consumer GPUs
(https://en.wikipedia.org/wiki/Stable_Diffusion). Open weights meant thousands of people could
finetune, add adapters, and build tooling. ControlNet, LoRA, inpainting models and img2img
interfaces all landed in the following year. The frontier labs kept scaling; the open ecosystem
made the *control surface*.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Timeline from 2014 to 2024: GANs in 2014, DDPM in 2020, CLIP and DALL-E 1 in 2021, GLIDE DALL-E 2 and Imagen in 2022, Midjourney and Stable Diffusion in 2022, ControlNet SDXL and DALL-E 3 in 2023, SD3 MMDiT and FLUX in 2024.">
<text class="h" x="20" y="20">Text-to-image timeline</text>
<path class="gr" d="M60,36 V286"/>
<circle class="fa" cx="60" cy="52" r="4"/>
<text class="s mono m" x="50" y="57" text-anchor="end">2014</text>
<rect class="bx" x="76" y="38" width="384" height="26" rx="4"/>
<text class="s" x="86" y="56">GANs: first sharp small images</text>
<circle class="fa" cx="60" cy="88" r="4"/>
<text class="s mono m" x="50" y="93" text-anchor="end">2020</text>
<rect class="bx" x="76" y="74" width="384" height="26" rx="4"/>
<text class="s" x="86" y="92">DDPM: diffusion trains with plain MSE</text>
<circle class="fa" cx="60" cy="124" r="4"/>
<text class="s mono m" x="50" y="129" text-anchor="end">2021</text>
<rect class="bx" x="76" y="110" width="384" height="26" rx="4"/>
<text class="s" x="86" y="128">CLIP + DALL-E 1: text and image share a space</text>
<circle class="fa" cx="60" cy="160" r="4"/>
<text class="s mono m" x="50" y="165" text-anchor="end">2022</text>
<rect class="bxa" x="76" y="146" width="384" height="26" rx="4"/>
<text class="s" x="86" y="164">GLIDE, DALL-E 2, Imagen: guided text-to-image</text>
<circle class="fa" cx="60" cy="196" r="4"/>
<text class="s mono m" x="50" y="201" text-anchor="end">2022</text>
<rect class="bxa" x="76" y="182" width="384" height="26" rx="4"/>
<text class="s" x="86" y="200">Midjourney, Stable Diffusion: mass use, open weights</text>
<circle class="fa" cx="60" cy="232" r="4"/>
<text class="s mono m" x="50" y="237" text-anchor="end">2023</text>
<rect class="bx" x="76" y="218" width="384" height="26" rx="4"/>
<text class="s" x="86" y="236">ControlNet, SDXL, DALL-E 3: control and scale</text>
<circle class="fa" cx="60" cy="268" r="4"/>
<text class="s mono m" x="50" y="273" text-anchor="end">2024</text>
<rect class="bxo" x="76" y="254" width="384" height="26" rx="4"/>
<text class="s" x="86" y="272">SD3 MMDiT, FLUX: rectified-flow transformers</text>
</svg>
<figcaption>Two tracks: bigger models from the labs, and an open ecosystem that turned diffusion into an editable medium.</figcaption>
</figure>

### Why diffusion won

Four reasons, each of which shows up later in this note:

1. **Stable objective.** MSE on noise, no adversarial game, no mode collapse (Ho et al., 2020).
2. **Coverage.** Samples are diverse, which matters when you want to *edit* one sample rather than
   accept a single mode.
3. **A differentiable, iterative generator.** You can inject a mask, a depth map, an attention map,
   or a gradient at any step.
4. **A clean separation of concerns.** Text encoder, denoiser, decoder. Each can be swapped,
   frozen, or given a side branch.

## 3. Text-to-Image Milestones: GLIDE, DALL-E 2, Imagen, SDXL

| Model | When | Key numbers | What was new |
|---|---|---|---|
| DALL-E 1 | 2021 | 12B AR transformer, 250M pairs, `256²` | text and image tokens in one sequence |
| GLIDE | 2021–22 | 3.5B base `64²` + 1.5B upsampler `256²` | CFG beats CLIP guidance; inpaint fine-tune |
| DALL-E 2 | Apr 2022 | prior + 3.5B GLIDE decoder + 2 upsamplers | generate a CLIP image embedding first |
| Imagen | May 2022 | T5-XXL 4.6B, 2B base, 600M + 400M SR | language model beats bigger U-Net; dynamic thresholding |
| SD 1.5 | Aug 2022 | 860M U-Net, 123M text encoder, `512²` | open weights, latent space, consumer GPUs |
| SDXL | Jul 2023 | 2.6B U-Net, 817M text encoders, `1024²` | dual text encoder, size/crop conditioning, refiner |
| DALL-E 3 | Sep 2023 | undisclosed | recaptioned training data |
| SD3 | 2024 | 8B MMDiT | rectified flow + joint text/image attention |
| FLUX.1 | Aug 2024 | 12B | flow matching, RoPE, parallel attention |

Dates: DALL-E 2 announced April 6, 2022 (https://en.wikipedia.org/wiki/DALL-E); SD public
release August 22, 2022 (https://stability.ai/news/stable-diffusion-public-release); Midjourney
open beta July 12, 2022 (https://en.wikipedia.org/wiki/Midjourney); FLUX.1 August 1, 2024
(https://bfl.ai/announcements/24-08-01-bfl).

### GLIDE (2022): guidance settles the question

GLIDE was a 3.5B diffusion model at `64×64` with a 1.5B text-conditional upsampler to `256×256`
(Nichol et al., 2022: https://arxiv.org/abs/2112.10741). Its main experiment compared the two ways
to steer a text model:

- **CLIP guidance:** train a noised CLIP model and use its gradient to push samples toward the caption.
- **Classifier-free guidance:** train one model with caption dropout and extrapolate at sampling.

Human raters preferred CFG for both photorealism and caption similarity. GLIDE's CFG samples were
also preferred over DALL-E's, even when DALL-E used CLIP reranking. That result made CFG the
default in essentially every text-to-image model since.

GLIDE also fine-tuned the model for inpainting by adding four input channels, three for the masked
image and one for the mask, with the new weights initialized to zero (section 4.3 of the paper).
That is the ancestor of the dedicated inpainting model discussed in section 7.

### DALL-E 2 (2022): generate the embedding, not the pixels

DALL-E 2, or unCLIP, splits generation in two (Ramesh et al., 2022:
https://arxiv.org/abs/2204.06125):

1. **Prior:** text caption → CLIP image embedding. Tried autoregressive and diffusion priors; the
   diffusion prior was cheaper and better.
2. **Decoder:** CLIP image embedding → image. The decoder is the 3.5B GLIDE model, followed by two
   unconditional upsamplers, `64→256→1024`, using 27 and 15 DDIM steps.

Why bother with the CLIP bottleneck? Because the CLIP space already aligns text and images, and
because an embedding captures *semantics and style* while discarding incidental detail. That gives
image variations and interpolation for free: encode an image, perturb or interpolate its embedding,
decode. The cost is the bottleneck itself: a CLIP embedding is a lossy caption, so fine text and
exact spatial details are hard to recover.

### Imagen (2022): the text encoder matters most

Imagen is a cascade of pixel-space diffusion models conditioned on a frozen text encoder (Saharia
et al., 2022: https://arxiv.org/abs/2205.11487):

- **Text:** frozen T5-XXL, 4.6B parameters.
- **Base:** 2B-parameter model at `64×64`.
- **Super-resolution:** 600M model `64→256`, then 400M model `256→1024`, both text-conditional.
- **Sampling:** classifier-free guidance with 10% caption dropout, plus **dynamic thresholding**:
  clip the predicted `x0` to a percentile of its own values rather than to `[−1, 1]`, which keeps
  large guidance weights from saturating the image.

Results: zero-shot COCO FID 7.27, versus 12.4 for GLIDE and 10.4 for DALL-E 2, without training on
COCO. Human raters preferred it on DrawBench. The headline finding is counterintuitive: scaling
the *language model* improved both fidelity and alignment more than scaling the image diffusion
model. Text understanding was the bottleneck, not pixels.

### SDXL (2023): scale plus better conditioning

SDXL is the open-weights consolidation of these lessons (Podell et al., 2023:
https://arxiv.org/abs/2307.01952):

- a U-Net three times larger than SD 1.5, 2.6B parameters, plus 817M in the text encoders;
- **two text encoders**, CLIP ViT-L and OpenCLIP ViT-bigG, concatenated on the channel axis, plus a
  pooled embedding fed in as a vector;
- **micro-conditioning** on image size, crop offset, and aspect-ratio bucket, which lets it train on
  many aspect ratios without discarding small images (39% of the data would otherwise be dropped);
- a separate **refiner** model applied as img2img to the base output;
- native `1024×1024`.

In a user study, SDXL with the refiner was preferred 48.44% of the time, SDXL base 36.93%, SD 1.5
7.91%, SD 2.1 6.71%. The dual-encoder and size-conditioning ideas are the ones that propagated.

### After SDXL

- **DALL-E 3** attacked prompt following from the data side: train a bespoke captioner, recaption
  the training set with long descriptive captions, and train on those (Betker et al., 2023:
  https://cdn.openai.com/papers/dall-e-3.pdf). The paper's claim is that prompt-following improves
  substantially from better captions, not a bigger backbone. In the product, a language model also
  rewrites the user's prompt before generation (the repo's own long read,
  `content/book/ch14/03-modern-breakthroughs-in-generative-ai.md`).
- **SD3** replaced the U-Net with a **Multimodal Diffusion Transformer (MMDiT)**: separate weights
  for text and image streams, joint attention so text and image tokens see each other in every
  layer, and **rectified flow** training instead of the DDPM noise schedule (Esser et al., 2024:
  https://arxiv.org/abs/2403.03206). Its 8B model is the headline.
- **FLUX.1** is a 12B hybrid of multimodal and parallel diffusion transformer blocks, trained with
  flow matching, rotary position embeddings, and parallel attention (Black Forest Labs, August 1,
  2024: https://bfl.ai/announcements/24-08-01-bfl). Three variants: `pro` (API), `dev`
  (open weights, non-commercial), `schnell` (Apache 2.0, few-step).

The direction is clear: separate text and image encoders gave way to one transformer with both
modalities in the same attention; DDPM gave way to flow matching. But the *control* ideas in the
next section survived every architecture change, because they are about where to inject a signal,
not about the noise schedule.

## 4. Grounding text-to-image diffusion models for controlled high-quality generation

"Grounding" means conditioning on something more spatial than a caption: bounding boxes, keypoints,
segmentation maps, depth, edges, reference images. A caption is a weak layout specification; a box
or a depth map is a strong one. Grounding methods differ in *where* they inject that signal.

### 4.1 Four families of injection

1. **Dense control maps** via an auxiliary branch: ControlNet, T2I-Adapter, Composer. The map is
   aligned with the latent, so a convolution can fuse it at every scale.
2. **Sparse layout tokens** (boxes, keypoints) via new attention layers: GLIGEN, ObjectDiffusion.
   Each entity is a token with a location encoding, and attention lets the image tokens query it.
3. **Attention manipulation** at sampling: Prompt-to-Prompt, Attend-and-Excite, attention
   refocusing. No new weights; edit the cross-attention maps.
4. **Guidance-time gradients**: Universal Guidance, sketch-guided diffusion. Differentiate an
   arbitrary loss (segmentation, face recognition, detector) through the denoiser step.

### 4.2 GLIGEN: layout as tokens in new gated layers

GLIGEN (Li et al., 2023: https://arxiv.org/abs/2301.07093) freezes the pretrained text-to-image model
and inserts new **gated self-attention** layers that take the grounding tokens. Each bounding box is
encoded (its corner coordinates go through a Fourier-style embedding) and the phrase for that box is
encoded by the same text encoder. A gating mechanism starts near zero, so the pretrained model is
unchanged at first and gradually learns to use the new condition. At sampling you can use the
grounded layers for the first half of the steps and the original layers for the second half, which
keeps image quality high while still honoring the layout.

### 4.3 ObjectDiffusion: ControlNet architecture meets GLIGEN grounding

"Grounding Text-to-Image Diffusion Models for Controlled High-Quality Image Generation"
(arXiv 2501.09194, 2025) is a concrete combination: it modifies the ControlNet architecture to
integrate GLIGEN-style grounding, conditions on semantic and spatial information, and finetunes on
COCO2017. It is a good example of the field's pattern: the ideas are modular, so papers mix and
match the branch (ControlNet), the condition encoding (GLIGEN), and the data (COCO boxes).

### 4.4 Composer: decompose, then recompose

Composer (Wang et al., 2023: https://arxiv.org/abs/2302.09778) decomposes an image into factors
(caption, depth, sketch, color histogram) and trains one diffusion model with all of them as
conditions. At inference any subset can be supplied, so the same model does text-to-image,
depth-to-image, sketch-plus-palette, and so on. The design point is *compositionality*: conditions
are separate inputs rather than one tangled prompt.

### 4.5 Does it actually follow the layout?

Prompt adherence is measured with object-centric benchmarks, because FID and CLIPScore only give
a holistic number:

- **GenEval** checks object co-occurrence, position, count, and color with a detector pipeline
  (Ghosh et al., 2023: https://arxiv.org/abs/2310.11513).
- **T2I-CompBench++** has 8,000 compositional prompts in four groups (attribute binding, object
  relationships, numeracy, complex scenes) and a suite of metrics including detection-based and
  MLLM judges (Huang et al., 2023: https://arxiv.org/abs/2307.06350).

Both find the same failure modes: models are good at single objects, weaker at counts, spatial
relations, and binding a color to the right object. That is exactly the gap that box- and
map-based grounding fills.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two ways to ground a prompt. Left: bounding boxes for cat and dog become tokens in new gated self-attention layers added to a frozen model; the gate starts at zero. Right: a pose map goes into a trainable copy of the encoder, whose output passes through a zero convolution into the frozen decoder.">
<defs><marker id="r425a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r425a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Sparse layout: boxes as tokens</text>
<rect class="bx" x="20" y="32" width="190" height="110"/>
<rect class="bxa" x="32" y="48" width="80" height="50"/>
<text class="s" x="72" y="78" text-anchor="middle">cat</text>
<rect class="bxw" x="120" y="80" width="76" height="46"/>
<text class="s" x="158" y="108" text-anchor="middle">dog</text>
<path class="ln" d="M115,142 V172" marker-end="url(#r425a)"/>
<rect class="bxa" x="20" y="176" width="190" height="34" rx="4"/>
<text class="s" x="115" y="197" text-anchor="middle">new gated self-attention</text>
<text class="s m" x="20" y="234">base model frozen</text>
<text class="s m" x="20" y="254">gate starts at 0, learns slowly</text>
<text class="h" x="260" y="20">Dense map: side branch</text>
<rect class="bx" x="260" y="32" width="200" height="110"/>
<circle class="la" cx="330" cy="58" r="9"/>
<path class="la" d="M330,67 V96 M310,76 H350 M330,96 L315,126 M330,96 L345,126"/>
<text class="s m" x="420" y="46" text-anchor="middle">pose</text>
<path class="ln" d="M360,142 V172" marker-end="url(#r425a)"/>
<rect class="bxa" x="260" y="176" width="200" height="34" rx="4"/>
<text class="s" x="360" y="197" text-anchor="middle">trainable copy</text>
<path class="la" d="M360,210 V228" marker-end="url(#r425a2)"/>
<rect class="bxo" x="260" y="232" width="200" height="34" rx="4"/>
<text class="s" x="360" y="253" text-anchor="middle">zero conv → frozen decoder</text>
<text class="s m" x="260" y="286">starts silent; learns to steer</text>
</svg>
<figcaption>Layout grounding adds tokens through gated attention; dense grounding adds a side branch whose zero convolution starts silent. Both protect the pretrained model.</figcaption>
</figure>

## 5. ControlNet: giving the model a skeleton

Text is a bad geometry language. "A person standing with arms raised" does not specify the camera angle, the arm positions, or the silhouette. Applications that need spatial precision, such as fashion, architecture, and animation, need a condition that *is* the geometry: a pose skeleton, a depth map, an edge map, a segmentation mask.

### 5.1 The architecture

ControlNet (Zhang et al., 2023: https://arxiv.org/abs/2302.05543) starts from a pretrained text-to-image diffusion model, locks it, and creates a **trainable copy** of its encoder blocks (plus the middle block). The copy takes the same input `xt` plus the control map; its outputs are added back into the frozen decoder through **zero convolutions**.

The reason for the copy rather than finetuning the whole model is data. A control dataset (poses, edges) is maybe 100K pairs, whereas the base model saw billions of images. Full finetuning on the small set destroys the base model's knowledge; the locked model plus a small side branch keeps it.

### 5.2 Zero convolution

A zero convolution is an ordinary `1×1` convolution whose weights *and* bias are initialized to zero. Its output at step 0 is exactly zero:

```text
y = F(x) + Z(x),   Z(x) = W·x + b,   W = 0, b = 0   →   y = F(x)
```

So training begins with the exact pretrained model. Gradients still flow into the copy (the convolution's input is not zero), so the branch learns, and as `W` moves away from zero, the control signal fades in. The paper calls the practical effect the **sudden convergence phenomenon**: the model often starts following the condition abruptly, usually in under 10K optimization steps, rather than improving smoothly.

### 5.3 What it costs

The paper reports that adding one ControlNet costs about **23% more GPU memory and 34% more inference time**. That is cheap enough for interactive use, and it explains why ControlNet became the default spatial-control layer of the Stable Diffusion ecosystem.

It is also robust to dataset size: the paper demonstrates training with fewer than 50K pairs and with more than 1M.

### 5.4 T2I-Adapter, the lightweight alternative

T2I-Adapter (Mou et al., 2023: https://arxiv.org/abs/2302.08453) also freezes the base model and adds a small adapter, but the adapter is much smaller: about **77M parameters** and roughly 300MB of storage. It is a set of convolution blocks that align the control signal with the U-Net's internal features, rather than a full copy of the encoder. It is less expressive than ControlNet but cheaper to store and to run, and multiple adapters can be composed.

### 5.5 Using ControlNet in practice

- **Preprocessors matter.** Canny thresholds, depth estimator choice, and pose estimator quality change the result as much as the ControlNet weights.
- **Control weight and step range.** Most implementations expose a multiplier and start/end steps. Weaker weight or a late start keeps the base model's creativity; stronger weight or an early start enforces geometry.
- **CFG and control interact.** Both push the sample; high CFG plus high control weight tends to produce stiff, over-saturated images.
- **Multiple conditions.** Stacking ControlNets (pose + depth, edges + segmentation) works; their outputs sum into the decoder. Efficiency is why "Union" models that accept several condition types became popular.
- **Alignment.** The control map must be in the same framing as the target image. A pose extracted from a different crop will fight the prompt.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="ControlNet: the frozen encoder and decoder are on the left. The control map enters a trainable copy of the encoder on the right, whose output goes through a zero convolution into the frozen decoder. The copy also receives the same noisy latent. At step zero the zero convolution outputs nothing, so the base model is unchanged.">
<defs><marker id="p425b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="p425b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="150" height="30" rx="4"/>
<text class="s" x="95" y="40" text-anchor="middle">x_t, prompt</text>
<path class="ln" d="M95,50 V60" marker-end="url(#p425b)"/>
<rect class="bx" x="20" y="62" width="150" height="40" rx="4"/>
<text class="s" x="95" y="80" text-anchor="middle">U-Net encoder</text>
<text class="s m" x="95" y="95" text-anchor="middle">frozen</text>
<path class="ln" d="M95,102 V178" marker-end="url(#p425b)"/>
<rect class="bx" x="20" y="180" width="150" height="40" rx="4"/>
<text class="s" x="95" y="198" text-anchor="middle">U-Net decoder</text>
<text class="s m" x="95" y="213" text-anchor="middle">frozen</text>
<path class="ln" d="M95,220 V250" marker-end="url(#p425b)"/>
<text class="s" x="95" y="268" text-anchor="middle">predicted noise</text>
<rect class="bxw" x="310" y="20" width="150" height="30" rx="4"/>
<text class="s" x="385" y="40" text-anchor="middle">pose / edges / depth</text>
<path class="la" d="M385,50 V60" marker-end="url(#p425b2)"/>
<rect class="bxa" x="310" y="62" width="150" height="40" rx="4"/>
<text class="s" x="385" y="80" text-anchor="middle">trainable copy</text>
<text class="s ac" x="385" y="95" text-anchor="middle">of the encoder</text>
<path class="la" d="M385,102 V136" marker-end="url(#p425b2)"/>
<rect class="bxo" x="310" y="138" width="150" height="34" rx="4"/>
<text class="s" x="385" y="159" text-anchor="middle">zero conv</text>
<path class="la" d="M310,155 H240 V200 H172" marker-end="url(#p425b2)"/>
<text class="s ac" x="205" y="192">+</text>
<path class="ln dash" d="M170,35 H240 V82 H308" marker-end="url(#p425b)"/>
<text class="s m" x="252" y="74">same x_t</text>
<text class="s m" x="20" y="296">step 0: zero conv outputs 0,</text>
<text class="s m" x="20" y="312">so the frozen model is unchanged</text>
</svg>
<figcaption>The control map drives a trainable copy; its zero-initialised output is added to the frozen decoder, so the base model is untouched at the start.</figcaption>
</figure>

## 6. Image editing: inpainting, outpainting, and img2img

Editing is generation with a constraint: keep most of the input, change part of it. The constraint can be a mask (change here), a strength (change this much), a prompt (change toward this), a structure (keep these edges), or an identity (keep this face). Every method in this section is a combination of those.

### 6.1 Img2img: the strength dial

SDEdit (Meng et al., 2021: https://arxiv.org/abs/2108.01073) is the clean formulation. Take the input image, add noise up to some level `t0`, then run the reverse diffusion process from `t0` with a new prompt. The output is realistic because it ends on the model's manifold, and faithful because it started near the input.

The knob is `t0`, exposed as **strength** in Stable Diffusion pipelines. Diffusers documents the arithmetic directly: with 50 inference steps and strength 0.8, the pipeline adds 40 steps of noise and denoises those 40 steps (https://huggingface.co/docs/diffusers/using-diffusers/img2img). So:

```text
strength = fraction of the trajectory that is re-noised
         = noise steps / total steps
```

- `0.2–0.4`: color, style, small fixes; composition stays.
- `0.5–0.7`: repaint materials and details; layout mostly stays.
- `0.8–1.0`: the input is a suggestion; close to text-to-image.

The same dial exists in the SDXL refiner and in "hires fix" upscaling, which is why those features are just img2img in disguise.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Noise axis from 0 clean to 1 pure noise. Text-to-image denoises from 1 all the way to 0. Img2img with strength 0.3 adds noise to 0.3 and denoises back; strength 0.8 adds noise to 0.8 and denoises back, changing much more.">
<defs><marker id="r425d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="r425d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Strength = how far into noise</text>
<path class="la" d="M440,52 H64" marker-end="url(#r425d2)"/>
<text class="s m" x="250" y="44" text-anchor="middle">text-to-image: denoise from 1 to 0</text>
<path class="lw dash" d="M60,90 H174" marker-end="url(#r425d)"/>
<path class="la" d="M176,102 H64" marker-end="url(#r425d2)"/>
<text class="s ok" x="190" y="100">s = 0.3: touch-up</text>
<path class="lw dash" d="M60,134 H364" marker-end="url(#r425d)"/>
<path class="la" d="M366,146 H64" marker-end="url(#r425d2)"/>
<text class="s wa" x="380" y="144">s = 0.8</text>
<text class="s wa" x="380" y="160">reimagine</text>
<path class="ln" d="M60,180 H440"/>
<path class="ln" d="M60,176 V184 M174,176 V184 M364,176 V184 M440,176 V184"/>
<text class="s m" x="60" y="200" text-anchor="middle">0 clean</text>
<text class="s m" x="174" y="200" text-anchor="middle">0.3</text>
<text class="s m" x="364" y="200" text-anchor="middle">0.8</text>
<text class="s m" x="440" y="200" text-anchor="middle">1 noise</text>
<text class="s m" x="20" y="216">dashed: add noise · solid: denoise with the new prompt</text>
</svg>
<figcaption>Strength sets the noise level where denoising starts, so it sets how much of the original image survives.</figcaption>
</figure>

### 6.2 Inpainting and outpainting

**Inpainting** takes an image, a binary mask, and a prompt, and regenerates only the masked region. **Outpainting** is the same operation with the mask on the border of a padded canvas. They are covered in detail in section 7.

The three modes together cover most practical edits:

- img2img: no mask, global change, strength controls how much;
- inpaint: mask, local change, context is kept exactly;
- outpaint: mask outside the image, canvas grows.

### 6.3 Editing real images: inversion

Img2img is easy when the input is already close to the model's distribution. Editing a *real* photo with a *new* prompt is harder: the model must first map the photo back to a noise code that reconstructs it, then denoise with the edited prompt.

- **DDIM inversion** runs the deterministic sampler backwards: image → latent trajectory → noise. It reconstructs well unconditionally but drifts under classifier-free guidance, because guidance amplifies each step's error.
- **Null-text inversion** (Mokady et al., 2022: https://arxiv.org/abs/2211.09794) fixes that. It takes the DDIM trajectory as a *pivot*, then optimizes only the unconditional null embedding at each timestep so the trajectory reconstructs the original image. The text embedding and model weights stay fixed, so prompt editing still works. The paper reports near-optimal reconstruction after 500 iterations (10 per step) and usable results after about 250 iterations, roughly a minute on an A100.
- **Prompt-to-Prompt** (Hertz et al., 2022: https://arxiv.org/abs/2208.01626) edits the cross-attention maps directly: when swapping "dog" for "cat", keep the source attention maps so composition is preserved; when adding a word, freeze the old tokens' maps and let attention flow to the new ones; reweight a map to amplify or attenuate a word.

### 6.4 Editing by instruction

InstructPix2Pix (Brooks et al., 2022: https://arxiv.org/abs/2211.09800) turns editing into a supervised conditional generation task. It builds a dataset of 454,445 triples (input image, instruction, edited image) without human annotation:

1. finetune GPT-3 to generate an instruction and an edited caption from an input caption;
2. use Stable Diffusion + Prompt-to-Prompt to generate the edited image from the edited caption.

The resulting model edits in one forward pass, in seconds, and generalizes to real photos and human-written instructions. The trick is the data pipeline, not the architecture: two big pretrained models manufacture supervision.

**DiffEdit** (Couairon et al., 2022: https://arxiv.org/abs/2210.11427) goes the other way: it derives the mask automatically by contrasting the diffusion model's noise predictions under the original and edited prompts, then inpaints only where they disagree. That removes the manual mask from semantic editing.

### 6.5 Personalization

- **Textual Inversion** (Gal et al., 2022: https://arxiv.org/abs/2208.01618): learn a new word embedding from 3–5 images of a concept, with the model frozen. Compose the word into prompts.
- **DreamBooth** (Ruiz et al., 2022: https://arxiv.org/abs/2208.12242): finetune the whole model on a few subject images with a unique identifier, plus a class prior-preservation loss so the model does not forget what the class looks like.

The taxonomy is laid out in surveys such as "Diffusion Model-Based Image Editing: A Survey"
(https://arxiv.org/abs/2402.17525): methods split by whether they use inversion, attention, masks, or instructions, and by what user input they accept.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three editing modes. Inpaint fills a masked hole inside an image, keeping the rest. Outpaint pads the canvas and masks the new border. Img2img renoises the whole image to a strength and denoises with a new prompt: 0.3 is a touch-up, 0.8 is a reimagination.">
<defs><marker id="p425c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="18">Inpaint: fill a masked hole</text>
<rect class="bx" x="20" y="28" width="110" height="64"/>
<rect class="fb" x="55" y="46" width="40" height="28"/>
<rect class="ln dash" x="55" y="46" width="40" height="28"/>
<path class="ln" d="M140,60 H178" marker-end="url(#p425c)"/>
<rect class="bx" x="190" y="28" width="110" height="64"/>
<rect class="bxo" x="225" y="46" width="40" height="28"/>
<text class="s" x="312" y="54">mask + prompt</text>
<text class="s m" x="312" y="74">surrounding pixels stay</text>
<text class="h" x="20" y="114">Outpaint: grow the canvas</text>
<rect class="ln dash" x="20" y="124" width="150" height="64"/>
<rect class="bxo" x="45" y="136" width="60" height="40"/>
<path class="ln" d="M180,156 H216" marker-end="url(#p425c)"/>
<rect class="bx" x="228" y="124" width="150" height="64"/>
<rect class="bxa" x="253" y="136" width="60" height="40"/>
<text class="s m" x="228" y="204">the border is masked; the model continues the scene</text>
<text class="h" x="20" y="230">Img2img: renoise, then denoise</text>
<rect class="bx" x="20" y="240" width="110" height="64"/>
<path class="ln" d="M40,286 L60,258 L80,286 M50,266 H90 V292"/>
<path class="ln" d="M140,272 H178" marker-end="url(#p425c)"/>
<text class="s m" x="159" y="262" text-anchor="middle">strength</text>
<rect class="bxo" x="190" y="240" width="110" height="64"/>
<text class="s ok" x="312" y="260">s = 0.3: touch-up</text>
<text class="s wa" x="312" y="280">s = 0.8: reimagine</text>
<text class="s m" x="20" y="316">mask decides where · strength decides how much · prompt decides what</text>
</svg>
<figcaption>Three knobs: a mask for where, a strength for how much, and a prompt for what should appear.</figcaption>
</figure>

## 7. Inpainting

Inpainting is the oldest image-editing problem and the cleanest testbed for generative priors: given an image with a hole, fill the hole plausibly and consistently.

### 7.1 The problem

Inputs: image `x`, binary mask `m` (1 = fill), optional text. Output: image with the hole filled. Mask distributions matter: thin scratches, regular rectangles, irregular holes, and "extreme" masks that cover most of the image are different problems. RePaint explicitly evaluates extreme masks (Lugmayr et al., 2022: https://arxiv.org/abs/2201.09865).

### 7.2 Before diffusion

- **LaMa** (Suvorov et al., 2021: https://arxiv.org/abs/2109.07161) uses fast Fourier convolutions, which give an image-wide receptive field, plus a high-receptive-field perceptual loss and training on large masks. It is fast, robust to resolution, and still a strong baseline for large holes.
- **MAT** (Li et al., 2022: https://arxiv.org/abs/2203.15270) is a transformer with mask-aware attention that aggregates only from valid tokens, combining convolutions and attention for high-resolution images.

These are feed-forward models: one pass, no prompt, no sampling loop. They are the right baseline for object removal and old-photo restoration.

### 7.3 Diffusion inpainting

Three approaches, in increasing order of how much the model knows about the mask:

**Inference-time replacement (RePaint).** Use a pretrained *unconditional* DDPM. At every reverse step, keep the known region consistent with the input by sampling it from `q(xt | x0)` and let the model generate the unknown region. The problem is that the generated region and the known region can disagree at the boundary. RePaint fixes that with **resampling**: after a denoising step, jump *back* in noise level and denoise again, a few times, so the two regions harmonize. The paper's final setting is T = 250, 10 resamplings, jump length 10. It needs no inpainting training at all.

**Guidance with a mask (Blended Diffusion).** Run a pretrained diffusion model guided by CLIP toward the text, and at each step blend the known region back in (Avrahami et al., 2021: https://arxiv.org/abs/2111.14818). Augmentations during the process mitigate adversarial artifacts. This is the first local text-driven editor for natural images.

**A dedicated inpainting model.** Fine-tune the diffusion model with the mask as an extra input. Stable Diffusion's inpainting model takes 9 channels: 4 for the noisy latent, 4 for the encoded masked image, 1 for the mask (https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting). The extra input weights are zero-initialized from the non-inpainting checkpoint, exactly the ControlNet trick. It was trained with synthetic masks and 25% of the time the whole image is masked, which teaches it to generate from scratch when needed. This is more coherent than inference-time replacement because the model saw holes during training.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Top: plain DDPM denoises from t = T to 0 in one pass. Bottom: RePaint denoises a few steps, jumps back to a higher noise level by j steps, and denoises again, repeating r times, while the known region is replaced with its noised version at every step.">
<defs><marker id="r425e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r425e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="20" y="20">plain DDPM: one pass</text>
<path class="ln" d="M440,48 H44" marker-end="url(#r425e)"/>
<path class="ln" d="M440,44 V52 M340,44 V52 M240,44 V52 M140,44 V52 M40,44 V52"/>
<text class="s m" x="440" y="68" text-anchor="middle">t = T</text>
<text class="s m" x="240" y="68" text-anchor="middle">t = T/2</text>
<text class="s m" x="40" y="68" text-anchor="middle">t = 0</text>
<text class="s" x="20" y="104">RePaint: resample inside the reverse pass</text>
<path class="ln" d="M440,140 H44" marker-end="url(#r425e)"/>
<path class="la" d="M300,140 H220" marker-end="url(#r425e2)"/>
<path class="lw dash" d="M220,140 H300" marker-end="url(#r425e)"/>
<text class="s ac" x="260" y="132" text-anchor="middle">denoise</text>
<text class="s wa" x="260" y="158" text-anchor="middle">jump back j</text>
<text class="s m" x="330" y="158" text-anchor="middle">× r times</text>
<text class="s m" x="20" y="196">at each step the known region is replaced</text>
<text class="s m" x="20" y="214">with its noised version q(x_t | x_0)</text>
<text class="s ok" x="20" y="240">paper setting: T = 250, r = 10, j = 10</text>
</svg>
<figcaption>RePaint re-noises and re-denoises the whole image a few times so the generated hole and the kept context agree at the seam.</figcaption>
</figure>

### 7.4 Outpainting

Outpainting is inpainting on a padded canvas: place the image in a larger empty canvas, set the new border as the mask, and run inpainting. Dall-E 2 popularized the interactive version (extend, then extend again). Older dedicated methods exist too, such as sketch-guided scenery outpainting (https://arxiv.org/abs/2006.09788) and U-Transformer outpainting (https://arxiv.org/abs/2201.11403).

Practical note: outpainting is harder than inpainting because the model has no context on the far side. It helps to prompt the whole scene, extend in modest steps, and blend the seam.

### 7.5 Measuring and debugging

Metrics: PSNR and SSIM for the filled region (they reward blur), LPIPS and FID for perceptual quality, plus human preference. No metric captures "does it belong", so inspect.

Common failures and fixes:

- **Visible seam** → feather/blur the mask edge, or train with irregular masks.
- **Wrong content** → the prompt describes what should be there; ambiguity in the hole is the model's excuse.
- **Context ignored** → a 9-channel inpainting model sees the context explicitly; inference-time replacement only sees a noisy version.
- **Resolution mismatch** → inpaint at the model's native resolution, then composite at full resolution.

## 8. Super-resolution

Single-image super-resolution (SISR) reconstructs a high-resolution image from one low-resolution image. It is ill-posed: many high-res images downscale to the same low-res input. The model's job is to pick a plausible one, and "plausible" is where all the disagreement lives.

### 8.1 The metric tension

- **PSNR / SSIM** reward pixel accuracy. Averaging over the possible answers maximizes them, so they reward blur.
- **Perceptual metrics** (LPIPS, FID, human fool rate) reward realistic texture. They can reward hallucinated detail, and hallucinated detail can change identity.

This is the same tension as in inpainting, and it explains why the field has both regression-style and GAN/diffusion-style SR.

### 8.2 GAN super-resolution

- **SRGAN** introduced the adversarial + perceptual loss recipe.
- **ESRGAN** (Wang et al., 2018: https://arxiv.org/abs/1809.00219) improved it with the RRDB block (no batch norm), a relativistic discriminator that predicts relative realness, and a perceptual loss computed on features *before* activation. It won the PIRM2018-SR challenge.
- **Real-ESRGAN** (Wang et al., 2021: https://arxiv.org/abs/2107.10833) targets real-world degradation. It synthesizes training pairs with a *high-order* degradation model (blur, resize, noise, JPEG, repeated), adds ringing and overshoot artifacts, and uses a U-Net discriminator with spectral normalization. Its insight is that real LR images come from a pipeline of degradations, not a clean bicubic downscale.

### 8.3 Diffusion super-resolution

Diffusion treats SR as conditional generation: `p(x_high | x_low)`. The iterative process is naturally suited to adding detail progressively.

- **SR3** (Saharia et al., 2021: https://arxiv.org/abs/2104.07636) is the canonical diffusion SR model: start from pure noise, condition the U-Net on the low-res image, refine iteratively. On `8×` face SR its human fool rate is close to 50%, while GAN baselines do not exceed 34% (the paper's numbers: SR3 ~50%, FSRGAN and PULSE at most 34%). It also chains with a base generator as a cascade, reaching an ImageNet FID of 11.3.
- **Cascaded diffusion** (Ho et al., 2021: https://arxiv.org/abs/2106.15282) formalizes the pipeline: a base model plus one or more SR models, with *conditioning augmentation* (corrupting the low-res conditioning during training) to stop errors compounding. This is the structure Imagen uses at `64→256→1024`.
- **StableSR** (Wang et al., 2023: https://arxiv.org/abs/2305.07015) reuses a pretrained text-to-image diffusion prior without altering it. A time-aware encoder injects the LR image, a controllable feature-wrapping scalar balances fidelity versus quality at inference, and progressive aggregation handles arbitrary resolutions.
- **SUPIR** (Yu et al., 2024: https://arxiv.org/abs/2401.13627) scales up: a large restoration model trained on 20 million high-resolution images with text annotations, prompt-guided restoration, negative-quality prompts, and restoration-guided sampling to suppress the fidelity drift that generative restoration can introduce.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Imagen's cascade: a 2B base model makes 64 by 64, a 600M super-resolution model makes 256 by 256, and a 400M model makes 1024 by 1024. Each stage multiplies the side by four, and text conditions every stage.">
<defs><marker id="r425f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="74" width="56" height="56"/>
<text class="s mono" x="48" y="106" text-anchor="middle">64²</text>
<text class="s m" x="48" y="152" text-anchor="middle">2B base</text>
<path class="ln" d="M76,102 H126" marker-end="url(#r425f)"/>
<rect class="bxa" x="128" y="60" width="84" height="84"/>
<text class="s mono" x="170" y="106" text-anchor="middle">256²</text>
<text class="s m" x="170" y="164" text-anchor="middle">600M SR</text>
<path class="ln" d="M212,102 H262" marker-end="url(#r425f)"/>
<rect class="bxo" x="264" y="27" width="150" height="150"/>
<text class="s mono" x="339" y="106" text-anchor="middle">1024²</text>
<text class="s m" x="339" y="192" text-anchor="middle">400M SR</text>
<rect class="bx" x="20" y="20" width="130" height="28" rx="4"/>
<text class="s" x="85" y="39" text-anchor="middle">text prompt</text>
<path class="la" d="M150,34 H320 V24" marker-end="url(#r425f)"/>
<text class="s ac" x="240" y="22" text-anchor="middle">cross-attn at every stage</text>
<text class="s m" x="20" y="232">each stage ×4 in side length</text>
<text class="s m" x="20" y="250">= the same 64² latent, 256× more pixels at the end</text>
</svg>
<figcaption>Imagen chains a base model with two text-conditioned SR models; each stage quadruples the side length and adds the details the previous stage could not represent.</figcaption>
</figure>

### 8.4 Latent upscalers and tiling

In Stable Diffusion pipelines, "hires fix" is img2img at a larger resolution with a low strength, and "SD upscale" tiles the image, upscales each tile, and blends them. These are pragmatic latent-space SR: they reuse the same text-to-image model and trade compute for detail. Tiling makes arbitrary sizes possible at the cost of seams and repeated texture; overlapping tiles and masks help.

### 8.5 PULSE and the identity problem

PULSE (Menon et al., 2020: https://arxiv.org/abs/2003.03808) is the extreme case of "downscales correctly" as the only objective: search the latent space of a GAN for a high-res image whose downscale matches the input. It produces sharp faces without paired training data. The authors themselves discuss limitations and biases, and the reason is structural: the downscaling loss has many solutions, and the search has no term that preserves identity. A realistic face that downscales to the input is not necessarily *the same person*. That is the cautionary tale for all perceptual SR.

## 9. Cheat sheet

| You want | Reach for | Why |
|---|---|---|
| Layout, pose, depth, edges | ControlNet or T2I-Adapter | spatial condition in a protected side branch |
| Boxes for specific objects | GLIGEN / grounded models | layout as tokens in new attention layers |
| Change one region | Inpainting (9-channel or RePaint) | mask keeps everything else exact |
| Extend the frame | Outpainting | inpainting on a padded canvas |
| Restyle or repaint | Img2img, strength 0.3–0.7 | SDEdit: renoise then denoise |
| Edit a real photo with text | Inversion + Prompt-to-Prompt / null-text | reconstruct first, then edit attention |
| Edit with an instruction | InstructPix2Pix | supervised on synthetically paired data |
| Keep a subject's identity | Textual Inversion / DreamBooth / IP-Adapter | learn or inject the subject |
| Upscale a photo | Real-ESRGAN (fast) or StableSR/SUPIR (detail) | GAN vs diffusion prior |
| Follow a complicated prompt | raise CFG, simplify the prompt, or use a better-captioned model | text understanding is the bottleneck |

Three sentences to remember:

- **Control is where you inject, not what the noise schedule is.** Zero convolutions, gated attention, and attention editing all work by keeping the base model intact and adding a signal that starts neutral.
- **Editing is generation with a constraint.** Mask = where, strength = how much, prompt = what, inversion = how to start from a real image.
- **Every generative metric has a blind spot.** FID misses composition, PSNR rewards blur, CLIPScore misses counts, and perceptual SR can change who is in the photo.

## 10. Sources

Text-to-image and diffusion foundations
- Ho et al., Denoising Diffusion Probabilistic Models, https://arxiv.org/abs/2006.11239
- Song et al., Denoising Diffusion Implicit Models, https://arxiv.org/abs/2010.02502
- Dhariwal & Nichol, Diffusion Models Beat GANs on Image Synthesis, https://arxiv.org/abs/2105.05233
- Ho & Salimans, Classifier-Free Diffusion Guidance, https://arxiv.org/abs/2207.12598
- Rombach et al., High-Resolution Image Synthesis with Latent Diffusion Models, https://arxiv.org/abs/2112.10752
- Peebles & Xie, Scalable Diffusion Models with Transformers (DiT), https://arxiv.org/abs/2212.09748
- Esser et al., Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (SD3), https://arxiv.org/abs/2403.03206

Text-to-image milestones
- Ramesh et al., Zero-Shot Text-to-Image Generation (DALL-E 1), https://arxiv.org/abs/2102.12092
- Nichol et al., GLIDE, https://arxiv.org/abs/2112.10741
- Ramesh et al., Hierarchical Text-Conditional Image Generation with CLIP Latents (DALL-E 2), https://arxiv.org/abs/2204.06125
- Saharia et al., Photorealistic Text-to-Image Diffusion Models with Deep Language Understanding (Imagen), https://arxiv.org/abs/2205.11487
- Podell et al., SDXL, https://arxiv.org/abs/2307.01952
- Betker et al., Improving Image Generation with Better Captions (DALL-E 3), https://cdn.openai.com/papers/dall-e-3.pdf
- Black Forest Labs, Announcing FLUX.1, https://bfl.ai/announcements/24-08-01-bfl

Control and grounding
- Zhang et al., Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet), https://arxiv.org/abs/2302.05543
- Mou et al., T2I-Adapter, https://arxiv.org/abs/2302.08453
- Li et al., GLIGEN, https://arxiv.org/abs/2301.07093
- Wang et al., Composer, https://arxiv.org/abs/2302.09778
- Bansal et al., Universal Guidance for Diffusion Models, https://arxiv.org/abs/2302.07121
- Voynov et al., Sketch-Guided Text-to-Image Diffusion Models, https://arxiv.org/abs/2211.13752
- ObjectDiffusion, Grounding Text-to-Image Diffusion Models for Controlled High-Quality Image Generation, https://arxiv.org/abs/2501.09194
- Ghosh et al., GenEval, https://arxiv.org/abs/2310.11513
- Huang et al., T2I-CompBench++, https://arxiv.org/abs/2307.06350

Editing, inpainting, personalization
- Meng et al., SDEdit, https://arxiv.org/abs/2108.01073
- Lugmayr et al., RePaint, https://arxiv.org/abs/2201.09865
- Suvorov et al., LaMa, https://arxiv.org/abs/2109.07161
- Li et al., MAT, https://arxiv.org/abs/2203.15270
- Avrahami et al., Blended Diffusion, https://arxiv.org/abs/2111.14818
- Hertz et al., Prompt-to-Prompt, https://arxiv.org/abs/2208.01626
- Mokady et al., Null-text Inversion, https://arxiv.org/abs/2211.09794
- Brooks et al., InstructPix2Pix, https://arxiv.org/abs/2211.09800
- Couairon et al., DiffEdit, https://arxiv.org/abs/2210.11427
- Gal et al., Textual Inversion, https://arxiv.org/abs/2208.01618
- Ruiz et al., DreamBooth, https://arxiv.org/abs/2208.12242
- Diffusion Model-Based Image Editing: A Survey, https://arxiv.org/abs/2402.17525
- Stable Diffusion Inpainting model card, https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting
- Diffusers img2img docs, https://huggingface.co/docs/diffusers/using-diffusers/img2img

Super-resolution and evaluation
- Saharia et al., Image Super-Resolution via Iterative Refinement (SR3), https://arxiv.org/abs/2104.07636
- Ho et al., Cascaded Diffusion Models for High Fidelity Image Generation, https://arxiv.org/abs/2106.15282
- Wang et al., ESRGAN, https://arxiv.org/abs/1809.00219
- Wang et al., Real-ESRGAN, https://arxiv.org/abs/2107.10833
- Wang et al., StableSR, https://arxiv.org/abs/2305.07015
- Yu et al., SUPIR, https://arxiv.org/abs/2401.13627
- Menon et al., PULSE, https://arxiv.org/abs/2003.03808
- Heusel et al., FID, https://arxiv.org/abs/1706.08500
- Hessel et al., CLIPScore, https://arxiv.org/abs/2104.08718
- Wu et al., HPS v2, https://arxiv.org/abs/2306.09341
