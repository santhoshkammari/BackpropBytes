# Modern Breakthroughs in Generative AI

## Idea
Modern generative AI uses a few core ideas again and again. This section follows one creative studio through images, editing, video, 3D, audio, multimodal models, and the social questions these tools raise.

## Picture
```mermaid
flowchart LR
    accTitle: Modern Breakthroughs in Generative AI
    accDescr: Flowchart: Text-to-image: DALL·E, Midjourney, Stable Diffusion, FLUX; Editing: inpainting, outpainting, img2img, ControlNet; Video: temporal attention, spacetime patches; 3D: ...
  A["Text-to-image: DALL·E, Midjourney, Stable Diffusion, FLUX"] --> B["Editing: inpainting, outpainting, img2img, ControlNet"]
  B --> C["Video: temporal attention, spacetime patches"]
  C --> D["3D: NeRF, Gaussian splatting, score distillation"]
  D --> E["Audio: codec tokens + language model"]
  E --> F["Multimodal: tokenize everything, one transformer"]
  F --> G["Ecosystem: copyright, deepfakes, creative disruption"]
```

New model every week — DALL·E something, Midjourney v-something, another Stable Diffusion release. Easy to scroll past and think “know gist.” Problem: I couldn’t explain why one model made photorealistic faces, another nailed oil paintings, how text prompt became video, or how flat image became 3D object. Underneath, same few core ideas repeat. Worth unpacking.

## The Text-to-Image Revolution

Start with thought experiment. Imagine one-person creative studio hired to make short animated film — characters, environments, soundtrack, whole thing. Five years ago, this needed team of dozens and budget in hundreds of thousands. Today, tools for each piece exist, powered by generative AI. We build understanding of whole landscape through this studio — one capability at time.

First need: still images. Concept art, backgrounds, character designs. Text-to-image revolution started whole wave in earnest.

### The Three Families

By late 2022, three systems could generate photorealistic images from text: **DALL·E** (OpenAI), **Midjourney** (independent research lab), and **Stable Diffusion** (Stability AI / open source community). Outside view looked same — type words, get pictures. Underneath, architectures differed in important ways. Knowing those differences separates tool use from tool understanding.

**DALL·E's lineage** shows field in miniature. DALL·E 1 (January 2021) used discrete VAE plus autoregressive transformer — it generated tokens for image patches one at time, conditioned on text. Slow. Limited resolution. Still novel. DALL·E 2 (April 2022) switched to diffusion guided by CLIP embeddings — **unCLIP**. Encode text with CLIP text encoder, map embedding into CLIP image embedding space, then use diffusion to generate image conditioned on that image embedding. Intermediate CLIP embedding served as bridge between language and pixels. DALL·E 3 (September 2023) pushed further: language model similar to GPT-4 rewrote and expanded user prompts before diffusion backbone, which by then was transformer-based. Result: much better prompt adherence. Model generates what you asked for, including spatial relationships and quantities earlier systems botched.

DALL·E 3 lesson felt almost anticlimactic at first: biggest gain came from chatbot rewriting prompt before generation. Then test makes point fast. Prompt “a blue cube on top of a red sphere, with a green cylinder behind both” in DALL·E 2 versus DALL·E 3. Difference stark. Language model adds not creativity but *comprehension*.

**Midjourney** stays black box. Architecture is proprietary and undisclosed. What we know: diffusion-based, optimized hard for aesthetic quality, likely using custom training-data curation and loss functions that favor visual appeal over strict prompt fidelity. Midjourney images have distinctive “look” — dreamy, cinematic lighting, rich color palettes. Not accident. Design choice baked into training pipeline. For creative studio, Midjourney acts like art director with strong opinions: output is beautiful, exact match to mental image takes learning its language.

**Stable Diffusion** is open-source family. Its evolution reveals technical trajectory because changes are visible. Stable Diffusion 1.5 (2022) used U-Net in latent space — latent diffusion from Rombach et al., 2022 — plus CLIP text encoder and VAE that compressed images into smaller latent representation. Worked surprisingly well for size. Limitation: text encoder. CLIP was not designed for generation, so complex prompts often turned incoherent.

SDXL (2023) scaled up U-Net and added second, larger text encoder (OpenCLIP ViT-G) beside original CLIP model. Bigger model. Better text understanding. Higher resolution. Still U-Net. Then **Stable Diffusion 3** (2024) replaced U-Net with **Multimodal Diffusion Transformer (MMDiT)**. Pivotal shift. Instead of separate text and image pathways joined by cross-attention, MMDiT feeds both into one transformer — text tokens and image-latent tokens attend to each other in every layer. It also switched from DDPM noise schedule to **flow matching**, where noise-to-data path is straight line instead of curved stochastic trajectory. Straighter path means fewer generation steps and cleaner math.

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Left, SD 1.5 and SDXL: text embeddings enter each U-Net block only through cross-attention, and noise follows a DDPM schedule. Right, SD 3 MMDiT: text tokens and image tokens form one sequence and attend to each other in every layer, trained with flow matching."><title>Left, SD 1.5 and SDXL: text embeddings enter each U-Net block only through cross-attention, and noise follows a DDPM schedule. Right, SD 3 MMDiT: text tokens and image tokens form one sequence and attend to each other in every layer, trained with flow matching.</title><desc>Older models feed text in from the side through cross-attention; MMDiT puts text and image tokens in one sequence that attends both ways.</desc>
<defs><marker id="b1403a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1403a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">SD 1.5 / SDXL</text>
<rect class="bxa" x="20" y="44" width="120" height="30" rx="4"/><text class="s" x="80" y="64" text-anchor="middle">U-Net block</text>
<rect class="bxa" x="20" y="98" width="120" height="30" rx="4"/><text class="s" x="80" y="118" text-anchor="middle">U-Net block</text>
<rect class="bxa" x="20" y="152" width="120" height="30" rx="4"/><text class="s" x="80" y="172" text-anchor="middle">U-Net block</text>
<path class="la" d="M80,74 V96" marker-end="url(#b1403a2)"/><path class="la" d="M80,128 V150" marker-end="url(#b1403a2)"/>
<rect class="bx" x="176" y="44" width="50" height="138" rx="4"/><text x="201" y="118" text-anchor="middle">text</text>
<path class="ln" d="M176,59 H142" marker-end="url(#b1403a)"/><path class="ln" d="M176,113 H142" marker-end="url(#b1403a)"/><path class="ln" d="M176,167 H142" marker-end="url(#b1403a)"/>
<text class="s m" x="159" y="94" text-anchor="middle">K,V</text>
<text class="s" x="20" y="208">text enters by cross-attn</text>
<text class="s m" x="20" y="226">Q: image, K,V: text</text>
<text class="s wa" x="20" y="256">noise: DDPM schedule</text>
<line class="gr" x1="244" y1="10" x2="244" y2="262"/>
<text class="h" x="260" y="22">SD 3: MMDiT</text>
<rect class="bx" x="260" y="44" width="24" height="24"/><text class="s mono" x="272" y="61" text-anchor="middle">T</text>
<rect class="bx" x="284" y="44" width="24" height="24"/><text class="s mono" x="296" y="61" text-anchor="middle">T</text>
<rect class="bx" x="308" y="44" width="24" height="24"/><text class="s mono" x="320" y="61" text-anchor="middle">T</text>
<rect class="bxa" x="340" y="44" width="24" height="24"/><text class="s mono" x="352" y="61" text-anchor="middle">I</text>
<rect class="bxa" x="364" y="44" width="24" height="24"/><text class="s mono" x="376" y="61" text-anchor="middle">I</text>
<rect class="bxa" x="388" y="44" width="24" height="24"/><text class="s mono" x="400" y="61" text-anchor="middle">I</text>
<rect class="bxa" x="412" y="44" width="24" height="24"/><text class="s mono" x="424" y="61" text-anchor="middle">I</text>
<rect class="bxa" x="436" y="44" width="24" height="24"/><text class="s mono" x="448" y="61" text-anchor="middle">I</text>
<path class="la" d="M296,68 V96" marker-end="url(#b1403a2)"/><path class="la" d="M400,68 V96" marker-end="url(#b1403a2)"/>
<rect class="bxa" x="260" y="98" width="200" height="40" rx="5"/><text x="360" y="116" text-anchor="middle">joint attention</text><text class="s ac" x="360" y="132" text-anchor="middle">every token ↔ every token</text>
<path class="la" d="M360,138 V160" marker-end="url(#b1403a2)"/>
<text class="s m" x="360" y="176" text-anchor="middle">× every layer</text>
<text class="s" x="260" y="208">T: text tokens</text>
<text class="s ac" x="260" y="226">I: image-latent tokens</text>
<text class="s ok" x="260" y="256">noise: flow matching</text>
</svg>
<figcaption>Older models feed text in from the side through cross-attention; MMDiT puts text and image tokens in one sequence that attends both ways.</figcaption>
</figure>

**FLUX** (by Black Forest Labs, founded by key Stable Diffusion researchers) pushed this further in late 2024. Same core ideas — flow matching, DiT backbone — with refined architecture and larger-scale training. FLUX.1-dev became go-to open model for many practitioners.

Pattern across all three families: early systems used patchwork stacks — VAE + CLIP + U-Net + separate text encoders. Field converged toward unified transformer systems that process text and images together. Unified pipeline means freer information flow between parts. Result: more coherent output.

### The Limitation

Text-to-image is remarkable. Creative-studio problem: model gives result, you take it. If character's left hand looks wrong or background has one bad element, you cannot reach in and fix it. You can re-roll generation. You cannot *edit*. Next need: editing.

## Image Editing — Inpainting, Outpainting, and Img2Img

Studio has beautiful concept art. Problem: protagonist's eyes look off, background needs extension to left for wider composition. Starting over wastes good work. Need *edit*.

Diffusion denoising fits editing naturally. Core insight: generation starts from pure noise and denoises to clean image. Editing starts from *mostly clean* image, replaces specific regions with noise, then lets model fill only those regions.

### Inpainting: Filling What's Missing

**Inpainting** fills masked (erased) regions of image. Input: image, binary mask showing region to regenerate, optional text prompt describing what belongs there.

Simplest inference-time method: at each denoising step, keep unmasked pixels at original values and update only masked region. Model sees surrounding context and blends new content into it. Like tearing hole in painting and asking artist to fill gap — surrounding brushstrokes guide result.

More advanced method — used by Stable Diffusion's dedicated inpainting model — trains denoiser with extra input channels. Standard model takes 4-channel latent input from VAE latent space. Inpainting model takes 9 channels: 4 for noisy latent, 4 for masked-image latent, 1 for mask. Model learns “fill this region” during training, not as inference-time hack. Result: more coherent edits.

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="A standard denoiser takes 4 channels of noisy latent. The dedicated inpainting model takes 9 channels: 4 noisy latent, 4 masked-image latent and 1 mask, so it learns to fill the hole during training."><title>A standard denoiser takes 4 channels of noisy latent. The dedicated inpainting model takes 9 channels: 4 noisy latent, 4 masked-image latent and 1 mask, so it learns to fill the hole during training.</title><desc>The dedicated inpainting model sees the masked image and the mask as extra input channels, 9 in total.</desc>
<defs><marker id="b1403b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1403b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Standard: 4 channels in</text>
<rect class="bxa" x="20" y="34" width="14" height="60"/><rect class="bxa" x="36" y="34" width="14" height="60"/><rect class="bxa" x="52" y="34" width="14" height="60"/><rect class="bxa" x="68" y="34" width="14" height="60"/>
<text class="s ac" x="51" y="110" text-anchor="middle">noisy: 4</text>
<path class="ln" d="M88,64 H238" marker-end="url(#b1403b)"/>
<rect class="bx" x="240" y="44" width="110" height="40" rx="5"/><text x="295" y="69" text-anchor="middle">U-Net</text>
<text class="s m" x="360" y="62">simple trick:</text>
<text class="s m" x="360" y="78">reset known</text>
<text class="s m" x="360" y="94">pixels each step</text>
<text class="h" x="20" y="140">Inpainting model: 9 in</text>
<text class="s ac" x="51" y="160" text-anchor="middle">noisy</text>
<text class="s ok" x="123" y="160" text-anchor="middle">masked</text>
<text class="s wa" x="171" y="160" text-anchor="middle">mask</text>
<rect class="bxa" x="20" y="166" width="14" height="60"/><rect class="bxa" x="36" y="166" width="14" height="60"/><rect class="bxa" x="52" y="166" width="14" height="60"/><rect class="bxa" x="68" y="166" width="14" height="60"/>
<rect class="bxo" x="92" y="166" width="14" height="60"/><rect class="bxo" x="108" y="166" width="14" height="60"/><rect class="bxo" x="124" y="166" width="14" height="60"/><rect class="bxo" x="140" y="166" width="14" height="60"/>
<rect class="bxw" x="164" y="166" width="14" height="60"/>
<text class="s" x="51" y="242" text-anchor="middle">4</text>
<text class="s" x="123" y="242" text-anchor="middle">+ 4</text>
<text class="s" x="171" y="242" text-anchor="middle">+ 1 = 9</text>
<path class="la" d="M184,196 H238" marker-end="url(#b1403b2)"/>
<rect class="bxa" x="240" y="176" width="110" height="40" rx="5"/><text x="295" y="201" text-anchor="middle">U-Net</text>
<text class="s ok" x="240" y="236">trained to fill the hole</text>
</svg>
<figcaption>The dedicated inpainting model sees the masked image and the mask as extra input channels, 9 in total.</figcaption>
</figure>

### Outpainting: Expanding the Canvas

**Outpainting** is inpainting's sibling. Instead of filling middle hole, it expands image past original borders. Put original on larger canvas, mark new blank areas as masked, run inpainting. Model generates scenery, patterns, or whatever fits edge context.

Studio use: practical. Generate portrait-oriented character design, then need landscape version for background plate. Outpainting extends scene without regenerating parts already good.

### Img2Img: Controlled Transformation

**Image-to-image (img2img)** works differently. No specific mask. Take whole source image, encode into latent space, add controlled noise with **strength** parameter, then denoise while conditioning on *new* text prompt. Low strength (say, 0.3) preserves most structure — colors, composition, rough shapes — and makes subtle changes. High strength (0.8+) treats original more like rough sketch and regenerates aggressively.

Think of **strength** as dial between “touch up” and “reimagine.” At 0.0, original image returns unchanged. At 1.0, new generation ignores input entirely. Middle range gives useful alchemy: pencil sketch becomes photorealistic scene, daytime photo becomes moody night shot, rough 3D render becomes concept art.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Noise level axis from 0 clean to 1 pure noise. Text-to-image denoises from 1 to 0. Img2img with strength 0.3 adds noise up to 0.3 and denoises back, keeping structure. Strength 0.8 adds noise up to 0.8 and regenerates much more."><title>Noise level axis from 0 clean to 1 pure noise. Text-to-image denoises from 1 to 0. Img2img with strength 0.3 adds noise up to 0.3 and denoises back, keeping structure. Strength 0.8 adds noise up to 0.8 and regenerates much more.</title><desc>Strength sets how much noise covers the source image, and so how much of it the model is free to repaint.</desc>
<defs><marker id="b1403c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b1403c2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Strength = how far into noise</text>
<text class="s m" x="60" y="46">text-to-image: start at pure noise</text>
<path class="la" d="M420,58 H62" marker-end="url(#b1403c2)"/>
<path class="lw dash" d="M60,90 H166" marker-end="url(#b1403c)"/>
<path class="la" d="M168,102 H62" marker-end="url(#b1403c2)"/>
<text class="s ok" x="182" y="100">0.3: touch up</text>
<path class="lw dash" d="M60,136 H346" marker-end="url(#b1403c)"/>
<path class="la" d="M348,148 H62" marker-end="url(#b1403c2)"/>
<text class="s wa" x="362" y="146">0.8: reimagine</text>
<path class="ln" d="M60,172 H420"/>
<path class="ln" d="M60,168 V176 M168,168 V176 M348,168 V176 M420,168 V176"/>
<text class="s m" x="60" y="190" text-anchor="middle">0 clean</text>
<text class="s m" x="168" y="190" text-anchor="middle">0.3</text>
<text class="s m" x="348" y="190" text-anchor="middle">0.8</text>
<text class="s m" x="420" y="190" text-anchor="middle">1 noise</text>
<text class="s wa" x="20" y="218">dashed: add noise</text>
<text class="s ac" x="170" y="218">solid: denoise, new prompt</text>
</svg>
<figcaption>Strength sets how much noise covers the source image, and so how much of it the model is free to repaint.</figcaption>
</figure>

**Strength** still trips people. More art than science. Right value depends on image, model, and prompt in ways clean formulas do not capture. Same pattern across generative AI: powerful knobs, intuition required.

### ControlNet: Precise Spatial Control

Inpainting, outpainting, and img2img give broad control. Sometimes broad control is not enough. Maybe image must follow specific edge map, match human pose, or respect depth map from 3D scene.

**ControlNet** (Zhang et al., 2023) solved this cleanly. Take pre-trained diffusion model, clone encoder, feed control signal — Canny edge map, depth map, OpenPose skeleton, segmentation mask — into clone. Clone outputs are injected into original model through **zero convolution** layers, convolutional layers initialized with all weights at zero.

Zero initialization matters. At training start, zero convolutions output nothing, so ControlNet leaves base model unchanged. During training, model learns exact amount of spatial guidance to inject. Base-model weights stay frozen whole time. Generation quality stays intact.

For creative studio, ControlNet changes workflow. Pose character with stick-figure skeleton, model fills details. Use rough 3D blockout as depth map, get rendered environment. Visual intent goes straight into generation.

### The Limitation

Still-image generation and editing now have strong control. Film needs *motion*. Independent frame generation fails — frames drift, flicker, feel uncanny. Need models that understand time.

## From Still to Motion — Video Generation

Jump from single image to video is jump from photography to cinema. Goal is not 30 images per second. Goal is *coherent story across time*. Ball thrown in frame 1 must arc correctly through frame 30. Person turning head must keep same face. Lighting cannot shift randomly between frames.

This is **temporal coherence**. Hard problem. Image model learns statistics of natural scenes. Video model must learn scene appearance, scene change over time, and some physics behind that change. Distribution is not just images anymore. It is physically plausible spacetime volumes.

Reason temporal coherence hurts more than spatial coherence: image has strong local pixel correlations — blue sky pixel predicts nearby blue sky pixels. Video correlations span space and time, and temporal ones are longer-range and more complex. Hand reaching for cup in frame 1 may not grasp it until frame 60. Model must maintain plausible motion across whole interval. Dependency spans seconds, not pixels.

### How Video Diffusion Works

Most video generation models extend image diffusion in three ways. First: **temporal attention**. Start with image diffusion model, add attention layers across frames at same spatial position. Interleave spatial attention within frame with temporal attention across frames. Result: sharp frames, better consistency over time.

Second approach treats video as 3D volume. Instead of 2D image patches, extract **spacetime patches** — cubes spanning width, height, and time. Transformer processes sequence of spacetime tokens. **Sora** (OpenAI, 2024) popularized this. A 10-second video becomes long sequence of 3D patches, and DiT (Diffusion Transformer) learns spatial, temporal, and cross-frame relationships between them.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: three video frames; temporal attention links the same spot across frames, spatial attention works inside one frame. Right: a spacetime patch is a cube spanning width, height and time; the cubes become a token sequence for a DiT."><title>Left: three video frames; temporal attention links the same spot across frames, spatial attention works inside one frame. Right: a spacetime patch is a cube spanning width, height and time; the cubes become a token sequence for a DiT.</title><desc>Video models add attention across time at each spot, or cut the video into spacetime cubes that a transformer reads as tokens.</desc>
<defs><marker id="b1403d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ac" x="20" y="30">temporal: same spot, across frames</text>
<path class="la" d="M40,72 Q85,36 130,72"/><path class="la" d="M130,72 Q175,36 220,72"/>
<rect class="bx" x="20" y="60" width="80" height="80"/><rect class="bx" x="110" y="60" width="80" height="80"/><rect class="bx" x="200" y="60" width="80" height="80"/>
<rect class="bxa" x="20" y="60" width="40" height="40"/><rect class="bxa" x="110" y="60" width="40" height="40"/><rect class="bxa" x="200" y="60" width="40" height="40"/>
<path class="gr" d="M20,100 H100 M60,60 V140 M110,100 H190 M150,60 V140 M200,100 H280 M240,60 V140"/>
<path class="lo dash" d="M220,80 L260,120 M260,80 L220,120 M220,80 H260 M220,120 H260"/>
<text class="s m" x="60" y="156" text-anchor="middle">frame 1</text>
<text class="s m" x="150" y="156" text-anchor="middle">frame 2</text>
<text class="s m" x="240" y="156" text-anchor="middle">frame 3</text>
<text class="s ok" x="20" y="180">spatial: inside one frame</text>
<text class="s m" x="20" y="200">interleave both kinds</text>
<line class="gr" x1="292" y1="10" x2="292" y2="240"/>
<text class="h" x="306" y="30">spacetime patch</text>
<polygon class="bxa" points="320,80 345,55 415,55 390,80"/>
<polygon class="bxa" points="390,80 415,55 415,125 390,150"/>
<rect class="bxa" x="320" y="80" width="70" height="70"/>
<text class="s" x="355" y="168" text-anchor="middle">w</text>
<text class="s" x="312" y="120" text-anchor="end">h</text>
<text class="s" x="422" y="96">t</text>
<rect class="bxa" x="306" y="186" width="22" height="22"/><rect class="bxa" x="330" y="186" width="22" height="22"/><rect class="bxa" x="354" y="186" width="22" height="22"/><rect class="bxa" x="378" y="186" width="22" height="22"/><rect class="bx" x="402" y="186" width="22" height="22"/><text class="s m" x="413" y="202" text-anchor="middle">…</text>
<path class="ln" d="M426,197 H452" marker-end="url(#b1403d)"/>
<text class="s" x="306" y="232">cubes → tokens → DiT</text>
</svg>
<figcaption>Video models add attention across time at each spot, or cut the video into spacetime cubes that a transformer reads as tokens.</figcaption>
</figure>

Third approach is hybrid: generate few keyframes with image diffusion, then interpolate between them with separate model. Modular setup. Strong image model handles keyframes. Lighter model handles interpolation. Limitation: interpolation model still must invent plausible motion between keyframes.

### The Major Players

**Sora** showed that scaling spacetime DiT can produce very coherent videos — up to minute long — with what looks like emergent physics understanding. Water flows. Reflections behave. Objects have weight. Model natively handles variable-length, variable-resolution video by compressing raw video with visual encoder into spacetime patches, applying huge DiT, then decoding back. OpenAI has released it slowly for safety reasons. That signals realism level.

**Runway Gen-3** (and Gen-4) is maybe most production-ready tool. Cinematic quality. Strong camera control. Smooth motion. Clips run 10–16 seconds. Gen-4 added “world consistency” — characters, lighting, and objects stay coherent across multiple generated shots. For creative studio, this is workhorse: describe scene, maybe add reference image, get usable footage.

**Kling** (Kuaishou) pushes duration frontier. It can generate 1–2 minute clips with strong temporal coherence, keeping character identity and scene consistency much longer than most competitors. It also adds “virtual director” tools — storyboard interfaces for camera angles, pacing, and shot transitions.

**Stable Video Diffusion** and **CogVideoX** mark open-source frontier. Quality trails best closed systems. Access is open, and community improves them fast. For creative studio, they are R&D sandbox — less polished, more modifiable.

### What's Still Hard

Honest state: video generation in 2025 is about where image generation stood in mid-2022. Short clips can look stunning, but failures are predictable. Hands gain or lose fingers. Objects teleport. Physics falls apart after about 10 seconds. Compute cost is huge — one-minute Sora-level video needs orders of magnitude more compute than single image.

Evaluation also remains hard. No consensus metric for video quality. **Fréchet Video Distance (FVD)** measures statistical similarity to real video distributions but misses temporal artifacts humans spot instantly — sixth finger for one frame, shadow jumping between frames. Humans know good video on sight. Automatic metrics still lag.

## Escaping Flatland — 3D Generation

Creative studio has another problem. Concept art and short clips exist. Film still needs 3D assets — characters viewable from any angle, environments virtual camera can fly through. Traditional 3D modeling is labor-intensive. One detailed character can take weeks. Question: can generative AI help?

Core challenge drove some of smartest recent AI research. Diffusion models learned what objects look like from many angles because training data contained billions of images from billions of viewpoints. But output is still flat 2D image. Question: can that 2D understanding produce 3D objects, even without 3D training data?

### Neural Radiance Fields — The 3D Foundation

Before generating 3D content, need neural-network-friendly 3D *representation*. **Neural Radiance Fields (NeRF)**, introduced by Mildenhall et al. in 2020, gave exactly that. A NeRF is neural network that takes 3D position (x, y, z) and viewing direction (two angles) as input, then outputs color and density at that point. To render image from any camera angle, trace rays through scene, query NeRF at many points along each ray, then composite results.

Traditional 3D stores mesh of triangles. NeRF stores function: “given point in space and viewing direction, here is color.” Benefit: NeRF can represent complex scenes — reflections, translucency, fine detail — because neural network can learn arbitrary functions. Cost: speed. Rendering needs hundreds of network evaluations per pixel, per ray. One frame can take seconds. Too slow for real time.

### 3D Gaussian Splatting — The Speed Revolution

Mid-2023, **3D Gaussian Splatting** (Kerbl et al.) upended field. Approach differs from NeRF. Instead of continuous function, scene becomes cloud of millions of tiny 3D Gaussians — ellipsoidal blobs with position, size, orientation, color, and opacity. Rendering projects each Gaussian onto 2D image plane and blends them. No ray marching. No per-pixel network evaluations.

Result: real-time rendering at 60+ frames per second on consumer GPUs. Visual quality matches high-end NeRF methods, but rendering is hundreds of times faster.

Gaussian splatting sounds crude at first: millions of colored blobs? Yet demos make point clear. With enough Gaussians, model approximates almost any visual appearance. Each Gaussian acts like tiny soft brushstroke in 3D space. Final “painting” emerges from aggregate. Splatting itself — projecting Gaussians onto 2D plane — is GPU-friendly and well understood. Pipeline becomes extremely fast.

Studio analogy: NeRF is oil painting — slow, meticulous, beautiful if patient. Gaussian splatting is mosaic — many discrete pieces that form cohesive image and can be rearranged in real time.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="Left, NeRF: a ray from the camera passes through the scene and the network is queried at many points on it to get color and density, which is slow. Right, Gaussian splatting: many 3D Gaussian blobs are projected straight onto the image plane and blended, which runs at 60 or more frames per second."><title>Left, NeRF: a ray from the camera passes through the scene and the network is queried at many points on it to get color and density, which is slow. Right, Gaussian splatting: many 3D Gaussian blobs are projected straight onto the image plane and blended, which runs at 60 or more frames per second.</title><desc>NeRF asks a network for color at many points along every ray; splatting just projects blobs onto the image and blends them.</desc>
<defs><marker id="b1403e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">NeRF: query a ray</text>
<polygon class="bx" points="20,124 40,112 40,136"/>
<path class="ln" d="M56,84 V164"/>
<text class="s m" x="60" y="178">pixel</text>
<path class="la" d="M40,124 L226,84"/>
<circle class="fa" cx="80" cy="115.4" r="3"/><circle class="fa" cx="100" cy="111.1" r="3"/><circle class="fa" cx="120" cy="106.8" r="3"/><circle class="fa" cx="140" cy="102.5" r="3"/><circle class="fa" cx="160" cy="98.2" r="3"/><circle class="fa" cx="180" cy="93.9" r="3"/><circle class="fa" cx="200" cy="89.6" r="3"/>
<ellipse class="bxo" cx="150" cy="104" rx="26" ry="18"/>
<text class="s wa" x="20" y="204">MLP at every point</text>
<text class="s mono" x="20" y="222">(x,y,z,dir)→color,σ</text>
<text class="s wa" x="20" y="242">slow: seconds per frame</text>
<line class="gr" x1="240" y1="10" x2="240" y2="246"/>
<text class="h" x="252" y="22">Splatting: project</text>
<ellipse class="bxa" cx="300" cy="70" rx="22" ry="10" transform="rotate(20 300 70)"/>
<ellipse class="bxa" cx="350" cy="104" rx="14" ry="22"/>
<ellipse class="bxa" cx="292" cy="130" rx="24" ry="12" transform="rotate(-30 292 130)"/>
<ellipse class="bxa" cx="376" cy="62" rx="12" ry="8"/>
<ellipse class="bxa" cx="330" cy="160" rx="18" ry="10"/>
<rect class="bx" x="440" y="50" width="12" height="124"/>
<path class="ln dash" d="M322,70 H436 M364,104 H436 M316,130 H436 M388,62 H436 M348,160 H436"/>
<text class="s m" x="446" y="190" text-anchor="middle">image</text>
<text class="s ok" x="252" y="210">fast: 60+ FPS</text>
<text class="s m" x="252" y="228">no ray marching</text>
</svg>
<figcaption>NeRF asks a network for color at many points along every ray; splatting just projects blobs onto the image and blends them.</figcaption>
</figure>

### Score Distillation — The Bridge from 2D to 3D

Now clever bridge. **DreamFusion** (Poole et al., 2022) introduced **Score Distillation Sampling (SDS)**, letting 2D diffusion model guide 3D creation without training on 3D data.

Process: start with random 3D representation — NeRF or set of Gaussians. Render from random camera angle to get 2D image. Ask pre-trained diffusion model, “Does this rendering look like [text prompt]?” Noise prediction tells you *how rendered image should change* to better match prompt. Backpropagate that signal through renderer into 3D representation, nudging it from that viewpoint. Pick new random camera angle. Repeat.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Score distillation loop: render the 3D scene from a random camera, add noise and ask a frozen diffusion model with the prompt for its noise prediction, turn that into a gradient on the image, and backpropagate through the renderer to update the 3D scene. Repeat over many views."><title>Score distillation loop: render the 3D scene from a random camera, add noise and ask a frozen diffusion model with the prompt for its noise prediction, turn that into a gradient on the image, and backpropagate through the renderer to update the 3D scene. Repeat over many views.</title><desc>The diffusion model never trains here; it only judges renders, and its judgement flows back into the 3D scene.</desc>
<defs><marker id="b1403f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1403f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="40" width="170" height="44" rx="5"/><text x="105" y="59" text-anchor="middle">3D scene</text><text class="s ac" x="105" y="76" text-anchor="middle">NeRF or Gaussians</text>
<path class="ln" d="M190,62 H288" marker-end="url(#b1403f)"/>
<rect class="bx" x="290" y="40" width="170" height="44" rx="5"/><text x="375" y="59" text-anchor="middle">render</text><text class="s m" x="375" y="76" text-anchor="middle">random camera</text>
<path class="ln" d="M375,84 V148" marker-end="url(#b1403f)"/>
<text class="s m" x="385" y="122">2D image</text>
<rect class="bx" x="290" y="150" width="170" height="44" rx="5"/><text x="375" y="169" text-anchor="middle">frozen diffusion</text><text class="s m" x="375" y="186" text-anchor="middle">+ noise, + prompt</text>
<path class="la" d="M290,172 H192" marker-end="url(#b1403f2)"/>
<text class="s ac" x="240" y="164" text-anchor="middle">gradient</text>
<rect class="bxa" x="20" y="150" width="170" height="44" rx="5"/><text x="105" y="169" text-anchor="middle">update 3D</text><text class="s ac" x="105" y="186" text-anchor="middle">backprop via renderer</text>
<path class="la" d="M105,150 V86" marker-end="url(#b1403f2)"/>
<text class="s m" x="240" y="122" text-anchor="middle">repeat over many views</text>
<text class="s wa" x="20" y="230">Janus: each view judged alone → face on every side</text>
</svg>
<figcaption>The diffusion model never trains here; it only judges renders, and its judgement flows back into the 3D scene.</figcaption>
</figure>

After thousands of iterations across hundreds of viewpoints, 3D representation converges toward object that matches text prompt from every angle. Diffusion model is never fine-tuned. It acts as frozen critic — like art director who cannot paint but judges with extreme taste. 3D representation learns to satisfy critic from all directions at once.

Brilliant idea. Early results had telltale flaw: **Janus problem**. Diffusion model judges each viewpoint independently, so it tends to put recognizable features on every side — dog with face on front and back, for example. Easier to paste face everywhere than build consistent 3D structure that shows dog's face from front and dog's back from behind.

### Beyond SDS

**Zero-1-to-3** took different path. No SDS optimization. It fine-tuned diffusion model to generate *novel views* of object from single input image. Show chair from front, model generates plausible side, back, and top views. Then reconstruct 3D geometry from generated multi-view images with standard 3D reconstruction. No iterative optimization loop. No Janus problem, because model learns view consistency during training.

More recent direct 3D generation models train on real 3D datasets. **Point-E** and **Shap-E** (OpenAI) generate 3D point clouds and implicit 3D representations directly from text prompts. Faster than SDS-based methods and no 2D-to-3D optimization step. Tradeoff: they need large 3D datasets, much harder to curate than 2D image datasets.

Practical choice depends on workflow. SDS is slow but works with any text prompt and any pre-trained image model. Zero-1-to-3 is fast when reference image exists. Direct 3D models are fastest but still limited in diversity and detail. Field is moving toward large 3D-native models. 2D-to-3D distillation still matters — practical technique, and conceptual bridge that showed community what was possible.

## The Sound of AI — Audio and Music Generation

Studio now has images, video clips, and 3D assets. Missing piece: soundtrack — music, sound effects, maybe narration. Here generative AI takes surprising turn. Most successful audio-generation approach does not look like diffusion. It looks like language modeling.

That sounds surprising at first. Images and video are continuous — smooth color and motion — so diffusion fits naturally. Audio is different. Raw audio is sequence of 16,000 to 48,000 samples per second. Diffusion on raw waveforms is possible but extremely expensive because sequences are huge.

### The Tokenization Insight

Breakthrough came from **neural audio codecs**. Models like Google's **SoundStream** (2021) and Meta's **EnCodec** (2022) compress raw audio into discrete tokens — vocabulary of sound fragments, similar to tokenizer splitting text into subword units. A 10-second clip at 24kHz has 240,000 raw samples. After EnCodec compression, it may become about 750 discrete tokens from vocabulary around 1,024.

This reframes audio generation. Instead of generating 240,000 continuous values — intractable for most architectures — generate 750 discrete tokens from fixed vocabulary. Generating token sequences from vocabulary is exactly what language models do.

Best part of this approach: it collapses two different-looking problems — language generation and audio generation — into one framework. Codec acts as translator: continuous audio in, discrete tokens out. Transformer generates new token sequence. Codec decoder turns tokens back into continuous audio. Only codec “knows” audio. Generator is generic sequence model. Elegant.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="A 10 second clip at 24 kHz has 240,000 samples. The codec encoder turns it into about 750 discrete tokens. A transformer predicts new tokens one at a time, and the codec decoder turns tokens back into audio."><title>A 10 second clip at 24 kHz has 240,000 samples. The codec encoder turns it into about 750 discrete tokens. A transformer predicts new tokens one at a time, and the codec decoder turns tokens back into audio.</title><desc>The codec turns 240,000 samples into about 750 tokens, so a plain language-model transformer can generate audio.</desc>
<defs><marker id="b1403g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b1403g2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="lw" d="M20,60 Q27,36 34,60 T48,60 Q53,44 58,60 T68,60 Q75,30 82,60 T96,60 Q101,48 106,60 T116,60 Q123,38 130,60 T144,60 Q150,46 156,60 T168,60"/>
<text class="s wa" x="20" y="100">240,000 samples</text>
<path class="ln" d="M172,60 H194" marker-end="url(#b1403g)"/>
<rect class="bx" x="196" y="40" width="124" height="40" rx="5"/><text x="258" y="65" text-anchor="middle">codec encoder</text>
<path class="ln" d="M320,60 H328" marker-end="url(#b1403g)"/>
<rect class="bxo" x="330" y="45" width="30" height="30"/><text class="s mono" x="345" y="65" text-anchor="middle">t₁</text>
<rect class="bxo" x="365" y="45" width="30" height="30"/><text class="s mono" x="380" y="65" text-anchor="middle">t₂</text>
<rect class="bxo" x="400" y="45" width="30" height="30"/><text class="s mono" x="415" y="65" text-anchor="middle">t₃</text>
<rect class="bx" x="435" y="45" width="30" height="30"/><text class="s m" x="450" y="65" text-anchor="middle">…</text>
<text class="s ok" x="330" y="100">≈ 750 tokens</text>
<text class="s m" x="330" y="116">vocab ≈ 1,024</text>
<path class="la" d="M450,75 V128" marker-end="url(#b1403g2)"/>
<rect class="bxa" x="300" y="130" width="170" height="40" rx="5"/><text x="385" y="147" text-anchor="middle">Transformer</text><text class="s ac" x="385" y="163" text-anchor="middle">predicts next token</text>
<path class="la" d="M300,150 H278" marker-end="url(#b1403g2)"/>
<rect class="bx" x="152" y="130" width="124" height="40" rx="5"/><text x="214" y="155" text-anchor="middle">codec decoder</text>
<path class="ln" d="M152,150 H134" marker-end="url(#b1403g)"/>
<path class="lo" d="M20,150 Q27,126 34,150 T48,150 Q53,134 58,150 T68,150 Q75,120 82,150 T96,150 Q101,138 106,150 T116,150 Q120,140 124,150"/>
<text class="s ok" x="20" y="190">new audio</text>
<text class="s m" x="152" y="190">only the codec knows audio</text>
</svg>
<figcaption>The codec turns 240,000 samples into about 750 tokens, so a plain language-model transformer can generate audio.</figcaption>
</figure>

### AudioLM — Language Modeling for Sound

**AudioLM** (Google, 2022) first showed this approach could reach high quality. It uses SoundStream codec tokens and generates them autoregressively — predict next audio token from all previous tokens, like GPT predicts next word token. Model is hierarchical: first generate “semantic tokens” for high-level content — words spoken, melody played — then generate “acoustic tokens” for fine details — voice timbre, instrument texture.

Results were striking. Given few seconds of speech, AudioLM could continue same voice with coherent words and natural prosody. Given piano piece, it could continue melody in musically plausible way. No one explicitly taught grammar or music theory. Statistical patterns in audio tokens were enough.

### MusicGen — Text-Conditioned Music

**MusicGen** (Meta, 2023) added text conditioning. Architecture: encode music with EnCodec into discrete tokens, then train transformer to generate token sequences conditioned on text description (“upbeat electronic dance music with a heavy bass line”). Transformer uses clever **delay pattern** for multiple parallel codec-token streams. Instead of generating all codebook levels at once or strictly one after another, it offsets them by one timestep each, letting one transformer handle multi-stream generation efficiently.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="MusicGen delay pattern: four codebook rows over seven generation steps. Row k is shifted right by k minus 1 steps, so at each step the transformer emits one token per row, and the four tokens for time 1 land on a diagonal."><title>MusicGen delay pattern: four codebook rows over seven generation steps. Row k is shifted right by k minus 1 steps, so at each step the transformer emits one token per row, and the four tokens for time 1 land on a diagonal.</title><desc>Shifting each codebook row by one more step lets one transformer emit all streams at once, one column per step.</desc>
<text class="h" x="20" y="20">MusicGen delay pattern</text>
<text class="s m" x="133" y="42" text-anchor="middle">1</text><text class="s m" x="179" y="42" text-anchor="middle">2</text><text class="s m" x="225" y="42" text-anchor="middle">3</text><text class="s m" x="271" y="42" text-anchor="middle">4</text><text class="s m" x="317" y="42" text-anchor="middle">5</text><text class="s m" x="363" y="42" text-anchor="middle">6</text><text class="s m" x="409" y="42" text-anchor="middle">7</text>
<text class="s m" x="444" y="42">step</text>
<text class="s" x="20" y="71">codebook 1</text>
<rect class="bxa" x="110" y="50" width="46" height="32"/><text class="s mono" x="133" y="71" text-anchor="middle">1</text>
<rect class="bx" x="156" y="50" width="46" height="32"/><text class="s mono" x="179" y="71" text-anchor="middle">2</text>
<rect class="bx" x="202" y="50" width="46" height="32"/><text class="s mono" x="225" y="71" text-anchor="middle">3</text>
<rect class="bx" x="248" y="50" width="46" height="32"/><text class="s mono" x="271" y="71" text-anchor="middle">4</text>
<rect class="bx" x="294" y="50" width="46" height="32"/><text class="s mono" x="317" y="71" text-anchor="middle">5</text>
<rect class="bx" x="340" y="50" width="46" height="32"/><text class="s mono" x="363" y="71" text-anchor="middle">6</text>
<rect class="bx" x="386" y="50" width="46" height="32"/><text class="s mono" x="409" y="71" text-anchor="middle">7</text>
<text class="s" x="20" y="103">codebook 2</text>
<rect class="bx" x="110" y="82" width="46" height="32"/><text class="s m" x="133" y="103" text-anchor="middle">·</text>
<rect class="bxa" x="156" y="82" width="46" height="32"/><text class="s mono" x="179" y="103" text-anchor="middle">1</text>
<rect class="bx" x="202" y="82" width="46" height="32"/><text class="s mono" x="225" y="103" text-anchor="middle">2</text>
<rect class="bx" x="248" y="82" width="46" height="32"/><text class="s mono" x="271" y="103" text-anchor="middle">3</text>
<rect class="bx" x="294" y="82" width="46" height="32"/><text class="s mono" x="317" y="103" text-anchor="middle">4</text>
<rect class="bx" x="340" y="82" width="46" height="32"/><text class="s mono" x="363" y="103" text-anchor="middle">5</text>
<rect class="bx" x="386" y="82" width="46" height="32"/><text class="s mono" x="409" y="103" text-anchor="middle">6</text>
<text class="s" x="20" y="135">codebook 3</text>
<rect class="bx" x="110" y="114" width="46" height="32"/><text class="s m" x="133" y="135" text-anchor="middle">·</text>
<rect class="bx" x="156" y="114" width="46" height="32"/><text class="s m" x="179" y="135" text-anchor="middle">·</text>
<rect class="bxa" x="202" y="114" width="46" height="32"/><text class="s mono" x="225" y="135" text-anchor="middle">1</text>
<rect class="bx" x="248" y="114" width="46" height="32"/><text class="s mono" x="271" y="135" text-anchor="middle">2</text>
<rect class="bx" x="294" y="114" width="46" height="32"/><text class="s mono" x="317" y="135" text-anchor="middle">3</text>
<rect class="bx" x="340" y="114" width="46" height="32"/><text class="s mono" x="363" y="135" text-anchor="middle">4</text>
<rect class="bx" x="386" y="114" width="46" height="32"/><text class="s mono" x="409" y="135" text-anchor="middle">5</text>
<text class="s" x="20" y="167">codebook 4</text>
<rect class="bx" x="110" y="146" width="46" height="32"/><text class="s m" x="133" y="167" text-anchor="middle">·</text>
<rect class="bx" x="156" y="146" width="46" height="32"/><text class="s m" x="179" y="167" text-anchor="middle">·</text>
<rect class="bx" x="202" y="146" width="46" height="32"/><text class="s m" x="225" y="167" text-anchor="middle">·</text>
<rect class="bxa" x="248" y="146" width="46" height="32"/><text class="s mono" x="271" y="167" text-anchor="middle">1</text>
<rect class="bx" x="294" y="146" width="46" height="32"/><text class="s mono" x="317" y="167" text-anchor="middle">2</text>
<rect class="bx" x="340" y="146" width="46" height="32"/><text class="s mono" x="363" y="167" text-anchor="middle">3</text>
<rect class="bx" x="386" y="146" width="46" height="32"/><text class="s mono" x="409" y="167" text-anchor="middle">4</text>
<text class="s m" x="20" y="200">Cell number = audio time. Each step fills one</text>
<text class="s m" x="20" y="216">column; row k lags k − 1 steps.</text>
<text class="s ac" x="300" y="216">highlighted: time 1</text>
</svg>
<figcaption>Shifting each codebook row by one more step lets one transformer emit all streams at once, one column per step.</figcaption>
</figure>

Output quality is high enough that short MusicGen clips often fool casual listeners into thinking human composed them. For creative studio, this is background-score generator — describe mood, get music.

### Bark and Beyond

**Bark** (Suno, open-sourced in 2023) pushed text-to-audio in broader direction. It generates speech in multiple languages, plus laughter, sighs, music, and sound effects — all from text prompts, including annotations like [laughs] or [music]. Architecture uses cascade of three transformer models: text to semantic tokens, semantic tokens to coarse acoustic tokens, coarse to fine acoustic tokens. Each stage adds detail.

Broader audio-generation landscape also includes diffusion-based systems. **Stable Audio** (Stability AI) uses latent diffusion for music generation, treating spectrograms like Stable Diffusion treats images. **Udio** and **Suno** combine multiple techniques in commercial music-generation services. Field has not converged on one dominant approach the way image generation converged on diffusion. That keeps research active and somewhat unpredictable.

Why codec-plus-language-model works so well for audio is still interesting. Best intuition: neural codec compression is not “lossy” in naive sense. It reorganizes information into form where sequence-level patterns are easier to learn. Codec does not throw away emotion in voice or groove in beat. It distills them into sequence transformer can model.

## Multimodal Generation — Putting It All Together

Studio now has tools for images, precise edits, video, 3D assets, and audio. These began as separate research threads. Frontier work is weaving them together.

**Multimodal generation** means one system that understands and produces multiple modalities — text, images, audio, video, 3D. Joint training can produce richer internal representations than single-modality training. Model that has seen millions of videos with audio can learn links between visual events and sound — bouncing ball and accompanying “thud” — that vision-only model never learns.

Architectural trend points one way: tokenize everything into shared vocabulary. Text is already tokens. Images become patches. Audio becomes codec tokens. Video becomes spacetime patch tokens. 3D objects become multi-view image tokens. Feed all into one large transformer. Model learns cross-modal relationships from data — sounds with images, motions with camera angles, 3D structures with 2D appearances.

Unification is not complete yet. As of 2025, most production systems remain single-modality specialists. Research prototypes are increasingly multimodal, and direction is clear. Endgame for creative studio is one model that takes script and outputs film — visuals, motion, sound, dialogue. Not there yet. Probably not close. Pieces are on table.

## The Creative AI Ecosystem and What It Means

We spent whole journey building technical understanding. Now need to look up from engineering and ask what these tools mean.

Creative studio — one-person film operation using AI tools — is no longer thought experiment. People do this now. Tools exist. Tools work. Improvement rate is fast enough to unsettle even practitioners. That discomfort deserves attention.

### The Copyright Question

Every model discussed was trained on human-created data. Stable Diffusion trained on billions of internet-scraped images — photographs, illustrations, paintings, designs. MusicGen trained on licensed music. Legal question remains unresolved in 2025: does training on copyrighted material count as fair use?

Practical reality is messier. Models can generate images “in style of” specific living artists. They can generate music sounding like specific genres or performers. They can mimic voices from few seconds of sample audio. Whether that is copying, transformative use, or something new beyond current legal frameworks remains unresolved.

### Deepfakes and Trust

Video generation can create realistic footage of events that never happened. Risk is obvious. Detection-versus-generation arms race is already underway. EU AI Act (2024) requires labeling AI-generated content. C2PA standard for content provenance is being adopted by major platforms. Whether that will be enough remains open. Digital watermarking history gives limited reason for optimism.

### Creative Disruption

Film industry is already shifting. 2023 Hollywood writers' and actors' strikes were partly about AI in creative production. Concept artists, illustrators, voice actors, and musicians are all watching with mix of anxiety and adaptation. Some integrate AI into workflows and get productivity gains. Others watch freelance markets shrink.

No neat conclusion here, because situation has none. One thing is clear: informed opinions require understanding technology — how these models work, what they can and cannot do, and where outputs come from. That understanding is what this chapter has been building.

## Recall
1. What gave DALL·E 3 its biggest gain in prompt adherence?
2. What two changes did Stable Diffusion 3 make compared with SDXL?
3. How does a dedicated inpainting model differ from the simple inference-time method?
4. What does the img2img strength parameter control?
5. What is the Janus problem in score distillation sampling, and why does it happen?
6. Why does audio generation often look like language modeling?

<details><summary>Answers</summary>

1. A language model similar to GPT-4 rewrote and expanded the user prompt before the diffusion backbone. It added comprehension, not creativity.
2. It replaced the U-Net with a Multimodal Diffusion Transformer (MMDiT), where text and image-latent tokens attend to each other in every layer, and it switched from a DDPM noise schedule to flow matching.
3. The simple method keeps unmasked pixels at original values at each step and updates only the masked region. The dedicated model is trained with 9 input channels (4 noisy latent, 4 masked-image latent, 1 mask), so it learns "fill this region" during training.
4. How much noise is added to the source image before denoising with the new prompt. Low strength (about 0.3) keeps most structure; high strength (0.8+) regenerates aggressively. 0.0 returns the original; 1.0 ignores the input.
5. The diffusion model judges each viewpoint on its own, so it puts recognizable features on every side, like a dog with a face on front and back.
6. Neural audio codecs (SoundStream, EnCodec) compress raw audio into discrete tokens from a fixed vocabulary. A transformer then generates token sequences, and the codec decoder turns them back into audio.

</details>

## Related on BackpropBytes
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [11 Retrieval, Search & Generative Models · Full syllabus](../syllabus/11-retrieval-search-generative-models.html)
- [07 Computer Vision](../parts/07-computer-vision.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
- [013 — NLP and Tokenization](../topics/013-nlp-and-tokenization.html)
