# 426 — Beyond images

**Part:** 11 Retrieval, Search & Generative Models > Diffusion → Flow Matching & Generative Applications > Beyond images
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## The one idea

Image generation settled on a recipe: compress pixels into a latent, denoise the latent with a transformer, and train the denoiser with flow matching. Every other modality is the same recipe with a different *shape* of latent and a different *encoder* that produces it. Video is a latent with a time axis. 3D is a latent with views or geometry. Audio is a latent, or a sequence of codec tokens. Multimodal generation is several of those token streams in one sequence.

So the interesting questions "beyond images" are not really about new mathematics. They are about three things:

1. **What is the representation?** What does the encoder turn the raw signal into, and how much does it compress?
2. **What does attention see?** Space only, space and time, several modalities at once?
3. **Where does the training signal come from?** Real data of that modality, or a pretrained 2D model used as a critic?

Everything below is one of those three questions in a different costume.

## From still to motion: video generation

### What actually changes when time is added

An image model learns the statistics of natural images. A video model has to learn the statistics of *physically plausible spacetime volumes*: a ball thrown in frame 1 must arc through frame 30, a face must stay the same face, lighting cannot flicker. This is **temporal coherence**, and it is harder than spatial coherence because the correlations are longer-range: a hand reaching for a cup in frame 1 may not touch it until frame 60.

The compute problem follows from the same fact. A 10-second 720p clip is not 300 independent images; it is a tensor of shape `(T, H, W, C)` and attention over all of its tokens is quadratic in `T·H·W`. Everything clever in video generation is about making that tensor smaller or making attention cheaper (3D VAEs, patchification, sparse or windowed attention).

### Three ways to add a time axis

1. **Temporal attention on top of an image model.** Keep the 2D spatial layers, add attention across frames at the same spatial position, interleave the two. Cheap to bolt on, and it is how many early video models were built.
2. **Spacetime patches into a diffusion transformer (DiT).** Cut the video into cubes spanning width, height and time, project each cube to a token, and let a transformer treat the whole clip as one sequence. This is the Sora recipe: a video compression network turns raw video into latents, the latents are decomposed into spacetime patches, and a diffusion transformer is trained on the patch sequence (Source: https://openai.com/index/video-generation-models-as-world-simulators/). It handles variable durations, resolutions and aspect ratios natively, and scales like a language model.
3. **Keyframes plus interpolation.** Generate a few key frames with an image model, then let a lighter model invent the motion between them. Modular and easy to control, but the in-between model still has to invent plausible physics.

Modern open models mostly took route 2, with a 3D causal VAE doing the compression before the transformer.

### The compression stack

The VAE is where video generation is won or lost. It must compress space *and* time while keeping motion and text legible after decoding.

- **HunyuanVideo (1.0, 13B):** causal 3D VAE with a `4×8×8` compression (time × height × width) and 16 latent channels, then a DiT trained with flow matching (Source: https://arxiv.org/abs/2412.03603).
- **HunyuanVideo 1.5 (8.3B):** 3D causal VAE at `16×` spatial and `4×` temporal compression, a DiT with *Selective and Sliding Tile Attention* (SSTA) that prunes redundant spatiotemporal KV blocks, and a video super-resolution stage; it handles text-to-video and image-to-video in one framework (Source: https://arxiv.org/abs/2511.18870; https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5).
- **Wan 2.2:** the 5B TI2V model uses a VAE with `4×16×16` compression (64 overall), pushed to `4×32×32` by an extra patchification layer, which is what lets it run 720p at 24 fps on a 24 GB consumer card (Source: https://github.com/Wan-Video/Wan2.2).
- **LTX-Video:** an even more aggressive Video-VAE at `1:192` compression with `32×` spatiotemporal downscaling, designed together with the denoising transformer rather than separately (Source: https://arxiv.org/abs/2501.00103).

The pattern: more compression in the VAE means fewer tokens for the transformer, which means cheaper attention. The cost is reconstruction quality, especially of motion and small text.

### The open flow-matching DiT generation (2025–26)

The named models in this topic are the open-weights frontier of this lineage. All three are DiT video models trained with flow-matching-style objectives, and all three are open enough to run yourself.

- **Wan 2.2 (Alibaba, mid-2025).** Its contribution is a **mixture of experts** in the denoising loop. The A14B models have two experts of about 14B parameters each: a high-noise expert for the early steps, which lay out the scene, and a low-noise expert for the late steps, which refine detail. Total 27B, but only 14B active per step, so compute stays near Wan 2.1's. The switch point is a signal-to-noise ratio threshold, `t_moe` at half of `SNR_min`, because SNR falls monotonically as denoising proceeds. The 5B TI2V model is dense, with the high-compression VAE above. Wan 2.2 was trained on +65.6% more images and +83.2% more videos than Wan 2.1, and is Apache-2.0 (Source: https://github.com/Wan-Video/Wan2.2; https://arxiv.org/abs/2503.20314).
- **HunyuanVideo 1.5 (Tencent, late 2025).** 8.3B parameters, aimed at consumer GPUs. Its architectural bet is SSTA: instead of full 3D attention over every spacetime token, it selects and slides tiles over the spatiotemporal KV blocks, dropping the redundant ones. It also uses glyph-aware text encoding for bilingual prompts, and a separate super-resolution network. The report notes that flow matching is particularly sensitive to the shift hyper-parameter when token counts vary across stages, so it schedules the shift with token length (Source: https://arxiv.org/abs/2511.18870).
- **LTX-2 (Lightricks, 2026).** 19B parameters split into an asymmetric dual stream: a 14B video stream and a 5B audio stream, coupled by bidirectional audio-video cross-attention, temporal positional embeddings and cross-modality AdaLN for a shared timestep. It uses a multilingual text encoder and *modality-aware classifier-free guidance* (modality-CFG) to improve audiovisual alignment. It generates video with synchronized speech, background and foley, and the weights and code are public (Source: https://arxiv.org/abs/2601.03233; https://huggingface.co/Lightricks/LTX-2).

Other open points on the curve: CogVideoX, a 3D VAE plus "expert transformer" generating 10-second, 16 fps, 768×1360 video (Source: https://arxiv.org/abs/2408.06072); Stable Video Diffusion for image-to-video (Source: https://arxiv.org/abs/2311.15127); and Meta's Movie Gen, 1080p video with synchronized audio (Source: https://arxiv.org/abs/2410.13720).

### The commercial frontier

The closed models set the target the open ones chase:

- **Sora** (OpenAI, Feb 2024) popularized spacetime patches and showed that scaling a DiT on video data produces apparently emergent physics. **Sora 2** moved from video to *video and audio* in one model, and claims a better grasp of physics and controllability across multi-shot instructions (Source: https://openai.com/index/sora-2/).
- **Veo** (Google DeepMind) reached *native audio* with Veo 3, generating dialogue, sound effects and ambience alongside the picture, and Veo 3.1 added creative controls and extended videos (Source: https://deepmind.google/models/veo/).
- **Kling** (Kuaishou) and **Runway** compete on motion quality, camera control and shot continuity rather than on being downloadable.

The convergence is visible: video models are becoming audio-video models (Sora 2, Veo 3, LTX-2), and the audio is generated by the same model rather than pasted on afterwards.

### Evaluating video

Image metrics do not work, because they score frames independently. **FVD** (Fréchet Video Distance) compares distributions of features from a video encoder, so it does see motion, but it aggregates the whole distribution and misses one-frame artifacts a human spots instantly (Source: https://arxiv.org/abs/1812.01717). **VBench** and its successor **VBench-2.0** decompose quality into named dimensions; VBench-2.0 argues that earlier benchmarks measured superficial faithfulness (aesthetics, temporal consistency, basic prompt adherence) and moves toward *intrinsic faithfulness*: physics, commonsense, causality (Source: https://arxiv.org/abs/2503.21755). Human evaluation is still the only authority on the things people actually notice.

## Escaping Flatland: 3D generation

### Why 3D is a different problem

An image has a canonical representation: a grid of pixels. 3D does not. A scene can be a mesh, a set of points, a radiance field, a set of Gaussians, a signed distance function, or a latent. And 3D training data is scarcer and harder to label than images. Generation methods are therefore split by which representation they produce and where their supervision comes from.

### Representations first: NeRF and Gaussian splatting

**NeRF** (2020) made 3D differentiable and neural: a fully connected network takes a 5D coordinate (position `x,y,z` plus viewing direction `θ,φ`) and returns color and density, and an image is rendered by tracing rays and integrating along them (Source: https://arxiv.org/abs/2003.08934). It is beautiful and slow, because each pixel needs hundreds of network queries.

**3D Gaussian Splatting** (2023) replaced the continuous field with an explicit cloud of anisotropic 3D Gaussians, each with position, covariance, opacity and spherical-harmonic color. Rendering projects them to 2D, sorts by depth and alpha-blends in `16×16` tiles; there is no ray marching. The paper reports real-time rendering at 1080p (≥ 30 fps), 1–5 million Gaussians per scene, and optimization in tens of minutes on one GPU (Source: https://arxiv.org/abs/2308.04079). It became the default representation for reconstruction almost overnight.

### Route A: optimize a 3D thing against a 2D judge

**DreamFusion** (2022) is the conceptual bridge. Start with a random 3D representation, render it from a random camera, ask a frozen pretrained 2D text-to-image diffusion model whether the render matches the prompt, and use the diffusion model's noise prediction as a gradient on the image that can be backpropagated through the renderer into the 3D parameters. This is **Score Distillation Sampling** (the paper calls it probability density distillation). No 3D training data is needed at all (Source: https://arxiv.org/abs/2209.14988).

Its failure mode is famous: the **Janus problem**. Each view is judged independently, so the easiest way to satisfy the critic is to paint the recognizable feature on every side, giving a dog a face front and back. Later work fixed this with better view conditioning and consistency terms, and **Zero-1-to-3** took a different route entirely: fine-tune a diffusion model to generate *novel views* of an object from a single input image and camera pose, then reconstruct geometry from the generated views (Source: https://arxiv.org/abs/2303.11328).

### Route B: generate the 3D representation directly

Feed-forward models learn a mapping from an image (or text) to a 3D representation in one pass:

- **Shap-E** generates the parameters of implicit functions, which can be rendered as meshes or radiance fields (Source: https://arxiv.org/abs/2305.02463).
- **LRM** predicts a 3D model from one image in about five seconds with a transformer over triplanes (Source: https://arxiv.org/abs/2311.04400).
- **TripoSR** is an LRM-family model that produces a mesh from a single image in under 0.5 seconds, with better data processing and training (Source: https://arxiv.org/abs/2403.02151).
- **Hunyuan3D 2.0** splits the problem into a shape model (Hunyuan3D-DiT, a flow-based diffusion transformer over geometry) and a texture model (Hunyuan3D-Paint) that paints the resulting mesh (Source: https://arxiv.org/abs/2501.12202).

The tradeoff is the mirror image of SDS: fast and consistent, but limited by how much 3D data exists and how diverse it is. In practice, 2025-26 production pipelines mix both: generate shape, then texture, then check views, then refine.

### Where 3D generation lands

Games and VFX are the first real customers, because they already have 3D pipelines and a content bottleneck. Hunyuan3D Studio, for example, is an end-to-end pipeline for game-ready assets (Source: https://arxiv.org/abs/2509.12815). The next step is **4D**: dynamic 3D from a monocular video, where the representation must move as well as look right (Source: https://arxiv.org/abs/2404.03736).

## The sound of AI: audio and music

### Why audio looks like language modeling

Raw audio at 16–48 kHz is enormous: a minute of 24 kHz mono is 1.44 million samples. Diffusion on raw waveforms is possible but spends most of its capacity on high-frequency detail that ears do not care about. The breakthrough was the **neural audio codec**: an encoder-decoder trained with reconstruction and adversarial losses that turns audio into a short sequence of discrete tokens from a residual vector quantizer.

- **SoundStream** (2021): fully convolutional encoder/decoder plus residual vector quantization, compressing speech, music and general audio to speech-codec bitrates (Source: https://arxiv.org/abs/2107.03312).
- **EnCodec** (2022): streaming encoder-decoder, quantized latent, a single multiscale spectrogram adversary, and a loss-balancer for stable training (Source: https://arxiv.org/abs/2210.13438).

Once audio is a token sequence, generation becomes next-token prediction, and all of the language-model machinery applies.

### The language-model branch

- **AudioLM** (2022) showed the recipe: map audio to discrete tokens, model them with a language model, and use a hierarchical scheme with semantic tokens (content) followed by acoustic tokens (timbre, texture) (Source: https://arxiv.org/abs/2209.03143).
- **MusicGen** (2023) added text conditioning over several parallel codec streams, and solved the multi-stream problem with a **delay pattern**: offset each codebook row by one more timestep so a single transformer emits one token per row per step instead of needing a cascade (Source: https://arxiv.org/abs/2306.05284).
- Speech synthesis and voice cloning (zero-shot TTS) run on the same idea, with a speaker prompt as the condition.

### The diffusion branch

Not everything became a language model. **Stable Audio** (2024) is latent diffusion over a fully convolutional VAE, generating 44.1 kHz stereo music and sound effects, conditioned on text and *timing* so that duration is controlled (Source: https://arxiv.org/abs/2402.04825). Hybrid systems are common: an autoregressive planner over a coarse structure, then a diffusion renderer for the waveform detail.

Commercial music generation (Suno, Udio) and open foundation models such as **ACE-Step** (Source: https://arxiv.org/abs/2506.00045) sit at different points on the open/closed axis, but they share the same three-part shape: a codec or VAE, a sequence model, and a decoder.

### Sound that fits the picture

The newest twist is conditioning audio on video: **Video-Foley** generates sound effects synchronized to the events in a clip (Source: https://arxiv.org/abs/2408.11915), and LTX-2 generates the audio track and the video track jointly with cross-attention between the two streams (Source: https://arxiv.org/abs/2601.03233). That is the point where audio generation stops being a separate task and becomes one stream of a multimodal model.

## Multimodal generation: putting it together

There are two ways to unify modalities, and the field has not settled on one.

**Tokenize everything, one transformer, one loss.** Text is already tokens; images become patches through a VQ tokenizer; audio becomes codec tokens; video becomes spacetime tokens.

- **Chameleon** (2024) is early-fusion, token-based and mixed-modal: it understands and generates images and text in arbitrary sequences with one Transformer and one objective (Source: https://arxiv.org/abs/2405.09818).
- **Emu3** argues that next-token prediction alone is enough, by tokenizing text, images and video and training a single model on the mixed sequence (Source: https://arxiv.org/abs/2409.18869).
- **Janus** points out a tension: understanding wants high-level semantic features, generation wants fine-grained detail, and forcing both through one visual encoder hurts understanding. It decouples them into separate encoders for the two directions (Source: https://arxiv.org/abs/2410.13848).

**Hybrid losses on continuous tokens.** **Transfusion** keeps text as discrete tokens with a language-modeling loss, but treats image patches as continuous and trains them with a diffusion loss in the same transformer (Source: https://arxiv.org/abs/2408.11039). This keeps the quality of continuous image latents without giving up the simplicity of one sequence.

Native audio-video models such as LTX-2 add a third axis: not just "text and image in one model" but "two continuous modalities generated together with cross-attention". The endgame people describe, one model that takes a script and returns a film with picture, motion, sound and dialogue, is not here yet, but the pieces are on the table.

## The creative AI ecosystem and what it means

The technical story has a social shadow, and the infrastructure being built around it is worth knowing.

### Provenance

Two complementary approaches:

- **C2PA / Content Credentials** is an open technical standard for stating the origin and edit history of digital content, so a file can carry a signed record of what made it and what changed it (Source: https://c2pa.org/).
- **SynthID** embeds imperceptible watermarks into generated images, video, audio and text at creation time, so the output can be detected later even without metadata (Source: https://deepmind.google/models/synthid/).

Metadata is easy to strip and watermarks are statistical, so neither is a complete answer; together they raise the cost of passing generated content off as real.

### Law

- **EU AI Act, Article 50:** providers of AI systems that generate synthetic image, audio or video content must mark outputs in a machine-readable format and make them detectable as artificially generated; deployers of deepfakes must disclose them (Source: https://artificialintelligenceact.eu/article/50/).
- **United States Copyright Office, Report on Copyright and Artificial Intelligence:** Part 1 (July 2024) covers digital replicas, Part 2 (January 2025) covers the copyrightability of generative outputs, and Part 3 (pre-publication, May 2025) covers training (Source: https://www.copyright.gov/ai/).

### Economics and craft

The uncomfortable part is not that the models are bad; it is that they are good enough to change who gets paid for what. Storyboarding, rotoscoping, Foley, background art, voice work and stock music are all tasks with a generated substitute. The usual historical answer (tools change the job, they do not end it) is probably partly right, and the timeline is what people actually argue about.

What is not arguable: understanding the technology changes the quality of the argument. Knowing that a video model is a spacetime-patch DiT doing flow matching, that a 3D model is either optimizing against a 2D critic or predicting a 3D latent, and that an audio model is often a language model over codec tokens, is what separates "AI will replace artists" from a specific claim about which part of the job is being automated.

## Key facts

- Video = image recipe plus a time axis: 3D VAE compression, spacetime patchification, and attention over a much longer sequence.
- Wan 2.2's MoE keeps 14B active of 27B total by splitting denoising between a high-noise and a low-noise expert, switched at half the minimum SNR.
- HunyuanVideo 1.5 is 8.3B and bets on SSTA to prune redundant spatiotemporal attention; LTX-2 is 19B (14B video + 5B audio) and couples the two streams with cross-attention.
- 3D generation splits into optimization against a 2D critic (SDS, with its Janus problem) and direct prediction of a 3D representation (LRM, TripoSR, Hunyuan3D 2.0).
- Audio generation converges on neural codecs plus sequence models, with latent diffusion for high-fidelity stereo music.
- Every one of these is now a place where a multimodal model can put several modalities in one sequence or one attention block.

## Sources

- Sora technical report: https://openai.com/index/video-generation-models-as-world-simulators/
- Sora 2: https://openai.com/index/sora-2/
- Veo: https://deepmind.google/models/veo/
- Wan 2.2: https://github.com/Wan-Video/Wan2.2 ; Wan report: https://arxiv.org/abs/2503.20314
- HunyuanVideo: https://arxiv.org/abs/2412.03603 ; HunyuanVideo 1.5: https://arxiv.org/abs/2511.18870 ; https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5
- LTX-Video: https://arxiv.org/abs/2501.00103 ; LTX-2: https://arxiv.org/abs/2601.03233 ; https://huggingface.co/Lightricks/LTX-2
- CogVideoX: https://arxiv.org/abs/2408.06072 ; Stable Video Diffusion: https://arxiv.org/abs/2311.15127 ; Movie Gen: https://arxiv.org/abs/2410.13720
- FVD: https://arxiv.org/abs/1812.01717 ; VBench-2.0: https://arxiv.org/abs/2503.21755
- NeRF: https://arxiv.org/abs/2003.08934 ; 3D Gaussian Splatting: https://arxiv.org/abs/2308.04079
- DreamFusion: https://arxiv.org/abs/2209.14988 ; Zero-1-to-3: https://arxiv.org/abs/2303.11328 ; Shap-E: https://arxiv.org/abs/2305.02463
- LRM: https://arxiv.org/abs/2311.04400 ; TripoSR: https://arxiv.org/abs/2403.02151 ; Hunyuan3D 2.0: https://arxiv.org/abs/2501.12202 ; Hunyuan3D Studio: https://arxiv.org/abs/2509.12815 ; SC4D: https://arxiv.org/abs/2404.03736
- SoundStream: https://arxiv.org/abs/2107.03312 ; EnCodec: https://arxiv.org/abs/2210.13438 ; AudioLM: https://arxiv.org/abs/2209.03143 ; MusicGen: https://arxiv.org/abs/2306.05284
- Stable Audio: https://arxiv.org/abs/2402.04825 ; ACE-Step: https://arxiv.org/abs/2506.00045 ; Video-Foley: https://arxiv.org/abs/2408.11915
- Chameleon: https://arxiv.org/abs/2405.09818 ; Emu3: https://arxiv.org/abs/2409.18869 ; Transfusion: https://arxiv.org/abs/2408.11039 ; Janus: https://arxiv.org/abs/2410.13848
- C2PA: https://c2pa.org/ ; SynthID: https://deepmind.google/models/synthid/ ; EU AI Act Art. 50: https://artificialintelligenceact.eu/article/50/ ; US Copyright Office: https://www.copyright.gov/ai/
