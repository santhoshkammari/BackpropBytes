# 503 — Video generation models

**Part:** 11 Retrieval, Search & Generative Models
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A video is an image with a time axis, and that one extra axis changes every cost in the
system. Five seconds at 24 fps is 121 frames; at 768×512 that is 47,579,136 pixel values
per channel. A model must produce the whole cube at once, keep neighbouring frames
consistent, follow a text prompt, and be judged on both how each frame looks and how the
motion reads. The field's answer since 2023 is consistent: **compress time as well as
space** (a 3D VAE), then **denoise patches of the latent cube with a transformer** (a DiT),
trained with **flow matching**.

## From frames to a tensor

An image batch is `(B, H, W, C)`. A video batch is `(B, T, H, W, C)` or, in the usual
patch layout, `(B, T/4, H/8, W/8, C)` after a VAE. Everything downstream treats that as a
sequence: flatten the non-batch axes, add positions, run attention. The sequence length is
the whole story.

## The 3D VAE: compress time too

Image VAEs (Stable Diffusion's, for example) compress height and width by 8 and leave time
alone. Applied frame by frame to video they would produce 121 separate latents with no
shared structure and a token count that attention cannot afford. Video models therefore
use a **causal 3D VAE**: convolutions over `(T, H, W)` with a causal mask on time, so frame
`t` can only see frames `≤ t`.

- The first frame is treated specially (it is the "image" case, no past); later frames are
  encoded relative to the decoded past. That also lets the decoder run chunk by chunk, which
  is why long-video pipelines can stream.
- The compression ratios are the model's real budget:

| Model | VAE compression `(T, H, W)` | Note |
|---|---|---|
| HunyuanVideo | 4 × 8 × 8, 16 latent channels | 720p, 129 frames |
| Wan 2.1 / 2.2 | 4 × 16 × 16 | 2×2×2 patchify on top → 4×32×32 effective |
| LTX-Video | 8 × 32 × 32 (1:192) | aggressive compression, buys full attention |

The arithmetic for LTX: 121 × 768 × 512 = 47,579,136 pixels becomes 16 × 24 × 16 = 6,144
latent positions (the 121 frames compress to 16), which is **7,744× fewer** positions.
For Hunyuan at 720p: 129 × 720 × 1280 = 118,886,400 pixels becomes 33 × 90 × 160 = 475,200
positions (about **250×** fewer, since 129 frames compress to 33).

Why this matters: a VAE that compresses time by 8 is doing more for the compute budget than
any attention trick. LTX-Video's 1:192 compression is exactly what makes full spatiotemporal
self-attention affordable; its README claims 5 s of 24 fps 768×512 in 2 s on an H100.

## Spatio-temporal attention

After the VAE, the latent cube is cut into patches and flattened. Two families:

- **Full 3D attention.** Every token sees every other token, across space and time. Best
  quality, quadratic in `T·H·W`. HunyuanVideo uses it; at 720p, 129 frames the latent has
  475,200 positions, so the pairwise score matrix is 475,200² ≈ 2.26×10¹¹ entries. Nobody
  materialises that in one shot; it is sharded, chunked or windowed in practice.
- **Factorized attention.** Attend within each frame (spatial), then across frames at each
  spatial position (temporal). For 16 latent frames of 24×16 = 384 tokens:
  spatial = 16 × 384² = 2,359,296 pairs; temporal = 384 × 16² = 98,304 pairs;
  total 2,457,600 vs 37,748,736 for full attention on the same 6,144 tokens, about
  **15.4× less**. This is the STDiT idea in Open-Sora, and it is the direct descendant of
  the space-time factorized 3D convolutions in Ho et al.'s Video Diffusion Models.

Text conditioning is a third set of keys and values: cross-attention from video tokens to
text-encoder states, on top of whichever self-attention layout the model uses.

## The denoiser: U-Net → DiT

The lineage is short and each step is worth knowing:

1. **Video Diffusion Models** (Ho et al., 2022) extended image diffusion to video with a
   3D U-Net and factorized space-time convolutions, and showed diffusion over *latent*
   video too.
2. **Video LDM / Align your Latents** (Blattmann et al., 2023) added temporal layers to a
   pretrained image latent diffusion model and generated high-resolution video. Cheap,
   because the image prior is reused.
3. **AnimateDiff** (Guo et al., 2023) made the temporal attention a plug-and-play "motion
   module" that can be dropped into a personalised text-to-image model without retuning it.
4. **DiT** (Peebles & Xie, 2023) replaced the U-Net with a transformer over latent patches.
   DiT-XL/2 reaches FID 2.27 on ImageNet 256×256, and the architecture is what every modern
   video model is built on.
5. **SD3 / MMDiT** (Esser et al., 2024) showed that text and image tokens can share one
   transformer with separate weights per stream, and swapped the noise objective for
   rectified flow.
6. **Sora** (OpenAI, 2024) made the video transformer operate on "spacetime patches" of
   latent codes, trained on native-size video and images of variable duration, resolution
   and aspect ratio, generating up to a minute.

### Flow matching, in one paragraph

Instead of learning to predict the noise added at step `t`, flow matching learns the
**velocity** of a path from noise to data: regress `v(x_t, t) = x_1 - x_0` for the straight
interpolation `x_t = (1-t)x_0 + t x_1`. Rectified flow is the same idea with a path that is
straightened by re-flow. The practical payoff is fewer sampling steps and a more stable
training signal at video scale. High-resolution video then uses a **flow shift**: the
timestep sampling is skewed toward high noise (HunyuanVideo uses shift 7.0), because a
720p cube has far more signal-to-noise work to do than an image.

Guidance is still the dial: classifier-free guidance (Ho & Salimans, 2022) trains the model
both with and without the text condition and extrapolates away from the unconditional
prediction at sampling time. Higher scale → better prompt adherence, worse diversity and
more saturated motion.

## Reading the model zoo

- **CogVideoX** (Yang et al., 2024): a 3D causal VAE plus an "expert transformer" that
  lets text and video tokens interact in one stack; 5B model at 720×480, 49 frames,
  8 fps; 1.5 model at 1360×768, 81 frames, 16 fps.
- **HunyuanVideo** (Kong et al., 2024): 13B parameters, dual-stream transformer blocks that
  later merge into single-stream, full attention, causal 3D VAE 4×8×8×16. The card states
  that 720p, 129 frames needs about 60 GB of GPU memory at inference.
- **Wan** (Team Wan, 2025): Wan 2.1 ships 14B and 1.3B models; the 1.3B runs in 8.19 GB of
  VRAM. Wan 2.2 turns the denoiser into a mixture of two experts (high-noise and low-noise)
  switched by SNR: 27B total, 14B active, with a 5B VAE at 4×16×16 compression.
- **LTX-Video** (HaCohen et al., 2024): a 1:192 VAE (8×32×32) enabling full spatiotemporal
  self-attention, and real-time generation on a single H100.

The open models tend to trade the same three levers: VAE compression, attention layout, and
expert size. Closed models (Sora) hide the levers but describe the same shape.

## Evaluation: what "good video" means

- **FVD** (Unterthiner et al., 2018): Fréchet Video Distance. Extract features from a video
  encoder (I3D, 400-dim, needs more than 10 frames), fit Gaussians to real and generated
  features, and measure the Fréchet distance between them. It is to video what FID is to
  images: one number, sensitive to the feature extractor and to frame count, and only
  loosely aligned with what a viewer sees.
- **Pixel metrics** (PSNR, SSIM, LPIPS) measure reconstruction or paired similarity, not
  generation quality; they are used for VAE and upscaler checks.
- **VBench** (Huang et al., 2024): 16 dimensions split into **7 quality** (subject
  consistency, background consistency, temporal flicker, motion smoothness, dynamic degree,
  aesthetic quality, imaging quality) and **9 semantic** (object class, multiple objects,
  human action, colour, spatial relationship, scene, appearance style, temporal style,
  overall consistency). Each dimension is a separate model-backed check, and the suite is
  validated against human preference annotations.
- **VBench-2.0** (Zheng et al., 2025): 18 dimensions in five categories, aimed at
  *intrinsic faithfulness* (does the world obey commonsense and physics?) rather than
  surface quality.
- **Human evaluation** is still the ground truth, and every automated score is a proxy for
  it.

The honest summary: FVD says "does the distribution look like video", VBench says "which
aspect broke", and people say "is it any good". A model can win one and lose another.

## Deep reads

1. Video Diffusion Models — https://arxiv.org/abs/2204.03458
   Space-time factorized 3D U-Net; extends diffusion to latent video.
2. Align your Latents (Video LDM) — https://arxiv.org/abs/2304.08818
   Temporal layers on a pretrained image LDM; high-resolution video synthesis.
3. AnimateDiff — https://arxiv.org/abs/2307.04725
   Plug-and-play motion module = temporal attention; no per-model tuning.
4. Latent Video Diffusion Models for high-fidelity long video — https://arxiv.org/abs/2211.13221
   Hierarchical latent video diffusion.
5. DiT: Scalable Diffusion Models with Transformers — https://arxiv.org/abs/2212.09748
   Transformer over latent patches replaces the U-Net; DiT-XL/2 FID 2.27 (ImageNet 256).
6. SD3: Scaling Rectified Flow Transformers — https://arxiv.org/abs/2403.03206
   Rectified flow + MMDiT with separate text/image weights.
7. Flow Matching for Generative Modeling — https://arxiv.org/abs/2210.02747
   Regress conditional vector fields; simulation-free CNF training.
8. Classifier-Free Diffusion Guidance — https://arxiv.org/abs/2207.12598
   Joint conditional/unconditional training, guidance by extrapolation.
9. Sora: Video generation models as world simulators — https://openai.com/index/video-generation-models-as-world-simulators/
   Spacetime patches of latent codes; native-size training; up to a minute.
10. CogVideoX — https://arxiv.org/abs/2408.06072
    3D causal VAE + expert transformer; 720×480×49 at 8 fps (5B).
11. HunyuanVideo — https://arxiv.org/abs/2412.03603
    13B, causal 3D VAE 4×8×8×16, full attention, flow shift 7.0.
12. Wan: Open and Advanced Large-Scale Video Generative Models — https://arxiv.org/abs/2503.20314
    14B/1.3B (1.3B in 8.19 GB VRAM); Wan 2.2 MoE 27B total / 14B active.
13. LTX-Video: Realtime Video Latent Diffusion — https://arxiv.org/abs/2501.00103
    1:192 VAE (8×32×32), full spatiotemporal attention, real-time on H100.
14. VBench — https://arxiv.org/abs/2311.17982 and https://github.com/Vchitect/VBench
    16 dimensions (7 quality + 9 semantic), human preference annotations.
15. VBench-2.0 — https://arxiv.org/abs/2503.21755
    18 dimensions in 5 categories; intrinsic faithfulness.
16. Towards Accurate Generative Models of Video (FVD) — https://arxiv.org/abs/1812.01717
    I3D features, Fréchet distance between feature distributions.
17. Video Diffusion Models: A Survey — https://arxiv.org/abs/2405.03150
    Map of the design space.
18. common_metrics_on_video_quality — https://github.com/JunyaoHu/common_metrics_on_video_quality
    FVD, SSIM, LPIPS, PSNR in one small script.

## The single fact

Every design choice in video generation is buying back sequence length. A 3D VAE turns a
121-frame cube into 6,144 tokens; patchify shrinks it again; factorized or windowed
attention cuts the pairwise matrix from `n²` to something affordable. The model quality
curve is mostly the curve of "how many latent tokens can we attend over, and how well did
we compress them".

## What is still missing

- FVD numbers are rarely comparable across papers (different feature extractors, frame
  counts, and resolutions). Treat cross-paper tables with suspicion.
- VBench dimensions are model-backed proxies; they can be gamed and they disagree with
  each other.
- Long video (minutes), audio, and precise control are still open problems; most open
  models are short-clip models.
- The Sora report describes the shape but not the details (no architecture, no data, no
  compute). Everything concrete about closed models is inference.

## Next targets

- Wan 2.2's MoE routing and the 5B VAE in detail.
- LTX-2 / LTX-2.5: audio-video joint generation.
- VBench-2.0 category list and which dimensions separate open models.
- Sparse / linear attention for video (the next step after factorization).
