# Chapter 14: Generative Models

This chapter covers models that create new data: autoencoders, VAEs, GANs, flows, energy-based models and diffusion, then modern image, video, 3D and audio systems.
After it, you can explain how each family generates samples, what it trades away, and how to evaluate generated output without fooling yourself.

```mermaid
flowchart LR
    accTitle: Chapter 14: Generative Models
    accDescr: Flowchart: 1. Classic Generative Models; 2. Diffusion Models; 3. Modern Breakthroughs; 4. Evaluating Generative Models; 5. Nice to Know; VAE: ELBO, reparameterization; ...
  S1["1. Classic Generative Models"] --> S2["2. Diffusion Models"]
  S2 --> S3["3. Modern Breakthroughs"]
  S3 --> S4["4. Evaluating Generative Models"]
  S4 --> S5["5. Nice to Know"]
  S1 --- K1["VAE: ELBO, reparameterization"]
  S1 --- K2["GAN: minimax, mode collapse"]
  S1 --- K3["Flows and EBMs"]
  S2 --- K4["Forward noise, reverse denoise"]
  S2 --- K5["Guidance, latent diffusion"]
  S2 --- K6["Fast sampling, flow matching"]
  S3 --- K7["Text-to-image and editing"]
  S3 --- K8["Video, 3D, audio"]
  S4 --- K9["FID, CLIP Score, precision/recall"]
  S4 --- K10["Human eval, Goodhart's Law"]
  S5 --- K11["Style transfer, score matching"]
  S5 --- K12["Discrete diffusion, VQGAN"]
```

<figure class="dg">
<svg viewBox="0 0 480 326" role="img" aria-label="Chapter map: 1 classic models (autoencoder, VAE, GAN, flow, EBM) lead to 2 diffusion through score matching and denoising; diffusion with latent space and guidance powers 3 modern image, video, 3D and audio tools; 4 evaluation judges their outputs; 5 adds more methods. Dashed links: the guidance knob in section 2 is the quality-diversity knob in section 4, and score matching from section 1 returns in depth in section 5."><title>Chapter map: 1 classic models (autoencoder, VAE, GAN, flow, EBM) lead to 2 diffusion through score matching and denoising; diffusion with latent space and guidance powers 3 modern image, video, 3D and audio tools; 4 evaluation judges their outputs; 5 adds more methods. Dashed links: the guidance knob in section 2 is the quality-diversity knob in section 4, and score matching from section 1 returns in depth in section 5.</title><desc>Each section builds on the one before; the dashed links mark ideas that come back later in the chapter.</desc>
<defs><marker id="b1400a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b1400b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="20" width="230" height="40" rx="5"/><text x="30" y="37">1 Classic models</text><text class="s m" x="30" y="53">AE, VAE, GAN, flow, EBM</text>
<rect class="bxa" x="20" y="84" width="230" height="40" rx="5"/><text x="30" y="101">2 Diffusion</text><text class="s m" x="30" y="117">noise, denoise, CFG, latent</text>
<rect class="bxa" x="20" y="148" width="230" height="40" rx="5"/><text x="30" y="165">3 Modern breakthroughs</text><text class="s m" x="30" y="181">image, edit, video, 3D, audio</text>
<rect class="bxo" x="20" y="212" width="230" height="40" rx="5"/><text x="30" y="229">4 Evaluating</text><text class="s m" x="30" y="245">FID, CLIP, P/R, humans</text>
<rect class="bx" x="20" y="276" width="230" height="40" rx="5"/><text x="30" y="293">5 Nice to know</text><text class="s m" x="30" y="309">style transfer, VQGAN, ODEs</text>
<path class="la" d="M60,60 V82" marker-end="url(#b1400a)"/><path class="la" d="M60,124 V146" marker-end="url(#b1400a)"/><path class="la" d="M60,188 V210" marker-end="url(#b1400a)"/><path class="la" d="M60,252 V274" marker-end="url(#b1400a)"/>
<text class="s ac" x="72" y="77">score + denoising → diffusion</text>
<text class="s ac" x="72" y="141">latent diffusion + CFG → tools</text>
<text class="s ac" x="72" y="205">how to judge the outputs</text>
<text class="s ac" x="72" y="269">more methods to know</text>
<path class="ln dash" d="M250,100 H440 V236 H254" marker-end="url(#b1400b)"/>
<text class="s m" x="258" y="94">CFG = quality vs diversity</text>
<path class="ln dash" d="M250,40 H462 V300 H254" marker-end="url(#b1400b)"/>
<text class="s m" x="258" y="34">score matching, in depth</text>
</svg>
<figcaption>Each section builds on the one before; the dashed links mark ideas that come back later in the chapter.</figcaption>
</figure>
