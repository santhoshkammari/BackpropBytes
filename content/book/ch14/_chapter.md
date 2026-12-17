# Chapter 14: Generative Models

This chapter covers models that create new data: autoencoders, VAEs, GANs, flows, energy-based models and diffusion, then modern image, video, 3D and audio systems.
After it, you can explain how each family generates samples, what it trades away, and how to evaluate generated output without fooling yourself.

```mermaid
flowchart LR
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
