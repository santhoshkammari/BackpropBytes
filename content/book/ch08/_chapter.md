# Chapter 8: Training Deep Networks

This chapter is about how to make a deep network actually train: optimizers and schedules, normalization and regularization, the PyTorch training loop, other frameworks, debugging, and scaling to many GPUs.
After it, you can write a full training loop, choose a sane default recipe (AdamW + warmup + cosine), find and fix training bugs, and pick the right memory and multi-GPU tricks.

```mermaid
flowchart LR
    accTitle: Chapter 8: Training Deep Networks
    accDescr: Flowchart: 1. Optimization and schedules; 2. Normalization, regularization, gradients; 3. PyTorch training; 4. TensorFlow, Keras and JAX; 5. Debugging and stability; 6. Scaling ...
  S1["1. Optimization and schedules"] --> S2["2. Normalization, regularization, gradients"]
  S2 --> S3["3. PyTorch training"]
  S3 --> S4["4. TensorFlow, Keras and JAX"]
  S4 --> S5["5. Debugging and stability"]
  S5 --> S6["6. Scaling and efficiency"]
  S6 --> S7["7. Nice to know"]
  S1 --- K1["SGD to AdamW<br/>warmup + cosine"]
  S2 --- K2["BatchNorm, LayerNorm, RMSNorm<br/>dropout, weight decay, clipping"]
  S3 --- K3["autograd, training loop<br/>DataLoader, AMP, DDP"]
  S4 --- K4["eager vs graph vs<br/>function transforms"]
  S5 --- K5["overfit one batch<br/>NaN fixes, silent bugs"]
  S6 --- K6["VRAM budget, FSDP / ZeRO<br/>Chinchilla scaling"]
  S7 --- K7["SWA, EMA, distillation<br/>SAM, DeepSpeed"]
```

<figure class="dg">
<svg viewBox="0 0 480 390" role="img" aria-label="Map of chapter 8. Optimizers and normalization feed the PyTorch training loop. The loop leads to other frameworks, to debugging when loss goes bad, and to scaling with AMP and DDP. Debugging links to scaling through NaN in FP16. Scaling and optimizers lead on to the nice-to-know tools."><title>Map of chapter 8. Optimizers and normalization feed the PyTorch training loop. The loop leads to other frameworks, to debugging when loss goes bad, and to scaling with AMP and DDP. Debugging links to scaling through NaN in FP16. Scaling and optimizers lead on to the nice-to-know tools.</title><desc>Sections 1 and 2 build the PyTorch loop of section 3; sections 4 to 6 take that loop to other frameworks, debug it and scale it.</desc>
<defs><marker id="b0800a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0800b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="20" y="14" width="170" height="46" rx="6"/><text class="h" x="105" y="34" text-anchor="middle">1. Optimizers</text><text class="s m" x="105" y="52" text-anchor="middle">SGD → AdamW, cosine</text>
<rect class="bxa" x="290" y="14" width="170" height="46" rx="6"/><text class="h" x="375" y="34" text-anchor="middle">2. Norm + reg</text><text class="s m" x="375" y="52" text-anchor="middle">norm, dropout, decay</text>
<rect class="bxo" x="155" y="110" width="170" height="46" rx="6"/><text class="h" x="240" y="130" text-anchor="middle">3. PyTorch loop</text><text class="s m" x="240" y="148" text-anchor="middle">autograd, AMP, DDP</text>
<rect class="bx" x="20" y="214" width="170" height="46" rx="6"/><text class="h" x="105" y="234" text-anchor="middle">4. TF, Keras, JAX</text><text class="s m" x="105" y="252" text-anchor="middle">eager vs graph</text>
<rect class="bxw" x="290" y="214" width="170" height="46" rx="6"/><text class="h" x="375" y="234" text-anchor="middle">5. Debugging</text><text class="s m" x="375" y="252" text-anchor="middle">overfit 1 batch, NaN</text>
<rect class="bxa" x="290" y="330" width="170" height="46" rx="6"/><text class="h" x="375" y="350" text-anchor="middle">6. Scaling</text><text class="s m" x="375" y="368" text-anchor="middle">ZeRO, Chinchilla</text>
<rect class="bx" x="20" y="330" width="170" height="46" rx="6"/><text class="h" x="105" y="350" text-anchor="middle">7. Nice to know</text><text class="s m" x="105" y="368" text-anchor="middle">SWA, EMA, distill</text>
<path class="la" d="M105,60 L203,107" marker-end="url(#b0800b)"/>
<text class="s ac" x="150" y="98" text-anchor="end">AdamW + schedule</text>
<path class="la" d="M375,60 L277,107" marker-end="url(#b0800b)"/>
<text class="s ac" x="330" y="98">norm, clipping</text>
<path class="ln" d="M200,156 L122,211" marker-end="url(#b0800a)"/>
<text class="s m" x="128" y="182" text-anchor="end">other APIs</text>
<path class="ln" d="M280,156 L358,211" marker-end="url(#b0800a)"/>
<text class="s m" x="354" y="186">loss goes bad</text>
<path class="ln" d="M240,156 V300 H330 V327" marker-end="url(#b0800a)"/>
<text class="s m" x="248" y="292">AMP, DDP</text>
<path class="ln dash" d="M375,260 V327" marker-end="url(#b0800a)"/>
<text class="s m" x="383" y="298">NaN in FP16</text>
<path class="ln" d="M290,353 H193" marker-end="url(#b0800a)"/>
<text class="s m" x="241" y="346" text-anchor="middle">DeepSpeed</text>
<path class="ln dash" d="M20,37 H10 V353 H17" marker-end="url(#b0800a)"/>
</svg>
<figcaption>Sections 1 and 2 build the PyTorch loop of section 3; sections 4 to 6 take that loop to other frameworks, debug it and scale it.</figcaption>
</figure>
