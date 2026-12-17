# Chapter 8: Training Deep Networks

This chapter is about how to make a deep network actually train: optimizers and schedules, normalization and regularization, the PyTorch training loop, other frameworks, debugging, and scaling to many GPUs.
After it, you can write a full training loop, choose a sane default recipe (AdamW + warmup + cosine), find and fix training bugs, and pick the right memory and multi-GPU tricks.

```mermaid
flowchart LR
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
