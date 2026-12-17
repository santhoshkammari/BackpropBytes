# Chapter 7: Deep Learning Foundations

This chapter builds a neural network from one neuron up: activations, weight init, loss functions, and backprop by hand.
Then it shows why deep networks break (vanishing and exploding gradients) and the modern fixes that keep training stable.
After it, you can trace a forward and backward pass, pick the right loss, and diagnose a broken training run from gradient norms.

```mermaid
flowchart LR
  S1["1. Neural Network Basics"] --> S2["2. Loss Functions"]
  S2 --> S3["3. Backpropagation"]
  S3 --> S4["4. Training Stability"]
  S4 --> S5["5. Nice to Know"]
  S1 --- K1["Neuron, perceptron, XOR wall<br/>ReLU, GELU, softmax<br/>He and Xavier init"]
  S2 --- K2["MSE, MAE, Huber<br/>Cross-entropy with logits<br/>Focal, contrastive, InfoNCE"]
  S3 --- K3["Chain rule backward<br/>Reverse-mode autograd<br/>zero_grad, detach, checkpointing"]
  S4 --- K4["Vanishing and exploding gradients<br/>Normalization, residuals<br/>Clipping, warmup"]
  S5 --- K5["Lottery ticket, double descent<br/>Grokking, distillation<br/>Hopfield to attention, NTK"]
```
