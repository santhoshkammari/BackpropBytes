# Chapter 7: Deep Learning Foundations

This chapter builds a neural network from one neuron up: activations, weight init, loss functions, and backprop by hand.
Then it shows why deep networks break (vanishing and exploding gradients) and the modern fixes that keep training stable.
After it, you can trace a forward and backward pass, pick the right loss, and diagnose a broken training run from gradient norms.

```mermaid
flowchart LR
    accTitle: Chapter 7: Deep Learning Foundations
    accDescr: Flowchart: 1. Neural Network Basics; 2. Loss Functions; 3. Backpropagation; 4. Training Stability; 5. Nice to Know; Neuron, perceptron, XOR wall ReLU, GELU, softmax He and Xavier ...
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

<figure class="dg">
<svg viewBox="0 0 480 404" role="img" aria-label="Chapter 7 map: section 1 basics gives the network and section 2 gives the loss; both feed section 3 backprop. Backprop shows the gradient is a product of factors, which section 4 stability builds on, together with activation and init choices from section 1. Section 5 extends all of them."><title>Chapter 7 map: section 1 basics gives the network and section 2 gives the loss; both feed section 3 backprop. Backprop shows the gradient is a product of factors, which section 4 stability builds on, together with activation and init choices from section 1. Section 5 extends all of them.</title><desc>Numbers give the reading order; each arrow points from a section to a section that builds on it.</desc>
<defs><marker id="b0700a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0700a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="40" width="180" height="52" rx="5"/>
<text x="110" y="61.4" text-anchor="middle">1 Basics</text>
<text class="s m" x="110" y="78.9" text-anchor="middle">neuron, ReLU, init</text>
<rect class="bx" x="280" y="40" width="180" height="52" rx="5"/>
<text x="370" y="61.4" text-anchor="middle">2 Loss</text>
<text class="s m" x="370" y="78.9" text-anchor="middle">MSE, CE, focal</text>
<rect class="bxa" x="150" y="140" width="180" height="52" rx="5"/>
<text x="240" y="161.4" text-anchor="middle">3 Backprop</text>
<text class="s m" x="240" y="178.9" text-anchor="middle">chain rule backward</text>
<rect class="bxa" x="150" y="240" width="180" height="52" rx="5"/>
<text x="240" y="261.4" text-anchor="middle">4 Stability</text>
<text class="s m" x="240" y="278.9" text-anchor="middle">vanish, explode, fixes</text>
<rect class="bx dash" x="20" y="340" width="440" height="52" rx="5"/>
<text x="240" y="361.4" text-anchor="middle">5 Nice to know</text>
<text class="s m" x="240" y="378.9" text-anchor="middle">lottery ticket, grokking, distillation, NTK</text>
<path class="la" d="M110,92 L198,137" marker-end="url(#b0700a1)"/>
<path class="la" d="M370,92 L282,137" marker-end="url(#b0700a1)"/>
<path class="la" d="M240,192 V238" marker-end="url(#b0700a1)"/>
<path class="ln" d="M40,92 V266 H148" marker-end="url(#b0700a2)"/>
<path class="ln" d="M240,292 V338" marker-end="url(#b0700a2)"/>
<text class="s m" x="165" y="112">network</text>
<text class="s m" x="330" y="130">loss = start</text>
<text class="s m" x="250" y="222">grad = product of factors</text>
<text class="s m" x="48" y="216">activation, init</text>
</svg>
<figcaption>Numbers give the reading order; each arrow points from a section to a section that builds on it.</figcaption>
</figure>
