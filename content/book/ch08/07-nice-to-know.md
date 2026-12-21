# Nice to Know

## Idea
These are not day-one tools. Come back here when the basics are not enough: when the model does not fit, when you need the last percent of accuracy, or when you must deploy a big model on a small device.

## Picture
```mermaid
flowchart LR
    accTitle: Nice to Know
    accDescr: Flowchart: Basics not enough; Need more accuracy; Model too big or slow; Need smaller model; Lost experiments; SWA, EMA, SAM; ...
  A["Basics not enough"] --> B["Need more accuracy"]
  A --> C["Model too big or slow"]
  A --> D["Need smaller model"]
  A --> E["Lost experiments"]
  B --> B1["SWA, EMA, SAM"]
  B --> B2["Curriculum learning,<br/>progressive resizing"]
  C --> C1["Gradient checkpointing,<br/>torch.compile"]
  C --> C2["DeepSpeed ZeRO,<br/>Megatron-LM, LAMB/LARS"]
  D --> D1["Knowledge distillation"]
  E --> E1["W&B, MLflow"]
```

Weight averaging smooths noisy training, often giving better models. Knowledge distillation shrinks giants into pocket-size students. Curriculum learning and progressive resizing start with easy examples first. Gradient checkpointing and `torch.compile` train bigger models faster. Exotic optimizers like SAM and LAMB matter when competing or scaling to thousands of GPUs. Experiment tracking (W&B) saves runs from day one.

## Weight Averaging & EMA

SGD and Adam training is noisy by design. Each mini-batch nudges weights in slightly different direction. Final weights are where optimizer stopped, not necessarily best point visited. Weight averaging fixes this. Average many snapshots instead of trusting last one.

### Stochastic Weight Averaging (SWA)

Idea is simple. Train model normally for most epochs. In final 20–25%, save weights at end of each epoch. When training ends, average saved checkpoints into one weight set. Deploy averaged model.

Why it works: averaged weights land in **flatter regions** of loss landscape. Flat minimum means small weight perturbations do not spike loss. Sharp minima can look great on training set, then fail under distribution shift. Averaging nearby points spreads solution across wider basin. Wider basins usually generalize better. Izmailov et al. (2018) showed consistent 1–2% accuracy gains for free.

PyTorch has built-in support. Wrap model with `torch.optim.swa_utils.AveragedModel`, use `SWALR` during averaging phase, call `update_bn` at end to recalculate batch norm stats for averaged weights. Easy to forget. Skip it, accuracy drops because running stats match original weights, not averaged ones. **When you'll need it:** squeezing last bit of performance before deployment, especially in vision tasks. Cheapest upgrade for trained model.

### Exponential Moving Average (EMA)

EMA solves same problem differently. Instead of averaging checkpoints at end, keep **shadow copy** of model weights through training, updating every step: `EMA = α × EMA + (1 − α) × current_weights`, where α is usually 0.999 or 0.9999. Shadow weights are smoothed training trajectory. Train with real weights. Evaluate and deploy with shadow weights.

Think running diary, not final exam. Real weights study: jump around, correct mistakes, overcorrect sometimes. EMA weights record overall trend, filtering day-to-day noise. This is Polyak averaging. Known since 1992 to improve convergence.

EMA is everywhere in modern deep learning. Diffusion models use it (original DDPM paper applies EMA by default). GANs use it (EMA weights help stabilize training). Self-supervised methods like BYOL use momentum encoder, which is basically EMA of main encoder. Training generative model? You are probably using EMA, even if you do not notice.

Difference from SWA matters. EMA is online: updated every step, old weights decay exponentially. SWA is offline: average last N checkpoints uniformly. EMA adapts more to recent training. SWA treats all saved checkpoints equally. In practice, EMA runs during training; SWA gets added at end. **When you'll need it:** production models, generative models, or anytime you want more stability without changing training loop.

<figure class="dg">
<svg viewBox="0 0 480 324" role="img" aria-label="Top: SWA gives equal weight to the checkpoints of the last 5 of 20 epochs and none before. Bottom: EMA gives weight to every step, largest for the newest and shrinking exponentially for older steps."><title>Top: SWA gives equal weight to the checkpoints of the last 5 of 20 epochs and none before. Bottom: EMA gives weight to every step, largest for the newest and shrinking exponentially for older steps.</title><desc>SWA averages a few late checkpoints equally; EMA updates every step and lets older weights fade away.</desc>
<text class="h ok" x="20" y="20">SWA: equal weight, last 25%</text>
<line class="gr" x1="40" y1="109" x2="56" y2="109"/>
<line class="gr" x1="61" y1="109" x2="77" y2="109"/>
<line class="gr" x1="82" y1="109" x2="98" y2="109"/>
<line class="gr" x1="103" y1="109" x2="119" y2="109"/>
<line class="gr" x1="124" y1="109" x2="140" y2="109"/>
<line class="gr" x1="145" y1="109" x2="161" y2="109"/>
<line class="gr" x1="166" y1="109" x2="182" y2="109"/>
<line class="gr" x1="187" y1="109" x2="203" y2="109"/>
<line class="gr" x1="208" y1="109" x2="224" y2="109"/>
<line class="gr" x1="229" y1="109" x2="245" y2="109"/>
<line class="gr" x1="250" y1="109" x2="266" y2="109"/>
<line class="gr" x1="271" y1="109" x2="287" y2="109"/>
<line class="gr" x1="292" y1="109" x2="308" y2="109"/>
<line class="gr" x1="313" y1="109" x2="329" y2="109"/>
<line class="gr" x1="334" y1="109" x2="350" y2="109"/>
<rect class="bxo" x="355" y="50" width="16" height="60" rx="0"/>
<rect class="bxo" x="376" y="50" width="16" height="60" rx="0"/>
<rect class="bxo" x="397" y="50" width="16" height="60" rx="0"/>
<rect class="bxo" x="418" y="50" width="16" height="60" rx="0"/>
<rect class="bxo" x="439" y="50" width="16" height="60" rx="0"/>
<path class="ln" d="M40,110 H460"/>
<text class="s ok" x="405" y="42" text-anchor="middle">each 1/5</text>
<text class="s m" x="40" y="128">train normally</text>
<text class="s m" x="460" y="128" text-anchor="end">epochs →</text>
<text class="h ac" x="20" y="166">EMA: every step, old weights fade</text>
<rect class="bxa" x="40" y="268.84707849539313" width="16" height="1.1529215046068482" rx="0"/>
<rect class="bxa" x="61" y="268.5588481192414" width="16" height="1.4411518807585602" rx="0"/>
<rect class="bxa" x="82" y="268.1985601490518" width="16" height="1.8014398509482001" rx="0"/>
<rect class="bxa" x="103" y="267.74820018631476" width="16" height="2.25179981368525" rx="0"/>
<rect class="bxa" x="124" y="267.18525023289345" width="16" height="2.814749767106562" rx="0"/>
<rect class="bxa" x="145" y="266.4815627911168" width="16" height="3.5184372088832028" rx="0"/>
<rect class="bxa" x="166" y="265.601953488896" width="16" height="4.398046511104003" rx="0"/>
<rect class="bxa" x="187" y="264.50244186112" width="16" height="5.497558138880003" rx="0"/>
<rect class="bxa" x="208" y="263.1280523264" width="16" height="6.871947673600004" rx="0"/>
<rect class="bxa" x="229" y="261.410065408" width="16" height="8.589934592000004" rx="0"/>
<rect class="bxa" x="250" y="259.26258176" width="16" height="10.737418240000006" rx="0"/>
<rect class="bxa" x="271" y="256.5782272" width="16" height="13.421772800000006" rx="0"/>
<rect class="bxa" x="292" y="253.222784" width="16" height="16.777216000000006" rx="0"/>
<rect class="bxa" x="313" y="249.02848" width="16" height="20.97152000000001" rx="0"/>
<rect class="bxa" x="334" y="243.7856" width="16" height="26.214400000000005" rx="0"/>
<rect class="bxa" x="355" y="237.232" width="16" height="32.76800000000001" rx="0"/>
<rect class="bxa" x="376" y="229.04" width="16" height="40.96000000000001" rx="0"/>
<rect class="bxa" x="397" y="218.79999999999998" width="16" height="51.20000000000001" rx="0"/>
<rect class="bxa" x="418" y="206.0" width="16" height="64.0" rx="0"/>
<rect class="bxa" x="439" y="190.0" width="16" height="80.0" rx="0"/>
<path class="ln" d="M40,270 H460"/>
<text class="s m" x="460" y="288" text-anchor="end">steps → now</text>
<text class="s m" x="40" y="288">drawn with α = 0.8; real α ≈ 0.999</text>
<text class="mono" x="40" y="314">EMA = α·EMA + (1−α)·w</text>
</svg>
<figcaption>SWA averages a few late checkpoints equally; EMA updates every step and lets older weights fade away.</figcaption>
</figure>

## Training Strategies

### Knowledge Distillation

Have 10-billion-parameter model, highly accurate and impossible to deploy on phone. Knowledge distillation transfers what model knows into student a hundred times smaller.

Key insight: model's soft probability outputs contain more information than hard labels. When teacher sees cat image and outputs cat=0.7, tiger=0.2, lynx=0.1, secondary probabilities matter. They encode *relationships between classes* that hard label "cat" ignores. Hinton et al. (2015) called this **"dark knowledge"**. Information hiding in wrong answers.

To amplify dark knowledge, use **temperature scaling**. Divide logits by temperature T before softmax: softmax(z_i / T). At T=1, probabilities are normal. At T=3 or T=5, distribution softens: dominant class drops, minor classes rise, inter-class relationships get louder. Teacher and student use same temperature. Student learns teacher's softened outputs.

<figure class="dg">
<svg viewBox="0 0 480 258" role="img" aria-label="Bar chart of teacher probabilities for cat, tiger and lynx. At T = 1 they are 0.70, 0.20 and 0.10. At T = 3 they become 0.46, 0.30 and 0.24."><title>Bar chart of teacher probabilities for cat, tiger and lynx. At T = 1 they are 0.70, 0.20 and 0.10. At T = 3 they become 0.46, 0.30 and 0.24.</title><desc>Dividing the logits by T = 3 flattens 0.70, 0.20, 0.10 into 0.46, 0.30, 0.24, so the hint that a cat looks like a tiger gets louder.</desc>
<rect class="bxa" x="120" y="12" width="18" height="14" rx="2"/>
<text class="s" x="144" y="24">T = 1</text>
<rect class="bxo" x="240" y="12" width="18" height="14" rx="2"/>
<text class="s" x="264" y="24">T = 3 (softer)</text>
<rect class="bxa" x="76" y="60.0" width="40" height="140.0" rx="0"/>
<rect class="bxo" x="124" y="108.39999999999999" width="40" height="91.60000000000001" rx="0"/>
<text class="s" x="96" y="54.0" text-anchor="middle">0.70</text>
<text class="s" x="144" y="102.39999999999999" text-anchor="middle">0.46</text>
<text x="120" y="220" text-anchor="middle">cat</text>
<rect class="bxa" x="196" y="160.0" width="40" height="40.0" rx="0"/>
<rect class="bxo" x="244" y="139.6" width="40" height="60.4" rx="0"/>
<text class="s" x="216" y="154.0" text-anchor="middle">0.20</text>
<text class="s" x="264" y="133.6" text-anchor="middle">0.30</text>
<text x="240" y="220" text-anchor="middle">tiger</text>
<rect class="bxa" x="316" y="180.0" width="40" height="20.0" rx="0"/>
<rect class="bxo" x="364" y="152.0" width="40" height="48.0" rx="0"/>
<text class="s" x="336" y="174.0" text-anchor="middle">0.10</text>
<text class="s" x="384" y="146.0" text-anchor="middle">0.24</text>
<text x="360" y="220" text-anchor="middle">lynx</text>
<path class="ln" d="M50,200 H430"/>
<text class="s m" x="240" y="248" text-anchor="middle">softmax(z / T): small classes get louder</text>
</svg>
<figcaption>Dividing the logits by T = 3 flattens 0.70, 0.20, 0.10 into 0.46, 0.30, 0.24, so the hint that a cat looks like a tiger gets louder.</figcaption>
</figure>

Student loss is usually weighted mix: α × KL-divergence between student and teacher soft outputs, plus (1 − α) × standard cross-entropy with hard labels. First term teaches student *how teacher thinks*. Second term keeps training grounded. This is how Apple deploys models on-device, how DistilBERT kept 97% of BERT's performance with 40% fewer parameters, and how smaller LLMs increasingly learn from much larger ones. **When you'll need it:** smaller, faster model that keeps larger-model quality—edge deployment, mobile, latency-critical serving.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The same image goes to a frozen teacher and a small student. Both logits pass through softmax with the same temperature T and are compared with KL divergence, weighted by alpha. The student logits are also compared with the hard label by cross-entropy, weighted by one minus alpha. The two parts add up to the student loss."><title>The same image goes to a frozen teacher and a small student. Both logits pass through softmax with the same temperature T and are compared with KL divergence, weighted by alpha. The student logits are also compared with the hard label by cross-entropy, weighted by one minus alpha. The two parts add up to the student loss.</title><desc>The student copies the teacher's softened outputs (KL part) and still learns the true label (CE part).</desc>
<defs><marker id="b0807a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="180" y="12" width="120" height="32" rx="6"/><text x="240" y="33" text-anchor="middle">image x</text>
<path class="ln" d="M210,44 L117,70" marker-end="url(#b0807a)"/><path class="ln" d="M270,44 L333,70" marker-end="url(#b0807a)"/>
<rect class="bx" x="20" y="72" width="170" height="46" rx="6"/><text class="h" x="105" y="91" text-anchor="middle">Teacher</text><text class="s m" x="105" y="109" text-anchor="middle">big, frozen</text>
<rect class="bxa" x="250" y="72" width="170" height="46" rx="6"/><text class="h" x="335" y="91" text-anchor="middle">Student</text><text class="s m" x="335" y="109" text-anchor="middle">small, trained</text>
<path class="ln" d="M105,118 V146" marker-end="url(#b0807a)"/><path class="ln" d="M315,118 V146" marker-end="url(#b0807a)"/>
<rect class="bx" x="20" y="148" width="170" height="36" rx="6"/><text x="105" y="171" text-anchor="middle">softmax(z/T)</text>
<rect class="bxa" x="250" y="148" width="130" height="36" rx="6"/><text x="315" y="171" text-anchor="middle">softmax(z/T)</text>
<text class="s ac" x="220" y="170" text-anchor="middle">same T</text>
<path class="ln" d="M105,184 L168,212" marker-end="url(#b0807a)"/><path class="ln" d="M315,184 L252,212" marker-end="url(#b0807a)"/>
<rect class="bxa" x="120" y="214" width="180" height="36" rx="6"/><text x="210" y="237" text-anchor="middle">α × KL</text>
<path class="ln" d="M420,95 H445 V212" marker-end="url(#b0807a)"/><text class="s m" x="392" y="168">+ label</text>
<rect class="bx" x="320" y="214" width="150" height="36" rx="6"/><text x="395" y="237" text-anchor="middle">(1−α) × CE</text>
<path class="ln" d="M210,250 L238,282" marker-end="url(#b0807a)"/><path class="ln" d="M395,250 L332,282" marker-end="url(#b0807a)"/>
<rect class="bxo" x="170" y="284" width="200" height="36" rx="6"/><text x="270" y="307" text-anchor="middle">student loss</text>
</svg>
<figcaption>The student copies the teacher's softened outputs (KL part) and still learns the true label (CE part).</figcaption>
</figure>

### Curriculum Learning

Bengio et al. (2009) formalized intuitive idea. Humans learn better with easy material first, hard material later. Neural networks may do same.

Rank training examples by difficulty. Feed easy examples early, hard examples later. Model builds foundation before edge cases. On noisy datasets, this helps more because easy examples are often clean ones. Model gets stable signal first, then sees noisy, ambiguous samples that would confuse untrained model.

Hard part: defining "difficulty." Reason curriculum learning is not universal. You need scoring function. No one-size-fits-all answer. Common choices: loss value itself (low-loss examples on pretrained model are "easy"), model confidence, or hand-made heuristics (shorter sentences easier, lower-resolution images easier). Self-paced learning automates this by letting model decide what is easy during training. Gaining traction in 2024 for LLMs and multi-modal tasks.

In practice, curriculum learning helps on messy real-world datasets and sequence tasks. On clean benchmarks like CIFAR-10, effect is small. Struggling with convergence on noisy data? Worth trying. Data already clean and balanced? Spend time elsewhere. **When you'll need it:** noisy or imbalanced datasets, sequence modeling, or tasks where "easy" has clear meaning.

### Progressive Resizing

This is curriculum learning for image resolution. Start training on small images—64×64 or 128×128. After model learns coarse features (shapes, colors, basic patterns), raise resolution to 224×224 or higher for final phase.

Economics are strong. 64×64 image has 16× fewer pixels than 256×256 image, so forward pass is much cheaper. Same VRAM fits larger batches, which stabilizes gradients. Early epochs run fast, so iteration is fast. Model learns global structure first—the outline of dog, general color palette—then refines details like fur texture or whiskers.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="A 64 by 64 image beside a 256 by 256 image that holds 16 tiles of 64 by 64. Below, a training timeline: early epochs use 64 to 128 pixel images with big batches, the final phase uses 224 pixels or more."><title>A 64 by 64 image beside a 256 by 256 image that holds 16 tiles of 64 by 64. Below, a training timeline: early epochs use 64 to 128 pixel images with big batches, the final phase uses 224 pixels or more.</title><desc>Train first on small images that cost 16× fewer pixels, then switch to full size to learn fine details.</desc>
<rect class="bxa" x="40" y="60" width="32" height="32" rx="0"/><text class="s" x="56" y="110" text-anchor="middle">64×64</text>
<rect class="bxo" x="180" y="40" width="128" height="128" rx="0"/>
<path class="gr" d="M212,40 V168 M244,40 V168 M276,40 V168 M180,72 H308 M180,104 H308 M180,136 H308"/>
<rect class="fa" x="180" y="40" width="32" height="32"/>
<text class="s" x="244" y="186" text-anchor="middle">256×256</text><text class="s m" x="244" y="204" text-anchor="middle">= 16 tiles of 64×64</text>
<text class="s ac" x="124" y="66" text-anchor="middle">16× fewer</text><text class="s ac" x="124" y="84" text-anchor="middle">pixels</text>
<text class="s" x="330" y="60">small images:</text>
<text class="s ok" x="330" y="82">cheap forward pass</text>
<text class="s ok" x="330" y="102">bigger batches</text>
<text class="s ok" x="330" y="122">acts as regularizer</text>
<text class="s m" x="20" y="242">early epochs</text><text class="s m" x="460" y="242" text-anchor="end">final phase</text>
<rect class="bxa" x="20" y="250" width="264" height="34" rx="0"/><text class="s" x="152" y="272" text-anchor="middle">64–128 px, big batches</text>
<rect class="bxo" x="284" y="250" width="176" height="34" rx="0"/><text class="s" x="372" y="272" text-anchor="middle">224+ px, details</text>
<text class="s m" x="460" y="302" text-anchor="end">epochs →</text>
</svg>
<figcaption>Train first on small images that cost 16× fewer pixels, then switch to full size to learn fine details.</figcaption>
</figure>

Jeremy Howard and fast.ai popularized this technique. Kaggle image winners use it often. It also regularizes: small images cannot overfit high-frequency details that are not present. **When you'll need it:** image classification and segmentation tasks, especially when VRAM is limited or you want faster iteration during early experiments.

## Memory & Compute Tricks

### Gradient Checkpointing

Memory problem in deep training: forward pass stores activations from every layer for backward pass. 100-layer ResNet stores 100 activation sets. Transformer with 96 layers stores 96 attention maps and 96 intermediate-state sets. VRAM disappears fast.

Gradient checkpointing (activation checkpointing) makes deliberate trade. Discard most activations during forward pass, recompute them during backward pass. Keep activations only at selected "checkpoint" layers. When backprop reaches gap, rerun forward pass from nearest checkpoint to regenerate needed values.

Math is elegant. If model has L layers and you place checkpoints every √L layers, memory drops from O(L) to O(√L). Big reduction. Cost: one additional forward pass through each segment. In practice, roughly 60% memory savings for about 20–30% more training time. This is why you can fine-tune 7B-parameter LLM on single consumer GPU. Without it, cluster needed. PyTorch: `torch.utils.checkpoint`. Hugging Face Transformers: set `gradient_checkpointing=True` in training config. **When you'll need it:** any time model barely fits in VRAM, which is often with modern architectures.

### torch.compile (PyTorch 2.0+)

For years, PyTorch's eager execution—run each operation immediately, one at a time—was best debugging feature and biggest performance weakness. Every operation launches separate GPU kernel, returns to Python, launches next kernel. Overhead adds up.

`torch.compile` changes this. One line—`model = torch.compile(model)`—and TorchDynamo intercepts Python bytecode, extracts tensor operations into computation graph, and hands graph to TorchInductor for optimization. Inductor fuses adjacent operations into single GPU kernels, optimizes memory layouts, and can generate custom Triton kernels on fly.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Top: in eager mode Python launches op1, op2 and op3 as separate GPU kernels and returns to Python after each. Bottom: torch.compile passes the model code through TorchDynamo to get a graph, then TorchInductor fuses the ops into one kernel."><title>Top: in eager mode Python launches op1, op2 and op3 as separate GPU kernels and returns to Python after each. Bottom: torch.compile passes the model code through TorchDynamo to get a graph, then TorchInductor fuses the ops into one kernel.</title><desc>Eager mode pays a launch and a Python round trip for every op; torch.compile turns the ops into a graph and fuses them.</desc>
<defs><marker id="b0807b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0807c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h wa" x="20" y="20">Eager: one op at a time</text>
<text class="s m" x="20" y="50">Python</text>
<text class="s m" x="20" y="92">GPU</text>
<rect class="bx" x="80" y="34" width="40" height="24" rx="3"/>
<rect class="bxw" x="136" y="76" width="50" height="24" rx="3"/>
<text class="s" x="161" y="93" text-anchor="middle">op1</text>
<path class="ln" d="M120,50 L134,80" marker-end="url(#b0807b)"/>
<path class="ln dash" d="M186,84 L208,54" marker-end="url(#b0807b)"/>
<rect class="bx" x="210" y="34" width="40" height="24" rx="3"/>
<rect class="bxw" x="266" y="76" width="50" height="24" rx="3"/>
<text class="s" x="291" y="93" text-anchor="middle">op2</text>
<path class="ln" d="M250,50 L264,80" marker-end="url(#b0807b)"/>
<path class="ln dash" d="M316,84 L338,54" marker-end="url(#b0807b)"/>
<rect class="bx" x="340" y="34" width="40" height="24" rx="3"/>
<rect class="bxw" x="396" y="76" width="50" height="24" rx="3"/>
<text class="s" x="421" y="93" text-anchor="middle">op3</text>
<path class="ln" d="M380,50 L394,80" marker-end="url(#b0807b)"/>
<text class="s wa" x="20" y="124">a kernel launch and a return to Python per op</text>
<text class="h ok" x="20" y="158">torch.compile</text>
<rect class="bx" x="20" y="170" width="100" height="44" rx="6"/><text x="70" y="197" text-anchor="middle">model code</text>
<rect class="bxa" x="140" y="170" width="150" height="44" rx="6"/><text x="215" y="188" text-anchor="middle">TorchDynamo</text><text class="s" x="215" y="206" text-anchor="middle">bytecode → graph</text>
<rect class="bxa" x="310" y="170" width="160" height="44" rx="6"/><text x="390" y="188" text-anchor="middle">TorchInductor</text><text class="s" x="390" y="206" text-anchor="middle">fuse ops, Triton</text>
<path class="ln" d="M120,192 H138" marker-end="url(#b0807b)"/>
<path class="ln" d="M290,192 H308" marker-end="url(#b0807b)"/>
<path class="lo" d="M390,214 V238" marker-end="url(#b0807c)"/>
<rect class="bxo" x="310" y="240" width="160" height="40" rx="6"/><text x="390" y="265" text-anchor="middle">one fused kernel</text>
<text class="s ok" x="20" y="254">1.5–3× faster</text>
<text class="s wa" x="20" y="274">first call: 30 s to minutes</text>
</svg>
<figcaption>Eager mode pays a launch and a Python round trip for every op; torch.compile turns the ops into a graph and fuses them.</figcaption>
</figure>

Typical speedup: 1.5×–3× with no model-code changes. Catch: first forward pass is slow because graph compilation can take 30 seconds to several minutes on large models. Later passes are fast. As of 2024, it is stable for standard architectures—CNNs, transformers, most attention variants—but can fail on dynamic control flow, custom CUDA extensions, or unusual tensor operations. Error messages are improving. Try it early on new projects. **When you'll need it:** any PyTorch training or inference workload where speed matters.

## Exotic Optimizers

### Lookahead Optimizer

Lookahead (Zhang et al., 2019) wraps base optimizer—usually Adam or SGD—and adds second set of "slow weights." Inner optimizer updates "fast weights" normally for k steps (usually 5–10). Then Lookahead moves slow weights toward fast weights: `slow = slow + α × (fast − slow)`, then resets fast weights to match. It periodically checks whether optimization is still heading somewhere useful.

<figure class="dg">
<svg viewBox="0 0 480 312" role="img" aria-label="The fast weights take 5 zig-zag steps from the start point. The slow weights then move half way along the straight line toward where the fast weights ended, and the fast weights restart from there."><title>The fast weights take 5 zig-zag steps from the start point. The slow weights then move half way along the straight line toward where the fast weights ended, and the fast weights restart from there.</title><desc>The fast weights wander for k steps; the slow weights then take one calm step part of the way toward them.</desc>
<defs><marker id="b0807e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<ellipse class="gr" cx="430" cy="60" rx="36" ry="20"/><ellipse class="gr" cx="430" cy="60" rx="64" ry="36"/><ellipse class="gr" cx="430" cy="60" rx="92" ry="52"/>
<text class="s m" x="430" y="64" text-anchor="middle">low</text>
<path class="la" d="M70.0,230.0 L90.0,150.0 L150.0,170.0 L190.0,100.0 L250.0,130.0 L290.0,80.0"/>
<circle class="fa" cx="90" cy="150" r="4"/>
<circle class="fa" cx="150" cy="170" r="4"/>
<circle class="fa" cx="190" cy="100" r="4"/>
<circle class="fa" cx="250" cy="130" r="4"/>
<circle class="fa" cx="290" cy="80" r="4"/>
<text class="s ac" x="282" y="72" text-anchor="end">fast after k</text>
<text class="s ac" x="40" y="44">fast weights: k = 5 steps</text>
<path class="ln dash" d="M180,155 L290,80"/>
<path class="lo" d="M70,230 L176.6,157.3" marker-end="url(#b0807e)"/>
<circle class="fo" cx="70" cy="230" r="5"/><circle class="fo" cx="180" cy="155" r="5"/>
<text class="s ok" x="70" y="252" text-anchor="middle">slow (start)</text>
<text class="s ok" x="192" y="176">new slow</text>
<text class="mono" x="20" y="282">slow = slow + α × (fast − slow)</text>
<text class="s m" x="20" y="302">here α = 0.5; then fast restarts from slow</text>
</svg>
<figcaption>The fast weights wander for k steps; the slow weights then take one calm step part of the way toward them.</figcaption>
</figure>

This reduces variance in optimization trajectory and can stabilize training when Adam alone oscillates. Overhead is negligible. Catch: gains are inconsistent. Sometimes it helps, sometimes not, hard to predict. It never became common, but idea is elegant. **When you'll need it:** unstable training after you already tuned learning rate and weight decay. Low-risk experiment.

### LAMB & LARS

When batch size reaches 32K, 64K, or more—the scale from hundreds of GPUs—standard optimizers break down. Different layers have very different gradient magnitudes. Learning rate that fits first convolutional layer can explode final classifier head, or reverse.

**LARS** (Layer-wise Adaptive Rate Scaling, You et al. 2017) solves this by computing per-layer learning rate from ratio of layer weight norm to gradient norm. **LAMB** (Layer-wise Adaptive Moments for Batch training, You et al. 2020) extends idea to Adam-style optimizers. LARS trained ResNet-50 on ImageNet in under 30 minutes. LAMB trained BERT in 76 minutes. These engineering wins matter mostly at scales most people never touch, but they explain impossibly fast training times in papers. **When you'll need it:** distributed training across 64+ GPUs with very large batch sizes. Otherwise, Adam with good schedule is enough.

### Sharpness-Aware Minimization (SAM)

SAM (Foret et al., 2021) attacks generalization differently. Instead of asking "find weights where loss is low," it asks "find weights where loss is low *and neighborhood is also low*." It explicitly seeks flat regions of loss landscape with perturbation step: compute gradient, step in direction of steepest *ascent* to find worst-case neighbor, then compute gradient there and update in direction of steepest descent.

Two forward-backward passes per step. Main cost of SAM. Generalization gains are consistent and real (0.5–1.5% on standard benchmarks), so Kaggle uses it heavily when accuracy matters more than training cost. For production models with hundreds of hyperparameter runs, 2× cost hurts badly. Variants like ASAM and LookSAM reduce overhead, but core trade-off stays. **When you'll need it:** competitions, final production training where every fraction of a percent matters, or research focused on generalization.

## Large-Scale Training Frameworks

### DeepSpeed

Microsoft's DeepSpeed exists because 175-billion-parameter model needs roughly 700 GB of fp32 memory for parameters alone, and ~2.8 TB with Adam optimizer states. No single GPU has that memory. DeepSpeed's ZeRO (Zero Redundancy Optimizer) solves this by sharding. Split memory footprint across many GPUs.

<figure class="dg">
<svg viewBox="0 0 480 238" role="img" aria-label="A bar of four 700 GB blocks for a 175B model in FP32: params, grads, Adam momentum and Adam variance, about 2.8 TB in total. Split by ZeRO-3 across 64 GPUs, each GPU holds about 44 GB."><title>A bar of four 700 GB blocks for a 175B model in FP32: params, grads, Adam momentum and Adam variance, about 2.8 TB in total. Split by ZeRO-3 across 64 GPUs, each GPU holds about 44 GB.</title><desc>Params are only a quarter of the state; sharding all of it across 64 GPUs brings each share down to about 44 GB.</desc>
<defs><marker id="b0807f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">175B model, FP32, with Adam</text>
<rect class="bxa" x="20" y="34" width="110" height="40" rx="0"/>
<text class="s" x="75" y="59" text-anchor="middle">params</text>
<text class="s m" x="75" y="92" text-anchor="middle">700 GB</text>
<rect class="bx" x="130" y="34" width="110" height="40" rx="0"/>
<text class="s" x="185" y="59" text-anchor="middle">grads</text>
<text class="s m" x="185" y="92" text-anchor="middle">700 GB</text>
<rect class="bxw" x="240" y="34" width="110" height="40" rx="0"/>
<text class="s" x="295" y="59" text-anchor="middle">momentum</text>
<text class="s m" x="295" y="92" text-anchor="middle">700 GB</text>
<rect class="bxw" x="350" y="34" width="110" height="40" rx="0"/>
<text class="s" x="405" y="59" text-anchor="middle">variance</text>
<text class="s m" x="405" y="92" text-anchor="middle">700 GB</text>
<path class="ln" d="M20,102 v6 H460 v-6"/>
<text class="wa" x="240" y="128" text-anchor="middle">≈ 2.8 TB of model state</text>
<path class="la" d="M240,136 V160" marker-end="url(#b0807f)"/>
<rect class="bxo" x="20.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="26.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="33.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="40.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="47.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="54.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="61.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="68.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="75.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="81.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="88.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="95.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="102.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="109.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="116.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="123.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="130.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="136.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="143.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="150.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="157.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="164.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="171.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="178.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="185.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="191.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="198.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="205.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="212.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="219.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="226.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="233.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="240.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="246.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="253.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="260.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="267.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="274.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="281.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="288.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="295.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="301.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="308.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="315.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="322.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="329.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="336.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="343.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="350.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="356.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="363.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="370.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="377.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="384.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="391.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="398.12" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="405.00" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="411.88" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="418.75" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="425.62" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="432.50" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="439.38" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="446.25" y="164" width="5" height="24" rx="1"/>
<rect class="bxo" x="453.12" y="164" width="5" height="24" rx="1"/>
<text class="s ok" x="240" y="208" text-anchor="middle">ZeRO-3 on 64 GPUs: 2.8 TB / 64 ≈ 44 GB each</text>
<text class="s m" x="240" y="228" text-anchor="middle">(model state only; activations come on top)</text>
</svg>
<figcaption>Params are only a quarter of the state; sharding all of it across 64 GPUs brings each share down to about 44 GB.</figcaption>
</figure>

ZeRO has three stages, each more aggressive. **Stage 1** shards optimizer states: Adam momenta, variance terms, other state 2–3× model size. Each GPU keeps only its slice. **Stage 2** adds gradient sharding. **Stage 3** also shards model parameters. At Stage 3, no GPU holds full model. Parameters are gathered just in time for computation, used, then released. This is how 100B+ parameter models train on "commodity" hardware—still 8–64 expensive GPUs, not thousands.

Trade-off is communication. Higher stages mean more data movement between GPUs. Stage 1 adds little communication overhead. Stage 3 needs significant bandwidth. PyTorch also has FSDP (Fully Sharded Data Parallel), native alternative similar to ZeRO Stage 3. **When you'll need it:** models that do not fit on single GPU even with mixed precision and gradient checkpointing.

### Megatron-LM

NVIDIA's Megatron-LM tackles complementary problem. DeepSpeed focuses on *memory* efficiency. Megatron focuses on *compute* efficiency across many GPUs. It provides three parallelism types: **tensor parallelism** (split individual matrix multiplications across GPUs), **pipeline parallelism** (split model into sequential stages across GPUs), and **sequence parallelism** (split sequence dimension in attention computations).

In practice, large runs often combine both. Megatron-LM handles parallelism strategy. DeepSpeed handles memory optimization. If paper says "we trained a 530B parameter model," both names are probably in methods section. **When you'll need it:** training at 10B+ parameter scale with multi-node GPU clusters. For smaller work, PyTorch's DDP or FSDP is enough.

## Experiment Tracking

### Weights & Biases (W&B)

Every ML engineer reaches same point: 47 training runs, slightly different hyperparameters, no idea which one produced promising loss curve three days ago. That is moment experiment tracking becomes necessary.

W&B is de facto standard. Two lines—`wandb.init(project="my-project")` and `wandb.log({"loss": loss, "lr": lr})`—and you get real-time loss curves, system GPU/CPU monitoring, hyperparameter logging, and artifact versioning. Dashboard lets you overlay runs, compare hyperparameters against metrics, and run automated sweeps. Free for personal use. Ubiquitous in research papers.

Alternatives exist. **MLflow** is fully open-source and gives complete data sovereignty, so many enterprises use it for production model governance because data stays on your infrastructure. **TensorBoard** is lightweight and fine for quick local experiments. **Neptune** and **Comet** sit between those options. Common company pattern: W&B for R&D speed, MLflow for production registry and compliance. **When you'll need it:** first serious training run. Start logging early. Saves time recreating forgotten experiments.

## Interview Corner

Senior interviewers probe whether you used these techniques or only memorized definitions. Internalize few points:

EMA and SWA are *not* same. EMA updates every step with exponential decay, so recent weights matter more. SWA averages last N checkpoints uniformly, so all saved checkpoints have equal weight. Mix them up, signal shallow understanding.

Knowledge distillation's temperature parameter is key. At T=1, standard softmax. Higher T softens distribution and amplifies "dark knowledge"—secondary class probabilities encoding inter-class similarities. If asked "why not train student directly on same data?" answer: soft targets from teacher carry more information than hard labels.

Gradient checkpointing reduces memory to O(√L), not O(1). It does not eliminate activation storage. It trades full O(L) storage for O(√L) by recomputing segments. If asked about cost, say roughly one extra forward pass through each segment, not double total compute.

If DeepSpeed ZeRO comes up, know stages. Stage 1 shards optimizer states. Stage 2 adds gradient sharding. Stage 3 shards everything, including parameters. Also know PyTorch's FSDP is native equivalent of ZeRO Stage 3. Comparison comes up often.

### When You'll Need These

None of these are day-one essentials. Main chapter sections cover what you need to train deep networks competently. Return here when basics stop being enough. Model too large for memory? Gradient checkpointing and DeepSpeed. Need last percent of accuracy? SWA, EMA, or SAM. Deploy giant on phone? Knowledge distillation. Training too slow? `torch.compile`. Lost experiments? W&B. Need becomes obvious.

## Recall
1. How is EMA different from SWA?
2. What is "dark knowledge", and how does temperature help a student model?
3. Why must you call `update_bn` after SWA?
4. With gradient checkpointing, how does memory scale, and what is the cost?
5. When do LAMB and LARS matter?

<details><summary>Answers</summary>

1. EMA is online: it updates a shadow copy every step and old weights decay exponentially. SWA is offline: it averages the last N saved checkpoints uniformly.
2. The teacher's secondary class probabilities encode relationships between classes. A higher temperature softens the distribution so these minor probabilities become louder for the student.
3. The running BatchNorm stats match the original weights, not the averaged ones; without recomputing them, accuracy drops.
4. Memory drops from O(L) to O(√L) with checkpoints every √L layers; the cost is about one extra forward pass per segment (roughly 20–30% more training time).
5. In distributed training with very large batches (32K and more, 64+ GPUs), where different layers need different effective learning rates.

</details>

## Related on BackpropBytes
- [143 — Prereq: 03 Math › Optimization, Probability & Statistics](../topics/143-prereq-optimization-probability-statistics.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)
