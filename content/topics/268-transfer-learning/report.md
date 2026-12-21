# 268 — Transfer learning

**Part:** 07 Computer Vision > Training With Limited Data — Augmentation & Transfer > Transfer learning
**Status:** done
**Started:** 2026-12-22
**Method:** primary papers → notes → report

## What we are looking at

**Transfer learning** improves a target learner by using knowledge from a different but related source domain or task. The target usually has few labels; the source usually has many. Zhuang et al. define it as "improving the performance of target learners on target domains by transferring the knowledge contained in different but related source domains", which reduces "the dependence on a large number of target domain data" (https://arxiv.org/abs/1911.02685). In vision this is the default workflow: pretrain on ImageNet (1.28M images, 1,000 classes), then adapt to wildlife photos, X-rays, or defect detection.

The vocabulary:

- **Domain** = inputs and their distribution: `D = {X, P(X)}`.
- **Task** = the prediction problem: labels and the function to learn, `T = {Y, P(Y|X)}`.
- **Source** = what you learn from; **target** = what you deploy on.
- **Homogeneous transfer** = same feature and label spaces; **heterogeneous** = different. Most vision transfer is homogeneous (images in, labels out) even when the pixels look nothing alike.
- **Inductive** = source and target tasks differ; **transductive** = tasks same, domains differ (the classic domain-adaptation case).

A related taxonomy groups methods by *what* is transferred: instances (reweight source examples), features (share or align representations), models (share parameters or priors), and relations (structure across tasks). Zhuang et al. review over forty approaches in these terms.

Three neighbours of transfer learning are worth keeping apart:

| Name | Source labels | Target labels | Goal |
|---|---|---|---|
| Transfer learning / fine-tuning | many | few | adapt to a new task |
| Domain adaptation | many | none or few | same task, shifted input distribution |
| Self-supervised pretraining | none | none | learn features without labels |

## The single core idea

A deep network is a hierarchy of features at increasing abstraction. The bottom of the hierarchy encodes structure that many tasks share (edges, blobs, textures); the top encodes the particular classes of the source task. Transfer learning therefore reduces to one question: **which parts of the hierarchy do I reuse, and how much freedom do I give the rest?** The answer scales with two quantities: how much target data you have, and how far the target is from the source. Everything else in this topic is a procedure for answering that question without being fooled by a bad validation curve.

## The borrowed kitchen

The analogy the long read uses is worth keeping because it maps to every decision:

| Kitchen | Neural network |
|---|---|
| Fully equipped professional kitchen | Pretrained weights |
| Stove, knives, fridge | Early layers: edges, textures, shape |
| Spice rack and plating style | Late layers: source-task classes |
| Your menu | Target task |
| Recalibrating one burner | Fine-tuning the last block |
| Rearranging the whole kitchen | Full fine-tuning |
| Kitchen built for a pizza shop, you cook sushi | Negative transfer |

The analogy also contains the warning. Inherited equipment is not neutral: a pizza oven takes half the room, and a spice rack full of oregano does not help raw fish. Pretrained knowledge can *cost* you when it does not fit.

## Why borrowing features works

### The layer-by-layer evidence

Yosinski, Clune, Bengio and Lipson trained an 8-layer CNN on ImageNet, then split it: layers 1..n ("base") were copied to a new network and the remaining layers were retrained on a second task ("target"). They compared `A→A` (same task), `A→B` (different task), and random features. The abstract states the two failures they found: "(1) the specialization of higher layer neurons to their original task at the expense of performance on the target task, which was expected, and (2) optimization difficulties related to splitting networks between co-adapted neurons, which was not expected." They also "document that the transferability of features decreases as the distance between the base task and target task increases, but that transferring features even from distant tasks can be better than using random features" (https://arxiv.org/abs/1411.1792).

Two details are easy to miss:

- The split itself hurts. Base and target layers were co-adapted during training; cutting the network at layer n leaves the target side optimizing against features that no longer receive the gradients they were tuned for. This is an optimization problem, not a feature-quality problem.
- The boost **lingers** after fine-tuning. Initializing with transferred features gave a generalization benefit that survived fine-tuning to the target dataset. That is the strongest practical argument for pretraining even when the domain is not a perfect match.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Sketch of transferability against layer depth. Within the same task, accuracy stays high across layers. Between distant tasks it rises in the early layers, then falls in the later layers. Random features stay flat and low.">
<text class="h" x="20" y="22">Sketch: transferability by layer</text>
<path class="ln" d="M70,230 H450"/>
<path class="ln" d="M70,230 V50"/>
<text class="s m" x="450" y="250" text-anchor="end">layer index (1 → deep)</text>
<text class="s m" x="20" y="60">target</text>
<text class="s m" x="20" y="76">accuracy</text>
<text class="s m" x="62" y="234" text-anchor="end">0.4</text>
<text class="s m" x="62" y="185" text-anchor="end">0.6</text>
<text class="s m" x="62" y="135" text-anchor="end">0.8</text>
<text class="s m" x="62" y="86" text-anchor="end">1.0</text>
<path class="gr" d="M70,135 H450"/>
<path class="gr" d="M70,86 H450"/>
<path class="lo" d="M96,160 L143,134 L190,116 L237,103 L284,92 L331,84 L378,79 L425,76"/>
<path class="lw" d="M96,160 L143,137 L190,121 L237,113 L284,113 L331,119 L378,129 L425,140"/>
<path class="ln dash" d="M96,188 H425"/>
<text class="s ok" x="330" y="72">within-task</text>
<text class="s wa" x="330" y="145">between-task</text>
<text class="s m" x="330" y="175">random features</text>
<circle class="fo" cx="96" cy="160" r="3"/>
<circle class="fw" cx="96" cy="160" r="3"/>
</svg>
<figcaption>Sketch of Yosinski et al. (2014), not exact numbers: early layers transfer nearly as well between tasks as within one; the gap opens in later layers, where source-specific features take over.</figcaption>
</figure>

### Off-the-shelf features are strong

Razavian et al. (2014) took an OverFeat network trained on ILSVRC13, extracted 4096-dimensional features, and trained a linear SVM on top. They report "consistent superior results compared to the highly tuned state-of-the-art systems in all the visual classification tasks on various datasets" across object classification, scene recognition, fine-grained recognition, attribute detection and retrieval (https://arxiv.org/abs/1403.6382). This is the empirical origin of the "just use pretrained features" reflex: a linear classifier on the right representation beat task-specific pipelines.

### More ImageNet accuracy is not always more transfer

Kornblith, Shlens and Le compared 16 classification networks on 12 datasets. With fixed features and with fine-tuning, ImageNet accuracy correlated strongly with transfer accuracy: `r = 0.99` and `r = 0.96` respectively (https://arxiv.org/abs/1805.08974). But they add a warning that matters in practice: "many common forms of regularization slightly improve ImageNet accuracy but yield penultimate layer features that are much worse for transfer learning". And on two small fine-grained datasets, "pretraining on ImageNet provides minimal benefits". So architecture quality transfers, but the *objective* used to get there can bake in a representation that is less reusable.

### Pretraining is not a free lunch

He, Girshick and Dollár trained object detection and instance segmentation models from random initialization on COCO. Their result: "The results are no worse than their ImageNet pre-training counterparts even when using the hyper-parameters of the baseline system (Mask R-CNN) that were optimized for fine-tuning pre-trained models", with the exception that random models need more iterations to converge. It held with only 10% of the training data, for deeper and wider models, and across metrics. Their conclusion is precise: "ImageNet pre-training speeds up convergence early in training, but does not necessarily provide regularization or improve final target task accuracy" (https://arxiv.org/abs/1811.08883).

Put these together and you get a sober rule: pretraining is a **head start**, not a guarantee. It buys the most when target data is scarce and the source features overlap the target; it buys the least when the target has enough data to learn its own features and the source is far away.

## The Decision Framework

The two axes are **how much labeled target data** and **how far the target is from the source**. The second axis is the one people underestimate: judge distance by whether the learned features apply, not by whether the images look different to a human.

| Target data | Domain | Strategy | Learning rate |
|---|---|---|---|
| small (under 1K) | close (natural photos) | feature extraction, train head only | 1e-3 head |
| small | distant (X-ray, satellite) | feature extraction + heavy augmentation; prefer a domain-specific backbone | 1e-3 head |
| medium (1K–10K) | close | gradual unfreezing, last 1–2 blocks | 1e-4 backbone, 1e-3 head |
| medium | distant | gradual unfreezing + discriminative rates | 1e-5 to 1e-3 layered |
| large (over 10K) | close | full fine-tuning, low flat rate | 1e-4 |
| large | distant | full fine-tuning or train from scratch; measure both | 1e-4 fine-tune; SGD 1e-2 / Adam 1e-3 scratch |

<figure class="dg">
<svg viewBox="0 0 520 340" role="img" aria-label="A three by two grid of strategies by target data and domain distance. Small and close: freeze and train head at 1e-3. Medium and close: unfreeze last blocks at 1e-4 and 1e-3. Large and close: full fine-tune at 1e-4. Small and distant: head plus heavy augmentation at 1e-3. Medium and distant: gradual unfreezing with layered learning rates. Large and distant: fine-tune versus scratch, measure both.">
<text class="s m" x="325" y="18" text-anchor="middle">labeled target data →</text>
<text class="s h" x="207" y="40" text-anchor="middle">small (&lt;1k)</text>
<text class="s h" x="325" y="40" text-anchor="middle">medium (1–10k)</text>
<text class="s h" x="443" y="40" text-anchor="middle">large (&gt;10k)</text>
<text class="s" x="20" y="86">close</text>
<text class="s m" x="20" y="103">natural photos</text>
<text class="s" x="20" y="210">distant</text>
<text class="s m" x="20" y="227">X-ray, satellite</text>
<rect class="bxo" x="150" y="58" width="114" height="72" rx="4"/>
<text class="s" x="207" y="80" text-anchor="middle">freeze</text>
<text class="s" x="207" y="98" text-anchor="middle">train head</text>
<text class="mono s" x="207" y="116" text-anchor="middle">1e-3</text>
<rect class="bxa" x="268" y="58" width="114" height="72" rx="4"/>
<text class="s" x="325" y="80" text-anchor="middle">unfreeze</text>
<text class="s" x="325" y="98" text-anchor="middle">last blocks</text>
<text class="mono s" x="325" y="116" text-anchor="middle">1e-4 / 1e-3</text>
<rect class="bxw" x="386" y="58" width="114" height="72" rx="4"/>
<text class="s" x="443" y="80" text-anchor="middle">full</text>
<text class="s" x="443" y="98" text-anchor="middle">fine-tune</text>
<text class="mono s" x="443" y="116" text-anchor="middle">1e-4</text>
<rect class="bxo" x="150" y="182" width="114" height="72" rx="4"/>
<text class="s" x="207" y="204" text-anchor="middle">head +</text>
<text class="s" x="207" y="222" text-anchor="middle">heavy aug</text>
<text class="mono s" x="207" y="240" text-anchor="middle">1e-3</text>
<rect class="bxa" x="268" y="182" width="114" height="72" rx="4"/>
<text class="s" x="325" y="204" text-anchor="middle">gradual</text>
<text class="s" x="325" y="222" text-anchor="middle">unfreeze</text>
<text class="mono s" x="325" y="240" text-anchor="middle">layered lr</text>
<rect class="bxw" x="386" y="182" width="114" height="72" rx="4"/>
<text class="s" x="443" y="204" text-anchor="middle">fine-tune</text>
<text class="s" x="443" y="222" text-anchor="middle">vs scratch</text>
<text class="mono s" x="443" y="240" text-anchor="middle">measure</text>
<rect class="bxo" x="20" y="286" width="16" height="16" rx="2"/>
<text class="s m" x="44" y="299">freeze most</text>
<rect class="bxa" x="170" y="286" width="16" height="16" rx="2"/>
<text class="s m" x="194" y="299">partial</text>
<rect class="bxw" x="300" y="286" width="16" height="16" rx="2"/>
<text class="s m" x="324" y="299">update all / compare</text>
<text class="s m" x="20" y="330">Distant domain: a domain-specific backbone usually beats ImageNet.</text>
</svg>
<figcaption>Color shows how much of the network you update: frozen most, partial, or all (with a scratch baseline).</figcaption>
</figure>

Practical refinements:

- **Count labels per class, not just total.** Five classes with 800 images is 160 per class; 100 classes with 800 images is 8 per class, which changes the answer.
- **Run three baselines**: scratch, linear probe, fine-tune. Pick on a validation split that matches deployment, not on training loss.
- **Match the input pipeline** to the pretraining recipe before blaming the model.
- **Consider inference cost.** A ViT-L that is 2% better but 20× slower may lose to a distilled student (see the distillation note below).

## Feature Extraction: walking into the kitchen and cooking

Procedure:

1. Load the pretrained model and its exact preprocessing.
2. Delete the classification head, keep the global-pooled feature vector (2048 for ResNet-50, 1280 for EfficientNet-B0, 768 for ViT-B/16).
3. Freeze every remaining parameter (`requires_grad = False`).
4. Attach a new head sized to your classes and train it.

```python
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
for p in model.parameters():
    p.requires_grad = False
model.fc = nn.Linear(2048, 5)   # 2048*5 + 5 = 10,245 trainable weights
```

ResNet-50 has 25,557,032 parameters, so the new head is 10,245 / 25,557,032 ≈ **0.04%**. Training takes minutes, not days. If you do not use augmentation, you can even run the backbone once, cache an `N × 2048` feature matrix, and train the head as a plain tabular model.

Why it works: the frozen backbone already computes textures, corners, fur and eye shapes. The head only has to learn "given this combination of 2048 numbers, which of my 5 species?" That is a much easier question than learning convolution kernels from 800 images.

Why it stops: the representation is fixed. If the pretrained features do not separate your classes, no head can invent the missing feature. You can add capacity (MLP + dropout), but you cannot change *what* is measured. That ceiling is why fine-tuning exists.

Two practical notes:

- **Head names vary by architecture**: `model.fc` (ResNet), `model.classifier` (VGG, DenseNet, EfficientNet), `model.heads.head` (ViT). Print the model before swapping.
- **Frozen weights are not frozen buffers.** If you call `model.train()`, BatchNorm layers keep updating their running mean and variance even with `requires_grad=False`. See the silent failures below.

## Fine-Tuning: recalibrating the kitchen

Fine-tuning unfreezes some or all of the backbone so the features themselves can move. It removes the ceiling and adds a new failure mode: you can destroy the pretrained representation faster than the small dataset can rebuild it.

The minimum recipe:

```python
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(2048, 5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)  # 100x below a scratch LR
```

The learning rate is the important line. Pretrained weights already sit in a good region; a scratch-scale rate (1e-2 for SGD, 1e-3 for Adam) knocks them out of it. Then the model must relearn edges from 800 images, which it cannot do, so it memorizes instead. Train loss goes to zero and validation goes nowhere.

Variants, from safest to most aggressive:

1. **Head only** (feature extraction).
2. **Last block + head**, head at a higher rate.
3. **Gradual unfreezing** (next section), several blocks over several phases.
4. **Full fine-tuning** at a low flat rate, with early stopping.
5. **Full fine-tuning with a fresh head trained first** (LP-FT, below).

Evidence on when fine-tuning actually helps: Kumar et al. compared full fine-tuning with linear probing across 10 distribution-shift datasets. Fine-tuning was "on average 2% higher accuracy ID but 7% lower accuracy OOD than linear probing" (https://arxiv.org/abs/2202.10054). Their explanation is that fine-tuning changes the lower layers while the head is still random, distorting the very features that made the pretrained model good. Their fix is the two-step **LP-FT**: train the linear probe to convergence first, then fine-tune everything. LP-FT "outperforms both fine-tuning and linear probing … (1% better ID, 10% better OOD than full fine-tuning)".

That result is the modern justification for the old gradual-unfreezing intuition: *do not let a random head send gradients into the backbone.*

## Gradual Unfreezing: the ULMFiT breakthrough

Howard and Ruder's ULMFiT (2018) brought a disciplined fine-tuning recipe to NLP, and the recipe transferred back to vision. The setting: pretrain a language model on a general corpus, fine-tune the language model on your target corpus, then fine-tune a classifier. Three techniques:

1. **Gradual unfreezing.** Start with the classifier head only, then unfreeze the last block, then the next, working backward toward the input. Each phase trains to convergence before the next.
2. **Discriminative fine-tuning.** Each layer group gets its own learning rate, smaller as you go deeper toward the input, because early layers hold the most general features.
3. **Slanted triangular learning rates.** A short warmup that raises the rate quickly, then a long linear decay.

The abstract reports the payoff: "reducing the error by 18-24% on the majority of datasets" across six text classification tasks, and "with only 100 labeled examples, it matches the performance of training from scratch on 100x more data" (https://arxiv.org/abs/1801.06146).

Why the order matters:

- A random head produces gradients that are close to noise. Backpropagating them into the backbone corrupts pretrained features.
- Once the head is trained, its gradients carry a coherent signal: "make these features more useful for *my* task."
- Unfreezing one block at a time keeps the stable representation below each new block frozen while the block above adapts. The whole network never chases a moving target at once.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A staircase over training time. Only the head trains first at 1e-3, then layer4 is added at 1e-4, then layer3 at 1e-5, then early layers at 1e-6. Each step adds one block and lowers the learning rate.">
<text class="h" x="20" y="24">Gradual unfreezing</text>
<path class="gr dash" d="M60,212 H450"/>
<path class="gr dash" d="M60,169 H450"/>
<path class="gr dash" d="M60,126 H450"/>
<path class="gr dash" d="M60,83 H450"/>
<path class="ln" d="M60,230 H460"/>
<path class="ln" d="M60,230 V50"/>
<text class="s m" x="52" y="216" text-anchor="end">head</text>
<text class="s m" x="52" y="173" text-anchor="end">+layer4</text>
<text class="s m" x="52" y="130" text-anchor="end">+layer3</text>
<text class="s m" x="52" y="87" text-anchor="end">+early</text>
<path class="la" d="M60,212 H150 V169 H250 V126 H360 V83 H450"/>
<text class="mono s ac" x="105" y="200" text-anchor="middle">1e-3</text>
<text class="mono s ac" x="200" y="157" text-anchor="middle">1e-4</text>
<text class="mono s ac" x="305" y="114" text-anchor="middle">1e-5</text>
<text class="mono s ac" x="405" y="71" text-anchor="middle">1e-6</text>
<text class="s m" x="105" y="250" text-anchor="middle">phase 1</text>
<text class="s m" x="200" y="250" text-anchor="middle">phase 2</text>
<text class="s m" x="305" y="250" text-anchor="middle">phase 3</text>
<text class="s m" x="405" y="250" text-anchor="middle">phase 4</text>
<text class="s m" x="460" y="250" text-anchor="end">time →</text>
<text class="s m" x="20" y="273">each phase: train to plateau, then unfreeze one more block</text>
</svg>
<figcaption>The learning rate shrinks as unfreezing moves toward the input, so general features move least.</figcaption>
</figure>

Two honest caveats:

- The exact decay ratio is a hyperparameter. The "10× per block" pattern is a teaching convention; ULMFiT's own ratios, and what modern ViT recipes use, differ. Treat it as a range to tune, not a law.
- Modern optimizers and schedules absorb part of the benefit. AdamW with cosine decay plus layer-wise decay is the common descendant of this recipe.

## The Silent Failures

These bugs do not crash. Training loss falls. The model is just quietly worse.

### BatchNorm keeps learning behind your back

BatchNorm normalizes each layer's input and, during training, updates running estimates of mean and variance. At inference it uses those running estimates instead of the batch's (https://arxiv.org/abs/1502.03167). A pretrained model's running statistics summarize the pretraining data. Fine-tune on 800 images with batches of 32 in `model.train()` mode, and each step drags them toward noisy estimates from 32 images. The representations shift under the model, validation accuracy drops, and the training curve looks healthy.

`requires_grad=False` does **not** protect the buffers: they update in train mode regardless of gradients. The fix is to override BatchNorm modules back to eval after `model.train()`:

```python
def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

model.train(); freeze_bn(model)
```

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Two rows. The correct row: ImageNet statistics go into running mean and variance, used in eval mode, giving stable features. The bug row: 800 images are split into batches of 32, mean and variance are recomputed every step in train mode, the running statistics are overwritten, and validation accuracy drops.">
<defs><marker id="p268rm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s ok" x="20" y="24">correct: eval mode</text>
<rect class="bxo" x="20" y="36" width="120" height="40" rx="4"/>
<text class="s" x="80" y="61" text-anchor="middle">pretrained stats</text>
<path class="ln" d="M140,56 H166" marker-end="url(#p268rm)"/>
<rect class="bx" x="168" y="36" width="120" height="40" rx="4"/>
<text class="s" x="228" y="61" text-anchor="middle">running μ, σ²</text>
<path class="ln" d="M288,56 H314" marker-end="url(#p268rm)"/>
<rect class="bxo" x="316" y="36" width="140" height="40" rx="4"/>
<text class="s" x="386" y="61" text-anchor="middle">stable features</text>
<text class="s wa" x="20" y="120">the bug: train mode</text>
<rect class="bxw" x="20" y="132" width="100" height="40" rx="4"/>
<text class="s" x="70" y="157" text-anchor="middle">800 images</text>
<path class="ln" d="M120,152 H136" marker-end="url(#p268rm)"/>
<rect class="bxw" x="138" y="132" width="100" height="40" rx="4"/>
<text class="s" x="188" y="157" text-anchor="middle">batch of 32</text>
<path class="ln" d="M238,152 H254" marker-end="url(#p268rm)"/>
<rect class="bxw" x="256" y="132" width="100" height="40" rx="4"/>
<text class="s" x="306" y="157" text-anchor="middle">μ, σ² each step</text>
<path class="ln" d="M356,152 H372" marker-end="url(#p268rm)"/>
<rect class="bxw" x="374" y="132" width="86" height="40" rx="4"/>
<text class="s" x="417" y="151" text-anchor="middle">updates</text>
<text class="s" x="417" y="166" text-anchor="middle">the stats</text>
<text class="s wa" x="20" y="210">result: features shift, validation drops, train loss still falls</text>
<text class="s m" x="20" y="236">fix: after model.train(), put every BatchNorm module back in eval mode</text>
</svg>
<figcaption>Frozen weights do not stop BatchNorm's buffers from updating; small target batches replace good statistics with noisy ones.</figcaption>
</figure>

Nuance: if the target dataset is large, batches are large, and the domain is close, letting BatchNorm adapt can *help*. Decide with a validation split, not by dogma. Vision transformers use LayerNorm and do not have this issue; CNNs do.

### Wrong preprocessing

A checkpoint is weights *plus* an input pipeline: channel order, resize and crop, interpolation, and per-channel mean and standard deviation. ImageNet models expect `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. Feed BGR instead of RGB, or skip normalization, and every activation lands in the wrong range. The network still runs; accuracy just drops. Use `weights.transforms()` (torchvision) or `timm.data.resolve_model_data_config` so the pipeline comes from the checkpoint, not from memory.

### Catastrophic forgetting

Fine-tuning too hard erases the representation you wanted to reuse. This is the deep-learning version of a phenomenon documented long before deep nets: sequential training on a new task overwrites earlier knowledge (McCloskey and Cohen, 1989; Goodfellow et al., 2013, https://arxiv.org/abs/1312.6211). Signs: training loss falls fast, validation loss stalls or climbs, and early stopping fires after 3 epochs instead of 15. Antidotes, in order: halve the learning rate; freeze more layers; add weight decay, dropout in the head, and stronger augmentation.

### The train/eval switch

Validating without `model.eval()` leaves dropout active and BatchNorm using batch statistics, so validation numbers are noisy and do not reflect inference. Wrap evaluation in `model.eval()` and `torch.no_grad()`. This one is boring and extremely common.

### Leakage and label mismatch

Scraped datasets often contain near-duplicates across train and validation, which inflates the score; augmentation applied to the validation set does the same. And the class index order used at training time must match the order used at inference. None of these throw an error.

## Negative Transfer: when the borrowed kitchen hurts

**Negative transfer** is when source knowledge makes target performance worse than learning without it. It is defined in the classical surveys (Pan and Yang, 2010, https://doi.org/10.1109/TKDE.2009.191) and appears throughout the modern one (Zhuang et al., 2020).

Causes:

- **Large domain shift.** ImageNet features encode natural-photo statistics; X-rays, spectrograms, microscopy and satellite imagery do not share them. Early edge filters still help, but mid-level "fur" and "wheel" detectors can be actively misleading.
- **Task shift.** Source classes are coarse and object-centric; target is fine-grained or structural (lesions, defects, text layout).
- **Small target data with a large source model.** The model has enough capacity to overfit the tiny target while forgetting the source.
- **Label or class-prior mismatch.** Source and target have different class frequencies.
- **Input mismatch.** Different channels, resolution, or value range.

Signs:

- Fine-tuning does *worse* than the scratch baseline at the same budget.
- Accuracy flatlines at a mediocre value and will not move.
- Validation loss rises while training loss falls (the forgetting signature).
- The pretrained features cluster by source classes, not target classes (check with a quick linear probe or UMAP).

<figure class="dg">
<svg viewBox="0 0 500 280" role="img" aria-label="Two sketches of accuracy against target data. In a similar domain the pretrained curve stays above the scratch curve and the gap shrinks. In a distant domain the pretrained curve starts below scratch, crosses it later, and the region before the crossing is labelled negative transfer.">
<text class="h" x="30" y="24">similar domain</text>
<text class="h" x="265" y="24">distant domain</text>
<path class="ln" d="M60,220 H230"/>
<path class="ln" d="M60,220 V60"/>
<text class="s m" x="230" y="240" text-anchor="end">data →</text>
<text class="s m" x="52" y="70" text-anchor="end">acc</text>
<path class="lo" d="M60,175 L100,150 L140,130 L180,115 L220,105"/>
<path class="ln dash" d="M60,200 L100,185 L140,165 L180,145 L220,120"/>
<text class="s ok" x="150" y="100">pretrained</text>
<text class="s m" x="150" y="155">scratch</text>
<path class="ln" d="M295,220 H465"/>
<path class="ln" d="M295,220 V60"/>
<text class="s m" x="465" y="240" text-anchor="end">data →</text>
<text class="s m" x="287" y="70" text-anchor="end">acc</text>
<path class="lo" d="M295,210 L335,185 L375,160 L415,135 L455,115"/>
<path class="ln dash" d="M295,205 L335,190 L375,170 L415,150 L455,125"/>
<rect class="bxw dash" x="295" y="164" width="72" height="56" rx="4"/>
<text class="s wa" x="331" y="158" text-anchor="middle">negative</text>
<text class="s wa" x="331" y="144" text-anchor="middle">transfer</text>
<text class="s ok" x="390" y="128">pretrained</text>
<text class="s m" x="390" y="178">scratch</text>
</svg>
<figcaption>Sketch: in a similar domain pretrained features help everywhere; in a distant domain they can hurt until the target has enough data to overcome the source prior.</figcaption>
</figure>

Remedies:

| Situation | What to do |
|---|---|
| Moderate domain shift (photos → satellite) | Keep early layers, re-initialize deeper layers, then fine-tune |
| Large domain shift (photos → medical scans) | Use a domain-specific pretrained model (e.g. RadImageNet, CheXpert-trained backbones) |
| Large target dataset + different domain | Train from scratch, or fine-tune only if it beats scratch on validation |
| Small target dataset + different domain | Self-supervised pretraining on unlabeled target data, then fine-tune |
| Unclear | Compare pretrained and scratch at the same budget and stop as soon as pretrained loses |

Partial transfer is often the sweet spot: keep the universal bottom, throw away the source-specific top.

```python
model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
for name, module in model.named_children():
    if name in ("layer3", "layer4", "fc"):
        for p in module.parameters():
            if p.dim() > 1:
                nn.init.kaiming_normal_(p)
            else:
                nn.init.zeros_(p)
model.fc = nn.Linear(2048, 5)
```

## The modern tail

The same idea now has several descendants:

- **Domain adaptation.** Align source and target representations so a model trained on one works on the other. DANN adds a domain classifier and a gradient-reversal layer, so the feature extractor is pushed to be discriminative for the task but *not* for the domain (Ganin and Lempitsky, 2015, https://arxiv.org/abs/1409.7495). Simpler in practice: pseudo-labeling confident target predictions, or augmentation that mimics the target.
- **Knowledge distillation.** Train a small student on the soft outputs of a large teacher. Hinton, Vinyals and Dean showed that the teacher's distribution over classes carries "dark knowledge" (cat is more like dog than car), and that a temperature above 1 exposes it (https://arxiv.org/abs/1503.02531). The student keeps most of the teacher's accuracy at a fraction of the latency.
- **Prompting and zero-shot transfer.** CLIP learned from 400 million image-text pairs and matched the original ResNet-50 on ImageNet zero-shot, with no ImageNet labels at all (https://arxiv.org/abs/2103.00020). Transfer became "describe the task" rather than "retrain the head".
- **Parameter-efficient fine-tuning.** LoRA freezes the pretrained weight `W` and learns a low-rank update `ΔW = BA`, with `B` of shape `d×r` and `A` of shape `r×d`. For GPT-3 175B it reduced trainable parameters by 10,000× and GPU memory by 3×, with no added inference latency (https://arxiv.org/abs/2106.09685).

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="LoRA: the large weight matrix W stays frozen; a thin matrix B of shape d by r and a flat matrix A of shape r by d multiply to the update delta W. The result is W plus B times A.">
<text class="h" x="20" y="22">LoRA: a low-rank side path</text>
<rect class="bx dash" x="30" y="50" width="110" height="110"/>
<text class="l" x="85" y="110" text-anchor="middle">W</text>
<text class="s m" x="85" y="180" text-anchor="middle">frozen d×d</text>
<text class="l" x="160" y="110" text-anchor="middle">+</text>
<rect class="bxa" x="182" y="50" width="16" height="110"/>
<text class="s" x="190" y="180" text-anchor="middle">B d×r</text>
<text class="l" x="218" y="110" text-anchor="middle">×</text>
<rect class="bxa" x="234" y="96" width="110" height="16"/>
<text class="s" x="289" y="132" text-anchor="middle">A r×d</text>
<text class="l" x="362" y="110" text-anchor="middle">=</text>
<rect class="bxo" x="382" y="80" width="72" height="50" rx="4"/>
<text class="mono s" x="418" y="110" text-anchor="middle">W + BA</text>
<text class="mono s" x="20" y="208">output = Wx + BAx</text>
<text class="s ok" x="250" y="208">r is small (often 4–8): train under 1% of the weights</text>
</svg>
<figcaption>LoRA keeps the big matrix frozen and learns two thin matrices whose product is the update.</figcaption>
</figure>

## The one-paragraph version

Transfer learning works because the lower layers of a deep network learn general visual structure and the upper layers learn the source task. Reuse the bottom, adapt the top, and scale the amount of adaptation with target data and domain distance. Start with a linear probe; unfreeze in stages if it saturates; keep learning rates low and BatchNorm honest; and always compare against a scratch baseline, because pretraining is a head start, not a guarantee.

## Sources

- Zhuang et al., *A Comprehensive Survey on Transfer Learning*: https://arxiv.org/abs/1911.02685
- Yosinski et al., *How transferable are features in deep neural networks?*: https://arxiv.org/abs/1411.1792
- Razavian et al., *CNN Features off-the-shelf*: https://arxiv.org/abs/1403.6382
- Kornblith et al., *Do Better ImageNet Models Transfer Better?*: https://arxiv.org/abs/1805.08974
- He et al., *Rethinking ImageNet Pre-training*: https://arxiv.org/abs/1811.08883
- Howard and Ruder, *Universal Language Model Fine-tuning (ULMFiT)*: https://arxiv.org/abs/1801.06146
- Ioffe and Szegedy, *Batch Normalization*: https://arxiv.org/abs/1502.03167
- Kumar et al., *Fine-Tuning can Distort Pretrained Features*: https://arxiv.org/abs/2202.10054
- Hinton et al., *Distilling the Knowledge in a Neural Network*: https://arxiv.org/abs/1503.02531
- Ganin and Lempitsky, *Unsupervised Domain Adaptation by Backpropagation*: https://arxiv.org/abs/1409.7495
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*: https://arxiv.org/abs/2106.09685
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*: https://arxiv.org/abs/2103.00020
- Pan and Yang, *A Survey on Transfer Learning*: https://doi.org/10.1109/TKDE.2009.191
- Goodfellow et al., *An Empirical Investigation of Catastrophic Forgetting*: https://arxiv.org/abs/1312.6211

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [Transfer Learning (long read)](../notes/transfer-learning.html)
- [Image Augmentation (long read)](../notes/image-augmentation.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
