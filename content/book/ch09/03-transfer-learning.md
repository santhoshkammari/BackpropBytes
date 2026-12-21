# Transfer Learning

*Feature reuse · Fine-tuning · Domain adaptation · From ImageNet to foundation models*

## Idea
A model trained on millions of images already knows edges, textures and shapes. Reuse that knowledge and train only what your task needs, so a small dataset can still give a strong model.

## Picture
```mermaid
flowchart TD
    accTitle: Transfer Learning
    accDescr: Flowchart: Pretrained backbone ImageNet ResNet-50; How much data? How close is the domain?; Feature extraction freeze backbone, new head; Gradual unfreezing discriminative ...
  A["Pretrained backbone<br/>ImageNet ResNet-50"] --> B{"How much data?<br/>How close is the domain?"}
  B -->|"small, similar"| C["Feature extraction<br/>freeze backbone, new head"]
  B -->|"medium"| D["Gradual unfreezing<br/>discriminative learning rates"]
  B -->|"large"| E["Full fine-tuning<br/>low learning rate"]
  B -->|"very different domain"| F["Partial transfer, domain model,<br/>or train from scratch"]
  C --> G["Avoid silent failures<br/>freeze BatchNorm, right normalization"]
  D --> G
  E --> G
  G --> H["Deploy: distill big teacher<br/>into small student"]
```

**TL;DR:** Transfer learning makes modern deep learning practical. Model trained on millions of images already knows edges, textures, and shapes; you reuse that knowledge and adapt only parts your task needs. Feature extraction (frozen backbone) can build strong classifier from 200 images. Gradual unfreezing with discriminative learning rates — from NLP's ULMFiT — helps production teams gain last few percent. Foundation model era changed transfer learning from "retrain last layer" to "write good prompt." This section traces whole arc.

Transfer learning sounds fake: take someone else's model, add new layer, train fifteen minutes, beat anything you could build from scratch with month of GPU time. But real. Understanding *why* changes how you approach every vision project.

Transfer learning takes model trained on one task and repurposes it for different but related task. Idea predates deep learning, but exploded in 2012 when researchers saw CNNs trained on ImageNet learned features useful for almost *any* vision task. By 2018, same insight hit NLP with ULMFiT and BERT. Foundation model era makes transfer learning so common that most practitioners never train from random initialization.

## The Borrowed Kitchen

Imagine opening restaurant. You have brilliant menu, but start from nothing. Option A: build kitchen from scratch — buy land, pour concrete, install plumbing, electrical wiring, gas lines, buy every appliance. Option B: take over existing, fully equipped professional kitchen. Stove works. Fridge cold. Knives sharp. You walk in and cook *your* food.

That is transfer learning. "Existing kitchen" is neural network someone else spent weeks — and thousands of GPU hours — training on massive dataset. Stove and knives are learned features: edge detectors, texture recognizers, shape analyzers. Your "menu" is specific task you care about: classifying skin lesions, counting cars in satellite photos, sorting defective parts on factory line.

We keep coming back to kitchen analogy because it maps to every decision: which appliances stay untouched, which need recalibration, when to rip something out, and when existing kitchen differs so much from your needs that building from scratch works better.

Start with concrete scenario. You work at small wildlife conservation group. You have 800 labeled photos of 5 animal species — trail cameras, varying light, angles, weather. Job: build classifier that identifies animal in photo. From scratch, 800 images across 5 classes is hopeless. CNN must learn edges, textures, fur, and ear shapes — 160 images per class is nowhere near enough. But model already learned those things. That model is ImageNet.

## Why Borrowing Features Works

In 2014, Jason Yosinski and colleagues ran simple experiment. They took deep CNN, split it at different layers, and measured how well features from one task transferred to another. Paper — "How transferable are features in deep neural networks?" — changed how field works.

They found this: first few layers of CNN trained on natural images learn almost identical features, no matter what network classifies. Layer 1 learns edges. Layer 2 learns corners and simple textures. Layer 3 learns repeating patterns and more complex textures. These features are *universal*. They transfer almost perfectly between tasks.

Kitchen analogy again. Stove is stove. It does not care whether you make Italian or Japanese food. Fundamental cooking tools — heat, cutting surfaces, refrigeration — are domain-independent. First CNN layers work same way. Edge is edge whether it belongs to dog's ear or tumor boundary.

Go deeper into network, features get more specific. Mid-layers learn things like "fur texture" or "wheel shape" — still useful across related tasks, but more tied to original training. Final layers are highly task-specific: "golden retriever," "sports car," "mushroom." Those are spice rack and plating style from original restaurant — useful for same cuisine, misleading otherwise.

Yosinski's key result: transferring first three layers caused almost no performance loss, even between very different tasks. Damage started in later layers, and even there fine-tuning recovered most of gap. Hierarchy matters: universal at bottom, specific at top. This is fundamental property of how neural networks decompose visual information.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A stack of CNN layers from layer 1 edges at the bottom to final class layers at the top; the first three layers are general and transfer with almost no loss, later layers are task specific."><title>A stack of CNN layers from layer 1 edges at the bottom to final class layers at the top; the first three layers are general and transfer with almost no loss, later layers are task specific.</title><desc>Low layers learn general parts like edges and transfer almost free; high layers learn the old task and transfer worst.</desc>
<defs><marker id="b0903am" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxw" x="120" y="20" width="270" height="32" rx="4"/>
<text class="s" x="255" y="41" text-anchor="middle">final: golden retriever, car</text>
<rect class="bx" x="120" y="62" width="270" height="32" rx="4"/>
<text class="s" x="255" y="83" text-anchor="middle">mid: fur, wheel shape</text>
<rect class="bxo" x="120" y="104" width="270" height="32" rx="4"/>
<text class="s" x="255" y="125" text-anchor="middle">layer 3: patterns, textures</text>
<rect class="bxo" x="120" y="146" width="270" height="32" rx="4"/>
<text class="s" x="255" y="167" text-anchor="middle">layer 2: corners, simple textures</text>
<rect class="bxo" x="120" y="188" width="270" height="32" rx="4"/>
<text class="s" x="255" y="209" text-anchor="middle">layer 1: edges</text>
<text class="s m" x="20" y="238">image in</text>
<path class="ln" d="M60,226 V30" marker-end="url(#b0903am)"/>
<text class="s m" x="20" y="140">data</text>
<path class="lo" d="M398,104 h8 V226 h-8"/>
<text class="s ok" x="412" y="160">copy</text>
<text class="s ok" x="412" y="176">almost</text>
<text class="s ok" x="412" y="192">free</text>
<text class="s wa" x="412" y="48">task</text>
<text class="s wa" x="412" y="64">specific</text>
</svg>
<figcaption>Low layers learn general parts like edges and transfer almost free; high layers learn the old task and transfer worst.</figcaption>
</figure>

Deeper reason exists. Training from random initialization drops model at random point on loss landscape — like landing in unknown terrain and searching for lowest valley. Pretraining moves you to much better neighborhood. Terrain is smoother, valleys are wider — better generalization — and downhill path to your task is shorter. Fine-tuning converges faster and often reaches better solution than training from scratch. You start hike from good campsite, not random GPS coordinate.

<figure class="dg">
<svg viewBox="0 0 480 222" role="img" aria-label="Sketch of a loss curve over weights: a random start sits high on rough ground far from a valley, while a pretrained start sits close to a wide low valley."><title>Sketch of a loss curve over weights: a random start sits high on rough ground far from a valley, while a pretrained start sits close to a wide low valley.</title><desc>Sketch: pretraining puts the start near a wide, low valley, so fine-tuning only needs a short walk downhill.</desc>
<defs><marker id="b0903bm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0903bom" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">loss</text>
<path class="ln" d="M40,30 V190 H460" marker-end="url(#b0903bm)"/>
<text class="s m" x="460" y="208" text-anchor="end">weights</text>
<path class="ln" d="M44,80 C70,40 90,150 115,90 C135,45 150,120 175,70 C200,30 215,110 245,120 C290,180 380,180 420,130 C435,110 445,70 456,60"/>
<circle class="fw" cx="160" cy="96" r="6"/>
<text class="s wa" x="160" y="58" text-anchor="middle">random start</text>
<circle class="fo" cx="275" cy="150" r="6"/>
<text class="s ok" x="275" y="120" text-anchor="middle">pretrained start</text>
<path class="lo" d="M285,158 Q305,170 322,166" marker-end="url(#b0903bom)"/>
<text class="s m" x="330" y="212" text-anchor="middle">wide valley</text>
</svg>
<figcaption>Sketch: pretraining puts the start near a wide, low valley, so fine-tuning only needs a short walk downhill.</figcaption>
</figure>

#### The real surprise

When I first saw Yosinski results, early-layer transfer made sense. Surprise was *how little* fine-tuning deeper specialized layers needed to recover performance. Pretrained features give such strong initialization that few gentle epochs can reshape them for completely new task. That makes transfer learning practical.

## Feature Extraction: Walking Into the Kitchen and Cooking

Most straightforward transfer learning form. Take pretrained model, throw away classification head — final layer that outputs ImageNet's 1,000 classes — freeze every other weight, train brand-new head for your task. Pretrained backbone becomes fixed feature extractor — machine that turns images into rich, meaningful vectors.

Back to wildlife scenario. Load ResNet-50 pretrained on ImageNet. Model has 25.5 million parameters: convolutional backbone (edge detectors → texture recognizers → object part detectors) plus fully connected layer mapping 2048-dimensional feature vectors to 1,000 ImageNet classes. We do not need 1,000 classes. We need 5.

```python
import torch
import torch.nn as nn
import torchvision.models as models

model = models.resnet50(weights='IMAGENET1K_V2')

# Freeze the entire backbone — no gradients, no weight updates
for param in model.parameters():
    param.requires_grad = False

# Swap out the head: 2048 features → 5 wildlife species
model.fc = nn.Linear(2048, 5)
# New layer's parameters have requires_grad=True by default

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Training {trainable:,} of {total:,} parameters ({100*trainable/total:.2f}%)")
# Training 10,245 of 23,518,277 parameters (0.04%)
```

We train 0.04% of network. Ten thousand parameters out of 23.5 million. Everything else stays exactly as ImageNet left it. Training takes minutes on single GPU, not days. And it works. With 800 images, this approach often hits 85-90% accuracy on natural-image tasks — impossible if trained from scratch.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="ResNet-50 feature extraction: the frozen backbone of stem and layers 1 to 4 turns an image into a 2048 vector; the old 1000-class head is dropped and a new 2048 to 5 head with 10,245 weights is trained."><title>ResNet-50 feature extraction: the frozen backbone of stem and layers 1 to 4 turns an image into a 2048 vector; the old 1000-class head is dropped and a new 2048 to 5 head with 10,245 weights is trained.</title><desc>Only the new 2048→5 head learns (10,245 weights); the whole backbone stays as ImageNet left it.</desc>
<defs><marker id="b0903cm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0903cwm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="b0903com" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx dash" x="20" y="30" width="300" height="70" rx="6"/>
<text class="s m" x="30" y="22">backbone: frozen</text>
<rect class="bx" x="28" y="46" width="52" height="38" rx="4"/>
<text class="s" x="54" y="70" text-anchor="middle">stem</text>
<rect class="bx" x="86" y="46" width="52" height="38" rx="4"/>
<text class="s" x="112" y="70" text-anchor="middle">layer1</text>
<rect class="bx" x="144" y="46" width="52" height="38" rx="4"/>
<text class="s" x="170" y="70" text-anchor="middle">layer2</text>
<rect class="bx" x="202" y="46" width="52" height="38" rx="4"/>
<text class="s" x="228" y="70" text-anchor="middle">layer3</text>
<rect class="bx" x="260" y="46" width="52" height="38" rx="4"/>
<text class="s" x="286" y="70" text-anchor="middle">layer4</text>
<path class="ln" d="M324,65 H350" marker-end="url(#b0903cm)"/>
<rect class="bxa" x="352" y="46" width="108" height="38" rx="4"/>
<text class="s" x="406" y="70" text-anchor="middle">2048 vector</text>
<path class="lw dash" d="M406,84 V128" marker-end="url(#b0903cwm)"/>
<rect class="bxw dash" x="300" y="130" width="160" height="34" rx="4"/>
<text class="s" x="380" y="152" text-anchor="middle">old fc 2048→1000</text>
<path class="lo" d="M380,84 L200,128" marker-end="url(#b0903com)"/>
<rect class="bxo" x="110" y="130" width="180" height="34" rx="4"/>
<text class="s" x="200" y="152" text-anchor="middle">new fc 2048→5</text>
<text class="mono s ok" x="20" y="190">trained: 2048 × 5 + 5 = 10,245 weights</text>
<text class="s ok" x="20" y="210">≈ 0.04% of the model</text>
<text class="s wa" x="20" y="230">dropped: the 1,000 ImageNet classes</text>
</svg>
<figcaption>Only the new 2048→5 head learns (10,245 weights); the whole backbone stays as ImageNet left it.</figcaption>
</figure>

Why? Model does not need to learn textures, edges, corners, fur patterns, or eye shapes. Frozen backbone already knows them. Only thing we learn is: "Given these 2,048 features from backbone, which of my 5 species matches this combination?" Much easier question. 800 images is enough.

Kitchen analogy: walk into fully equipped kitchen and only choose plating. Do not touch stove settings. Do not rearrange knives. Use everything as-is. Focus on recipe.

Sometimes single linear layer is not expressive enough. If classes are subtle — like five nearly identical subspecies — you may need head with more capacity:

```python
model.fc = nn.Sequential(
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 5)
)
```

But feature extraction has limit. It treats backbone as black box. If pretrained features fit your task, you win. If not — different domain, or subtle class differences ImageNet features miss — you are stuck. You cannot improve feature extractor. You can only build more creative head on fixed features. Ceiling is real. You will hit it.

#### Head naming varies

Pretrained architectures name classification head differently. ResNet uses `model.fc`. VGG and DenseNet use `model.classifier`. EfficientNet uses `model.classifier` — Sequential, so replace `model.classifier[1]`. Always inspect with `print(model)` before swapping. Guessing breaks things silently.

## Fine-Tuning: Recalibrating the Kitchen

Feature extraction hits ceiling because backbone stays frozen. Fine-tuning removes ceiling by unfreezing some or all backbone weights so they can adapt to your task. More powerful. More dangerous. You can improve features or destroy pretrained knowledge. Technique decides outcome.

Simplest version is full fine-tuning: unfreeze everything, train end-to-end. Kitchen analogy: rearrange whole kitchen, recalibrate every burner, resharpen every knife. Maximum flexibility. But clumsy changes break things that already worked.

```python
model = models.resnet50(weights='IMAGENET1K_V2')
model.fc = nn.Linear(2048, 5)

# Everything is trainable — but use a MUCH lower learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```

Learning rate — 1e-4 instead of typical 1e-2 for training from scratch — is most critical detail. Pretrained weights already sit in good region of loss landscape. Large learning rate is like yanking stove out of gas line instead of gently adjusting flame. You destroy learned features, then model must relearn edges and textures from tiny dataset. It cannot. It overfits catastrophically.

Full fine-tuning works well when dataset is large — 10,000+ images — and you have compute for multiple epochs. With 800 wildlife photos, it is risky. Model has enough capacity to memorize all 800 images while forgetting generalizable ImageNet features. Need more surgical approach.

## Gradual Unfreezing: The ULMFiT Breakthrough

Story gets interesting here. It starts in NLP, not computer vision. In 2018, Jeremy Howard and Sebastian Ruder published ULMFiT — Universal Language Model Fine-tuning — and introduced techniques that changed transfer learning across deep learning. Core insight: do not unfreeze everything at once. Unfreeze in stages.

Idea is elegant. Train head first. Once head learns decent mapping from features to classes, unfreeze backbone's last block. Train few more epochs. Then unfreeze block before that. Keep going backward from output toward input, one block at time.

```python
import torch.optim as optim

model = models.resnet50(weights='IMAGENET1K_V2')
model.fc = nn.Linear(2048, 5)

# Phase 1: Head only (2-3 epochs)
for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = optim.Adam(model.fc.parameters(), lr=1e-3)
# train for a few epochs...

# Phase 2: Unfreeze the last residual block
for param in model.layer4.parameters():
    param.requires_grad = True

optimizer = optim.Adam([
    {'params': model.fc.parameters(),     'lr': 1e-3},
    {'params': model.layer4.parameters(), 'lr': 1e-4},
], lr=1e-4)
# train for a few more epochs...

# Phase 3: Unfreeze the block before that
for param in model.layer3.parameters():
    param.requires_grad = True

optimizer = optim.Adam([
    {'params': model.fc.parameters(),     'lr': 1e-3},
    {'params': model.layer3.parameters(), 'lr': 1e-5},
    {'params': model.layer4.parameters(), 'lr': 1e-4},
], lr=1e-5)
# train for a few more epochs...
```

Two things make this work. First, when you unfreeze deeper layers, head already produces meaningful gradients. If you unfreeze everything at start, gradients flowing through backbone optimize random head — noise that corrupts pretrained weights. Training head first makes backward signal coherent: "make these features more useful for *my* task." Second, notice learning rates. Head gets 1e-3. Layer4 gets 1e-4. Layer3 gets 1e-5. This is ULMFiT's second contribution: **discriminative learning rates**. Each layer group learns at different speed. Earlier layers — most universal features — get smallest rate, so edge detectors and texture recognizers barely move. Later layers — more task-specific features — get larger rates so they can adapt hard.

<figure class="dg">
<svg viewBox="0 0 480 228" role="img" aria-label="Grid of training phases: phase 1 trains only the head at 1e-3; phase 2 adds layer4 at 1e-4; phase 3 adds layer3 at 1e-5; earlier layers stay frozen."><title>Grid of training phases: phase 1 trains only the head at 1e-3; phase 2 adds layer4 at 1e-4; phase 3 adds layer3 at 1e-5; earlier layers stay frozen.</title><desc>Unfreeze from the head backward, one block per phase; each deeper group gets a 10× smaller learning rate.</desc>
<text class="h" x="200" y="22" text-anchor="middle">phase 1</text>
<text class="h" x="310" y="22" text-anchor="middle">phase 2</text>
<text class="h" x="420" y="22" text-anchor="middle">phase 3</text>
<text class="s" x="20" y="55">fc (head)</text>
<rect class="bxo" x="150" y="34" width="100" height="32" rx="4"/>
<text class="mono s" x="200" y="55" text-anchor="middle">1e-3</text>
<rect class="bxo" x="260" y="34" width="100" height="32" rx="4"/>
<text class="mono s" x="310" y="55" text-anchor="middle">1e-3</text>
<rect class="bxo" x="370" y="34" width="100" height="32" rx="4"/>
<text class="mono s" x="420" y="55" text-anchor="middle">1e-3</text>
<text class="s" x="20" y="95">layer4</text>
<rect class="bx dash" x="150" y="74" width="100" height="32" rx="4"/>
<text class="s m" x="200" y="95" text-anchor="middle">frozen</text>
<rect class="bxa" x="260" y="74" width="100" height="32" rx="4"/>
<text class="mono s" x="310" y="95" text-anchor="middle">1e-4</text>
<rect class="bxa" x="370" y="74" width="100" height="32" rx="4"/>
<text class="mono s" x="420" y="95" text-anchor="middle">1e-4</text>
<text class="s" x="20" y="135">layer3</text>
<rect class="bx dash" x="150" y="114" width="100" height="32" rx="4"/>
<text class="s m" x="200" y="135" text-anchor="middle">frozen</text>
<rect class="bx dash" x="260" y="114" width="100" height="32" rx="4"/>
<text class="s m" x="310" y="135" text-anchor="middle">frozen</text>
<rect class="bxa" x="370" y="114" width="100" height="32" rx="4"/>
<text class="mono s" x="420" y="135" text-anchor="middle">1e-5</text>
<text class="s" x="20" y="175">layer1-2, stem</text>
<rect class="bx dash" x="150" y="154" width="100" height="32" rx="4"/>
<text class="s m" x="200" y="175" text-anchor="middle">frozen</text>
<rect class="bx dash" x="260" y="154" width="100" height="32" rx="4"/>
<text class="s m" x="310" y="175" text-anchor="middle">frozen</text>
<rect class="bx dash" x="370" y="154" width="100" height="32" rx="4"/>
<text class="s m" x="420" y="175" text-anchor="middle">frozen</text>
<text class="s ac" x="20" y="216">each row down: learning rate ÷ 10</text>
</svg>
<figcaption>Unfreeze from the head backward, one block per phase; each deeper group gets a 10× smaller learning rate.</figcaption>
</figure>

Kitchen again. Gradual unfreezing means first week only changing menu and plating — head. Second week, adjusting oven temperature and seasoning levels — last block. Third week, maybe rearranging prep station — next block. Do not touch gas lines or plumbing; they work for any cuisine. Each change stays grounded in stability below it.

Remember exponential decay pattern across learning rates: each layer group's rate is usually 10× smaller than layer above. Head at 1e-3, last block at 1e-4, next block at 1e-5, and so on. This pattern — gradual unfreezing plus discriminative rates — can improve accuracy by 2-5% over flat learning rate. Standard approach in serious fine-tuning projects.

#### ULMFiT's third trick

Howard and Ruder also introduced **slanted triangular learning rates**: brief warmup that raises learning rate fast, then long linear decay. Goal: move quickly into right loss-landscape region, then refine carefully into good minimum. Modern cosine annealing schedules do similar job and are more common in vision fine-tuning today.

## The Silent Failures

These still trip people up. Difference between fine-tuning tutorial and pipeline that works in production.

### Forgetting to Freeze BatchNorm

This catches almost everyone once. BatchNorm layers keep running statistics — mean and variance — computed during ImageNet pretraining on 1.2 million images. Switch to training mode and fine-tune on 800 wildlife photos, BatchNorm recomputes those statistics from mini-batches. Mini-batch of 32 out of 800 gives noisy estimates. Statistics turn to garbage, internal representations shift, validation accuracy drops 5-15% for no obvious reason.

<figure class="dg">
<svg viewBox="0 0 480 226" role="img" aria-label="Sketch of the BatchNorm mean used over training steps: the stored ImageNet running mean is a flat line, while the mean from each batch of 32 out of 800 images jumps up and down."><title>Sketch of the BatchNorm mean used over training steps: the stored ImageNet running mean is a flat line, while the mean from each batch of 32 out of 800 images jumps up and down.</title><desc>Sketch: in train mode BatchNorm swaps the steady ImageNet statistics for noisy ones from each batch of 32.</desc>
<defs><marker id="b0903em" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s m" x="20" y="22">BN mean used</text>
<path class="ln" d="M40,30 V170 H460" marker-end="url(#b0903em)"/>
<text class="s m" x="460" y="188" text-anchor="end">training steps</text>
<path class="lo" d="M42,100 H456"/>
<text class="s ok" x="460" y="22" text-anchor="end">flat: ImageNet stats (eval)</text>
<path class="lw" d="M44,100 L48,54 L65,65 L82,116 L99,58 L116,147 L133,76 L150,146 L167,137 L184,74 L201,55 L218,112 L235,78 L252,69 L269,71 L286,136 L303,137 L320,120 L337,118 L354,80 L371,125 L388,139 L405,138 L422,148 L439,146"/>
<text class="s wa" x="20" y="206">train mode: stats from 32 of 800 images</text>
<text class="s wa" x="20" y="222">val accuracy can drop 5–15%</text>
</svg>
<figcaption>Sketch: in train mode BatchNorm swaps the steady ImageNet statistics for noisy ones from each batch of 32.</figcaption>
</figure>

```python
def freeze_batchnorm(model):
    """Keep BN layers in eval mode during fine-tuning.
    Call AFTER model.train() in your training loop."""
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.eval()

# In the training loop:
model.train()
freeze_batchnorm(model)  # override BN back to eval
for images, labels in dataloader:
    ...
```

Training loss looks fine. That makes this insidious. You think training works — loss drops, gradients flow — but corrupted statistics silently poison inference. Teams spend days debugging this before finding culprit.

### Wrong Preprocessing

Pretrained models expect inputs normalized with exact statistics used during pretraining. For ImageNet models, that means specific per-channel means and standard deviations. Feed differently normalized images and features become meaningless — every neuron activation lands in wrong range.

```python
from torchvision import transforms

# The canonical ImageNet normalization
imagenet_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])
```

These numbers — 0.485, 0.456, 0.406 for mean — are channel-wise averages of ImageNet training set. They are baked into pretrained weights. Different normalization is like recalibrating oven thermostat then following recipe written for old calibration. Temperature says 350°F, but actual temperature is 500°F. Everything burns.

### Catastrophic Forgetting

Fine-tuning too aggressively destroys features you want to reuse. Model memorizes training data while losing rich, generalizable representations learned from millions of images. Signs: training loss drops fast, but validation loss stalls or climbs. Early stopping triggers after 3 epochs instead of 15.

Antidotes are same techniques we discussed — lower learning rates, gradual unfreezing, discriminative rates — plus stronger weight decay, dropout in head, and aggressive data augmentation. If you see forgetting, first try halving learning rate. If that fails, freeze more layers.

## Negative Transfer: When the Borrowed Kitchen Hurts

Transfer learning is not magic. Sometimes pretrained features hurt task. This is called **negative transfer**. More common than typical tutorial admits.

Imagine opening sushi restaurant and inheriting kitchen built for pizza shop. Pizza oven takes half room. Cutting boards fit circular dough, not fish. Spice rack is full of oregano and basil — useless for your needs. Inherited knowledge is not neutral. It gets in way.

In neural-network terms, this happens when source domain — ImageNet natural photos — is structurally different from target domain. Medical X-rays. Satellite imagery. Spectrograms. Microscopy images. These do not look like dogs and cars. Layer 1 edge detectors still help — X-rays still have edges — but mid-level features like fur textures and car wheel shapes are useless or misleading. Model has strong priors about what meaningful pattern looks like. Those priors are wrong for your domain.

Telltale signs: fine-tuning performs worse than training from scratch with same architecture. Model hits mediocre accuracy and flatlines, as if pretrained features create ceiling it cannot break. Validation loss climbs while training loss still drops.

| **Situation** | **What to do** |
|---|---|
| Moderate domain shift (natural photos → satellite) | Keep early layers, reinitialize deeper layers from scratch |
| Large domain shift (photos → medical scans) | Use a domain-specific pretrained model (e.g., models pretrained on CheXpert or RadImageNet) |
| Large dataset + very different domain | Train from scratch — you have enough data and the pretrained features are in the way |
| Small dataset + very different domain | Self-supervised pretraining on your unlabeled data, then fine-tune |

Partial transfer — keep early layers, reinitialize deeper ones — works surprisingly well for moderate domain shift. Edge detectors really are universal. Problem almost always sits in mid-to-late layers, where features become too specific to natural photographs.

```python
# Partial transfer: keep early features, reinitialize deeper layers
model = models.resnet50(weights='IMAGENET1K_V2')

for name, module in model.named_children():
    if name in ('layer3', 'layer4', 'fc'):
        for param in module.parameters():
            if param.dim() > 1:
                nn.init.kaiming_normal_(param)
            else:
                nn.init.zeros_(param)

model.fc = nn.Linear(2048, 5)
```

<figure class="dg">
<svg viewBox="0 0 480 196" role="img" aria-label="ResNet-50 stages left to right: stem, layer1 and layer2 keep ImageNet weights; layer3 and layer4 are re-initialized; fc is a new 2048 to 5 head."><title>ResNet-50 stages left to right: stem, layer1 and layer2 keep ImageNet weights; layer3 and layer4 are re-initialized; fc is a new 2048 to 5 head.</title><desc>For a moderate domain shift, keep the early stages and re-train the deeper ones from scratch.</desc>
<defs><marker id="b0903fm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxo" x="20" y="40" width="64" height="38" rx="4"/>
<text class="s" x="52" y="64" text-anchor="middle">stem</text>
<path class="ln" d="M84,59 H94" marker-end="url(#b0903fm)"/>
<rect class="bxo" x="96" y="40" width="64" height="38" rx="4"/>
<text class="s" x="128" y="64" text-anchor="middle">layer1</text>
<path class="ln" d="M160,59 H170" marker-end="url(#b0903fm)"/>
<rect class="bxo" x="172" y="40" width="64" height="38" rx="4"/>
<text class="s" x="204" y="64" text-anchor="middle">layer2</text>
<path class="ln" d="M236,59 H246" marker-end="url(#b0903fm)"/>
<rect class="bxw" x="248" y="40" width="64" height="38" rx="4"/>
<text class="s" x="280" y="64" text-anchor="middle">layer3</text>
<path class="ln" d="M312,59 H322" marker-end="url(#b0903fm)"/>
<rect class="bxw" x="324" y="40" width="64" height="38" rx="4"/>
<text class="s" x="356" y="64" text-anchor="middle">layer4</text>
<path class="ln" d="M388,59 H398" marker-end="url(#b0903fm)"/>
<rect class="bxw" x="400" y="40" width="64" height="38" rx="4"/>
<text class="s" x="432" y="64" text-anchor="middle">fc</text>
<text class="s m" x="20" y="26">image →</text>
<path class="lo" d="M22,88 v8 H234 v-8"/>
<text class="s ok" x="128" y="114" text-anchor="middle">keep ImageNet</text>
<text class="s m" x="128" y="130" text-anchor="middle">edges, textures</text>
<path class="lw" d="M250,88 v8 H458 v-8"/>
<text class="s wa" x="354" y="114" text-anchor="middle">re-init (kaiming)</text>
<text class="s m" x="354" y="130" text-anchor="middle">fc: new 2048→5</text>
<text class="s m" x="20" y="170">deep features are too photo-specific</text>
<text class="s m" x="20" y="188">for X-rays, satellite, spectrograms</text>
</svg>
<figcaption>For a moderate domain shift, keep the early stages and re-train the deeper ones from scratch.</figcaption>
</figure>

## Knowledge Distillation: Copying the Chef's Intuition

Knowledge distillation is transfer learning's deployment-focused cousin. Core intuition is beautiful. Geoffrey Hinton introduced it in 2015. Main idea: large model does not output answers like textbook.

When trained ResNet-152 classifies cat image, it does not output [1.0, 0.0, 0.0] for [cat, dog, car]. It outputs something like [0.85, 0.12, 0.03]. That 12% on "dog" is not noise. Model says: "Confident this is cat, but dog is plausible — fur and ear shapes look similar." That 3% on car says: "Almost no chance, but vague circular shape exists." Hinton called these inter-class relationships **"dark knowledge"** — information hidden in hard labels but encoded in soft probability distributions.

Idea: train small, fast **student** model to match big **teacher** model's soft outputs, not hard labels. Student inherits teacher's nuanced view of class similarity, feature importance, and confidence on edge cases.

```python
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels,
                      temperature=4.0, alpha=0.7):
    # Soft targets: match the teacher's softened distribution
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction='batchmean'
    ) * (temperature ** 2)

    # Hard targets: standard cross-entropy with true labels
    hard_loss = F.cross_entropy(student_logits, labels)

    return alpha * soft_loss + (1 - alpha) * hard_loss
```

`temperature` parameter controls how soft distributions become. At temperature=1 — normal softmax — teacher's cat output might be [0.98, 0.01, 0.01]. Nearly all dark knowledge gets crushed into dominant class. At temperature=4, same logits might become [0.60, 0.22, 0.18]. Now inter-class relationships are visible. Student can learn: "cats and dogs are more similar to each other than either is to car."

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Bar chart of teacher outputs for cat, dog and car: at temperature 1 they are 0.98, 0.01, 0.01; at temperature 4 they are 0.60, 0.22, 0.18."><title>Bar chart of teacher outputs for cat, dog and car: at temperature 1 they are 0.98, 0.01, 0.01; at temperature 4 they are 0.60, 0.22, 0.18.</title><desc>A higher temperature softens the teacher output, so the student can see that dog is closer to cat than car is.</desc>
<text class="h" x="120" y="22" text-anchor="middle">T = 1</text>
<text class="h" x="350" y="22" text-anchor="middle">T = 4</text>
<rect class="bxw" x="36" y="52.4" width="40" height="117.6"/>
<text class="mono s" x="56" y="46.4" text-anchor="middle">0.98</text>
<text class="s" x="56" y="186" text-anchor="middle">cat</text>
<rect class="bxw" x="92" y="168.5" width="40" height="1.5"/>
<text class="mono s" x="112" y="162.5" text-anchor="middle">0.01</text>
<text class="s" x="112" y="186" text-anchor="middle">dog</text>
<rect class="bxw" x="148" y="168.5" width="40" height="1.5"/>
<text class="mono s" x="168" y="162.5" text-anchor="middle">0.01</text>
<text class="s" x="168" y="186" text-anchor="middle">car</text>
<rect class="bxo" x="266" y="98" width="40" height="72"/>
<text class="mono s" x="286" y="92" text-anchor="middle">0.60</text>
<text class="s" x="286" y="186" text-anchor="middle">cat</text>
<rect class="bxo" x="322" y="143.6" width="40" height="26.4"/>
<text class="mono s" x="342" y="137.6" text-anchor="middle">0.22</text>
<text class="s" x="342" y="186" text-anchor="middle">dog</text>
<rect class="bxo" x="378" y="148.4" width="40" height="21.6"/>
<text class="mono s" x="398" y="142.4" text-anchor="middle">0.18</text>
<text class="s" x="398" y="186" text-anchor="middle">car</text>
<path class="ln" d="M20,170 H220"/>
<path class="ln" d="M250,170 H460"/>
<text class="mono s" x="20" y="212">loss = 0.7 × soft (T²·KL) + 0.3 × hard (CE)</text>
<text class="s m" x="20" y="236">soft = match teacher at T = 4</text>
</svg>
<figcaption>A higher temperature softens the teacher output, so the student can see that dog is closer to cat than car is.</figcaption>
</figure>

Kitchen analogy: distillation is watching master chef cook for months and writing down not recipes but *intuitions*. Why add lemon at that exact moment? Why reduce heat halfway through? Those judgment calls are dark knowledge — wisdom beyond "follow recipe" — and talented apprentice can absorb them by watching and imitating master's decisions, even without understanding every principle.

Practical value: you have ViT-Large that is 95% accurate but takes 200ms per image. Distill it into MobileNetV3 that is 92% accurate but runs in 5ms. Lose three points. Gain 40× speedup. Usually excellent production trade.

## Domain Adaptation: Bridging the Gap

Domain adaptation fits cases where you have plenty of labeled data from one distribution — source domain — but need model to work on different distribution — target domain — usually with no labels. Classic case: train on 100K studio product photos with perfect lighting and white backgrounds; production users upload blurry phone photos under kitchen fluorescents.

Central insight: learn features that are **good at task** but **cannot tell which domain produced them**. If feature extractor makes studio photos and phone photos look indistinguishable in representation space, those representations generalize across both domains.

Most elegant approach is **adversarial domain adaptation**, introduced by Ganin et al. in 2015 with Domain-Adversarial Neural Network (DANN). They added domain classifier that guesses whether feature came from source or target domain, then trained feature extractor to *fool* classifier with **gradient reversal layer** — module that flips gradient sign during backpropagation. Feature extractor tries to produce good task features *and* bad domain-discriminating features. Result: domain-invariant representations.

In practice, simplest approach that works for most teams is pseudo-label self-training:

```python
# Train on labeled source data, generate confident predictions on target
model.eval()
pseudo_labels, confidences = [], []
with torch.no_grad():
    for images in target_loader:
        probs = torch.softmax(model(images.to(device)), dim=1)
        conf, preds = probs.max(dim=1)
        pseudo_labels.append(preds)
        confidences.append(conf)

pseudo_labels = torch.cat(pseudo_labels)
confidences = torch.cat(confidences)
# Keep only high-confidence predictions as pseudo-labels
mask = confidences > 0.9
print(f"Kept {mask.sum()} of {len(mask)} ({100*mask.float().mean():.1f}%)")
# Retrain on source + high-confidence target data, iterate
```

Other techniques exist — CORAL aligns covariance matrices of source and target features, MMD minimizes distance between their distributions — but in practice, good pretrained model plus data augmentation that mimics target domain — blur, color shifts, lighting changes — gets you 80% of way without special machinery.

Heuristic: if augmentation can plausibly transform source images into something like target domain, start there. If gap is structural — different imaging modality, completely different visual statistics — use real domain adaptation.

## The Paradigm Shift: From Fine-Tuning to Prompting

Everything so far — feature extraction, fine-tuning, gradual unfreezing — belongs to "weight transfer" era of transfer learning. You move model weights to your task and update some of them. This paradigm dominated from 2012 through roughly 2020.

Then foundation models changed game.

In weight transfer era, path was always pretrain → fine-tune → deploy. You needed labeled data for specific task. You needed GPU hours for fine-tuning. You needed different model checkpoints for different tasks. Every new task meant another training run.

Foundation models — GPT-3, CLIP, SAM, and descendants — are so large and trained on such diverse data that they can do new tasks without any weight updates. You describe task in natural language — prompt — or show few examples — in-context learning — and model infers what you want. Transfer learning moved from "retrain some weights" to "write better instruction."

This evolution happened in phases. ULMFiT (2018) showed that pretraining language model on general text then fine-tuning on task data beats training from scratch by large margin. BERT (2018) scaled this with bidirectional transformers. GPT-2 (2019) showed large enough models could do tasks they were never explicitly trained for. GPT-3 (2020) proved few-shot prompting — a handful of examples inside prompt — could match or beat fine-tuned models on many benchmarks.

Then middle ground emerged: **parameter-efficient fine-tuning (PEFT)**. Methods like **LoRA** (Low-Rank Adaptation) insert tiny trainable modules into frozen foundation model. Instead of updating all 7 billion parameters, you train adapter matrices with few million — under 1% of total. LoRA decomposes weight update into two small matrices: instead of modifying large weight matrix W directly, it learns ΔW = BA, where B and A have very low rank — often 4 or 8. Original weights never change.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="LoRA: the large weight matrix W stays frozen; a tall thin matrix B of width r and a flat matrix A of height r, with r often 4 or 8, make the update delta W equals B times A."><title>LoRA: the large weight matrix W stays frozen; a tall thin matrix B of width r and a flat matrix A of height r, with r often 4 or 8, make the update delta W equals B times A.</title><desc>LoRA keeps W frozen and learns two thin matrices whose product BA is the update.</desc>
<rect class="bx dash" x="20" y="40" width="120" height="120"/>
<text class="l" x="80" y="104" text-anchor="middle">W</text>
<text class="s m" x="80" y="180" text-anchor="middle">frozen d×d</text>
<text class="l" x="160" y="106" text-anchor="middle">+</text>
<rect class="bxa" x="186" y="40" width="16" height="120"/>
<text class="s" x="194" y="180" text-anchor="middle">B: d×r</text>
<text class="l" x="222" y="106" text-anchor="middle">×</text>
<rect class="bxa" x="242" y="92" width="120" height="16"/>
<text class="s" x="302" y="130" text-anchor="middle">A: r×d</text>
<text class="l" x="386" y="106" text-anchor="middle">=</text>
<rect class="bxo" x="402" y="80" width="64" height="50" rx="4"/>
<text class="mono s" x="434" y="110" text-anchor="middle">W+BA</text>
<path class="la" d="M186,190 v6 H362 v-6"/>
<text class="s ac" x="274" y="214" text-anchor="middle">ΔW = B·A</text>
<text class="mono s" x="20" y="22">output = W·x + B·A·x</text>
<text class="s ac" x="20" y="240">r is small, often 4 or 8</text>
<text class="s ok" x="20" y="258">trained: &lt; 1% of params; W never changes</text>
</svg>
<figcaption>LoRA keeps W frozen and learns two thin matrices whose product BA is the update.</figcaption>
</figure>

Modern transfer learning toolkit:

| **Era** | **Approach** | **What you update** | **Example** |
|---|---|---|---|
| 2012–2018 | Feature extraction / fine-tuning | Last layer or full model | ImageNet → your task |
| 2018–2020 | Pretrain-then-fine-tune | Full model, lower LR | BERT → sentiment analysis |
| 2020–2022 | Prompt engineering / few-shot | Nothing (model weights frozen) | GPT-3 in-context learning |
| 2022+ | PEFT (LoRA, adapters) | &lt;1% of parameters | LoRA on LLaMA for domain tasks |

Best part: all four approaches coexist today. For small vision project with 800 images, 2012-era techniques — feature extraction and gradual unfreezing — are still best tools. For adapting large language model to new domain, LoRA is standard. For one-off tasks where you do not want training, prompting works. Art is choosing right era's tool.

## The Model Hub Ecosystem

None of this is practical without easy access to pretrained models. Model hub ecosystem made transfer learning almost frictionless — one function call downloads model trained for weeks on cluster-scale hardware.

### timm

`timm` (PyTorch Image Models) is Ross Wightman's library. Workhorse for serious vision work. Over 700 pretrained models. Consistent API. Critically, it handles preprocessing automatically. Each model knows its own input size, normalization stats, and interpolation mode. No need to memorize ImageNet statistics.

```python
import timm
# Create a model with your number of classes — handles the head swap
model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=5)

# Feature extractor mode: num_classes=0 removes the head
features = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)

# Get the correct transforms for this exact model
data_config = timm.data.resolve_model_data_config(model)
val_transform = timm.data.create_transform(**data_config, is_training=False)
train_transform = timm.data.create_transform(**data_config, is_training=True)
```

### torchvision

Fewer models. Rock-solid. Modern weights API is clean:

```python
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

weights = EfficientNet_B0_Weights.IMAGENET1K_V1
model = efficientnet_b0(weights=weights)
preprocess = weights.transforms()  # correct transforms for this checkpoint
model.classifier[1] = nn.Linear(1280, 5)
```

### Hugging Face

Originally NLP-focused, but vision hub grew fast. Best for Vision Transformers, CLIP, and multimodal models:

```python
from transformers import AutoModelForImageClassification, AutoImageProcessor

model = AutoModelForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=5,
    ignore_mismatched_sizes=True
)
processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
```

| **Hub** | **Best for** | **Models** |
|---|---|---|
| **timm** | Pure vision, maximum selection, auto-preprocessing | 700+ |
| **torchvision** | Standard architectures, stability, no extra dependency | ~50 |
| **Hugging Face** | ViTs, CLIP, multimodal, research models | 1000+ |

## Putting It All Together

Complete pipeline for wildlife classifier — gradual unfreezing, discriminative learning rates, frozen BatchNorm, proper validation. This is production-quality transfer learning workflow:

```python
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
import timm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model('resnet50', pretrained=True, num_classes=5)
model = model.to(device)

data_config = timm.data.resolve_model_data_config(model)
train_tf = timm.data.create_transform(**data_config, is_training=True)
val_tf = timm.data.create_transform(**data_config, is_training=False)

train_loader = DataLoader(
    datasets.ImageFolder('data/train', transform=train_tf),
    batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(
    datasets.ImageFolder('data/val', transform=val_tf),
    batch_size=32, shuffle=False, num_workers=4)

criterion = nn.CrossEntropyLoss()

def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
            mod.eval()

def train_epoch(model, loader, opt, crit):
    model.train(); freeze_bn(model)
    loss_sum, correct, total = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        opt.zero_grad()
        out = model(imgs)
        loss = crit(out, labels)
        loss.backward(); opt.step()
        loss_sum += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total
@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval()
    loss_sum, correct, total = 0., 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = crit(out, labels)
        loss_sum += loss.item() * imgs.size(0)
        correct += (out.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total

# Phase 1: Head only
for p in model.parameters(): p.requires_grad = False
for p in model.get_classifier().parameters(): p.requires_grad = True
opt = optim.AdamW(model.get_classifier().parameters(), lr=1e-3, weight_decay=0.01)
for ep in range(3):
    tl, ta = train_epoch(model, train_loader, opt, criterion)
    vl, va = evaluate(model, val_loader, criterion)
    print(f"Phase 1 Ep {ep+1} | Train {ta:.3f} | Val {va:.3f}")

# Phase 2: Unfreeze last block
for p in model.layer4.parameters(): p.requires_grad = True
opt = optim.AdamW([
    {'params': model.get_classifier().parameters(), 'lr': 1e-3},
    {'params': model.layer4.parameters(), 'lr': 1e-4},
], weight_decay=0.01)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
for ep in range(5):
    tl, ta = train_epoch(model, train_loader, opt, criterion)
    vl, va = evaluate(model, val_loader, criterion)
    sched.step()
    print(f"Phase 2 Ep {ep+1} | Train {ta:.3f} | Val {va:.3f}")

# Phase 3: Unfreeze layer3 for final refinement
for p in model.layer3.parameters(): p.requires_grad = True
opt = optim.AdamW([
    {'params': model.get_classifier().parameters(), 'lr': 5e-4},
    {'params': model.layer4.parameters(), 'lr': 5e-5},
    {'params': model.layer3.parameters(), 'lr': 1e-5},
], weight_decay=0.01)
sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
for ep in range(5):
    tl, ta = train_epoch(model, train_loader, opt, criterion)
    vl, va = evaluate(model, val_loader, criterion)
    sched.step()
    print(f"Phase 3 Ep {ep+1} | Train {ta:.3f} | Val {va:.3f}")
```

This pipeline combines everything: pretrained backbone provides universal features — equipped kitchen; phased unfreezing respects feature hierarchy — do not touch stove until menu is set; discriminative rates protect early-layer knowledge while later layers adapt; frozen BatchNorm stops silent statistics corruption that ruins many fine-tuning runs.

## The Decision Framework

After all that, here is mental model I use when starting transfer learning project. Not formula — every project has quirks — but reliable starting point.

| **Dataset size** | **Domain similarity** | **Strategy** | **Learning rate** |
|---|---|---|---|
| **Small** (&lt;1K) | High (natural photos) | Feature extraction only | 1e-3 (head) |
| **Small** (&lt;1K) | Low (medical, satellite) | Feature extraction + heavy augmentation | 1e-3 (head) |
| **Medium** (1K–10K) | High | Gradual unfreezing, last 1-2 blocks | 1e-4 backbone, 1e-3 head |
| **Medium** (1K–10K) | Low | Gradual unfreezing + discriminative LR | 1e-5 to 1e-3 (layered) |
| **Large** (>10K) | High | Full fine-tuning, low flat LR | 1e-4 |
| **Large** (>10K) | Low | Full fine-tuning or train from scratch | 1e-4 (fine-tune) or 1e-2 (scratch) |

"Domain similarity" is axis people underestimate. It is not about whether images look similar to you. It is about whether learned features — edges, textures, shapes, part arrangements — matter. Wildlife trail-camera photos are close to ImageNet. Chest X-rays are not. Histopathology slides are not. Spectrograms are definitely not. When domain gap is large, mid-level features — those carrying most ImageNet task-specific prior — can actively mislead model.

We started with simple question — why borrow someone else's trained model? — then built from evidence — Yosinski's layer-by-layer transferability study — to feature extraction, gradual unfreezing with discriminative rates from ULMFiT, silent bugs that kill production pipelines, negative transfer, knowledge distillation, domain adaptation, and shift from weight transfer to prompting in foundation model era. Core idea stayed same: features learned in one context help in another. Few ideas in deep learning matter more in practice.

Next time someone asks for classifier from 800 images, do not panic about data scarcity. Reach for pretrained backbone. Replace head. Set phased unfreezing schedule with layered learning rates. Freeze BatchNorm. Get production-quality system running before lunch. That is transfer learning: stand on millions of images of learned knowledge and focus on what makes your problem unique.

## Recall
1. What did Yosinski et al. (2014) find about which layers transfer well?
2. In feature extraction, what do you freeze and what do you train? What fraction of ResNet-50 is trained in the wildlife example?
3. What are gradual unfreezing and discriminative learning rates, and why does training the head first help?
4. Why must BatchNorm layers stay in eval mode when fine-tuning on a small dataset?
5. What is negative transfer, and what are its telltale signs?
6. In knowledge distillation, what is "dark knowledge" and what does temperature do?
7. How does LoRA adapt a large model without changing its original weights?

<details><summary>Answers</summary>

1. The first few layers (edges, corners, simple textures) are almost universal: transferring the first three layers caused almost no loss even between very different tasks. Later layers are more task-specific, and fine-tuning recovers most of the gap there.
2. Freeze the whole pretrained backbone and train only a new head (2048 → 5). That is 10,245 of 23,518,277 parameters, about 0.04%.
3. Train the head first, then unfreeze blocks one at a time from the output backward. Each layer group gets a learning rate about 10× smaller than the one above (head 1e-3, layer4 1e-4, layer3 1e-5). A trained head gives coherent gradients, so the backbone is not corrupted by noise from a random head.
4. In training mode BatchNorm recomputes mean and variance from small mini-batches (e.g. 32 of 800 images). Those noisy statistics replace the ImageNet ones and can drop validation accuracy by 5–15% while training loss still looks fine.
5. Pretrained features hurt the task, usually when the target domain (X-rays, satellite, spectrograms) differs structurally from ImageNet. Signs: fine-tuning does worse than training from scratch, accuracy flatlines at a mediocre level, and validation loss climbs while training loss drops.
6. Dark knowledge is the inter-class information in the teacher's soft probabilities (e.g. 12% "dog" for a cat image). A higher temperature softens the distribution so these relationships become visible for the student to learn.
7. It freezes W and learns a weight update ΔW = BA, where B and A are small low-rank matrices (rank often 4 or 8), so under 1% of parameters are trained.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [05 Deep Learning](../parts/05-deep-learning.html)
- [045 — Context Managers — PyTorch's Train, Eval, and No-Grad](../topics/045-context-managers-pytorchs-train-eval-and-no-grad.html)
- [052 — Training loop stability (report)](../topics/052-training-loop-stability.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
