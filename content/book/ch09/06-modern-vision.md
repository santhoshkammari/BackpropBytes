# Modern Vision

*ViT · Swin · CLIP · DINOv2 · SAM · Foundation Models*

## Idea
Modern vision moved from one CNN per task to big pre-trained foundation models you adapt. Learn ViT, Swin, DeiT, ConvNeXt, CLIP, DINOv2 and SAM, and when to reach for each.

## Picture
```mermaid
flowchart LR
  A["ViT 2020<br/>16×16 patches as tokens"] --> B["Swin 2021<br/>shifted windows, hierarchy"]
  A --> C["DeiT 2021<br/>distill from CNN teacher"]
  B --> D["ConvNeXt, CoAtNet<br/>CNN and hybrids"]
  A --> E["Foundation models"]
  E --> F["CLIP<br/>image + text contrastive"]
  E --> G["DINOv2<br/>self-distillation, no labels"]
  E --> H["SAM<br/>promptable segmentation"]
  F --> I["Adapt cheaply:<br/>zero-shot, linear probe, fine-tune"]
  G --> I
  H --> I
```

**TL;DR:** ViT proved pure self-attention — no convolutions — can match or beat CNNs on images when data is large enough. Swin fixed ViT scaling with windowed attention, making transformers practical for detection and segmentation. CLIP put image and text encoders in shared embedding space, enabling zero-shot classification. DINOv2 learned strong visual features from images alone through self-distillation. Hybrid architectures like ConvNeXt blurred CNN-transformer boundary. SAM made segmentation promptable and universal. Era of training one model per task is ending. Modern vision uses foundation models you adapt, not architectures you build from scratch.

## The Moment Everything Changed

Long time, convolutions felt right for images. Locality, translation equivariance — physical sense. Then results piled up. ViT beat CNNs on ImageNet. Swin Transformer dominated detection and segmentation benchmarks. CLIP did zero-shot classification competitive with fully supervised models. DINOv2 learned features from raw images that transferred almost anywhere. Evidence got too strong to ignore.

## Vision Transformer: An Image Is Worth 16×16 Words

For decades, assumption was simple: images need convolutions. Local connectivity, weight sharing, hierarchical receptive fields — standard tools for spatial data. In 2020, Dosovitskiy and colleagues at Google Brain asked heretical question: what if we use no convolutions at all? What if transformer crushing NLP benchmarks goes straight onto images?

Problem: transformers eat token sequences, and images are not sequences. Image is 2D pixel grid. A 224×224 RGB image has 150,528 values. Feed each pixel as token, attention matrix becomes 50,176 × 50,176 — about 2.5 billion entries. Not workable.

### Patch Embedding — Turning Images Into Sequences

Fix: treat patches, not pixels, as tokens. Chop image into non-overlapping patches. Each patch becomes token. Like cutting photo into small squares, then reading left-to-right, top-to-bottom like sentence.

Take 224×224 image. Divide into 16×16 patches. Result: 14×14 grid — 196 patches total. Each patch is 16 × 16 × 3 = 768 values for RGB. Flatten patch into vector, run linear projection, get D-dimensional embedding. Now you have 196 tokens, each representing one image patch.

```text
  ViT: Image → Sequence of Patch Tokens
  ────────────────────────────────────────

  224×224 image, 16×16 patches:

  ┌────┬────┬────┬────┬─ ─ ─┬────┐
  │ P₁ │ P₂ │ P₃ │ P₄ │     │P₁₄│   Each patch: 16×16×3 = 768 values
  ├────┼────┼────┼────┤     ├────┤
  │P₁₅│P₁₆│P₁₇│P₁₈│     │P₂₈│   → flatten → linear projection
  ├────┼────┼────┼────┤     ├────┤
  │    │    │    │    │     │    │   → 196 tokens of dimension D
  ┆    ┆    ┆    ┆    ┆     ┆    ┆
  ├────┼────┼────┼────┤     ├────┤
  │    │    │    │    │     │P₁₉₆│
  └────┴────┴────┴────┴─ ─ ─┴────┘

  Sequence: [CLS, P₁, P₂, P₃, ... P₁₉₆]  +  positional embeddings
                ↓
         Standard Transformer Encoder
         (multi-head self-attention + MLP)
                ↓
         [CLS] output → classification head
```

Two more pieces matter. First, **positional embeddings** — learned vectors added to each patch token to tell model where patch lives in image. Without them, transformer cannot know patch 1 is top-left and patch 196 is bottom-right; it sees unordered bag of patches. ViT uses learned 1D positional embeddings, not sinusoidal encodings from NLP transformers, and they work well. Model infers 2D spatial structure from data.

Second, special **[CLS] token** is prepended to sequence, borrowed from BERT. This token attends with all 196 patches and aggregates whole-image information. After final transformer layer, [CLS] output goes to classification head. Model says: "summary of this image lives here."

### Why It Works (When It Has Enough Data)

Critical ViT insight: CNNs have strong **inductive biases** baked in. Locality: pixel relates most to nearby pixels. Translation equivariance: cat in top-left should be processed same way as cat in bottom-right. These assumptions give CNNs head start. They do not need to learn nearby pixels are correlated — architecture already knows.

ViT has almost none of these priors. It starts from blank slate. Every patch can attend to every other patch from layer one. Model must learn locality, spatial relationships, and feature hierarchies entirely from data. On small datasets, CNNs crush it. Original paper says this plainly: trained on ImageNet-1k alone (1.28 million images), ViT underperforms ResNets.

Give it enough data — ImageNet-21k (14M images) or JFT-300M (300M images) — and story flips. Lack of inductive bias becomes strength. Model is not boxed in by architectural assumptions about which relationships matter. It learns distant attention when useful, local focus when useful, and whatever feature hierarchy data demands. With enough examples, ViT surpasses CNNs on same benchmarks.

#### The Quadratic Problem

Self-attention computes N×N attention matrix, where N is token count. For ViT with 196 patches, matrix is 196×196 — manageable. But a 1024×1024 image with 16×16 patches gives 4,096 tokens and 4096×4096 attention matrix. Double image resolution, attention cost quadruples. This quadratic scaling is ViT's core limit. Swin Transformer exists because of it.

## Swin Transformer: Making Vision Transformers Practical

ViT proved transformers can work for vision. But real-world use had two big problems. First, quadratic attention cost made high-resolution images impractical. Second, it produced single-scale feature map — all tokens at same resolution. CNNs naturally produce multi-scale features, like ResNet /4, /8, /16, /32 maps. Detection and segmentation need that to find both tiny and large objects.

Swin Transformer (Liu et al., 2021) fixed both problems with two ideas that now feel inevitable: windowed attention and hierarchical feature maps.

### Windowed Attention — From Global to Local

Instead of letting every patch attend across whole image, Swin restricts attention to local windows. Split feature map into non-overlapping windows, say 7×7 patches. Self-attention runs inside each window independently. A 49-token window gives 49×49 attention matrix — same size no matter how large full image gets. Complexity drops from quadratic in image size to linear.

But now global context is gone. Patches in one window cannot see neighboring window. Fix: **shifted windows**. In alternating layers, window grid shifts by half window width. Patches separated in one layer share window in next layer, creating cross-window information flow.

```text
  Swin Transformer: Shifted Window Attention
  ────────────────────────────────────────────

  Layer L: Regular Windows         Layer L+1: Shifted Windows
  ┌─────────┬─────────┐           ┌────┬──────────┬────┐
  │         │         │           │    │          │    │
  │  Win 1  │  Win 2  │           │    │  Win A   │    │
  │         │         │           │    │          │    │
  ├─────────┼─────────┤    →      ├────┼──────────┼────┤
  │         │         │           │    │          │    │
  │  Win 3  │  Win 4  │           │    │  Win B   │    │
  │         │         │           │    │          │    │
  └─────────┴─────────┘           └────┴──────────┴────┘

  Patches at window boundaries in Layer L
  become window-interior in Layer L+1.
  Information flows across the entire image
  over successive layers.
```

Building analogy: regular windowed attention lets people talk only inside room. Shifted windows move walls. People separated before end up in same room and carry old information with them.

### Hierarchical Feature Maps

Second innovation: Swin builds multi-scale feature maps like CNN. It starts with 4×4 patches — small, high-resolution tokens — then progressively merges patches between stages. Adjacent 2×2 patch groups get concatenated and projected down. Spatial resolution halves and channel depth doubles at each stage, producing feature pyramid:

```text
  Stage 1:  56 × 56 tokens, C channels       (1/4 resolution)
  Stage 2:  28 × 28 tokens, 2C channels      (1/8 resolution)
  Stage 3:  14 × 14 tokens, 4C channels      (1/16 resolution)
  Stage 4:   7 ×  7 tokens, 8C channels      (1/32 resolution)
```

Same multi-scale structure as ResNet. Result: Swin drops straight into existing detection and segmentation frameworks — Feature Pyramid Networks, Mask R-CNN, UPerNet — anywhere CNN backbones were used. Then it beat CNNs on those benchmarks.

Swin became de facto vision backbone for dense prediction tasks. Swin v2 later scaled design to 3 billion parameters and 1536×1536 resolution, proving approach could grow.

## DeiT: Making ViT Practical Without Massive Data

ViT depended on hundreds of millions of training images. Real barrier. Most teams do not have JFT-300M lying around. Facebook Research's DeiT (Data-efficient Image Transformer, Touvron et al., 2021) showed ViT could train effectively on ImageNet-1k alone — with smarter setup.

Key idea: **knowledge distillation**. Train strong CNN teacher, like RegNet. Then train ViT student to match teacher outputs. DeiT adds special **distillation token** beside [CLS] token. [CLS] token trains against ground-truth labels in standard way. Distillation token trains against teacher soft predictions — learning not only answer, but teacher uncertainty across classes.

Dual supervision — hard labels from dataset plus soft knowledge from CNN — gives ViT student enough signal to learn without 300 million images. Strong data augmentation, like RandAugment, random erasing, Mixup, and CutMix, filled rest. DeiT matched ViT-on-JFT performance using only ImageNet-1k, making vision transformers broadly accessible.

Neat part: CNNs, with strong inductive biases, learn efficiently from limited data. Transformers, with minimal biases, can surpass CNNs when data is huge. DeiT lets CNN inductive biases flow into transformer through distillation. Best of both worlds.

## The Hybrid Question: CNN or Transformer — Or Both?

Once ViT showed pure attention can work for vision, and Swin showed it can scale, obvious question appeared: do we even need to choose between convolutions and attention? Maybe best architecture uses both.

### ConvNeXt — A CNN That Learned From Transformers

ConvNeXt (Liu et al., 2022) completely reframed CNN-vs-transformer debate. Authors started with standard ResNet-50 and modernized it step by step using design ideas from Swin Transformer, measuring impact of each change:

Larger kernels: 7×7 instead of 3×3. Inverted bottleneck blocks: wide → narrow → wide, like transformers' MLP. LayerNorm instead of BatchNorm. GELU instead of ReLU. Fewer activation and normalization layers. "Patchify" stem instead of traditional conv-pool-conv stem.

Result: pure CNN — no attention at all — matching Swin Transformer across classification, detection, and segmentation. ConvNeXt message is blunt: CNN-transformer gap was never mainly about attention versus convolution. It was about training recipes, architectural details, and scaling strategy. Modernize CNN with transformer-era lessons, performance gap disappears.

### CoAtNet and True Hybrids

**CoAtNet** (Dai et al., 2021) takes explicit hybrid approach: use convolution layers early, where local features matter most, then switch to transformer layers later, where global context matters. Intuition: early layers extract edges, textures, and local patterns — convolutions do this efficiently. Later layers reason about distant image parts — attention excels there.

This staged approach gets CNN data efficiency in early layers, where model must learn local patterns anyway, and transformer flexibility in later layers, where global reasoning adds most value. CoAtNet reached state-of-the-art ImageNet results with less data than pure ViT needed.

#### The Real Takeaway

CNN-versus-transformer debate is mostly settled: answer depends on constraints. Need best accuracy and massive data? Pure transformer. Need data efficiency and fast inference? CNN or hybrid. Need drop-in backbone for detection or segmentation? Swin or ConvNeXt. Architecture matters less than training recipe, data, and scale.

## CLIP: When Vision Learned to Read

For most of supervised computer vision history, workflow was simple: collect images, label them at high cost, train model on labels, hope it generalizes. If task changed — from classifying animals to classifying vehicles — you needed new labels and new training run. Each task lived in its own silo.

CLIP (Contrastive Language-Image Pre-training, Radford et al., 2021) broke that pattern. Instead of class labels, CLIP trains on image-caption pairs — 400 million scraped from internet. Example: image of golden retriever on beach paired with caption "a golden retriever playing on a sandy beach." No class taxonomy. No label ontology. Only images and natural-language descriptions.

### The Training Loop

CLIP has two encoders. Image encoder — ViT or ResNet — maps images to vectors. Text encoder — Transformer — maps text to vectors of same dimension. Training is contrastive: take batch of N image-text pairs, compute cosine similarity between every image and every text, push matching pairs on diagonal of N×N matrix together, push non-matching pairs apart.

```text
  CLIP Training
  ─────────────

  Batch of N image-text pairs:

  Image Encoder        Text Encoder
  (ViT-L/14)           (Transformer)
       │                     │
       ▼                     ▼
  [img₁]  [img₂]  [img₃]   [txt₁]  [txt₂]  [txt₃]

  Cosine Similarity Matrix (N × N):

              txt₁    txt₂    txt₃
   img₁  [  0.92    0.11    0.05  ]   ← match
   img₂  [  0.08    0.89    0.13  ]   ← match
   img₃  [  0.04    0.09    0.94  ]   ← match
           ────────────────────────
   Goal: maximize diagonal, minimize off-diagonal
```

Loss is symmetric cross-entropy applied row-wise — for each image, which text matches? — and column-wise — for each text, which image matches? After training, both encoders live in shared embedding space. Images and text describing same thing land near each other.

### Zero-Shot Classification

Here paradigm shifts. Suppose you want to classify images into categories never seen in training — say bird species. Traditional supervised learning needs labeled bird dataset and training run. CLIP needs text descriptions of classes: "a photo of a cardinal," "a photo of a blue jay," "a photo of a robin." Encode text. Encode image. Compute cosine similarities. Highest similarity wins.

```python
# Zero-shot classification with CLIP — no training data needed
import clip, torch
from PIL import Image

model, preprocess = clip.load("ViT-B/32", device="cuda")

image = preprocess(Image.open("mystery_bird.jpg")).unsqueeze(0).to("cuda")
texts = clip.tokenize([
    "a photo of a cardinal",
    "a photo of a blue jay",
    "a photo of a robin"
]).to("cuda")

with torch.no_grad():
    img_emb = model.encode_image(image)
    txt_emb = model.encode_text(texts)
    img_emb /= img_emb.norm(dim=-1, keepdim=True)
    txt_emb /= txt_emb.norm(dim=-1, keepdim=True)
    similarity = (img_emb @ txt_emb.T).softmax(dim=-1)

# similarity might be [0.03, 0.91, 0.06] → blue jay
```

CLIP zero-shot accuracy on ImageNet competes with fully supervised ResNet-50 trained on 1.28 million labeled ImageNet images. Model that never saw ImageNet labels ends up in same ballpark as model trained specifically on ImageNet. Wild result.

### Why CLIP Became the Foundation of Everything

CLIP influence goes far beyond classification. Its text encoder became language-understanding backbone of Stable Diffusion. Its image encoder — or Google's improved SigLIP variant, which swaps softmax loss for more scalable sigmoid loss — serves as vision backbone for multimodal LLMs like LLaVA and GPT-4V. Its contrastive framework inspired open-vocabulary object detection and visual search in vector databases. Understand CLIP, and you understand foundation of modern vision-language AI.

#### Prompt Engineering for Vision

CLIP is sensitive to class phrasing. "A photo of a dog" works much better than "dog" alone, because training data was image-caption pairs, not single-word labels. For better accuracy, average embeddings from multiple prompt templates: "a photo of a dog," "a picture of a dog," "a bright photo of a dog." Serious CLIP deployments usually use this prompt ensemble trick.

## DINOv2: Vision Without Words

CLIP needs image-text pairs. 400 million of them. That means heavy internet scraping and many assumptions about caption quality. Question: can you learn equally strong visual features from images alone — no captions, no labels, only raw pixels?

That is DINOv2 (Oquab et al., Meta, 2023). It learns visual representations through **self-distillation** — teacher-student setup where teacher is slowly updated copy of student.

### How Self-Distillation Works

Take image. Create multiple augmented views — different crops, scales, color distortions. Feed some views to student network and other, often larger and less distorted, views to teacher network. Student job: produce embeddings matching teacher embeddings for same image despite different views. Teacher weights update as exponential moving average (EMA) of student weights. Slow change gives stable target.

```text
  DINOv2: Self-Distillation
  ──────────────────────────

  Same image, different augmented views:

  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
  │ Global   │  │ Global   │  │  Local   │  │  Local   │
  │ crop 1   │  │ crop 2   │  │  crop 1  │  │  crop 2  │
  │ (large)  │  │ (large)  │  │ (small)  │  │ (small)  │
  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
  │ Teacher │   │ Teacher │   │ Student │   │ Student │
  │ (EMA)   │   │ (EMA)   │   │         │   │         │
  └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘
       │              │              │              │
       └──────┬───────┘              └──────┬───────┘
              │                             │
              ▼                             ▼
        Teacher outputs              Student outputs
              │                             │
              └──── consistency loss ────────┘

  Teacher weights = slow EMA of student weights
  No labels anywhere in this process
```

Model converges because teacher slow updates create stable learning signal — student keeps chasing smoothed version of its own improving representations. Over time, features settle into rich, semantically meaningful embeddings. DINOv2 trained on curated dataset of 142 million images, LVD-142M, with no labels at all.

### Why DINOv2 Matters

DINOv2 features are remarkably general. Freeze backbone, add linear layer on top, and you get strong performance on image classification, semantic segmentation, depth estimation, and instance retrieval — all without fine-tuning backbone. Closest thing we have to universal vision feature extractor.

DINOv2 especially shines on **dense prediction tasks** — segmentation, depth, surface normal estimation. CLIP, trained on image-level alignment with text, produces features tuned for understanding what is in image. DINOv2, trained on view consistency across spatial crops, preserves fine-grained spatial information telling you where things are. They are complementary. With no labeled data, use CLIP for text-related tasks and DINOv2 for spatial tasks.

## SAM: Segment Anything

SAM (Segment Anything Model, Kirillov et al., Meta, 2023) applies foundation-model philosophy directly to segmentation. Goal: one model that can segment any object in any image, prompted by point click, bounding box, or even text description.

Architecture has three pieces. Heavyweight **ViT image encoder** processes image once and produces dense feature map. Lightweight **prompt encoder** converts user prompts — points, boxes, masks — into embeddings. Lightweight **mask decoder** combines image features with prompt embeddings to predict segmentation masks. Image encoder runs once per image. Prompt encoder and mask decoder are fast enough for interactive use.

```text
  SAM Architecture
  ────────────────

  Input Image ──→ ViT Image Encoder ──→ Image Features (computed once)
                                              │
  User Prompt ──→ Prompt Encoder ──→ ─────────┤
  (point/box/mask)                             │
                                               ▼
                                        Mask Decoder
                                               │
                                               ▼
                                      Segmentation Mask(s)
                                      + confidence scores

  Image encoder: expensive, runs once
  Prompt + decoder: cheap, runs per interaction
```

SAM trained on SA-1B dataset — 11 million images with more than 1.1 billion masks, largest segmentation dataset ever created. Dataset was generated semi-automatically using SAM itself in data-engine loop. Result: zero-shot segmentation that works across domains — medical images, satellite photos, microscopy, everyday scenes — without domain-specific training.

SAM represents philosophical shift. Traditional segmentation models learn specific categories like person, car, tree. SAM learns objectness as concept — anything that looks like distinct thing in image. You do not specify class name. You specify target by pointing at it. Fundamentally different interface.

## The Foundation Model Paradigm

Step back from individual models and pattern appears. Modern vision has converged on two-phase paradigm that would have looked bizarre decade ago:

**Phase 1: Pre-train broadly.** Train massive model on massive dataset using general-purpose objective. CLIP uses contrastive image-text matching. DINOv2 uses self-distillation. SAM uses promptable segmentation. Model learns rich, transferable representations.

**Phase 2: Adapt cheaply.** Take pre-trained backbone and adapt it to specific task. Maybe add linear head for linear probing, fine-tune a few layers, or use model zero-shot. Key point: you should not need to train vision backbone from scratch again. Heavy lifting happens once, then whole community shares it.

```text
  The Foundation Model Paradigm
  ──────────────────────────────

  Before (2012-2020):
  ┌──────────┐    ┌──────────┐    ┌──────────┐
  │ Task A   │    │ Task B   │    │ Task C   │
  │ Dataset  │    │ Dataset  │    │ Dataset  │
  │ Model    │    │ Model    │    │ Model    │
  │ Training │    │ Training │    │ Training │
  └──────────┘    └──────────┘    └──────────┘
  Each task: train from scratch or fine-tune ImageNet model

  Now (2021+):
                ┌─────────────────────┐
                │  Foundation Model   │
                │  (CLIP / DINOv2 /   │
                │   SAM / SigLIP)     │
                │  Pre-trained once   │
                └──────┬──────────────┘
                       │
            ┌──────────┼──────────┐
            ▼          ▼          ▼
       ┌─────────┐ ┌─────────┐ ┌─────────┐
       │ Task A  │ │ Task B  │ │ Task C  │
       │ Linear  │ │ Fine-   │ │ Zero-   │
       │ probe   │ │ tune    │ │ shot    │
       └─────────┘ └─────────┘ └─────────┘
  Adapt the foundation — don't rebuild it
```

Why this works so well is still not fully settled. Main theory: large-scale pre-training on diverse data forces model to learn general visual concepts — edges, textures, shapes, objects, scenes, spatial relationships — instead of task-specific shortcuts. But honest answer is simpler: nobody fully understands why representations from self-distillation or contrastive learning transfer so well across wildly different downstream tasks.

## When to Reach for What

Practical engineer question is not "which architecture is theoretically best?" It is "which model do I grab for this problem?" Here is how landscape maps to real decisions:

| **Scenario** | **Reach For** | **Why** |
|---|---|---|
| Classify images, no labeled data | CLIP zero-shot | Describe classes in text, compare embeddings |
| Classify images, some labeled data | DINOv2 or CLIP backbone + linear probe | Frozen foundation features + thin task head |
| Object detection or segmentation backbone | Swin Transformer or ConvNeXt | Multi-scale features, plug into FPN/Mask R-CNN |
| Interactive or zero-shot segmentation | SAM | Point/box prompts, works across domains |
| Visual search by text query | CLIP/SigLIP embeddings + vector DB | Images and text in the same embedding space |
| Dense prediction (depth, normals) | DINOv2 backbone + task head | Best spatial features without labels |
| Fast inference on edge/mobile | EfficientViT or MobileNetV3 | Designed for low latency and small memory |
| Maximum accuracy, large dataset | ViT-Large or ViT-Giant, fine-tuned | Pure transformers scale best with data |
| Limited data, need quick results | ConvNeXt or DeiT | CNN inductive bias or distillation helps |

## The Interview Lens

Modern vision shows up constantly in senior ML interviews. Questions separating candidates are not about memorizing architectures. They are about understanding trade-offs. These are threads interviewers pull on:

**ViT vs. CNN inductive bias.** ViT underperforms CNNs on small datasets because CNNs have locality and translation equivariance baked in. They do not need to learn nearby pixels are related. ViT must learn that from scratch, which costs data. But when data is abundant, those same inductive biases can become constraints limiting what model can learn.

**Attention complexity.** ViT self-attention is O(N²) in number of patches. Swin windowed attention is O(N) with respect to image size, or O(M²) per window where M is fixed. That is why Swin can handle high-resolution images where vanilla ViT cannot. This is not abstract theory. It directly determines what resolution production system can process.

**Supervised vs. self-supervised vs. contrastive.** Traditional ImageNet training is supervised — you need 1.28 million labeled images. CLIP is contrastive — you need image-text pairs but no class labels. DINOv2 is self-supervised — you need images and nothing else. Each paradigm produces features with different strengths. Supervised features optimize for labeled task. CLIP features capture language-aligned semantics. DINOv2 features preserve spatial structure. Knowing when each fits shows depth.

**The foundation model trade-off.** Do not fine-tune whole backbone for every task because catastrophic forgetting can destroy general features. Linear probing preserves them but limits adaptation. Practical answer usually sits in middle: fine-tune last few layers, or use adapters, or use LoRA. Interviewers want understanding of this spectrum from linear probing to full fine-tuning, and when each choice makes sense.

## Recall
1. How does ViT turn a 224×224 image into a token sequence, and what do positional embeddings and the [CLS] token do?
2. Why does ViT lose to CNNs on ImageNet-1k alone but win with ImageNet-21k or JFT-300M?
3. How does Swin make attention cost linear, and how does it still let information cross windows?
4. What is DeiT's distillation token?
5. How does CLIP train, and how does it classify images zero-shot?
6. How does DINOv2 learn without labels, and where does it beat CLIP?
7. What is the two-phase foundation model paradigm?

<details><summary>Answers</summary>

1. It cuts the image into 16×16 patches (14×14 = 196 patches, each 16×16×3 = 768 values), flattens and linearly projects each into a D-dim token. Learned positional embeddings tell the model where each patch is; the [CLS] token aggregates whole-image information and feeds the classification head.
2. CNNs have built-in inductive biases (locality, translation equivariance) that give a head start on small data. ViT must learn these from data; with enough data, the lack of bias becomes a strength because it is not boxed in.
3. It runs attention only inside fixed local windows (e.g. 7×7 = 49 tokens), so cost grows linearly with image size. In alternating layers the window grid shifts by half a window, so patches from different windows end up together.
4. An extra token beside [CLS] that trains against a CNN teacher's soft predictions, while [CLS] trains against ground-truth labels. This lets ViT train well on ImageNet-1k alone.
5. It trains an image encoder and a text encoder on 400 million image-caption pairs with a contrastive loss: matching pairs on the diagonal of the N×N cosine similarity matrix are pulled together, others pushed apart. For zero-shot, encode text prompts like "a photo of a blue jay", encode the image, and pick the highest similarity.
6. A student matches a teacher's embeddings on different augmented views of the same image; the teacher is a slow EMA of the student. It preserves fine spatial information, so it beats CLIP on dense tasks like segmentation and depth.
7. Phase 1: pre-train a massive model on massive data with a general objective. Phase 2: adapt it cheaply (linear probe, fine-tune a few layers, or zero-shot) instead of training a backbone from scratch.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
- [112 — Attention with einsum: Attention with einsum, Attention score computation, Building attention blocks](../topics/112-attention-with-einsum.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [09 Large Language Models](../parts/09-large-language-models.html)
