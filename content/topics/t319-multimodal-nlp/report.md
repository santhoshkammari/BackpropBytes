# t319 — Multimodal NLP: Where Text Meets Vision

**Part:** 08 NLP & Applications > Beyond Plain Text: Speech, Layout, Vision
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers (arXiv abstracts) → source notes → cross-checked claims → report

## What we are looking at

Multimodal NLP is text processing that is grounded in something other than text: an image,
a scanned page, a screenshot, a video frame, or an audio waveform. The text side keeps its
usual machinery (tokens, attention, masked modelling, decoding). The new problem is the
**modality gap**: pixels are dense and continuous, words are discrete and symbolic, and the
two arrive at completely different sampling rates and dimensionalities.

Three practical questions organise the whole field:

1. **Alignment** — can an image and its caption land near each other in one embedding space?
2. **Fusion** — can one model reason over image tokens and text tokens together?
3. **Generation** — can a model turn an image plus a prompt into useful text (a caption, an
   answer, a parsed form), or turn text into an image?

This topic is the NLP entrance to that field. The computer-vision mechanics behind the image
encoder (patches, ViT, detection, segmentation, diffusion) belong to **09 Computer Vision**,
so they are only sketched here and linked where relevant.

## Deep reads

### Source 1: CLIP — Learning Transferable Visual Models From Natural Language Supervision
**URL:** https://arxiv.org/abs/2103.00020

- Trains on **400M (image, text) pairs** collected from the internet, with the simple objective
  of predicting which caption goes with which image.
- Natural language is used as the supervision signal, so after pretraining you can *reference*
  visual concepts with text instead of a fixed label set.
- Benchmarked on **over 30** existing computer-vision datasets (OCR, action recognition,
  geo-localization, fine-grained classification).
- Zero-shot, it matches the accuracy of the original **ResNet-50 on ImageNet** without using any
  of the 1.28M training examples.
- The dual-encoder shape is what makes retrieval cheap: encode each side once, compare vectors.

### Source 2: ALIGN — Scaling Up Visual and Vision-Language Representation Learning
**URL:** https://arxiv.org/abs/2102.05918

- Uses a noisy dataset of **over one billion** image alt-text pairs, obtained without expensive
  filtering or post-processing.
- A simple dual-encoder architecture aligns vision and language with a contrastive loss.
- Scale compensates for noise: the representations reach state of the art on Flickr30K and
  MSCOCO retrieval "even when compared with more sophisticated cross-attention models".
- Same lesson as CLIP from a different lab: web-scale paired data plus a contrastive objective
  beats clever architecture on retrieval.

### Source 3: SigLIP — Sigmoid Loss for Language Image Pre-Training
**URL:** https://arxiv.org/abs/2303.15343

- Replaces the softmax-normalised contrastive loss with a **pairwise sigmoid loss**, which needs
  no global view of all pairwise similarities for normalisation.
- This decouples batch size from the loss: it scales batch size further and also performs
  better at *small* batch sizes.
- With locked-image tuning, **four TPUv4 chips** train a SigLiT model to **84.5% ImageNet
  zero-shot accuracy in two days**.
- Batch sizes up to **one million** were tried; benefits diminish quickly and **32k** is enough.

### Source 4: ViLT — Vision-and-Language Transformer Without Convolution or Region Supervision
**URL:** https://arxiv.org/abs/2102.03334

- Argues that region supervision (object detection) and convolutional backbones dominate VLP
  cost: extracting features can take more compute than the multimodal interaction itself.
- Processes visual input in the same convolution-free way as text: patch projection, then one
  shared transformer.
- **Up to tens of times faster** than previous VLP models, with competitive or better
  downstream performance.

### Source 5: VisualBERT and UNITER
**URLs:** https://arxiv.org/abs/1908.03557 · https://arxiv.org/abs/1909.11740

- VisualBERT stacks Transformer layers over text tokens and image-region features; self-attention
  implicitly aligns words with regions, with no explicit region-to-word supervision.
- UNITER pretrains on four image-text datasets with four objectives: **masked language modelling,
  masked region modelling (three variants), image-text matching, and word-region alignment**
  (the last one via optimal transport).
- UNITER uses conditional masking: mask one modality while the other stays fully observed.

### Source 6: LayoutLMv3
**URL:** https://arxiv.org/abs/2204.08387

- Document-AI pretraining with **unified text and image masking**, plus a word-patch alignment
  objective that predicts whether the image patch under a word is masked.
- One architecture serves both text-centric tasks (forms, receipts, document VQA) and
  image-centric tasks (document image classification, layout analysis).
- Adds 2-D layout position to the tokens: a word is its text plus where it sits on the page.

### Source 7: Donut and Pix2Struct
**URLs:** https://arxiv.org/abs/2111.15664 · https://arxiv.org/abs/2210.03347

- Donut is **OCR-free** document understanding: a Transformer maps the document image directly
  to a text sequence with a cross-entropy objective, avoiding OCR cost, language inflexibility
  and OCR error propagation. It also ships a synthetic data generator.
- Pix2Struct pretrains by parsing **masked screenshots of web pages into simplified HTML**;
  that objective subsumes OCR, language modelling and captioning signals.
- Pix2Struct introduces **variable-resolution input** and renders the language prompt directly
  on top of the image, rather than feeding a separate text stream.

### Source 8: Flamingo and BLIP-2
**URLs:** https://arxiv.org/abs/2204.14198 · https://arxiv.org/abs/2301.12597

- Flamingo bridges pretrained vision-only and language-only models, handles arbitrarily
  **interleaved** visual and textual sequences, and ingests both images and videos.
- Its few-shot results on VQA and captioning beat models fine-tuned on thousands of times more
  task-specific data.
- BLIP-2 keeps the image encoder **and** the LLM frozen and trains a lightweight **Querying
  Transformer (Q-Former)** in two stages: representation learning from the image encoder, then
  generative learning from the language model.
- BLIP-2 beats **Flamingo-80B by 8.7%** on zero-shot VQAv2 with **54× fewer trainable parameters**.

### Source 9: LLaVA and LLaVA-1.5
**URLs:** https://arxiv.org/abs/2304.08485 · https://arxiv.org/abs/2310.03744

- LLaVA generates multimodal instruction-following data with **language-only GPT-4**, then
  instruction-tunes an end-to-end model that connects a vision encoder to an LLM.
- It reaches **85.1% of the relative score of GPT-4** on a synthetic multimodal instruction set;
  with GPT-4 on ScienceQA it reaches **92.53%** accuracy.
- LLaVA-1.5 shows the **fully connected MLP connector is surprisingly powerful and data-efficient**:
  CLIP-ViT-L-336px + MLP + academic VQA data gives SOTA on **11 benchmarks**.
- The 13B checkpoint uses **1.2M** public examples and finishes training in **~1 day on one 8×A100 node**.

### Source 10: Qwen-VL and CogVLM
**URLs:** https://arxiv.org/abs/2308.12966 · https://arxiv.org/abs/2311.03079

- Qwen-VL starts from Qwen-LM and adds a **visual receptor**, an input-output interface, a
  **three-stage training pipeline** and a multilingual cleaned corpus.
- It aligns image-caption-box tuples, which buys **grounding** and **text reading** (OCR) on top
  of description and QA.
- CogVLM rejects shallow alignment (just mapping image features into the LLM input space) and adds
  a trainable **visual expert module in the attention and FFN layers**, giving deep fusion without
  hurting NLP performance. CogVLM-17B is SOTA on 10 cross-modal benchmarks.

### Source 11: Chameleon, CoCa and FLAVA
**URLs:** https://arxiv.org/abs/2405.09818 · https://arxiv.org/abs/2205.01917 · https://arxiv.org/abs/2112.04482

- Chameleon is **early fusion**: one token-based model understands and generates images and text
  in arbitrary sequences, trained from inception with an alignment recipe.
- CoCa combines a **contrastive loss** on unimodal embeddings with a **captioning loss** on the
  multimodal decoder; the first half of the decoder has no cross-attention so it can produce the
  unimodal text embedding. It reaches 86.3% zero-shot / 91.0% fine-tuned ImageNet top-1.
- FLAVA targets one holistic model that is good at vision, language, *and* cross-modal tasks,
  evaluated on **35 tasks**.

### Source 12: ImageBind, Perceiver IO and Whisper
**URLs:** https://arxiv.org/abs/2305.05665 · https://arxiv.org/abs/2107.14795 · https://arxiv.org/abs/2212.04356

- ImageBind learns a joint embedding over **six modalities** (image, text, audio, depth, thermal,
  IMU) using only image-paired data; other modalities bind to the image anchor.
- Perceiver IO handles arbitrary inputs and outputs with a querying mechanism, scaling linearly
  with input and output size; it beats a BERT baseline on GLUE without tokenisation and is SOTA
  on Sintel optical flow.
- Whisper is a speech encoder-decoder trained on **680k hours** of multilingual, multitask
  supervision; zero-shot it is competitive with fully supervised benchmarks and approaches human
  accuracy and robustness. It is the same recipe as a VLM: non-text encoder → text decoder.

## The three architecture families

Almost every model in this space is one of three shapes, or a combination of them.

1. **Dual encoder (contrastive).** Two towers, one per modality; each produces one pooled vector;
   training pushes matched pairs together and mismatched pairs apart. Examples: CLIP, ALIGN,
   SigLIP, and the retrieval half of ImageBind. Cheap inference, excellent for retrieval and
   zero-shot classification (a label is just a text prompt), but there is no token-level
   interaction between the image and the words.
2. **Fusion encoder.** Image tokens (regions or patches) and text tokens go into **one**
   Transformer, so self-attention can mix them. Pretraining uses masked language modelling,
   image-text matching, masked region modelling, word-region alignment, or document-specific
   variants. Examples: VisualBERT, UNITER, ViLT, LayoutLMv3, FLAVA. Strong for classification,
   retrieval and document tagging; it needs a head per task and does not generate freely.
3. **Generative VLM / encoder-decoder.** A vision encoder feeds a **connector**, whose output
   becomes a prefix (or cross-attention memory) for a language model that decodes text.
   Examples: Show, Attend and Tell; Flamingo; BLIP-2; LLaVA; Qwen-VL; CogVLM. This is the shape
   behind captioning, VQA, OCR-free document parsing and today's multimodal chat models.

Hybrids are common: CoCa is dual encoder + captioning decoder, FLAVA does contrastive plus masked
modelling, Chameleon drops the separate encoder and feeds image tokens straight into one
sequence model.

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="Three architecture families. Dual encoder: separate image and text encoders produce embeddings compared by cosine similarity. Fusion encoder: image patches and text tokens enter one transformer, then a task head. Generative VLM: an image encoder feeds a connector, which feeds a language model that outputs text.">
<defs><marker id="t319d1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways text meets vision</text>
<text class="s ac" x="20" y="50">1  dual encoder (CLIP, ALIGN, SigLIP)</text>
<rect class="bx" x="20" y="60" width="110" height="34" rx="5"/><text class="s" x="75" y="82" text-anchor="middle">image encoder</text>
<rect class="bx" x="20" y="104" width="110" height="34" rx="5"/><text class="s" x="75" y="126" text-anchor="middle">text encoder</text>
<path class="ln" d="M130,77 H180" marker-end="url(#t319d1a)"/>
<path class="ln" d="M130,121 H180" marker-end="url(#t319d1a)"/>
<rect class="bxa" x="186" y="60" width="130" height="78" rx="5"/><text class="s" x="251" y="92" text-anchor="middle">2 embeddings</text><text class="s" x="251" y="110" text-anchor="middle">cosine similarity</text>
<text class="s m" x="332" y="86">fast retrieval</text>
<text class="s m" x="332" y="104">no token fusion</text>
<path class="gr" d="M20,152 H460"/>
<text class="s ac" x="20" y="176">2  fusion encoder (VisualBERT, UNITER, ViLT)</text>
<rect class="bx" x="20" y="186" width="100" height="30" rx="5"/><text class="s" x="70" y="206" text-anchor="middle">image patches</text>
<rect class="bx" x="20" y="226" width="100" height="30" rx="5"/><text class="s" x="70" y="246" text-anchor="middle">text tokens</text>
<path class="ln" d="M120,201 H160" marker-end="url(#t319d1a)"/>
<path class="ln" d="M120,241 H160" marker-end="url(#t319d1a)"/>
<rect class="bxa" x="166" y="186" width="140" height="70" rx="5"/><text class="s" x="236" y="216" text-anchor="middle">one transformer</text><text class="s" x="236" y="234" text-anchor="middle">self-attention</text>
<path class="ln" d="M306,221 H346" marker-end="url(#t319d1a)"/>
<rect class="bxo" x="352" y="196" width="108" height="50" rx="5"/><text class="s" x="406" y="218" text-anchor="middle">task head</text><text class="s" x="406" y="236" text-anchor="middle">MLM / ITM / VQA</text>
<text class="s m" x="20" y="276">deep interaction, but no free-form generation</text>
<path class="gr" d="M20,292 H460"/>
<text class="s ac" x="20" y="316">3  generative VLM (Flamingo, BLIP-2, LLaVA)</text>
<rect class="bx" x="20" y="326" width="100" height="32" rx="5"/><text class="s" x="70" y="347" text-anchor="middle">image encoder</text>
<path class="ln" d="M120,342 H150" marker-end="url(#t319d1a)"/>
<rect class="bxa" x="156" y="326" width="84" height="32" rx="5"/><text class="s" x="198" y="347" text-anchor="middle">connector</text>
<path class="ln" d="M240,342 H270" marker-end="url(#t319d1a)"/>
<rect class="bxo" x="276" y="326" width="80" height="32" rx="5"/><text class="s" x="316" y="347" text-anchor="middle">LLM</text>
<path class="ln" d="M356,342 H386" marker-end="url(#t319d1a)"/>
<rect class="bx" x="392" y="326" width="68" height="32" rx="5"/><text class="s" x="426" y="347" text-anchor="middle">text</text>
<rect class="bx" x="156" y="372" width="84" height="28" rx="5"/><text class="s" x="198" y="391" text-anchor="middle">text prompt</text>
<path class="ln" d="M240,386 H316 V358" marker-end="url(#t319d1a)"/>
<text class="s m" x="20" y="420">the image becomes a prefix of tokens</text>
</svg>
<figcaption>The three families differ in where the modalities meet: at one similarity score, inside one transformer, or through a connector into a language model.</figcaption>
</figure>

## How an image becomes tokens

A Transformer needs a sequence, so every model must first decide what a "visual token" is.

- **Regions** (classic VLP). An object detector proposes boxes; each box becomes a feature vector.
  VisualBERT and UNITER work this way. It costs a detector run and caps the model at the
  detector's vocabulary (ViLT's complaint).
- **Patches** (ViT-style). Split the image into a grid of fixed-size patches, project each patch
  linearly, add position embeddings. ViLT shows that this simple path is enough, and much faster.
  A 336-pixel image with 14-pixel patches gives 24×24 = **576** patch tokens before any pooling.
- **Pixels / variable resolution.** Donut reads the document image directly; Pix2Struct keeps a
  variable-resolution patch sequence so a tall screenshot is not squashed into a square, and
  renders the question onto the image itself.
- **Layout tokens.** For documents, text tokens carry 2-D box coordinates (x0, y0, x1, y1) in
  addition to words and patches (LayoutLMv3). The "modality" here is the page geometry.
- **Audio frames.** Whisper turns the waveform into a mel spectrogram, encodes it, and decodes
  text tokens; the same encoder-decoder template with a different front end.

The token count is the central engineering trade-off. More patches preserve detail (small text,
charts, handwriting) but consume context and attention compute; pooling or a connector reduces
the count at the price of losing fine detail.

## Objectives: what the model is trained to do

| Objective | Shape | Examples | What it buys |
|---|---|---|---|
| Contrastive | matched image-text pair is positive, in-batch pairs negative | CLIP, ALIGN, SigLIP, ImageBind | one shared embedding space; retrieval and zero-shot classification |
| Image-text matching | binary classifier over a pair, often with hard negatives | UNITER, ViLT | finer pair-level judgement than a dot product |
| Masked modelling | predict masked words / regions / patches | VisualBERT, UNITER, LayoutLMv3 | bidirectional context, grounding |
| Word-region alignment | match words to regions (optimal transport) | UNITER | explicit fine-grained alignment |
| Captioning / LM | predict the next text token from image + prefix | Donut, CoCa, BLIP-2, LLaVA | free-form generation |
| Instruction tuning | next-token loss on (image, instruction, answer) | LLaVA, Qwen-VL | following user requests, not just one task |
| Unified next-token | one vocabulary over text and image tokens | Chameleon | understanding *and* generation in one model |

The contrastive objective deserves a closer look because it is the workhorse of the field.
For a batch of N pairs, encode all images and all texts, L2-normalise, and multiply: you get an
N×N matrix of cosine similarities. The diagonal holds the true pairs; every off-diagonal cell is
a negative. The loss is the cross-entropy of each row (which text belongs to this image?) plus
each column (which image belongs to this text?), usually with a learned temperature.

<figure class="dg">
<svg viewBox="0 0 420 320" role="img" aria-label="A batch of four image-text pairs gives a four by four similarity matrix. Diagonal cells are matching pairs; every off-diagonal cell is a negative. Cross entropy is applied over rows and over columns.">
<defs><marker id="t319d2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Contrastive: N pairs give one N×N matrix</text>
<text class="s m" x="20" y="44">batch of 4 image-text pairs</text>
<text class="s m" x="80" y="62">T1</text><text class="s m" x="132" y="62">T2</text><text class="s m" x="184" y="62">T3</text><text class="s m" x="236" y="62">T4</text>
<text class="s m" x="70" y="94" text-anchor="end">I1</text>
<text class="s m" x="70" y="132" text-anchor="end">I2</text>
<text class="s m" x="70" y="170" text-anchor="end">I3</text>
<text class="s m" x="70" y="208" text-anchor="end">I4</text>
<rect class="bx" x="80" y="70" width="52" height="38"/><rect class="bx" x="132" y="70" width="52" height="38"/><rect class="bx" x="184" y="70" width="52" height="38"/><rect class="bx" x="236" y="70" width="52" height="38"/>
<rect class="bx" x="80" y="108" width="52" height="38"/><rect class="bx" x="132" y="108" width="52" height="38"/><rect class="bx" x="184" y="108" width="52" height="38"/><rect class="bx" x="236" y="108" width="52" height="38"/>
<rect class="bx" x="80" y="146" width="52" height="38"/><rect class="bx" x="132" y="146" width="52" height="38"/><rect class="bx" x="184" y="146" width="52" height="38"/><rect class="bx" x="236" y="146" width="52" height="38"/>
<rect class="bx" x="80" y="184" width="52" height="38"/><rect class="bx" x="132" y="184" width="52" height="38"/><rect class="bx" x="184" y="184" width="52" height="38"/><rect class="bx" x="236" y="184" width="52" height="38"/>
<rect class="bxo" x="80" y="70" width="52" height="38"/><rect class="bxo" x="132" y="108" width="52" height="38"/><rect class="bxo" x="184" y="146" width="52" height="38"/><rect class="bxo" x="236" y="184" width="52" height="38"/>
<text class="s ok" x="106" y="94" text-anchor="middle">✓</text><text class="s ok" x="158" y="132" text-anchor="middle">✓</text><text class="s ok" x="210" y="170" text-anchor="middle">✓</text><text class="s ok" x="262" y="208" text-anchor="middle">✓</text>
<text class="s m" x="106" y="132" text-anchor="middle">·</text><text class="s m" x="158" y="94" text-anchor="middle">·</text><text class="s m" x="210" y="94" text-anchor="middle">·</text><text class="s m" x="262" y="170" text-anchor="middle">·</text>
<path class="ln" d="M288,165 H320" marker-end="url(#t319d2a)"/>
<text class="s m" x="324" y="160">softmax</text><text class="s m" x="324" y="176">per row</text>
<path class="ln" d="M184,222 V254" marker-end="url(#t319d2a)"/>
<text class="s m" x="192" y="244">softmax per column</text>
<text class="s mono" x="20" y="286">L = ½[CE(scores, diag) + CE(scores.T, diag)]</text>
<text class="s m" x="20" y="308">every off-diagonal cell is a negative</text>
</svg>
<figcaption>Each batch builds its own negatives: the diagonal must win its row and its column. Bigger batches mean more negatives, which is why CLIP and ALIGN chase scale.</figcaption>
</figure>

Two flavours of the loss matter in practice. The softmax/InfoNCE form normalises over the whole batch, so it needs large batches to have enough negatives. SigLIP's sigmoid form scores each pair independently, so it neither needs all-gather of the full matrix nor collapses at small batch sizes, and it can push batch size much further (the paper tries up to one million, and finds 32k enough).

## Connectors: bridging the modality gap

A generative VLM must map a variable number of image tokens into a language model's embedding
space. The connector is where most architectural differences live:

- **Projection / MLP.** Pool the image features (or not) and pass them through a linear layer or
  a 2-layer MLP. LLaVA-1.5 shows this is surprisingly strong and data-efficient. Tokens stay
  numerous: 576 patches remain 576 tokens.
- **Query-based compression.** A small set of learned queries attends to the image tokens
  (Q-Former in BLIP-2; Perceiver-style resampling). The LLM sees a short, fixed-length summary,
  which is cheaper but lossy.
- **Cross-attention.** Keep the image tokens as keys/values and insert cross-attention layers
  into the language model (Flamingo). Text generation can look at the image at every layer
  without spending context positions on all patches.
- **Deep fusion.** Train modality-specific parameters inside the attention and FFN layers
  (CogVLM's visual expert), so vision and language interact at depth rather than only at the
  input.
- **Early fusion.** Tokenise images and text into one stream and train one next-token model
  (Chameleon); no connector at all, but image tokenisation and generation become the hard part.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A 24 by 24 grid of 576 patch tokens enters one of three connectors: an MLP that keeps 576 tokens, a Q-Former that compresses to a few learned queries, or a visual expert that adds deep layers. The result is context for the language model.">
<defs><marker id="t319d3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The connector decides the token bill</text>
<text class="s m" x="20" y="44">CLIP-ViT-L/14 at 336 px: 24×24 patches</text>
<rect class="bx" x="24" y="58" width="13" height="13"/><rect class="bx" x="38" y="58" width="13" height="13"/><rect class="bx" x="52" y="58" width="13" height="13"/><rect class="bx" x="66" y="58" width="13" height="13"/><rect class="bx" x="80" y="58" width="13" height="13"/><rect class="bx" x="94" y="58" width="13" height="13"/>
<rect class="bx" x="24" y="72" width="13" height="13"/><rect class="bx" x="38" y="72" width="13" height="13"/><rect class="bx" x="52" y="72" width="13" height="13"/><rect class="bx" x="66" y="72" width="13" height="13"/><rect class="bx" x="80" y="72" width="13" height="13"/><rect class="bx" x="94" y="72" width="13" height="13"/>
<rect class="bx" x="24" y="86" width="13" height="13"/><rect class="bx" x="38" y="86" width="13" height="13"/><rect class="bx" x="52" y="86" width="13" height="13"/><rect class="bx" x="66" y="86" width="13" height="13"/><rect class="bx" x="80" y="86" width="13" height="13"/><rect class="bx" x="94" y="86" width="13" height="13"/>
<rect class="bx" x="24" y="100" width="13" height="13"/><rect class="bx" x="38" y="100" width="13" height="13"/><rect class="bx" x="52" y="100" width="13" height="13"/><rect class="bx" x="66" y="100" width="13" height="13"/><rect class="bx" x="80" y="100" width="13" height="13"/><rect class="bx" x="94" y="100" width="13" height="13"/>
<rect class="bx" x="24" y="114" width="13" height="13"/><rect class="bx" x="38" y="114" width="13" height="13"/><rect class="bx" x="52" y="114" width="13" height="13"/><rect class="bx" x="66" y="114" width="13" height="13"/><rect class="bx" x="80" y="114" width="13" height="13"/><rect class="bx" x="94" y="114" width="13" height="13"/>
<rect class="bx" x="24" y="128" width="13" height="13"/><rect class="bx" x="38" y="128" width="13" height="13"/><rect class="bx" x="52" y="128" width="13" height="13"/><rect class="bx" x="66" y="128" width="13" height="13"/><rect class="bx" x="80" y="128" width="13" height="13"/><rect class="bx" x="94" y="128" width="13" height="13"/>
<text class="s m" x="24" y="164">576 patch tokens</text>
<path class="ln" d="M120,105 H154" marker-end="url(#t319d3a)"/>
<rect class="bxa" x="160" y="50" width="146" height="42" rx="5"/><text class="s" x="233" y="68" text-anchor="middle">MLP (LLaVA)</text><text class="s m" x="233" y="84" text-anchor="middle">576 tokens stay 576</text>
<rect class="bxa" x="160" y="106" width="146" height="42" rx="5"/><text class="s" x="233" y="124" text-anchor="middle">Q-Former (BLIP-2)</text><text class="s m" x="233" y="140" text-anchor="middle">compress to few queries</text>
<rect class="bxa" x="160" y="162" width="146" height="42" rx="5"/><text class="s" x="233" y="180" text-anchor="middle">visual expert (CogVLM)</text><text class="s m" x="233" y="196" text-anchor="middle">extra weights per layer</text>
<path class="ln" d="M306,71 H340" marker-end="url(#t319d3a)"/>
<path class="ln" d="M306,127 H340" marker-end="url(#t319d3a)"/>
<path class="ln" d="M306,183 H340" marker-end="url(#t319d3a)"/>
<rect class="bxo" x="346" y="50" width="114" height="154" rx="5"/><text class="s" x="403" y="118" text-anchor="middle">LLM context</text><text class="s m" x="403" y="136" text-anchor="middle">and compute</text>
<text class="s m" x="20" y="232">more tokens = more context spent; connectors trade detail for cost</text>
<text class="s m" x="20" y="252">the patch arithmetic is 336 / 14 = 24 per side</text>
</svg>
<figcaption>Same image, three bills: an MLP keeps all 576 patch tokens, a Q-Former compresses them to a few queries, and a visual expert adds depth instead of shortening the sequence.</figcaption>
</figure>

## Tasks, benchmarks and scoring

Multimodal NLP inherits NLP's task map and adds a visual condition:

- **Retrieval / matching** (image→text, text→image): scored with Recall@k on Flickr30K and
  MSCOCO. This is the natural home of dual encoders.
- **Captioning**: generate a description; scored with n-gram and semantic metrics (BLEU,
  METEOR, CIDEr, SPICE). Show, Attend and Tell established the attention-decoder baseline on
  Flickr8k/Flickr30k/MSCOCO.
- **Visual question answering (VQA)**: given image + question, produce an answer. The original
  VQA dataset has **~0.25M images, ~0.76M questions and ~10M answers**; because answers are
  short, accuracy is the usual metric. Flamingo, BLIP-2 and LLaVA all report VQAv2 numbers.
- **Zero-shot classification**: turn labels into prompts and pick the closest text embedding;
  reported as ImageNet top-1 (CLIP, SigLIP, CoCa).
- **Document understanding**: form/receipt parsing, document VQA, layout analysis, image
  classification (LayoutLMv3, Donut, Pix2Struct).
- **Grounding**: point at the box or region described by text (Qwen-VL, CogVLM, RefCOCO-family).
- **Generation**: captioning and, for unified models, image generation; Chameleon evaluates
  both, including long-form mixed-modal output judged by humans.

One caution: VQA and captioning scores are sensitive to answer normalisation, candidate sets
and metric choice, so numbers from different papers are not always comparable even on the same
benchmark.

## Documents and layout

The document case is multimodal NLP at its most practical: a PDF page is an image, a set of
words, and a layout. Three strategies:

1. **OCR first, then understand.** Run an OCR engine, feed words + boxes + image to a model.
   LayoutLMv3 is the canonical pretrained model; it handles text-centric and image-centric tasks
   with one architecture.
2. **OCR-free, image to text.** Donut reads the page image and decodes the target sequence
   (a form's JSON, a receipt's total) directly, removing the OCR dependency and its error
   propagation.
3. **Screenshot parsing.** Pix2Struct treats the rendered page as the input and the underlying
   HTML as the target, with the question drawn onto the image.

TrOCR is the OCR building block in the middle: an image Transformer plus a pretrained text
Transformer generate wordpieces, replacing CNN+RNN+external language model with one end-to-end
model.

## Speech and other modalities

The same pattern repeats for audio. Whisper's encoder consumes a mel spectrogram and its decoder
generates text tokens, trained on 680k hours of weakly supervised transcripts. The NLP content
(tokenisation, decoding, sequence loss) is unchanged; only the front end differs. Topic 321
covers speech-text integration in detail. ImageBind goes further and binds six modalities into
one embedding space using image-paired data as the anchor, which is the any-to-any version of
the same idea.

## Multimodal LLMs and instruction tuning

The modern recipe is:

1. **Pretrain the alignment** between a vision encoder and a language model (contrastive,
   matching, or captioning).
2. **Connect** with a projection, Q-Former or cross-attention.
3. **Instruction-tune** on (image, instruction, response) triples, often generated by a stronger
   model (LLaVA uses GPT-4 text-only to synthesise multimodal instructions).
4. **Evaluate** on held-out VQA, captioning, document and chat benchmarks, plus human preference.

The lineage shows a steady shift of trainable parameters: UNITER trained the whole fusion stack;
BLIP-2 trains only the Q-Former on top of two frozen giants; LLaVA trains a small MLP plus the
LLM; CogVLM adds a visual expert; Chameleon trains everything jointly from scratch. There is no
free lunch: frozen models are cheap and preserve language ability, but the connector may throw
away detail; fully trained models can generate images but are expensive and need careful data
curation.

## Where this meets 09 Computer Vision

The two parts share the Transformer but split the labour:

- **From computer vision:** the image encoder (CNN or ViT), patchification, detection regions,
  segmentation, data augmentation, contrastive pretraining of visual representations, and
  diffusion for image generation. Part 07's representation-learning topics (self-supervised →
  language-supervised CLIP family → foundation-model paradigm) are the visual half of what this
  page uses.
- **From NLP:** tokenisation, attention as sequence mixing, masked language modelling, sequence
  decoding, instruction tuning, and the habit of measuring on held-out benchmarks.
- **The seam:** a vision encoder produces continuous features; an LLM expects discrete
  embeddings. Every connector in this page is a different answer to that mismatch.

If you want to go deeper on ViTs, detection, segmentation or diffusion, read **09 Computer
Vision** next; this topic deliberately stops at the multimodal interface.

## Pitfalls

- **Hallucinated text.** A VLM can answer from language priors without looking; grounding
  objectives and evaluation on counterfactual images help.
- **Resolution is information.** Small text in a document disappears at 224 px; variable
  resolution and tiling exist for this reason.
- **OCR errors propagate** in OCR-first pipelines (Donut's motivation).
- **Benchmark leakage.** Web-scale pretraining may already contain the test images and captions;
  zero-shot claims need care.
- **Token cost.** Image tokens are context; a 576-token image is ~576 words of budget per image
  per turn.
- **Metric mismatch.** VQA accuracy, CIDEr and human judgement measure different things;
  compare only within a benchmark definition.

## Timeline

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Timeline of multimodal NLP from 2015 to 2024: Show Attend and Tell; VisualBERT and UNITER; CLIP, ALIGN, ViLT, TrOCR, Donut; Flamingo, CoCa, Pix2Struct, LayoutLMv3; BLIP-2, LLaVA, SigLIP, Qwen-VL, CogVLM; Chameleon and LLaVA-1.5.">
<text class="h" x="20" y="22">Lineage: captioning to multimodal LLMs</text>
<path class="gr" d="M90,50 V320"/>
<rect class="bxa" x="84" y="58" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="69" text-anchor="end">2015</text>
<rect class="bx" x="112" y="52" width="340" height="30" rx="5"/><text class="s" x="122" y="72">Show, Attend and Tell: attention captioning</text>
<rect class="bxa" x="84" y="103" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="114" text-anchor="end">2019</text>
<rect class="bx" x="112" y="97" width="340" height="30" rx="5"/><text class="s" x="122" y="117">VisualBERT · UNITER: fusion encoders</text>
<rect class="bxa" x="84" y="148" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="159" text-anchor="end">2021</text>
<rect class="bx" x="112" y="142" width="340" height="30" rx="5"/><text class="s" x="122" y="162">CLIP · ALIGN · ViLT · TrOCR · Donut</text>
<rect class="bxa" x="84" y="193" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="204" text-anchor="end">2022</text>
<rect class="bx" x="112" y="187" width="340" height="30" rx="5"/><text class="s" x="122" y="207">Flamingo · CoCa · Pix2Struct · LayoutLMv3</text>
<rect class="bxa" x="84" y="238" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="249" text-anchor="end">2023</text>
<rect class="bx" x="112" y="232" width="340" height="30" rx="5"/><text class="s" x="122" y="252">BLIP-2 · LLaVA · SigLIP · Qwen-VL · CogVLM</text>
<rect class="bxa" x="84" y="283" width="12" height="12" rx="6"/>
<text class="s m" x="76" y="294" text-anchor="end">2024</text>
<rect class="bx" x="112" y="277" width="340" height="30" rx="5"/><text class="s" x="122" y="297">Chameleon · LLaVA-1.5</text>
<text class="s m" x="20" y="330">dates are arXiv first-post years</text>
</svg>
<figcaption>The field moves from task-specific captioning, through pretrained fusion encoders, to contrastive alignment and finally to instruction-tuned multimodal LLMs.</figcaption>
</figure>

## Numbers that matter

| Work | Bridge | Scale / data | Headline claim |
|---|---|---|---|
| CLIP | dual encoder | 400M image-text pairs | zero-shot ≈ ResNet-50 on ImageNet |
| ALIGN | dual encoder | 1B+ noisy alt-text pairs | SOTA Flickr30K / MSCOCO retrieval |
| SigLIP | dual encoder | batch up to 1M | 84.5% ImageNet zero-shot, 4 TPUv4, 2 days |
| ViLT | fusion | patch projection | up to tens of times faster than region VLP |
| UNITER | fusion | 4 image-text datasets | SOTA on 6 vision-language tasks |
| LayoutLMv3 | document fusion | words + boxes + patches | SOTA on text- and image-centric document tasks |
| Flamingo | generative | interleaved web corpora | few-shot SOTA, beats heavily fine-tuned models |
| BLIP-2 | Q-Former | frozen encoder + frozen LLM | +8.7% zero-shot VQAv2 vs Flamingo-80B, 54× fewer trainable params |
| LLaVA | MLP | GPT-4 instruction data | 85.1% relative to GPT-4; 92.53% ScienceQA |
| LLaVA-1.5 | MLP | 1.2M public examples | SOTA on 11 benchmarks, ~1 day on 8×A100 |
| Qwen-VL | receptor + interface | 3-stage training | grounding and text reading |
| CogVLM | visual expert | 17B | SOTA on 10 cross-modal benchmarks |
| Chameleon | early fusion | token mixed-modal | understands and generates text and images |
| Whisper | speech encoder-decoder | 680k hours | zero-shot near human robustness |

## Sources

1. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021. https://arxiv.org/abs/2103.00020
2. Jia et al., *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision* (ALIGN), 2021. https://arxiv.org/abs/2102.05918
3. Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), 2023. https://arxiv.org/abs/2303.15343
4. Kim et al., *ViLT: Vision-and-Language Transformer Without Convolution or Region Supervision*, 2021. https://arxiv.org/abs/2102.03334
5. Li et al., *VisualBERT: A Simple and Performant Baseline for Vision and Language*, 2019. https://arxiv.org/abs/1908.03557
6. Chen et al., *UNITER: UNiversal Image-TExt Representation Learning*, 2019. https://arxiv.org/abs/1909.11740
7. Huang et al., *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*, 2022. https://arxiv.org/abs/2204.08387
8. Kim et al., *OCR-free Document Understanding Transformer* (Donut), 2021. https://arxiv.org/abs/2111.15664
9. Lee et al., *Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding*, 2022. https://arxiv.org/abs/2210.03347
10. Alayrac et al., *Flamingo: a Visual Language Model for Few-Shot Learning*, 2022. https://arxiv.org/abs/2204.14198
11. Li et al., *BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models*, 2023. https://arxiv.org/abs/2301.12597
12. Liu et al., *Visual Instruction Tuning* (LLaVA), 2023. https://arxiv.org/abs/2304.08485
13. Liu et al., *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5), 2023. https://arxiv.org/abs/2310.03744
14. Bai et al., *Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond*, 2023. https://arxiv.org/abs/2308.12966
15. Wang et al., *CogVLM: Visual Expert for Pretrained Language Models*, 2023. https://arxiv.org/abs/2311.03079
16. Chameleon Team, *Chameleon: Mixed-Modal Early-Fusion Foundation Models*, 2024. https://arxiv.org/abs/2405.09818
17. Yu et al., *CoCa: Contrastive Captioners are Image-Text Foundation Models*, 2022. https://arxiv.org/abs/2205.01917
18. Singh et al., *FLAVA: A Foundational Language And Vision Alignment Model*, 2021. https://arxiv.org/abs/2112.04482
19. Girdhar et al., *ImageBind: One Embedding Space To Bind Them All*, 2023. https://arxiv.org/abs/2305.05665
20. Jaegle et al., *Perceiver IO: A General Architecture for Structured Inputs & Outputs*, 2021. https://arxiv.org/abs/2107.14795
21. Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper), 2022. https://arxiv.org/abs/2212.04356
22. Xu et al., *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*, 2015. https://arxiv.org/abs/1502.03044
23. Agrawal et al., *VQA: Visual Question Answering*, 2015. https://arxiv.org/abs/1505.00468
24. Li et al., *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models*, 2021. https://arxiv.org/abs/2109.10282
