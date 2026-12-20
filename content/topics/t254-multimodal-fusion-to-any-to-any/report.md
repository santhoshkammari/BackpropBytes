# 254 — Multimodal: fusion → contrastive → LLM-bridged → any-to-any

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Four generations of one question: **where do two modalities meet?**

- **Fusion** (2019): in a joint encoder. Image regions and text tokens are mixed inside one transformer, or exchanged through co-attention.
- **Contrastive** (2021): at the output embedding. Two towers never meet during the forward pass; they are pulled together by a loss on their final vectors.
- **LLM-bridged** (2022–23): inside the language model's context. An image is compressed into a handful of tokens and dropped into the prompt of a frozen or lightly tuned LLM.
- **Any-to-any** (2024–): in one shared token sequence. Text, image, audio and more are all tokens in one vocabulary, and the same transformer reads and writes them.

Each step keeps the previous idea but moves the meeting point deeper into the model. The through-line is the same trade-off: earlier interaction buys richer understanding at the cost of compute and training difficulty; later interaction buys modularity and cheap training at the cost of fine-grained cross-modal detail.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Three fusion styles. Early fusion concatenates image and text tokens before one transformer. Late fusion runs one encoder per modality and combines only their outputs. Cross-attention fusion keeps separate streams but lets the language model attend to image features as keys and values.">
<defs><marker id="r254a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where do the modalities meet?</text>
<text class="s m" x="20" y="48">early fusion</text>
<rect class="bxa" x="20" y="56" width="88" height="26" rx="4"/>
<text class="s" x="64" y="73" text-anchor="middle">image tokens</text>
<rect class="bxa" x="116" y="56" width="80" height="26" rx="4"/>
<text class="s" x="156" y="73" text-anchor="middle">text tokens</text>
<path class="ln" d="M196,69 H226" marker-end="url(#r254a)"/>
<rect class="bx" x="228" y="56" width="112" height="26" rx="4"/>
<text class="s" x="284" y="73" text-anchor="middle">one transformer</text>
<path class="ln" d="M340,69 H368" marker-end="url(#r254a)"/>
<text class="s mono" x="374" y="73">out</text>
<text class="s m" x="20" y="118">late fusion</text>
<rect class="bx" x="20" y="126" width="72" height="26" rx="4"/>
<text class="s" x="56" y="143" text-anchor="middle">image</text>
<rect class="bx" x="120" y="126" width="96" height="26" rx="4"/>
<text class="s" x="168" y="143" text-anchor="middle">encoder A</text>
<rect class="bx" x="20" y="160" width="72" height="26" rx="4"/>
<text class="s" x="56" y="177" text-anchor="middle">text</text>
<rect class="bx" x="120" y="160" width="96" height="26" rx="4"/>
<text class="s" x="168" y="177" text-anchor="middle">encoder B</text>
<path class="ln" d="M92,139 H118" marker-end="url(#r254a)"/>
<path class="ln" d="M92,173 H118" marker-end="url(#r254a)"/>
<rect class="bxo" x="300" y="126" width="110" height="60" rx="4"/>
<text class="s" x="355" y="151" text-anchor="middle">compare /</text>
<text class="s" x="355" y="167" text-anchor="middle">combine</text>
<path class="ln" d="M216,139 H298" marker-end="url(#r254a)"/>
<path class="ln" d="M216,173 H298" marker-end="url(#r254a)"/>
<path class="ln" d="M410,156 H428" marker-end="url(#r254a)"/>
<text class="s mono" x="434" y="160">out</text>
<text class="s m" x="20" y="222">cross-attention fusion</text>
<rect class="bx" x="20" y="230" width="72" height="26" rx="4"/>
<text class="s" x="56" y="247" text-anchor="middle">image</text>
<rect class="bx" x="120" y="230" width="110" height="26" rx="4"/>
<text class="s" x="175" y="247" text-anchor="middle">vision encoder</text>
<rect class="bxa" x="260" y="230" width="70" height="26" rx="4"/>
<text class="s" x="295" y="247" text-anchor="middle">K, V</text>
<path class="ln" d="M92,243 H118" marker-end="url(#r254a)"/>
<path class="ln" d="M230,243 H258" marker-end="url(#r254a)"/>
<rect class="bx" x="20" y="280" width="72" height="26" rx="4"/>
<text class="s" x="56" y="297" text-anchor="middle">text</text>
<path class="ln" d="M92,293 H118" marker-end="url(#r254a)"/>
<rect class="bxw" x="120" y="272" width="180" height="44" rx="4"/>
<text class="s" x="210" y="290" text-anchor="middle">LLM block with</text>
<text class="s" x="210" y="306" text-anchor="middle">cross-attention</text>
<path class="la" d="M330,256 V272 H302" marker-end="url(#r254a)"/>
<path class="ln" d="M300,293 H330" marker-end="url(#r254a)"/>
<text class="s mono" x="336" y="297">out</text>
</svg>
<figcaption>The meeting point moves: from the input stream, to the output score, to a cross-attention layer inside the language model.</figcaption>
</figure>

## Why multimodality at all

A **modality** is the way something is experienced or expressed: pixels, sound pressure, words, touch, depth, heat. The multimodal ML survey defines a problem as multimodal when it includes multiple such modalities, and points out that most real phenomena are multimodal even when a benchmark only gives us one channel ([Baltrušaitis et al., 2017](https://arxiv.org/abs/1705.09406)).

Two separate motivations get conflated:

1. **More signal per decision.** Extra views are redundant or complementary. A video has frames and audio; a document has text and layout; a medical record has scans and notes. Hearing the speaker's voice disambiguates a transcript; seeing the slide disambiguates a meeting.
2. **A better interface.** If the model can speak language, every other modality can be addressed in words: "describe this chart", "what did she say", "is the dog left of the tree". Text is the cheapest query language we have.

The hard part is that the signals are not even the same kind of object. Text is discrete and symbolic, an image is a dense continuous grid, audio is a 16 kHz waveform. Nothing can attend to anything until each signal has been turned into a sequence of vectors. That is the whole game.

## One shared language

There are three different "shared languages" in the literature, and it helps to keep them apart.

- **Natural language as supervision.** CLIP learns from 400 million raw image-text pairs instead of fixed labels, so the label space is open-ended: any concept you can describe is a class ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)). Text is not a modality to be fused; it is the teacher.
- **A shared embedding space.** CLIP maps images and captions to one normalized vector space, so a dot product is a similarity. ImageBind takes this further: bind audio, depth, thermal and IMU to the *image* embedding, and text comes along for free because image and text are already aligned ([Girdhar et al., 2023](https://arxiv.org/abs/2305.05665)).
- **A shared token vocabulary.** Chameleon and Emu3 put image tokens and text tokens in one sequence and train one transformer on the mixture ([Chameleon, 2024](https://arxiv.org/abs/2405.09818); [Emu3, 2024](https://arxiv.org/abs/2409.18869)). Language is no longer the teacher; it is just one more token type.

One caveat worth keeping: a shared space is not a solved space. The **modality gap** paper shows that image and text embeddings in CLIP-like models sit in separate regions of the sphere, "at arm's length", and that this geometry survives training ([Liang et al., 2022](https://arxiv.org/abs/2203.02053)). Alignment means the *relative* geometry lines up, not that the two modalities occupy the same neighbourhood.

## Modality encoders

Every pipeline starts by turning each signal into tokens of a common width `d`.

**Images.** The Vision Transformer is the canonical encoder: cut the image into fixed patches (16×16 pixels), flatten each patch, apply a linear projection, add position embeddings and a `[CLS]` token, and treat the result exactly like a sequence of words ([Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)). A 224×224 image with 16×16 patches gives 14×14 = 196 patches, plus the CLS token = 197 tokens. With 14×14 patches it gives 16×16 = 256 tokens. Patch size is the resolution knob: smaller patches mean more tokens and more detail, which is why later VLMs moved to 336 px and dynamic resolution.

**Audio.** Two families:
- Spectrogram + transformer. Whisper resamples audio to 16 kHz, computes an 80-channel log-magnitude Mel spectrogram on 25 ms windows with a 10 ms stride, and feeds 30-second segments to an encoder-decoder transformer trained on 680,000 hours of multilingual audio ([Radford et al., 2022](https://arxiv.org/abs/2212.04356)).
- Raw waveform + self-supervision. wav2vec 2.0 masks the speech input in the latent space and solves a contrastive task over quantized latents, then fine-tunes with CTC ([Baevski et al., 2020](https://arxiv.org/abs/2006.11477)).

**Discrete tokenizers.** An encoder does not have to stay continuous. VQ-VAE learns a codebook and snaps each vector to its nearest code ([van den Oord et al., 2017](https://arxiv.org/abs/1711.00937)). That is what lets a transformer *generate* images: Emu3 encodes a 512×512 image (or a 4-frame video clip) into 4,096 tokens from a 32,768-entry codebook, with 8×8 spatial compression, and trains next-token prediction on text and image tokens together ([Emu3, 2024](https://arxiv.org/abs/2409.18869)). Chameleon's tokenizer uses an 8,192-entry image codebook folded into a 65,536-token BPE vocabulary ([Chameleon, 2024](https://arxiv.org/abs/2405.09818)).

**Text.** Byte-pair encoding plus an embedding table. CLIP's text tower is 63M parameters: 12 layers, 512 wide, 8 heads, a 49,152-token BPE vocabulary and a 76-token context limit ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)).

The encoder is also a decision about **what to freeze**. Flamingo freezes both the vision encoder and the language model and trains only the bridge ([Alayrac et al., 2022](https://arxiv.org/abs/2204.14198)). LLaVA freezes the CLIP encoder and trains a projection plus the LLM ([Liu et al., 2023](https://arxiv.org/abs/2304.08485)). Chameleon trains everything from scratch on mixed-modal data. Freezing buys stability and reuses pretrained quality; joint training buys tighter alignment.

## Fusion: early, late, cross-attention

The classical taxonomy is early (feature-level), late (decision-level) and hybrid/intermediate fusion ([Baltrušaitis et al., 2017](https://arxiv.org/abs/1705.09406)).

### Early fusion

Concatenate the modality features (or tokens) and run one network over the result. VisualBERT is the clean text-image example: region embeddings and text embeddings go into one stack of transformer layers, and self-attention implicitly aligns words with image regions ([Li et al., 2019](https://arxiv.org/abs/1908.03557)). Fuyu-8B pushes the idea to its limit: there is no image encoder at all, image patches are linearly projected into the first decoder layer, bypassing the embedding lookup, and the decoder is just a causal transformer over the mixed sequence ([Adept, Fuyu-8B model card](https://huggingface.co/adept/fuyu-8b)).

Modern token-based any-to-any models are early-fusion models: Chameleon is "early-fusion token-based" and generates images and text in arbitrary interleaved order from one transformer ([Chameleon, 2024](https://arxiv.org/abs/2405.09818)).

- **Wins:** interaction from the first layer; one model; no information bottleneck between encoders; naturally handles interleaved input.
- **Costs:** quadratic attention over the combined sequence; the modalities must already share a width; training is unstable at scale (Chameleon needed QK-Norm and dropout to stop divergence); and a pretrained language model cannot be reused untouched.

### Late fusion

Each modality gets its own encoder and the combination happens at the end: a score, a concatenated embedding, an ensemble.

CLIP and SigLIP are late-fusion models in the strict sense: an image tower and a text tower, and the only interaction is the dot product of their final embeddings ([Radford et al., 2021](https://arxiv.org/abs/2103.00020); [Zhai et al., 2023](https://arxiv.org/abs/2303.15343)). ImageBind is late fusion across six modalities: each has an encoder, and the loss pulls their embeddings toward the image embedding ([Girdhar et al., 2023](https://arxiv.org/abs/2305.05665)).

- **Wins:** each tower can be pretrained, swapped and cached independently; embeddings are indexable (retrieval, zero-shot classifiers); training is stable and parallel.
- **Costs:** no fine-grained interaction. The image vector must summarize everything a caption might ask, which is exactly where CLIP-style models are weak (counting, spatial relations, fine-grained attributes).

### Cross-attention (intermediate) fusion

Keep separate streams but let them exchange information at chosen layers.

- **ViLBERT** runs two parallel streams and exchanges them through *co-attentional transformer layers*, with queries from one modality attending to keys/values of the other ([Lu et al., 2019](https://arxiv.org/abs/1908.02265)).
- **LXMERT** has three encoders: an object-relationship encoder, a language encoder and a cross-modality encoder ([Tan & Bansal, 2019](https://arxiv.org/abs/1908.07490)).
- **Perceiver** generalizes it: a small set of latent vectors cross-attends to an arbitrarily large input byte array, then the latents self-attend. Cost becomes O(M·N) instead of O(N²), with M latents and N inputs ([Jaegle et al., 2021](https://arxiv.org/abs/2103.03206)).
- **Flamingo** inserts gated cross-attention layers into a frozen language model, where the queries are language tokens and keys/values are visual tokens ([Alayrac et al., 2022](https://arxiv.org/abs/2204.14198)).

- **Wins:** compute is decoupled from input size; pretrained encoders and LMs stay usable; the bottleneck can be tuned.
- **Costs:** a bottleneck loses detail; alignment layers must be trained; the two streams can drift apart.

| | Where it combines | Example | Strength | Weakness |
|---|---|---|---|---|
| Early | input tokens | VisualBERT, Fuyu, Chameleon | deepest interaction | cost, instability |
| Late | output embeddings | CLIP, SigLIP, ImageBind | modular, cacheable, cheap | no fine-grained detail |
| Cross-attention | middle layers | ViLBERT, Perceiver, Flamingo | controlled cost, reuses pretrained parts | bottleneck, extra training |

## CLIP: image-text alignment

CLIP's architecture is almost embarrassingly simple. An image encoder (ResNet or ViT) and a text encoder (a 63M-parameter transformer) each produce a vector. Both are projected to the same dimension and L2-normalized. Similarity is the cosine, scaled by a learnable temperature τ. There is no fusion, no decoder, no cross-attention.

The training objective is where the magic is. For a batch of N image-text pairs:

1. Compute the N×N matrix of cosine similarities.
2. The diagonal holds the real pairs; every off-diagonal cell is a negative.
3. Apply a softmax over each row (image → which text?) and each column (text → which image?).
4. Take the symmetric cross-entropy: `L = ½(CE(S, y) + CE(Sᵀ, y))` with `S_ij = z_i^I · z_j^T / τ` and `y = [0, 1, …, N-1]`.

This is the **InfoNCE** loss: one positive per anchor, N−1 negatives, and a softmax that forces the positive to stand out. CLIP cites the multi-class N-pair loss and the InfoNCE lineage explicitly ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748); [Radford et al., 2021](https://arxiv.org/abs/2103.00020)).

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="CLIP training. Four images and four captions become four by four normalized embeddings. Their dot products form a four by four similarity matrix: the diagonal cells are the four real pairs and the twelve off-diagonal cells are negatives. Softmax runs along each row and each column, and the loss is the average of the two cross-entropies.">
<defs><marker id="r254b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">CLIP: the batch is the classification problem</text>
<rect class="bxa" x="20" y="40" width="100" height="30" rx="4"/>
<text class="s" x="70" y="59" text-anchor="middle">image encoder</text>
<rect class="bxa" x="20" y="86" width="100" height="30" rx="4"/>
<text class="s" x="70" y="105" text-anchor="middle">text encoder</text>
<rect class="bx" x="146" y="40" width="86" height="30" rx="4"/>
<text class="s mono" x="189" y="59" text-anchor="middle">N × D</text>
<rect class="bx" x="146" y="86" width="86" height="30" rx="4"/>
<text class="s mono" x="189" y="105" text-anchor="middle">N × D</text>
<path class="ln" d="M120,55 H144" marker-end="url(#r254b)"/>
<path class="ln" d="M120,101 H144" marker-end="url(#r254b)"/>
<text class="s m" x="189" y="130" text-anchor="middle">L2 normalize each row</text>
<path class="ln" d="M232,101 H270 V76" marker-end="url(#r254b)"/>
<text class="s m" x="290" y="84">dot product</text>
<text class="s m" x="290" y="100">× temperature</text>
<text class="mono" x="20" y="166">S = (I / ||I||) · (T / ||T||)</text>
<text class="s m" x="20" y="186">N = 4 shown; CLIP trains on 32,768 pairs</text>
<rect class="bxo" x="64" y="206" width="32" height="32"/>
<rect class="bx" x="96" y="206" width="32" height="32"/>
<rect class="bx" x="128" y="206" width="32" height="32"/>
<rect class="bx" x="160" y="206" width="32" height="32"/>
<rect class="bx" x="64" y="238" width="32" height="32"/>
<rect class="bxo" x="96" y="238" width="32" height="32"/>
<rect class="bx" x="128" y="238" width="32" height="32"/>
<rect class="bx" x="160" y="238" width="32" height="32"/>
<rect class="bx" x="64" y="270" width="32" height="32"/>
<rect class="bx" x="96" y="270" width="32" height="32"/>
<rect class="bxo" x="128" y="270" width="32" height="32"/>
<rect class="bx" x="160" y="270" width="32" height="32"/>
<rect class="bx" x="64" y="302" width="32" height="32"/>
<rect class="bx" x="96" y="302" width="32" height="32"/>
<rect class="bx" x="128" y="302" width="32" height="32"/>
<rect class="bxo" x="160" y="302" width="32" height="32"/>
<text class="s m" x="58" y="226" text-anchor="end">i0</text>
<text class="s m" x="58" y="258" text-anchor="end">i1</text>
<text class="s m" x="58" y="290" text-anchor="end">i2</text>
<text class="s m" x="58" y="322" text-anchor="end">i3</text>
<text class="s m" x="80" y="352" text-anchor="middle">t0</text>
<text class="s m" x="112" y="352" text-anchor="middle">t1</text>
<text class="s m" x="144" y="352" text-anchor="middle">t2</text>
<text class="s m" x="176" y="352" text-anchor="middle">t3</text>
<text class="s m" x="20" y="372">i = image, t = text</text>
<path class="la" d="M200,222 H320" marker-end="url(#r254b)"/>
<text class="s ac" x="200" y="214">softmax each row</text>
<path class="la" d="M200,300 H320" marker-end="url(#r254b)"/>
<text class="s ac" x="200" y="292">softmax each column</text>
<text class="s m" x="200" y="330">green = positive pair</text>
<text class="s m" x="200" y="348">12 negatives here,</text>
<text class="s m" x="200" y="364">N − 1 per anchor</text>
</svg>
<figcaption>Every row and column is a classification over N options; the batch supplies the negatives, so batch size is a hyperparameter of the loss.</figcaption>
</figure>

Three consequences fall out of this design:

- **Batch size is the number of negatives.** CLIP trains with a batch of 32,768 and a temperature initialized to the equivalent of 0.07, clipped so logits never exceed 100 ([Radford et al., 2021](https://arxiv.org/abs/2103.00020)). More negatives make the task harder and the representation better, up to a point.
- **Zero-shot classification is free.** The text encoder is a hypernetwork: feed it "a photo of a dog" and it emits the weights of a linear classifier. CLIP notes that its prediction layer is exactly multinomial logistic regression with L2-normalized inputs, L2-normalized weights, no bias and temperature scaling. Prompt engineering and prompt ensembling add almost 5 points on average across 36 datasets, at no training cost.
- **Alignment is not understanding.** CLIP reaches 76.2% zero-shot on ImageNet, matching the original ResNet-50 without any of its 1.28M training labels. But it gets 88% on MNIST, worse than logistic regression on raw pixels, and it is weak at counting, fine-grained species and abstract tasks. It also cannot generate: the text tower produces a vector, not a sentence.

### SigLIP: replace the softmax with a sigmoid

The softmax couples every pair in the batch, so the loss depends on a global normalization. SigLIP makes each pair an independent binary decision ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343)):

`L = −Σ_ij log σ(y_ij · (t · z_i·z_j + b))`, with `y_ij = +1` on the diagonal and `−1` everywhere else, `t = exp(t')` a learnable temperature and `b` a learnable bias, initialized at `t' = 10` and `b = −10`.

Because there is no normalization across the batch, the loss decouples from batch size: the benefits of growing the batch diminish quickly, and 32k is already sufficient, though batches up to one million were studied. A chunked implementation avoids materializing the full matrix. With Locked-image Tuning on just four TPUv4 chips, SigLiT reaches 84.5% ImageNet zero-shot in two days. SigLIP 2 later folds captioning, self-distillation and dense-feature objectives into the same encoder family ([Tschannen et al., 2025](https://arxiv.org/abs/2502.14786)). This is why SigLIP is now the default vision tower in many open VLMs.

### Contrastive or generative?

| | Contrastive (CLIP, SigLIP) | Generative (captioning, BLIP, LLaVA) |
|---|---|---|
| Objective | pull matching pairs together, push others apart | maximize likelihood of the answer text |
| Output | an embedding | text (or tokens) |
| Strength | retrieval, zero-shot, cheap, indexable | open-ended answers, VQA, captioning |
| Weakness | cannot write, weak composition | expensive, needs a decoder, can hallucinate |

The two are not rivals. BLIP trains all three objectives at once: image-text contrastive (ITC), image-text matching (ITM) and image-conditioned generation (ITG) ([Li et al., 2022](https://arxiv.org/abs/2201.12086)). CoCa puts a contrastive loss on the unimodal text embeddings and a captioning loss on the multimodal decoder outputs in one encoder-decoder ([Yu et al., 2022](https://arxiv.org/abs/2205.01917)). LLaVA uses a CLIP encoder but a generative objective. In practice contrastive alignment is stage one and generation is stage two.

## LLM-bridged: the language model as the meeting point

Once an LLM can write and reason, the cheapest way to add a modality is to translate it into the LLM's context. Three designs show the design space.

**Flamingo: cross-attention into a frozen LM.** A frozen vision encoder produces a variable-size feature grid. A Perceiver Resampler, with learned latent queries, compresses it to a fixed **64 visual tokens** per image or video, no matter the resolution or frame count. Those tokens are keys/values in new gated cross-attention layers interleaved between frozen LM layers; queries are language tokens. The gates are tanh and zero-initialized, so the model starts as the untouched LM. Trained on interleaved image-text documents, it does few-shot learning by prompting with interleaved examples ([Alayrac et al., 2022](https://arxiv.org/abs/2204.14198)).

**BLIP-2: a query bottleneck.** A frozen image encoder gives features; a lightweight **Q-Former** with **32 learned queries** of width 768 (188M parameters in total) cross-attends to them and outputs 32 visual tokens. Stage 1 trains the Q-Former with ITC, ITM and ITG while the image encoder is frozen. Stage 2 pushes the query outputs into a frozen LLM through a linear layer and trains on the language-modeling loss. The Q-Former is an information bottleneck shared by both stages ([Li et al., 2023](https://arxiv.org/abs/2301.12597)).

**LLaVA: just project.** Take CLIP ViT-L/14 features, multiply by a trainable matrix `W` into the word-embedding space, and prepend the resulting visual tokens to the prompt. Stage 1 trains only `W` on 595K filtered CC3M pairs to align features with the frozen LLM; stage 2 fine-tunes the projection and the LLM on GPT-4-generated conversation data ([Liu et al., 2023](https://arxiv.org/abs/2304.08485)). LLaVA-1.5 showed that a two-layer MLP connector with a stronger CLIP encoder is surprisingly powerful and data-efficient ([Liu et al., 2023](https://arxiv.org/abs/2310.03744)).

**Qwen-VL: cross-attention compression.** A single cross-attention layer with **256 trainable query vectors** compresses the vision features to 256 tokens, with 2D absolute positional encodings added to the query-key pairs; the adapter is only 0.08B parameters against a 1.9B ViT and a 7.7B LLM ([Bai et al., 2023](https://arxiv.org/abs/2308.12966)).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Three bridges between a vision encoder and a language model. Flamingo resamples image features to 64 visual tokens that become keys and values for gated cross-attention in the frozen language model. BLIP-2 uses 32 learned query vectors in a Q-Former and feeds the output to a frozen LLM. LLaVA projects the image tokens with a trainable matrix directly into the word-embedding space.">
<defs><marker id="r254c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three ways to bridge an encoder into an LLM</text>
<text class="s m" x="20" y="48">Flamingo</text>
<rect class="bx" x="20" y="56" width="90" height="26" rx="4"/>
<text class="s" x="65" y="73" text-anchor="middle">vision enc</text>
<path class="ln" d="M110,69 H130" marker-end="url(#r254c)"/>
<rect class="bxa" x="132" y="56" width="120" height="26" rx="4"/>
<text class="s" x="192" y="73" text-anchor="middle">resampler → 64</text>
<path class="ln" d="M252,69 H272" marker-end="url(#r254c)"/>
<rect class="bxw" x="274" y="56" width="120" height="26" rx="4"/>
<text class="s" x="334" y="73" text-anchor="middle">gated x-attn</text>
<path class="ln" d="M394,69 H414" marker-end="url(#r254c)"/>
<text class="s mono" x="418" y="73">LM</text>
<text class="s m" x="20" y="124">BLIP-2</text>
<rect class="bx" x="20" y="132" width="90" height="26" rx="4"/>
<text class="s" x="65" y="149" text-anchor="middle">vision enc</text>
<path class="ln" d="M110,145 H130" marker-end="url(#r254c)"/>
<rect class="bxa" x="132" y="132" width="120" height="26" rx="4"/>
<text class="s" x="192" y="149" text-anchor="middle">Q-Former → 32</text>
<path class="ln" d="M252,145 H272" marker-end="url(#r254c)"/>
<rect class="bx" x="274" y="132" width="120" height="26" rx="4"/>
<text class="s" x="334" y="149" text-anchor="middle">linear</text>
<path class="ln" d="M394,145 H414" marker-end="url(#r254c)"/>
<text class="s mono" x="418" y="149">LLM</text>
<text class="s m" x="20" y="200">LLaVA</text>
<rect class="bx" x="20" y="208" width="90" height="26" rx="4"/>
<text class="s" x="65" y="225" text-anchor="middle">CLIP ViT</text>
<path class="ln" d="M110,221 H130" marker-end="url(#r254c)"/>
<rect class="bxa" x="132" y="208" width="120" height="26" rx="4"/>
<text class="s" x="192" y="225" text-anchor="middle">projection W</text>
<path class="ln" d="M252,221 H272" marker-end="url(#r254c)"/>
<rect class="bx" x="274" y="208" width="120" height="26" rx="4"/>
<text class="s" x="334" y="225" text-anchor="middle">word embeddings</text>
<path class="ln" d="M394,221 H414" marker-end="url(#r254c)"/>
<text class="s mono" x="418" y="225">LLM</text>
<text class="s m" x="20" y="262">The bridge is the only trained part in Flamingo and LLaVA stage 1;</text>
<text class="s m" x="20" y="280">BLIP-2 trains the Q-Former, then a linear layer.</text>
<text class="s m" x="20" y="304">Fewer visual tokens = cheaper context, narrower bottleneck.</text>
</svg>
<figcaption>All three turn an image into a handful of vectors that sit in the LLM's context; they differ in how much they compress and whether the LLM is frozen.</figcaption>
</figure>

The pattern is the same in every case: **modalities become tokens in the LLM's context**. The differences are how many tokens, how they are produced, and what is frozen. That is also the source of the weaknesses: a frozen encoder limits resolution and detail, the bottleneck limits how much of the image survives, and the LLM will happily hallucinate about what it cannot see.

## Any-to-any: one model in, many modalities out

"Any-to-any" means the model both accepts and emits arbitrary combinations of modalities. There are four routes, and they disagree about what "one model" means.

**1. One token vocabulary (fully autoregressive).**
- **Chameleon** (7B and 34B) is early-fusion token-based: text and image tokens share one vocabulary and one transformer, trained on interleaved documents. Stability required QK-Norm and dropout ([Chameleon, 2024](https://arxiv.org/abs/2405.09818)).
- **Emu3** uses a MoVQGAN vision tokenizer (4,096 tokens per 512×512 image, codebook 32,768) plus text, and trains next-token prediction only. It reports beating SDXL on image generation and LLaVA-1.6-7B on understanding benchmarks, without diffusion or CLIP ([Emu3, 2024](https://arxiv.org/abs/2409.18869)).
- **AnyGPT** tokenizes speech, text, images and music into discrete sequences and trains one LLM on them without changing the architecture ([Zhan et al., 2024](https://arxiv.org/abs/2402.12226)).
- **Unified-IO 2** tokenizes image, text, audio and action into a shared semantic space and trains one autoregressive model ([Lu et al., 2023](https://arxiv.org/abs/2312.17172)).

**2. Two objectives in one transformer.** Discrete text wants cross-entropy; continuous images want diffusion.
- **Transfusion** trains one transformer with next-token prediction on text and diffusion on image patches. Attention is causal across the sequence for text, but bidirectional within an image span. At 7B parameters and 2T multimodal tokens it matches comparable diffusion and language models ([Zhou et al., 2024](https://arxiv.org/abs/2408.11039)).
- **Show-o** combines autoregressive modeling with discrete diffusion in one transformer ([Xie et al., 2024](https://arxiv.org/abs/2408.12528)).

**3. Modular assembly.** Keep an LLM as the brain and attach encoders and decoders.
- **NExT-GPT** connects an LLM to multimodal adaptors and diffusion decoders for image, video and audio, tuning only about 1% of the parameters ([Wu et al., 2023](https://arxiv.org/abs/2309.05519)).
- **Janus** uses separate visual encoders for understanding and generation, because the two tasks want different granularity ([Wu et al., 2024](https://arxiv.org/abs/2410.13848)).

**4. One embedding space (not generative).** ImageBind aligns six modalities by training only on image-paired data, so any modality can be compared to any other through the image anchor ([Girdhar et al., 2023](https://arxiv.org/abs/2305.05665)).

Gemini is the commercial version of the first idea: "natively multimodal", trained jointly across text, image, audio and video rather than stitched from separate models ([Gemini Team, 2023](https://arxiv.org/abs/2312.11805)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Any-to-any token economy. Text, image and audio segments are each tokenized into one shared sequence, which a single transformer reads. The output can be decoded as text tokens with a language-model head, or as image tokens with a diffusion head. A comparison shows modular assembly where an LLM drives separate diffusion decoders.">
<defs><marker id="r254d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The token economy</text>
<rect class="bx" x="20" y="40" width="70" height="26" rx="4"/>
<text class="s" x="55" y="57" text-anchor="middle">"a cat"</text>
<rect class="bx" x="98" y="40" width="70" height="26" rx="4"/>
<text class="s" x="133" y="57" text-anchor="middle">image</text>
<rect class="bx" x="176" y="40" width="70" height="26" rx="4"/>
<text class="s" x="211" y="57" text-anchor="middle">audio</text>
<path class="ln" d="M55,66 V84" marker-end="url(#r254d)"/>
<path class="ln" d="M133,66 V84" marker-end="url(#r254d)"/>
<path class="ln" d="M211,66 V84" marker-end="url(#r254d)"/>
<text class="s m" x="250" y="58">each has a tokenizer</text>
<rect class="bxa" x="20" y="86" width="70" height="24"/>
<text class="s mono" x="55" y="102" text-anchor="middle">t1 t2 t3</text>
<rect class="bxa" x="98" y="86" width="70" height="24"/>
<text class="s mono" x="133" y="102" text-anchor="middle">i1 … i9</text>
<rect class="bxa" x="176" y="86" width="70" height="24"/>
<text class="s mono" x="211" y="102" text-anchor="middle">a1 a2 a3</text>
<rect class="bx" x="260" y="86" width="120" height="24" rx="4"/>
<text class="s" x="320" y="102" text-anchor="middle">one vocabulary</text>
<path class="ln" d="M246,98 H258" marker-end="url(#r254d)"/>
<rect class="bxw" x="20" y="136" width="360" height="40" rx="4"/>
<text class="s" x="200" y="152" text-anchor="middle">one transformer over the interleaved sequence</text>
<text class="s mono m" x="200" y="168" text-anchor="middle">t1 t2 t3 i1 … i9 a1 a2 a3 …</text>
<path class="ln" d="M200,124 V134" marker-end="url(#r254d)"/>
<path class="ln" d="M120,176 V200" marker-end="url(#r254d)"/>
<path class="ln" d="M300,176 V200" marker-end="url(#r254d)"/>
<rect class="bxo" x="40" y="202" width="160" height="44" rx="4"/>
<text class="s" x="120" y="220" text-anchor="middle">LM head → text</text>
<text class="s m" x="120" y="236" text-anchor="middle">cross-entropy</text>
<rect class="bxo" x="220" y="202" width="160" height="44" rx="4"/>
<text class="s" x="300" y="220" text-anchor="middle">diffusion head</text>
<text class="s m" x="300" y="236" text-anchor="middle">continuous pixels</text>
<text class="s m" x="20" y="266">Chameleon, Emu3, AnyGPT: everything is a token.</text>
<text class="s m" x="20" y="284">Transfusion, Show-o: tokens for text, diffusion for images.</text>
</svg>
<figcaption>Two ways to be any-to-any: quantize every modality into one vocabulary, or keep continuous modalities continuous and give them their own loss.</figcaption>
</figure>

The trade-off is concrete. Discrete tokens let one objective and one architecture handle everything, but the tokenizer is lossy: Emu3 needs 4,096 tokens for one image, and reconstruction limits generation quality. Diffusion keeps images continuous and high-fidelity, but then the model has two losses, two decoding procedures and a harder training recipe. There is no free lunch, only a choice about where to lose information.

## Timeline

| Year | Step | Model | Meeting point |
|---|---|---|---|
| 2019 | fusion | ViLBERT, LXMERT, VisualBERT | joint encoder / co-attention |
| 2020 | patches | ViT | image as a token sequence |
| 2021 | contrastive | CLIP, ALIGN | output embedding |
| 2021 | bottleneck | Perceiver IO | latent cross-attention |
| 2022 | LLM-bridged | Flamingo, BLIP, CoCa | cross-attention / decoder |
| 2022 | binding | ImageBind | shared embedding space |
| 2023 | bridge | BLIP-2, LLaVA, Qwen-VL, SigLIP | LLM context / sigmoid loss |
| 2023 | natively multimodal | Gemini | joint pretraining |
| 2024 | any-to-any | Chameleon, Emu3, Show-o, Transfusion, Janus, AnyGPT | one token stream / dual objective |

## Limitations

- **Contrastive models cannot generate.** CLIP gives you a score, not a sentence. They are also weak at compositionality, counting and fine-grained distinctions, and the modality gap means the shared space is only relatively shared.
- **VLMs hallucinate.** The language model can describe what is not in the image, especially when the visual bottleneck is narrow or the frozen encoder missed the detail. Counting, OCR and spatial relations are the standard failure cases.
- **Early fusion is expensive and unstable.** Attention over the combined sequence is quadratic, and mixed-modal training diverges without tricks (QK-Norm, dropout, gating).
- **Any-to-any is not solved.** Tokenizer loss, long image sequences, modality imbalance in the data, two decoding procedures, and no agreed benchmark for "good at everything".
- **Data and compute dominate.** CLIP needed 400M pairs; ALIGN showed 1.8B noisy pairs work; DataComp turned dataset design into an experiment ([Gadre et al., 2023](https://arxiv.org/abs/2304.14108)). Architecture choices are small next to data quality.

## The one-paragraph version

Fusion put the modalities in the same encoder; contrastive learning put them in the same embedding space; LLM-bridging put them in the same context window; any-to-any put them in the same token sequence. Each move trades fine-grained cross-modal interaction for modularity, or modularity for a tighter bottleneck, and each one only works because some tokenizer or encoder first turned a raw signal into a sequence of vectors.

## Sources

- Baltrušaitis, Ahuja, Morency. *Multimodal Machine Learning: A Survey and Taxonomy.* arXiv:1705.09406
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision.* arXiv:2103.00020
- Jia et al. *Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision.* arXiv:2102.05918
- Zhai et al. *Sigmoid Loss for Language Image Pre-Training.* arXiv:2303.15343
- Tschannen et al. *SigLIP 2.* arXiv:2502.14786
- Dosovitskiy et al. *An Image is Worth 16x16 Words.* arXiv:2010.11929
- Jaegle et al. *Perceiver.* arXiv:2103.03206
- Jaegle et al. *Perceiver IO.* arXiv:2107.14795
- Lu et al. *ViLBERT.* arXiv:1908.02265
- Tan, Bansal. *LXMERT.* arXiv:1908.07490
- Li et al. *VisualBERT.* arXiv:1908.03557
- Alayrac et al. *Flamingo.* arXiv:2204.14198
- Li et al. *BLIP.* arXiv:2201.12086
- Li et al. *BLIP-2.* arXiv:2301.12597
- Liu et al. *Visual Instruction Tuning (LLaVA).* arXiv:2304.08485
- Liu et al. *Improved Baselines with Visual Instruction Tuning (LLaVA-1.5).* arXiv:2310.03744
- Bai et al. *Qwen-VL.* arXiv:2308.12966
- Yu et al. *CoCa.* arXiv:2205.01917
- van den Oord et al. *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748
- Liang et al. *Mind the Gap: The Modality Gap.* arXiv:2203.02053
- Girdhar et al. *ImageBind.* arXiv:2305.05665
- Chameleon Team. *Chameleon.* arXiv:2405.09818
- Emu3 Team. *Emu3.* arXiv:2409.18869
- Zhan et al. *AnyGPT.* arXiv:2402.12226
- Wu et al. *NExT-GPT.* arXiv:2309.05519
- Wu et al. *Janus.* arXiv:2410.13848
- Zhou et al. *Transfusion.* arXiv:2408.11039
- Xie et al. *Show-o.* arXiv:2408.12528
- Lu et al. *Unified-IO 2.* arXiv:2312.17172
- Gemini Team. *Gemini.* arXiv:2312.11805
- Radford et al. *Whisper.* arXiv:2212.04356
- Baevski et al. *wav2vec 2.0.* arXiv:2006.11477
- van den Oord et al. *Neural Discrete Representation Learning (VQ-VAE).* arXiv:1711.00937
- Adept. *Fuyu-8B model card.* https://huggingface.co/adept/fuyu-8b
