# 403 — Multimodal search

**Part:** 11 Retrieval, Search & Generative Models > Search & Retrieval: Lexical → Dense → Hybrid > Multimodal search
**Status:** done
**Started:** 2026-12-20
**Method:** Search → deep-read sources → source notes → report

## The question

Text search assumes one alphabet. Multimodal search drops that assumption: the query may be words, an image, a video clip or a sound, and the items being searched may be any of those too. The goal is still the same as any retrieval system: rank a large collection by relevance to a query, fast enough for a user to wait.

The standard answer is to stop comparing media directly and compare **vectors** instead. Each item and each query is mapped to a point in a shared space; relevance becomes geometric closeness. That one move turns an impossible matching problem (how similar is a sentence to a photo?) into an ordinary nearest-neighbour problem, which the rest of this part already covers.

## 1. The shared embedding space

### Two encoders, one vector space

A multimodal embedding model has one encoder per modality. For image and text, the familiar shape is a **dual encoder**:

- an image encoder `f_I` maps an image to a vector in R^d,
- a text encoder `f_T` maps a string to a vector in the same R^d.

Nothing forces the two outputs to mean the same thing. The training objective does. CLIP takes a batch of N image-text pairs, computes the N×N matrix of cosine similarities between every image and every text, and applies a symmetric cross-entropy: each image should pick its own caption out of the batch, and each caption should pick its own image. This is the contrastive, or InfoNCE, objective: the positive pair is pulled together and all other in-batch pairs are pushed apart (Radford et al., CLIP: https://arxiv.org/abs/2103.00020; van den Oord et al., CPC: https://arxiv.org/abs/1807.03748).

For a query `q`, positive `p` and negatives `n_j`:

```text
L = -log( exp(cos(q, p) / τ) / Σ_j exp(cos(q, n_j) / τ) )
```

`τ` (temperature) controls how hard the softmax pushes. A small `τ` concentrates weight on the hardest negatives; a large `τ` spreads it. The loss is what creates the space, so the space inherits the loss's blind spots (Section 6).

### The three ways to build one

Multimodal research has produced three distinct recipes for binding modalities together:

1. **Pair supervision.** Train every encoder on paired data. CLIP used 400 million image-text pairs from the internet (https://arxiv.org/abs/2103.00020). ALIGN used over a billion noisy image alt-text pairs and argued that scale compensates for noise (Jia et al.: https://arxiv.org/abs/2102.05918). SigLIP replaced the softmax with a pairwise sigmoid loss, which decouples batch size from the loss: at 32k batch it is already effective, and the authors report 84.5% ImageNet zero-shot accuracy for SigLiT trained in two days on four TPUv4 chips (Zhai et al.: https://arxiv.org/abs/2303.15343).
2. **One anchor modality.** ImageBind pairs every modality with images only, then uses the image embedding as the hub. It covers images, text, audio, depth, thermal and IMU data, and gets cross-modal retrieval without ever seeing, say, audio-text pairs directly (Girdhar et al.: https://arxiv.org/abs/2305.05665). LanguageBind makes language the anchor instead: freeze a language encoder and train the other encoders into its space; its VIDAL-10M dataset covers video, infrared, depth and audio (Zhu et al.: https://arxiv.org/abs/2310.01852). Meta-Transformer pushes the same idea to a shared token space over 12 modalities with a frozen encoder (Zhang et al.: https://arxiv.org/abs/2307.10802).
3. **Generate the missing side.** Instead of embedding both sides, generate one from the other: BLIP-2 uses a lightweight Querying Transformer to bridge a frozen image encoder and a frozen language model (Li et al.: https://arxiv.org/abs/2301.12597). Useful for captioning and question answering, but a generation step is too slow to sit inside an ANN loop; keep it for reranking or for building the text side of an index offline.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two encoders, image and text, both output 512-dimensional vectors in one shared space. A dog photo sits near the text a dog with cosine 0.91, while the text a car is far away with cosine 0.12.">
<defs><marker id="mm403r1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One space, two encoders</text>
<rect class="bxa" x="30" y="40" width="140" height="36" rx="5"/>
<text class="s" x="100" y="63" text-anchor="middle">image encoder</text>
<rect class="bxa" x="310" y="40" width="140" height="36" rx="5"/>
<text class="s" x="380" y="63" text-anchor="middle">text encoder</text>
<path class="ln" d="M100,76 V116" marker-end="url(#mm403r1a)"/>
<path class="ln" d="M380,76 V116" marker-end="url(#mm403r1a)"/>
<rect class="bx" x="20" y="120" width="440" height="132" rx="6"/>
<text class="s m" x="32" y="140">shared 512-d space (2 of 512 axes drawn)</text>
<circle class="fa" cx="110" cy="190" r="5"/>
<text class="s" x="102" y="194" text-anchor="end">dog photo</text>
<circle class="fo" cx="210" cy="165" r="5"/>
<text class="s" x="222" y="169">"a dog"</text>
<path class="lo" d="M116,188 L204,168"/>
<text class="s ok" x="160" y="156" text-anchor="middle">cos 0.91</text>
<circle class="fo" cx="300" cy="225" r="5"/>
<text class="s" x="312" y="229">"a car"</text>
<path class="ln dash" d="M116,194 L294,223"/>
<text class="s m" x="160" y="236">cos 0.12</text>
<text class="s m" x="32" y="266">legend:</text>
<circle class="fa" cx="88" cy="262" r="4"/>
<text class="s m" x="98" y="266">image</text>
<circle class="fo" cx="150" cy="262" r="4"/>
<text class="s m" x="160" y="266">text</text>
</svg>
<figcaption>Both encoders write into the same 512-d space, so a text query and an image item are compared with the same cosine. The matching pair scores high (0.91); an unrelated pair scores low (0.12).</figcaption>
</figure>

### What "shared" does and does not mean

Shared means **same dimensionality and comparable directions**, not same distribution. Cosine similarity is only meaningful across modalities if the training objective put matching pairs at similar angles. Two consequences matter in practice:

- **Normalize.** Cosine is the dot product of unit vectors. If the index stores unnormalized vectors, `a·b` also rewards large norms, which is not similarity. L2-normalize once at encode time and store the normalized vector.
- **One space is not one cluster.** Image and text embeddings often occupy separate regions (the *modality gap*, Section 6). The space is shared, but the two modalities are not interchangeable points.

## 2. Text-to-image search

The query is text; the collection is images. This is the canonical multimodal retrieval product: type a description, get pictures.

### Two pipelines

**Offline (build once, per image):**

1. Decode and preprocess each image (resize, crop, normalize).
2. Run the image encoder in batches on a GPU: `(B, 3, H, W)` → `(B, d)`.
3. L2-normalize.
4. Insert `(id, vector, metadata)` into an ANN index.

**Online (per query):**

1. Encode the query text: `(1, d)`.
2. Normalize, then search the index for `k` candidates.
3. Optionally rerank the candidates with a cross-modal cross-encoder or a late-interaction scorer.
4. Filter by metadata (owner, date, license), then return ids plus thumbnails.

The asymmetry is the point: you pay the expensive image encoding once per item, and only a cheap text encode per query. That is why image search stays interactive even over billions of images.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Offline, images go through the image encoder into an N by 512 index. Online, a text query goes through the text encoder to a 1 by 512 vector, searches the index for 50 candidates, reranks them and returns the top 5.">
<defs><marker id="mm403r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Text query into an image index</text>
<text class="s m" x="20" y="44">offline</text>
<rect class="bx" x="20" y="54" width="88" height="32" rx="4"/>
<text class="s" x="64" y="75" text-anchor="middle">images</text>
<rect class="bxa" x="136" y="54" width="112" height="32" rx="4"/>
<text class="s" x="192" y="75" text-anchor="middle">image encoder</text>
<rect class="bx" x="276" y="54" width="76" height="32" rx="4"/>
<text class="mono s" x="314" y="75" text-anchor="middle">(N, 512)</text>
<rect class="bxo" x="380" y="54" width="80" height="32" rx="4"/>
<text class="s" x="420" y="75" text-anchor="middle">ANN index</text>
<path class="ln" d="M108,70 H134" marker-end="url(#mm403r2a)"/>
<path class="ln" d="M248,70 H274" marker-end="url(#mm403r2a)"/>
<path class="ln" d="M352,70 H378" marker-end="url(#mm403r2a)"/>
<text class="s m" x="20" y="130">online</text>
<rect class="bx" x="20" y="140" width="88" height="32" rx="4"/>
<text class="s" x="64" y="161" text-anchor="middle">"red bike"</text>
<rect class="bxa" x="136" y="140" width="112" height="32" rx="4"/>
<text class="s" x="192" y="161" text-anchor="middle">text encoder</text>
<rect class="bx" x="276" y="140" width="76" height="32" rx="4"/>
<text class="mono s" x="314" y="161" text-anchor="middle">(1, 512)</text>
<rect class="bxo" x="380" y="140" width="80" height="32" rx="4"/>
<text class="s" x="420" y="161" text-anchor="middle">top 50</text>
<path class="ln" d="M108,156 H134" marker-end="url(#mm403r2a)"/>
<path class="ln" d="M248,156 H274" marker-end="url(#mm403r2a)"/>
<path class="ln" d="M352,156 H378" marker-end="url(#mm403r2a)"/>
<path class="la" d="M420,86 V138" marker-end="url(#mm403r2a)"/>
<rect class="bx" x="180" y="212" width="120" height="32" rx="4"/>
<text class="s" x="240" y="233" text-anchor="middle">rerank + filter</text>
<rect class="bxo" x="330" y="212" width="130" height="32" rx="4"/>
<text class="s" x="395" y="233" text-anchor="middle">top 5 results</text>
<path class="ln" d="M420,172 V196 H302 V210" marker-end="url(#mm403r2a)"/>
<path class="ln" d="M300,228 H328" marker-end="url(#mm403r2a)"/>
<text class="s m" x="20" y="276">cost: one image encode per item (once),</text>
<text class="s m" x="20" y="294">one text encode per query (always).</text>
</svg>
<figcaption>Offline image encoding is amortized; online work is one text encode, one ANN search and a small rerank. The shapes (N, 512) and (1, 512) are what the index and the query must agree on.</figcaption>
</figure>

### What the numbers say

- **Scale is real.** LAION-5B is 5.85 billion CLIP-filtered image-text pairs, 2.32 billion of them English, and it ships nearest-neighbour indices (Schuhmann et al.: https://arxiv.org/abs/2210.08402). LAION-400M ships CLIP embeddings and kNN indices too (https://arxiv.org/abs/2111.02114). The embedding-plus-index pattern is not a toy; it is how open image datasets are actually consumed.
- **Data quality moves the model.** DataComp's 12.8-billion-pair candidate pool, filtered to DataComp-1B, trains a CLIP ViT-L/14 to 79.2% ImageNet zero-shot, 3.7 points above OpenAI's CLIP ViT-L/14 with the same training procedure and compute (Gadre et al.: https://arxiv.org/abs/2304.14108).
- **Scaling is not free.** OpenCLIP experiments up to two billion image-text pairs find power-law scaling for zero-shot classification, retrieval, linear probing and fine-tuning, but also that the training distribution changes the exponents: same architecture, different data, different curve (Cherti et al.: https://arxiv.org/abs/2212.07143).

### Practical details that decide quality

- **Prompt the query, not just the caption.** CLIP-like models were trained on captions, not keywords. `"a photo of a red bicycle"` usually beats `"red bicycle"`, and averaging several templates is a standard trick.
- **Metadata is part of the index.** Vector recall without a filter returns the right picture from the wrong tenant, or a 2019 version when the user wants 2026.
- **Rerank small.** Top-50 to top-100 from ANN, then a heavier scorer on those; a cross-encoder over the whole collection is not affordable.
- **Evaluate with recall@k and nDCG.** Recall@k asks whether the relevant item is anywhere in the top k (the ANN's job). nDCG asks whether it is near the top (the ranker's job). Track them separately, or you will tune the wrong component.

## 3. Image-to-text search

Swap the roles: the query is an image, the collection is text (captions, articles, product descriptions, document pages). The same shared space applies; only the index side changes.

### Three variants

- **Caption retrieval.** Items are short captions; encode the image query with the image encoder and the captions with the text encoder. BLIP is built for this: a captioner generates synthetic captions, a filter removes noisy ones, and the paper reports +2.7% average recall@1 on image-text retrieval (Li et al.: https://arxiv.org/abs/2201.12086). BLIP-2 adds a Q-Former that bridges a frozen image encoder and a frozen LLM for zero-shot generation (https://arxiv.org/abs/2301.12597).
- **Document search.** Items are pages or screenshots, not prose. OCR text is brittle for tables, figures and fonts; ColPali instead embeds page images with a vision-language model and matches with late interaction, and introduces the ViDoRe page-level benchmark (Faysse et al.: https://arxiv.org/abs/2407.01449).
- **Hybrid text-plus-image.** Index both an image embedding and an OCR/caption text field. Queries that contain a rare code (`PL-7`) need BM25; queries that describe layout need the image vector. Fuse the two ranked lists with reciprocal rank fusion.

### The one-to-many problem

A caption is one of many valid descriptions of an image. That makes image-to-text labels noisy: the top result may be a perfectly good caption that the benchmark does not count. Two mitigations: pool several captions per image at index time, and evaluate with a judge (CLIPScore uses CLIP itself as a reference-free caption metric, with higher human correlation than CIDEr or SPICE: Hessel et al.: https://arxiv.org/abs/2104.08718).

## 4. Video retrieval

Video is images plus time plus audio. The naive encoding is a frame sampler followed by an image encoder; the interesting decisions are what to do with the sequence.

### Representations

- **Frame vectors + aggregation.** Sample at 1 fps (or on shot changes), encode each frame, then mean-pool or max-pool into one clip vector. Cheap, one index entry per clip, loses order.
- **Multi-vector.** Keep the frames (or patch tokens) and score with late interaction, like ColBERT for video. Better for "find the moment", more storage.
- **Clip-text contrastive.** Train the video encoder against captions or ASR transcripts, with temporally overlapping positives and hard negatives mined by nearest-neighbour retrieval. That is VideoCLIP, which reports state of the art on text-video retrieval, VideoQA, action localization and segmentation without downstream labels (Xu et al.: https://arxiv.org/abs/2109.14084).
- **Large-scale pretraining.** HowTo100M mined 136 million narrated clips from 1.22 million instructional videos covering over 23k visual tasks and showed that the resulting text-video embedding transfers to YouCook2, CrossTask, MSR-VTT and LSMDC (Miech et al.: https://arxiv.org/abs/1906.03327). InternVideo combines masked video modeling with video-language contrastive learning and reports 91.1% top-1 on Kinetics-400 and 77.2% on Something-Something V2 across 39 video datasets (Wang et al.: https://arxiv.org/abs/2212.03191).
- **Video-language models.** Video-LLaMA attaches a Video Q-Former and an audio Q-Former to a frozen LLM, using ImageBind as the audio encoder (Zhang et al.: https://arxiv.org/abs/2306.02858). Good for describing a clip; too slow for first-stage retrieval.

### Storage is the hard part

One clip vector is cheap. Frame vectors are not. At 1 fps, one minute of video is 60 vectors. At 512-d float32 that is 60 × 2048 B = 120 KB per minute, or 7.37 MB per hour. One million hours is about 7.37 TB before any index overhead. At 64-byte PQ codes the same million hours is about 230 GB. That arithmetic, not model quality, usually decides whether you keep frames or only clips.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A one minute video sampled at one frame per second gives 60 frame vectors. Each 512-d float32 vector is 2 KB, so 60 vectors are 120 KB per minute and 7.37 MB per hour. Product quantization at 64 bytes per vector cuts that by 32 times.">
<defs><marker id="mm403r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Why video needs compression</text>
<rect class="bx" x="20" y="42" width="92" height="40" rx="4"/>
<text class="s" x="66" y="60" text-anchor="middle">1 min video</text>
<text class="s m" x="66" y="75" text-anchor="middle">1 fps</text>
<rect class="bx" x="130" y="42" width="92" height="40" rx="4"/>
<text class="s" x="176" y="60" text-anchor="middle">60 frames</text>
<text class="s m" x="176" y="75" text-anchor="middle">vectors</text>
<rect class="bxa" x="240" y="42" width="106" height="40" rx="4"/>
<text class="mono s" x="293" y="60" text-anchor="middle">60 × 2 KB</text>
<text class="s m" x="293" y="75" text-anchor="middle">= 120 KB</text>
<rect class="bxa" x="364" y="42" width="96" height="40" rx="4"/>
<text class="mono s" x="412" y="60" text-anchor="middle">7.37 MB</text>
<text class="s m" x="412" y="75" text-anchor="middle">per hour</text>
<path class="ln" d="M112,62 H128" marker-end="url(#mm403r3a)"/>
<path class="ln" d="M222,62 H238" marker-end="url(#mm403r3a)"/>
<path class="ln" d="M346,62 H362" marker-end="url(#mm403r3a)"/>
<text class="s m" x="20" y="118">one million hours</text>
<rect class="bxw" x="150" y="100" width="300" height="30" rx="4"/>
<text class="s" x="300" y="120" text-anchor="middle">float32: 7.37 TB</text>
<rect class="bxo" x="150" y="142" width="10" height="30" rx="4"/>
<text class="s ok" x="170" y="162">PQ 64 B: 230 GB (32× smaller)</text>
<text class="s m" x="20" y="206">2048 B float32 → 64 B code = 32×</text>
<text class="s m" x="20" y="226">same top-k quality only after reranking</text>
<text class="s m" x="20" y="246">the index, not the encoder, is the budget</text>
</svg>
<figcaption>Frame-level video vectors grow with duration. Quantization is what keeps a video corpus searchable in memory; the 32× ratio is 2048 bytes of float32 down to a 64-byte code.</figcaption>
</figure>

### Retrieval strategy

1. **Coarse:** search aggregated clip vectors (or frame vectors with a cap per video) for 100 candidates.
2. **Fine:** score the candidate clips frame by frame and keep the best matching window.
3. **Boundary:** refine the start and end of the matching segment, then return a timestamp, not just a video id.
4. **Audio:** index the transcript and the audio embedding as separate fields; "show me the part where he laughs" needs the audio track.

## 5. Audio search

Audio has two very different notions of similarity, and mixing them up is the classic mistake:

- **Acoustic fingerprinting.** Exact-match identification: hash spectral peaks, look the hashes up in an inverted index. Shazam-style systems find the same recording even through noise, but they have nothing to say about "a sad piano" and cannot rank by description. This is the audio cousin of lexical search.
- **Semantic audio embedding.** A model maps audio and text into one space: CLAP trains two encoders contrastively on 128k audio-text pairs, evaluates on 16 downstream tasks across 8 domains, and reports state-of-the-art zero-shot performance (Elizalde et al.: https://arxiv.org/abs/2206.04769). AudioCLIP extends CLIP with an ESResNeXt audio branch trained on AudioSet, reaching 97.15% on ESC-50 and 90.07% on UrbanSound8K, plus 69.40% and 68.78% zero-shot (Guzhov et al.: https://arxiv.org/abs/2106.13043).

### Encoders

Audio is usually turned into a log-mel spectrogram and then encoded:

- **PANNs** pretrain CNN audio taggers on AudioSet; the best reports mAP 0.439 on AudioSet tagging (Kong et al.: https://arxiv.org/abs/1912.10211).
- **AST** is a convolution-free spectrogram transformer: mAP 0.485 on AudioSet, 95.6% on ESC-50, 98.1% on Speech Commands V2 (Gong et al.: https://arxiv.org/abs/2104.01778).
- **CLAP** and **AudioCLIP** give the text-aligned space needed for text queries.
- **Whisper** is the speech-to-text route: 680,000 hours of weak supervision, multilingual and multitask, competitive zero-shot with prior fully supervised results (Radford et al.: https://arxiv.org/abs/2212.04356).

AudioSet is the common pretraining ground: 70 million training videos, 5.24 million hours, 30,871 labels (Gemmeke et al.: https://arxiv.org/abs/1609.09430).

### Chunking

Audio is a stream, so the unit matters. A common choice is 10-second windows with a 5-second hop, which gives 2× overlap and bounds the "cut in the middle of a word" problem. Each window gets a vector plus a timestamp; a query returns windows, which you merge into segments. For speech, the same stream also produces a transcript, and transcript search often beats embedding search for factual questions ("who said 2024 revenue"). Index both.

### Query directions

| Query | Collection | Encoder |
| --- | --- | --- |
| text | audio | text encoder → audio index |
| audio | text | audio encoder → text/transcript index |
| audio | audio | audio encoder → audio index (similar sound) |
| hummed / sung | music | audio encoder, or fingerprint if the recording is known |

## 6. Embedding space limitations

A shared space is a compression of meaning, and every compression loses something. The known failure modes:

### The modality gap

Image and text embeddings of the same concept are close, but the two clouds are not on top of each other. Liang et al. show that different modalities sit "at arm's length", that the gap comes from a combination of model initialization (representations live in a narrow cone) and contrastive optimization, and that the temperature influences the gap's size. Varying the gap changes zero-shot accuracy and fairness (https://arxiv.org/abs/2203.02053). Practical effect: raw cross-modal cosine scores are not on the same scale as within-modal scores, so do not tune a single threshold for both. Calibrate per modality, or learn a projection.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two cones in the same space, one holding image vectors and one holding text vectors, separated by a gap. A matching dog image and dog caption are connected across the gap, while an unrelated dog image sits closer to the dog image than the caption does.">
<text class="h" x="20" y="22">Same space, separate cones</text>
<path class="bxa" d="M40,220 L150,60 L260,220 Z"/>
<path class="bxo" d="M220,220 L330,60 L440,220 Z"/>
<circle class="fa" cx="130" cy="160" r="4"/>
<circle class="fa" cx="160" cy="185" r="4"/>
<circle class="fa" cx="110" cy="195" r="4"/>
<circle class="fo" cx="320" cy="160" r="4"/>
<circle class="fo" cx="350" cy="185" r="4"/>
<circle class="fo" cx="300" cy="195" r="4"/>
<text class="s ac" x="150" y="240" text-anchor="middle">image vectors</text>
<text class="s ok" x="330" y="240" text-anchor="middle">text vectors</text>
<path class="ln dash" d="M164,188 L316,192"/>
<text class="s m" x="240" y="170" text-anchor="middle">matching pair</text>
<text class="s m" x="240" y="208" text-anchor="middle">gap</text>
<path class="la" d="M136,162 L154,183"/>
<text class="s ac" x="80" y="150" text-anchor="end">same dog</text>
<text class="s m" x="240" y="256">within-modal cosine ≠ cross-modal cosine</text>
</svg>
<figcaption>The matching image-caption pair still crosses the gap, and an unrelated image can sit closer to the query image than the caption does. Score each direction on its own scale.</figcaption>
</figure>

### Compositionality

CLIP-like models are weak on relations and word order. Winoground gives two images and two captions made of exactly the same words in a different order; none of the probed state-of-the-art models did much better than chance (Thrush et al.: https://arxiv.org/abs/2204.03162). ARO turns that into a 50,000+ case benchmark for attribution, relation and order, and finds poor relational understanding, attribute binding errors and severe order insensitivity (Yuksekgonul et al.: https://arxiv.org/abs/2210.01936). The models behave in part like bags of words.

### Text length

CLIP's text input is capped at 77 tokens, and Long-CLIP's empirical study finds the effective length is even less than 20; it proposes a plug-and-play fine-tune for long descriptions (Zhang et al.: https://arxiv.org/abs/2403.15378). For search this means long queries (a whole paragraph, a document) are truncated, not summarized. Chunk long queries or use a long-context retriever.

### One vector is a lossy summary

A single embedding cannot keep layout, counts or fine detail. Late interaction keeps one vector per token or patch and scores with MaxSim: for each query token, take its best match in the document, then sum. ColBERT introduced the cheap late-interaction step over BERT (Khattab & Zaharia: https://arxiv.org/abs/2004.12832); ColBERTv2 cut the space 6–10× with residual compression (Santhanam et al.: https://arxiv.org/abs/2112.01488). ColPali applies the same idea to page images (https://arxiv.org/abs/2407.01449). The cost is storage: one vector per token instead of one per item.

### Domain shift and benchmark ceilings

CLIP's zero-shot ImageNet accuracy is competitive with a fully supervised ResNet-50 trained on 1.28 million labels (https://arxiv.org/abs/2103.00020). That is impressive and also a warning: "matches a 2015 supervised baseline" is not human-level. Medical images, engineering drawings, satellite shots and non-English text are far from the web-caption distribution. Always re-measure recall on your own data before trusting a model card.

### Noisy positives and false negatives

Web captions are noisy (ALIGN embraced that: https://arxiv.org/abs/2102.05918), and in-batch contrastive training pushes an image away from every caption except its own, including other captions that happen to describe it. The result is a space that is good at "is this the same thing" and worse at "is this related". Hard-negative mining and larger batches help, but the loss's assumption stays.

### Evaluation

Use the same battery across modalities:

- **Recall@k** for "did we retrieve it" (k = 1, 5, 10, 100).
- **mAP** for ranking quality over many relevant items.
- **nDCG@k** when relevance is graded, not binary.
- **MRR** when there is one best answer.
- **Latency p50/p95** and **index memory** as first-class numbers; a retriever that misses the SLA is not a retriever.

## 7. Multimodal indexing at scale

Once vectors exist, multimodal search is a vector-database problem with a few extra twists.

### One collection per modality, one metadata store

A text query usually targets one modality at a time ("find images of X"), so the common layout is a separate ANN structure per modality, all sharing the same id space and metadata store. The query encoder must match the target collection's encoder: text→image uses the text encoder against the image index; image→text uses the image encoder against the text index. Mixing an encoder from one model with an index built by another produces garbage that still returns confident neighbours.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="One shared 512-d embedding space feeds four separate indexes for text, images, audio and video, each using HNSW or IVF-PQ, over one metadata store that holds ids, modality, source and time. A query is routed to the index of the modality it targets.">
<defs><marker id="mm403r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Indexes per modality, one id space</text>
<rect class="bxa" x="120" y="40" width="240" height="36" rx="5"/>
<text class="s" x="240" y="63" text-anchor="middle">shared embedding space (512-d)</text>
<path class="ln" d="M180,76 V110" marker-end="url(#mm403r4a)"/>
<path class="ln" d="M240,76 V110" marker-end="url(#mm403r4a)"/>
<path class="ln" d="M300,76 V110" marker-end="url(#mm403r4a)"/>
<path class="ln" d="M360,76 V110" marker-end="url(#mm403r4a)"/>
<rect class="bx" x="20" y="112" width="104" height="48" rx="4"/>
<text class="s" x="72" y="132" text-anchor="middle">text index</text>
<text class="s m" x="72" y="150" text-anchor="middle">HNSW</text>
<rect class="bx" x="136" y="112" width="104" height="48" rx="4"/>
<text class="s" x="188" y="132" text-anchor="middle">image index</text>
<text class="s m" x="188" y="150" text-anchor="middle">IVF-PQ</text>
<rect class="bx" x="252" y="112" width="104" height="48" rx="4"/>
<text class="s" x="304" y="132" text-anchor="middle">audio index</text>
<text class="s m" x="304" y="150" text-anchor="middle">HNSW</text>
<rect class="bx" x="368" y="112" width="92" height="48" rx="4"/>
<text class="s" x="414" y="132" text-anchor="middle">video index</text>
<text class="s m" x="414" y="150" text-anchor="middle">IVF-PQ</text>
<rect class="bxo" x="120" y="192" width="240" height="40" rx="5"/>
<text class="s" x="240" y="210" text-anchor="middle">metadata: id, modality, source, time</text>
<text class="s m" x="240" y="225" text-anchor="middle">filters run here, before or during search</text>
<path class="gr dash" d="M72,160 V212 H118"/>
<path class="gr dash" d="M188,160 V190"/>
<path class="gr dash" d="M304,160 V190"/>
<path class="gr dash" d="M414,160 V212 H362"/>
<text class="s m" x="20" y="266">query → route to one index → filter → top-k</text>
<text class="s m" x="20" y="284">…→ fuse with BM25 if the query has rare words</text>
</svg>
<figcaption>Modalities share the vector space but not the index structure: each collection picks its own ANN algorithm, and all of them point at one metadata store so filters and ids stay consistent.</figcaption>
</figure>

### Memory arithmetic

The dominant cost is `N × d × bytes_per_dim`. With `d = 512` and float32 (4 bytes):

- 1 million vectors: 1e6 × 512 × 4 B = 2.048 GB.
- 1 billion vectors: 1e9 × 512 × 4 B = 2.048 TB.

That is before HNSW's graph links. At `M = 32` neighbours per node, layer 0 alone can hold up to 2M links, at 4 bytes per id: about 256 B per vector, or 256 GB at one billion vectors. Compression is not optional at this scale:

| Representation | Bytes / vector | 1M | 1B |
| --- | --- | --- | --- |
| float32, d=512 | 2048 | 2 GB | 2 TB |
| float16 | 1024 | 1 GB | 1 TB |
| PQ, 64 subquantizers | 64 | 64 MB | 64 GB |
| binary, 512 bits | 64 | 64 MB | 64 GB |

The right column is the reason vector databases are interesting. Product quantization splits the vector into subspaces, clusters each subspace, and stores one code per subspace (FAISS: https://arxiv.org/abs/1702.08734). ScaNN improves the codebook by optimizing for inner-product ranking instead of reconstruction error (Guo et al.: https://arxiv.org/abs/1908.10396). RaBitQ quantizes a D-dimensional vector to a D-bit string with a theoretical error bound and reports a better accuracy-efficiency trade-off than PQ (Gao & Long: https://arxiv.org/abs/2405.12497). Matryoshka Representation Learning trains one embedding whose first dimensions are themselves useful, so you can truncate to 64 or 128 dims and still search, then rerank with the full vector: up to 14× smaller embeddings at equal ImageNet accuracy and up to 14× retrieval speedups (Kusupati et al.: https://arxiv.org/abs/2205.13147).

Quantization changes the ranking. The standard pattern is **search compressed, rerank exact**: get 10× the candidates you need from the compressed index, then rescore them with the full vectors. Recall@k is measured after reranking, not before.

### Index families

- **Flat (brute force).** Exact, and the baseline for recall. Fine up to a few million vectors on a GPU.
- **IVF-PQ.** Cluster the vectors (coarse centroids), search only the nearest cells, and score the PQ codes inside them. Small memory, fast, needs training and a `nprobe` knob. Recall degrades smoothly as you lower memory.
- **HNSW.** Multi-layer proximity graph with logarithmic scaling in the paper's formulation (Malkov & Yashunin: https://arxiv.org/abs/1603.09320). High recall and low latency, but the graph lives in RAM and inserts are more expensive than appending to an inverted list.
- **DiskANN.** Graph index designed for SSD-resident data, so the dataset can be much larger than RAM; the modern library supports PQ, scalar and spherical quantizers, real-time updates, range filters and attribute filters (https://github.com/microsoft/DiskANN, based on the NeurIPS'19 billion-point paper).
- **FAISS** is the toolkit that made these practical: GPU k-selection at up to 55% of theoretical peak, 8.5× faster than the prior GPU state of the art, a 95-million-image k-NN graph in 35 minutes, and one billion vectors in under 12 hours on four Maxwell Titan X GPUs (Johnson et al.: https://arxiv.org/abs/1702.08734).
- **Milvus** is the database layer: embeddings plus structured metadata, multiple vector types, metadata filtering, hybrid search and multi-vector support, scaling from a laptop to distributed deployments for very large collections (https://milvus.io/docs/overview.md).

### The extra multimodal problems

1. **Multi-vector explosion.** ColPali produces one vector per page patch. A million pages at a thousand patches each is a billion vectors, before any compression. ColBERTv2-style residual compression (https://arxiv.org/abs/2112.01488) or pooling is mandatory; otherwise the index dwarfs the raw data.
2. **Heterogeneous encoders.** Each modality may have its own dimension and model version. Store the encoder id with every vector; never compare vectors from different checkpoints.
3. **Filtering.** Post-filtering can starve the top-k (all candidates fail the filter); pre-filtering can break graph connectivity. Databases either traverse the graph with the filter applied or fall back to brute force when the filter is selective. DiskANN supports predicate filters inline (https://github.com/microsoft/DiskANN).
4. **Freshness.** New images and videos arrive continuously. HNSW handles inserts but not cheap deletes; IVF needs retraining when the distribution moves. Keep a delta index and merge on a schedule.
5. **Sharding and replication.** Shard by id hash or by metadata (tenant, date), replicate for query throughput. A cross-shard query becomes a scatter-gather plus a merge of top-k.
6. **Encoder throughput.** The index is built once, but the encoder runs forever: new items and every query. Batch offline encoding on GPUs; keep the online encoder warm and measure its p95 separately from the ANN's.

## 8. A worked end-to-end example

A minimal multimodal index for images with text queries, using the pieces above:

```python
import faiss, numpy as np, torch, clip

model, preprocess = clip.load("ViT-B/32")            # image and text → 512-d
def enc_image(pil):                                   # (N) -> (N, 512)
    x = torch.stack([preprocess(p) for p in pil])
    with torch.no_grad(): return model.encode_image(x).float().numpy()
def enc_text(texts):                                  # (M) -> (M, 512)
    t = clip.tokenize(texts)
    with torch.no_grad(): return model.encode_text(t).float().numpy()

def unit(x): return x / np.linalg.norm(x, axis=1, keepdims=True)

image_vecs = unit(enc_image(pil_images))               # offline, once per image
index = faiss.IndexHNSWFlat(512, 32)                    # M = 32 links per node
index.add(image_vecs)                                  # (N, 512) in RAM

def search(query, k=5, candidates=50):
    q = unit(enc_text([query]))                        # (1, 512)
    _, ids = index.search(q, candidates)               # ANN, recall@50
    order = np.argsort(-(image_vecs[ids[0]] @ q[0]))    # exact rerank
    return [image_ids[i] for i in ids[0][order[:k]]]    # top 5 ids
```

The shape of every production system is the same: encode offline, index once, encode the query, ANN for candidates, exact rerank for the final k, metadata filter along the way.

## 9. Recall

1. Why does a text query work against an image index?
2. Why is cosine computed as a dot product in practice?
3. What does product quantization trade away, and how do you get it back?
4. Why can a 1 fps video index outgrow the videos themselves?
5. What does the modality gap do to a single similarity threshold?

<details><summary>Answers</summary>

1. Both encoders were trained contrastively into the same space, so a matching text and image have similar directions.
2. For unit-norm vectors, `cos(a,b) = a·b / (||a|| ||b||) = a·b`. Normalize at encode time.
3. It trades exact distances for short codes (memory and speed). Recover quality by over-fetching candidates and reranking with the full vectors.
4. Each second becomes one vector; a 512-d float32 vector is 2 KB, so an hour is 7.2 MB before index overhead.
5. Cross-modal and within-modal scores are on different scales, so one threshold cannot serve both; calibrate per modality.

</details>

## Key facts

- One space, many modalities: CLIP (400M pairs), ALIGN (1B+), SigLIP (sigmoid loss), ImageBind (image anchor, six modalities), LanguageBind (language anchor).
- Search is always encode → ANN → rerank. The offline side is amortized; the online side is one query encode plus one graph/list walk.
- Memory is `N × d × 4` bytes at float32: 2 GB per million 512-d vectors, 2 TB per billion. PQ or binary codes cut that 32× (64 GB per billion).
- The modality gap, weak compositionality (Winoground, ARO) and the 77-token text limit are properties of the embedding, not of the index.
- Evaluate recall@k for the ANN and nDCG for the ranker separately; track p95 latency and index memory as product metrics.

## Sources

- Radford et al., CLIP (2021): https://arxiv.org/abs/2103.00020
- Jia et al., ALIGN (2021): https://arxiv.org/abs/2102.05918
- Zhai et al., SigLIP (2023): https://arxiv.org/abs/2303.15343
- Schuhmann et al., LAION-5B (2022): https://arxiv.org/abs/2210.08402
- Schuhmann et al., LAION-400M (2021): https://arxiv.org/abs/2111.02114
- Gadre et al., DataComp (2023): https://arxiv.org/abs/2304.14108
- Cherti et al., Reproducible scaling laws for CLIP (2022): https://arxiv.org/abs/2212.07143
- van den Oord et al., Contrastive Predictive Coding (2018): https://arxiv.org/abs/1807.03748
- Li et al., BLIP (2022): https://arxiv.org/abs/2201.12086
- Li et al., BLIP-2 (2023): https://arxiv.org/abs/2301.12597
- Hessel et al., CLIPScore (2021): https://arxiv.org/abs/2104.08718
- Girdhar et al., ImageBind (2023): https://arxiv.org/abs/2305.05665
- Zhu et al., LanguageBind (2023): https://arxiv.org/abs/2310.01852
- Zhang et al., Meta-Transformer (2023): https://arxiv.org/abs/2307.10802
- Xu et al., VideoCLIP (2021): https://arxiv.org/abs/2109.14084
- Miech et al., HowTo100M (2019): https://arxiv.org/abs/1906.03327
- Wang et al., InternVideo (2022): https://arxiv.org/abs/2212.03191
- Zhang et al., Video-LLaMA (2023): https://arxiv.org/abs/2306.02858
- Elizalde et al., CLAP (2022): https://arxiv.org/abs/2206.04769
- Guzhov et al., AudioCLIP (2021): https://arxiv.org/abs/2106.13043
- Kong et al., PANNs (2019): https://arxiv.org/abs/1912.10211
- Gong et al., AST (2021): https://arxiv.org/abs/2104.01778
- Radford et al., Whisper (2022): https://arxiv.org/abs/2212.04356
- Gemmeke et al., AudioSet (2016): https://arxiv.org/abs/1609.09430
- Liang et al., Mind the Gap (2022): https://arxiv.org/abs/2203.02053
- Thrush et al., Winoground (2022): https://arxiv.org/abs/2204.03162
- Yuksekgonul et al., ARO (2022): https://arxiv.org/abs/2210.01936
- Zhang et al., Long-CLIP (2024): https://arxiv.org/abs/2403.15378
- Kusupati et al., Matryoshka Representation Learning (2022): https://arxiv.org/abs/2205.13147
- Malkov & Yashunin, HNSW (2016): https://arxiv.org/abs/1603.09320
- Johnson et al., FAISS (2017): https://arxiv.org/abs/1702.08734
- Guo et al., ScaNN (2019): https://arxiv.org/abs/1908.10396
- Gao & Long, RaBitQ (2024): https://arxiv.org/abs/2405.12497
- Microsoft, DiskANN library: https://github.com/microsoft/DiskANN
- Milvus documentation: https://milvus.io/docs/overview.md
- Karpukhin et al., DPR (2020): https://arxiv.org/abs/2004.04906
- Formal et al., SPLADE (2021): https://arxiv.org/abs/2107.05720
- Khattab & Zaharia, ColBERT (2020): https://arxiv.org/abs/2004.12832
- Santhanam et al., ColBERTv2 (2021): https://arxiv.org/abs/2112.01488
- Faysse et al., ColPali (2024): https://arxiv.org/abs/2407.01449
