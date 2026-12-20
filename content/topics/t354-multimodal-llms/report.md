# 354 — Multimodal LLMs

**Part:** 09 Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG > Multimodal LLMs
**Prereq:** 09 Computer Vision > Vision transformers and CLIP
**Status:** done
**Started:** 2026-12-20
**Method:** primary papers (arXiv abstracts and full text), official model cards, provider docs → notes → report

## The one-sentence idea

A multimodal LLM is an ordinary text LLM whose context can also hold tokens made by other encoders: an image patch encoder, an audio encoder, a video sampler. The LLM still does one thing, next-token prediction over a sequence. "Seeing" means the image was turned into vectors that sit in that sequence. Output is still text (or, in newer unified models, also image tokens).

This gives the topic its shape:

- **see** — images, screenshots, documents, video frames
- **hear** — audio, mostly speech
- **read** — text inside images: OCR, tables, charts, forms

The LLM is the reasoning core; the encoders are senses. Two design questions decide most of the behaviour:

1. **What encodes the image?** A CLIP/SigLIP ViT, a native-resolution ViT, a convolutional encoder, or nothing at all.
2. **How does its output become tokens?** A linear layer, an MLP, a query-based resampler, a patch merger, or direct projection into the first transformer layer.

## Prereq 1: ViT and CLIP

### ViT: an image is a sequence of patches

ViT cuts an image into fixed-size patches (16×16 in the original), flattens each patch, linearly embeds it, adds position embeddings, and runs a plain Transformer encoder over the resulting sequence (Dosovitskiy et al., 2020, arXiv:2010.11929). Classification reads the class token. The paper's point is narrow and huge: with enough data, a pure Transformer on patches beats CNN-based vision models.

The arithmetic matters later:

- 224 px image, 16 px patches → 14×14 = **196** tokens
- 224 px image, 14 px patches → 16×16 = **256** tokens
- 336 px image, 14 px patches → 24×24 = **576** tokens

Every "how many tokens does this image cost" question starts from this grid.

### CLIP: images and captions in one space

CLIP trains an image encoder and a text encoder together on **400 million** image-text pairs by predicting which caption belongs to which image (Radford et al., 2021, arXiv:2103.00020). At inference, you write class names as sentences, embed them, and pick the closest text embedding. With no ImageNet training examples, CLIP matches the original ResNet-50 on ImageNet zero-shot. Its image tower (or a SigLIP variant) became the default vision backbone for multimodal LLMs.

### SigLIP and SigLIP 2

SigLIP replaces CLIP's softmax over the batch with a pairwise **sigmoid** loss, so each image-text pair is judged independently and no global normalization is needed (Zhai et al., 2023, arXiv:2303.15343). That removes the coupling between batch size and loss, and the authors find 32k is enough batch. SigLIP 2 adds captioning-based pretraining, self-supervised losses and multilingual data, ships B/L/So400m/g sizes, and includes variants that keep native aspect ratio (Tschannen et al., 2025, arXiv:2502.14786). PaliGemma is the clean example of the recipe: SigLIP-So400m encoder + Gemma-2B decoder (Beyer et al., 2024, arXiv:2407.07726).

## Multimodal models: see, hear, read

There is more than one way to attach a sense to an LLM. The families, with the paper that names each:

- **Encoder-bridged (LLaVA-style).** Vision encoder stays frozen or is lightly tuned; a small connector maps its output into the LLM's embedding space; the LLM sees a prefix of visual tokens. Simple, cheap, and the dominant open recipe (Liu et al., 2023, arXiv:2304.08485).
- **Cross-attention (Flamingo-style).** The LLM gets new gated cross-attention layers that attend to visual features; text tokens are untouched. Flamingo also introduced the Perceiver Resampler to squeeze variable-size visual features into a fixed set of tokens, and trained on interleaved image-text documents for few-shot learning (Alayrac et al., 2022, arXiv:2204.14198).
- **Query-based (BLIP-2/InstructBLIP).** A Q-Former with 32 learned queries pulls a fixed-size summary out of the frozen encoder, then feeds it to a frozen LLM; only the Q-Former is trained (Li et al., 2023, arXiv:2301.12597). InstructBLIP makes the queries instruction-aware and tunes on 26 datasets (Dai et al., 2023, arXiv:2305.06500).
- **Early fusion (Chameleon).** Text and image tokens share one vocabulary and one autoregressive loop from the start, so the model can both read and generate images; this needs careful training stability work (Team Chameleon, 2024, arXiv:2405.09818).
- **Decoupled encoders (Janus).** Understanding wants semantic features; generation wants detail. Janus uses separate encoders into one transformer (Wu et al., 2024, arXiv:2410.13848).
- **Diffusion hybrid (Transfusion).** One transformer predicts text tokens and denoises image latents (Zhou et al., 2024, arXiv:2408.11039).
- **Encoder-free (Fuyu).** Image patches are linearly projected straight into the first decoder layer, with no vision tower and no image position embeddings; resolution is arbitrary (Adept, Fuyu-8B model card).
- **Natively multimodal (Gemini).** Trained on interleaved text, images, audio and video from the start, with long-context variants reaching millions of tokens (Gemini Team, 2023, arXiv:2312.11805; 2024, arXiv:2403.05530).

**Hear** and **read** fit the same pattern. Whisper's audio encoder feeds a text decoder, trained on 680,000 hours of weak supervision, and transfers zero-shot (Radford et al., 2022, arXiv:2212.04356). Qwen-Audio scales audio-language pretraining over 30+ tasks using hierarchical tags to stop task interference (Chu et al., 2023, arXiv:2311.07919). Reading is just vision on document images, which is why the document parsing section below is really an image-understanding section.

## From image to tokens

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 224 by 224 image is cut into 14 pixel patches, giving a 16 by 16 grid of 256 tokens. LLaVA passes all 256 through an MLP projector into the prompt. Qwen2-VL merges each 2 by 2 block into one token, giving 64 tokens, plus start and end markers, 66 in total.">
<defs><marker id="t354a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Image to tokens, 224 px, patch 14</text>
<rect class="bx" x="20" y="40" width="110" height="40" rx="4"/>
<text class="s" x="75" y="65" text-anchor="middle">image 224×224</text>
<rect class="bxa" x="175" y="40" width="120" height="40" rx="4"/>
<text class="s" x="235" y="58" text-anchor="middle">ViT, 14 px</text>
<text class="s" x="235" y="72" text-anchor="middle">patches</text>
<rect class="bx" x="340" y="40" width="120" height="40" rx="4"/>
<text class="mono s" x="400" y="65" text-anchor="middle">16×16 = 256</text>
<path class="ln" d="M130,60 H173" marker-end="url(#t354a)"/>
<path class="ln" d="M295,60 H338" marker-end="url(#t354a)"/>
<text class="s m" x="20" y="118">LLaVA: keep every token</text>
<rect class="bxa" x="175" y="100" width="120" height="36" rx="4"/>
<text class="s" x="235" y="122" text-anchor="middle">MLP projector</text>
<rect class="bx" x="340" y="100" width="120" height="36" rx="4"/>
<text class="mono s" x="400" y="122" text-anchor="middle">256 tokens</text>
<path class="ln" d="M295,118 H338" marker-end="url(#t354a)"/>
<path class="la" d="M75,80 V160" marker-end="url(#t354a)"/>
<text class="s m" x="20" y="188">Qwen2-VL: merge 2×2</text>
<rect class="bxa" x="175" y="160" width="120" height="36" rx="4"/>
<text class="s" x="235" y="182" text-anchor="middle">2×2 merger</text>
<rect class="bxo" x="340" y="160" width="120" height="36" rx="4"/>
<text class="mono s" x="400" y="182" text-anchor="middle">64 + 2 = 66</text>
<path class="ln" d="M295,178 H338" marker-end="url(#t354a)"/>
<path class="ln" d="M75,80 V200 H173" marker-end="url(#t354a)"/>
<rect class="bx" x="20" y="230" width="440" height="50" rx="4"/>
<text class="s" x="32" y="250">Same image, same encoder grid. The connector decides how many</text>
<text class="s" x="32" y="268">vectors the LLM pays for: 256, or 66.</text>
</svg>
<figcaption>The connector is a token budget. A 2×2 merger cuts the visual tokens four times while keeping the 2D layout.</figcaption>
</figure>

### Connector families

- **Linear.** LLaVA v1 trains a single projection matrix W from the ViT width into the LLM width (Liu et al., 2023, arXiv:2304.08485).
- **MLP.** LLaVA-1.5 replaces it with a two-layer MLP and shows the fully connected connector is surprisingly powerful and data-efficient (Liu et al., 2023, arXiv:2310.03744).
- **Q-Former.** 32 queries of width 768 compress the image to a fixed summary (Li et al., 2023, arXiv:2301.12597).
- **Perceiver Resampler.** Learned latents cross-attend to visual features, producing a fixed number of tokens regardless of image size or video length (Alayrac et al., 2022, arXiv:2204.14198).
- **Patch merger.** Qwen2-VL compresses each 2×2 block of ViT tokens into one before the LLM; a 224 px image with patch 14 becomes 16×16 = 256 tokens, then 64, then 66 with start/end markers (Wang et al., 2024, arXiv:2409.12191).
- **Spatially-aware aggregator.** Cambrian-1 uses a dynamic connector that integrates high-resolution features from several encoders while reducing tokens (Tong et al., 2024, arXiv:2406.16860).
- **No connector.** Fuyu feeds patch projections directly into the first decoder layer (Adept, Fuyu-8B model card).

Which of these matters? MM1's ablations are blunt: the image encoder, image resolution and image token count matter a lot, while the connector design is of comparatively negligible importance (McKinzie et al., 2024, arXiv:2403.09611). Projector choice is cheap to change; resolution and token budget are the real knobs.

### Resolution: fixed, tiled or native

- **Fixed.** Resize everything to 224 or 336. Fast, but small text dies.
- **Tiled (AnyRes).** LLaVA-NeXT encodes a base image plus crops on a grid of {2×2, 1×{2,3,4}, {2,3,4}×1}, then concatenates the tokens (LLaVA-NeXT blog, Jan 2024). A 2×2 grid means 5 encodes of 576 tokens = 2880 tokens for one image. Higher resolution, linear cost.
- **Native / dynamic.** NaViT packs variable-resolution patches into one sequence (Dehghani et al., 2023, arXiv:2307.06304). Qwen2-VL maps images of any size to a variable number of tokens (Wang et al., 2024, arXiv:2409.12191); Qwen2.5-VL trains a native-resolution ViT from scratch with window attention and absolute time encoding for video (Bai et al., 2025, arXiv:2502.13923). Pixtral trains its own native-resolution encoder and keeps 128K of context (Agrawal et al., 2024, arXiv:2410.07073). Kimi-VL's MoonViT does the same with a 128K window (Kimi Team, 2025, arXiv:2504.07491).

Native resolution needs 2D positions. Qwen2-VL's **M-RoPE** splits rotary position into temporal, height and width components: text uses the same id in all three (so it behaves like 1D RoPE), an image keeps temporal constant while height/width follow the patch grid, and a video increments time per frame (Wang et al., 2024, arXiv:2409.12191).

### The token bill

A 336 px LLaVA image is 576 tokens. A 1000×1000 document page is bigger than that in every serious system:

- **OpenAI vision:** scale to fit 2048×2048; if the shortest side exceeds 768 px, scale it to 768; count 512 px tiles; cost = base + tiles × tile tokens. For gpt-4.1 the base is 85 and each tile 170, so a 1000×1000 page becomes 768×768, 4 tiles, **765 tokens** (OpenAI vision docs).
- **Claude vision:** images are charged in 28×28 px patches. A 1000×1000 image is ceil(1000/28) = 36 per side, 36×36 = **1,296 tokens** on the standard tier, with a high-resolution tier roughly 3× that (Anthropic vision docs).

Both numbers are the same story: one dense page costs on the order of a thousand tokens before the model has read a word of the question.

Token compression is the counter-move. PruMerge keeps the visual tokens with high class-token attention and merges the rest into them, cutting LLaVA-1.5's visual tokens by 14× on average with comparable accuracy (Shang et al., 2024, arXiv:2403.15388). Matryoshka Multimodal Models train nested token sets so one model can serve several granularities, and find COCO-style tasks need only about 9 tokens to match 576 (Cai et al., 2024, arXiv:2405.17430). Compression trades detail for cost; for dense documents, detail is what you are paying for.

## LLaVA and visual tuning

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Stage 1: vision encoder and LLM frozen, only the projection matrix trained on 595 thousand caption pairs. Stage 2: vision encoder still frozen, projection and LLM trained on 158 thousand GPT-4 instruction examples.">
<defs><marker id="t354b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LLaVA: two stages</text>
<text class="s ac" x="20" y="52">Stage 1 — align</text>
<rect class="bx dash" x="20" y="62" width="110" height="44" rx="4"/>
<text class="s" x="75" y="82" text-anchor="middle">vision</text>
<text class="s m" x="75" y="98" text-anchor="middle">frozen</text>
<rect class="bxa" x="175" y="62" width="110" height="44" rx="4"/>
<text class="s" x="230" y="82" text-anchor="middle">projector W</text>
<text class="s" x="230" y="98" text-anchor="middle">train</text>
<rect class="bx dash" x="330" y="62" width="110" height="44" rx="4"/>
<text class="s" x="385" y="82" text-anchor="middle">LLM</text>
<text class="s m" x="385" y="98" text-anchor="middle">frozen</text>
<path class="ln" d="M130,84 H173" marker-end="url(#t354b)"/>
<path class="ln" d="M285,84 H328" marker-end="url(#t354b)"/>
<text class="s m" x="20" y="130">595K image-caption pairs, 8×A100, under 4 hours</text>
<path class="gr" d="M20,148 H460"/>
<text class="s ac" x="20" y="178">Stage 2 — instruct</text>
<rect class="bx dash" x="20" y="188" width="110" height="44" rx="4"/>
<text class="s" x="75" y="208" text-anchor="middle">vision</text>
<text class="s m" x="75" y="224" text-anchor="middle">frozen</text>
<rect class="bxa" x="175" y="188" width="110" height="44" rx="4"/>
<text class="s" x="230" y="208" text-anchor="middle">projector</text>
<text class="s" x="230" y="224" text-anchor="middle">train</text>
<rect class="bxa" x="330" y="188" width="110" height="44" rx="4"/>
<text class="s" x="385" y="208" text-anchor="middle">LLM</text>
<text class="s" x="385" y="224" text-anchor="middle">train</text>
<path class="ln" d="M130,210 H173" marker-end="url(#t354b)"/>
<path class="ln" d="M285,210 H328" marker-end="url(#t354b)"/>
<text class="s m" x="20" y="258">158K GPT-4-generated instructions, about 10 hours</text>
<text class="s ok" x="20" y="284">The vision tower never moves in either stage.</text>
</svg>
<figcaption>Stage 1 learns only the bridge; stage 2 teaches the LLM to follow image instructions. The vision encoder stays frozen throughout.</figcaption>
</figure>

LLaVA's recipe is the one to know because so much later work is a variation on it:

1. **Stage 1, projector pretraining.** Filter CC3M to ~595K image-caption pairs, freeze the vision encoder and the LLM, train only the projection matrix. It takes under 4 hours on 8×A100s.
2. **Stage 2, visual instruction tuning.** Generate 158K instruction-following conversations about images with text-only GPT-4 (the model never sees the image; it gets captions and boxes), then fine-tune the projector **and** the LLM while the vision encoder stays frozen. About 10 hours.
3. **Evaluate** on a synthetic instruction set and on ScienceQA, where LLaVA + GPT-4 reaches 92.53% (Liu et al., 2023, arXiv:2304.08485).

LLaVA-1.5 keeps the recipe and changes three things: CLIP-ViT-L-336px, a two-layer MLP projector, and academic VQA data with simple response formatting. The 13B model uses 1.2M public examples and finishes in about a day on one 8×A100 node, with state of the art on 11 benchmarks at the time (Liu et al., 2023, arXiv:2310.03744).

LLaVA-NeXT then adds AnyRes. Other branches of the same tree:

- **MiniGPT-4** aligns a frozen BLIP-2-style visual encoder to a frozen Vicuna with one projection layer, then adds a second-stage detailed-caption fine-tune to fix repetition and fragmentation (Zhu et al., 2023, arXiv:2304.10592).
- **ShareGPT4V** shows captions are the bottleneck: 100K GPT-4V captions, expanded to 1.2M with a caption model, improve LLaVA-7B/13B and Qwen-VL-Chat on MME and MMBench (Chen et al., 2023, arXiv:2311.12793).
- **Prismatic VLMs** sweep the design space (visual representation, base vs instruct LLM, optimization) and release 7–13B models that beat InstructBLIP and LLaVA v1.5 (Karamcheti et al., 2024, arXiv:2402.07865).
- **Mantis** shows multi-image ability can come from 721K instruction examples rather than hundreds of millions of interleaved pages, beating Idefics2 by 13 points on 8 multi-image benchmarks (Jiang et al., 2024, arXiv:2405.01483).
- **InternVL 2.5** is the open-source milestone: first open MLLM above 70% on MMMU, +3.7 from chain-of-thought (Chen et al., 2024, arXiv:2412.05271).

## Image understanding tasks

Four task shapes cover most products:

- **Describe** (captioning, summarization).
- **Answer** (VQA: open-ended, multiple-choice, yes/no).
- **Extract** (OCR, key information, tables, JSON).
- **Localize** (boxes, points, masks; Qwen2.5-VL outputs boxes or points, Molmo was built on a pointing dataset).

Counting, spatial relations and small text are the classic weak spots; object hallucination has its own benchmark family (POPE, HallusionBench; see below).

### Document parsing

Documents are images with structure: reading order, columns, headers, tables, formulas, figures. Three generations of approach:

1. **OCR then layout then parse.** Classic pipeline: OCR engine, layout model, table model. LayoutLMv3 is the representative pretrained document model, with unified text and image masking plus word-patch alignment (Huang et al., 2022, arXiv:2204.08387).
2. **OCR-free image-to-text.** Donut reads the page image and writes the target form directly (Kim et al., 2021, arXiv:2111.15664). Pix2Struct pretrains by parsing masked screenshots into simplified HTML, with variable-resolution input and the question rendered onto the image (Lee et al., 2022, arXiv:2210.03347). Nougat does scientific PDFs to markup with LaTeX math (Blecher et al., 2023, arXiv:2308.13418). GOT-OCR2.0 is a 580M unified model that emits markdown, TikZ, SMILES or Kern, and can be guided by coordinates or colors (Wei et al., 2024, arXiv:2409.01704).
3. **VLM page parsing.** A multimodal LLM reads the page and writes markdown/HTML directly. olmOCR fine-tunes a 7B VLM on 260K pages and reports $176 per million PDF pages versus over $6,240 with GPT-4o, plus olmOCR-Bench's 1,400 PDFs (Poznanski et al., 2025, arXiv:2502.18443). dots.ocr targets multilingual parsing and turns charts/diagrams into SVG (RedNote, arXiv:2512.02498).

Pipelines still win where determinism and structure matter: Docling pairs a DocLayNet layout model with TableFormer table structure and is MIT-licensed (Auer et al., 2024, arXiv:2408.09869); MinerU wraps PDF-Extract-Kit models with tuned pre/post rules (Wang et al., 2024, arXiv:2409.18839).

Why this is hard, in numbers: DocVQA has 50,000 questions over 12,000+ document images and humans score 94.36%, while models still trail badly on questions that need document structure (Mathew et al., 2020, arXiv:2007.00398). OmniDocBench evaluates both pipeline and end-to-end parsers over 9 document sources, 19 layout categories and 15 attribute labels (Ouyang et al., 2024, arXiv:2412.07626).

### Chart and table understanding

Charts add a second problem to OCR: the value is not written on the image, it must be inferred from bar height or axis position. Two strategies:

- **Translate to a table, then reason with text.** DePlot does plot→table translation and one-shot LLM reasoning, beating a fine-tuned SOTA by 24% on human-written ChartQA queries (Liu et al., 2022, arXiv:2212.10505).
- **Train the VLM on chart-specific tasks.** UniChart pretrains on low-level element extraction and high-level chart reasoning (Masry et al., 2023, arXiv:2305.14761); ChartLlama generates chart instruction data with GPT-4 and beats prior methods on ChartQA, chart-to-text and chart extraction (Han et al., 2023, arXiv:2311.16483).

ChartQA itself is 9.6K human-written plus 23.1K generated questions, with the human ones much harder (Masry et al., 2022, arXiv:2203.10244). InfographicVQA shows the messier case: text, graphics and data viz on one canvas (Mathew et al., 2021, arXiv:2104.12756).

Tables are harder than they look: a cell's meaning depends on row and column headers, merged cells and reading order. For text tables, structure-aware attention biases help (TableFormer, arXiv:2203.00274). For image tables, the practical advice is to ask for an explicit output format (HTML or markdown), check the row/column count, and keep the crop tight.

## Audio and video

Audio follows the same encoder-bridge pattern: Whisper's encoder plus a projector into a text decoder, trained on 680K hours (Radford et al., 2022, arXiv:2212.04356); Qwen-Audio covers speech, music and sound events with hierarchical tags (Chu et al., 2023, arXiv:2311.07919).

Video is images plus time. Qwen2-VL handles images and video in one paradigm with M-RoPE, where the temporal id increments per frame (Wang et al., 2024, arXiv:2409.12191); Gemini 1.5 demonstrates near-perfect retrieval over hours of video inside a multi-million-token context (Gemini Team, 2024, arXiv:2403.05530); Video-LLaVA unifies image and video representations before projection (Lin et al., 2023, arXiv:2311.10122). Video-MME is the reference benchmark: 900 videos, 254 hours, 2,700 question-answer pairs, with subtitles and audio as optional modalities (Fu et al., 2024, arXiv:2405.21075).

The practical cost is brutal: 8 frames of a 576-token image is already 4,608 tokens before the question.

## Prompting patterns

What the evidence supports:

- **Write the output shape.** LLaVA-1.5's gain came partly from "simple response formatting prompts" (Liu et al., 2023, arXiv:2310.03744). Ask for a label, a JSON object, a markdown table, or one sentence.
- **Ask for reasoning on hard visual questions.** MMMU-Pro finds chain-of-thought generally helps, while OCR-style prompts ("first transcribe the text") had minimal effect (Yue et al., 2024, arXiv:2409.02813).
- **Mark the regions.** Set-of-Mark overlays numbered segmentation regions on the image; GPT-4V with SoM beats a fully fine-tuned referring-expression model on RefCOCOg zero-shot (Yang et al., 2023, arXiv:2310.11441).
- **Crop, don't squint.** Small text at 1,000-token page scale is a resolution problem; send the region at full resolution.
- **Transcribe before answering for OCR.** Ask for verbatim text, preserve reading order, and say "if unreadable, write [?]" so the model has an exit other than invention.
- **For tables, demand a structure.** HTML or markdown with headers; then ask the question over that structure.
- **Localize with coordinates when the model supports it.** Qwen2.5-VL returns boxes or points (Bai et al., 2025, arXiv:2502.13923); Molmo was trained for pointing (Deitke et al., 2024, arXiv:2409.17146).
- **One image, one job.** Multi-image prompts work (Mantis), but label each image ("Image A: …") and avoid asking the model to diff things it cannot align.

## Production architectures

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A request with an image URL is turned into a prompt with N placeholder tokens. The scheduler budgets encoder work, the encoder runs once, its output is cached by hash, and the vectors are written over the placeholder rows before the LLM runs.">
<defs><marker id="t354c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Serving a VLM request</text>
<rect class="bx" x="20" y="40" width="130" height="36" rx="4"/>
<text class="s" x="85" y="63" text-anchor="middle">text + image URL</text>
<rect class="bxa" x="175" y="40" width="130" height="36" rx="4"/>
<text class="s" x="240" y="63" text-anchor="middle">prompt: N placeholders</text>
<rect class="bx" x="330" y="40" width="130" height="36" rx="4"/>
<text class="s" x="395" y="63" text-anchor="middle">tokenizer</text>
<path class="ln" d="M150,58 H173" marker-end="url(#t354c)"/>
<path class="ln" d="M305,58 H328" marker-end="url(#t354c)"/>
<rect class="bxw" x="175" y="100" width="130" height="36" rx="4"/>
<text class="s" x="240" y="123" text-anchor="middle">encoder budget</text>
<rect class="bxa" x="175" y="160" width="130" height="36" rx="4"/>
<text class="s" x="240" y="183" text-anchor="middle">vision encoder</text>
<rect class="bxo" x="330" y="160" width="130" height="36" rx="4"/>
<text class="s" x="395" y="183" text-anchor="middle">cache by hash</text>
<rect class="bx" x="175" y="220" width="285" height="30" rx="4"/>
<text class="s" x="317" y="240" text-anchor="middle">splice vectors into placeholder rows → LLM</text>
<path class="ln" d="M240,76 V98" marker-end="url(#t354c)"/>
<path class="ln" d="M240,136 V158" marker-end="url(#t354c)"/>
<path class="ln" d="M305,178 H328" marker-end="url(#t354c)"/>
<path class="ln" d="M395,196 V218" marker-end="url(#t354c)"/>
<path class="ln" d="M240,196 V218" marker-end="url(#t354c)"/>
<text class="s m" x="20" y="106">scheduler decides</text>
<text class="s m" x="20" y="124">when to encode</text>
<text class="s m" x="20" y="180">runs once per</text>
<text class="s m" x="20" y="198">unique image</text>
</svg>
<figcaption>The image must become tokens before the LLM runs: placeholder rows reserve the space, and the encoder output is cached by content hash.</figcaption>
</figure>

vLLM's design is the clearest published example. The frontend loads the media, the chat template inserts placeholder text, and the tokenizer produces ids. The processor returns tokens, multimodal kwargs, one hash per item, and a placeholder range per item. The scheduler budgets encoder compute and reuses cached encoder outputs by hash. The worker runs the vision encoder, stores its output in an encoder cache keyed by hash, then gathers the slices and overwrites the placeholder rows of the token embedding with the encoder vectors. Position ids, attention and KV cache all count those rows as ordinary tokens (vLLM design docs, `docs/design/mm_processing.md`, summarized in this site's vLLM guide, section 13).

Consequences for anyone running this in production:

- **Prefill grows with image tokens.** A 1,000-token page adds ~1,000 prompt tokens; 20 pages in one request is 20K+ tokens before the question.
- **KV cache grows too.** Visual tokens stay in the cache like any other prompt token, so long documents cost memory as well as time.
- **Encoder output caching pays off.** The same image in different questions is encoded once, keyed by hash.
- **Prompt caching pays off.** A repeated document prefix can skip prefill.
- **Resolution is the main cost dial.** Tiling doubles or quadruples tokens; native resolution makes it proportional to pixels. Downscaling a screenshot you don't need at full resolution is the cheapest optimization.

## Multimodal benchmarks

| Benchmark | What it measures | Size / detail | Reference number |
|---|---|---|---|
| VQAv2 | open-ended natural-image VQA | classic | — |
| TextVQA | reading text in images | 45,336 questions, 28,408 images | (Singh et al., 2019) |
| DocVQA | document images + questions | 50K questions, 12K+ images | human 94.36% |
| ChartQA | chart QA with reasoning | 9.6K human + 23.1K generated | — |
| InfographicVQA | text + graphics + charts | infographic documents | — |
| OCRBench | OCR-heavy LMM evaluation | 29 datasets | — |
| OmniDocBench | PDF parsing, end-to-end and per task | 9 sources, 19 layout classes, 15 attributes | — |
| MMMU | college-level multi-discipline reasoning | 11.5K questions, 30 subjects, 183 subfields, 30 image types | GPT-4V 56%, Gemini Ultra 59% |
| MMMU-Pro | robust MMMU: no text-only shortcut, augmented options, vision-only input | 3-step filter | 16.8–26.9% absolute drop |
| MathVista | math reasoning in visual contexts | 6,141 examples from 28 datasets | GPT-4V 49.9% |
| MMBench | fine-grained ability, bilingual | CircularEval | — |
| MM-Vet | integrated capabilities | 6 capabilities, LLM evaluator | — |
| POPE | object hallucination | polling-based queries | — |
| HallusionBench | language hallucination + visual illusion | 346 images, 1,129 questions | GPT-4V 31.42% question-pair |
| Video-MME | video understanding | 900 videos, 254 hours, 2,700 QA | — |

How to read them:

- **A benchmark is a task sample, not a capability.** MMMU is multiple-choice expert reasoning; DocVQA is short-answer document reading; ChartQA is chart reasoning. A model can top one and fail another.
- **Pro-style hardening matters.** MMMU's 56–59% for GPT-4V/Gemini Ultra looked impressive until MMMU-Pro showed a 16.8–26.9 point drop once text-only shortcuts were removed (Yue et al., 2024, arXiv:2409.02813).
- **Hallucination is its own axis.** POPE asks polling questions about objects; HallusionBench pairs questions with counterfactuals to separate language priors from visual perception (Li et al., 2023, arXiv:2305.10355; Guan et al., 2023, arXiv:2310.14566).
- **Judges and answer parsers hide errors.** MM-Vet uses an LLM evaluator; MMBench uses CircularEval and an LLM to map free-form answers to choices (Yu et al., 2023, arXiv:2308.02490; Liu et al., 2023, arXiv:2307.06281).
- **Watch contamination and saturation.** Numbers on old benchmarks creep toward human, then stop telling you anything. Prefer held-out or recent benchmarks for decisions.

## Lineage

| Year | Work | What it added |
|---|---|---|
| 2020 | ViT (arXiv:2010.11929) | patches + Transformer = vision backbone |
| 2021 | CLIP (arXiv:2103.00020) | 400M image-text pairs, zero-shot transfer |
| 2021 | Donut (arXiv:2111.15664) | OCR-free document understanding |
| 2022 | Flamingo (arXiv:2204.14198) | Perceiver Resampler + gated cross-attention, few-shot |
| 2022 | Pix2Struct (arXiv:2210.03347) | screenshot parsing pretraining, variable resolution |
| 2022 | Whisper (arXiv:2212.04356) | 680K hours speech, zero-shot transfer |
| 2022 | DePlot (arXiv:2212.10505) | plot→table→LLM reasoning |
| 2023 | BLIP-2 (arXiv:2301.12597) | Q-Former with 32 queries |
| 2023 | SigLIP (arXiv:2303.15343) | sigmoid loss, batch-size decoupling |
| 2023 | LLaVA (arXiv:2304.08485) | linear projector + visual instruction tuning |
| 2023 | MiniGPT-4 (arXiv:2304.10592) | one layer + advanced LLM |
| 2023 | Qwen-VL (arXiv:2308.12966) | grounding + text reading, multi-stage training |
| 2023 | Nougat (arXiv:2308.13418) | scientific PDF → markup |
| 2023 | LLaVA-1.5 (arXiv:2310.03744) | MLP projector, academic data, 11 benchmarks |
| 2023 | Gemini 1.0 (arXiv:2312.11805) | natively multimodal family |
| 2023 | InternVL (arXiv:2312.14238) | 6B vision encoder aligned to LLM |
| 2024 | LLaVA-NeXT (blog) | AnyRes tiling |
| 2024 | Gemini 1.5 (arXiv:2403.05530) | million-token multimodal context |
| 2024 | Chameleon (arXiv:2405.09818) | early-fusion token-based mixed modality |
| 2024 | Idefics2 (arXiv:2405.02246) | what matters when building VLMs |
| 2024 | Cambrian-1 (arXiv:2406.16860) | vision-centric study, SVA connector |
| 2024 | Docling (arXiv:2408.09869) | layout + TableFormer document pipeline |
| 2024 | Qwen2-VL (arXiv:2409.12191) | dynamic resolution, 2×2 merge, M-RoPE |
| 2024 | Janus (arXiv:2410.13848) | decoupled understanding/generation encoders |
| 2024 | InternVL 2.5 (arXiv:2412.05271) | first open MLLM above 70% MMMU |
| 2024 | OmniDocBench (arXiv:2412.07626) | document-parsing benchmark |
| 2025 | SigLIP 2 (arXiv:2502.14786) | multilingual, captioning, native aspect ratio |
| 2025 | Qwen2.5-VL (arXiv:2502.13923) | native-resolution ViT, absolute time, grounding |
| 2025 | olmOCR (arXiv:2502.18443) | 7B page parser at $176/M pages |
| 2025 | Gemma 3 (arXiv:2503.19786) | open 1–27B multimodal family |
| 2025 | Kimi-VL (arXiv:2504.07491) | MoE VLM, MoonViT native resolution |

## Failure modes and gotchas

- **Object hallucination.** The model names things that are not there, especially common objects cued by the question. POPE exists for this; prompt with "list only what is visible" and verify.
- **Counting.** VLMs are weak at exact counts above small numbers; ask for a marked enumeration or a crop.
- **Small text.** Resizing a page to 336 px destroys it. Use native resolution, tiling or crops.
- **Spatial relations.** Left/right, above/below and 3D relations are unreliable; box/point output helps when the model supports it.
- **Chart values.** The model reads labels but guesses bar heights; translating to a table first is more reliable.
- **Multi-image mix-ups.** With several images, the model can attribute a detail to the wrong one; label them.
- **Long context dilution.** Many images in one context compete; the retrieval quality of the model matters as much as its window size.
- **Benchmark over-trust.** See the benchmark section: hardened variants and hallucination tests often tell a different story than the headline number.

## Sources

Primary papers and reports, all read for this note:

- Dosovitskiy et al., *An Image is Worth 16x16 Words*, arXiv:2010.11929
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), arXiv:2103.00020
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), arXiv:2303.15343
- Tschannen et al., *SigLIP 2*, arXiv:2502.14786
- Alayrac et al., *Flamingo*, arXiv:2204.14198
- Li et al., *BLIP-2*, arXiv:2301.12597
- Dai et al., *InstructBLIP*, arXiv:2305.06500
- Liu et al., *Visual Instruction Tuning* (LLaVA), arXiv:2304.08485
- Liu et al., *Improved Baselines with Visual Instruction Tuning* (LLaVA-1.5), arXiv:2310.03744
- LLaVA-NeXT blog, https://llava-vl.github.io/blog/2024-01-30-llava-next/
- Zhu et al., *MiniGPT-4*, arXiv:2304.10592
- Chen et al., *ShareGPT4V*, arXiv:2311.12793
- Karamcheti et al., *Prismatic VLMs*, arXiv:2402.07865
- Jiang et al., *Mantis*, arXiv:2405.01483
- McKinzie et al., *MM1*, arXiv:2403.09611
- Tong et al., *Cambrian-1*, arXiv:2406.16860
- Dehghani et al., *NaViT*, arXiv:2307.06304
- Wang et al., *Qwen-VL*, arXiv:2308.12966
- Wang et al., *Qwen2-VL*, arXiv:2409.12191
- Bai et al., *Qwen2.5-VL*, arXiv:2502.13923
- Chen et al., *InternVL*, arXiv:2312.14238
- Chen et al., *InternVL 2.5*, arXiv:2412.05271
- Chen et al., *Kimi-VL*, arXiv:2504.07491
- Agrawal et al., *Pixtral 12B*, arXiv:2410.07073
- Beyer et al., *PaliGemma*, arXiv:2407.07726
- Team Chameleon, *Chameleon*, arXiv:2405.09818
- Wu et al., *Janus*, arXiv:2410.13848
- Zhou et al., *Transfusion*, arXiv:2408.11039
- Gemini Team, *Gemini 1.0*, arXiv:2312.11805 and *Gemini 1.5*, arXiv:2403.05530
- Gemma Team, *Gemma 3*, arXiv:2503.19786
- Llama Team, *The Llama 3 Herd of Models*, arXiv:2407.21783
- Adept, *Fuyu-8B model card*, https://huggingface.co/adept/fuyu-8b
- Mathew et al., *DocVQA*, arXiv:2007.00398
- Kim et al., *Donut*, arXiv:2111.15664
- Lee et al., *Pix2Struct*, arXiv:2210.03347
- Blecher et al., *Nougat*, arXiv:2308.13418
- Huang et al., *LayoutLMv3*, arXiv:2204.08387
- Auer et al., *Docling Technical Report*, arXiv:2408.09869
- Wang et al., *MinerU*, arXiv:2409.18839
- Wei et al., *GOT-OCR2.0*, arXiv:2409.01704
- Poznanski et al., *olmOCR*, arXiv:2502.18443
- RedNote, *dots.ocr*, https://github.com/rednote-hilab/dots.ocr, arXiv:2512.02498
- Ouyang et al., *OmniDocBench*, arXiv:2412.07626
- Masry et al., *ChartQA*, arXiv:2203.10244
- Liu et al., *DePlot*, arXiv:2212.10505
- Masry et al., *UniChart*, arXiv:2305.14761
- Han et al., *ChartLlama*, arXiv:2311.16483
- Mathew et al., *InfographicVQA*, arXiv:2104.12756
- TableFormer (text tables), arXiv:2203.00274
- Singh et al., *TextVQA*, arXiv:1904.08920
- Liu et al., *OCRBench*, arXiv:2305.07895
- Yue et al., *MMMU*, arXiv:2311.16502
- Yue et al., *MMMU-Pro*, arXiv:2409.02813
- Lu et al., *MathVista*, arXiv:2310.02255
- Liu et al., *MMBench*, arXiv:2307.06281
- Yu et al., *MM-Vet*, arXiv:2308.02490
- Li et al., *POPE*, arXiv:2305.10355
- Guan et al., *HallusionBench*, arXiv:2310.14566
- Fu et al., *Video-MME*, arXiv:2405.21075
- Lin et al., *Video-LLaVA*, arXiv:2311.10122
- Radford et al., *Whisper*, arXiv:2212.04356
- Chu et al., *Qwen-Audio*, arXiv:2311.07919
- Yang et al., *Set-of-Mark*, arXiv:2310.11441
- Prumerge: Shang et al., *LLaVA-PruMerge*, arXiv:2403.15388
- M3: Cai et al., *Matryoshka Multimodal Models*, arXiv:2405.17430

Official docs:

- OpenAI, *Vision* guide, https://platform.openai.com/docs/guides/vision (tile rule: 2048 px fit, 768 px shortest side, 512 px tiles, base + tile tokens)
- Anthropic, *Vision* docs, https://docs.anthropic.com/en/docs/build-with-claude/vision (28×28 px patches; 1000×1000 ≈ 1,296 tokens)
- vLLM design docs, `docs/design/mm_processing.md`, as summarized in this site's vLLM guide section 13
