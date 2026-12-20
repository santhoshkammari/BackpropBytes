# 354 — Multimodal LLMs

**Part:** Large Language Models > Building With LLMs — Prompting, Structured Output, Context & RAG
**Status:** done
**Started:** 2026-12-20
**Method:** Hunt sources → read the model families and their papers → notes → report

## What we are looking at

A multimodal LLM takes more than text in, and still answers in text. The common case is a vision-language model (VLM): an image encoder, a connector, and a text decoder. Audio and video reuse the same shape with a different encoder. The interesting decisions are not "which model" but:

- how the image becomes tokens,
- how many tokens it costs,
- which pieces get trained, and in what order,
- what fails when the input is a scanned document instead of a photo.

Sources: HF "Vision Language Models Explained" (2024), HF "VLMs: better, faster, stronger" (2025), the LLaVA / LLaVA-1.5 / LLaVA-NeXT papers and blog, Flamingo, BLIP-2, Qwen2-VL, SigLIP, PaLI, Donut, LayoutLMv3, Pix2Struct, and the vLLM multimodal-input docs.

---

## 1. The anatomy: encoder → connector → LLM

Every VLM in this survey is the same three boxes.

1. **Vision encoder.** Usually a ViT pretrained on image-text pairs (CLIP, SigLIP), sometimes a self-supervised ViT (DINOv2), sometimes a CNN. It turns an image into a grid of patch vectors.
2. **Connector (projector).** A small trainable module that maps encoder width to the LLM's embedding width. LLaVA uses a 2-layer MLP; BLIP-2 uses a Q-Former; Flamingo uses a Perceiver Resampler.
3. **LLM.** A causal text decoder. Once the visual vectors are in its input sequence, it needs no special machinery: the image is just rows it attends to.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Image goes to a vision encoder, then a connector, then is spliced into the LLM's embedding sequence together with text tokens; the LLM emits text.">
<defs><marker id="r354a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The three boxes</text>
<rect class="bxa" x="20" y="44" width="100" height="40" rx="6"/><text x="34" y="62">image</text><text class="s m" x="34" y="77">224–1344 px</text>
<path class="ln" d="M120,64 H150" marker-end="url(#r354a)"/>
<rect class="bx" x="150" y="44" width="110" height="40" rx="6"/><text x="164" y="62">vision encoder</text><text class="s m" x="164" y="77">ViT / SigLIP</text>
<path class="ln" d="M260,64 H290" marker-end="url(#r354a)"/>
<rect class="bxa" x="290" y="44" width="110" height="40" rx="6"/><text x="304" y="62">connector</text><text class="s m" x="304" y="77">MLP / resampler</text>
<path class="ln" d="M345,84 V116" marker-end="url(#r354a)"/>
<rect class="bx" x="150" y="116" width="250" height="40" rx="6"/><text x="164" y="134">LLM input sequence</text><text class="s mono m" x="164" y="149">[text] + [visual tokens] + [text]</text>
<path class="ln" d="M275,156 V178" marker-end="url(#r354a)"/>
<text class="mono" x="275" y="198" text-anchor="middle">answer text</text>
</svg>
<figcaption>Only the connector is new. The encoder is pretrained, the LLM is pretrained, and the connector is the trainable bridge.</figcaption>
</figure>

The HF VLM guide (2024) puts it plainly: a VLM combines a vision model and a language model, and the "multimodal projector" is what aligns image features with the text embedding space. vLLM's multimodal docs show the same split at serving time: the API takes `image_url` / `video_url` / `audio_url`, the model's own processor turns them into embeddings, and the LLM does the rest.

---

## 2. How many tokens does an image cost?

This is the number that decides your bill, your latency, and your context budget.

For a plain ViT patch grid:

```
N = (H / p) × (W / p)
```

- 336 × 336 with 14 px patches: 24 × 24 = **576** tokens.
- 448 × 448 with 14 px patches: 32 × 32 = **1024** tokens.

Qwen2-VL adds a 2 × 2 patch merge before the LLM, so four patches become one token and one token covers 28 × 28 px:

```
N = (H / p) × (W / p) / m²        m = 2 for Qwen2-VL
```

A 336² image at 28 px/token becomes 144 tokens. But the merge is also why Qwen2-VL can afford to take the whole page: its documented per-image token range runs from 4 to 16384, defaulting to a cap rather than a fixed 576.

Why this matters for documents: an A4 page at 300 dpi is 2480 × 3508 = 8.70M pixels. At 28 × 28 px per token that is about **11,100 tokens for one page**. At 14 px/token it is four times as much. A 100-page PDF is therefore a context and prefill problem before it is a model-quality problem.

<figure class="dg">
<svg viewBox="0 0 480 200" role="img" aria-label="Two grids: a 4 by 4 patch grid maps to 16 tokens; merged 2 by 2 it maps to 4 tokens. Below, the formula N equals H over p times W over p divided by m squared.">
<text class="h" x="20" y="22">Merging: 4 patches → 1 token</text>
<rect class="bx" x="24" y="40" width="20" height="20"/><rect class="bx" x="44" y="40" width="20" height="20"/><rect class="bx" x="64" y="40" width="20" height="20"/><rect class="bx" x="84" y="40" width="20" height="20"/>
<rect class="bx" x="24" y="60" width="20" height="20"/><rect class="bx" x="44" y="60" width="20" height="20"/><rect class="bx" x="64" y="60" width="20" height="20"/><rect class="bx" x="84" y="60" width="20" height="20"/>
<rect class="bx" x="24" y="80" width="20" height="20"/><rect class="bx" x="44" y="80" width="20" height="20"/><rect class="bx" x="64" y="80" width="20" height="20"/><rect class="bx" x="84" y="80" width="20" height="20"/>
<rect class="bx" x="24" y="100" width="20" height="20"/><rect class="bx" x="44" y="100" width="20" height="20"/><rect class="bx" x="64" y="100" width="20" height="20"/><rect class="bx" x="84" y="100" width="20" height="20"/>
<text class="s m" x="24" y="138">16 patch vectors</text>
<path class="ln" d="M116,80 H150" marker-end="url(#r354b)"/>
<defs><marker id="r354b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="160" y="46" width="40" height="40"/><rect class="bxa" x="200" y="46" width="40" height="40"/>
<rect class="bxa" x="160" y="86" width="40" height="40"/><rect class="bxa" x="200" y="86" width="40" height="40"/>
<text class="s m" x="160" y="146">4 merged tokens</text>
<text class="mono" x="290" y="70">N = (H/p)(W/p)/m²</text>
<text class="s m" x="290" y="94">p = patch px, m = merge</text>
<text class="s m" x="290" y="116">more px = more KV cache</text>
</svg>
<figcaption>The merge is a lossy compression: it is the cheapest way to cut token count, and it is what makes high-resolution input affordable.</figcaption>
</figure>

### Dynamic resolution

Fixed 224² or 336² input wastes tokens on a tiny icon and loses detail on a scanned invoice. Qwen2-VL's **Naive Dynamic Resolution** encodes the image at its native grid and lets the sequence length vary; it also removes the absolute position embeddings and uses 2D-RoPE so the model knows where a patch sits. LLaVA-NeXT does a simpler version: split the image into a grid of 336² crops (plus a resized whole-image view), so a high-res image becomes several hundred extra tokens. Its "AnyRes" grid choices are 2×2, 1×{2,3,4}, {2,3,4}×1, up to 672×672, i.e. 4× the pixels of LLaVA-1.5.

---

## 3. The connector zoo

Three families, one trade-off each.

### MLP projector (LLaVA, Qwen2-VL)

Keep every patch, change only the width. LLaVA-1.5 showed a 2-layer GELU MLP beats a single linear layer, and that this "surprisingly powerful and data-efficient" connector is enough to make a strong LMM with 1.2M training samples. Cheap, simple, and the token count stays high.

### Query resampler (BLIP-2 Q-Former, Flamingo Perceiver Resampler)

Compress all patches into a fixed set of learned queries with cross-attention:

- **BLIP-2:** 32 query tokens, a 12-layer Q-Former that cross-attends to image features every 2 layers, two-stage training with a frozen encoder and a frozen LLM. It beat Flamingo-80B by 8.7% on zero-shot VQAv2 with 54× fewer trainable parameters (HF BLIP-2 docs; paper arXiv:2301.12597).
- **Flamingo:** a Perceiver Resampler squeezes variable-length visual features into 64 latents, then gated cross-attention layers (tanh gate, initialized at zero) are inserted into the frozen LM. That is why Flamingo can do few-shot in-context learning over interleaved images and text without touching the LM weights (arXiv:2204.14198).

Fixed budget is a blessing and a curse: cheap at inference, but 32–64 vectors cannot hold a page of small print.

### Cross-attention without changing the text stream

Flamingo's gated cross-attention keeps the image out of the text sequence, so the text stream stays short. The cost is new layers inside the LLM, which makes serving and weight surgery harder than an MLP.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three connector rows: MLP keeps every patch and changes width; a resampler maps many patches to a fixed number of queries; cross-attention adds layers into the LLM while the image stays outside the text stream.">
<text class="h" x="20" y="22">Connector trade-offs</text>
<text class="h" x="20" y="50">MLP</text>
<rect class="bx" x="20" y="62" width="16" height="16"/><rect class="bx" x="38" y="62" width="16" height="16"/><rect class="bx" x="56" y="62" width="16" height="16"/><rect class="bx" x="74" y="62" width="16" height="16"/><rect class="bx" x="92" y="62" width="16" height="16"/>
<path class="ln" d="M110,70 H132" marker-end="url(#r354c)"/>
<defs><marker id="r354c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="138" y="62" width="16" height="16"/><rect class="bxa" x="156" y="62" width="16" height="16"/><rect class="bxa" x="174" y="62" width="16" height="16"/><rect class="bxa" x="192" y="62" width="16" height="16"/><rect class="bxa" x="210" y="62" width="16" height="16"/>
<text class="s m" x="240" y="74">all patches, wider</text>
<text class="h" x="20" y="110">resampler</text>
<rect class="bx" x="20" y="122" width="16" height="16"/><rect class="bx" x="38" y="122" width="16" height="16"/><rect class="bx" x="56" y="122" width="16" height="16"/><rect class="bx" x="74" y="122" width="16" height="16"/><rect class="bx" x="92" y="122" width="16" height="16"/><rect class="bx" x="110" y="122" width="16" height="16"/>
<path class="ln" d="M132,130 H154" marker-end="url(#r354c)"/>
<rect class="bxa" x="160" y="122" width="16" height="16"/><rect class="bxa" x="178" y="122" width="16" height="16"/>
<text class="s m" x="210" y="134">fixed 32–64 queries</text>
<text class="h" x="20" y="170">cross-attn</text>
<rect class="bxa" x="20" y="182" width="16" height="16"/><rect class="bxa" x="38" y="182" width="16" height="16"/>
<rect class="bx dash" x="62" y="182" width="70" height="16"/><text class="s mono m" x="97" y="194" text-anchor="middle">x-attn</text>
<rect class="bx" x="138" y="182" width="16" height="16"/><rect class="bx" x="156" y="182" width="16" height="16"/>
<text class="s m" x="186" y="194">image outside text</text>
<text class="s m" x="20" y="228">Short text stream wins latency; dense image detail wants the MLP.</text>
</svg>
<figcaption>Resampler and cross-attention buy a short sequence; the MLP buys detail. Document work usually needs the detail.</figcaption>
</figure>

---

## 4. Training: the three stages

The standard recipe for an open VLM (LLaVA is the clearest published example):

1. **Alignment / projector warm-up.** Freeze encoder and LLM, train only the connector on image-caption pairs. LLaVA used 558K pairs. The projector learns to put visual features where the frozen LLM expects embeddings.
2. **Instruction tuning.** Unfreeze the LLM (and often keep the encoder frozen) and train on visual instruction data. LLaVA used 665K examples, with a learning rate of 2e-5 after 1e-3 in stage 1. LLaVA-1.5 13B takes about a day on 8×A100s.
3. **Preference / task tuning (optional).** DPO, RLHF or task-specific SFT for OCR, charts, grounding or safety.

SigLIP is the encoder detail worth knowing here: it replaces CLIP's softmax contrastive loss with a pairwise sigmoid loss, which drops the need for a global view of all pairwise similarities and makes very large batch training cheaper (arXiv:2303.15343). Better encoders are why later VLMs improved without changing the connector.

<figure class="dg">
<svg viewBox="0 0 480 210" role="img" aria-label="Three training stages. Stage 1 freezes encoder and LLM and trains the projector on caption pairs. Stage 2 trains the LLM and projector on instructions. Stage 3 tunes preferences or tasks. Each stage shows which blocks are frozen or trainable.">
<text class="h" x="20" y="22">Three stages, three frozen patterns</text>
<text x="20" y="56">stage 1</text>
<rect class="bx" x="90" y="40" width="70" height="26"/><text class="s" x="125" y="57" text-anchor="middle">encoder</text>
<rect class="bxa" x="170" y="40" width="70" height="26"/><text class="s" x="205" y="57" text-anchor="middle">projector</text>
<rect class="bx" x="250" y="40" width="70" height="26"/><text class="s" x="285" y="57" text-anchor="middle">LLM</text>
<text class="s m" x="336" y="57">captions, 558K</text>
<text x="20" y="106">stage 2</text>
<rect class="bx" x="90" y="90" width="70" height="26"/><text class="s" x="125" y="107" text-anchor="middle">encoder</text>
<rect class="bxa" x="170" y="90" width="70" height="26"/><text class="s" x="205" y="107" text-anchor="middle">projector</text>
<rect class="bxa" x="250" y="90" width="70" height="26"/><text class="s" x="285" y="107" text-anchor="middle">LLM</text>
<text class="s m" x="336" y="107">instructions, 665K</text>
<text x="20" y="156">stage 3</text>
<rect class="bx" x="90" y="140" width="70" height="26"/><text class="s" x="125" y="157" text-anchor="middle">encoder</text>
<rect class="bxa" x="170" y="140" width="70" height="26"/><text class="s" x="205" y="157" text-anchor="middle">projector</text>
<rect class="bxa" x="250" y="140" width="70" height="26"/><text class="s" x="285" y="157" text-anchor="middle">LLM</text>
<text class="s m" x="336" y="157">DPO / task SFT</text>
<text class="s m" x="90" y="194">filled = trainable, outline = frozen</text>
</svg>
<figcaption>The order matters: a randomly initialized projector would push noise into the LLM, so stage 1 trains it against a frozen model first.</figcaption>
</figure>

---

## 5. Vision-language tasks and benchmarks

- **VQA / captioning / reasoning:** VQAv2, GQA, TextVQA, ChartQA, ScienceQA, MMMU.
- **OCR and documents:** OCRBench, DocVQA, InfographicsVQA.
- **Grounding:** RefCOCO, pointing and bounding-box output.
- **Video:** MVBench, video QA.

What a score means: VQAv2 measures short-answer visual questions, while TextVQA and ChartQA require reading text inside the image, which is where the token budget bites. MMMU is the multi-discipline reasoning test that separates "sees" from "thinks".

### Document and OCR routes

Documents are the hard mode because the important signal is small, high-contrast text, not a cat.

- **OCR-then-LLM.** Run a text detector/recognizer, then feed text (and boxes) to the LLM. LayoutLMv3 is the classic pretrained version: unified text and image masking plus word-patch alignment (arXiv:2204.08387). Accurate, but the pipeline inherits OCR errors and loses visuals like stamps and signatures.
- **OCR-free encoder-decoder.** Donut maps the image straight to JSON, no text detector (arXiv:2111.15664). Pix2Struct pretrains by parsing web page screenshots at variable resolution (arXiv:2210.03347). Great for structured forms, weaker on dense free text.
- **VLM with a big token budget.** Qwen2-VL, LLaVA-NeXT and PaLI-style models read the page as many patches. PaLI (arXiv:2209.06794) showed that scaling the vision backbone and the text encoder together is better than scaling one side, and it handles many languages.

Practical rule: if the page has tables, handwriting, or small legal text, budget for thousands of tokens per page and measure OCRBench/DocVQA rather than trusting a demo.

---

## 6. Prompting and production

Prompting a VLM is close to prompting an LLM, with two extra habits:

- **Tell it where to look.** Crop the region you care about instead of asking about a whole 4K screenshot.
- **Ask for structure.** JSON, tables, or bounding boxes are easier to verify than prose.
- **Put the image first** in many models; ordering affects attention budget.
- **Say when you cannot see.** Low resolution hides things, and a confident guess is the common failure.

Serving details from vLLM's multimodal docs:

- Media come as `image_url`, `video_url`, `audio_url` (URL or base64 data URI).
- A processor runs before the LLM; encoder and LLM may be scheduled separately.
- `--allowed-media-domains` limits which domains the server may fetch, to stop SSRF.
- Multimodal caches (encoder cache, prefix cache) matter because the same image is often asked about many times.

---

## Recall

1. Why is 336²/14 = 576 tokens, and what does Qwen2-VL's 2×2 merge change?
2. What does the projector learn in stage 1, and why freeze the LLM?
3. When would you pick a Q-Former over an MLP?
4. Why is a scanned A4 page expensive before any model runs?
5. What does Donut skip that LayoutLMv3 does not?

## Key facts

- Token count = (H/p)(W/p)/m². 336² at p=14 → 576; 448² → 1024; Qwen2-VL m=2 → 28×28 px per token.
- A4 at 300 dpi ≈ 8.70M px ≈ 11,100 tokens at 28 px/token.
- LLaVA: 558K captions (projector only) → 665K instructions (LLM unfrozen); LR 1e-3 → 2e-5; ~1 day on 8×A100 for 13B.
- LLaVA-1.5: CLIP ViT-L/14-336 + 2-layer GELU MLP, 1.2M samples.
- BLIP-2: 32 queries, 12-layer Q-Former, cross-attn every 2 layers; beats Flamingo-80B by 8.7% zero-shot VQAv2 with 54× fewer trainable params.
- Flamingo: 64-latent Perceiver Resampler + gated cross-attention (tanh gate, zero init) in a frozen LM.
- Qwen2-VL: Naive Dynamic Resolution + M-RoPE (temporal, height, width), ~600M ViT, 4–16384 tokens per image.
- SigLIP: pairwise sigmoid loss instead of softmax contrastive.
- Donut: OCR-free image → JSON. LayoutLMv3: text + layout + image with unified masking. Pix2Struct: screenshot parsing at variable resolution.
- LM loss applies to text tokens only; image positions get label -100.
