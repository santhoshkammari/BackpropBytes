# 274 — Documents & OCR

**Part:** 07 Computer Vision > Object Detection
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers → deep read → cross-check with repos and benchmark docs → report

## Why this sits under object detection

A PDF page is an image. Before anything can read a word, something has to decide *where* the words are: this rectangle is a title, that one is a table, this one is a figure caption, that thin strip is a page header. That is object detection with document-specific classes and brutal scale variation. Everything downstream consumes the boxes.

The classic document-AI pipeline has five stages:

1. **Render** the page (PDF → image, often 144–200 dpi).
2. **Layout detection**: one box and one class per layout element.
3. **Recognition**: text OCR inside text boxes, LaTeX inside formula boxes, HTML inside table boxes.
4. **Relation / reading order**: decide which block comes next.
5. **Post-process**: merge, drop headers/footers, emit Markdown or JSON.

The three systems in this topic attack different slices of that pipeline:

- **DocLayout-YOLO** does stage 2 only, as fast as it can.
- **DeepSeek-OCR** is an end-to-end VLM that treats the page image as *compressed text*.
- **dots.ocr** is one VLM that emits layout, content and reading order in a single sequence.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A page image goes to a layout detector, which outputs classified boxes. Each box goes to the right recognizer: text to text, table to HTML, formula to LaTeX. Reading order sorts the blocks, and the result is a JSON list of box, category and text tuples that becomes Markdown.">
<defs><marker id="r274a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r274b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Page image → structured text</text>
<rect class="bx" x="30" y="40" width="96" height="120"/>
<line class="gr" x1="42" y1="62" x2="112" y2="62"/>
<line class="gr" x1="42" y1="78" x2="112" y2="78"/>
<line class="gr" x1="42" y1="94" x2="112" y2="94"/>
<line class="gr" x1="42" y1="110" x2="90" y2="110"/>
<rect class="bxa" x="42" y="120" width="70" height="26"/>
<text class="s m" x="78" y="176" text-anchor="middle">page</text>
<text class="s m" x="78" y="192" text-anchor="middle">H × W × 3</text>
<path class="la" d="M130,100 H190" marker-end="url(#r274b)"/>
<text class="s ac" x="160" y="90" text-anchor="middle">detect</text>
<rect class="bx" x="196" y="34" width="120" height="132" rx="6"/>
<rect class="bxo" x="208" y="46" width="96" height="16"/>
<text class="s" x="256" y="58" text-anchor="middle">title</text>
<rect class="bx" x="208" y="68" width="96" height="30"/>
<text class="s" x="256" y="87" text-anchor="middle">text</text>
<rect class="bxa" x="208" y="104" width="96" height="30"/>
<text class="s" x="256" y="123" text-anchor="middle">table</text>
<rect class="bxw" x="208" y="140" width="96" height="18"/>
<text class="s" x="256" y="153" text-anchor="middle">figure</text>
<text class="s m" x="256" y="182" text-anchor="middle">(class, box, score)</text>
<path class="ln" d="M320,100 H380" marker-end="url(#r274a)"/>
<text class="s m" x="350" y="90" text-anchor="middle">crop</text>
<rect class="bx" x="386" y="34" width="80" height="26"/><text class="s" x="426" y="52" text-anchor="middle">text OCR</text>
<rect class="bx" x="386" y="66" width="80" height="26"/><text class="s" x="426" y="84" text-anchor="middle">table → HTML</text>
<rect class="bx" x="386" y="98" width="80" height="26"/><text class="s" x="426" y="116" text-anchor="middle">formula → TeX</text>
<rect class="bx" x="386" y="130" width="80" height="26"/><text class="s" x="426" y="148" text-anchor="middle">figure → cap</text>
<path class="la" d="M256,192 V236" marker-end="url(#r274b)"/>
<rect class="bxa" x="150" y="242" width="212" height="42" rx="6"/>
<text class="s" x="256" y="259" text-anchor="middle">reading order</text>
<text class="s m" x="256" y="277" text-anchor="middle">sort blocks by human flow</text>
<path class="la" d="M256,290 V322" marker-end="url(#r274b)"/>
<rect class="bxo" x="60" y="328" width="360" height="52" rx="6"/>
<text class="mono s" x="240" y="347" text-anchor="middle">[(bbox, "Title", "…"),</text>
<text class="mono s" x="240" y="365" text-anchor="middle"> (bbox, "Text", "…"), …] → Markdown</text>
</svg>
<figcaption>Each stage narrows the problem: detect boxes, recognize only inside them, then order the blocks into one readable stream.</figcaption>
</figure>

## The shared vocabulary, applied to pages

Everything from the general detection topic still applies: boxes in `xyxy` / `xywh` / `cxcywh` format, IoU to match predictions to truth, NMS to collapse duplicates, anchors or anchor-free heads, and multi-scale feature maps. Documents just change the numbers and the classes.

**The classes are semantic, not visual.** A "caption" and a "text" block can use the same font and the same width; the difference is that a caption belongs to a nearby picture or table. A "section-header" is often just a short bold paragraph. The model has to use context, not only texture.

**Scale variation is extreme.** A title can be 20 px tall; a table can fill the page. In DocLayout-YOLO's D4LA experiment the small-object AP is 47.0 while large-object AP is 68.8, a 22-point gap ([DocLayout-YOLO paper](https://arxiv.org/abs/2410.12628)). Document detectors are small-object detectors most of the time.

**Aspect ratios are extreme.** A text line is long and thin; a figure is roughly square; a two-column layout produces tall narrow blocks. Anchor sets tuned for natural images fit badly, which is one reason anchor-free heads became popular.

**The same page has structure across scales.** A page contains columns, a column contains paragraphs, a paragraph contains lines, a line contains spans. DocLayout-YOLO's hierarchy (global → block → local) is a direct response to this.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A page annotated with layout classes: page header and footer as thin strips, a title, a two-column text region, one large table, a picture with caption, an isolated formula, and a footnote. A callout compares the thin title with the full-page table to show scale varies by more than ten times.">
<defs><marker id="r274a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One page, many objects</text>
<rect class="bx" x="20" y="38" width="270" height="330"/>
<rect class="bx" x="32" y="50" width="246" height="14"/>
<text class="s m" x="155" y="61" text-anchor="middle">page-header</text>
<rect class="bxo" x="32" y="74" width="246" height="20"/>
<text class="s" x="155" y="89" text-anchor="middle">title</text>
<rect class="bx" x="32" y="104" width="118" height="62"/>
<rect class="bx" x="158" y="104" width="120" height="62"/>
<text class="s" x="91" y="139" text-anchor="middle">text</text>
<text class="s" x="218" y="139" text-anchor="middle">text</text>
<rect class="bxa" x="32" y="176" width="246" height="86"/>
<text class="s" x="155" y="222" text-anchor="middle">table</text>
<rect class="bxw" x="32" y="272" width="118" height="46"/>
<text class="s" x="91" y="298" text-anchor="middle">picture</text>
<rect class="bx" x="158" y="272" width="120" height="18"/>
<text class="s" x="218" y="285" text-anchor="middle">caption</text>
<rect class="bx" x="158" y="294" width="120" height="24"/>
<text class="s" x="218" y="310" text-anchor="middle">formula</text>
<rect class="bx" x="32" y="324" width="246" height="12"/>
<text class="s m" x="155" y="334" text-anchor="middle">footnote</text>
<rect class="bx" x="32" y="342" width="246" height="14"/>
<text class="s m" x="155" y="353" text-anchor="middle">page-footer</text>
<path class="ln" d="M290,84 H306" marker-end="url(#r274a2)"/>
<path class="ln" d="M290,219 H306" marker-end="url(#r274a2)"/>
<rect class="bxo" x="310" y="70" width="150" height="44" rx="5"/>
<text class="s" x="385" y="88" text-anchor="middle">title: 246 × 20</text>
<text class="s m" x="385" y="105" text-anchor="middle">thin, short</text>
<rect class="bxa" x="310" y="190" width="150" height="60" rx="5"/>
<text class="s" x="385" y="208" text-anchor="middle">table: 246 × 86</text>
<text class="s m" x="385" y="225" text-anchor="middle">wide, tall</text>
<text class="s wa" x="385" y="240" text-anchor="middle">4× taller</text>
<line class="gr" x1="310" y1="262" x2="460" y2="262"/>
<text class="s" x="310" y="284">11 DocLayNet classes:</text>
<text class="s m" x="310" y="302">Caption, Footnote, Formula,</text>
<text class="s m" x="310" y="318">List-item, Page-footer, Page-header,</text>
<text class="s m" x="310" y="334">Picture, Section-header, Table,</text>
<text class="s m" x="310" y="350">Text, Title</text>
</svg>
<figcaption>Layout detection is ordinary box regression with unusual objects: semantic classes, long thin lines, and elements that differ in area by orders of magnitude.</figcaption>
</figure>

## Datasets

Layout datasets are the ImageNet of document AI: a page image plus boxes plus a class per box.

| Dataset | Pages | Classes | Where it is used |
|---|---:|---:|---|
| DocLayNet | 80,863 | 11 | The standard layout benchmark (6 document domains, human annotated) |
| D4LA | 11,092 | 27 | Noisy, diverse real documents |
| DocStructBench | 7,310 train / 2,645 test | 10 | DocLayout-YOLO's own diverse benchmark |
| PubLayNet | 360,000 | 5 | Academic papers (PubMed) |
| DocBank | 500,000 | 12 | arXiv pages, weakly supervised |
| M6Doc | 9,080 | 74 | Multilingual, multi-layout; test split feeds DocSynth-300K |

End-to-end benchmarks are different: they score the whole parse, not the boxes. **OmniDocBench** has 1,651 PDF pages, 10 document types, 28 block-level categories, and scores text, formulas, tables and reading order ([OmniDocBench](https://github.com/opendatalab/OmniDocBench)). **Fox** is a bilingual fine-grained OCR benchmark of 112 English and 100 Chinese dense pages ([Fox](https://arxiv.org/abs/2405.14295)). **XDocParse** is dots.ocr's 126-language benchmark ([dots.ocr paper](https://arxiv.org/abs/2512.02498)).

## DocLayout-YOLO: layout detection as a real-time detector

DocLayout-YOLO (Shanghai AI Laboratory, October 2024) is a YOLOv10-based detector specialised for pages ([paper](https://arxiv.org/abs/2410.12628), [code](https://github.com/opendatalab/DocLayout-YOLO)). It makes two document-specific changes: a synthetic pretraining corpus and a multi-scale module.

### Pretraining: DocSynth-300K and Mesh-candidate BestFit

The problem it targets: unimodal layout datasets are homogeneous. PubLayNet and DocBank are academic papers, so a model pretrained there learns one layout distribution. Multimodal models such as LayoutLMv3 got around this by pretraining on 42M IIT-CDIP pages with text, but that is slow.

Mesh-candidate BestFit turns document synthesis into **two-dimensional bin packing**:

1. **Element pool.** Take M6Doc test pages (74 element categories, about 2,800 pages), cut them into elements by category, and augment rare categories that have fewer than 100 elements.
2. **Candidate sampling.** For a blank page, draw a size-stratified subset of elements.
3. **Meshgrid construction.** After placing an element, build the mesh of remaining free grids and discard grids that overlap placed elements.
4. **BestFit search.** For each candidate, try every grid that fits and keep the pair with the maximum fill rate.
5. **Iterate** until nothing fits, then apply random central scaling.

The result is 300K synthetic pages with diverse elements and layouts, released as DocSynth300K. Pretraining on it beats pretraining on PubLayNet, DocBank or diffusion-generated layouts on the downstream DocStructBench subsets: 82.1 vs 81.0 / 81.6 / 80.7 mAP on Academic, and it generalises better across all four subsets ([paper](https://arxiv.org/abs/2410.12628), Table 4).

### Architecture: GL-CRM

The second change is the **Global-to-Local Controllable Receptive Module (GL-CRM)**. A CRM block runs the same convolution at several dilation rates `d = [1, 2, 3]`, concatenates the results, learns a per-channel gate `M` with a 1×1 grouped convolution plus sigmoid, multiplies the gate into the fused features, and adds a shortcut:

```text
F_i = GELU(BN(Conv(X, w, d_i)))       i = 1..n
F̂   = Concat([F_1, ..., F_n])
M   = sigmoid(GELU(BN(Conv_gate(F̂))))  # importance weights, 0..1
X'  = X + GELU(BN(Conv_out(M ⊗ F̂)))
```

The dilation rates are what buy receptive field without extra parameters. GL-CRM plugs this into the YOLOv10 CSP bottleneck at three depths:

- **Global level** (shallow, high resolution): `k=5`, `d=1,2,3` for whole-page elements.
- **Block level** (medium): `k=3`, `d=1,2,3` for sub-blocks.
- **Local level** (deep): a plain bottleneck for local semantics.

Ablation: D4LA mAP goes 68.6 → 69.2 with global only, 69.3 with block only, 69.8 with both; AP for medium objects 53.2 → 55.3 ([paper](https://arxiv.org/abs/2410.12628), Table 6).

<figure class="dg">
<svg viewBox="0 0 480 430" role="img" aria-label="Top: the element pool of text, table and figure tiles is packed into a page grid by best-fit, producing a synthetic training page. Bottom: inside the YOLOv10 backbone, a CRM block runs dilated convolutions at rates 1, 2 and 3 in parallel, concatenates them, gates them with a learned mask, adds a shortcut, and is placed at global, block and local stages.">
<defs><marker id="r274c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r274d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">1 · synthetic pretraining</text>
<rect class="bx" x="20" y="38" width="76" height="24"/><text class="s" x="58" y="54" text-anchor="middle">text</text>
<rect class="bx" x="20" y="66" width="76" height="24"/><text class="s" x="58" y="82" text-anchor="middle">table</text>
<rect class="bx" x="20" y="94" width="76" height="24"/><text class="s" x="58" y="110" text-anchor="middle">figure</text>
<text class="s m" x="58" y="132" text-anchor="middle">element pool</text>
<path class="la" d="M100,78 H132" marker-end="url(#r274d)"/>
<rect class="bx" x="138" y="38" width="120" height="100"/>
<line class="gr" x1="178" y1="38" x2="178" y2="138"/>
<line class="gr" x1="138" y1="78" x2="258" y2="78"/>
<line class="gr" x1="138" y1="108" x2="258" y2="108"/>
<rect class="bxa" x="140" y="40" width="36" height="36"/>
<rect class="bxo" x="180" y="40" width="76" height="36"/>
<rect class="bx" x="140" y="80" width="76" height="26"/>
<rect class="bxw" x="218" y="80" width="38" height="56"/>
<rect class="bx" x="140" y="110" width="76" height="26"/>
<text class="s m" x="198" y="154" text-anchor="middle">best-fit mesh</text>
<path class="la" d="M262,88 H294" marker-end="url(#r274d)"/>
<rect class="bxo" x="300" y="38" width="160" height="100"/>
<text class="s" x="380" y="92" text-anchor="middle">DocSynth-300K</text>
<text class="s m" x="380" y="110" text-anchor="middle">300K pages, auto boxes</text>
<text class="s m" x="380" y="126" text-anchor="middle">no human labels</text>
<line class="gr" x1="20" y1="170" x2="460" y2="170"/>
<text class="h" x="20" y="196">2 · GL-CRM inside the backbone</text>
<rect class="bx" x="20" y="212" width="70" height="34"/><text class="s" x="55" y="233" text-anchor="middle">features</text>
<path class="ln" d="M90,229 H112" marker-end="url(#r274c)"/>
<rect class="bxa" x="120" y="208" width="118" height="14"/><text class="s" x="179" y="219" text-anchor="middle">conv d = 1</text>
<rect class="bxa" x="120" y="226" width="118" height="14"/><text class="s" x="179" y="237" text-anchor="middle">conv d = 2</text>
<rect class="bxa" x="120" y="244" width="118" height="14"/><text class="s" x="179" y="255" text-anchor="middle">conv d = 3</text>
<path class="ln" d="M238,229 H260" marker-end="url(#r274c)"/>
<rect class="bx" x="266" y="212" width="64" height="34"/><text class="s" x="298" y="233" text-anchor="middle">concat</text>
<path class="ln" d="M330,229 H352" marker-end="url(#r274c)"/>
<rect class="bxo" x="358" y="212" width="102" height="34"/><text class="s" x="409" y="227" text-anchor="middle">gate × sigmoid</text><text class="s m" x="409" y="241" text-anchor="middle">importance mask</text>
<path class="ln" d="M409,246 V266 H80 V246" marker-end="url(#r274c)"/>
<text class="s m" x="240" y="282" text-anchor="middle">+ shortcut, project out</text>
<rect class="bx" x="20" y="300" width="136" height="52" rx="5"/>
<text class="s" x="88" y="320" text-anchor="middle">global stage</text>
<text class="mono s m" x="88" y="338" text-anchor="middle">k=5 d=1,2,3</text>
<rect class="bx" x="172" y="300" width="136" height="52" rx="5"/>
<text class="s" x="240" y="320" text-anchor="middle">block stage</text>
<text class="mono s m" x="240" y="338" text-anchor="middle">k=3 d=1,2,3</text>
<rect class="bx" x="324" y="300" width="136" height="52" rx="5"/>
<text class="s" x="392" y="320" text-anchor="middle">local stage</text>
<text class="mono s m" x="392" y="338" text-anchor="middle">plain bottleneck</text>
<text class="s wa" x="20" y="380">D4LA mAP: 68.6 baseline → 69.8 with both</text>
<text class="s ok" x="20" y="400">medium-object AP: 53.2 → 55.3</text>
<text class="s m" x="20" y="420">Pretrain on synthetic pages, then fine-tune on real ones.</text>
</svg>
<figcaption>Two document-specific fixes: synthesize diverse pages by packing real elements, and widen the receptive field at the shallow and middle stages where element scale varies most.</figcaption>
</figure>

### Results and limits

| Model | Pretrain | D4LA mAP | DocLayNet mAP | DocStructBench (Acad / Text / Market / Fin) | FPS |
|---|---|---:|---:|---|---:|
| YOLOv10 (baseline) | – | 68.6 | 76.7 | 80.5 / 70.2 / 68.9 / 89.8 | 144.9† |
| DINO-4scale | ImageNet | 64.7 | 77.7 | 80.5 / 70.5 / 68.6 / 89.1 | 26.7‡ |
| LayoutLMv3-B | IIT-CDIP 42M | 60.0 | 75.4 | 76.5 / 66.0 / 65.7 / 85.7 | 9.0∗ |
| DiT-Cascade-L | IIT-CDIP 42M | 68.2 | 72.6 | 81.0 / 70.8 / 70.8 / 89.3 | 6.0∗ |
| **DocLayout-YOLO** | DocSynth-300K | **70.3** | **79.7** | **81.8 / 73.7 / 69.4 / 90.1** | **85.5†** |

∗ Detectron2, † Ultralytics, ‡ MMDetection; same A100 ([paper](https://arxiv.org/abs/2410.12628), Tables 2–3).

The trade is clear: it beats multimodal models on accuracy while running 14.3× faster than DiT-Cascade-L, and it beats DINO by 3.2× in speed. The drop from 144.9 to 85.5 FPS against plain YOLOv10 is the price of GL-CRM. Its weakness is that it stops at boxes: it knows a region is a table, not what the table says. That is why it is used as the *layout front-end* in MinerU / PDF-Extract-Kit rather than as the whole parser ([DocLayout-YOLO repo](https://github.com/opendatalab/DocLayout-YOLO)).

## DeepSeek-OCR: the page as compressed text

DeepSeek-OCR (DeepSeek-AI, October 2025) asks a question that sounds like OCR but is really about context length: **how many vision tokens does it take to decode N text tokens?** If a 1,000-token page can be reconstructed from 100 vision tokens, then an image is a 10× compression of text, and long contexts could be stored optically ([paper](https://arxiv.org/abs/2510.18234), [code](https://github.com/deepseek-ai/DeepSeek-OCR)).

Define the compression ratio as

```text
compression ratio = text tokens (ground truth) / vision tokens (encoder output)
```

OCR is a good testbed because it is a compression-decompression task with an exact target: the original text.

### DeepEncoder

DeepEncoder is about 380M parameters, built from two pretrained towers joined by a compressor:

- **SAM-base**, 80M, patch size 16, dominated by **window attention**. Window attention is cheap, so it can run at high resolution.
- **A 16× convolutional compressor**: two conv layers, kernel 3, stride 2, padding 1, channels 256 → 1024. It halves the token grid twice: 4× spatial reduction per layer, 16× in total.
- **CLIP-large**, 300M, dense **global attention**, with its patch-embedding layer removed because it now receives tokens, not pixels.

For a 1024×1024 page: 1024/16 × 1024/16 = 4,096 patch tokens enter SAM. The compressor turns them into 4,096/16 = 256 tokens. Only those 256 enter CLIP's global attention. That ordering is the whole trick: the expensive quadratic attention never sees the full-resolution grid.

### Resolution modes

Dynamic interpolation of positional encodings lets one model run at several token budgets:

| Mode | Resolution | Vision tokens |
|---|---|---:|
| Tiny | 512×512 | 64 |
| Small | 640×640 | 100 |
| Base | 1024×1024 | 256 |
| Large | 1280×1280 | 400 |
| Gundam | n × 640×640 + 1024×1024 | n×100 + 256 |
| Gundam-M | n × 1024×1024 + 1280×1280 | n×256 + 400 |

Tiny and Small resize the image; Base and Large pad it to keep the aspect ratio, so the *valid* token count is lower than the nominal one. Gundam tiles a big page into local views plus one global view, following InternVL's tiling idea ([paper](https://arxiv.org/abs/2510.18234), Table 1).

### Decoder and data

The decoder is **DeepSeek-3B-MoE**: 64 routed experts, 6 active per token, plus 2 shared experts, about **570M activated parameters**. The paper's phrasing is that it has the capacity of a 3B model at roughly the inference cost of a 500M one.

Training data is mostly document pages: 30M PDF pages in about 100 languages (25M Chinese/English, 5M other), with coarse labels from `fitz` and fine labels (2M English + 2M Chinese pages) built by running layout models such as PP-DocLayout and OCR models such as MinerU and GOT-OCR2.0. On top of that: 3M Word pages, 10M scene-OCR images each for English and Chinese, 10M rendered charts, 5M chemical formulas, 1M geometry figures. The mix is 70% OCR, 20% general vision, 10% text-only.

<figure class="dg">
<svg viewBox="0 0 480 420" role="img" aria-label="A 1024 by 1024 page becomes 4096 patches of 16 by 16. SAM-base with window attention processes them cheaply. A 16 times convolutional compressor cuts 4096 tokens to 256. CLIP-large with global attention then runs on only 256 tokens, and the DeepSeek 3B mixture-of-experts decoder generates text with 570 million active parameters.">
<defs><marker id="r274e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">DeepEncoder: compress before the expensive attention</text>
<rect class="bx" x="20" y="40" width="120" height="90"/>
<line class="gr" x1="20" y1="70" x2="140" y2="70"/>
<line class="gr" x1="20" y1="100" x2="140" y2="100"/>
<line class="gr" x1="50" y1="40" x2="50" y2="130"/>
<line class="gr" x1="80" y1="40" x2="80" y2="130"/>
<line class="gr" x1="110" y1="40" x2="110" y2="130"/>
<text class="s m" x="80" y="150" text-anchor="middle">1024 × 1024 page</text>
<text class="s m" x="80" y="166" text-anchor="middle">16 × 16 patches</text>
<path class="la" d="M144,88 H176" marker-end="url(#r274e)"/>
<rect class="bxo" x="182" y="48" width="118" height="80" rx="5"/>
<text class="s" x="241" y="70" text-anchor="middle">SAM-base</text>
<text class="s m" x="241" y="88" text-anchor="middle">80M · window attn</text>
<text class="mono s ok" x="241" y="108" text-anchor="middle">4096 tokens</text>
<path class="la" d="M304,88 H336" marker-end="url(#r274e)"/>
<rect class="bxa" x="342" y="48" width="120" height="80" rx="5"/>
<text class="s" x="402" y="66" text-anchor="middle">16× compressor</text>
<text class="s m" x="402" y="84" text-anchor="middle">2 convs k3 s2</text>
<text class="mono s m" x="402" y="102" text-anchor="middle">256 → 1024 ch</text>
<text class="mono s ac" x="402" y="120" text-anchor="middle">256 tokens</text>
<path class="la" d="M402,132 V168" marker-end="url(#r274e)"/>
<rect class="bxw" x="282" y="174" width="120" height="80" rx="5"/>
<text class="s" x="342" y="196" text-anchor="middle">CLIP-large</text>
<text class="s m" x="342" y="214" text-anchor="middle">300M · global attn</text>
<text class="mono s wa" x="342" y="234" text-anchor="middle">only 256 tokens</text>
<path class="la" d="M282,214 H250" marker-end="url(#r274e)"/>
<rect class="bx" x="120" y="174" width="124" height="80" rx="5"/>
<text class="s" x="182" y="196" text-anchor="middle">MoE decoder</text>
<text class="s m" x="182" y="214" text-anchor="middle">3B, 64 experts</text>
<text class="mono s m" x="182" y="232" text-anchor="middle">570M active</text>
<path class="la" d="M182,258 V292" marker-end="url(#r274e)"/>
<rect class="bxo" x="80" y="298" width="204" height="34" rx="5"/>
<text class="s" x="182" y="320" text-anchor="middle">decoded text (N tokens, N ≥ 256)</text>
<line class="gr" x1="20" y1="352" x2="460" y2="352"/>
<text class="s" x="20" y="374">Same page at other budgets:</text>
<text class="mono s m" x="20" y="394">512²→64   640²→100   1024²→256   1280²→400</text>
<text class="mono s m" x="20" y="412">Gundam: n×640² + 1024² → n×100 + 256</text>
</svg>
<figcaption>Window attention handles the high-resolution grid; the 16× compressor shrinks it 16 times; only then does global attention run, on 256 tokens instead of 4,096.</figcaption>
</figure>

### The compression experiment

On 100 English pages from Fox with 600–1,300 text tokens, Tiny (64 vision tokens) and Small (100 vision tokens) were tested with a plain "Free OCR" prompt ([paper](https://arxiv.org/abs/2510.18234), Table 2):

| Text tokens | 64 vision tokens: precision / ratio | 100 vision tokens: precision / ratio |
|---|---:|---:|
| 600–700 | 96.5% / 10.5× | 98.5% / 6.7× |
| 700–800 | 93.8% / 11.8× | 97.3% / 7.5× |
| 800–900 | 83.8% / 13.2× | 96.8% / 8.5× |
| 900–1000 | 85.9% / 15.1× | 96.8% / 9.7× |
| 1000–1100 | 79.3% / 16.5× | 91.5% / 10.6× |
| 1100–1200 | 76.4% / 17.7× | 89.8% / 11.3× |
| 1200–1300 | 59.1% / 19.7× | 87.1% / 12.6× |

Read it as a boundary, not a victory: under 10× the model is near-lossless (about 97%); around 20× it keeps about 60%. The authors note the output format does not exactly match Fox's ground truth, so true accuracy is somewhat higher.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="OCR precision against text tokens per page for 64 and 100 vision tokens. With 100 tokens precision stays near 97 percent up to about 9.7 times compression and is 87 percent at 12.6 times. With 64 tokens it falls from 96.5 percent at 10.5 times to 59.1 percent at 19.7 times.">
<text class="h" x="20" y="22">Precision vs page length (Fox, 100 pages)</text>
<line class="ln" x1="40" y1="260" x2="452" y2="260"/>
<line class="ln" x1="40" y1="260" x2="40" y2="44"/>
<line class="gr" x1="40" y1="60" x2="452" y2="60"/>
<line class="gr" x1="40" y1="100" x2="452" y2="100"/>
<line class="gr" x1="40" y1="140" x2="452" y2="140"/>
<line class="gr" x1="40" y1="180" x2="452" y2="180"/>
<line class="gr" x1="40" y1="220" x2="452" y2="220"/>
<text class="s m" x="34" y="64" text-anchor="end">100</text>
<text class="s m" x="34" y="104" text-anchor="end">90</text>
<text class="s m" x="34" y="144" text-anchor="end">80</text>
<text class="s m" x="34" y="184" text-anchor="end">70</text>
<text class="s m" x="34" y="224" text-anchor="end">60</text>
<text class="s m" x="34" y="264" text-anchor="end">50</text>
<text class="s m" x="60" y="282" text-anchor="middle">600</text>
<text class="s m" x="180" y="282" text-anchor="middle">800</text>
<text class="s m" x="300" y="282" text-anchor="middle">1000</text>
<text class="s m" x="420" y="282" text-anchor="middle">1200</text>
<text class="s m" x="246" y="304" text-anchor="middle">text tokens in the page</text>
<path class="lo" d="M60,66 L120,71 L180,73 L240,73 L300,94 L360,101 L420,112"/>
<path class="lw" d="M60,74 L120,85 L180,125 L240,116 L300,143 L360,154 L420,224"/>
<line class="lo" x1="60" y1="40" x2="90" y2="40"/><text class="s ok" x="96" y="44">100 vision tokens</text>
<line class="lw" x1="230" y1="40" x2="260" y2="40"/><text class="s wa" x="266" y="44">64 vision tokens</text>
<circle class="fo" cx="420" cy="112" r="3"/><text class="s ok" x="450" y="130" text-anchor="end">87% at 12.6×</text>
<circle class="fw" cx="420" cy="224" r="3"/><text class="s wa" x="450" y="242" text-anchor="end">59% at 19.7×</text>
</svg>
<figcaption>More text per page at the same token budget means more compression and more errors; 100 vision tokens hold up far longer than 64.</figcaption>
</figure>

### OmniDocBench: what it buys in practice

On OmniDocBench (edit distance, lower is better), with valid tokens in parentheses ([paper](https://arxiv.org/abs/2510.18234), Table 3):

| Model | Vision tokens/page | EN overall | ZH overall |
|---|---:|---:|---:|
| GOT-OCR2.0 | 256 | 0.287 | 0.411 |
| DeepSeek-OCR Small | 100 | 0.221 | 0.284 |
| DeepSeek-OCR Base | 256 (182) | 0.137 | 0.240 |
| DeepSeek-OCR Gundam | 795 | **0.127** | 0.181 |
| MinerU2.0 | 6,790 | 0.133 | 0.238 |
| Gemini2.5-Pro | – | 0.148 | 0.212 |

The headline is efficiency: 100 vision tokens beat GOT-OCR2.0 at 256, and under 800 tokens beat MinerU2.0 at nearly 7,000. Production numbers follow from that: 200k+ pages/day on one A100-40G, or 33M pages/day on 20 nodes of 8 A100s.

### What it does not prove

The paper is honest here, and so should we be. OCR reconstruction is not context compression: it shows the text can be recovered, not that a model can *reason* over the compressed form. The compression study is 100 English pages from one benchmark, the 20× bin has only 4 pages, and a 97% reconstruction rate still means roughly 3 characters in 100 are wrong, which is fatal for a date, a number, or a variable name. The authors themselves write that "OCR alone is insufficient to fully validate true context optical compression" and leave interleaved digital-optical pretraining and needle-in-a-haystack tests to future work. A separate 2025 analysis argues the pipeline is closer to a lossy autoencoder than to a true context compressor ([Optical Context Compression Is Just (Bad) Autoencoding](https://arxiv.org/abs/2512.03643)). The memory-decay picture (older turns rendered smaller and smaller) is a promising idea, not a measured result.

## dots.ocr: one VLM for layout, content and order

dots.ocr (hi lab, Xiaohongshu; December 2025) starts from the opposite premise: stop building a pipeline. Its claim is that layout detection, content recognition and relational understanding should be learned **jointly in one model**, because errors in an early stage otherwise poison every later stage ([paper](https://arxiv.org/abs/2512.02498), [code](https://github.com/rednote-hilab/dots.ocr)).

### The output is a sequence of tuples

Given a page image, the model generates

```text
S = [(B_1, c_1, t_1), (B_2, c_2, t_2), ..., (B_K, c_K, t_K)]
```

where `B_k` is a box `(x1, y1, x2, y2)`, `c_k` is a category such as title, text, table or figure, and `t_k` is the recognized content: plain text, LaTeX for formulas, HTML for tables. The tuples are emitted **in reading order**, so "detection" is just the part of the generated string that happens to be coordinates. There is no separate detector, no NMS, no second stage.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="A document image goes into one vision-language model made of a 1.2 billion parameter vision encoder and a 1.7 billion parameter language decoder. It emits one autoregressive sequence of tuples, each with a bounding box, a category and recognized text, ordered by reading order. The same sequence therefore contains layout detection, content recognition and relational understanding.">
<defs><marker id="r274f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One model, one sequence, three tasks</text>
<rect class="bx" x="20" y="42" width="110" height="130"/>
<line class="gr" x1="34" y1="62" x2="116" y2="62"/>
<line class="gr" x1="34" y1="78" x2="116" y2="78"/>
<line class="gr" x1="34" y1="94" x2="100" y2="94"/>
<line class="gr" x1="34" y1="110" x2="116" y2="110"/>
<line class="gr" x1="34" y1="126" x2="108" y2="126"/>
<rect class="bxa" x="40" y="140" width="70" height="20"/>
<text class="s m" x="75" y="190" text-anchor="middle">page image</text>
<path class="la" d="M134,107 H166" marker-end="url(#r274f)"/>
<rect class="bxo" x="172" y="42" width="130" height="58" rx="5"/>
<text class="s" x="237" y="64" text-anchor="middle">vision encoder</text>
<text class="s m" x="237" y="82" text-anchor="middle">1.2B, from scratch</text>
<text class="s m" x="237" y="96" text-anchor="middle">up to 11M pixels</text>
<rect class="bx" x="172" y="110" width="130" height="58" rx="5"/>
<text class="s" x="237" y="132" text-anchor="middle">LLM decoder</text>
<text class="s m" x="237" y="150" text-anchor="middle">1.7B, Qwen2.5 base</text>
<text class="s m" x="237" y="164" text-anchor="middle">tied embeddings</text>
<path class="la" d="M302,107 H334" marker-end="url(#r274f)"/>
<text class="s ac" x="318" y="98" text-anchor="middle">generate</text>
<rect class="bxa" x="340" y="42" width="126" height="126" rx="6"/>
<text class="mono s" x="350" y="62">[box, cat, text]</text>
<text class="mono s" x="350" y="80">[box, cat, text]</text>
<text class="mono s" x="350" y="98">[box, cat, text]</text>
<text class="mono s m" x="350" y="116">… K blocks</text>
<text class="s ok" x="403" y="140" text-anchor="middle">reading order</text>
<text class="s m" x="403" y="156" text-anchor="middle">= the order emitted</text>
<line class="gr" x1="20" y1="210" x2="460" y2="210"/>
<rect class="bx" x="20" y="226" width="136" height="60" rx="5"/>
<text class="s" x="88" y="248" text-anchor="middle">layout detection</text>
<text class="s m" x="88" y="266" text-anchor="middle">box + category</text>
<rect class="bx" x="172" y="226" width="136" height="60" rx="5"/>
<text class="s" x="240" y="248" text-anchor="middle">content recognition</text>
<text class="s m" x="240" y="266" text-anchor="middle">text, LaTeX, HTML</text>
<rect class="bx" x="324" y="226" width="136" height="60" rx="5"/>
<text class="s" x="392" y="248" text-anchor="middle">relational</text>
<text class="s m" x="392" y="266" text-anchor="middle">reading order</text>
<text class="s m" x="240" y="316" text-anchor="middle">one autoregressive loss over all three</text>
<rect class="bxo" x="110" y="332" width="260" height="44" rx="6"/>
<text class="s" x="240" y="352" text-anchor="middle">OmniDocBench Overall Edit</text>
<text class="mono s ok" x="240" y="368" text-anchor="middle">0.125 EN · 0.160 ZH</text>
</svg>
<figcaption>Because the output is one ordered sequence of box-category-text tuples, detection, recognition and reading order are not separate modules but three views of the same generation.</figcaption>
</figure>

### Architecture

A ViT-LLM design:

- **Vision encoder**: 1.2B parameters, trained entirely from scratch, native high resolution up to 11 million pixels. From-scratch is deliberate: document features (dense text, tables, formulas) differ from natural-image features.
- **Language decoder**: Qwen2.5-1.5B base, with tied word embeddings, ending at 1.7B.
- Total: about 3B parameters. The paper describes the vision encoder and the decoder separately; the model is initialized from an OCR-specialized base and then SFT'd on about 300K samples with AdamW, peak lr 5e-5, cosine decay.

### The data engine

The bottleneck is annotated multilingual documents, so dots.ocr builds a three-stage engine:

1. **Bootstrap a synthesis engine.** A strong teacher VLM (Qwen2.5-VL-72B) takes a labeled English document and re-renders a semantically equivalent document in a target language while preserving the layout; the result is rendered into an image. Then a smaller student (Qwen2.5-VL-7B) is distilled on that seed corpus to make a cheap, scalable auto-labeler.
2. **Curate and pre-train.** Stratified sampling of internal PDFs by layout complexity, language rarity and domain, oversampling under-represented strata (multilingual tables, niche scientific documents), then student auto-labeling of millions of pages.
3. **Correct targeted failures.** The pretrained model predicts, an oracle VLM diagnoses localization, content, type, omission and hallucination errors, and humans fix the high-confidence cases: over 15,000 high-signal samples.

### Results

On OmniDocBench (v1 protocol), Overall Edit is 0.125 EN / 0.160 ZH, which the paper also reports as 87.5 / 84.0 out of 100 ([paper](https://arxiv.org/abs/2512.02498), Table 1). Component scores:

| Metric | EN | ZH |
|---|---:|---:|
| Overall Edit ↓ | 0.125 | 0.160 |
| Text Edit ↓ | 0.032 | 0.066 |
| Formula Edit ↓ | 0.329 | 0.416 |
| Table TEDS ↑ | 88.6 | 89.0 |
| Reading Order Edit ↓ | 0.040 | 0.067 |

For comparison: MinerU2 scores 0.139 / 0.240 overall, MonkeyOCR-pro-3B 0.138 / 0.206, and Gemini2.5-Pro 0.148 / 0.212. On XDocParse (126 languages), dots.ocr's overall edit distance is 0.177 against 0.251 for Gemini-2.5-Pro, 0.075 vs 0.163 on text, and 79.2 vs 77.1 TEDS on tables. The paper's "+7.4 points" is the difference in (1 − edit distance) between those two overall scores.

### Ablations: the three tasks really do reinforce each other

The paper trains variants with one target removed ([paper](https://arxiv.org/abs/2512.02498), Table 3):

- **No detection targets** → reading-order edit gets worse (EN 0.043 → 0.058, ZH 0.086 → 0.108). Boxes are the geometric foundation for ordering.
- **No recognition targets** → detection F1 slightly *improves* (0.822 → 0.832). The authors argue recognition acts as a regularizer: the detector is pushed toward boxes that are easy to read, not just any box.
- **No true reading order** (heuristic horizontal/vertical/random sorting) → everything degrades, and detection F1 collapses to 0.738 with random order. A incoherent sequence corrupts the internal layout representation, not just the final string.
- **Unified training vs a specialist**: the jointly trained model evaluated as a specialist (`U→S`) beats the specialist trained alone (`S→S`) on recognition and order, while detection is essentially flat (0.829 vs 0.832).

### The layout F1 metric

mAP needs confidence scores, which an autoregressive model does not produce, and it is sensitive to annotation granularity. dots.ocr instead uses a two-stage, confidence-free F1 ([paper](https://arxiv.org/abs/2512.02498), Appendix 8): Hungarian matching on IoU first; then cluster the unmatched boxes into super-boxes (merge lines into paragraphs, etc.) and match again. That rewards a model that predicts three lines where the ground truth has one paragraph block. Under this metric, the paper's table compares dots.ocr (detection only) at 0.845 overall F1@[.50:.95] against DocLayout-YOLO's 0.733, and 0.930 vs 0.806 at IoU 0.5 ([dots.ocr repo](https://github.com/rednote-hilab/dots.ocr)). That is a fair same-metric comparison, unlike most cross-paper numbers.

## Putting the three together

| | DocLayout-YOLO | DeepSeek-OCR | dots.ocr |
|---|---|---|---|
| Year | 2024 | 2025 | 2025 |
| Shape | YOLOv10 detector + GL-CRM | SAM + compressor + CLIP + 3B MoE | 1.2B ViT + 1.7B LLM |
| Size | v10m class backbone | 380M encoder + 3B MoE (570M active) | ~3B |
| What it outputs | Boxes + layout classes | Text (optionally with layout) | Boxes + classes + text, ordered |
| Core idea | Document-specific pretraining and receptive fields | The page as compressed text | One sequence for three tasks |
| Key number | 70.3 D4LA / 79.7 DocLayNet mAP, 85.5 FPS | 97% at <10×, ~60% at 20× | 0.125 EN / 0.160 ZH Overall Edit |
| Standalone? | No: layout front-end | Yes: end-to-end OCR | Yes: end-to-end parser |

The arc is the same one as in detection generally: hand-built stages get absorbed into a learned sequence model. DocLayout-YOLO sharpens one stage. DeepSeek-OCR shows that a small token budget can carry a surprising amount of text. dots.ocr shows that detection, recognition and order can share one loss. What survives from the detector is not the architecture but the *task*: finding where the objects are is still the first thing every parser must do, even when it is expressed as text tokens.

## Measuring a document system

There is no single number. Each output type has its own metric:

- **Layout detection**: COCO mAP (mAP@50, mAP@50–95), or F1 for set-prediction VLMs.
- **Text OCR**: normalized edit distance (Levenshtein / reference length), often reported as 1 − distance.
- **Formula**: edit distance, or CDM (a rendered-image metric that checks the formula looks right).
- **Tables**: TEDS (tree edit distance similarity between HTML table trees), plus table edit distance.
- **Reading order**: edit distance against the reference order.
- **OmniDocBench Overall**: `((1 − text edit) × 100 + table TEDS + formula CDM) / 3` ([OmniDocBench](https://github.com/opendatalab/OmniDocBench)).

One warning that matters more than any table: **numbers across papers are not comparable**. OmniDocBench changed versions and evaluation code (v1.0 → v1.5 → v1.6), DPI differs (200 dpi interpolation changes dense text a lot), and matching rules differ. The clearest example is dots.ocr itself: 0.125 EN / 0.160 ZH in its own paper, but 0.182 EN / 0.261 ZH in DeepSeek-OCR's comparison table, which was evaluated earlier against a different benchmark state ([DeepSeek-OCR paper](https://arxiv.org/abs/2510.18234), Table 3). Same model, different measurement. Always read the version and the protocol.

## Practice

Layout detection with DocLayout-YOLO:

```python
from doclayout_yolo import YOLOv10

model = YOLOv10.from_pretrained("juliozhao/DocLayout-YOLO-DocStructBench")
res = model.predict("page.png", imgsz=1024, conf=0.2, device="cuda:0")[0]
for box in res.boxes:
    print(res.names[int(box.cls)], [round(v, 1) for v in box.xyxy[0].tolist()])
```

DeepSeek-OCR changes behaviour with the prompt, not the weights ([repo](https://github.com/deepseek-ai/DeepSeek-OCR)):

```text
<image>\nFree OCR.                          → text only
<image>\n<|grounding|>Convert the document to markdown.
<image>\n<|grounding|>OCR this image.       → text + boxes
<image>\nParse the figure.                 → figure caption
<image>\nLocate <|ref|>table<|/ref|> in the image.
```

dots.ocr switches tasks the same way: one prompt for layout + recognition + order, one for layout only, one for OCR only ([dots.ocr repo](https://github.com/rednote-hilab/dots.ocr)).

## Recall

1. Why is document layout analysis an object detection problem, and what makes documents different from natural images?
2. How does Mesh-candidate BestFit generate DocSynth-300K, and why does pretraining on it generalize better than PubLayNet or DocBank?
3. What exactly does DeepSeek-OCR's compression ratio measure, and what accuracy does it reach at 10× and at 20×?
4. Why does DeepEncoder run window attention *before* the 16× compressor and global attention *after* it?
5. What three tasks does dots.ocr learn jointly, and what happened when each target was ablated?
6. Why do dots.ocr's authors use F1 instead of mAP for layout detection?

<details><summary>Answers</summary>

1. A page is an image and layout elements are objects with boxes and classes, so the detector machinery (IoU, NMS, mAP, anchors) applies. Documents differ in having semantic classes (caption vs text), extreme scale variation (a one-line title vs a full-page table), extreme aspect ratios (text lines), and structure across levels (page → column → paragraph → line).
2. It treats synthesis as 2D bin packing: an element pool cut from M6Doc pages, candidate sampling, mesh-grid construction, and best-fit placement by maximum fill rate, iterated. The result has both element and layout diversity, so features transfer to financial reports, textbooks and magazines, while academic-only pretraining overfits one layout distribution.
3. It measures ground-truth text tokens divided by vision tokens for the same page. On Fox it stays near 97% precision below 10×, about 90% at 10–12×, and about 60% near 20×.
4. Window attention is cheap, so it can process the full 4,096-token high-resolution grid; the compressor then cuts that to 256 tokens before CLIP's global attention, whose cost is quadratic in sequence length. This keeps activation memory manageable at high resolution.
5. Layout detection (boxes + categories), content recognition (text, LaTeX, HTML) and relational understanding (reading order), all as one autoregressive sequence. Removing detection worsened reading order; removing recognition slightly improved isolated detection F1 (regularizer effect); removing true order degraded everything, and random order dropped detection F1 to 0.738.
6. mAP needs confidence scores, which an autoregressive generator does not produce, and it is sensitive to annotation granularity. Their F1 metric is confidence-free and uses a second clustering-and-matching stage so that line-level predictions against paragraph-level truth are not punished.

</details>

## Key facts

- Layout detection is object detection with 5–74 document classes; DocLayNet has 11 classes over 80,863 pages, and small elements are the hard case (D4LA APs 47.0 vs APl 68.8).
- DocLayout-YOLO pretrains on 300K synthetic pages (Mesh-candidate BestFit) and reaches 70.3 mAP on D4LA and 79.7 on DocLayNet at 85.5 FPS on an A100.
- DeepSeek-OCR compresses a page to 64–800 vision tokens: ~97% text reconstruction under 10×, ~90% at 10–12×, ~60% at 20×; under 800 tokens it beats MinerU2.0 at ~6,800 on OmniDocBench.
- dots.ocr emits `(box, category, text)` tuples in reading order from one ~3B VLM and scores 0.125 EN / 0.160 ZH Overall Edit on OmniDocBench.
- The three tasks in dots.ocr reinforce each other: random reading order during training drops detection F1 from 0.827 to 0.738.
- Benchmark numbers across papers are not comparable: dots.ocr is 0.125 EN in its own paper but 0.182 EN in DeepSeek-OCR's table, because OmniDocBench versions, DPI and matching differ.

## Sources

Primary papers:

- [DocLayout-YOLO: Enhancing Document Layout Analysis through Diverse Synthetic Data and Global-to-Local Adaptive Perception](https://arxiv.org/abs/2410.12628) (Zhao, Kang, Wang, He; 2024)
- [DeepSeek-OCR: Contexts Optical Compression](https://arxiv.org/abs/2510.18234) (Wei, Sun, Li; 2025)
- [dots.ocr: Multilingual Document Layout Parsing in a Single Vision-Language Model](https://arxiv.org/abs/2512.02498) (Li, Yang, Liu, Wang, Zhang; 2025)

Code and models:

- [opendatalab/DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO), [juliozhao/DocLayout-YOLO-DocStructBench](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench)
- [deepseek-ai/DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR)
- [rednote-hilab/dots.ocr](https://github.com/rednote-hilab/dots.ocr)

Benchmarks and background:

- [DocLayNet](https://arxiv.org/abs/2206.01062), [OmniDocBench](https://arxiv.org/abs/2412.07626) / [repo](https://github.com/opendatalab/OmniDocBench), [Fox](https://arxiv.org/abs/2405.14295), [YOLOv10](https://arxiv.org/abs/2405.14458)
- [Optical Context Compression Is Just (Bad) Autoencoding](https://arxiv.org/abs/2512.03643)
