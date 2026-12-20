# 431 — Document AI & OCR: pipeline → end-to-end → VLM

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Applied Domains
**Status:** done
**Started:** 2026-12-20
**Method:** Fetch primary sources (paper HTML/PDF, official docs) → read the sections that carry the numbers → point notes → grow the report. Cross-check each number in a second place when possible.

## What we are looking at

OCR maps an image of text to characters. Document AI is the layer above: where the text is, how it is laid out (columns, tables, fields, reading order), and what a model can do with it.

The history is three architectures, each fixing the last one's weakness:

1. **Classic pipeline** (Tesseract era): binarize → find lines → segment characters → classify → language model. Modular, cheap, runs on a CPU. Every stage's error is permanent because the next stage only sees the previous stage's output.
2. **Deep detect + recognize**: a detector finds word/line boxes, a sequence model reads each crop. CRNN + CTC + EAST/DBNet is the stack that still runs most production OCR.
3. **End-to-end**: one model from image to text or structure. Either a *spotter* (detection and recognition share features) or an *OCR-free document model* (Donut, Nougat, GOT, DeepSeek-OCR) that reads pixels straight into markdown or JSON.

The through-line: OCR keeps replacing hand-built intermediate representations (binarization, character segmentation, alignment) with learned ones, and every replacement needs a new way to supply supervision.

## Document image challenges

What makes a document image hard is not one thing; it is that every stage of the classic pipeline has a failure mode that looks like another stage's problem.

- **Geometry** — skew, rotation, perspective, and page curvature near a binding. Tesseract's answer was to *not* deskew (deskewing resamples and loses quality) but to track the slope during line finding and fit a quadratic spline to the baseline so curved lines still work.
- **Photometry** — shadows, uneven lighting, faded ink, bleed-through from the back side, stamps over print, JPEG ringing, sensor noise. Binarization is a bet that text and background are separable; on degraded paper that bet loses thin strokes.
- **Resolution** — footnotes at 6 pt versus a 600 dpi ad scan. Downsampling destroys thin strokes; upsampling does not create them.
- **Structure** — multiple columns, tables, figures, headers/footers, captions, footnotes. Reading order is not top-to-bottom, and a word-level detector has no idea about it.
- **Content** — handwriting mixed with print, formulas, CJK (thousands of classes), RTL scripts, diacritics, ligatures.
- **Domain** — a receipt, a form, a scientific PDF and a street sign share the word "text" and almost nothing else in layout or degradation.

Two responses dominate. The engineering response is to make each stage robust (adaptive binarization, line fitting, lexicon decoding). The learning response is to remove stages: a segmentation detector works on grayscale, and a document VLM removes detection entirely.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A clean scanned page on the left. On the right, the same page as a phone photo: rotated by seven degrees, crossed by a shadow band, its text lines curved, and speckle noise on top.">
<text class="h" x="20" y="22">Same page, two inputs</text>
<rect class="bx" x="30" y="40" width="130" height="145"/>
<path class="gr" d="M45,62 H145 M45,82 H145 M45,102 H145 M45,122 H145 M45,142 H145 M45,162 H120"/>
<text class="s m" x="95" y="215" text-anchor="middle">clean scan</text>
<g transform="rotate(-7 300 115)">
<rect class="bxa" x="235" y="40" width="130" height="145"/>
<path class="gr" d="M250,62 H350 M250,82 H350 M250,102 H350 M250,122 H350 M250,142 H350 M250,162 H325"/>
<rect class="fm" x="235" y="120" width="130" height="45" opacity="0.3"/>
<path class="lw" d="M250,102 Q300,112 350,102"/>
<circle class="fw" cx="262" cy="55" r="2"/>
<circle class="fw" cx="340" cy="70" r="1.7"/>
<circle class="fw" cx="300" cy="90" r="2"/>
<circle class="fw" cx="275" cy="150" r="1.6"/>
<circle class="fw" cx="330" cy="165" r="2"/>
</g>
<text class="s m" x="300" y="215" text-anchor="middle">phone photo</text>
<text class="s" x="300" y="231" text-anchor="middle">skew · shadow · curve · noise</text>
</svg>
<figcaption>Left is what a scanner promises. Right is what a camera gives you, and each difference breaks a different stage of the classic pipeline.</figcaption>
</figure>

---

## Deep reads

### Source 1: Tesseract OCR engine — Smith, 2007
**URL:** https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/33418.pdf (full text, PDF)

- Input is a **binary image with optional polygonal text regions**. Tesseract never had its own page layout analysis (HP kept that proprietary), so it assumes regions were supplied.
- Connected-component analysis stores **outlines**, not just bounding boxes. Nesting of outlines detects inverse (white-on-black) text as easily as normal text.
- Outlines are grouped into **blobs**, blobs into **text lines**. Line finding works on a skewed page without deskewing: sort blobs by x, track the slope, fit baselines with least median of squares, then refit with a **quadratic spline** for curved baselines.
- Fixed-pitch text is chopped by character cells. Proportional text is split with **definite and fuzzy spaces**; ambiguous spaces are decided *after* word recognition.
- Word recognition **chops** at concave vertices of the polygonal approximation, then runs an **A\* search** over the segmentation graph ("the associator") to reassemble broken characters.
- The static classifier uses **3-D features** (x, y, angle), 50–100 per character, matched against **4-D prototypes** (x, y, angle, length), 10–20 per prototype. A class pruner shortlists candidates, then configurations are scored.
- Training data: **60,160 samples** = 20 samples × 94 characters × 8 fonts × 4 attributes (normal, bold, italic, bold-italic). Compare Calera (1M+ samples) and Baird (1,175,000) cited in the same paper.
- Two passes: the **adaptive classifier** learns from confidently recognized words in pass 1, then pass 2 re-reads words that were not good enough.
- The final language step is the **permuter**: it chooses between the top frequent word, top dictionary word, top numeric word, top upper-case word, top lower-case word (optional initial cap), and the classifier's own choice.

### Source 2: CRNN — Shi, Bai & Yao, 2015
**URL:** https://arxiv.org/abs/1507.05717 (full text)

- Input is a grayscale image resized to **height 32**, width proportional.
- The conv stack is VGG-like, but the 3rd and 4th max-pools are **1×2 rectangles** instead of squares. That keeps more width, so the feature sequence is longer and a character spans enough frames.
- A **100×32** image (~10 characters) becomes **25 frames**. That is longer than most English words, which is exactly why CTC has room to work.
- A **Map-to-Sequence** layer turns the feature map into a frame sequence; then **two BiLSTM layers of 256 hidden units**.
- Output is a per-frame softmax over the alphabet plus blank; **CTC** loss; greedy decoding at test time.
- Trained once on **8M synthetic images** (Synth90k, Jaderberg et al.) and tested on real benchmarks with no fine-tuning.
- Two test modes: **lexicon-free**, or lexicon-based where the lexicon constrains the CTC label sequence.

### Source 3: CTC — Graves et al., 2006; Distill guide, Hannun 2017
**URLs:** https://www.cs.toronto.edu/~graves/icml_2006.pdf and https://distill.pub/2017/ctc/ (full text)

- The output layer has **|L| + 1 units**: one per label plus a **blank**.
- A length-T path π is collapsed by a map B that **removes blanks and repeated labels**: `B(a-ab-) = B(-aa--abb) = aab`.
- The probability of a labelling is the **sum over all paths that collapse to it**: `p(l|x) = Σ_{π ∈ B⁻¹(l)} p(π|x)`.
- Path probability factorizes: `p(π|x) = Π_t y^t_{π_t}`. This is the **conditional independence assumption**: frames are independent given the input.
- The **forward-backward algorithm** (HMM-style) computes `p(l|x)` and its gradient in `O(T·|l|)`. The loss is `-log p(l|x)`.
- Two decoders: **best path** (argmax per frame, then collapse) and **prefix search** (beam over label prefixes, summing paths).
- The blank is what separates two identical adjacent labels. Without it, `a a` would always collapse to one `a`.

### Source 4: EAST — Zhou et al., 2017
**URL:** https://arxiv.org/abs/1704.03155 (full text)

- One **fully convolutional network + NMS**. No candidate aggregation, no word partitioning: the gaps that make multi-stage pipelines brittle are gone.
- Per-pixel output is a **score map in [0, 1]** plus geometry. Two geometry forms: **RBOX** = 4 distances to the box edges + angle (5 channels), **QUAD** = 8 offsets to the 4 vertices.
- Score map loss is **class-balanced cross-entropy** with balancing factor β. RBOX uses **IoU loss** on the axis-aligned box plus an angle loss; QUAD uses **scale-normalized smoothed L1**.
- Numbers: **F 0.7820 at 13.2 fps at 720p** on a Titan-X (0.8072 multi-scale), **0.7608 on MSRA-TD500**, **0.3945 on COCO-Text**.
- The design bet: a single dense prediction is enough if the regression target is expressive (box + angle or quad).

### Source 5: DBNet — Liao et al., 2020
**URL:** https://arxiv.org/abs/1911.08947 (full text)

- A segmentation network predicts two maps: a **probability map P** and a **threshold map T**. They are combined into an approximate binary map:

  `B = 1 / (1 + e^(−k(P − T)))`, with **k = 50**.

- The binarization is *inside* the network, so it is differentiable and the threshold is learned **per pixel**. This is the whole trick: post-processing's hard threshold becomes a trainable layer.
- Labels: shrink each text polygon by an offset `D = A(1 − r²) / L` (A area, L perimeter) with **r = 0.4**. The threshold map is supervised on the border between the shrunk and dilated polygons.
- Loss: `L = L_s + α·L_b + β·L_t`, supervising the probability map, the binary map and the threshold map.
- Inference: threshold B, take connected components, contour, expand by the same offset (Vatti clipping) to recover the box.
- ICDAR 2015 here is **1000 training / 500 test** images at 720×1280.
- ResNet-18 at 736 px: **F 82.3 at 48 fps** on ICDAR 2015; **F 82.8 at 62 fps** on MSRA-TD500.
- Stated limitation: "text inside text" (a word inside another word).

### Source 6: TrOCR — Li et al., 2021
**URL:** https://arxiv.org/abs/2109.10282 (full text)

- A transformer **encoder-decoder**: image patches go through a ViT/DeiT-style encoder (the [CLS] token is kept), and a **wordpiece decoder** is initialized from RoBERTa or MiniLM.
- Pretrained on large synthetic data, fine-tuned on human-labeled data. One model covers printed, handwritten and scene text.
- Compared with CTC, the decoder can use **context across the whole word**; the cost is autoregressive decoding.
- It is the recognition half of "Transformers ate OCR": the same encoder-decoder shape as a document VLM, only with a crop as input.

### Source 7: Donut — Kim et al., 2022
**URL:** https://arxiv.org/abs/2111.15664 (full text)

- **OCR-free** document understanding: a **Swin encoder + BART decoder**, **143M parameters**, image in, token sequence out. No detector, no recognizer.
- The task is a **prompt + image**; the output can be JSON, markdown or plain text. Document classification, information extraction and DocVQA become the same interface.
- Pretraining data: **11M scanned English documents from IIT-CDIP** with pseudo-labels from a commercial OCR API (CLOVA), plus **SynthDoG**, a synthetic document generator for other languages and layouts.
- The trade-off: no OCR errors to propagate, but the model must learn to read *and* to structure, and it can invent plausible text.

### Source 8: LayoutLMv3 — Huang et al., 2022
**URL:** https://arxiv.org/abs/2204.08387 (abstract)

- Keeps OCR text but adds **layout (2-D positions) and image patches**, with unified text and image masking as pretraining objectives.
- Contrast with Donut: LayoutLM needs an OCR engine, but it is cheaper and its output is grounded in real tokens. Good for forms, receipts and key-information extraction where the fields are known.
- The lesson: OCR text alone loses the page; layout alone loses the words. Fuse both.

### Source 9: Nougat — Blecher et al., 2023
**URL:** https://arxiv.org/abs/2308.13418 (full text)

- Scientific PDF page image → **markdown with math**. Same recipe as Donut: **Swin encoder + mBART decoder**.
- Training pairs are free: LaTeX/HTML source is converted to markdown and paired with the rendered PDF page (the paper shows the LaTeX → HTML → Markdown chain).
- Why it matters: a PDF has glyphs but loses semantics. Equations, tables and reading order are not in the text layer, so the only honest input is the rendered page.

### Source 10: Pix2Struct — Lee et al., 2023
**URL:** https://arxiv.org/abs/2210.03347 (full text)

- Pretraining is **screenshot parsing**: mask parts of a web page screenshot, ask the model to reconstruct the simplified HTML. That teaches visually-situated language before any OCR task.
- Inputs are variable-resolution: patches are extracted to a fixed sequence budget, so aspect ratio survives.
- Downstream: documents, charts, UIs, tables. It is the general "image-to-text" pretraining recipe that later document VLMs build on.

### Source 11: The VLM OCR family
- **GOT-OCR2.0** (arXiv:2409.01704): **580M parameters**, "OCR-2.0", a high-compression encoder plus a long-context decoder. One model for plain text, formatted text, formulas, tables, charts, sheet music and geometric shapes.
- **DeepSeek-OCR** (arXiv:2510.18234): "context optical compression". A **DeepEncoder** plus a DeepSeek-3B-MoE decoder; the question is how much text a small number of vision tokens can carry. The paper reports roughly **10× compression** at usable recovery quality.
- **olmOCR** (arXiv:2502.18443): fine-tune a VLM on PDF pages to linearize them into plain text, and build **olmOCR-Bench** from unit-test categories (text presence, math, tables, order). It also measures cost, because the goal is extracting trillions of tokens cheaply.
- **MinerU** (arXiv:2409.18839): an open-source PDF extraction pipeline (layout, OCR, formula, table) rather than a single VLM.
- Common pattern: the page goes in, a linearized text/markdown sequence comes out, and layout is implicit in the output order. That is both the strength (tables and reading order come for free) and the weakness (no boxes unless you ask for them, and errors are plausible prose).

### Source 12: PP-OCR — Du et al., 2020
**URL:** https://arxiv.org/abs/2009.09941 (abstract)

- The production shape: **text detection → text direction classifier → text recognition**.
- Ultra-light models; the Chinese system covers **6,622 characters** with a very small footprint.
- The point: "good enough" OCR is a system problem (speed, size, language coverage), not only an accuracy problem. The pipeline architecture survives because it is debuggable and cheap.

### Source 13: Detection lineage (short notes)
- **CTPN** (arXiv:1609.03605): vertical text proposals from anchors plus recurrent context, then link proposals into text lines.
- **PSENet** (arXiv:1806.02559): predict text kernels at several scales and grow the smallest to the largest, which separates touching instances.
- **CRAFT** (arXiv:1904.01941): character regions plus affinity between characters; word boxes fall out of connected components.
- **Mask TextSpotter** (arXiv:1807.02242): instance masks for text and recognition in one network.
- **ABCNet** (arXiv:2002.10200): Bezier curves for arbitrary shapes plus BezierAlign, real-time spotting.

### Source 14: Recognition lineage (short notes)
- **SAR** (arXiv:1811.00751): attention decoder over 2-D features, aimed at irregular text.
- **MASTER** (arXiv:1910.02562): transformer with multi-aspect non-local attention.
- **SVTR** (arXiv:2205.00159): a single visual model, no RNN.
- **PARSeq** (arXiv:2207.06966): permuted autoregressive decoding, context-aware, no separate language model.

---

## The shape of it: pipeline vs spotting vs OCR-free

Three ways to draw the same function, image → text:

- **Pipeline** (detect, crop, recognize): each part is trainable on its own data, failures are local and debuggable, latency is the sum. The crop is an information bottleneck: the recognizer never sees the page, so it cannot fix a bad box.
- **Spotting** (Mask TextSpotter, ABCNet): detection and recognition share features and a loss. Better context, fewer crops, harder to train and to label (you need boxes *and* transcripts).
- **OCR-free VLM** (Donut, Nougat, GOT, DeepSeek-OCR): the page is patches, the output is a token sequence. Layout, tables and reading order come out in the text. You pay in compute, data and hallucination risk, and you lose exact coordinates unless the model is trained to emit them.

None replaces the others in production. The pipeline is the cheap high-recall front end; the VLM is the expensive high-flexibility back end; spotting is the middle when latency matters.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three rows. Pipeline: image, detect, crop and read, text. Spotting: image, backbone, detection and recognition heads, text and boxes. OCR-free: image, patches, vision-language encoder-decoder, markdown or JSON.">
<text class="h" x="15" y="40">pipeline</text>
<text class="h" x="15" y="125">spotting</text>
<text class="h" x="15" y="210">OCR-free</text>
<rect class="bxa" x="100" y="20" width="80" height="34" rx="5"/>
<text class="s" x="140" y="42" text-anchor="middle">image</text>
<rect class="bx" x="192" y="20" width="80" height="34" rx="5"/>
<text class="s" x="232" y="42" text-anchor="middle">detect</text>
<rect class="bx" x="284" y="20" width="80" height="34" rx="5"/>
<text class="s" x="324" y="42" text-anchor="middle">crop + read</text>
<rect class="bxo" x="376" y="20" width="80" height="34" rx="5"/>
<text class="s" x="416" y="42" text-anchor="middle">text</text>
<path class="ln" d="M180,37 H192" marker-end="url(#p431r5a)"/>
<path class="ln" d="M272,37 H284" marker-end="url(#p431r5a)"/>
<path class="ln" d="M364,37 H376" marker-end="url(#p431r5a)"/>
<rect class="bxa" x="100" y="105" width="80" height="34" rx="5"/>
<text class="s" x="140" y="127" text-anchor="middle">image</text>
<rect class="bx" x="192" y="105" width="80" height="34" rx="5"/>
<text class="s" x="232" y="127" text-anchor="middle">backbone</text>
<rect class="bx" x="284" y="105" width="80" height="34" rx="5"/>
<text class="s" x="324" y="127" text-anchor="middle">det + rec</text>
<rect class="bxo" x="376" y="105" width="80" height="34" rx="5"/>
<text class="s" x="416" y="127" text-anchor="middle">text + box</text>
<path class="ln" d="M180,122 H192" marker-end="url(#p431r5a)"/>
<path class="ln" d="M272,122 H284" marker-end="url(#p431r5a)"/>
<path class="ln" d="M364,122 H376" marker-end="url(#p431r5a)"/>
<rect class="bxa" x="100" y="190" width="80" height="34" rx="5"/>
<text class="s" x="140" y="212" text-anchor="middle">image</text>
<rect class="bx" x="192" y="190" width="80" height="34" rx="5"/>
<text class="s" x="232" y="212" text-anchor="middle">patches</text>
<rect class="bx" x="284" y="190" width="80" height="34" rx="5"/>
<text class="s" x="324" y="212" text-anchor="middle">VLM</text>
<rect class="bxo" x="376" y="190" width="80" height="34" rx="5"/>
<text class="s" x="416" y="212" text-anchor="middle">markdown</text>
<path class="ln" d="M180,207 H192" marker-end="url(#p431r5a)"/>
<path class="ln" d="M272,207 H284" marker-end="url(#p431r5a)"/>
<path class="ln" d="M364,207 H376" marker-end="url(#p431r5a)"/>
<defs><marker id="p431r5a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The three architectures differ in where the image stops being pixels: after cropping (pipeline), inside a shared backbone (spotting), or never (OCR-free VLM).</figcaption>
</figure>

### Detection: regression vs segmentation

Two ways to answer "where is the text?":

- **Regression / anchors**: a network predicts boxes (or offsets from anchors) and scores, then NMS. CTPN links vertical proposals; EAST regresses a box or quad per pixel. Fast, simple, but boxes are a poor fit for curved or very long text, and NMS is a hyperparameter zoo.
- **Segmentation**: a network predicts a text mask, then post-processing turns the mask into instances. PSENet grows kernels to separate touching words, CRAFT predicts characters plus affinities, DBNet learns the binarization threshold itself. Better for arbitrary shapes; the cost moves into instance separation.

DBNet's contribution is subtle and big: the *post-processing* threshold was the non-differentiable step everyone tolerated. Making it a learned map means the network sees the exact objective it will be evaluated on.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Two columns. Regression: image, boxes or anchors, regress and NMS, polygons. Segmentation: image, pixel map, threshold or grow, polygons.">
<text class="h" x="120" y="24" text-anchor="middle">regression / anchors</text>
<text class="h" x="360" y="24" text-anchor="middle">segmentation</text>
<rect class="bxa" x="35" y="40" width="170" height="30" rx="5"/>
<text class="s" x="120" y="60" text-anchor="middle">image</text>
<rect class="bx" x="35" y="90" width="170" height="30" rx="5"/>
<text class="s" x="120" y="110" text-anchor="middle">boxes or anchors</text>
<rect class="bx" x="35" y="140" width="170" height="30" rx="5"/>
<text class="s" x="120" y="160" text-anchor="middle">regress + NMS</text>
<rect class="bxo" x="35" y="190" width="170" height="30" rx="5"/>
<text class="s" x="120" y="210" text-anchor="middle">polygons</text>
<path class="ln" d="M120,70 V90" marker-end="url(#p431r3a)"/>
<path class="ln" d="M120,120 V140" marker-end="url(#p431r3a)"/>
<path class="ln" d="M120,170 V190" marker-end="url(#p431r3a)"/>
<rect class="bxa" x="275" y="40" width="170" height="30" rx="5"/>
<text class="s" x="360" y="60" text-anchor="middle">image</text>
<rect class="bx" x="275" y="90" width="170" height="30" rx="5"/>
<text class="s" x="360" y="110" text-anchor="middle">pixel map</text>
<rect class="bx" x="275" y="140" width="170" height="30" rx="5"/>
<text class="s" x="360" y="160" text-anchor="middle">threshold / grow</text>
<rect class="bxo" x="275" y="190" width="170" height="30" rx="5"/>
<text class="s" x="360" y="210" text-anchor="middle">polygons</text>
<path class="ln" d="M360,70 V90" marker-end="url(#p431r3a)"/>
<path class="ln" d="M360,120 V140" marker-end="url(#p431r3a)"/>
<path class="ln" d="M360,170 V190" marker-end="url(#p431r3a)"/>
<text class="s m" x="120" y="246" text-anchor="middle">CTPN · EAST · ABCNet</text>
<text class="s m" x="360" y="246" text-anchor="middle">PSENet · CRAFT · DBNet</text>
<defs><marker id="p431r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Same question, two output representations: coordinates you regress, or a mask you threshold. The second handles curves and long lines much better.</figcaption>
</figure>

## CTC: why it is the hinge of recognition

Before CTC, a recognizer needed per-character boxes to train. CTC lets a sequence model learn from (image, transcript) pairs alone, which is what made CRNN possible and what still trains most recognizers.

The alignment problem: for a 25-frame output and a 3-letter word, there are astronomically many ways to place the letters. CTC does not choose one. It sums over all of them with a dynamic program, and the gradient of that sum pushes probability mass onto the alignments that work.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A three-frame, five-state CTC lattice for the target ab. States are blank, a, blank, b, blank. Arrows go right, diagonally down, and skip a blank. One highlighted path is blank at frame one, a at frame two, b at frame three.">
<text class="h" x="20" y="22">CTC lattice: target = "ab", T = 3</text>
<text class="s m" x="85" y="40" text-anchor="middle">t = 1</text>
<text class="s m" x="205" y="40" text-anchor="middle">t = 2</text>
<text class="s m" x="325" y="40" text-anchor="middle">t = 3</text>
<text class="s m" x="45" y="58" text-anchor="end">∅</text>
<text class="s m" x="45" y="93" text-anchor="end">a</text>
<text class="s m" x="45" y="128" text-anchor="end">∅</text>
<text class="s m" x="45" y="163" text-anchor="end">b</text>
<text class="s m" x="45" y="198" text-anchor="end">∅</text>
<rect class="bxa" x="71" y="47" width="28" height="22"/>
<rect class="bx" x="191" y="47" width="28" height="22"/>
<rect class="bx" x="311" y="47" width="28" height="22"/>
<rect class="bx" x="71" y="82" width="28" height="22"/>
<rect class="bxa" x="191" y="82" width="28" height="22"/>
<rect class="bx" x="311" y="82" width="28" height="22"/>
<rect class="bx" x="71" y="117" width="28" height="22"/>
<rect class="bx" x="191" y="117" width="28" height="22"/>
<rect class="bx" x="311" y="117" width="28" height="22"/>
<rect class="bx" x="71" y="152" width="28" height="22"/>
<rect class="bx" x="191" y="152" width="28" height="22"/>
<rect class="bxa" x="311" y="152" width="28" height="22"/>
<rect class="bx" x="71" y="187" width="28" height="22"/>
<rect class="bx" x="191" y="187" width="28" height="22"/>
<rect class="bx" x="311" y="187" width="28" height="22"/>
<path class="gr" d="M99,58 H191 M99,58 L191,93 M99,58 L191,128"/>
<path class="gr" d="M99,93 H191 M99,93 L191,128 M99,93 L191,163"/>
<path class="gr" d="M99,128 H191 M99,128 L191,163 M99,128 L191,198"/>
<path class="gr" d="M99,163 H191 M99,163 L191,198"/>
<path class="gr" d="M99,198 H191"/>
<path class="gr" d="M219,58 H311 M219,58 L311,93 M219,58 L311,128"/>
<path class="gr" d="M219,93 H311 M219,93 L311,128 M219,93 L311,163"/>
<path class="gr" d="M219,128 H311 M219,128 L311,163 M219,128 L311,198"/>
<path class="gr" d="M219,163 H311 M219,163 L311,198"/>
<path class="gr" d="M219,198 H311"/>
<path class="la" d="M85,69 V82 M205,104 L325,152"/>
<text class="s ac" x="120" y="240">one path: ∅ a b → "ab"</text>
<text class="s m" x="20" y="262">p("ab" | x) = Σ over every path that collapses to "ab"</text>
</svg>
<figcaption>The lattice is the HMM trellis in disguise. The forward variable sums all paths into a state; the backward variable sums all paths out of it; their product gives the gradient for every frame.</figcaption>
</figure>

A minimal forward pass (log space, numpy) makes the recurrence concrete:

```python
import numpy as np

def ctc_score(logp, target, blank):
    # logp: (T, C) log-softmax; target: label ids; returns log p(target | x)
    T, S = len(logp), 2 * len(target) + 1
    ext = [blank] + [x for t in target for x in (t, blank)]
    a = np.full((T, S), -np.inf)
    a[0, 0] = logp[0, ext[0]]
    if S > 1:
        a[0, 1] = logp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best = a[t - 1, s]
            if s > 0:
                best = np.logaddexp(best, a[t - 1, s - 1])
            if s > 1 and ext[s] != blank and ext[s] != ext[s - 2]:
                best = np.logaddexp(best, a[t - 1, s - 2])
            a[t, s] = best + logp[t, ext[s]]
    return np.logaddexp(a[-1, -1], a[-1, -2])
```

The three cases are the whole algorithm: stay, advance one state, or skip a blank when the next label differs from the current one.

## Recognition beyond CTC: attention and transformers

CTC's independence assumption is its strength (fast, monotonic, no alignment) and its weakness (no language model inside). Attention decoders (SAR), transformers (MASTER, SVTR), permuted autoregressive models (PARSeq) and TrOCR all relax it: the decoder sees the whole encoded image and can use context.

The practical split:
- **CTC** when you need speed, a lexicon, or a guaranteed monotonic reading order (lines, receipts).
- **Attention / transformer** when context matters (handwriting, ambiguous characters, irregular layouts) and latency allows.
- **Hybrid** (CTC + attention) in many production recognizers: CTC aligns, attention refines.

## End-to-end document AI: what the VLM actually changes

A document VLM does not just recognize text; it produces a *serialization*: markdown, JSON, HTML, or a field-value list. That is why it can do tables, reading order and formulas in one shot, and why its errors look different: a pipeline fails with a garbled character, a VLM fails with a plausible but wrong row.

The serious engineering is therefore in evaluation, not just modeling:
- **Unit tests on structure** (olmOCR-Bench style): does the table have the right number of cells, is the equation present, is the reading order right?
- **Grounding**: keep OCR tokens or boxes available when the downstream task needs coordinates (LayoutLM-style), instead of trusting a free-form generation.
- **Cost**: a VLM call per page is orders of magnitude more expensive than a CRNN crop; the compression question (DeepSeek-OCR) is about how few vision tokens can carry the text.

## Numbers that matter

| Fact | Value | Source |
| --- | --- | --- |
| EAST on ICDAR 2015 | F 0.7820 @ 13.2 fps, 720p, Titan-X | EAST paper |
| DBNet on ICDAR 2015 | F 82.3 @ 48 fps, ResNet-18, 736 px | DBNet paper |
| DBNet on MSRA-TD500 | F 82.8 @ 62 fps, ResNet-18 | DBNet paper |
| ICDAR 2015 size | 1,000 train / 500 test, 720×1280 | DBNet paper |
| CRNN input → frames | 100×32 image → 25 frames | CRNN paper |
| CRNN training data | 8M synthetic images (Synth90k) | CRNN paper |
| Tesseract classifier data | 60,160 samples | Tesseract paper |
| Donut | 143M params; 11M IIT-CDIP pages for pretraining | Donut paper |
| GOT-OCR2.0 | 580M params | GOT paper |

## Gotchas

- **Detection F and recognition accuracy are not the product.** A detector with F 82 can still feed the recognizer bad crops; measure end-to-end on your own pages.
- **Lexicon accuracy is inflated.** Always report lexicon-free numbers alongside, and say which lexicon.
- **Repeated characters need the blank.** `a a` without a blank collapses to one `a`; that is why CTC has a blank at all.
- **CTC cannot learn a strong internal language model** because frames are conditionally independent. Lexicon, beam search and LM rescoring are where the language lives.
- **Binarization can destroy faint text.** Modern detectors work on grayscale for a reason.
- **A VLM can hallucinate text** that is not on the page. Unit tests or OCR grounding are not optional.
- **Synthetic data is the backbone** (Synth90k, SynthDoG), and the domain gap is real: clean synthetic text is not a phone photo of a receipt.
- **"Text inside text" is still hard** for segmentation detectors (DBNet's own limitation): a word inside a larger word's region merges into one blob.

## Sources

All fetched 2026-12-20. "Full" = read the paper's own text; "abs" = title/abstract only.

- Smith, *An Overview of the Tesseract OCR Engine* (2007) — full, PDF.
- CRNN, arXiv:1507.05717 — full.
- CTC, Graves et al. (2006) — full, PDF; Distill guide (Hannun, 2017) — full.
- EAST, arXiv:1704.03155 — full.
- DBNet, arXiv:1911.08947 — full.
- TrOCR, arXiv:2109.10282 — full.
- Donut, arXiv:2111.15664 — full.
- LayoutLMv3, arXiv:2204.08387 — abs.
- Nougat, arXiv:2308.13418 — full.
- Pix2Struct, arXiv:2210.03347 — full.
- GOT-OCR2.0, arXiv:2409.01704 — full sections.
- DeepSeek-OCR, arXiv:2510.18234 — abstract + sections.
- olmOCR, arXiv:2502.18443 — sections.
- MinerU, arXiv:2409.18839 — abstract.
- PP-OCR, arXiv:2009.09941 — abs.
- CTPN arXiv:1609.03605; PSENet arXiv:1806.02559; CRAFT arXiv:1904.01941; Mask TextSpotter arXiv:1807.02242; ABCNet arXiv:2002.10200; SAR arXiv:1811.00751; MASTER arXiv:1910.02562; SVTR arXiv:2205.00159; PARSeq arXiv:2207.06966 — abs.
- Wikipedia, *Optical character recognition* — full article.
