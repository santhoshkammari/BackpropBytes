# Document Understanding: Reading the Layout

A document is not a string with pictures attached. It is a page: words at positions, arranged in columns, tables, headers and footers, where meaning often rides on *where* a word sits. "Total: 42.00" in a table row, in a footer, or next to "Tax" are three different facts. Document understanding is the branch of NLP that recovers text, geometry and structure from a page, then answers something about it: what kind of document is this, which fields does it contain, what does this table say, what is the answer to this question.

This note follows the pipeline from pixels to answers, then the models, datasets, metrics and the places where real systems break.

## Why layout is information

Three signals are on every page, and each one is lost if you flatten the page to plain text:

- **Text**: the characters, and their reading order.
- **Geometry**: the bounding box of each word or block, plus alignment, spacing and font size. This is what separates a label from its value, a heading from a paragraph, a table cell from a footnote.
- **Image**: stamps, signatures, checkboxes, logos, handwriting, table rules, highlighting. Some of it is not text at all.

A two-column paper read top-to-bottom, line by line, interleaves the columns and becomes nonsense. A receipt read without boxes cannot tell an item price from the total. A form read without boxes cannot pair "Date" with "2024-01-01". Layout is not decoration on top of the text; it is part of the text's meaning.

## The pipeline

<figure class="dg">
<svg viewBox="0 0 480 450" role="img" aria-label="The document understanding pipeline: acquire the page, preprocess it, read text with OCR or from the PDF text layer, analyze layout and reading order, extract structure such as tables and key-value pairs, run the semantic task, and send low-confidence results to human review.">
<defs><marker id="r320a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Document understanding pipeline</text>
<rect class="bxa" x="30" y="36" width="250" height="38" rx="5"/>
<text x="155" y="60" text-anchor="middle">Acquire the page</text>
<path class="ln" d="M155,74 V96" marker-end="url(#r320a)"/>
<rect class="bx" x="30" y="96" width="250" height="38" rx="5"/>
<text x="155" y="120" text-anchor="middle">Preprocess: rotate, deskew, DPI</text>
<path class="ln" d="M155,134 V156" marker-end="url(#r320a)"/>
<rect class="bx" x="30" y="156" width="250" height="38" rx="5"/>
<text x="155" y="180" text-anchor="middle">Read text: OCR or PDF text layer</text>
<path class="ln" d="M155,194 V216" marker-end="url(#r320a)"/>
<rect class="bx" x="30" y="216" width="250" height="38" rx="5"/>
<text x="155" y="240" text-anchor="middle">Layout: regions + reading order</text>
<path class="ln" d="M155,254 V276" marker-end="url(#r320a)"/>
<rect class="bx" x="30" y="276" width="250" height="38" rx="5"/>
<text x="155" y="300" text-anchor="middle">Structure: tables, key-value pairs</text>
<path class="ln" d="M155,314 V336" marker-end="url(#r320a)"/>
<rect class="bxo" x="30" y="336" width="250" height="38" rx="5"/>
<text x="155" y="360" text-anchor="middle">Task: classify, extract, answer</text>
<path class="ln" d="M155,374 V396" marker-end="url(#r320a)"/>
<rect class="bx" x="30" y="396" width="250" height="38" rx="5"/>
<text x="155" y="420" text-anchor="middle">Review low-confidence output</text>
<text class="s m" x="296" y="60">text or pixels</text>
<text class="s m" x="296" y="120">clean page image</text>
<text class="s m" x="296" y="180">words + boxes</text>
<text class="s m" x="296" y="240">regions, in order</text>
<text class="s m" x="296" y="300">cells, pairs, fields</text>
<text class="s m" x="296" y="360">JSON or answer</text>
<text class="s m" x="296" y="420">human check</text>
</svg>
<figcaption>Each stage produces what the next one consumes; the boxes are the audit trail when an answer turns out wrong.</figcaption>
</figure>

### Acquisition: born-digital vs scanned

How the page arrives decides half the design.

- **Born-digital PDFs** already carry a text layer: characters with coordinates, fonts, and often structure tags. `pdfplumber` (built on `pdfminer.six`) exposes words, lines, rectangles and tables, and [its own README](https://github.com/jsvine/pdfplumber) says it works best on machine-generated, rather than scanned, PDFs. `PyMuPDF` wraps MuPDF and is much faster; it is [AGPL or commercial licensed](https://pymupdf.readthedocs.io/en/latest/about.html).
- **Scanned PDFs and images** are pixels only. They need OCR before anything text-shaped can happen.
- **Mixed PDFs** are common: a digital cover page, scanned exhibits, an OCR layer of varying quality. Decide per page, not per document.

The text layer is not automatically truthful. It can be missing, garbled by bad font encodings, duplicated under an image, or still present under a redaction box. Always check a sample against the rendered page.

### Preprocessing

Cheap steps that prevent expensive failures: honor the page rotation flag, deskew small angles, fix DPI (300 is a common OCR target, 72 is the PDF default), denoise and binarize faint scans, split facing pages, and detect blank pages. Cropping to the content area helps layout models trained on tight pages, but keep the full page coordinates so results can be mapped back.

## OCR internals

OCR is two models in sequence: **text detection** finds where text is, **text recognition** reads what is inside each box. A page with 2,000 words is 2,000 small recognition problems plus one big detection problem.

### Text detection

The output is a set of quadrilaterals or polygons, one per text line or word. Three representative families:

- **DBNet** (Differentiable Binarization, [arXiv:1911.08947](https://arxiv.org/abs/1911.08947)) predicts a text probability map and learns the binarization threshold jointly with the segmentation, so the post-processing is differentiable. With a ResNet-18 backbone the paper reports F = 82.8 at 62 FPS on MSRA-TD500.
- **EAST** ([arXiv:1704.03155](https://arxiv.org/abs/1704.03155)) regresses rotated boxes and scores directly from a fully convolutional network. The paper reports F = 0.7820 at 13.2 fps on 720p ICDAR 2015 images.
- **CRAFT** predicts character-region affinity instead of whole words, which helps with curved and tightly spaced text.

Detection is the weak point on tables (lines cross text), dense footnotes, stamps, and very small print. Upscaling and removing table rules before detection often beats a bigger model.

### Text recognition

Given a cropped text image, produce the string.

- **CRNN** ([arXiv:1507.05717](https://arxiv.org/abs/1507.05717)) is the classic shape: a CNN extracts features along the width, a bidirectional RNN models the sequence, and CTC loss aligns characters without per-character labels.
- **TrOCR** ([arXiv:2109.10282](https://arxiv.org/abs/2109.10282)) drops the RNN and CTC: a ViT-style encoder feeds a Transformer decoder that generates the text autoregressively, like a tiny language model over characters.
- **PP-OCR** keeps recognition heads tiny on purpose. The PaddleOCR paper reports 3.5M parameters for a head covering 6,622 Chinese characters and 2.8M for 63 alphanumerics, so the detector can run everywhere.

### Engines

[Tesseract](https://tesseract-ocr.github.io/tessdoc/) is the long-standing open baseline: an LSTM recognizer since version 4.0, 100+ languages and 35+ scripts, Apache 2.0. PaddleOCR and docTR are the modern open alternatives; cloud OCR is the usual fallback for handwriting and bad scans. Always measure on your own documents: benchmark numbers rarely transfer to receipts, stamps or Devanagari forms.

## Layout analysis and reading order

OCR gives a bag of words with boxes. Layout analysis groups them into regions and puts those regions in reading order.

### Region classes

Typical labels: title, paragraph, table, figure, caption, list, header, footer, page number, formula, signature. The datasets that taught these labels:

- **PubLayNet**: 360k+ page images from PubMed Central, five layout classes. The common pretraining set for page segmentation.
- **DocLayNet**: 80,863 pages, 11 layout classes, built to be more diverse than scientific papers; it is the layout model training set behind Docling.
- **DocBank**: 500K pages with token-level layout annotations.
- **TableBank**: 417K tables scraped with weak supervision from Word and LaTeX documents.

Models are usually object detectors (Mask R-CNN, DETR) or segmentation networks. The Table Transformer from Microsoft is literally a DETR trained for table detection and structure on PubTables-1M.

### Reading order

Reading order is the quiet failure mode. "Sort boxes by y then x" works on single-column pages and fails on:

- two or three column papers and brochures,
- sidebars, pull quotes and footnotes,
- tables, where order is row-major inside the table but the table is one block in the page order,
- headers and footers, which must be removed or pushed to the end,
- forms, where the order is label → value, not top-to-bottom.

Classic approaches are XY-cut (recursively split on whitespace gaps) and column detection. Modern layout models predict region order directly, and some document parsers expose an explicit `order` field per block. Whichever way it is done, check it: an LLM fed scrambled blocks will answer confidently and wrongly.

## The task zoo

### Classification

Given a page image (and maybe its text), predict a document type. **RVL-CDIP** is the standard: 400,000 images in 16 classes (letter, memo, email, invoice, form, scientific report, ...). Layout-aware and OCR-free models both compete here; Donut reports 95.3 on RVL-CDIP.

### Form understanding and key information extraction

Form understanding asks for semantic entities (question, answer, header) and relations between them. **FUNSD** is the benchmark: 199 annotated forms with more than 30,000 words. KIE is the business version: pull typed fields from a document.

- **CORD**: 1,000 Indonesian receipts (800 train / 100 val / 100 test), 30 field classes in a nested receipt schema.
- **SROIE** (ICDAR 2019): 1,000 scanned receipts; the extraction task asks for company, address, date and total, alongside text localisation and OCR subtasks.
- **Kleister**: long business documents. NDA has 540 documents / 3,229 pages / 2,160 entities; Charity has 2,788 reports / 61,643 pages / 21,612 entities. Best reported F1 is 81.77 and 83.57 respectively.
- **DocILE**: 6.7k real business documents across 55 field classes, plus 100k synthetic documents and roughly 1M unlabeled ones, for key information localization and extraction and line-item recognition.

KIE is scored with field-level F1 after normalization (dates, amounts, casing). The hard part is rarely the model; it is the schema and the normalization rules.

### Tables

Table extraction is three problems stacked:

1. **Detection**: find the table on the page.
2. **Structure recognition**: recover rows, columns, spanning cells and headers.
3. **Cell content**: OCR or parse each cell.

**PubTabNet** has 568k table images with HTML ground truth and introduced **TEDS** (Tree Edit Distance Similarity) for scoring structure plus content. **PubTables-1M** has 575,305 detection pages and 947,642 tables; its Table Transformer (DETR with a ResNet-18 backbone) reports 0.970 AP for table detection, and the authors also proposed **GriTS** (Grid Table Similarity), which compares the implied grid instead of the HTML tree.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Table extraction as three stacked steps: detect the table region, recover rows, columns and spans, then read each cell. The output is an HTML grid, scored with TEDS or GriTS.">
<defs><marker id="r320d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">From table image to cells</text>
<rect class="bx" x="20" y="36" width="200" height="110"/>
<path class="ln" d="M20,72 H220"/>
<path class="ln" d="M20,108 H220"/>
<path class="ln" d="M86,36 V146"/>
<path class="ln" d="M153,36 V146"/>
<text class="s mono" x="26" y="60">Item</text>
<text class="s mono" x="92" y="60">Qty</text>
<text class="s mono" x="159" y="60">Price</text>
<text class="s mono" x="26" y="96">A4 paper</text>
<text class="s mono" x="92" y="96">2</text>
<text class="s mono" x="159" y="96">12.00</text>
<text class="s mono" x="26" y="132">Ink</text>
<text class="s mono" x="92" y="132">1</text>
<text class="s mono" x="159" y="132">30.00</text>
<path class="ln" d="M120,146 V170" marker-end="url(#r320d)"/>
<rect class="bxa" x="20" y="170" width="200" height="34" rx="5"/>
<text class="s" x="120" y="191" text-anchor="middle">1. detect the table region</text>
<path class="ln" d="M120,204 V224" marker-end="url(#r320d)"/>
<rect class="bxa" x="20" y="224" width="200" height="34" rx="5"/>
<text class="s" x="120" y="245" text-anchor="middle">2. rows, columns, spans</text>
<path class="ln" d="M120,258 V278" marker-end="url(#r320d)"/>
<rect class="bxa" x="20" y="278" width="200" height="34" rx="5"/>
<text class="s" x="120" y="299" text-anchor="middle">3. read each cell</text>
<text class="s m" x="250" y="188">output: HTML grid</text>
<text class="s mono" x="250" y="212">&lt;table&gt;&lt;tr&gt;</text>
<text class="s mono" x="250" y="232">&lt;td&gt;Item&lt;/td&gt;...</text>
<text class="s mono" x="250" y="252">&lt;/tr&gt;&lt;/table&gt;</text>
<text class="s m" x="250" y="288">scores:</text>
<text class="s mono" x="250" y="308">TEDS, GriTS</text>
</svg>
<figcaption>Detection, structure and cell text fail independently; a perfect OCR on a wrong cell grid is still wrong.</figcaption>
</figure>

### Document visual question answering

**DocVQA** ([arXiv:2007.00398](https://arxiv.org/abs/2007.00398)) asks free-form questions about document images: 50,000 questions over 12,767 images. The primary metric is **ANLS** (Average Normalized Levenshtein Similarity), borrowed from ST-VQA: for each prediction, `score = 1 - edit_distance / max(len(pred), len(gt))`, kept only if it is at least 0.5, then averaged. Exact-match accuracy is reported too. Human performance is 94.36% accuracy and 0.981 ANLS, which shows how much room there was at the start.

### Long, multi-page documents

Real packets are not one page. **MMLongBench-Doc** ([arXiv:2407.01523](https://arxiv.org/abs/2407.01523)) has 1,062 questions over 130 PDFs averaging 49.4 pages, with 33.2% of questions requiring evidence from multiple pages and 22.8% unanswerable. GPT-4o scores 42.7 F1 and GPT-4V 31.4. Single-page DocVQA numbers overstate what a model can do on a 50-page filing.

## Layout-aware pretraining

The key idea of the LayoutLM family: treat each text token as a triple (word, box, image patch) and pretrain a Transformer on all three.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="LayoutLMv2 input: a 224 by 224 page image becomes a 7 by 7 grid of 49 image patches, which are added to 512 text tokens for 561 positions in the Transformer encoder, with relative 1D and spatial 2D attention bias.">
<defs><marker id="r320b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LayoutLMv2: text + patches</text>
<rect class="bx" x="20" y="44" width="140" height="140"/>
<path class="gr" d="M40,44 V184 M60,44 V184 M80,44 V184 M100,44 V184 M120,44 V184 M140,44 V184"/>
<path class="gr" d="M20,64 H160 M20,84 H160 M20,104 H160 M20,124 H160 M20,144 H160 M20,164 H160"/>
<rect class="bxa" x="80" y="104" width="20" height="20"/>
<text class="s m" x="90" y="204" text-anchor="middle">224 × 224 image</text>
<path class="ln" d="M160,114 H196" marker-end="url(#r320b)"/>
<text class="s" x="200" y="110">7 × 7 = 49</text>
<text class="s m" x="200" y="128">image patches</text>
<rect class="bxa" x="280" y="44" width="180" height="32" rx="4"/>
<text class="s mono" x="370" y="65" text-anchor="middle">512 text tokens</text>
<rect class="bxo" x="280" y="84" width="90" height="32" rx="4"/>
<text class="s mono" x="325" y="105" text-anchor="middle">49 patches</text>
<text class="s ok" x="384" y="105">= 561</text>
<path class="ln" d="M370,116 V140" marker-end="url(#r320b)"/>
<rect class="bx" x="280" y="140" width="180" height="40" rx="4"/>
<text class="s" x="370" y="164" text-anchor="middle">Transformer encoder</text>
<text class="s m" x="280" y="204">attention bias: 1D relative</text>
<text class="s m" x="280" y="222">+ 2D spatial</text>
</svg>
<figcaption>Text is capped at 512 tokens; the 7×7 visual feature map adds 49 more, so the encoder sees 561 positions.</figcaption>
</figure>

### LayoutLM

[LayoutLM](https://arxiv.org/abs/1912.13318) starts from BERT and adds two things: 2D position embeddings (one embedding for x, one for y, each with up to 1,024 positions) and an image embedding per token. Boxes are `(x0, y0, x1, y1)` normalized to 0–1000, which keeps them resolution-independent. On FUNSD, adding layout to the text model moves F1 from 70.72 to 79.27; SROIE goes 94.02 → 95.24 and RVL-CDIP 93.07 → 94.42. The same recipe, same weights, better layout.

### LayoutLMv2

[LayoutLMv2](https://arxiv.org/abs/2012.14740) merges text and image into one Transformer stream instead of late fusion. The visual backbone turns a 224×224 page into a 7×7×256 feature map: 49 image tokens. With 512 text tokens that is a 561-token sequence. Attention gets a relative-position bias composed from a 1D text term and a 2D spatial term. Results jump across the board: FUNSD 78.95 → 84.20, CORD 94.93 → 96.01, SROIE 95.24 → 97.81, Kleister-NDA 83.40 → 85.20, RVL-CDIP 94.43 → 95.64, DocVQA 72.95 → 86.72.

### LayoutLMv3 and friends

[LayoutLMv3](https://arxiv.org/abs/2204.08387) replaces the CNN with ViT patch embeddings and uses byte-pair encoding, so text and image share one patch-like backbone. It pretrains with masked language modeling, masked image modeling, and a word-patch alignment objective that predicts whether a word's corresponding patch is masked. HF's model docs describe the same three objectives.

The family branched:

- **BROS** ([arXiv:2108.04539](https://arxiv.org/abs/2108.04539)) encodes relative spatial positions and adds area-masked language modeling (mask a 2D area, predict its tokens).
- **LiLT** ([arXiv:2202.13669](https://arxiv.org/abs/2202.13669)) plugs a language-independent layout Transformer into any pretrained RoBERTa, so each language keeps its own text model.
- **TILT** ([arXiv:2102.09550](https://arxiv.org/abs/2102.09550)) is an encoder-decoder combining text, image and layout.
- **DocFormer** ([arXiv:2106.11539](https://arxiv.org/abs/2106.11539)) shares one multimodal Transformer across text, vision and layout.
- **StructuralLM** ([arXiv:2105.11210](https://arxiv.org/abs/2105.11210)) models cells rather than words, with layout-aware pretraining for forms.
- **LayoutXLM** extends the LayoutLMv2 recipe to multilingual documents, evaluated on XFUND.

### DocLLM: layout without images

[DocLLM](https://arxiv.org/abs/2401.00908) keeps only text and bounding boxes: no image encoder at all. Spatial structure enters through disentangled attention matrices (separate text-to-text, text-to-spatial, spatial-to-text terms), and pretraining uses text infilling, which suits irregular layouts with missing pieces. It is the pragmatic choice when page images are expensive but boxes are free.

## OCR-free models

The alternative to the OCR pipeline is one image-to-text model trained end to end.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two pipelines. On the left, a page image goes through OCR into text and boxes, then a text model, then an answer. On the right, a page image goes straight into an image encoder and a text decoder, then an answer.">
<defs><marker id="r320c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">OCR + text model</text>
<text class="h" x="260" y="22">OCR-free</text>
<rect class="bx" x="20" y="36" width="200" height="34" rx="4"/>
<text class="s" x="120" y="57" text-anchor="middle">page image</text>
<path class="ln" d="M120,70 V90" marker-end="url(#r320c)"/>
<rect class="bxw" x="20" y="90" width="200" height="34" rx="4"/>
<text class="s" x="120" y="111" text-anchor="middle">OCR: detect + recognize</text>
<path class="ln" d="M120,124 V144" marker-end="url(#r320c)"/>
<rect class="bx" x="20" y="144" width="200" height="34" rx="4"/>
<text class="s" x="120" y="165" text-anchor="middle">text + boxes</text>
<path class="ln" d="M120,178 V198" marker-end="url(#r320c)"/>
<rect class="bx" x="20" y="198" width="200" height="34" rx="4"/>
<text class="s" x="120" y="219" text-anchor="middle">text model</text>
<path class="ln" d="M120,232 V252" marker-end="url(#r320c)"/>
<rect class="bxo" x="20" y="252" width="200" height="34" rx="4"/>
<text class="s" x="120" y="273" text-anchor="middle">answer</text>
<rect class="bx" x="260" y="36" width="200" height="34" rx="4"/>
<text class="s" x="360" y="57" text-anchor="middle">page image</text>
<path class="ln" d="M360,70 V90" marker-end="url(#r320c)"/>
<rect class="bx" x="260" y="90" width="200" height="34" rx="4"/>
<text class="s" x="360" y="111" text-anchor="middle">image encoder</text>
<path class="ln" d="M360,124 V144" marker-end="url(#r320c)"/>
<rect class="bx" x="260" y="144" width="200" height="34" rx="4"/>
<text class="s" x="360" y="165" text-anchor="middle">text decoder</text>
<path class="ln" d="M360,178 V198" marker-end="url(#r320c)"/>
<rect class="bxo" x="260" y="198" width="200" height="34" rx="4"/>
<text class="s" x="360" y="219" text-anchor="middle">answer</text>
<text class="s m" x="20" y="300">left: errors propagate · right: more data, no boxes</text>
</svg>
<figcaption>OCR-based systems are debuggable stage by stage; OCR-free systems trade that for one model and no box grounding.</figcaption>
</figure>

- **Donut** ([arXiv:2111.15664](https://arxiv.org/abs/2111.15664)) pairs a Swin image encoder with a BART text decoder and reads the page straight into JSON or Markdown. It reports CORD 91.3, RVL-CDIP 95.3 and DocVQA 67.5. The base model was trained on 64 A100s for about 2.5 days on IIT-CDIP (11M pages) plus SynthDoG synthetic documents, and it is MIT licensed.
- **Pix2Struct** ([arXiv:2210.03347](https://arxiv.org/abs/2210.03347)) pretrains by parsing masked web-page screenshots into simplified HTML, with variable-resolution inputs and the prompt rendered onto the image. It was the first single model to reach state of the art on six of nine tasks across documents, illustrations, UIs and natural images.
- **Nougat** ([arXiv:2308.13418](https://arxiv.org/abs/2308.13418)) is a Visual Transformer that turns scientific PDF pages into Markdown/LaTeX, aimed squarely at math and tables.
- **GOT** ([arXiv:2409.01704](https://arxiv.org/abs/2409.01704)) is a 580M-parameter unified OCR model with a high-compression encoder and a long-context decoder; it emits plain or formatted text (Markdown, LaTeX, SMILES, kern), and supports region-level recognition guided by coordinates or color.

The trade-off is real. OCR-free removes OCR error propagation and the coordinate bookkeeping, but it needs much more training data and compute, it can hallucinate text that is not on the page, and it gives no word boxes for citation or review. OCR-based pipelines are slower and uglier but every stage can be inspected.

## The LLM and VLM era

General vision-language models now read documents zero-shot.

- **Qwen2-VL** ([arXiv:2409.12191](https://arxiv.org/abs/2409.12191)) introduces Naive Dynamic Resolution (an image becomes as many visual tokens as its size warrants) and M-RoPE, a rotary position embedding split across text, image and video positions. It ships in 2B, 8B and 72B sizes.
- **Florence-2** ([arXiv:2311.06242](https://arxiv.org/abs/2311.06242)) treats every vision task as a text prompt and a text answer, trained on FLD-5B: 5.4 billion annotations over 126 million images.
- **GPT-4o / GPT-4V** are the reference points on MMLongBench-Doc, at 42.7 and 31.4 F1.

The practical split that has emerged: a layout model for reading order, OCR or a text layer for grounding and audit, and a VLM for the final semantic answer. Pure end-to-end VLMs win demos and lose audits.

## Retrieval over pages (RAG)

For a corpus of documents, understanding is usually retrieval plus answering.

The classic route: OCR → text chunks → embedding index → retrieve → LLM. It is cheap and works, but chunks lose tables, figures and the page context around a heading.

**ColPali** ([arXiv:2407.01449](https://arxiv.org/abs/2407.01449)) retrieves over page *images*: a VLM embeds every patch of the page into a multi-vector representation, and queries are scored with late interaction (MaxSim: each query token takes its best matching patch, then sum). On the ViDoRe benchmark, ColPali v1.3 reaches 84.8 and ColQwen2 v1.0 reaches 89.3. It keeps the table and the figure intact, at the cost of storing hundreds of vectors per page.

A robust design is hybrid: page-image vectors for recall, OCR text for exact numbers and citations, and a reranker before the answer model.

## Metrics

| Task | Metric | What it measures |
| --- | --- | --- |
| Classification | accuracy | top-1 document type |
| KIE | field-level F1 | exact match per field after normalization |
| Form understanding | F1 | entity labels and relations |
| DocVQA | ANLS | 1 − normalized Levenshtein, zeroed below 0.5 |
| Table structure + content | TEDS | tree edit distance between HTML trees |
| Table structure | GriTS | similarity of the implied cell grid |
| Layout detection | mAP | IoU-thresholded region detection |
| Retrieval | nDCG@5 | ranking quality on ViDoRe |

Two warnings. ANLS is forgiving: a model can be close and still wrong, which matters for amounts and dates. TEDS is unforgiving in the other direction: one wrong cell shifts the tree and the score collapses. Report per-field or per-region breakdowns, not just the headline.

## Tools

| Tool | Use | Notes |
| --- | --- | --- |
| `pdfplumber` | text, words, tables from digital PDFs | built on pdfminer.six; no OCR |
| `PyMuPDF` | fast text, blocks, render, OCR hooks | MuPDF; AGPL or commercial |
| Tesseract | classic OCR | Apache 2.0; 100+ languages |
| PaddleOCR | detection + recognition + layout | strong multilingual OCR |
| docTR | detection + recognition | Apache 2.0; Mindee |
| Table Transformer | table detection and structure | DETR on PubTables-1M |
| Docling | PDF → structured `DoclingDocument` | MIT; DocLayNet layout + TableFormer |
| MinerU | PDF/Office/images → Markdown/JSON | all-in-one parsing pipeline |

For a quick production baseline: `pdfplumber` or `PyMuPDF` for digital PDFs, Tesseract or PaddleOCR for scans, a layout model for regions and order, and a VLM for the final answer. Then measure on 50 of your own pages before trusting any benchmark number.

## Production failure modes

The list to check before blaming the model:

- **Rotation and skew**: a page scanned sideways still OCRs into plausible garbage.
- **Mixed pages**: digital text layer on page 1, scan on page 2, OCR layer on page 3.
- **Reading order**: multi-column, sidebars, footnotes; the top failure that looks like a reasoning failure.
- **Tables across pages**: header repeated or not, continued rows, spans.
- **Stamps and signatures over text**: OCR reads the stamp, loses the word underneath.
- **Handwriting and checkboxes**: not text; needs a dedicated model or human.
- **Redactions**: a black box does not always remove the text underneath from the PDF text layer.
- **Coordinate systems**: PDF points with origin at bottom-left vs image pixels with origin at top-left; y must be flipped somewhere.
- **DPI**: the same box means different pixels at 72 vs 300 DPI.
- **Duplicate text**: an OCR layer on top of a scan can make every word appear twice.
- **Font encodings**: broken ToUnicode maps give `(cid:123)` gibberish from a perfectly good PDF.
- **Language mix**: one Tesseract language per run loses the other script.
- **Faint scans**: carbon copies and faxes need contrast work before OCR.
- **Page furniture**: headers, footers and page numbers repeated into every chunk pollute retrieval.

Each of these is a data bug more often than a model bug.

## Datasets at a glance

| Dataset | Task | Size | Metric |
| --- | --- | --- | --- |
| FUNSD | form understanding | 199 forms, 30k+ words | F1 |
| CORD | receipt KIE | 1,000 receipts, 30 classes | field F1 |
| SROIE | receipt KIE | 1,000 receipts | field F1 |
| Kleister-NDA | long-doc KIE | 540 docs, 3,229 pages | F1 |
| Kleister-Charity | long-doc KIE | 2,788 reports, 61,643 pages | F1 |
| DocILE | business KIE | 6.7k docs, 55 classes | field F1 |
| RVL-CDIP | classification | 400k images, 16 classes | accuracy |
| DocVQA | question answering | 50k questions, 12,767 images | ANLS |
| PubLayNet | layout | 360k+ pages | mAP |
| DocLayNet | layout | 80,863 pages, 11 classes | mAP |
| DocBank | layout | 500K pages | mAP |
| TableBank | table detection | 417K tables | mAP |
| PubTabNet | table structure | 568k images | TEDS |
| PubTables-1M | table detection | 575,305 pages, 947,642 tables | AP / GriTS |
| MMLongBench-Doc | long-doc QA | 1,062 questions, 130 PDFs | F1 |

## Takeaways

- Layout is a first-class input. A box per token is the cheapest big win in document NLP.
- OCR quality caps everything downstream. Keep the boxes, even when the answer model does not need them.
- Reading order is the silent failure. Check it on multi-column pages before tuning anything else.
- Tables are a separate problem with their own datasets and metrics. Do not expect a text model to recover a merged cell.
- OCR-free and VLM models are excellent answer models; OCR and layout models are still the best auditors.
- Benchmarks are not your documents. Measure on your own scans, with your own fields, before shipping.

## Sources

- LayoutLM: <https://arxiv.org/abs/1912.13318> · HF docs <https://huggingface.co/docs/transformers/model_doc/layoutlm>
- LayoutLMv2: <https://arxiv.org/abs/2012.14740> · HF docs <https://huggingface.co/docs/transformers/model_doc/layoutlmv2>
- LayoutLMv3: <https://arxiv.org/abs/2204.08387> · HF docs <https://huggingface.co/docs/transformers/model_doc/layoutlmv3>
- BROS: <https://arxiv.org/abs/2108.04539> · LiLT: <https://arxiv.org/abs/2202.13669> · TILT: <https://arxiv.org/abs/2102.09550>
- DocFormer: <https://arxiv.org/abs/2106.11539> · StructuralLM: <https://arxiv.org/abs/2105.11210>
- DocLLM: <https://arxiv.org/abs/2401.00908>
- Donut: <https://arxiv.org/abs/2111.15664> · code <https://github.com/clovaai/donut>
- Pix2Struct: <https://arxiv.org/abs/2210.03347> · Nougat: <https://arxiv.org/abs/2308.13418> · GOT: <https://arxiv.org/abs/2409.01704>
- Qwen2-VL: <https://arxiv.org/abs/2409.12191> · Florence-2: <https://arxiv.org/abs/2311.06242>
- DocVQA: <https://arxiv.org/abs/2007.00398> · MMLongBench-Doc: <https://arxiv.org/abs/2407.01523> · ColPali: <https://arxiv.org/abs/2407.01449>
- DBNet: <https://arxiv.org/abs/1911.08947> · EAST: <https://arxiv.org/abs/1704.03155> · CRNN: <https://arxiv.org/abs/1507.05717> · TrOCR: <https://arxiv.org/abs/2109.10282>
- TableBank: <https://arxiv.org/abs/1903.01949> · PubTabNet: <https://arxiv.org/abs/1911.10683> · PubTables-1M: <https://arxiv.org/abs/2110.00061> · GriTS: <https://arxiv.org/abs/2203.12555>
- DocILE: <https://arxiv.org/abs/2302.05658>
- Tesseract: <https://tesseract-ocr.github.io/tessdoc/> · PaddleOCR: <https://github.com/PaddlePaddle/PaddleOCR>
- pdfplumber: <https://github.com/jsvine/pdfplumber> · PyMuPDF: <https://pymupdf.readthedocs.io/>
- Docling: <https://github.com/docling-project/docling> · MinerU: <https://github.com/opendatalab/MinerU> · Table Transformer: <https://github.com/microsoft/table-transformer>
- CORD: <https://github.com/clovaai/cord> · SROIE: <https://rrc.cvc.uab.es/?ch=13>
