# 615 — Document AI and Layout Analysis

**Part:** Computer Vision
**Status:** done
**Scope:** from a page image to structured output: layout detection, table structure, reading order, OCR-free document VLMs, and how the field measures itself on DocLayNet-style data.

## What Document AI is

Document AI is the set of models that turn a document (a PDF, a scan, a photo of a form) into a machine-usable structure: text, regions, tables, reading order, key–value pairs and relations. It is not one model. It is a stack of decisions about what to keep from the page and how to represent it.

The 2022 DocLayNet paper states the problem plainly: accurate layout analysis is a key requirement for high-quality PDF conversion, and the deep detectors of the time were trained mostly on scientific articles from PubMed and arXiv ([DocLayNet, arXiv:2206.01062](https://arxiv.org/abs/2206.01062)). A model that scores well on a paper dataset can still fall apart on an annual report, a patent, a tender or a manual, because those pages have different layout conventions. That gap is the reason the dataset exists.

## The pipeline

A conventional document-AI pipeline has these stages:

1. **Ingest.** Born-digital PDFs carry a text layer and vector coordinates. Scans and photos do not, so they are rasterized and sent through OCR or a document VLM.
2. **Layout analysis.** Find the regions on the page and classify them: text, title, section header, table, picture, caption, formula, list item, header, footer, footnote.
3. **Text recognition.** Either read the PDF text layer per region, or run OCR (text detection, then recognition), or let a document VLM read the whole page.
4. **Table structure.** Recover rows, columns and spanning cells, not just the table's bounding box.
5. **Reading order.** Turn the set of regions into one sequence that a human would read.
6. **Functional analysis.** Decide which table cells are headers, which fields are keys and values, and which elements are related.
7. **Serialization.** JSON, HTML, Markdown, hOCR or ALTO.

<figure class="dg">
<svg viewBox="0 0 480 360" role="img" aria-label="A page image goes through layout detection, text and table structure recognition, reading order, and becomes structured output. Each stage has its own evaluation metric on the right: mAP for layout, character error rate and TEDS for text and tables, order edit distance for reading order, and ANLS or F1 for final answers.">
<defs><marker id="n615a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A page becomes structured data in five steps</text>
<rect class="bxa" x="40" y="40" width="280" height="44" rx="6"/>
<text x="50" y="58">page image / PDF</text>
<text class="s mono m" x="50" y="74">2480 × 3508 px at 300 dpi</text>
<path class="ln" d="M180,84 V100" marker-end="url(#n615a)"/>
<rect class="bx" x="40" y="104" width="280" height="44" rx="6"/>
<text x="50" y="122">layout detection</text>
<text class="s mono m" x="50" y="138">text · title · table · figure</text>
<text class="s m" x="335" y="130">mAP</text>
<path class="ln" d="M180,148 V164" marker-end="url(#n615a)"/>
<rect class="bx" x="40" y="168" width="280" height="44" rx="6"/>
<text x="50" y="186">text + table structure</text>
<text class="s mono m" x="50" y="202">OCR · cells · row/col spans</text>
<text class="s m" x="335" y="194">CER · TEDS</text>
<path class="ln" d="M180,212 V228" marker-end="url(#n615a)"/>
<rect class="bx" x="40" y="232" width="280" height="44" rx="6"/>
<text x="50" y="250">reading order</text>
<text class="s mono m" x="50" y="266">blocks → one sequence</text>
<text class="s m" x="335" y="258">order edit distance</text>
<path class="ln" d="M180,276 V292" marker-end="url(#n615a)"/>
<rect class="bxo" x="40" y="296" width="280" height="44" rx="6"/>
<text x="50" y="314">structured output</text>
<text class="s mono m" x="50" y="330">JSON · Markdown · HTML</text>
<text class="s m" x="335" y="322">ANLS · F1</text>
</svg>
<figcaption>Every stage has its own metric, and an error in an early stage is inherited by every later one.</figcaption>
</figure>

The alternative is an **end-to-end document VLM**: one model sees the page image and emits Markdown or JSON. It removes the interfaces between models, but it spends vision tokens on the whole page, gives up explicit boxes unless it is trained to ground them, and is harder to evaluate stage by stage. The pipeline-versus-VLM choice is one of the main design axes of the field.

## Layout analysis

Layout analysis finds and labels the page's regions. The literature splits it into:

- **Geometric layout analysis** — segment text zones from non-text zones (images, rules, tables).
- **Logical layout analysis** — give those zones a role: title, caption, footnote, section header.

and by strategy:

- **Top-down** methods parse the global page first. The classic example is the recursive X-Y cut: split the page on empty horizontal and vertical bands, recurse into each rectangle, and read the leaves in order ([Document layout analysis, Wikipedia](https://en.wikipedia.org/wiki/Document_layout_analysis)). It is fast and deterministic, but assumes a mostly rectangular, unskewed layout.
- **Bottom-up** methods start from pixels or connected components, merge them into words, lines and blocks, and stop when regions are stable. They make no global assumption, but the clustering is slower and needs tuning.
- **Learned detection** treats the page as an image and each region as an object with a box and a class. This is the modern default, and it is why layout datasets are in COCO format: the same mAP machinery as COCO detection applies unchanged.

A fourth family is **multimodal document pretraining**: models such as LayoutLMv3 jointly encode words, their boxes and image patches. LayoutLMv3 uses linear patches instead of a CNN region extractor, is pretrained with unified text and image masking plus a word–patch alignment objective, and is evaluated on both text-centric tasks (forms, receipts, DocVQA) and image-centric ones such as layout analysis and image classification ([LayoutLMv3, arXiv:2204.08387](https://arxiv.org/abs/2204.08387)). DiT is the image-only counterpart: a BEiT-style self-supervised transformer pretrained on 42 million document images from IIT-CDIP, which improved document layout analysis, table detection and document classification over its supervised baselines ([DiT, arXiv:2203.02378](https://arxiv.org/abs/2203.02378)).

### Datasets

| Dataset | Size | Classes | Labels come from |
|---|---|---:|---|
| PubLayNet (2019) | 360k+ page images | 5 | XML of PubMed Central articles, automatic |
| DocBank (2020) | 500k pages | 12 | LaTeX source of arXiv, token-level, weak supervision |
| DocLayNet (2022) | 80,863 pages | 11 | humans, with double/triple annotation |
| D4LA (2023) | 11,092 images | 27 | humans, IIT-CDIP scans |
| DocStructBench (2024) | 7,310 train / 2,645 test | 10 | humans, four document sources |

PubLayNet matched XML and PDF content of PubMed Central and produced over 360 thousand annotated images ([PubLayNet, arXiv:1908.07836](https://arxiv.org/abs/1908.07836)). DocBank used LaTeX from arXiv to annotate tokens, not boxes, which makes it attractive for multimodal models ([DocBank, arXiv:2006.01038](https://arxiv.org/abs/2006.01038)).

DocLayNet is the reference point for "diverse" layout data:

- **80,863 pages**, **11 classes**, COCO format, **1,107,470 annotated objects**.
- 7,059 pages carry two annotations and 1,591 carry three, for **91,104 annotation instances** in total.
- Sources: financial reports, manuals, scientific articles, laws, patents, tenders.
- Classes: Caption, Footnote, Formula, List-item, Page-footer, Page-header, Picture, Section-header, Table, Text, Title.

The class list was chosen on four criteria the authors state: occurrence, specificity, recognisability from a single page, and coverage. They deliberately avoided classes that need the text's semantics, such as Author or Affiliation, because those are not visual layout classes.

### Metrics: IoU, AP, mAP

For one predicted box and one ground-truth box:

```
IoU = area(intersection) / area(union)
```

A prediction counts as a true positive for a class if its IoU with an unmatched ground-truth box is at least the threshold and it has the highest score. Sweep the score threshold: every prefix of the score-sorted list gives a (precision, recall) point. Average precision (AP) is the area under that precision–recall curve; mAP is AP averaged over classes and over IoU thresholds (COCO uses 0.50, 0.55, …, 0.95).

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Left: a ground-truth box and a prediction offset by 17 pixels. The overlap is 83 by 83, or 6,889 square pixels. Each box is 10,000, so the union is 20,000 minus 6,889, or 13,111, and IoU is 0.53. Right: DocLayNet test mAP at a 60-point axis start. Human agreement is 82 to 83, YOLOv5x6 is 76.8, and Mask R-CNN ResNet-50 is 72.4.">
<text class="h" x="20" y="24">IoU = overlap / union</text>
<rect class="bxo" x="30" y="50" width="100" height="100"/>
<rect class="bxa dash" x="47" y="67" width="100" height="100"/>
<rect class="bx" x="47" y="67" width="83" height="83"/>
<rect class="bxo" x="164" y="62" width="12" height="12"/>
<text class="s" x="182" y="73">truth</text>
<rect class="bxa" x="164" y="86" width="12" height="12"/>
<text class="s" x="182" y="97">pred</text>
<text class="s mono m" x="30" y="190">overlap 83 × 83 = 6,889</text>
<text class="s mono m" x="30" y="208">union 20,000 − 6,889 = 13,111</text>
<text class="s mono" x="30" y="226">IoU = 6,889 / 13,111 = 0.53</text>
<text class="h" x="270" y="44">DocLayNet test mAP</text>
<text class="s m" x="270" y="62">axis starts at 60</text>
<text class="s" x="292" y="92" text-anchor="end">human</text>
<rect class="bxo" x="300" y="80" width="135" height="14"/>
<text class="s" x="440" y="92">82–83</text>
<text class="s" x="292" y="122" text-anchor="end">YOLOv5x6</text>
<rect class="bx" x="300" y="110" width="101" height="14"/>
<text class="s" x="406" y="122">76.8</text>
<text class="s" x="292" y="152" text-anchor="end">Mask R-CNN</text>
<rect class="bx" x="300" y="140" width="74" height="14"/>
<text class="s" x="379" y="152">72.4</text>
<path class="gr" d="M300,70 V164"/>
<text class="s m" x="300" y="182">COCO mAP@0.5–0.95</text>
</svg>
<figcaption>The overlap is small relative to each box, so this pair scores 0.53. On DocLayNet, even the best 2022 baseline sits several points below human agreement.</figcaption>
</figure>

The DocLayNet baselines (test set, mAP@0.5–0.95, 1025×1025 RGB inputs, COCO-pretrained) are:

| Model | mAP |
|---|---:|
| Mask R-CNN, ResNet-50 | 72.4 |
| Mask R-CNN, ResNet-101 | 73.5 |
| Faster R-CNN, ResNet-101 | 73.4 |
| YOLOv5x6 | 76.8 |
| human agreement (pairwise, mAP) | 82–83 |

The authors' conclusion: detectors land 6–10 points below human agreement. They also show a learning curve that flattens around 80% of the data, and they compare models trained on PubLayNet, DocBank and DocLayNet, finding the DocLayNet-trained models more robust.

Since then, document-specific detectors have moved the number. **DocLayout-YOLO** (2024) pretrains on **DocSynth-300K**, a synthetic corpus built by a "Mesh-candidate BestFit" algorithm that treats document synthesis as 2-D bin packing, adds a Global-to-Local Controllable Receptive Module for multi-scale elements, and reports **79.7 mAP on DocLayNet**, 70.3 on D4LA and 78.8 on DocStructBench at **85.5 FPS** ([DocLayout-YOLO, arXiv:2410.12628](https://arxiv.org/abs/2410.12628)).

A caution when comparing layout numbers: the class sets differ (5, 10, 11, 27 classes), the splits differ, and some papers evaluate on validation while others use test. DocLayNet's own paper calls out layout leakage across splits, which is why it fixes splits by layout. A 79.7 on DocLayNet is not comparable to a 48.71 average on OmniDocBench's layout subset, where DocLayout-YOLO still leads DiT-L (26.90) and LayoutLMv3 (28.84) by a wide margin ([OmniDocBench, arXiv:2412.07626](https://arxiv.org/abs/2412.07626)).

## Table structure

Table extraction is three tasks, and they are often confused:

1. **Table detection (TD).** Where is the table on the page? Output: a box.
2. **Table structure recognition (TSR).** What is the grid? Output: rows, columns, spanning cells, usually as HTML or a cell matrix.
3. **Functional analysis (FA).** Which cells are headers, which are data, and what do they span?

The datasets:

- **PubTabNet** (2019): 568k table images with HTML representations, generated by matching PubMed Central XML and PDF ([arXiv:1911.10683](https://arxiv.org/abs/1911.10683)).
- **TableBank** (2019): 417k tables weakly supervised from Word and LaTeX documents ([arXiv:1903.01949](https://arxiv.org/abs/1903.01949)).
- **PubTables-1M** (2021): 947,642 annotated tables from PubMed Central, 52.7% complex after canonicalization, released with a DETR-based baseline for detection, TSR and FA ([arXiv:2110.00061](https://arxiv.org/abs/2110.00061)).

Models: encoder–dual-decoder (EDD) predicts structure and cell content; Table Transformer applies DETR to table objects; TableFormer (IBM) replaces LSTM decoders with transformers and adds a cell-detection decoder, raising TEDS from 91% to 98.5% on simple and from 88.7% to 95% on complex PubTabNet tables ([TableFormer, arXiv:2203.01017](https://arxiv.org/abs/2203.01017)).

### TEDS and GriTS

**TEDS** (Tree-Edit-Distance-based Similarity) parses ground truth and prediction as HTML trees and compares them with tree edit distance:

```
TEDS(Ta, Tb) = 1 − EditDist(Ta, Tb) / max(|Ta|, |Tb|)
```

Insertions and deletions cost 1. Substituting a non-cell node costs 1; substituting a cell costs 1 if its rowspan or colspan differs, otherwise it costs the normalized Levenshtein distance between the cell texts. The score is averaged over tables ([arXiv:1911.10683](https://arxiv.org/abs/1911.10683)).

**GriTS** (Grid Table Similarity) instead treats a table as the matrix it is. It generalizes 2-D longest common substructure to 2-D most similar substructure, gives a polynomial-time heuristic, and unifies cell topology, cell location and cell content recognition in one framework ([GriTS, arXiv:2203.12555](https://arxiv.org/abs/2203.12555)).

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: a two by two table with a merged header cell spanning both columns. Right: its HTML tree, table to two tr nodes, the first tr to a td with colspan 2, the second to two td nodes. Bottom: TEDS is one minus tree edit distance over the larger tree size; GriTS compares the grid matrix instead.">
<defs><marker id="n615b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A table is pixels on the left, a tree on the right</text>
<rect class="bxa" x="30" y="40" width="140" height="28"/>
<text x="100" y="59" text-anchor="middle">Header (colspan 2)</text>
<rect class="bx" x="30" y="68" width="70" height="28"/><text x="65" y="87" text-anchor="middle">A</text>
<rect class="bx" x="100" y="68" width="70" height="28"/><text x="135" y="87" text-anchor="middle">B</text>
<rect class="bx" x="280" y="36" width="80" height="28" rx="4"/><text class="s mono" x="320" y="55" text-anchor="middle">table</text>
<rect class="bx" x="200" y="90" width="80" height="28" rx="4"/><text class="s mono" x="240" y="109" text-anchor="middle">tr</text>
<rect class="bx" x="360" y="90" width="80" height="28" rx="4"/><text class="s mono" x="400" y="109" text-anchor="middle">tr</text>
<path class="ln" d="M320,64 V76 H240 V90" marker-end="url(#n615b)"/>
<path class="ln" d="M320,64 V76 H400 V90" marker-end="url(#n615b)"/>
<path class="ln" d="M240,118 V130 H225 V140" marker-end="url(#n615b)"/>
<path class="ln" d="M400,118 V130 H335 V140" marker-end="url(#n615b)"/>
<path class="ln" d="M400,118 V130 H425 V140" marker-end="url(#n615b)"/>
<rect class="bxa" x="180" y="140" width="90" height="28" rx="4"/><text class="s mono" x="225" y="159" text-anchor="middle">td colspan=2</text>
<rect class="bx" x="300" y="140" width="70" height="28" rx="4"/><text class="s mono" x="335" y="159" text-anchor="middle">td A</text>
<rect class="bx" x="390" y="140" width="70" height="28" rx="4"/><text class="s mono" x="425" y="159" text-anchor="middle">td B</text>
<text class="mono" x="30" y="200">TEDS = 1 − EditDist(Ta, Tb) / max(|Ta|, |Tb|)</text>
<text class="s m" x="30" y="224">td substitution: 1 if span differs, else text Levenshtein</text>
<text class="s m" x="30" y="244">GriTS skips the tree: it compares the grid matrix directly</text>
</svg>
<figcaption>TEDS compares the HTML trees; a wrong colspan is one edit, and a wrong cell string is a fractional edit. GriTS compares the resulting grid instead.</figcaption>
</figure>

## Reading order

Reading order is the permutation of page elements that matches how a human reads. It sounds trivial and is not: multi-column pages, forms, invoices, sidebars and tables all break the naive top-to-bottom, left-to-right sort. The LayoutReader paper says exactly that: the position heuristic is not optimal for multi-column templates, forms and invoices ([LayoutReader, arXiv:2108.11591](https://arxiv.org/abs/2108.11591)).

The classical solution is structural: run an X-Y cut, which splits the page on empty horizontal and vertical bands, recurse, and read the leaf rectangles in order. It handles simple columns and fails on irregular layouts, overlapping figures and non-rectangular regions.

The learned solution treats reading order as a sequence problem. The same paper built **ReadingBank**: 500,000 document images where the reading order comes from Microsoft Word XML metadata, aligned to bounding boxes extracted from the PDF rendering via a coloring scheme. **LayoutReader** is a seq2seq model that encodes each element's text and box and generates the index sequence in reading order.

Evaluation is usually sequence-level: normalized edit distance between the predicted and the reference order, or element-level accuracy. OmniDocBench, for example, computes reading-order normalized edit distance over text components only, excluding tables, images and ignored elements.

For the two-column page below, column-first gives 1 2 3 4 5 6 7 while the naive row-first sort gives 1 4 2 5 3 6 7.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Left: a two-column page with three blocks per column and a footer. Right: the correct column-first sequence is 1 2 3 4 5 6 7; the naive row-first sequence is 1 4 2 5 3 6 7, which jumps between columns.">
<text class="h" x="20" y="24">Two columns, two orders</text>
<rect class="bx" x="30" y="40" width="180" height="220"/>
<rect class="bxa" x="40" y="54" width="70" height="34" rx="4"/><text x="75" y="76" text-anchor="middle">1</text>
<rect class="bxa" x="40" y="96" width="70" height="34" rx="4"/><text x="75" y="118" text-anchor="middle">2</text>
<rect class="bxa" x="40" y="138" width="70" height="34" rx="4"/><text x="75" y="160" text-anchor="middle">3</text>
<rect class="bx" x="120" y="54" width="80" height="34" rx="4"/><text x="160" y="76" text-anchor="middle">4</text>
<rect class="bx" x="120" y="96" width="80" height="34" rx="4"/><text x="160" y="118" text-anchor="middle">5</text>
<rect class="bx" x="120" y="138" width="80" height="34" rx="4"/><text x="160" y="160" text-anchor="middle">6</text>
<rect class="bxo" x="40" y="196" width="160" height="30" rx="4"/><text x="120" y="216" text-anchor="middle">7 footer</text>
<text class="h" x="240" y="62">column-first</text>
<rect class="bxo" x="240" y="74" width="26" height="26" rx="3"/><text class="s" x="253" y="92" text-anchor="middle">1</text>
<rect class="bxo" x="270" y="74" width="26" height="26" rx="3"/><text class="s" x="283" y="92" text-anchor="middle">2</text>
<rect class="bxo" x="300" y="74" width="26" height="26" rx="3"/><text class="s" x="313" y="92" text-anchor="middle">3</text>
<rect class="bxo" x="330" y="74" width="26" height="26" rx="3"/><text class="s" x="343" y="92" text-anchor="middle">4</text>
<rect class="bxo" x="360" y="74" width="26" height="26" rx="3"/><text class="s" x="373" y="92" text-anchor="middle">5</text>
<rect class="bxo" x="390" y="74" width="26" height="26" rx="3"/><text class="s" x="403" y="92" text-anchor="middle">6</text>
<rect class="bxo" x="420" y="74" width="26" height="26" rx="3"/><text class="s" x="433" y="92" text-anchor="middle">7</text>
<text class="h" x="240" y="136">row-first (wrong)</text>
<rect class="bxw" x="240" y="148" width="26" height="26" rx="3"/><text class="s" x="253" y="166" text-anchor="middle">1</text>
<rect class="bxw" x="270" y="148" width="26" height="26" rx="3"/><text class="s" x="283" y="166" text-anchor="middle">4</text>
<rect class="bxw" x="300" y="148" width="26" height="26" rx="3"/><text class="s" x="313" y="166" text-anchor="middle">2</text>
<rect class="bxw" x="330" y="148" width="26" height="26" rx="3"/><text class="s" x="343" y="166" text-anchor="middle">5</text>
<rect class="bxw" x="360" y="148" width="26" height="26" rx="3"/><text class="s" x="373" y="166" text-anchor="middle">3</text>
<rect class="bxw" x="390" y="148" width="26" height="26" rx="3"/><text class="s" x="403" y="166" text-anchor="middle">6</text>
<rect class="bxw" x="420" y="148" width="26" height="26" rx="3"/><text class="s" x="433" y="166" text-anchor="middle">7</text>
<text class="s m" x="240" y="208">XY-cut: split on empty bands,</text>
<text class="s m" x="240" y="226">recurse, read the leaves in order.</text>
<text class="s m" x="240" y="252">The naive sort reads across columns,</text>
<text class="s m" x="240" y="270">so it interleaves two different texts.</text>
</svg>
<figcaption>Both sequences start at 1 and end at 7, but only the column-first one reads each text before moving to the next column.</figcaption>
</figure>

## OCR-free document VLMs

The motivating argument for removing OCR is in the Donut abstract: OCR-based document understanding pays high compute cost, is inflexible across languages and document types, and propagates OCR errors into the understanding model ([Donut, arXiv:2111.15664](https://arxiv.org/abs/2111.15664)). Donut's answer is a Swin encoder and a mBART decoder trained to emit JSON directly, plus **SynthDoG**, a synthetic document generator used to pretrain on 1.2M generated images.

The lineage since then:

| Model | Year | What it changed |
|---|---|---|
| Donut | 2021 | image → JSON, no OCR, synthetic pretraining |
| Pix2Struct | 2022 | pretrain by parsing masked web screenshots; variable-resolution input |
| Nougat | 2023 | scientific PDFs → Markdown/LaTeX; 350M params, 96 dpi, 896×672 input, 10-layer mBART decoder, 4096-token output |
| GOT-OCR2.0 | 2024 | 580M params; ~80M encoder, 1024×1024 → 256 tokens; 0.5B decoder with 8K context |
| DeepSeek-OCR | 2025 | DeepEncoder (window + global attention, 16× compressor) + 3B MoE decoder with 570M active |
| dots.ocr | 2025 | 1.7B multilingual document-parsing VLM |
| PaddleOCR-VL | 2025 | 0.9B; NaViT-style dynamic resolution + ERNIE-4.5-0.3B; 109 languages; layout and reading order first |
| olmOCR | 2025 | fine-tuned 7B Qwen2-VL on 260k pages; about $190 per million pages |

Sources: [Pix2Struct](https://arxiv.org/abs/2210.03347), [Nougat](https://arxiv.org/abs/2308.13418), [GOT-OCR2.0](https://arxiv.org/abs/2409.01704), [DeepSeek-OCR](https://arxiv.org/abs/2510.18234), [PaddleOCR-VL](https://arxiv.org/abs/2510.14528), [olmOCR](https://arxiv.org/abs/2502.18443). dots.ocr's 1.7B size comes from its project README ([github.com/rednote-hilab/dots.ocr](https://github.com/rednote-hilab/dots.ocr)).

### Why compression is the whole game

A document VLM's cost is set by how many vision tokens it spends per page. The arithmetic for an A4 page is worth doing once:

- A4 is 210 × 297 mm, at 300 dpi that is **2480 × 3508 px ≈ 8.70M pixels**.
- With 14 px patches: 8.70M / (14 × 14) ≈ **44,400 tokens**.
- Merging each 2 × 2 block (28 px per token): **≈ 11,100 tokens**.

Eleven thousand tokens per page is a lot of prefill and KV cache for a long PDF. DeepSeek-OCR's framing is that this is not a bug but a compression ratio to be chosen: it reports **97% OCR decoding precision at about 10× text-to-vision compression**, about 60% at 20×, and on OmniDocBench it beats GOT-OCR2.0 (256 vision tokens per page) with **100 vision tokens**, and MinerU2.0 (6000+ tokens per page) with **under 800** ([arXiv:2510.18234](https://arxiv.org/abs/2510.18234)). In production it generates 200k+ pages per day on a single A100-40G.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="An A4 page at 300 dots per inch is 2480 by 3508 pixels, 8.70 million pixels. At 14-pixel patches that is about 44,400 tokens; merging two by two blocks gives about 11,100 tokens. DeepSeek-OCR needs only 100 vision tokens to beat GOT-OCR2.0 at 256, and under 800 to beat MinerU2.0 at 6000 plus.">
<defs><marker id="n615c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">A page is a token-budget problem</text>
<rect class="bxa" x="80" y="40" width="320" height="40" rx="6"/>
<text x="92" y="58">A4 at 300 dpi</text>
<text class="s mono m" x="92" y="74">2480 × 3508 = 8.70M px</text>
<path class="ln" d="M240,80 V96" marker-end="url(#n615c)"/>
<rect class="bx" x="80" y="100" width="320" height="40" rx="6"/>
<text x="92" y="118">14 px patches</text>
<text class="s mono m" x="92" y="134">8.70M / 196 ≈ 44,400 tokens</text>
<path class="ln" d="M240,140 V156" marker-end="url(#n615c)"/>
<rect class="bx" x="80" y="160" width="320" height="40" rx="6"/>
<text x="92" y="178">2 × 2 merge = 28 px per token</text>
<text class="s mono m" x="92" y="194">44,400 / 4 ≈ 11,100 tokens</text>
<line class="gr" x1="40" y1="222" x2="440" y2="222"/>
<text class="s" x="40" y="246">DeepSeek-OCR on OmniDocBench:</text>
<text class="s mono m" x="40" y="266">100 tokens beats GOT-OCR2.0 (256 per page)</text>
<text class="s mono m" x="40" y="286">under 800 beats MinerU2.0 (6000+ per page)</text>
</svg>
<figcaption>Doubling the effective patch size divides the token count by four. Compression is the lever, and OCR precision is what it costs.</figcaption>
</figure>

## Evaluation

There is no single document-AI score. The field evaluates at four levels:

| Level | Metric | Where it is used |
|---|---|---|
| Region detection | mAP@0.5–0.95, per class | DocLayNet, PubLayNet, OmniDocBench layout subset |
| Text recognition | CER, WER, normalized edit distance | OCR benchmarks, OmniDocBench text subset |
| Tables | TEDS, GriTS, normalized edit distance | PubTabNet, PubTables-1M, OmniDocBench |
| End to end | ANLS, accuracy, task F1, edit distance | DocVQA, OmniDocBench, olmOCR-Bench |

**DocLayNet-style evaluation** means COCO mAP at ten IoU thresholds, per class, with the human agreement ceiling reported alongside. The ceiling is the most useful number in the table: on DocLayNet it is 82–83 mAP overall, and per class it ranges from 60–72 for Title to 93–94 for Page-footer. A model at 79.7 is close to the ceiling for some classes and far for others, so a single average hides where the errors are.

**DocVQA** evaluates question answering over document images with ANLS (average normalized Levenshtein similarity) and accuracy. It has 12,767 images and 50,000 questions; human accuracy is 94.36% ([arXiv:2007.00398](https://arxiv.org/abs/2007.00398)). ANLS is more forgiving than exact match, which matters because OCR of the same answer can differ by a character.

**OmniDocBench** is the current end-to-end reference for parsing. It has 981 PDF pages of 9 types, 19 layout category labels and 14 attribute labels. It scores pure text with normalized edit distance, tables with TEDS plus normalized edit distance (after converting to HTML), formulas with CDM, normalized edit distance and BLEU, and reading order with normalized edit distance. It deliberately ignores headers, footers, page numbers and footnotes, and figure/table captions, because models handle those inconsistently ([arXiv:2412.07626](https://arxiv.org/abs/2412.07626)).

### What makes a comparison fair

- **Same class taxonomy.** A 27-class detector and an 11-class detector are not comparable on mAP.
- **Same split and no layout leakage.** DocLayNet fixes splits by layout for this reason.
- **Same ignore rules.** OmniDocBench's ignore list changes the score.
- **Same OCR for the text layer.** Otherwise a layout comparison is secretly an OCR comparison.
- **Same tokenizer for edit distance.** Normalized edit distance depends on how text is normalized.
- **Report the human ceiling.** Without it, 79.7 or 82 looks arbitrary.

## Practical checklist

1. Decide the representation first: PDF text layer when the document is born-digital; OCR or a VLM when it is scanned.
2. Train or pick the layout model on document diversity, not only scientific papers. DocLayNet exists because PubLayNet-style training does not generalize.
3. If tables matter, do not stop at table detection. Use a TSR model and score it with TEDS or GriTS.
4. If the document is multi-column or a form, make reading order explicit; do not assume row-major sorting.
5. Choose the VLM's token budget deliberately: resolution, patch size, merging. Measure the OCR precision at the compression you pick.
6. Evaluate at the level that matters for the product, and keep a human ceiling next to every model number.

## Sources

- DocLayNet: https://arxiv.org/abs/2206.01062
- PubLayNet: https://arxiv.org/abs/1908.07836
- DocBank: https://arxiv.org/abs/2006.01038
- DocLayout-YOLO: https://arxiv.org/abs/2410.12628
- LayoutLMv3: https://arxiv.org/abs/2204.08387
- DiT: https://arxiv.org/abs/2203.02378
- PubTables-1M / Table Transformer: https://arxiv.org/abs/2110.00061
- PubTabNet / TEDS: https://arxiv.org/abs/1911.10683
- GriTS: https://arxiv.org/abs/2203.12555
- TableFormer: https://arxiv.org/abs/2203.01017
- ReadingBank / LayoutReader: https://arxiv.org/abs/2108.11591
- Donut: https://arxiv.org/abs/2111.15664
- Pix2Struct: https://arxiv.org/abs/2210.03347
- Nougat: https://arxiv.org/abs/2308.13418
- GOT-OCR2.0: https://arxiv.org/abs/2409.01704
- DeepSeek-OCR: https://arxiv.org/abs/2510.18234
- PaddleOCR-VL: https://arxiv.org/abs/2510.14528
- olmOCR: https://arxiv.org/abs/2502.18443
- OmniDocBench: https://arxiv.org/abs/2412.07626
- DocVQA: https://arxiv.org/abs/2007.00398
- FUNSD: https://guillaumejaume.github.io/FUNSD/
