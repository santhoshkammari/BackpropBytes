# Capstone Project: Build a Pet Photo Organizer

> Part 07 capstone · about 30 hours · one dataset · eight milestones · one shipped service.

## The brief

Build a system that takes a folder of pet photos and answers five questions about each one:

| Question | Output | Part 07 branch it exercises |
|---|---|---|
| What is it? | breed (37 classes) + confidence | Image as Tensor → Convolution → Blocks; Backbones |
| Where is its head? | one bounding box | Object Detection |
| Which pixels are the pet? | a mask | Segmentation |
| What else looks like this? | top-k neighbours + duplicate flag | Representation Learning & Foundation Models |
| Why did it say that? | a heat map + an honest failure note | Interpretability & Robustness |

Then serve it: one command, a measured latency, and a model card that says what it cannot do.
That last step is where the project stops being a notebook.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="One pet photo enters a shared backbone. Four heads read it: breed, pet mask, head box and embedding. The embedding goes to a cosine index, the other three go to a photo record, and both feed a served API.">
<defs><marker id="cap00a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="168" y="14" width="144" height="34" rx="6"/>
<text class="s" x="240" y="36" text-anchor="middle">pet photo (H, W, 3)</text>
<rect class="bx" x="150" y="70" width="180" height="32" rx="6"/>
<text class="s" x="240" y="91" text-anchor="middle">shared backbone (CNN or ViT)</text>
<path class="la" d="M240,48 V68" marker-end="url(#cap00a)"/>
<path class="la" d="M240,102 V116 H72 V128" marker-end="url(#cap00a)"/>
<path class="la" d="M240,102 V116 H182 V128" marker-end="url(#cap00a)"/>
<path class="la" d="M240,102 V116 H292 V128" marker-end="url(#cap00a)"/>
<path class="la" d="M240,102 V116 H408 V128" marker-end="url(#cap00a)"/>
<rect class="bx" x="20" y="130" width="105" height="34" rx="5"/>
<text class="s" x="72" y="152" text-anchor="middle">breed head</text>
<rect class="bx" x="130" y="130" width="105" height="34" rx="5"/>
<text class="s" x="182" y="152" text-anchor="middle">mask head</text>
<rect class="bx" x="239" y="130" width="105" height="34" rx="5"/>
<text class="s" x="292" y="152" text-anchor="middle">box head</text>
<rect class="bxo" x="356" y="130" width="105" height="34" rx="5"/>
<text class="s" x="408" y="152" text-anchor="middle">embedding</text>
<path class="lo" d="M408,164 V188" marker-end="url(#cap00a)"/>
<rect class="bxo" x="330" y="190" width="156" height="34" rx="5"/>
<text class="s" x="408" y="212" text-anchor="middle">cosine index (kNN)</text>
<path class="ln" d="M72,164 V184 H180 V196" marker-end="url(#cap00a)"/>
<path class="ln" d="M182,164 V196" marker-end="url(#cap00a)"/>
<path class="ln" d="M292,164 V184 H220 V196" marker-end="url(#cap00a)"/>
<rect class="bx" x="40" y="198" width="260" height="50" rx="6"/>
<text class="s" x="170" y="219" text-anchor="middle">photo record</text>
<text class="s m" x="170" y="237" text-anchor="middle">breed · cutout · head box · neighbours</text>
<path class="la" d="M170,248 V268" marker-end="url(#cap00a)"/>
<path class="lo" d="M408,224 V268" marker-end="url(#cap00a)"/>
<rect class="bxa" x="120" y="270" width="240" height="34" rx="6"/>
<text class="s" x="240" y="292" text-anchor="middle">CLI / API · p50 and p95 latency</text>
</svg>
<figcaption>One image, four heads, one index, one service. Every milestone adds one arrow to this picture.</figcaption>
</figure>

## The dataset: Oxford-IIIT Pet

Use the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) from the VGG group at Oxford.
It is the rare teaching dataset with labels for all three supervision types at once: a breed class, a head
bounding box and a pixel trimap, on the same image.

- 7,349 images of 37 pet breeds: 12 cat breeds and 25 dog breeds, roughly 200 images per breed.
- Official split: 3,680 in `trainval`, 3,669 in `test`.
- Trimap values: `1` foreground (the pet), `2` background, `3` boundary / not classified.
- Head boxes are PASCAL VOC XML, one per image, in `annotations/xmls/`. They exist for the `trainval` images;
  the `test` images have no XML, so detection is trained and scored inside `trainval`.
- About 800 MB, one download. You can also load it from torchvision (`OxfordIIITPet`) or TensorFlow Datasets.

Sources: the [dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/), the
[Cats and Dogs paper (Parkhi et al., CVPR 2012)](https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf),
and the [torchvision dataset docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.OxfordIIITPet.html).

Why this dataset and not COCO: it is small enough to train on a laptop GPU in an evening, it has the three
label types you need, and it is fine-grained (37 breeds that differ by ear shape and fur pattern), so a
model that "works" at 80% still has an interesting failure mode to explain. The same pipeline transfers to
medical imaging (U-Net on masks), documents (head box → layout box) and video (frame sampling + tracking).

## What you build

A repository with:

1. `pets.py` - downloads, splits, checks, and caches the dataset. One split file, committed.
2. `train_cls.py` - breed classifier, from-scratch CNN and at least two pretrained backbones.
3. `train_seg.py` - pet segmentation, U-Net style.
4. `train_det.py` - head-box detector, evaluated with COCO-style mAP.
5. `embed.py` - embeddings for the photo index, scored with Recall@k.
6. `explain.py` - Grad-CAM, occlusion and a deletion test.
7. `export.py` - ONNX export, quantized variant, latency benchmark.
8. `serve.py` - a CLI and a tiny HTTP endpoint.
9. `report.md` - every table, every number, every conclusion, and the things that did not work.
10. `MODEL_CARD.md` - intended use, limits, measured numbers, ethical notes.

The reference solution is in
[`solution/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/capstone-computer-vision/solution).
It is one working answer, not the only one. Read it after you have tried a milestone, not before.

## Rules of the game

These four rules decide most of your grade, and they are the same rules a team lead enforces on a real project.

1. **One split file, no exceptions.** Commit `splits.json` (or a CSV). Every script reads it. If a test image
   ever appears in training, the whole project is void, not just that table.
2. **Never tune on test.** Test is read once, at the end. All model and threshold choices use the validation split.
   If you catch yourself trying a fifth learning rate because the test score moved, you are done - the score is meaningless.
3. **Every number is reproducible.** One command per table. Set the seed, log the config, save the artifact.
   A number you cannot regenerate does not go in the report.
4. **Report the baseline next to the model.** The majority class, the center crop, the 16×16 gray-pixel embedder.
   A model that beats random is not interesting; a model that beats the trivial baseline by a stated margin is.

## Milestones at a glance

| # | Milestone | You produce | Time | Pass bar |
|---|---|---|---:|---|
| M0 | Setup and honest split | `pets.py`, `splits.json`, count report | 3 h | counts match, no file in two splits |
| M1 | A baseline you can beat | majority, linear probe, small CNN | 2 h | 3-row table with top-1 and macro-F1 |
| M2 | Transfer and augmentation | 4 backbones × 4 augmentation recipes | 5 h | best model beats best scratch CNN |
| M3 | Segmentation | U-Net, CE vs CE+Dice, 128 vs 256 | 5 h | 3-class mIoU + per-class IoU |
| M4 | Head detection | detector, mAP@0.5 and AP@[.5:.95] | 5 h | mAP@0.5 clearly over a whole-image box |
| M5 | The index | 3 embedders + a trivial baseline, Recall@k | 3 h | best embedder beats the trivial baseline |
| M6 | Explain and break it | Grad-CAM, deletion AUC, corruption table | 3 h | one finding that changed your mind |
| M7 | Ship it | ONNX, INT8, benchmark, API, model card | 3 h | p95 latency on CPU and INT8 accuracy delta |

That is 29 hours at the middle estimate. Cut scope by doing the stretch goals last, never by skipping the baseline.

## How this guide is organised

- **01 - Dataset and setup**: what is in the data, how to split it without fooling yourself, and every metric defined before you need it.
- **02 - Milestones**: M0 to M7 in order, each with steps, a done check and the mistakes that cost the most time.
- **03 - Rubric**: the 100-point score, the hard fails, and the self-review you do before handing anything in.
- **04 - Reference solution**: the folder map, the key code, expected ranges, and how to run it.

Read the part's long reads when a milestone sends you back: [CNN building blocks](../notes/cnn-building-blocks.html),
[architecture evolution](../notes/architecture-evolution.html), [transfer learning](../notes/transfer-learning.html),
[image augmentation](../notes/image-augmentation.html), [detection and segmentation](../notes/detection-segmentation.html),
[modern vision](../notes/modern-vision.html), [interpretability](../notes/interpretability-visualization.html).

## If you only have one weekend

Do M0, M1, M2 and M7 with the classifier only. Skip detection and segmentation, but keep the split
discipline, the baseline table, the Grad-CAM, and the latency benchmark. A small project done honestly
scores better than a large one with a leaked test set.
