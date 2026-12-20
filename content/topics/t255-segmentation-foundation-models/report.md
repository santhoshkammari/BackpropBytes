# 255 — Segmentation foundation models: SAM → SAM 2 → SAM 3

**Part:** Sequence Models & Transformers > Transformers Beyond Text
**Status:** done
**Started:** 2026-12-21
**Method:** Primary sources: the SAM, SAM 2 and SAM 3 papers, their official blogs, READMEs and dataset/model cards. Facts cross-checked where two sources overlap.

## What we are looking at

Segmentation decides which pixels belong to which thing. Classification says "bus"; detection says "bus at these coordinates"; segmentation says "these pixels are the bus". That dense, class-agnostic answer is what makes it a good foundation task for vision: almost any downstream job (matting, medical imaging, video editing, data annotation, detection) can be phrased as some kind of masking problem.

A **foundation model** here means one pretrained model that can be pointed at many tasks through an interface, instead of one model per task. The familiar vision examples are CLIP (language-supervised embeddings), DINOv2 (self-supervised features) and SAM (promptable segmentation). SAM's interface is the prompt: a point, a box, a mask or text. Its task is not "segment cats" but "return a valid mask for whatever this prompt refers to".

Before SAM there were two separate traditions:

- **Interactive segmentation** - a human clicks and refines. RITM, FocalClick and SimpleClick were strong, but the model was a tool, not a generalist.
- **Automatic (closed-set) segmentation** - Mask R-CNN or MaskFormer predict a fixed label set and need lots of in-domain annotated data.

SAM merged them: the same model works interactively (one click at a time) or automatically (a grid of prompts), trained on the largest mask corpus ever collected. "Prompt engineering replaces the task-specific head" is the one-line version of the shift.

## SAM (April 2023)

Paper: *Segment Anything* (arXiv:2304.02643), Meta AI. It introduces a task, a model and a dataset at once.

### The task: promptable segmentation

Given an image and a prompt, return a **valid** segmentation mask. "Valid" is the key word: if a point lands on a shirt, both the shirt and the person wearing it are valid answers, and the model may choose. Ambiguity becomes part of the task instead of a bug. Pre-training on this task is what gives the model its generality: downstream tasks are solved by designing the right prompt (prompt engineering), not by adding a head.

Supported prompts: foreground/background points, a bounding box, a mask, and free-form text. Text was explored with a CLIP text encoder, but the released model focuses on geometric prompts; the paper calls text-to-mask exploratory and not entirely robust.

### Architecture components

SAM has three modules (SAM §3):

1. **Image encoder** - an MAE-pretrained ViT, minimally adapted for 1024×1024 input. Patch 16 gives a 64×64 token grid, projected to 256 channels. It is the expensive part and runs once per image. ViT-B, ViT-L and ViT-H variants were trained; ViT-H is the released default (~0.6B parameters according to the Hugging Face model card).
2. **Prompt encoder** - sparse prompts (points, boxes) become positional encodings summed with learned embeddings per prompt type; text goes through CLIP; dense prompts (masks) go through convolutions and are summed element-wise with the image embedding.
3. **Mask decoder** - a modified Transformer decoder with two layers. Each layer does (1) self-attention over the tokens, (2) cross-attention from tokens to the image embedding, (3) an MLP, and (4) cross-attention from the image embedding back to the tokens: the "two-way" attention. The output tokens are three mask tokens plus an IoU token. A dynamic MLP turns the updated output token into a classifier applied to the upsampled image embedding, predicting three masks with confidence scores.

### Ambiguity and efficiency

Because one prompt can have several valid answers, SAM predicts **three masks** per prompt: typically a subpart, a part and a whole object. Training backpropagates only the minimum loss over the ground-truth masks, and an IoU head ranks the three. That is why a click on a tire can produce the tire, the wheel, or the whole bike.

Efficiency is the point of the design: once the image embedding exists, the prompt encoder and mask decoder run in about **50 ms on CPU in a web browser** (SAM §3). The heavy ViT is amortized over many prompts, which is what makes interactive annotation practical.

### The data engine and SA-1B

There was no billion-mask dataset to train on, so SAM made one in a loop: annotate with the current model, retrain, annotate faster. Three stages:

| Stage | What annotators did | Result |
|---|---|---|
| Assisted-manual | clicked points with SAM in the loop | 4.3M masks on 120K images |
| Semi-automatic | SAM pre-filled confident masks, humans labeled the rest | +5.9M, 10.2M masks on 180K images |
| Fully automatic | no human: 32×32 grid of points per image, ambiguity-aware masks filtered by IoU and stability, then NMS | 1.1B masks on 11M images |

The model was retrained six times; average annotation time per mask fell from 34 s to 14 s. The final dataset, **SA-1B**, has **11M images and 1.1B masks** (about 100 masks per image on average), from images with a shortest side of 1500 pixels (downsampled from ~3300×4950 originals). That is 400× more masks than the largest prior segmentation dataset (Open Images). 99.1% of the masks come from the fully automatic stage.

Quality was checked against professionals: on 500 sampled images (~50K masks), annotators corrected every automatic mask, and **94% of automatic/corrected pairs had IoU > 90%** (97% > 75%), comparable to the 85–91% inter-annotator agreement estimated by prior work. The model is Apache 2.0; the dataset is released for research use.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="SAM's data engine in three stages. Assisted manual annotation gave 4.3 million masks on 120 thousand images, semi-automatic reached 10.2 million masks on 180 thousand images, and the fully automatic stage produced 1.1 billion masks on 11 million images. Each stage retrains the model, which makes the next stage faster and better.">
<defs><marker id="r255a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The data engine: model and data improve together</text>
<rect class="bxa" x="20" y="50" width="135" height="70" rx="5"/>
<text class="s" x="87" y="72" text-anchor="middle">assisted-manual</text>
<text class="s mono" x="87" y="92" text-anchor="middle">4.3M masks</text>
<text class="s m" x="87" y="108" text-anchor="middle">120K images</text>
<path class="ln" d="M155,85 H172" marker-end="url(#r255a)"/>
<rect class="bxa" x="175" y="50" width="135" height="70" rx="5"/>
<text class="s" x="242" y="72" text-anchor="middle">semi-automatic</text>
<text class="s mono" x="242" y="92" text-anchor="middle">10.2M masks</text>
<text class="s m" x="242" y="108" text-anchor="middle">180K images</text>
<path class="ln" d="M310,85 H327" marker-end="url(#r255a)"/>
<rect class="bxo" x="330" y="50" width="130" height="70" rx="5"/>
<text class="s" x="395" y="72" text-anchor="middle">fully automatic</text>
<text class="s mono" x="395" y="92" text-anchor="middle">1.1B masks</text>
<text class="s m" x="395" y="108" text-anchor="middle">11M images</text>
<path class="ln dash" d="M395,120 V150 H88 V122" marker-end="url(#r255a)"/>
<text class="s m" x="240" y="168" text-anchor="middle">retrain: a better model labels faster and better</text>
<text class="s m" x="20" y="200">fully automatic stage: 32 × 32 grid of points, filter by IoU and stability, NMS</text>
<text class="s ok" x="20" y="224">SA-1B keeps only the automatic masks: 11M images, 1.1B masks</text>
</svg>
<figcaption>Each stage feeds the next model: annotation gets cheaper as the model gets better, until the last stage needs no humans at all.</figcaption>
</figure>

### Zero-shot transfer

The test is not one benchmark but a suite: **23 diverse segmentation datasets**, prompted with one point at a time. With a single point SAM beats the strongest interactive baseline (RITM) on 16 of 23 datasets, by up to ~47 IoU; with an oracle that picks the best of its three masks it wins on all 23. A human study rated its masks 7–9 out of 10, consistently above RITM. The same model, prompted differently, also does edge detection, object proposals, instance segmentation (boxes from another detector) and text-to-mask. Zero-shot here means "not trained on these datasets", not "no prompt engineering".

## Prompt mechanics

The prompt is the whole API, so it is worth being precise:

- **Sparse vs dense.** Points, boxes and text become sparse tokens; masks become dense spatial embeddings added to the image embedding.
- **Positive and negative.** A click is a point plus a label. A second click on the wrong region is how a user says "not this".
- **Multimask.** Three masks per prompt, ranked by predicted IoU; the user or a downstream filter picks.
- **Composition.** Prompts combine: box + point, several points, a mask from the previous pass. A box usually localizes; points usually disambiguate.
- **Automatic mask generation.** Run a grid of points (SAM used 32×32), keep masks with high IoU and stable logits under a probability threshold, then remove duplicates with NMS. This is how SAM becomes a class-agnostic object proposal generator.

The mental model: the image encoder produces a feature map, the prompt is a query into it, the decoder returns masks. Every use of SAM - interactive annotation, automatic labeling, a component in a bigger system - is a different query pattern, not a different model.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One point on a nested object can mean the subpart, the part or the whole. SAM returns three ranked masks, and training keeps the one that best matches the ground truth. Boxes, masks and text become prompt tokens through the same encoder.">
<defs><marker id="r255b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One point, three valid masks</text>
<rect class="bx" x="20" y="48" width="120" height="120" rx="5"/>
<rect class="bx" x="40" y="73" width="80" height="75" rx="5"/>
<rect class="bxa" x="60" y="98" width="40" height="40" rx="5"/>
<circle class="fo" cx="80" cy="118" r="4"/>
<text class="s m" x="80" y="190" text-anchor="middle">one point prompt</text>
<path class="ln" d="M140,108 H188" marker-end="url(#r255b)"/>
<rect class="bx" x="200" y="35" width="250" height="54" rx="5"/>
<rect class="bxa" x="212" y="44" width="34" height="34" rx="3"/>
<text class="s" x="262" y="60">mask 1: subpart</text>
<text class="s m" x="262" y="78">score 0.91</text>
<rect class="bx" x="200" y="100" width="250" height="54" rx="5"/>
<rect class="bx" x="212" y="109" width="34" height="34" rx="3"/>
<rect class="bxa" x="222" y="117" width="22" height="22" rx="2"/>
<text class="s" x="262" y="125">mask 2: part</text>
<text class="s m" x="262" y="143">score 0.84</text>
<rect class="bx" x="200" y="165" width="250" height="54" rx="5"/>
<rect class="bxa" x="212" y="174" width="34" height="34" rx="3"/>
<text class="s" x="262" y="190">mask 3: whole object</text>
<text class="s m" x="262" y="208">score 0.62</text>
<text class="s m" x="20" y="238">box · mask · text also become prompt tokens</text>
</svg>
<figcaption>The same point supports a subpart, a part and a whole; three masks plus IoU scores let the user or the loss resolve the ambiguity.</figcaption>
</figure>

## SAM 2 (July 2024)

Paper: *SAM 2: Segment Anything in Images and Videos* (arXiv:2408.00714), Meta FAIR. The question: what is the "segment anything" equivalent for video?

### The task: promptable visual segmentation (PVS)

Prompts can be given on **any frame** of a video, and the model must return a **masklet** - a mask for the object on every frame - then accept refinement prompts on later frames. An image is a one-frame video, so one model and one set of weights covers both. This is a bigger change than it sounds: in video the object moves, deforms, gets occluded, leaves and reappears, and the model has to decide when it is not visible at all.

### Architecture: streaming memory

SAM 2 keeps SAM's prompt encoder and mask decoder and replaces the image encoder with **Hiera**, a hierarchical MAE-pretrained ViT. Hiera produces multiscale features: stride 16 and 32 are fused by an FPN for the memory path, while stride 4 and 8 features skip the memory attention and go straight to the decoder for fine detail.

The new part is memory:

- **Memory encoder** - takes the predicted mask, downsamples it, adds it to the frame embedding and fuses them with convolutions.
- **Memory bank** - a FIFO of up to **N = 6 recent frames** plus a queue of prompted frames. It also stores **object pointers**: one lightweight vector per object, taken from the decoder's output tokens.
- **Memory attention** - L Transformer blocks: self-attention on the current frame, cross-attention to the memory bank (spatial memories + object pointers), then an MLP. Temporal position embeddings are added to recent memories, not to prompted ones.
- **Occlusion head** - an extra output predicting whether the object is visible in this frame, so the model can output "no mask" instead of hallucinating one.

Processing is streaming: frames arrive one at a time and memory carries state forward, so arbitrarily long videos fit in constant memory. Multiple objects are tracked separately but share the per-frame image embedding. On an A100, Hiera-B+ runs at **43.8 FPS** (Hiera-L: 30.2 FPS), i.e. real time.

### SA-V and training

The same data-engine idea as SAM, now for video: Phase 1 uses SAM per frame, Phase 2 combines SAM masks with SAM 2 mask propagation, Phase 3 uses SAM 2 itself, then humans verify. The loop is **8.4× faster** than per-frame SAM annotation at comparable quality.

**SA-V**: 50.9K videos, **642.6K masklets**, **35.5M masks** - 53× more masks than any prior video segmentation dataset - from 47 countries, covering whole objects and parts, with occlusions and reappearances. About 191K masklets were manually annotated and 452K were automatically generated then human-verified. Released under CC BY 4.0.

Training mixes image and video batches: roughly **15.2% SA-1B, 70% SA-V and 14.8% internal** data (plus optional open VOS datasets DAVIS/MOSE/YouTube-VOS), with 8-frame sequences during training. The image task keeps SAM's multimask ambiguity; the video task propagates the best mask.

### Results and SAM 2.1

- Image segmentation: 58.9 mIoU at 1 click on the SA-23 suite vs SAM's 58.1, while being **6× faster** - a smaller Hiera encoder and better accuracy.
- Video: better accuracy with **3× fewer interactions** than prior approaches across 17 zero-shot video datasets; strong results on DAVIS, MOSE, LVOS and YouTube-VOS in the semi-supervised setting (first-frame mask given).
- **SAM 2.1** (September 2024) is the same architecture with improved checkpoints and training, notably better on visually similar objects and occlusions. The official table lists Hiera-B+ at 80.8M params and 78.2 J&F on SA-V test.

### Known limits

Shot changes, long occlusions, crowded scenes with look-alike objects, and very thin fast-moving parts can break tracking; the cure is interactive - click a correction on another frame. Multiple objects are processed separately, so cost grows with object count. SAM 2 is a strong tracker, not a semantic model: it does not know what a "bus" is, only what the prompt points at.

## SAM 3 (November 2025)

Paper: *SAM 3: Segment Anything with Concepts* (arXiv:2511.16719), Meta Superintelligence Labs. The shift: from "segment the object I point at" to "segment every instance of the concept I name".

### The task: promptable concept segmentation (PCS)

A **concept prompt** is a short noun phrase ("yellow school bus"), an image exemplar (a box plus a positive/negative label), or both. The output is **segmentation masks and unique identities for all matching object instances** - exhaustive, not one object per prompt - in images and in video (where identities persist across frames). This is open-vocabulary instance segmentation, made interactive and promptable.

The difference from SAM 1/2 is worth stating: a visual prompt in SAM 1/2 yields *one* object; in SAM 3 an exemplar box on a dog yields *all* dogs. Negative exemplars and negative text (no matching object) are part of the interface too.

### Architecture

SAM 3 is a detector plus a tracker sharing one vision backbone (SAM 3 §3).

**Detector (images):**

- A **Perception Encoder (PE)** backbone, aligned vision-language, encodes the image and the text. The model is ~850M parameters in total: ~450M vision encoder, ~300M text encoder, ~100M detector+tracker.
- An **exemplar encoder** turns each exemplar box into a token: positional embedding + positive/negative label embedding + ROI-pooled visual features, processed by a small Transformer. Text tokens and exemplar tokens together are the **prompt tokens**.
- A **fusion encoder** cross-attends the image features to the prompt tokens.
- A **DETR-style decoder** with 200 object queries, iterative box refinement, box-region positional bias, a MaskFormer-style mask head and a semantic segmentation head.
- A **presence token** - the key idea. One global token predicts p(the concept is present in this image), separate from any query. Each query only has to localize (p(query is a match | concept present)), and its final score is its own score times the presence score. Recognition and localization are decoupled, so local proposal queries do not have to do global reasoning.

**Tracker (video):** detections initialize masklets on the first frame. On each later frame the tracker propagates masklets with a SAM 2-style memory attention/memory bank (sharing the PE encoder), the detector finds new objects for the concept, and a matching step associates propagated masklets with new detections and updates them. Extra logic handles disambiguation: track confirmation delay, removal of unconfirmed and duplicate masklets, and masklet suppression. That is why SAM 3 can keep one identity per instance instead of redetecting every frame.

### The data engine and SA-Co

The data engine has four phases: human verification, human + AI verification, scaling/domain expansion, and video annotation. AI models propose noun phrases from a media pool and an ontology, SAM 3 (or an off-the-shelf detector + SAM 2) proposes masks, and humans or fine-tuned MLLM verifiers check mask quality and exhaustivity. AI verifiers roughly double throughput; the engine annotates hard negatives too, which teach the model when *not* to fire.

Training data (the SA-Co family):

- **SA-Co/HQ**: 4M unique phrases and 52M masks.
- **SA-Co/SYN**: synthetic, 38M phrases and 1.4B masks.
- **SA-Co/EXT**: external datasets.
- **SA-Co/VIDEO**: video masklets from the video engine.

The **SA-Co benchmark** for PCS has **207K unique concepts, 120K images and 1.7K videos** - more than 50× the concepts of existing benchmarks. Its main metric is **cgF1 = 100 × pmF1 × IL_MCC**: a mask F1 on positive phrases, gated by an image-level Matthews correlation that checks whether the concept is present at all. The gate is essential: a model that segments beautifully but fires on absent concepts is not doing the task.

### Results

- **SA-Co/Gold (image, text prompt): 54.1 cgF1**, vs **72.8 for human annotators** and **24.6 for the strongest baseline (OWLv2⋆)** - about 74% of human performance, more than double the baseline. The gaps on SA-Co/Silver and Bronze are larger.
- **LVIS zero-shot mask AP 48.8** vs 38.5 for the best prior system (the paper's headline; the results table shows 48.5 in the mask column, so treat it as ~48–49).
- **Video (SA-Co/VEval, SA-V test): 30.3 cgF1 and 58.0 pHOTA** vs human 53.1 cgF1 / 70.5 pHOTA. On YT-Temporal-1B test it is 50.8 cgF1 / 69.9 pHOTA vs human 71.2 / 78.4. It beats GLEE, "LLMDet + SAM 3 tracker" and "SAM 3 detector + tracking-by-detection" baselines.
- **Speed**: 30 ms for one image with 100+ detected objects on an H200.

Release: SAM 3 code and checkpoints are under Meta's **SAM License**, with gated access on Hugging Face; the SA-Co benchmark is public. A later **SAM 3.1** (2026) adds Object Multiplex, a shared-memory way to track many objects faster.

### Limits

The paper is explicit: SAM 3 struggles with fine-grained out-of-domain concepts (aircraft types, medical terms) and niche domains (thermal imagery); it accepts simple noun phrases, not long referring expressions or multi-attribute reasoning (an MLLM wrapper handles those); video cost scales linearly with the number of tracked objects - 30 FPS needs 2 H200s for 10 objects, 4 for 28, 8 for 64; and there is no shared object-level context between tracked objects. Small in-domain fine-tuning and domain-specific synthetic data both help.

## Workflow with foundation models

How this is actually used:

1. **Annotate.** Prompt with a click, correct, accept. SAM cut per-mask annotation from minutes to seconds; SAM 2 propagates that to video; SAM 3 lets an annotator name a concept once and correct the matches.
2. **Generate proposals.** Automatic mask generation over a grid gives class-agnostic object masks, which feed clustering, captioning, or a detector's training set.
3. **Compose.** A detector (or an MLLM) supplies boxes or a phrase, and SAM turns them into pixel masks. SAM 3 bakes that composition in.
4. **Track.** First-frame mask or concept prompt, then propagate; correct only where it drifts.
5. **Fine-tune for a domain.** The zero-shot mask prior is strong; a small in-domain set adapts it (SAM 3's few-shot experiments).

The pattern across the three models is the same at each level: keep the interface general (prompt), scale the data with a model-in-the-loop engine, and let one set of weights serve interactive and automatic use.

## Limits and failure modes

- **Geometry**: fine structures, thin parts, low contrast and small objects are where masks break; SAM itself admits it can miss fine structures and hallucinate disconnected components.
- **Domain shift**: microscopy, medical, thermal and satellite imagery are far from web photos. The mask prior transfers partially; SAM 3's concept recognition transfers less than SAM's class-agnostic masking.
- **Ambiguity**: a point can mean part, object or group. Three masks plus IoU ranking mitigates it; metrics with one ground truth underestimate it.
- **Language**: SAM 3 handles short noun phrases; referring expressions, negation and reasoning need an MLLM. SAM 1 text-to-mask was exploratory.
- **Video**: identity switches under occlusion and shot changes; cost grows with object count.
- **Licensing and access**: SAM 1 weights are Apache 2.0 but SA-1B is for research use; SAM 2 is Apache 2.0 and SA-V is CC BY 4.0; SAM 3 uses a custom SAM License with gated checkpoints.

## Timeline

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="The SAM lineage. SAM in 2023: geometric prompts on images, one object, trained on SA-1B. SAM 2 in 2024 adds video memory, producing masklets, trained on SA-V. SAM 3 in 2025 adds concept prompts, returning all matching instances with IDs, trained on SA-Co.">
<defs><marker id="r255c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Three releases, each a wider prompt</text>
<rect class="bxa" x="20" y="45" width="135" height="150" rx="5"/>
<text class="l" x="87" y="72" text-anchor="middle">SAM</text>
<text class="s m" x="87" y="92" text-anchor="middle">2023</text>
<text class="s" x="87" y="120" text-anchor="middle">point · box · mask</text>
<text class="s" x="87" y="142" text-anchor="middle">one object</text>
<text class="s" x="87" y="164" text-anchor="middle">image only</text>
<text class="s mono" x="87" y="186" text-anchor="middle">SA-1B</text>
<path class="ln" d="M155,120 H172" marker-end="url(#r255c)"/>
<rect class="bxa" x="175" y="45" width="135" height="150" rx="5"/>
<text class="l" x="242" y="72" text-anchor="middle">SAM 2</text>
<text class="s m" x="242" y="92" text-anchor="middle">2024</text>
<text class="s" x="242" y="120" text-anchor="middle">+ video memory</text>
<text class="s" x="242" y="142" text-anchor="middle">masklet over time</text>
<text class="s" x="242" y="164" text-anchor="middle">images = 1 frame</text>
<text class="s mono" x="242" y="186" text-anchor="middle">SA-V</text>
<path class="ln" d="M310,120 H327" marker-end="url(#r255c)"/>
<rect class="bxo" x="330" y="45" width="130" height="150" rx="5"/>
<text class="l" x="395" y="72" text-anchor="middle">SAM 3</text>
<text class="s m" x="395" y="92" text-anchor="middle">2025</text>
<text class="s" x="395" y="120" text-anchor="middle">text · exemplar</text>
<text class="s" x="395" y="142" text-anchor="middle">all matches + ID</text>
<text class="s" x="395" y="164" text-anchor="middle">images and video</text>
<text class="s mono" x="395" y="186" text-anchor="middle">SA-Co</text>
<text class="s m" x="20" y="220">From "which object does this point mean?" to "which objects does this concept mean?"</text>
</svg>
<figcaption>The prompt widens at each step - a point, then a point in time, then a phrase - while the output stays masks for what the prompt names.</figcaption>
</figure>

- **April 2023** - SAM: images, geometric prompts, 1.1B masks.
- **July 2024** - SAM 2: video, streaming memory, SA-V. (SAM 2.1, September 2024.)
- **November 2025** - SAM 3: concepts, exhaustive instances + IDs, SA-Co. (SAM 3.1, 2026.)

The through-line: each release widens what counts as a prompt - from a point, to a point in time, to a phrase - while keeping the same output contract: masks for the thing the prompt names.

## Sources

- Kirillov et al., *Segment Anything*, arXiv:2304.02643 - https://arxiv.org/abs/2304.02643
- Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714 - https://arxiv.org/abs/2408.00714
- Carion et al., *SAM 3: Segment Anything with Concepts*, arXiv:2511.16719 - https://arxiv.org/abs/2511.16719
- Meta AI blog, *Introducing Segment Anything* - https://ai.meta.com/blog/segment-anything-foundation-model-image-segmentation/
- Meta AI blog, *Introducing SAM 2* - https://ai.meta.com/blog/segment-anything-2/
- SA-V dataset card - https://ai.meta.com/datasets/segment-anything-video/
- Official code: https://github.com/facebookresearch/segment-anything, https://github.com/facebookresearch/sam2, https://github.com/facebookresearch/sam3
- Hugging Face model cards: https://huggingface.co/facebook/sam-vit-huge, https://huggingface.co/facebook/sam3
