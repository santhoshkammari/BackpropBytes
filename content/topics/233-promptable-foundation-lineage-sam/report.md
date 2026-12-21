# 233 — Promptable foundation lineage: SAM

**Part:** 07 Computer Vision > Segmentation > Promptable foundation lineage: SAM
**Status:** done
**Started:** 2026-12-21
**Method:** Read the SAM, SAM 2 and SAM 3 papers plus the official repositories → source notes → report

## Why this line exists

Classic segmentation models answer one fixed question: this image → a semantic map, or this image → every instance. SAM (Segment Anything, 2023) changed the interface instead: the model takes a *prompt* and returns a *valid mask* for it. A point, a box, a rough mask or a text phrase all become the same kind of request, and the answer is a mask even when the prompt is ambiguous (Kirillov et al., "Segment Anything", https://arxiv.org/abs/2304.02643, §2).

That sounds small, but it makes segmentation a foundation-model task. One pretrained model can serve as the mask engine inside a detector, an annotation tool, a medical pipeline or a video tracker, and each new use is a prompt-engineering question rather than a new head. The lineage in this topic is the three-step widening of that interface:

| Model | Interface | Extra machinery |
|---|---|---|
| SAM (2023) | points, boxes, masks, text on **one image** | image encoder + prompt encoder + mask decoder |
| SAM 2 (2024) | the same prompts on **any frame of a video** | memory attention, memory encoder, memory bank, occlusion head |
| SAM 3 (2025) | **concepts**: a noun phrase or image exemplars | detector + presence token + tracker |
| SAM 3.1 (2026) | many tracked objects at once | Object Multiplex (shared-memory batching) |

## SAM: the promptable segmentation task

The task is defined purely by its contract: for any prompt, return a segmentation mask that is *valid*. "Valid" is deliberately weak. A point on a shirt may mean the shirt, the person or the pocket; the model may return any reasonable one of those. This is the same move as a language model answering an ambiguous question with one coherent answer (SAM paper, §2).

This contract gives a natural training loop: sample a mask from the dataset, turn it into a simulated prompt, ask the model to reproduce the mask, and repeat with the model's own output as the next prompt. It also gives a natural zero-shot evaluation: feed one point from a held-out mask and measure IoU against the true mask.

## SAM architecture

SAM has three parts, and the split is the whole design (SAM paper, §4.1, Figure 4):

### Image encoder

A ViT-H/16, MAE-pretrained and minimally adapted to high resolution: 14×14 windowed attention with four equally spaced global attention blocks. Input is 1024×1024 (resized and padded to a square), so the output is a 64×64 embedding. A 1×1 convolution projects it to 256 channels, then a 3×3 convolution keeps 256 channels. The encoder runs once per image, not once per prompt.

### Prompt encoder

Sparse prompts (points, boxes, text) become tokens; dense prompts (masks) become a spatial map.

- Points and boxes are encoded with positional encodings, summed with a learned embedding for the prompt type. A point gets one of two learned embeddings, foreground or background; a box is its top-left and bottom-right corners.
- Text is embedded with an off-the-shelf CLIP text encoder.
- A mask prompt goes through convolutions and is summed element-wise with the image embedding.

### Mask decoder

A small Transformer decoder: prompt tokens attend to themselves, then cross-attend to the image embedding, and the image embedding cross-attends back to the prompt tokens (two-way attention). Two blocks are enough. After them the image embedding is upsampled 4× (two 2×2 transposed convolutions, stride 2), and an MLP maps each output token to a dynamic linear classifier that produces the mask foreground probabilities. All attention uses 8 heads; in the 64×64 cross-attention the channel width is reduced by 2× to 128 for speed (SAM paper, §4.1 and Appendix A).

Because the heavy encoder is amortized, the prompt encoder plus decoder run in about 50 ms in a web browser on CPU (SAM paper, §4.1 "Efficiency").

### Ambiguity: three masks and an IoU score

Rather than average over possible answers, SAM emits three masks per prompt, using three output tokens. Three is enough for the common nesting of whole object, part, subpart. A small head predicts an IoU (confidence) for each mask, and the caller picks one. During training the loss is computed for all three masks but gradients flow only from the lowest-loss mask, so the model never has to average conflicting targets (SAM paper, §4.1 and Appendix A, "Making the model ambiguity-aware").

### Losses and training

Mask loss is a linear combination of focal loss and Dice loss in a 20:1 ratio. The IoU head is trained with MSE between predicted IoU and the actual IoU of that mask, added with weight 1.0. Training simulates an interactive user: for each mask, prompts are sampled in 11 rounds, and earlier predictions are fed back as mask prompts (SAM paper, §4.1 "Losses and training", Appendix A).

### Data engine and SA-1B

Masks do not exist at web scale, so the team built the data *and* the model together in three stages (SAM paper, §4):

1. **Assisted-manual** — annotators click on objects, SAM proposes masks, annotators correct.
2. **Semi-automatic** — annotators place confident masks; less confident ones get more clicks.
3. **Fully automatic** — a 32×32 grid of points per image, each point prompted, masks filtered by predicted IoU, NMS and stability (a mask is stable if thresholding at 0.5 ± δ gives nearly the same mask).

The result is SA-1B: 11M licensed, privacy-respecting images and 1.1B masks. The model was retrained six times as the data grew (the encoder was scaled from ViT-B to ViT-H), and average annotation time per mask fell from 34 s to 14 s (SAM paper, §4).

## SAM 2: from images to video

SAM 2 reframes the task again: *promptable visual segmentation* (PVS) means a prompt can arrive on any frame, not just the first, and the output is a masklet across the video (Ravi et al., "SAM 2: Segment Anything in Images and Videos", https://arxiv.org/abs/2408.00714, §3). An image is just a one-frame video.

### Architecture: a streaming loop

SAM 2 keeps SAM's prompt encoder and decoder but swaps the image encoder and inserts memory between frames (SAM 2 paper, §4):

- **Image encoder** — a MAE-pretrained Hiera encoder. Hiera is hierarchical, so the decoder can use multiscale features; it is also smaller than ViT-H for better speed.
- **Memory attention** — L Transformer blocks. Each block does self-attention on the current frame features, then cross-attention to memories and object pointers from the memory bank, then an MLP. The SAM 2.1 Hiera-L config uses `num_layers: 4` (https://github.com/facebookresearch/sam2/blob/main/sam2/configs/sam2.1/sam2.1_hiera_l.yaml).
- **Memory encoder** — downsamples the predicted mask with a convolutional module, sums it with the unconditioned frame embedding, and stores 64-dimensional memory features (the object pointer is 256-dimensional and split into 4 tokens of 64).
- **Memory bank** — a FIFO of up to N recent frames plus M prompted frames. Temporal position embeddings are added only to the recent frames, because prompted frames are sparse and would not generalize. The released Hiera-L config sets `num_maskmem: 7`, and "object pointers" (vectors from the mask decoder's output tokens) carry high-level object identity alongside the spatial memories.
- **Mask decoder** — the SAM two-way decoder, with skip connections from the hierarchical encoder that bypass memory attention, plus a new occlusion/presence head that predicts whether the object is visible in the frame.

When the memory is empty, SAM 2 behaves like SAM on a single image.

### Training

Training simulates interactive video use on 8-frame sequences (SAM 2 paper, Appendix C.2):

- Up to 2 frames (including the first) get corrective clicks.
- The first prompt is a ground-truth mask with 50% probability, a positive click 25%, or a box 25%.
- At most 3 masklets per sequence; 50% of sequences are reversed in time so propagation works in both directions.
- Up to 64 masks per image frame (3 per video frame).
- Losses: focal (weight 20) + Dice (1) on masks, ℓ1 on IoU (1), cross-entropy on occlusion (1).
- 7 correction clicks, versus 8 in SAM.

### SA-V and results

The SA-V dataset has 50.9K videos, 642.6K masklets and 35.5M masks, 53× more masks than the largest prior VOS dataset (15× without automatic masks) (SAM 2 paper, §5.2). On SAM's 23-dataset image suite, SAM 2 gets 58.9 mIoU with one click versus SAM's 58.1, while running 6× faster (SAM 2 paper, §7.2). The SAM 2.1 checkpoints are 38.9M, 46M, 80.8M and 224.4M parameters, running at 91.2, 84.8, 64.1 and 39.5 FPS on an A100 (https://github.com/facebookresearch/sam2).

## SAM 3: from prompts to concepts

SAM 3 generalizes the prompt from "this object" to "this concept": *promptable concept segmentation* (PCS). The prompt is a noun phrase, image exemplars (positive/negative boxes), or both, and the output is the set of all matching instances, each with a mask and a unique identity, in images or videos (Carion et al., "SAM 3: Segment Anything with Concepts", https://arxiv.org/abs/2511.16719, §2).

### Architecture

A detector and a tracker share one backbone (SAM 3 paper, §3; https://github.com/facebookresearch/sam3):

- **Backbone** — an aligned Perception Encoder (PE) vision-language backbone.
- **Detector** — text and geometry/exemplar tokens become prompt tokens. A fusion encoder (6 Transformer blocks with self-attention and cross-attention to the prompt tokens) conditions the image features. A DETR-style decoder (6 blocks) then refines learned object queries into boxes and scores.
- **Presence token** — one learned token predicts whether the noun phrase is present in the image at all. Each proposal only has to localize; recognition is handled by this token. This decouples "is it here?" from "where is it?", which helps with hard negatives like "a player in white" versus "a player in red" (SAM 3 paper, §3, "Presence Token").
- **Tracker** — the SAM 2 encoder-decoder architecture propagates masks through video, matches new detections to existing tracks, and supports interactive refinement.

The released model has 848M parameters (https://github.com/facebookresearch/sam3). Speed: 30 ms per image with 100+ detected objects on an H200; in video, near real time for about 5 concurrent objects, parallelized to 10 objects on 2 H200s, 28 on 4 and 64 on 8 (SAM 3 paper, §1).

### Data and benchmark

The data engine produces 4M unique phrases with 52M high-quality masks, plus a synthetic set of 38M phrases and 1.4B masks (SAM 3 paper, §1). The SA-Co benchmark has 207K unique concepts, 120K images and 1.7K videos, over 50× more concepts than prior benchmarks (SAM 3 paper, §1 and §5). Training the released model used 172k A100 GPU hours and 86k H200 GPU hours (SAM 3 paper, Appendix cost statement).

Results: zero-shot LVIS mask AP 48.8 versus 38.5 for the prior best; on SA-Co, 75–80% of human performance (README) and over 80% of human pHOTA on SA-Co/VEval (paper).

## SAM 3.1: Object Multiplex

SAM 3 tracks objects one at a time, so video cost grows linearly with the object count. SAM 3.1 (March 27, 2026) adds **Object Multiplex**: objects are grouped into fixed-capacity buckets and tracked jointly, sharing memory and computation. The official release notes report ~7× speedup at 128 objects on a single H100 compared with the November 2025 SAM 3 release, mixed SA-Co/VEval results with +2.1 cgF1 on YT-Temporal-1B, and VOS gains on 6 of 7 benchmarks including +2.0 on MOSEv2 (https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md). New checkpoints are hosted at https://huggingface.co/facebook/sam3.1.

## Fine-tuning

- **SAM 2** ships full training and fine-tuning code (`training/README.md`): image, video or mixed datasets through Hydra configs, with a MOSE fine-tuning example on 8 A100 80GB GPUs and an expected MOSE J&F of 79.4 after fine-tuning Hiera-B+.
- **SAM 3** ships `README_TRAIN.md` with Hydra configs for Roboflow100-VL and ODinW13, single/multi-GPU and SLURM.
- **MedSAM** is the canonical domain fine-tune (Ma et al., "Segment Anything in Medical Images", https://arxiv.org/abs/2304.12306, Nature Communications 15:654). It fine-tuned SAM's ViT-B on 1,570,263 medical image-mask pairs across 10 imaging modalities and 30+ cancer types. The prompt encoder was frozen; the image encoder (89.7M parameters) and mask decoder (4.06M) were trained with BCE + Dice, AdamW, learning rate 1e-4, weight decay 0.01, batch 160, on 20 A100 80GB GPUs for 150 epochs. Box prompts were perturbed by 0–20 px. It was evaluated on 86 internal and 60 external tasks, and cut expert annotation time by ~82%.
- In Hugging Face `transformers`, the SAM doc still says fine-tuning is not supported and points to a community notebook (https://huggingface.co/docs/transformers/en/model_doc/sam); the official Meta repositories are the supported path.

## Practical notes

- **Prompt order matters.** Points are cheap and iterative; boxes are the strongest single prompt for an unknown object; a mask prompt is best for refinement. Keep the image embedding and re-run only the decoder for each new prompt.
- **Pick the size.** SAM 2.1 ranges from 38.9M (tiny, 91 FPS) to 224.4M (large, 39.5 FPS) parameters; for video the memory bank and the number of objects dominate cost, not the encoder alone.
- **Video memory is a budget.** The bank holds a fixed number of frames; long occlusions are handled by the object pointers and the occlusion score, not by remembering everything.
- **Text is a different model.** SAM's original text prompt was an initial capability; open-vocabulary "segment this phrase" is what SAM 3 is built for.
- **Metrics.** Image masks: mIoU. Video: J&F (region similarity + boundary accuracy). Concepts: cgF1 (classification-gated F1, combining mask F1 with an image-level presence score).

## Sources

- SAM paper: https://arxiv.org/abs/2304.02643 (HTML: https://arxiv.org/html/2304.02643v1)
- SAM code: https://github.com/facebookresearch/segment-anything
- SAM 2 paper: https://arxiv.org/abs/2408.00714 (HTML: https://arxiv.org/html/2408.00714v1)
- SAM 2 code, checkpoints, config: https://github.com/facebookresearch/sam2
- SAM 2 training README: https://github.com/facebookresearch/sam2/blob/main/training/README.md
- SAM 3 paper: https://arxiv.org/abs/2511.16719 (HTML: https://arxiv.org/html/2511.16719v1)
- SAM 3 code: https://github.com/facebookresearch/sam3
- SAM 3.1 release notes: https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md
- MedSAM paper: https://arxiv.org/abs/2304.12306
- Hugging Face SAM docs: https://huggingface.co/docs/transformers/en/model_doc/sam
- Hugging Face SAM 2 docs: https://huggingface.co/docs/transformers/en/model_doc/sam2
