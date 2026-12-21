# 273 — Transformer lineage: DETR

**Part:** 07 Computer Vision > Object Detection
**Status:** done
**Method:** primary papers (DETR, Deformable DETR, RT-DETR, D-FINE, DEIM, RF-DETR) -> cross-checks against official repos and independent write-ups -> notes -> report

## Why this lineage exists

A detector's output is a *set*: zero objects on an empty street, fifty on a market. A classifier's output is a fixed vector. Every detector before DETR bridged that gap with a surrogate: dense anchors or proposals, a hand-written rule that assigns targets to them, and non-maximum suppression (NMS) to delete the duplicates that slip through.

DETR (Carion et al., ECCV 2020, arXiv:2005.12872) asked the obvious question: why not predict the set directly? Give the model a fixed number of prediction slots, match each ground-truth object to exactly one slot during training, and train every other slot to say "no object". A one-to-one matching makes duplicate predictions expensive by construction, so NMS has nothing left to do. That single move is the whole lineage's foundation, and every later model in this note is an answer to one of the costs it introduced.

<figure class="dg">
<svg viewBox="0 0 480 400" role="img" aria-label="DETR forward pass with tensor shapes. An image of 3 by 800 by 1333 goes through ResNet-50 at stride 32 to 2048 by 25 by 42, a 1 by 1 convolution to 256 by 25 by 42, flattened to 1050 tokens. Six encoder layers run self-attention, then six decoder layers let 100 queries cross-attend. Heads output 100 class vectors over 91 classes and 100 boxes of 4 numbers.">
<defs><marker id="r273a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="50" y="20" width="380" height="40" rx="5"/>
<text class="s" x="240" y="45" text-anchor="middle">image 3 x 800 x 1333</text>
<path class="ln" d="M240,60 V78" marker-end="url(#r273a)"/>
<rect class="bx" x="50" y="82" width="380" height="40" rx="5"/>
<text class="s" x="240" y="107" text-anchor="middle">ResNet-50, stride 32 -> 2048 x 25 x 42</text>
<path class="ln" d="M240,122 V140" marker-end="url(#r273a)"/>
<rect class="bx" x="50" y="144" width="380" height="40" rx="5"/>
<text class="s" x="240" y="169" text-anchor="middle">1x1 conv -> 256 x 25 x 42, flatten -> 1050 tokens</text>
<path class="ln" d="M240,184 V202" marker-end="url(#r273a)"/>
<rect class="bxa" x="50" y="206" width="380" height="40" rx="5"/>
<text class="s" x="240" y="231" text-anchor="middle">encoder x6: self-attention over 1050 tokens</text>
<path class="ln" d="M240,246 V264" marker-end="url(#r273a)"/>
<rect class="bxa" x="50" y="268" width="380" height="40" rx="5"/>
<text class="s" x="240" y="293" text-anchor="middle">decoder x6: 100 queries cross-attend</text>
<path class="ln" d="M240,308 V326" marker-end="url(#r273a)"/>
<rect class="bxo" x="50" y="330" width="380" height="46" rx="5"/>
<text class="s" x="240" y="350" text-anchor="middle">heads: 100 x 91 classes (incl. no object)</text>
<text class="s" x="240" y="366" text-anchor="middle">+ 100 x 4 box numbers</text>
</svg>
<figcaption>One image in, a fixed set of 100 (class, box) pairs out, all in one pass. The backbone, encoder and decoder are the only moving parts.</figcaption>
</figure>

## DETR (2020) — set prediction with Hungarian matching

**Shape.** A ResNet-50 backbone at stride 32, a 1x1 convolution to 256 channels, a flatten to a token sequence, six encoder layers of self-attention, six decoder layers, eight heads, FFN width 2048, and N = 100 object queries (confirmed in the official `main.py` defaults and the paper's appendix). The decoder queries are learned embeddings: slots that learn to ask about different objects. Each slot ends in a shared FFN that predicts a class (including the special "no object" class) and a normalized center, width and height.

**The matching.** For an image with M objects, pad the ground truth to N entries with "no object". Then search the permutation that minimizes

```text
cost(i, j) = -p_j(c_i) + 5 * L1(b_i, b_j) + 2 * (1 - GIoU(b_i, b_j))   for real objects
cost(i, j) = 0                                                        for padding
```

The Hungarian algorithm solves this assignment in polynomial time. It is a *matching* cost, not the loss: it runs without gradients, and it only decides which slot is responsible for which object.

**The loss.** Once the pairs are frozen, train with the Hungarian loss: cross-entropy on the class (including the "no object" class for every unmatched slot) plus the same L1 and GIoU box terms, but only on matched pairs. Auxiliary losses are applied after every decoder layer, sharing the prediction heads. The paper's ablation shows GIoU alone loses 0.7 AP versus the combination, and L1 alone loses 4.8 AP.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="Two stages of DETR training. Left, the matching stage runs without gradients: cost is class probability plus 5 times L1 plus 2 times 1 minus GIoU, solved by the Hungarian algorithm to get permutation sigma hat. Right, the loss stage runs with gradients: cross entropy plus the same box terms, applied only to matched pairs.">
<defs><marker id="r273b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">1. match: who is responsible?</text>
<rect class="bx" x="20" y="38" width="190" height="110" rx="5"/>
<text class="s" x="32" y="62">no gradient</text>
<text class="s" x="32" y="82">- p(class)</text>
<text class="s" x="32" y="100">+ 5 * L1(box)</text>
<text class="s" x="32" y="118">+ 2 * (1 - GIoU)</text>
<text class="s" x="32" y="138">Hungarian -> sigma hat</text>
<text class="h" x="260" y="24">2. train: fit the pairs</text>
<rect class="bxo" x="260" y="38" width="200" height="110" rx="5"/>
<text class="s" x="272" y="62">gradient flows</text>
<text class="s" x="272" y="82">cross-entropy(class)</text>
<text class="s" x="272" y="100">+ 5 * L1(box)</text>
<text class="s" x="272" y="118">+ 2 * (1 - GIoU)</text>
<text class="s" x="272" y="138">matched pairs only</text>
<path class="la" d="M210,93 H252" marker-end="url(#r273b)"/>
<text class="s ac" x="231" y="84" text-anchor="middle">sigma hat</text>
<text class="s m" x="20" y="176">Every unmatched slot is trained to predict the "no object" class.</text>
<text class="s m" x="20" y="196">Duplicates are penalized by the matching, so no NMS is needed.</text>
</svg>
<figcaption>Matching chooses the pairs without gradients; the loss then trains exactly those pairs. This split is what makes the set loss trainable.</figcaption>
</figure>

**What it bought.** With ResNet-50, DETR reached 42.0 AP on COCO at 500 epochs, tying a heavily tuned Faster R-CNN-FPN baseline (42.0 AP) with the same parameter count, 86 vs 180 GFLOPs, and 28 vs 26 FPS. It won big: 61.1 AP_L versus 53.4. It also generalized: a mask head on the same decoder gave 43.4 PQ for panoptic segmentation, above a retrained PanopticFPN.

**What it cost.** Three problems, all documented in the paper and its follow-ups:

1. **Slow convergence.** DETR needed 500 epochs to match Faster R-CNN's 42.0 AP, while the tuned baseline needed 109. In GPU hours that is 2,000 versus 380 (Table 1 of Deformable DETR). The paper itself only notes that going 300 -> 500 epochs added 1.5 AP.
2. **Small objects.** AP_S was 20.5 versus 26.6 for Faster R-CNN-FPN. DETR sees only a stride-32 feature map, and encoder self-attention is quadratic in the number of pixels, so a higher-resolution map was unaffordable.
3. **Fixed capacity.** N = 100 slots is a hyperparameter; it must exceed the maximum object count, and every extra slot costs compute.

A subtlety worth keeping: one-to-one matching *discourages* duplicates, but it does not mathematically forbid them at inference. DETR's reported NMS-free quality comes from the learned behavior, which is why later papers kept testing it.

## Deformable DETR (2021) — sparse multi-scale attention

Deformable DETR (Zhu et al., ICLR 2021 Oral, arXiv:2010.04159) diagnosed the slow convergence as a property of dense attention: at initialization a query's attention is nearly uniform over all pixels, so hundreds of epochs are spent learning to focus. Its fix is to never look at all pixels.

**Deformable attention.** For a query with content feature `z_q` and reference point `p_q`, each head predicts K sampling offsets and K attention weights, reads the features at `p_q + offset` with bilinear interpolation, and returns their weighted sum. With M heads and K points, a query touches M*K locations instead of H*W. The cost is O(N_q * K * C^2): linear in the number of pixels for the encoder, and independent of image size for the decoder's cross-attention.

**Multi-scale.** The same idea runs over L feature levels. Each head samples K points *per level*, and the softmax normalizes over all L*K weights together, so one attention operation mixes fine and coarse features. That replaces the FPN: the paper shows adding an FPN on top gives no gain (43.8 AP either way; BiFPN gives 43.9). The default is L = 4 levels (C3 to C5 plus a stride-2 C6), 8 heads, K = 4, 256 channels.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A feature map grid with one query point. Instead of attending to all grid cells, the query predicts four sampling offsets and four weights, reads those four locations by bilinear interpolation, and sums them. The cost depends on the number of points, not the number of pixels.">
<defs><marker id="r273c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">one query, K = 4 sampled points</text>
<rect class="bx" x="60" y="40" width="48" height="40"/><rect class="bx" x="108" y="40" width="48" height="40"/><rect class="bx" x="156" y="40" width="48" height="40"/><rect class="bx" x="204" y="40" width="48" height="40"/><rect class="bx" x="252" y="40" width="48" height="40"/><rect class="bx" x="300" y="40" width="48" height="40"/>
<rect class="bx" x="60" y="80" width="48" height="40"/><rect class="bx" x="108" y="80" width="48" height="40"/><rect class="bxa" x="156" y="80" width="48" height="40"/><rect class="bx" x="204" y="80" width="48" height="40"/><rect class="bx" x="252" y="80" width="48" height="40"/><rect class="bx" x="300" y="80" width="48" height="40"/>
<rect class="bx" x="60" y="120" width="48" height="40"/><rect class="bx" x="108" y="120" width="48" height="40"/><rect class="bx" x="156" y="120" width="48" height="40"/><rect class="bxa" x="204" y="120" width="48" height="40"/><rect class="bx" x="252" y="120" width="48" height="40"/><rect class="bx" x="300" y="120" width="48" height="40"/>
<rect class="bx" x="60" y="160" width="48" height="40"/><rect class="bxa" x="108" y="160" width="48" height="40"/><rect class="bx" x="156" y="160" width="48" height="40"/><rect class="bx" x="204" y="160" width="48" height="40"/><rect class="bx" x="252" y="160" width="48" height="40"/><rect class="bx" x="300" y="160" width="48" height="40"/>
<rect class="bx" x="60" y="200" width="48" height="40"/><rect class="bx" x="108" y="200" width="48" height="40"/><rect class="bx" x="156" y="200" width="48" height="40"/><rect class="bx" x="204" y="200" width="48" height="40"/><rect class="bxa" x="252" y="200" width="48" height="40"/><rect class="bx" x="300" y="200" width="48" height="40"/>
<circle class="fa" cx="204" cy="120" r="6"/>
<path class="la" d="M204,120 L180,100" marker-end="url(#r273c)"/>
<path class="la" d="M204,120 L228,140" marker-end="url(#r273c)"/>
<path class="la" d="M204,120 L132,180" marker-end="url(#r273c)"/>
<path class="la" d="M204,120 L276,220" marker-end="url(#r273c)"/>
<text class="s m" x="20" y="262">Each head predicts its own offsets and weights; softmax is over L x K points.</text>
<text class="s m" x="20" y="276">Cost grows with K, not with the number of pixels.</text>
</svg>
<figcaption>The query (filled dot) reads only four learned locations, not the whole grid. Across four levels and eight heads that is 128 reads, versus every pixel for dense attention.</figcaption>
</figure>

**What it bought.** 43.8 AP after 50 epochs versus DETR's 42.0 after 500: ten times fewer epochs, 325 versus 2,000 GPU hours. AP_S rose from 20.5 to 26.4. Two variants on top went further: iterative box refinement reached 45.4 AP and a two-stage version 46.2 AP, both at 50 epochs.

**What it cost.** It is not cheaper at inference: 173 GFLOPs and 19 FPS versus DETR's 86 GFLOPs and 28 FPS, though it is 1.6x faster than the high-resolution DETR-DC5. The ten-times claim is about epochs, not wall-clock or FLOPs. Its multi-scale sparse attention became the default backbone of nearly every later DETR.

## The training-recipe years (the bridge to RT-DETR)

Between Deformable DETR and RT-DETR, most gains came from better *training*, not a new detector:

- **DAB-DETR** (2022) made each query an explicit 4D anchor box, giving the decoder a spatial prior it can refine layer by layer.
- **DN-DETR** (CVPR 2022) added denoising: feed noisy ground-truth boxes through the decoder and ask it to reconstruct them, with a matching-free known assignment. This stabilizes early bipartite matching, which otherwise flips pairs from epoch to epoch.
- **DINO** (ICLR 2023, arXiv:2203.03605) added contrastive denoising (positive and harder negative noised copies), mixed query selection (encoder-derived anchors, learned content), and "look forward twice". With ResNet-50 it reached 49.4 AP in 12 epochs; with Swin-L and Objects365 pretraining, 63.3 AP on COCO test-dev.

RT-DETR's decoder follows this DINO recipe, and D-FINE is built on RT-DETR. So the lineage is not just architectures: it is architecture plus a matching curriculum.

## RT-DETR (2023) — making DETR real-time

RT-DETR (Zhao et al., CVPR 2024, arXiv:2304.08069) starts from a measurement, not an idea: NMS costs time and it is excluded from most YOLO speed reports. On a T4 with TensorRT FP16, the EfficientNMS kernel alone took 1.06 to 2.46 ms on YOLOv8, depending on confidence and IoU thresholds, and the thresholds that maximize AP are also the slowest. An end-to-end detector has no such hidden tax.

Its first target was the encoder, which in Deformable DETR consumes 49% of GFLOPs but contributes only 11% of AP. The **efficient hybrid encoder** splits the job:

- **AIFI** (attention-based intra-scale feature interaction) runs one self-attention layer on S5 only, the deepest and most semantic level. Doing it only there was 35% faster than doing it on all levels and 0.4 AP better.
- **CCFF** (CNN-based cross-scale fusion) fuses the levels with convolutional fusion blocks (RepConv), like a PANet. Convolutions are cheap where cross-scale mixing is the goal.

The second target was query initialization. Previous query selection ranked encoder features by classification score only, but a good query must be both classifiable and localizable. **Uncertainty-minimal query selection** defines uncertainty as the gap between the predicted classification and localization distributions and adds it to the loss, so the top-300 selected features are jointly good at both. Ablation: +0.8 AP (48.7 vs 47.9), with the share of features scoring above 0.5 on both axes rising from 0.30% to 0.67%.

A third, practical trick: since auxiliary heads train every decoder layer, layers can be dropped at inference without retraining. Going from 6 to 5 layers loses 0.1 AP and saves 0.5 ms.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="RT-DETR hybrid encoder. Backbone levels S3, S4 and S5 enter. S5 alone goes through AIFI self-attention. CCFF then fuses all three levels with convolutional blocks. The fused features feed uncertainty-minimal query selection of 300 queries, then the decoder, which outputs boxes without NMS.">
<defs><marker id="r273d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="20" width="110" height="34" rx="5"/><text class="s" x="75" y="42" text-anchor="middle">S3  (stride 8)</text>
<rect class="bx" x="150" y="20" width="110" height="34" rx="5"/><text class="s" x="205" y="42" text-anchor="middle">S4  (stride 16)</text>
<rect class="bx" x="280" y="20" width="110" height="34" rx="5"/><text class="s" x="335" y="42" text-anchor="middle">S5  (stride 32)</text>
<path class="ln" d="M335,54 V70" marker-end="url(#r273d)"/>
<rect class="bxa" x="270" y="74" width="130" height="38" rx="5"/>
<text class="s" x="335" y="98" text-anchor="middle">AIFI: self-attention</text>
<path class="ln" d="M335,112 V128 H240" marker-end="url(#r273d)"/>
<path class="ln" d="M75,54 V128 H240" marker-end="url(#r273d)"/>
<path class="ln" d="M205,54 V128" marker-end="url(#r273d)"/>
<rect class="bxo" x="60" y="132" width="340" height="40" rx="5"/>
<text class="s" x="230" y="157" text-anchor="middle">CCFF: CNN cross-scale fusion</text>
<path class="ln" d="M230,172 V190" marker-end="url(#r273d)"/>
<rect class="bx" x="60" y="194" width="160" height="36" rx="5"/>
<text class="s" x="140" y="217" text-anchor="middle">query selection (300)</text>
<path class="ln" d="M220,212 H260" marker-end="url(#r273d)"/>
<rect class="bxa" x="264" y="194" width="136" height="36" rx="5"/>
<text class="s" x="332" y="217" text-anchor="middle">decoder -> boxes</text>
<text class="s m" x="20" y="250">No NMS after the decoder: the matching already removed duplicates.</text>
</svg>
<figcaption>Attention only where it pays (deepest level), convolutions for cross-scale mixing, then 300 selected queries into the decoder.</figcaption>
</figure>

**What it bought.** RT-DETR-R50: 53.1 AP at 108 FPS on a T4; R101: 54.3 AP at 74 FPS. DINO-Deformable-DETR-R50 was 50.9 AP at 5 FPS, so +2.2 AP and about 21x the speed. After Objects365 pretraining, 55.3 and 56.2 AP. This is the point where a DETR first beat YOLO on both axes.

**What it cost.** Small objects remained weaker than the best YOLOs (the paper's own limitation section says so), and the 640 px input is a real-time compromise compared with DETR's 800-1333.

## D-FINE (2024) and DEIM (2025) — better boxes, denser matching

Once the architecture was real-time, the remaining error was concentrated in localization and in supervision.

**D-FINE** (Peng et al., ICLR 2025 Spotlight, arXiv:2410.13842) redefines box regression as distribution refinement:

- The first decoder layer predicts a box. Each of its four edges then carries a probability distribution over N discrete offset bins.
- Each later layer predicts *residual logits* that are added to the previous layer's logits before a softmax, so the distribution is refined rather than re-predicted.
- The edge offset is the weighted sum `sum_n W(n) * Pr(n)`, scaled by the box's height or width, with a non-uniform weighting `W(n)` that is fine near zero and coarse far away.
- **GO-LSD** then distills the final layer's refined distributions into earlier layers, using a decoupled distillation focal loss, so early layers learn from the best localization the model has.

Result: 54.0 AP (L) at 124 FPS and 55.8 AP (X) at 78 FPS on a T4; 57.1 and 59.3 with Objects365 pretraining. The authors also report up to +5.3 AP when the same trick is added to other DETR models.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="One box edge as a probability distribution. The box has top, bottom, left and right edges. For the right edge, nine bins hold probabilities. The offset is the weighted sum of bin values times probabilities, using a weighting function that is fine near zero and coarse at the edges. Decoder layers add residual logits to refine the distribution.">
<defs><marker id="r273f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">each edge has its own distribution</text>
<rect class="bx" x="30" y="38" width="170" height="86"/>
<text class="s" x="115" y="72" text-anchor="middle">box</text>
<text class="s m" x="115" y="92" text-anchor="middle">t, b, l, r</text>
<path class="la" d="M200,60 H216" marker-end="url(#r273f)"/>
<text class="s ac" x="208" y="48" text-anchor="middle">r</text>
<text class="s m" x="30" y="160">Pr(n) for the right edge</text>
<rect class="bxa" x="30" y="170" width="20" height="10"/>
<rect class="bxa" x="70" y="170" width="20" height="24"/>
<rect class="bxa" x="110" y="170" width="20" height="46"/>
<rect class="bxa" x="150" y="170" width="20" height="62"/>
<rect class="bxa" x="190" y="170" width="20" height="50"/>
<rect class="bxa" x="230" y="170" width="20" height="34"/>
<rect class="bxa" x="270" y="170" width="20" height="20"/>
<rect class="bxa" x="310" y="170" width="20" height="12"/>
<rect class="bxa" x="350" y="170" width="20" height="6"/>
<path class="gr" d="M20,190 H390"/>
<text class="s m" x="30" y="208">n = 0</text>
<text class="s m" x="350" y="208">N-1</text>
<text class="s" x="30" y="234">offset = sum W(n) * Pr(n), then scale by W or H</text>
</svg>
<figcaption>The box edge is no longer one number but a distribution over corrections; each layer sharpens it, and the expectation becomes the offset.</figcaption>
</figure>

**DEIM** (Huang et al., CVPR 2025, arXiv:2412.04234) attacks the supervision instead. One-to-one matching gives one positive per object, while one-to-many detectors give several, so DETR training is starved of positives. Dense O2O keeps the one-to-one assignment but increases the number of objects per image by stitching several images into one composite (a mosaic-style augmentation). More objects means more positives for free, but also more low-quality matches. **MAL** (Matchability-Aware Loss) handles them by weighting the classification loss with the match's IoU, `q^gamma`, so a confident but badly localized match is penalized harder than under Varifocal Loss.

Result: 50% less training time with consistent gains. DEIM-D-FINE-L reaches 54.7 AP at 124 FPS, and DEIM-D-FINE-X 56.5 AP at 78 FPS. The paper's framing is that DETR's convergence problem was never the set loss; it was sparse positives and coarse localization.

## RF-DETR (2025) — foundation backbone plus NAS

RF-DETR (Robinson et al., ICLR 2026, arXiv:2511.09554) asks a different question: on a *customer's* dataset, not COCO, which detector should you deploy? Its answer is a DETR family that can be specialized to any dataset and hardware budget.

**Backbone.** It starts from LW-DETR, simplifies it, and replaces LW-DETR's CAEv2 backbone with DINOv2, a self-supervised ViT. DINOv2's pretrained features transfer much better to small out-of-distribution datasets. The model interleaves windowed and non-windowed attention blocks, keeps deformable cross-attention, and uses 300 queries.

**NAS.** The key idea is weight-sharing neural architecture search: during training, each iteration samples a configuration (image resolution, patch size, number of windows per attention block, decoder layers, query tokens) and updates the shared weights. Thousands of sub-networks are trained at once, and after training a grid search on the validation set picks any accuracy-latency point without retraining. This "architecture augmentation" also acts as a regularizer. The backbone's extra layers cost latency, and the NAS is what wins it back.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="RF-DETR weight-sharing NAS. One trained base model sits in the center with five knobs around it: image resolution, patch size, windows per block, decoder layers, and query tokens. After one training run, a grid search picks a point on the accuracy-latency curve, with no retraining.">
<defs><marker id="r273e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="90" width="180" height="48" rx="5"/>
<text class="s" x="240" y="112" text-anchor="middle">one trained</text>
<text class="s" x="240" y="128" text-anchor="middle">base model</text>
<rect class="bx" x="20" y="20" width="150" height="30" rx="4"/><text class="s" x="95" y="40" text-anchor="middle">resolution</text>
<rect class="bx" x="310" y="20" width="150" height="30" rx="4"/><text class="s" x="385" y="40" text-anchor="middle">patch size</text>
<rect class="bx" x="20" y="72" width="150" height="30" rx="4"/><text class="s" x="95" y="92" text-anchor="middle">windows / block</text>
<rect class="bx" x="20" y="126" width="150" height="30" rx="4"/><text class="s" x="95" y="146" text-anchor="middle">decoder layers</text>
<rect class="bx" x="20" y="180" width="150" height="30" rx="4"/><text class="s" x="95" y="200" text-anchor="middle">query tokens</text>
<path class="ln" d="M170,35 H190 V90" marker-end="url(#r273e)"/>
<path class="ln" d="M310,35 H290 V90" marker-end="url(#r273e)"/>
<path class="ln" d="M170,87 H190 V100" marker-end="url(#r273e)"/>
<path class="ln" d="M170,141 H190 V120" marker-end="url(#r273e)"/>
<path class="ln" d="M170,195 H190 V138" marker-end="url(#r273e)"/>
<rect class="bxo" x="150" y="190" width="310" height="44" rx="5"/>
<text class="s" x="305" y="208" text-anchor="middle">after training: grid search on validation</text>
<text class="s" x="305" y="224" text-anchor="middle">pick any AP / latency point, no retraining</text>
</svg>
<figcaption>One training run covers a whole family. Sampling the knobs also regularizes, and the chosen point is read off a Pareto curve afterwards.</figcaption>
</figure>

**What it bought.** RF-DETR-2XL reached 60.1 AP at 17.2 ms on a T4 (TensorRT FP16), which the authors state is the first real-time detector above 60 AP on COCO. RF-DETR-N (30.5M parameters) reached 48.0 AP at 2.3 ms, 5.3 AP above D-FINE-N at 0.2 ms more latency. On RF100-VL, 2XL reached 63.3 AP, beating GroundingDINO-T at a fraction of the runtime. On COCO the gains are mixed at the top: D-FINE-XL is 0.7 AP ahead of RF-DETR-XL at the same 11.5 ms.

**What it cost / caution.** RF-DETR is parameter-heavy at the small end (30.5M for N versus D-FINE-N's 3.8M), and its COCO numbers come from a different benchmarking protocol: the authors standardized latency with a 200 ms buffer between passes to fight power throttling, and they argue that many prior latency reports are not comparable. They also show D-FINE underperforming RT-DETR on RF100-VL at AP50, a reminder that COCO-tuned hyperparameters do not always transfer.

## What the lineage teaches

- **The set-prediction idea never left.** Every model here still uses N queries and a one-to-one assignment. Anchors and NMS stopped being necessary, not just optional.
- **Each generation removed a different bottleneck.** DETR: the output representation. Deformable DETR: attention cost and multi-scale features. RT-DETR: encoder cost and query quality, for real-time. D-FINE/DEIM: localization precision and positive-sample scarcity. RF-DETR: backbone pretraining and per-deployment architecture search.
- **The metric is schedule-dependent.** DETR's 42.0 at 500 epochs, Deformable's 43.8 at 50, DINO's 63.3 at Swin-L scale: never compare AP without the backbone, pretraining data, resolution and epochs.
- **End-to-end speed is the honest comparison.** RT-DETR's NMS measurement is the reason the field stopped quoting detector FPS with post-processing hidden.

## Primary sources

- Carion, Massa, Synnaeve, Usunier, Kirillov, Zagoruyko. *End-to-End Object Detection with Transformers.* ECCV 2020. https://arxiv.org/abs/2005.12872 · code https://github.com/facebookresearch/detr
- Zhu, Su, Lu, Li, Wang, Dai. *Deformable DETR: Deformable Transformers for End-to-End Object Detection.* ICLR 2021 (Oral). https://arxiv.org/abs/2010.04159 · code https://github.com/fundamentalvision/Deformable-DETR
- Zhao, Lv, Xu, Wei, Wang, Dang, Liu, Chen. *DETRs Beat YOLOs on Real-time Object Detection (RT-DETR).* CVPR 2024. https://arxiv.org/abs/2304.08069 · project https://zhao-yian.github.io/RTDETR
- Peng, Li, Wu, Zhang, Sun, Wu. *D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement.* ICLR 2025 (Spotlight). https://arxiv.org/abs/2410.13842 · code https://github.com/Peterande/D-FINE
- Huang, Lu, Cun, Yu, Zhou, Shen. *DEIM: DETR with Improved Matching for Fast Convergence.* CVPR 2025. https://arxiv.org/abs/2412.04234 · code https://github.com/Intellindust-AI-Lab/DEIM
- Robinson, Robicheaux, Popov, Ramanan, Peri. *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers.* ICLR 2026. https://arxiv.org/abs/2511.09554 · code https://github.com/roboflow/rf-detr
- Zhang et al. *DINO: DETR with Improved DeNoising Anchor Boxes.* ICLR 2023. https://arxiv.org/abs/2203.03605
