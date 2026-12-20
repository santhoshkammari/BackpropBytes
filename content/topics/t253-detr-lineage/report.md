# 253 — DETR lineage: DETR → Deformable DETR → RT-DETR → RF-DETR

**Part:** 06 Sequence Models & Transformers > Transformers Beyond Text
**Status:** done
**Method:** Search → deep-read sources → source notes → report

**Primary sources**

- Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020 — https://arxiv.org/abs/2005.12872
- Zhu et al., *Deformable DETR: Deformable Transformers for End-to-End Object Detection*, ICLR 2021 Oral — https://arxiv.org/abs/2010.04159
- Zhao et al., *DETRs Beat YOLOs on Real-time Object Detection* (RT-DETR), CVPR 2024 — https://arxiv.org/abs/2304.08069
- Robinson et al., *RF-DETR: Neural Architecture Search for Real-Time Detection Transformers*, ICLR 2026 — https://arxiv.org/abs/2511.09554
- Code: https://github.com/facebookresearch/detr · https://github.com/fundamentalvision/Deformable-DETR · https://github.com/lyuwenyu/RT-DETR · https://github.com/roboflow/rf-detr
- Docs read alongside the papers: Hugging Face Transformers DETR and Deformable DETR, Ultralytics RT-DETR, RF-DETR docs (https://rfdetr.roboflow.com)

---

## 1. The problem DETR attacks

Object detection outputs a **set**: an unordered, variable-length list of `(class, box)` pairs. There is no natural order, and two predictions for the same object are both wrong but only one is a duplicate.

The classic pipeline sidesteps the set problem. It scatters anchors or proposals over the image, assigns many of them to each ground-truth object with a heuristic, and then collapses near-duplicates with non-maximum suppression (NMS). The network never has to decide "who owns this object"; the assignment rule and NMS do that afterwards.

DETR's bet is that a transformer with a **set loss** can do that job itself. If the loss enforces a one-to-one match between predictions and objects, duplicates are penalised by design and NMS becomes unnecessary. That single change is what the whole lineage inherits; the later papers mostly change *where the attention compute goes* and *how queries are initialised*.

---

## 2. DETR (2020)

### 2.1 Architecture: CNN + encoder-decoder transformer

The model is deliberately small: a CNN backbone, a standard transformer encoder-decoder, and two prediction heads.

- **Backbone.** ResNet-50 or ResNet-101 turns `(3, H0, W0)` into `(2048, H0/32, W0/32)`.
- **Projection.** A 1×1 convolution reduces 2048 channels to `d = 256`, then the spatial grid is flattened to `H·W` tokens and fixed 2-D sinusoidal positional encodings are added.
- **Encoder.** Six layers of multi-head self-attention + FFN. Every image token can see every other token, so the encoder already separates instances and supplies global context.
- **Decoder.** Six layers, each with self-attention among the `N` queries and cross-attention from queries to encoder tokens. Unlike a language-model decoder there is no causal mask: all `N` objects are decoded **in parallel**.
- **Heads.** A shared 3-layer MLP with two outputs per query: a class distribution over `C + 1` labels (the extra one is `∅`, "no object") and a box `(cx, cy, w, h)` normalised to `[0, 1]`.

The paper's reference configuration is 6 encoder layers, 6 decoder layers, width 256, 8 heads, `N = 100` queries. With a ResNet-50 that is 41.3M parameters (23.5M backbone, 17.8M transformer), 86 GFLOPs and about 28 FPS on the COCO input sizes.

<figure class="dg">
<svg viewBox="0 0 480 366" role="img" aria-label="DETR pipeline: an image goes through a ResNet backbone, a 1x1 convolution, a six-layer transformer encoder and a six-layer decoder. One hundred learned object queries enter the decoder and cross-attend to the encoder output. Two shared heads turn each query into a class score and a box, giving 100 predictions that are filtered by score, with no anchors and no NMS.">
<defs><marker id="r253d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DETR: one pass, no anchors, no NMS</text>
<rect class="bxa" x="170" y="34" width="140" height="28" rx="5"/>
<text x="240" y="53" text-anchor="middle">image 3×H×W</text>
<path class="ln" d="M240,62 V76" marker-end="url(#r253d1)"/>
<rect class="bx" x="130" y="78" width="220" height="30" rx="5"/>
<text x="240" y="98" text-anchor="middle">ResNet-50 backbone</text>
<path class="ln" d="M240,108 V122" marker-end="url(#r253d1)"/>
<rect class="bx" x="130" y="124" width="220" height="30" rx="5"/>
<text class="mono" x="240" y="144" text-anchor="middle">2048 × H/32 × W/32</text>
<path class="ln" d="M240,154 V168" marker-end="url(#r253d1)"/>
<rect class="bx" x="120" y="170" width="240" height="30" rx="5"/>
<text x="240" y="190" text-anchor="middle">1×1 conv → 256 + pos. enc.</text>
<path class="ln" d="M240,200 V214" marker-end="url(#r253d1)"/>
<rect class="bx" x="130" y="216" width="220" height="30" rx="5"/>
<text x="240" y="236" text-anchor="middle">encoder ×6 (self-attention)</text>
<path class="ln" d="M240,246 V260" marker-end="url(#r253d1)"/>
<rect class="bxa" x="130" y="262" width="220" height="30" rx="5"/>
<text x="240" y="282" text-anchor="middle">decoder ×6 (self + cross)</text>
<rect class="bxo" x="14" y="262" width="100" height="30" rx="5"/>
<text class="s" x="64" y="282" text-anchor="middle">100 queries</text>
<path class="la" d="M114,277 H128" marker-end="url(#r253d1)"/>
<path class="ln" d="M240,292 V306" marker-end="url(#r253d1)"/>
<rect class="bx" x="120" y="308" width="240" height="30" rx="5"/>
<text x="240" y="328" text-anchor="middle">FFN: class (C+1) + box (4)</text>
<text class="s m" x="240" y="356" text-anchor="middle">100 predictions · keep by score · no NMS</text>
</svg>
<figcaption>Every query produces exactly one class and one box; the set loss makes the queries cover the objects without duplicates, so no post-processing step is needed.</figcaption>
</figure>

### 2.2 Object query slots

The `N` queries are **learned positional embeddings**, one vector per slot, shared across all images. They are not derived from the image; they are 100 "questions" the decoder learns to ask. Because the decoder is permutation-invariant, the slots must differ from each other for the outputs to differ.

Two consequences matter:

- A slot is a **capacity unit**, not an object class. Nothing forces slot 7 to be a person; the matching decides, per image, which slot is responsible for which object.
- The slots specialise anyway. The paper plots boxes from 20 of the 100 slots over the whole COCO val set and finds each slot has a few modes, tied to regions and box sizes. Nearly every slot also keeps a mode for image-wide boxes, because those are common in COCO.

At inference, slots that predict `∅` are not simply dropped: the paper overrides an empty prediction with its second-best class, which gains about 2 AP over filtering.

### 2.3 Bipartite matching and the Hungarian algorithm

Training has two steps: **match**, then **score**.

Let `y` be the ground truth padded to `N` entries with `∅`, and `ŷ` the `N` predictions. We look for the permutation `σ` that minimises

```text
Σ_i L_match(y_i, ŷ_σ(i))
```

where the pair cost is

```text
L_match = −1{c_i ≠ ∅} · p̂_σ(i)(c_i)  +  1{c_i ≠ ∅} · L_box(b_i, b̂_σ(i))
```

and `L_box = λ_iou · GIoU + λ_L1 · ‖b − b̂‖₁` with `λ_iou = 2`, `λ_L1 = 5` (the paper's setting; the HF config exposes the same weights as `giou_cost=2`, `bbox_cost=5`, `class_cost=1`).

This is the **assignment problem** on a bipartite graph: predictions on one side, ground truths on the other, edge weights from the cost matrix. The **Hungarian algorithm** (Kuhn 1955, also called Kuhn-Munkres) solves it exactly in polynomial time; the classic implementation is `O(n³)`. DETR's `HungarianMatcher` calls `scipy.optimize.linear_sum_assignment`, which implements a shortest-augmenting-path variant (Jonker-Volgenant style). For `N = 100` queries and typically fewer than 10 targets this is cheap.

Why not just match each object to its best prediction (greedy)? Because greedy choices conflict: the cheapest edge may steal the only good slot from another object. The Hungarian algorithm optimises the **total** cost, so the assignment is globally optimal and is a permutation: each ground truth gets exactly one prediction, and each prediction gets at most one ground truth.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="A three by three matching cost matrix between predictions P1 to P3 and ground truths G1 to G3. Rows are 4 1 9, 3 6 2 and 8 7 5. Greedy takes the cheapest cell 1, then 2, then 8, total 11. The optimal assignment is P1 to G2 for 1, P2 to G1 for 3 and P3 to G3 for 5, total 9.">
<text class="h" x="20" y="24">One-to-one matching on a cost matrix</text>
<text class="s m" x="150" y="52" text-anchor="middle">G1</text>
<text class="s m" x="210" y="52" text-anchor="middle">G2</text>
<text class="s m" x="270" y="52" text-anchor="middle">G3</text>
<text class="s m" x="98" y="96" text-anchor="end">P1</text>
<text class="s m" x="98" y="146" text-anchor="end">P2</text>
<text class="s m" x="98" y="196" text-anchor="end">P3</text>
<rect class="bx" x="126" y="72" width="48" height="36"/>
<text class="mono" x="150" y="95" text-anchor="middle">4</text>
<rect class="bxo" x="186" y="72" width="48" height="36"/>
<text class="mono" x="210" y="95" text-anchor="middle">1</text>
<rect class="bx" x="246" y="72" width="48" height="36"/>
<text class="mono" x="270" y="95" text-anchor="middle">9</text>
<rect class="bxo" x="126" y="122" width="48" height="36"/>
<text class="mono" x="150" y="145" text-anchor="middle">3</text>
<rect class="bx" x="186" y="122" width="48" height="36"/>
<text class="mono" x="210" y="145" text-anchor="middle">6</text>
<rect class="bx" x="246" y="122" width="48" height="36"/>
<text class="mono" x="270" y="145" text-anchor="middle">2</text>
<rect class="bx" x="126" y="172" width="48" height="36"/>
<text class="mono" x="150" y="195" text-anchor="middle">8</text>
<rect class="bx" x="186" y="172" width="48" height="36"/>
<text class="mono" x="210" y="195" text-anchor="middle">7</text>
<rect class="bxo" x="246" y="172" width="48" height="36"/>
<text class="mono" x="270" y="195" text-anchor="middle">5</text>
<text class="s wa" x="320" y="94">greedy: 1+2+8 = 11</text>
<text class="s ok" x="320" y="120">best: 1+3+5 = 9</text>
<text class="s m" x="320" y="152">green = the optimal</text>
<text class="s m" x="320" y="170">permutation</text>
<text class="s m" x="20" y="238">Every row and column used once:</text>
<text class="s m" x="20" y="256">no two slots claim the same object.</text>
</svg>
<figcaption>Greedy matching can paint itself into a corner; the Hungarian algorithm minimises the total cost over all permutations.</figcaption>
</figure>

### 2.4 The set loss

Once matched, the loss is computed on the matched pairs only:

```text
L = Σ_i [ −log p̂_σ(i)(c_i) + 1{c_i ≠ ∅} · L_box(b_i, b̂_σ(i)) ]
```

The class term is a negative log-likelihood; the `∅` term is down-weighted by 10 (the `eos_coefficient = 0.1` in implementations) because most slots are empty. The box term is the same L1 + GIoU combination, normalised by the number of objects in the batch.

Auxiliary losses after every decoder layer (shared heads, shared layer norm) help the model learn the right *number* of objects per class. This is why DETR's decoder outputs improve monotonically layer by layer: +8.2 AP from the first to the last decoder layer.

### 2.5 Anchor-free and NMS-free

DETR predicts **absolute boxes** `(cx, cy, w, h)` relative to the image. There are no anchor boxes, no proposals, no grid of prior centres, and no offset regression relative to a guess. That is what "anchor-free" means here. The one-to-one matching also means there is no many-to-one assignment followed by duplicate removal. When the authors did run NMS on DETR's output, it improved the first decoder layers (which cannot yet coordinate slots) but slightly *hurt* the last layers by deleting true positives. NMS is unnecessary at convergence.

### 2.6 Results and the cost

COCO val, 500-epoch schedule: **42.0 AP** with ResNet-50 (43.3 with DC5, 43.5 with R101, 44.9 with DC5-R101). That is on par with a well-tuned Faster R-CNN of the same size, but with a different profile: much better on large objects (AP_L 61.1 vs 53.4) and much worse on small ones (AP_S 20.5 vs 26.6).

The price is training time. The 300-epoch schedule takes **3 days on 16 V100s** (about 6 days on 8 V100s, 28 minutes per epoch); the paper's main results use **500 epochs**, which adds 1.5 AP. Deformable DETR later summarised the gap: DETR needs 500 epochs, roughly **10–20× slower** than Faster R-CNN.

### 2.7 Why DETR trains slowly

Four causes, in order of importance:

1. **Dense attention is expensive on image tokens.** Encoder self-attention is quadratic in `H·W`; at `H/32` resolution the sequence is thousands of tokens long. The DC5 variant doubles resolution and costs 16× more in encoder attention.
2. **Cross-attention starts near-uniform.** At initialisation a query has no idea where the object is, so it averages over the whole feature map. Gradients are spread over every pixel, and it takes many epochs for attention to sharpen onto objects. Deformable DETR's own analysis names this as the main convergence problem.
3. **The queries start from nothing.** The slots must discover their specialisation while the matching keeps changing which slot owns which object. Early in training the assignment is unstable, so each slot chases a moving target.
4. **The matching is combinatorial and non-differentiable.** It is a constant target selection: no gradient flows through the assignment itself, only through the matched pairs. Slots that lose a match get no box gradient for that object.

The fixes in the lineage follow directly: make attention sparse and local (Deformable), make the encoder cheaper and initialise queries from image features (RT-DETR), and use a stronger pre-trained backbone plus architecture search (RF-DETR).

---

## 3. Deformable DETR (2021)

### 3.1 Deformable attention

Instead of a query attending to all `H·W` keys, it attends to `K` learned sampling points per head. For a query with content `z_q` and reference point `p_q`:

```text
MSDeformAttn(z_q, p_q, {x_l}) =
    Σ_m W_m [ Σ_l Σ_k A_mlqk · W'_m · x_l( φ_l(p_q) + Δp_mlqk ) ]
```

Read it as: for each of `M` heads, for each feature level `l`, for each of `K` points, sample the feature map at the reference point plus a learned offset, weight it by a learned attention weight `A`, and mix the results with `W_m`. `A` is normalised over `l·k` (softmax), so the weights sum to one per head.

The cost is `O(N_q · K · C²)`, independent of `H·W`. The paper uses `M = 8` heads and `K = 4` points per head per level. When `K` covers every location this degenerates back to standard attention; when `L = 1, K = 1` and `W'_m` is identity it degenerates to deformable convolution.

### 3.2 Multi-scale without FPN

The encoder consumes four levels: C3, C4, C5 from ResNet (1×1 conv to 256 channels) and C6 (a stride-2 3×3 conv on C5). Because deformable attention can sample across levels, no top-down FPN is needed; the paper verifies that adding one does not improve AP.

- In the **encoder**, each query is a pixel, its reference point is itself, and a scale-level embedding tells the attention which level it is on.
- In the **decoder**, self-attention stays standard, and only cross-attention becomes deformable. Each object query predicts its reference point from its embedding with a linear layer + sigmoid, and the box head predicts offsets relative to that point.

### 3.3 Variants

- **Iterative box refinement.** Each decoder layer refines the box from the previous layer, and the reference point follows the refined box, so attention and boxes stay correlated.
- **Two-stage Deformable DETR.** The encoder's dense proposals are scored, and the top ones become the decoder queries instead of learned embeddings. This is the first "query selection" in the lineage.

### 3.4 Results

With 50 epochs (a tenth of DETR's 500) and ResNet-50: **43.8 AP** for the base model, **45.4** with iterative refinement, **46.2** for two-stage. The final models reach 46.9 (R50), 48.7 (R101), 49.0 (ResNeXt-101), 50.1 (with DCN) and 52.3 with test-time augmentation on COCO test-dev. It is also strong on small objects, which was DETR's weak spot. FLOPs are on par with Faster R-CNN.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two 6 by 6 feature grids. On the left, one highlighted query cell is connected to the whole grid: dense attention compares it with all 36 keys. On the right, the same query samples only 4 learned points marked in green: deformable attention. Both grids are the same size, so the saving is in the number of keys per query, not in the resolution.">
<defs><marker id="r253d2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Same grid, fewer keys per query</text>
<text class="s" x="112" y="46" text-anchor="middle">DETR: dense attention</text>
<text class="s" x="352" y="46" text-anchor="middle">Deformable: K = 4 points</text>
<rect class="bxa" x="40" y="60" width="24" height="24"/><rect class="bxa" x="64" y="60" width="24" height="24"/><rect class="bxa" x="88" y="60" width="24" height="24"/><rect class="bxa" x="112" y="60" width="24" height="24"/><rect class="bxa" x="136" y="60" width="24" height="24"/><rect class="bxa" x="160" y="60" width="24" height="24"/>
<rect class="bxa" x="40" y="84" width="24" height="24"/><rect class="bxa" x="64" y="84" width="24" height="24"/><rect class="bxa" x="88" y="84" width="24" height="24"/><rect class="bxa" x="112" y="84" width="24" height="24"/><rect class="bxa" x="136" y="84" width="24" height="24"/><rect class="bxa" x="160" y="84" width="24" height="24"/>
<rect class="bxa" x="40" y="108" width="24" height="24"/><rect class="bxa" x="64" y="108" width="24" height="24"/><rect class="bxw" x="88" y="108" width="24" height="24"/><rect class="bxa" x="112" y="108" width="24" height="24"/><rect class="bxa" x="136" y="108" width="24" height="24"/><rect class="bxa" x="160" y="108" width="24" height="24"/>
<rect class="bxa" x="40" y="132" width="24" height="24"/><rect class="bxa" x="64" y="132" width="24" height="24"/><rect class="bxa" x="88" y="132" width="24" height="24"/><rect class="bxa" x="112" y="132" width="24" height="24"/><rect class="bxa" x="136" y="132" width="24" height="24"/><rect class="bxa" x="160" y="132" width="24" height="24"/>
<rect class="bxa" x="40" y="156" width="24" height="24"/><rect class="bxa" x="64" y="156" width="24" height="24"/><rect class="bxa" x="88" y="156" width="24" height="24"/><rect class="bxa" x="112" y="156" width="24" height="24"/><rect class="bxa" x="136" y="156" width="24" height="24"/><rect class="bxa" x="160" y="156" width="24" height="24"/>
<rect class="bxa" x="40" y="180" width="24" height="24"/><rect class="bxa" x="64" y="180" width="24" height="24"/><rect class="bxa" x="88" y="180" width="24" height="24"/><rect class="bxa" x="112" y="180" width="24" height="24"/><rect class="bxa" x="136" y="180" width="24" height="24"/><rect class="bxa" x="160" y="180" width="24" height="24"/>
<text class="s m" x="112" y="224" text-anchor="middle">36 keys per query</text>
<text class="s m" x="112" y="242" text-anchor="middle">cost grows with grid area</text>
<rect class="bx" x="280" y="60" width="24" height="24"/><rect class="bx" x="304" y="60" width="24" height="24"/><rect class="bx" x="328" y="60" width="24" height="24"/><rect class="bx" x="352" y="60" width="24" height="24"/><rect class="bx" x="376" y="60" width="24" height="24"/><rect class="bx" x="400" y="60" width="24" height="24"/>
<rect class="bx" x="280" y="84" width="24" height="24"/><rect class="bx" x="304" y="84" width="24" height="24"/><rect class="bxo" x="328" y="84" width="24" height="24"/><rect class="bx" x="352" y="84" width="24" height="24"/><rect class="bx" x="376" y="84" width="24" height="24"/><rect class="bx" x="400" y="84" width="24" height="24"/>
<rect class="bx" x="280" y="108" width="24" height="24"/><rect class="bx" x="304" y="108" width="24" height="24"/><rect class="bxw" x="328" y="108" width="24" height="24"/><rect class="bx" x="352" y="108" width="24" height="24"/><rect class="bx" x="376" y="108" width="24" height="24"/><rect class="bx" x="400" y="108" width="24" height="24"/>
<rect class="bx" x="280" y="132" width="24" height="24"/><rect class="bx" x="304" y="132" width="24" height="24"/><rect class="bxo" x="328" y="132" width="24" height="24"/><rect class="bx" x="352" y="132" width="24" height="24"/><rect class="bx" x="376" y="132" width="24" height="24"/><rect class="bx" x="400" y="132" width="24" height="24"/>
<rect class="bx" x="280" y="156" width="24" height="24"/><rect class="bx" x="304" y="156" width="24" height="24"/><rect class="bx" x="328" y="156" width="24" height="24"/><rect class="bx" x="352" y="156" width="24" height="24"/><rect class="bx" x="376" y="156" width="24" height="24"/><rect class="bx" x="400" y="156" width="24" height="24"/>
<rect class="bx" x="280" y="180" width="24" height="24"/><rect class="bx" x="304" y="180" width="24" height="24"/><rect class="bx" x="328" y="180" width="24" height="24"/><rect class="bx" x="352" y="180" width="24" height="24"/><rect class="bx" x="376" y="180" width="24" height="24"/><rect class="bx" x="400" y="180" width="24" height="24"/>
<path class="lo" d="M340,108 L334,94" marker-end="url(#r253d2)"/>
<path class="lo" d="M340,108 L340,136" marker-end="url(#r253d2)"/>
<path class="lo" d="M340,108 L328,112" marker-end="url(#r253d2)"/>
<path class="lo" d="M340,108 L358,102" marker-end="url(#r253d2)"/>
<text class="s m" x="352" y="224" text-anchor="middle">4 keys per query</text>
<text class="s m" x="352" y="242" text-anchor="middle">cost independent of grid area</text>
<text class="s m" x="20" y="268">Red = query, green = sampled points.</text>
<text class="s m" x="20" y="286">The offsets are learned, so the points follow the object.</text>
</svg>
<figcaption>Deformable attention replaces the all-pairs comparison with a handful of learned samples per query, which is what makes multi-scale features affordable.</figcaption>
</figure>

---

## 4. RT-DETR (2024)

### 4.1 The NMS bottleneck

YOLO-style detectors produce many overlapping boxes and rely on NMS to clean them. NMS is not free:

- Its cost depends on the number of boxes, which varies per image, so latency is not fixed.
- It has IoU and score thresholds that trade accuracy against speed, and they are tuned per dataset.
- It runs after the network, often on CPU, which hurts end-to-end latency.

RT-DETR's claim is that a DETR can be both accurate and real-time, so the NMS-free advantage becomes practical instead of theoretical. The paper also defines an end-to-end speed benchmark so that comparisons include post-processing.

### 4.2 Efficient hybrid encoder

DETR's encoder is the bottleneck: multi-scale tokens are many and self-attention is quadratic. RT-DETR splits the encoder into two jobs:

- **AIFI** (attention-based intra-scale feature interaction) runs a single standard transformer encoder layer on **S5 only**, the highest-level, lowest-resolution feature map. That is where semantic interaction matters most, and it is the cheapest place to do it.
- **CCFF** (CNN-based cross-scale feature fusion) fuses the scales with convolutional blocks (RepConv), which are cheap and local.

So attention handles semantics at low resolution, and convolutions handle the spatial fusion. The encoder output is multi-scale, but much cheaper than a full multi-scale transformer encoder.

### 4.3 Query selection

Instead of 100 or 300 learned query embeddings, RT-DETR selects the top-K encoder features as the initial decoder queries. Plain query selection ranks by classification score, which ignores localisation quality: a feature can be confident about "dog" and still be a bad box.

**Uncertainty-minimal query selection** makes the encoder predict both a class distribution and a box (hence an IoU), and selects the features whose classification confidence and localisation confidence agree best, i.e. minimum `|p − IoU|`. The decoder then starts from features that are both confident and well located. (Earlier releases of RT-DETR described this as IoU-aware query selection; the CVPR version frames it as uncertainty minimisation. Ultralytics docs still use the older name.)

### 4.4 Decoder and speed tuning

The decoder keeps DETR's structure: 6 layers, 300 queries, deformable cross-attention, auxiliary prediction heads, and a Hungarian set loss (the official config also adds 100 denoising queries and uses varifocal + L1 + GIoU losses). Because the decoder is iterative, you can drop the last layers at inference and trade a little AP for latency without retraining: using 5 of 6 layers gives 53.0 vs 53.1 AP, and 8.8 vs 9.3 ms. Reducing queries from 300 to 100 gives a bigger drop (52.5 vs 52.7 mAP in Ultralytics' evaluation).

### 4.5 Results

- RT-DETR-R50: **53.1 AP** on COCO val2017, **108 FPS** on a T4.
- RT-DETR-R101: **54.3 AP**, **74 FPS**.
- +Objects365 pretraining: 55.3 / 56.2 AP.
- It beats DINO-R50 by 2.2 AP and about 21× in FPS.
- RT-DETR-R18: 49.0 AP at 4.4 ms (as listed in the RF-DETR paper's comparison table).

RT-DETRv2 (July 2024) is a follow-up with training improvements and a bag of freebies rather than a new architecture.

---

## 5. RF-DETR (2025 → ICLR 2026)

### 5.1 Foundation-model backbone

RF-DETR starts from **LW-DETR**, a real-time DETR variant with a ViT backbone and a multi-scale projector, and changes three things:

- It replaces LW-DETR's CAEv2 backbone with a pre-trained **DINOv2** ViT (12 layers, patch 16). The DINOv2 weights matter most on small target datasets, which is exactly the fine-tuning case.
- It interleaves **windowed and non-windowed attention** blocks: window attention is cheap and local, plain attention mixes globally, and the ratio is a tunable knob.
- It keeps a **deformable cross-attention** decoder and a multi-scale projector, and applies detection (and optional segmentation) losses at every decoder layer so decoder layers can be dropped at inference.

The decoder uses 300 queries. The segmentation head reuses the same projected features: query embeddings dot the pixel embedding map to produce masks, which the paper reads as segmentation prototypes.

### 5.2 Weight-sharing NAS

The "architecture" in the title is the main contribution. Train one base network, but at every iteration sample a random configuration: image resolution, patch size, number of decoder layers, number of query tokens, and number of windows per attention block. All sub-networks share weights, so thousands of configurations are trained in one run. Afterwards, grid-search over the configurations to get an accuracy-latency Pareto curve **without retraining**. The architecture variation also acts as a regulariser. Training takes roughly 2 to 4 times as long as a non-NAS run, and the payoff is a whole family from one run.

### 5.3 Results

COCO detection, TensorRT-style latency on a T4-class GPU:

| Model | Resolution | Decoder layers | Queries | Backbone | Params | Latency | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF-DETR nano | 384 | 2 | 300 | DINOv2-S | 30.5M | 2.3 ms | 48.0 |
| RF-DETR small | 512 | 3 | 300 | DINOv2-S | 32.1M | 3.5 ms | 52.9 |
| RF-DETR medium | 576 | 4 | 300 | DINOv2-S | 33.7M | 4.4 ms | 54.7 |
| RF-DETR 2XL | 880 | 5 | 300 | DINOv2-B | 126.9M | 17.2 ms | 60.1 |

- Nano beats D-FINE nano (42.7 AP) by **5.3 AP** at similar latency.
- 2XL is the first real-time detector to pass **60 AP** on COCO, and reaches 63.3 AP on the harder RF100-VL collection of 100 datasets.
- RF-DETR-Seg nano beats YOLOv11-Seg x-large on COCO masks while running about 4× faster (the paper's claim).

The exact numbers drift between paper versions and the docs as checkpoints improve (the docs today list nano at 48.4 AP), so cite a version when the exact value matters.

---

## 6. What the lineage kept

| Idea | DETR | Deformable DETR | RT-DETR | RF-DETR |
| --- | --- | --- | --- | --- |
| Set loss + Hungarian matching | ✓ | ✓ | ✓ | ✓ |
| No NMS | ✓ | ✓ | ✓ (the point) | ✓ |
| No anchors / proposals | ✓ | ✓ | ✓ | ✓ |
| Dense global attention in the encoder | ✓ | replaced | attention only on S5 | windowed ViT |
| Multi-scale features | FPN-like optional | ✓ (C3–C6) | ✓ (S3–S5) | ✓ (projector) |
| Query initialisation | learned | learned or top encoder proposals (two-stage) | top-K encoder features | top-K features |
| Training epochs (COCO, R50 class) | 500 | 50 | ~70 (6× schedule) | NAS schedule |
| COCO AP (headline) | 42.0 | 46.9 | 53.1 | 60.1 (2XL) |

The through-line: **keep the set-prediction objective, remove work from the attention path.** DETR's contribution was the objective and the pipeline; Deformable DETR made attention sparse; RT-DETR made the encoder cheap and the queries good; RF-DETR made the backbone a foundation model and the configuration searchable.

A useful way to remember the differences:

- DETR asks *"can a transformer do detection end to end?"* Answer: yes, but slowly.
- Deformable DETR asks *"can attention look at only what matters?"* Answer: yes, with learned sampling points.
- RT-DETR asks *"can it run in real time without NMS?"* Answer: yes, with a hybrid encoder and query selection.
- RF-DETR asks *"can one training run give the whole speed-accuracy curve?"* Answer: yes, with weight-sharing NAS and a DINOv2 backbone.

---

## 7. Recall

1. What are the `N` outputs of DETR, and why is `N` larger than the usual number of objects?
2. Why does DETR not need NMS, and what evidence did the authors give?
3. Why is greedy matching not enough for the set loss?
4. What does deformable attention compute per query, and why does that fix convergence?
5. What are AIFI and CCFF in RT-DETR?
6. What does RF-DETR's NAS vary, and what does it avoid at inference time?

### Answers

1. `N = 100` slots, each a class (including `∅`) and a box. `N` is larger than the object count so the model has spare capacity; unmatched slots learn `∅`. COCO has about 7 objects per image on average.
2. The Hungarian loss is one-to-one: each ground truth matches exactly one slot, so duplicates are penalised. The authors ran NMS on DETR's outputs and found it helped early decoder layers but slightly hurt the final ones.
3. Greedy picks the cheapest edge first, which can force a later object into an expensive slot. The Hungarian algorithm minimises the total over the whole permutation.
4. `K` sampled keys per head per level, at learned offsets around a reference point: `O(N_q·K·C²)` instead of `O(N_q·H·W·C)`. Attention starts local around the reference, so gradients are focused and the model converges in 50 epochs instead of 500.
5. AIFI: one transformer encoder layer on the top-level feature map S5. CCFF: convolutional cross-scale fusion of the multi-scale features.
6. Resolution, patch size, decoder layers, query count and windows per block. At inference it grid-searches configurations to read a Pareto curve from the shared weights, with no retraining.
