# 289 — Other image tasks

**Part:** 07 Computer Vision
**Status:** done
**Started:** 2026-12-22
**Method:** long read in the same section → primary papers → cross-check numbers

## What we are looking at

Two image tasks that do not end in a class label or a bounding box: **visual search and retrieval**, which returns a ranked list of images, and **image super-resolution**, which returns a bigger image. One is a matching problem, the other a generation problem. They share the same backbone, the same evaluation headache, and the same central question: *what information does the representation keep, and what does it invent?*

The running example from the section's long read still works: a wildlife reserve with camera traps. Retrieval re-finds an individual animal across millions of captures. Super-resolution makes a distant night capture easier to inspect. Both are useful. Both can mislead if trusted blindly.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Two tasks from one backbone: a query image and a gallery go through an embedding model to vectors, which a nearest-neighbor index ranks; a low-resolution image goes through a super-resolution generator to a high-resolution image, which is one of many plausible explanations.">
<defs><marker id="d289a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d289b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Visual search: compare</text>
<rect class="bx" x="20" y="38" width="90" height="34" rx="4"/><text class="s" x="65" y="60" text-anchor="middle">query image</text>
<rect class="bx" x="20" y="82" width="90" height="34" rx="4"/><text class="s" x="65" y="104" text-anchor="middle">gallery (N)</text>
<path class="ln" d="M110,55 H138" marker-end="url(#d289a)"/>
<path class="ln" d="M110,99 H138" marker-end="url(#d289a)"/>
<rect class="bxa" x="140" y="38" width="120" height="78" rx="4"/><text class="s" x="200" y="70" text-anchor="middle">embedding model</text><text class="s m" x="200" y="90" text-anchor="middle">shared weights</text>
<path class="ln" d="M260,77 H288" marker-end="url(#d289a)"/>
<rect class="bxo" x="290" y="38" width="170" height="78" rx="4"/><text class="s" x="375" y="64" text-anchor="middle">nearest-neighbor index</text><text class="mono s m" x="375" y="84" text-anchor="middle">HNSW · IVF-PQ</text><text class="s" x="375" y="104" text-anchor="middle">top-k ids + scores</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="h" x="20" y="166">Super-resolution: invent</text>
<rect class="bxw" x="20" y="180" width="110" height="40" rx="4"/><text class="s" x="75" y="198" text-anchor="middle">low-res</text><text class="mono s m" x="75" y="214" text-anchor="middle">64×64</text>
<path class="la" d="M130,200 H158" marker-end="url(#d289b)"/>
<rect class="bxa" x="160" y="180" width="150" height="40" rx="4"/><text class="s" x="235" y="198" text-anchor="middle">SR generator</text><text class="s m" x="235" y="214" text-anchor="middle">CNN · GAN · diffusion</text>
<path class="la" d="M310,200 H328" marker-end="url(#d289b)"/>
<rect class="bxo" x="330" y="180" width="130" height="40" rx="4"/><text class="s" x="395" y="198" text-anchor="middle">high-res</text><text class="mono s m" x="395" y="214" text-anchor="middle">256×256</text>
<text class="s wa" x="20" y="252">retrieval is wrong when a match is missed;</text>
<text class="s wa" x="20" y="272">SR is wrong when invented detail is believed.</text>
<text class="s m" x="20" y="292">Both are judged by what the output is used for.</text>
</svg>
<figcaption>The two tasks split: retrieval compares an image with a database, super-resolution expands one image into pixels that were never measured.</figcaption>
</figure>

## Visual search & retrieval

### The problem

Given a query, return the images in a database that are most similar. The query can be an image (**query by example**, QBE), an image plus a text edit (*composed* retrieval), or plain text (*text-to-image*). The target can be the same object (*instance-level*: this particular deer) or the same category (*category-level*: any deer). Each choice changes what "similar" means and therefore what you train and how you evaluate.

The field grew out of content-based image retrieval (CBIR). The term dates to 1992, when Toshikazu Kato used it for retrieval by colour and shape; IBM's QBIC was the first commercial system, described in 1995. Early systems compared hand-built global descriptors: colour histograms, texture statistics, shape moments. They were easy to compute and easy to fool: two images with the same colour histogram can have nothing in common.

### The classical pipeline: local features, then aggregated codes

The next generation matched *local* features. SIFT (Lowe, ICCV 1999, IJCV 2004) detects blob-like keypoints across scales, assigns each a dominant orientation, and describes a 16×16 neighbourhood as a 4×4 grid of 8-bin gradient histograms: 128 numbers, invariant to scale and rotation, robust to moderate illumination change. Matching is nearest-neighbour distance, with Lowe's ratio test: accept a match only if the nearest neighbour is closer than 0.8 times the second nearest. That test removed 90% of false matches while discarding less than 5% of correct ones, and the SIFT patent expired in 2020.

Raw keypoint matches are too many and too local for search. The fix borrowed from text search: cluster descriptors into **visual words** and treat an image as a bag of them, then use an inverted index with tf-idf weights (Sivic & Zisserman, *Video Google*, 2003). One image becomes one sparse vector; a query becomes a short posting-list intersection.

Bag-of-words throws away where each word was and how much each word mattered. Two encoders fixed that:

- **Fisher vectors** (Perronnin & Dance, 2007): fit a Gaussian mixture to descriptors, and describe an image by the gradient of the log-likelihood of its descriptors with respect to the mixture parameters. For a GMM with K components and d-dimensional descriptors the vector has about 2Kd dimensions: mean and variance directions for every component.
- **VLAD** (Jégou et al., 2010): assign each descriptor to its nearest centroids, and store the summed residual `x − c_i` for each cluster. Dimension is K×d, simpler than a Fisher vector, and with power normalization and L2 normalization it matched or beat fisher vectors at the same size.

Both produce a single vector per image, often tens of thousands of dimensions. The survey *Aggregating local image descriptors into compact codes* (Jégou, Perronnin, Douze, Sánchez, Pérez, Schmid, TPAMI 2012) is the clean comparison of bag-of-words, VLAD and Fisher vectors, and shows that once you compress them with product quantization, all three are competitive and the simpler codes win at small sizes.

### Compressing vectors: product quantization

A 128-dimensional float32 vector is 512 bytes. A billion of them is 512 GB, which does not fit in RAM and barely fits on disk. **Product quantization** (PQ; Jégou, Douze, Schmid, TPAMI 2011) solves this by splitting a D-dimensional vector into m subvectors and quantizing each subvector separately against its own small codebook of (usually) 256 centroids. Each subvector becomes one byte: the id of its nearest centroid. The stored vector is m bytes instead of 4D.

For D=128 and m=4 (32 dimensions per subvector), that is 4 bytes instead of 512: a 128× reduction. The common m=16 setting (8 dimensions per subvector) gives 16 bytes, still a 32× reduction. Distances are still usable because at query time you precompute, for each subvector of the query, the distance to all 256 centroids of that subvector's codebook. A database vector's distance is then the sum of m table lookups. This is **asymmetric distance computation** (ADC): the query stays exact, only the database is quantized.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Product quantization: a 128-dimensional float32 vector is 512 bytes. Split it into 4 subvectors of 32 dimensions. Each subvector is matched to the nearest of 256 centroids in its own codebook and stored as one byte, so the whole vector becomes 4 bytes. At query time the query is split the same way, and distances to all centroids are precomputed into small tables, so one distance is 4 table lookups summed.">
<defs><marker id="d289c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One vector, 128 dims</text>
<rect class="bx" x="20" y="34" width="64" height="28"/><text class="mono s" x="52" y="53" text-anchor="middle">0–31</text>
<rect class="bx" x="84" y="34" width="64" height="28"/><text class="mono s" x="116" y="53" text-anchor="middle">32–63</text>
<rect class="bx" x="148" y="34" width="64" height="28"/><text class="mono s" x="180" y="53" text-anchor="middle">64–95</text>
<rect class="bx" x="212" y="34" width="64" height="28"/><text class="mono s" x="244" y="53" text-anchor="middle">96–127</text>
<text class="s m" x="286" y="53">float32 → 512 bytes</text>
<path class="la" d="M52,62 V84" marker-end="url(#d289c)"/>
<path class="la" d="M116,62 V84" marker-end="url(#d289c)"/>
<path class="la" d="M180,62 V84" marker-end="url(#d289c)"/>
<path class="la" d="M244,62 V84" marker-end="url(#d289c)"/>
<rect class="bxa" x="20" y="86" width="64" height="34"/><text class="s" x="52" y="107" text-anchor="middle">bank 1</text>
<rect class="bxa" x="84" y="86" width="64" height="34"/><text class="s" x="116" y="107" text-anchor="middle">bank 2</text>
<rect class="bxa" x="148" y="86" width="64" height="34"/><text class="s" x="180" y="107" text-anchor="middle">bank 3</text>
<rect class="bxa" x="212" y="86" width="64" height="34"/><text class="s" x="244" y="107" text-anchor="middle">bank 4</text>
<text class="s m" x="286" y="107">256 centroids each</text>
<path class="lo" d="M52,120 V142" marker-end="url(#d289c)"/>
<path class="lo" d="M116,120 V142" marker-end="url(#d289c)"/>
<path class="lo" d="M180,120 V142" marker-end="url(#d289c)"/>
<path class="lo" d="M244,120 V142" marker-end="url(#d289c)"/>
<rect class="bxo" x="20" y="144" width="64" height="28"/><text class="mono s" x="52" y="163" text-anchor="middle">id 17</text>
<rect class="bxo" x="84" y="144" width="64" height="28"/><text class="mono s" x="116" y="163" text-anchor="middle">id 201</text>
<rect class="bxo" x="148" y="144" width="64" height="28"/><text class="mono s" x="180" y="163" text-anchor="middle">id 3</text>
<rect class="bxo" x="212" y="144" width="64" height="28"/><text class="mono s" x="244" y="163" text-anchor="middle">id 88</text>
<text class="s ok" x="286" y="163">4 bytes total → 128× smaller</text>
<line class="gr" x1="20" y1="190" x2="460" y2="190"/>
<text class="h" x="20" y="214">Query time: lookup tables</text>
<text class="s" x="20" y="236">query split the same way:</text>
<text class="s" x="20" y="254">distance to all 256 centroids is precomputed</text>
<text class="s" x="20" y="272">one database distance = 4 table reads, summed</text>
<rect class="bx" x="330" y="222" width="130" height="26"/><text class="s" x="395" y="239" text-anchor="middle">T1 + T2 + T3 + T4</text>
<path class="lo" d="M330,235 H312" marker-end="url(#d289c)"/>
<text class="s ok" x="304" y="239" text-anchor="end">ADC</text>
</svg>
<figcaption>Splitting a vector into subvectors lets each piece be quantized to one byte; the price is approximation, the payoff is a 128× smaller index with table-lookup distances.</figcaption>
</figure>

### Deep embeddings and metric learning

The switch to deep learning replaced hand-built descriptors with features from a CNN or ViT. Raw classification features are a decent start, but they were trained to separate categories, not to make *similar* things close. **Metric learning** adds a loss that shapes the space directly:

- **Contrastive loss** on pairs: pull positives together, push negatives apart, but only until they are a margin away.
- **Triplet loss**: `L = max(d(a,p) − d(a,n) + margin, 0)`. FaceNet (Schroff et al., CVPR 2015) made this famous: a 128-dimensional face embedding trained with online triplet mining, 99.63% on LFW and a 30% error reduction over the previous best. The hard part is mining triplets that are neither trivially satisfied nor impossible; random triplets give almost no gradient.
- **Classification with a margin**: ArcFace (Deng et al., CVPR 2019) normalizes both embeddings and class weights to unit length, so the logit becomes a cosine, and adds an angular margin to the correct class before softmax. The result is tighter clusters per identity than plain softmax.

The foundation-model era changed the starting point again. CLIP (Radford et al., 2021) trained an image encoder and a text encoder contrastively on 400 million image-text pairs; the image embedding is strong enough that zero-shot ImageNet matches the original ResNet-50, on 30+ benchmark datasets. DINOv2 (Oquab et al., 2023) trained a 1B-parameter ViT with self-supervision only, then distilled it into smaller models that surpass OpenCLIP on most benchmarks. For a new retrieval system the practical recipe is usually: start from a foundation model, add a small metric-learning head on your own pairs, then index.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Triplet loss in embedding space. Anchor and positive are the same animal; negative is another. Before training the negative is closer than the positive, so the loss is positive and pushes and pulls. After training the positive is inside the margin circle and the negative outside, so the loss is zero.">
<text class="h" x="20" y="24">Before training</text>
<text class="h" x="260" y="24">After training</text>
<circle class="bxa" cx="100" cy="130" r="10"/><text class="s ac" x="100" y="112" text-anchor="middle">anchor</text>
<circle class="bxo" cx="160" cy="92" r="8"/><text class="s ok" x="176" y="86">positive</text>
<circle class="bxw" cx="132" cy="170" r="8"/><text class="s wa" x="146" y="188">negative</text>
<line class="lo dash" x1="108" y1="123" x2="153" y2="97"/>
<line class="lw dash" x1="105" y1="137" x2="126" y2="162"/>
<text class="s wa" x="20" y="232">negative closer than positive:</text>
<text class="s wa" x="20" y="250">loss &gt; 0 → push and pull</text>
<line class="gr" x1="240" y1="12" x2="240" y2="250"/>
<circle class="bxa" cx="340" cy="140" r="10"/><text class="s ac" x="340" y="122" text-anchor="middle">anchor</text>
<circle class="bxo" cx="362" cy="156" r="8"/><text class="s ok" x="376" y="170">positive</text>
<circle class="gr dash" cx="340" cy="140" r="48" fill="none"/>
<text class="s m" x="340" y="86" text-anchor="middle">margin</text>
<circle class="bxw" cx="430" cy="86" r="8"/><text class="s wa" x="430" y="70" text-anchor="middle">negative</text>
<text class="s ok" x="280" y="232">positive inside margin,</text>
<text class="s ok" x="280" y="250">negative outside: loss = 0</text>
<text class="mono s" x="20" y="282">L = max(d(a,p) − d(a,n) + margin, 0)</text>
</svg>
<figcaption>Triplet loss pulls the same identity together and pushes others out until the negative is at least a margin farther than the positive.</figcaption>
</figure>

### The index: from exact scan to ANN

With unit-length embeddings, cosine similarity is a dot product, and top-k retrieval is a matrix-vector product followed by a partial sort. Exact search costs O(N·D) per query. For a million 512-d vectors that is already 500M multiply-adds; for a billion it is 500G, too slow for interactive use.

Approximate nearest neighbour (ANN) indexes trade a little recall for orders of magnitude of speed:

- **IVF (inverted file)**: k-means the database into `nlist` cells; at query time scan only the `nprobe` nearest cells. Cuts N to a small fraction.
- **PQ / IVF-PQ**: the compressed codes from above; distances by lookup table. The index fits in memory.
- **HNSW** (Malkov & Yashunin, TPAMI 2018): a multi-layer proximity graph. Greedy descent starts at the top layer, where edges are long, and drops to denser layers as it gets close. The hierarchy gives logarithmic scaling with a tunable `efSearch` that trades recall for latency.
- **LSH**: the classic hashing approach (Indyk & Motwani, STOC 1998), still useful but usually beaten by graph and quantization methods.
- **GPU FAISS**: Faiss (Johnson, Douze, Jégou, 2017) implements brute force, IVF, PQ and graph search on GPU. Its k-selection kernel runs at up to 55% of theoretical peak, 8.5× faster than the prior GPU state of the art; it built a kNN graph over 95 million YFCC100M images in 35 minutes and over 1 billion vectors in under 12 hours on 4 Maxwell Titan X cards.

The engineering choice is a three-way trade between **recall@k**, **latency**, and **memory**. A useful rule: measure the recall of your ANN against exact search on a sample before trusting it. An index that returns 80% of the true top-10 can look fine in a demo and fail badly in production.

### Ranking and evaluation

A single embedding is rarely the final answer. Common second-stage tricks:

- **Query expansion**: average the query with the top results, and search again (αQE; Chum et al., ICCV 2007).
- **Geometric verification**: match local features between the query and each candidate and keep only candidates that agree on a homography (RANSAC), as in Philbin et al., CVPR 2007.
- **Re-ranking**: a cross-encoder or a bigger model scores the top-100 pairs jointly; too slow for the whole database, fine for 100.
- **Metadata filters**: restrict by species, date, camera, or price before the vector search.

Evaluation uses the standard IR measures: **Recall@K** (is a true match in the top K?), **mAP** (mean average precision over all queries), and for production also latency, index size, and freshness. One trap is worth remembering: Recall@K depends on the number of classes in the dataset, so it is not comparable across datasets with different class counts (Zhdanov & Karpukhin, 2023). Always report the dataset and the gallery size.

### Production notes

Real visual search systems at Pinterest (Jing et al., KDD 2015) and eBay (Yang et al., KDD 2017) make the same points: a single forward pass per image, a compact signature for the index, and a hard budget on latency. Practical gotchas:

- **Normalize once, everywhere.** Cosine similarity assumes unit vectors. Mixing normalized and unnormalized vectors silently changes the ranking.
- **Version the embedding model with the index.** Re-embedding the gallery after a model change is mandatory; querying a new model against an old index returns garbage.
- **ANN recall is a product feature.** Log the exact-vs-ANN gap on a sample, not just the offline benchmark.
- **Negatives matter more than architecture.** Curated hard negatives usually beat a fancier backbone trained on random negatives.

## Image super-resolution

### The problem is ill-posed

Given a low-resolution image, produce a high-resolution one. The catch is that the map from high to low resolution throws information away. If the degradation is a blur, a downsample by 4, and noise, then many different high-resolution images produce the same low-resolution observation. Super-resolution is therefore not "recovery"; it is *selection of a plausible explanation*. Explorable Super Resolution (Bahat & Michaeli, CVPR 2020) makes this explicit: there are infinitely many plausible reconstructions, and they can differ in texture, detail, and even semantics. Its use cases include medical imaging and forensics, precisely because the choice matters there.

The standard forward model is

`LR = (HR ⊗ k) ↓s + n`

with a blur kernel `k`, a scale factor `s`, and noise `n`. Classical methods assume `k` is known (usually bicubic). Real cameras do not cooperate: motion blur, sensor noise, compression, and the camera's own optics all stack up. **Blind SR** tries to estimate the kernel, or be robust to it, instead of assuming it (Gu et al., *Iterative Kernel Correction*, CVPR 2019).

### Before deep learning

Three families of classical methods:

1. **Interpolation**: nearest, bilinear, bicubic. Fast, no new detail, but a strong baseline that early papers had to beat.
2. **Multi-image SR**: several shifted low-res frames of the same scene carry sub-pixel information. If the images are aliased and shifted, the high-frequency content is folded into the low-frequency band, and the shifts let you unmix it. This is the frequency-domain idea behind Irani & Peleg (1990) and the classic review by Park, Park & Kang (2003).
3. **Example-based**: learn a mapping from low-res patches to high-res patches from an external database, via sparse coding (Yang et al., 2010) or patch recurrence within the same image (Glasner, Bagon, Irani, ICCV 2009). This is the direct ancestor of today's neural methods: it also *invents* detail from a prior.

### Deep regression: SRCNN to EDSR

SRCNN (Dong, Loy, He, Tang, ECCV 2014) was the first clean end-to-end CNN for SR: three convolutional layers that take a bicubic-upscaled image and output the high-res estimate. Its authors also showed that sparse-coding SR can be written as a deep CNN, which is why the architecture felt inevitable rather than arbitrary. It was small, fast, and beat the classical methods on PSNR.

The following years added depth and residuals: VDSR (Kim et al., CVPR 2016) with 20 layers and residual learning, EDSR (Lim et al., CVPRW 2017) with residual blocks and no batch normalization, and many variants. Trained with L1 or L2 loss, these models optimize distortion, and distortion means PSNR/SSIM. They are excellent at that, and they produce smooth images, because the average of many plausible high-res images is blurry.

### Perception vs distortion: the GAN turn

SRGAN (Ledig et al., CVPR 2017) made the tradeoff explicit. It keeps a content loss but adds an adversarial loss: a discriminator tries to tell generated high-res images from real ones, so the generator is pushed towards the manifold of natural images. It was the first framework to infer photo-realistic 4× natural images, and its MOS test showed that humans preferred the GAN output over distortion-optimized methods even though its PSNR was lower.

ESRGAN (Wang et al., ECCVW 2018) improved all three parts: the RRDB block without batch normalization, a relativistic discriminator that predicts relative realness, and a perceptual loss computed on features *before* activation. It won its region of the PIRM2018-SR challenge.

Real-ESRGAN (Wang et al., ICCVW 2021) attacked the data assumption. Instead of clean bicubic downsampling, it simulates a **high-order degradation** pipeline: blur, resize, noise, JPEG compression, repeated several times, plus ringing and overshoot artifacts, and trains with a U-Net discriminator with spectral normalization. Pure synthetic data, much better behaviour on real phone photos.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Top: the degradation model, a high-resolution image goes through blur, downsampling by 4, and noise to give a low-resolution image. Bottom: the inverse is one-to-many, the same low-resolution input could become a sharp deer, a blurred deer, or a deer with the wrong spot pattern, and only one is true.">
<defs><marker id="d289d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="d289e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Forward (known, easy): degradation</text>
<rect class="bxo" x="20" y="38" width="90" height="38" rx="4"/><text class="s" x="65" y="54" text-anchor="middle">HR</text><text class="mono s m" x="65" y="68" text-anchor="middle">256×256</text>
<path class="ln" d="M110,57 H132" marker-end="url(#d289d)"/>
<rect class="bx" x="134" y="38" width="76" height="38" rx="4"/><text class="s" x="172" y="61" text-anchor="middle">blur k</text>
<path class="ln" d="M210,57 H232" marker-end="url(#d289d)"/>
<rect class="bx" x="234" y="38" width="76" height="38" rx="4"/><text class="s" x="272" y="61" text-anchor="middle">↓ 4</text>
<path class="ln" d="M310,57 H332" marker-end="url(#d289d)"/>
<rect class="bx" x="334" y="38" width="70" height="38" rx="4"/><text class="s" x="369" y="61" text-anchor="middle">+ noise</text>
<path class="ln" d="M404,57 H426" marker-end="url(#d289d)"/>
<rect class="bxw" x="428" y="38" width="32" height="38" rx="4"/><text class="s" x="444" y="61" text-anchor="middle">LR</text>
<line class="gr" x1="20" y1="158" x2="460" y2="158"/>
<text class="h" x="20" y="182">Inverse (ill-posed): many explanations</text>
<text class="s m" x="20" y="202">given the same LR:</text>
<path class="la" d="M165,218 H120 V242" marker-end="url(#d289e)"/>
<path class="la" d="M165,218 H240 V242" marker-end="url(#d289e)"/>
<path class="la" d="M165,218 H375 V242" marker-end="url(#d289e)"/>
<rect class="bxo" x="70" y="244" width="100" height="34" rx="4"/><text class="s" x="120" y="265" text-anchor="middle">sharp, right</text>
<rect class="bxw" x="190" y="244" width="100" height="34" rx="4"/><text class="s" x="240" y="265" text-anchor="middle">blurry, safe</text>
<rect class="bxw" x="310" y="244" width="130" height="34" rx="4"/><text class="s" x="375" y="265" text-anchor="middle">sharp, wrong spots</text>
<text class="s m" x="20" y="296">All three give the same LR. Pixels cannot say which is true.</text>
</svg>
<figcaption>The forward model is many-to-one, so the inverse has many answers; a good SR model picks a plausible one, not the true one.</figcaption>
</figure>

### Transformers and diffusion

SwinIR (Liang et al., ICCVW 2021) brought the Swin Transformer to restoration: window attention, shifted windows, residual Swin blocks. It improved over CNN state of the art by up to 0.14–0.45 dB while using up to 67% fewer parameters. HAT (Chen et al., CVPR 2023) added channel attention and overlapping cross-attention and reported more than 1 dB over the previous best, which shows how much room the "activate more input pixels" idea had.

Diffusion models reframed SR as conditional generation. SR3 (Saharia et al., 2021) starts from Gaussian noise and denoises it conditioned on the low-res image, with a U-Net trained at many noise levels. On 8× face SR it reached a fool rate close to 50% against human judges, while GANs did not exceed 34%. It can also be cascaded with a class-conditional generator for competitive FID. Modern upscalers (Stable Diffusion-based, SUPIR) follow the same recipe with a stronger prior and text guidance.

### Metrics

Three families, and they disagree by design:

- **PSNR** = 10·log10(MAX² / MSE), in decibels. For 8-bit images MAX is 255. Typical lossy-compression values are 30–50 dB. It is cheap, fully referenced, and correlates poorly with human judgement.
- **SSIM** (Wang et al., IEEE TIP 2004): compares local luminance, contrast, and structure, in [0, 1]. Closer to perception than PSNR, still a shallow function.
- **LPIPS** (Zhang et al., CVPR 2018): distance between deep features of two images, calibrated on human similarity judgements. Deep features from many architectures beat PSNR and SSIM by large margins; the effect held across supervised, self-supervised, and unsupervised features.
- **No-reference** metrics (NIQE, MANIQA) and **human MOS** complete the set. Every metric is a proxy for a use case; state which one you optimize.

### The perception-distortion tradeoff

Blau & Michaeli (CVPR 2018) proved that distortion and perceptual quality are inherently at odds: as mean distortion decreases, the probability that a human or an optimal discriminator can tell the output from a real image must increase. The theorem holds for *any* distortion measure, not just PSNR. GANs are a principled way to approach the bound. The practical consequence is that "better" is undefined until you say whether you want fidelity or realism.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A tradeoff curve: the x axis is distortion (lower is better), the y axis is perceptual quality (higher is better). MSE-trained models sit at low distortion but low perceptual quality. GAN and diffusion models move up and right along the Pareto front, gaining realism while losing PSNR. The region above the curve is unreachable.">
<defs><marker id="d289f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<line class="ln" x1="60" y1="250" x2="440" y2="250" marker-end="url(#d289f)"/>
<line class="ln" x1="60" y1="250" x2="60" y2="40" marker-end="url(#d289f)"/>
<text class="s" x="250" y="278" text-anchor="middle">distortion (MSE, lower →)</text>
<text class="s" x="24" y="150" text-anchor="middle" transform="rotate(-90 24 150)">perceptual quality (higher →)</text>
<path class="la" d="M100,210 C170,150 260,100 400,66"/>
<text class="s ac" x="110" y="70">achievable frontier</text>
<circle class="bxa" cx="110" cy="206" r="6"/><text class="s" x="122" y="210">MSE-trained: safe and blurry</text>
<circle class="bxo" cx="240" cy="112" r="6"/><text class="s" x="252" y="132">GAN: sharp, lower PSNR</text>
<circle class="bxw" cx="370" cy="72" r="6"/><text class="s" x="300" y="60">diffusion: most realistic</text>
<text class="s m" x="250" y="180">above the curve: unreachable</text>
<text class="s m" x="250" y="198">below: wasteful</text>
</svg>
<figcaption>Moving along the curve trades distortion for realism; the theorem says you cannot improve both at once.</figcaption>
</figure>

### Hallucination and trust

Generative SR does not recover detail; it samples detail that is consistent with the low-res input and the training prior. Sometimes that sample is right. Sometimes it invents a spot pattern, a face, or a vessel. Hallucination Score (Ren et al., 2025) makes the point that these errors are not well characterized by existing fidelity or no-reference metrics and are orthogonal to both; it uses a multimodal LLM to score hallucinated elements and finds the score aligns with human judgement.

This matters most where images are evidence:

- **Medical imaging**: a hallucinated lesion or a smoothed-away one changes a diagnosis. The super-resolution article on Wikipedia states the same concern plainly.
- **Forensics**: inventing a tattoo or a face feature is fabricating evidence.
- **Identification**: re-identifying an animal or a person from an SR output can flip the answer.

The rule that survives all the papers: **do measurement and identification on the raw image, use SR for display and human inspection.** If you must run SR before a downstream model, evaluate the downstream model on SR outputs, not only on the clean benchmark.

### Deployment

Practical SR is often about tiling and speed more than architecture. Large images are processed in overlapping tiles to fit memory; tile boundaries need blending or seams show. Half precision, ONNX/TensorRT, and quantization (even binarized residual blocks, as in Ma et al., 2018) buy real speed at modest quality cost. Real-time upscalers in games (NVIDIA DLSS, AMD FSR, Intel XeSS) are a different point on the tradeoff: they use motion vectors and temporal history, not a single frame.

## Where the two meet

The tasks look unrelated but share machinery:

- **Reference-based SR** is retrieval plus generation: find a high-res reference of the same scene or object, then transfer its texture. C2-Matching (Jiang et al., CVPR 2021) reports over 1 dB on CUFED5 by matching across transformation and resolution gaps. The retrieval quality bounds the SR quality.
- **LPIPS is an embedding metric.** The same deep features that make a good perceptual loss make a good retrieval descriptor; both rely on the geometry of a learned representation.
- **Both fail quietly.** A retrieval system returns a plausible list even when nothing matches. An SR model returns a plausible image even when the detail is invented. Neither error shows up as an exception, which is why evaluation and a stated use case matter more here than in classification.

## Recall

1. Why is Recall@K not comparable across two retrieval datasets with different numbers of classes?
2. What does product quantization store per database vector, and where does its speed come from?
3. Why can a super-resolution model with higher PSNR look worse to a human?
4. When is super-resolution unsafe to put before an identification step?
5. What does a hard negative do for a triplet loss?

<details><summary>Answers</summary>

1. Recall@K is the chance a true match lands in the top K, and that chance depends on how many distractors share the query's class. More classes means more distractors and lower Recall@K for the same dataset, the point made by Zhdanov & Karpukhin (2023); compare systems on the same dataset and gallery size.
2. With m subvectors and 256 centroids each, it stores m bytes: one centroid id per subvector, instead of 4D bytes of floats. Distances come from precomputed query-to-centroid tables, so scoring a vector is m lookups summed (ADC).
3. PSNR is a distortion measure, and the minimum-distortion solution is the average of plausible high-res images, which is blurry. Perceptual quality and distortion are provably at odds (Blau & Michaeli), so a sharper GAN or diffusion output can win with humans while losing on PSNR.
4. When the answer depends on a detail the low-res image does not contain: individual identity, a lesion, a licence plate, a forensic mark. The model can invent exactly that detail, and the downstream model has no way to know it is invented.
5. It supplies a triplet that is not yet satisfied: the negative is close to the anchor, so the loss is positive and the gradient actually moves the embedding. Easy negatives give zero loss and waste the step.

</details>

## Sources

- Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, IJCV 2004. https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf
- Sivic & Zisserman, *Video Google*, ICCV 2003. https://www.robots.ox.ac.uk/~vgg/publications/2003/Sivic03/sivic03.pdf
- Jégou, Perronnin, Douze, Sánchez, Pérez, Schmid, *Aggregating local image descriptors into compact codes*, TPAMI 2012. https://arxiv.org/abs/1202.1558 (see also https://lear.inrialpes.fr/pubs/2012/JPDSP12/)
- Jégou, Douze, Schmid, *Product quantization for nearest neighbor search*, TPAMI 2011. https://doi.org/10.1109/TPAMI.2010.57
- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using HNSW graphs*, TPAMI 2018. https://arxiv.org/abs/1603.09320
- Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs*, 2017. https://arxiv.org/abs/1702.08734
- Schroff, Kalenichenko, Philbin, *FaceNet*, CVPR 2015. https://arxiv.org/abs/1503.03832
- Deng, Guo, Xue, Zafeiriou, *ArcFace*, CVPR 2019. https://arxiv.org/abs/1801.07698
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), 2021. https://arxiv.org/abs/2103.00020
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023. https://arxiv.org/abs/2304.07193
- Jing et al., *Visual Search at Pinterest*, KDD 2015. https://arxiv.org/abs/1505.07647
- Yang et al., *Visual Search at eBay*, KDD 2017. https://arxiv.org/abs/1706.03154
- Zhdanov & Karpukhin, *Catching Image Retrieval Generalization*, 2023. https://arxiv.org/abs/2306.13357
- Dong, Loy, He, Tang, *Image Super-Resolution Using Deep Convolutional Networks*, 2014. https://arxiv.org/abs/1501.00092
- Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a GAN* (SRGAN), CVPR 2017. https://arxiv.org/abs/1609.04802
- Wang et al., *ESRGAN*, ECCVW 2018. https://arxiv.org/abs/1809.00219
- Wang et al., *Real-ESRGAN*, ICCVW 2021. https://arxiv.org/abs/2107.10833
- Liang et al., *SwinIR*, ICCVW 2021. https://arxiv.org/abs/2108.10257
- Chen et al., *Activating More Pixels in Image Super-Resolution Transformer* (HAT), CVPR 2023. https://arxiv.org/abs/2205.04437
- Saharia et al., *Image Super-Resolution via Iterative Refinement* (SR3), 2021. https://arxiv.org/abs/2104.07636
- Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS), CVPR 2018. https://arxiv.org/abs/1801.03924
- Blau & Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018. https://arxiv.org/abs/1711.06077
- Bahat & Michaeli, *Explorable Super Resolution*, CVPR 2020. https://arxiv.org/abs/1912.01839
- Ren et al., *Hallucination Score*, 2025. https://arxiv.org/abs/2507.14367
- Jiang et al., *Robust Reference-based Super-Resolution via C2-Matching*, CVPR 2021. https://arxiv.org/abs/2106.01863
- Gu, Lu, Zuo, Dong, *Blind Super-Resolution With Iterative Kernel Correction*, CVPR 2019. https://arxiv.org/abs/1904.03377
- Wikipedia, *Scale-invariant feature transform*, *Content-based image retrieval*, *Super-resolution imaging*, *Peak signal-to-noise ratio* (accessed 2026-12-22).
