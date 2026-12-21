# 262 — The Running Thread: Building a Photo Organizer

**Part:** 07 Computer Vision > Backbones — the Architecture Lineage
**Status:** done
**Started:** 2026-12-22
**Method:** Primary papers, datasets and platform docs → notes → this thread

## The product

Take the most ordinary vision product there is: a photo organizer for your camera roll. It has to do six jobs.

1. **Ingest** every file: JPEG, HEIC, PNG, screenshots, videos, with their EXIF.
2. **Drop duplicates**: the same photo copied three times, a re-encoded version, a burst of near-identical frames.
3. **Judge quality**: sharp or blurry, well exposed or not, which frame of the burst is the keeper.
4. **Label** what is in a photo: beach, dog, pasta, birthday, passport.
5. **Group faces**: the same person across ten years, without ever naming them yourself.
6. **Search and make albums**: "dog on the beach", "Sofia 2019", "best of the trip", by text or by example.

Four constraints shape every design choice. It runs on a phone, not a data centre. You have no labels for your own life. The library is private, so uploading everything is the wrong default. And it grows: 50,000 photos today, a million later.

Here is the thesis of this whole section, stated once. Every one of those six jobs starts with the same operation:

> photo → vector

The part that does that is the **backbone**. The lineage from LeNet to ConvNeXt to ViT is the story of making that one function better, deeper, cheaper and eventually label-free. Each architecture is a fix for a measured problem, and each fix buys the organizer something specific.

## The pipeline

<figure class="dg">
<svg viewBox="0 0 400 480" role="img" aria-label="One photo goes down a pipeline: a HEIC file with EXIF, decode and rotate, resize to 224 by 224 by 3, backbone producing a vector of D floats, L2 normalize, ANN index, then top-k results for albums and search.">
<defs><marker id="p262a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One photo through the organizer</text>
<rect class="bx" x="20" y="40" width="360" height="36" rx="5"/>
<text x="200" y="63" text-anchor="middle">IMG_4242.HEIC + EXIF</text>
<path class="ln" d="M200,76 V96" marker-end="url(#p262a)"/>
<text class="s m" x="210" y="92">orientation 6 → rotate 90°</text>
<rect class="bx" x="20" y="96" width="360" height="36" rx="5"/>
<text x="200" y="119" text-anchor="middle">decode + orient</text>
<path class="ln" d="M200,132 V152" marker-end="url(#p262a)"/>
<text class="s m" x="210" y="148">H × W × 3</text>
<rect class="bx" x="20" y="152" width="360" height="36" rx="5"/>
<text x="200" y="175" text-anchor="middle">resize / centre crop</text>
<path class="ln" d="M200,188 V208" marker-end="url(#p262a)"/>
<text class="s m" x="210" y="204">224 × 224 × 3</text>
<rect class="bxa" x="20" y="208" width="360" height="50" rx="5"/>
<text class="h" x="200" y="230" text-anchor="middle">backbone</text>
<text class="s" x="200" y="247" text-anchor="middle">conv stages → pooled features</text>
<path class="ln" d="M200,258 V278" marker-end="url(#p262a)"/>
<text class="s m" x="210" y="274">D = 1280</text>
<rect class="bx" x="20" y="278" width="360" height="36" rx="5"/>
<text x="200" y="301" text-anchor="middle">L2-normalize</text>
<path class="ln" d="M200,314 V334" marker-end="url(#p262a)"/>
<text class="s m" x="210" y="330">unit vector, D floats</text>
<rect class="bxo" x="20" y="334" width="360" height="40" rx="5"/>
<text x="200" y="359" text-anchor="middle">ANN index (HNSW / IVF)</text>
<path class="ln" d="M200,374 V394" marker-end="url(#p262a)"/>
<rect class="bx" x="20" y="394" width="360" height="36" rx="5"/>
<text x="200" y="417" text-anchor="middle">top-k → albums, search, clusters</text>
<text class="s m" x="20" y="458">Every job below reads this same vector.</text>
</svg>
<figcaption>The expensive step is the backbone; everything after it is small. The shapes are the ones that matter: a 12 MP photo becomes a 224×224×3 tensor, then a vector of D floats.</figcaption>
</figure>

The shape arithmetic is the whole budget argument. A 12 MP photo is about 12.2 million pixels. A 224×224 crop is 50,176. That is 243× fewer numbers for the backbone to look at, and it is why a model trained on 224×224 ImageNet crops is usable on a 4032×3024 phone photo: you resize first, and the model never sees the full resolution.

The decode is not free, though. You cannot resize before you decode, but a JPEG decoder can decode at a reduced scale directly (Pillow exposes this as `draft()`), which avoids materialising the full 12 MP array just to throw 99% of it away. For HEIC you need libheif behind Pillow or libvips; for video frames, FFmpeg. That ingest layer is unglamorous and it is where most real organizer bugs live.

## The backbone contract

A backbone is not a classifier. It is a function from an image tensor to a feature tensor. The classifier is a small head bolted on top, and the head is the part you throw away.

<figure class="dg">
<svg viewBox="0 0 400 340" role="img" aria-label="A photo enters one shared backbone, which fans out into four heads: scene labels with 1000 logits, a quality score, a face embedding of 512 dimensions, and a search vector of D floats. The trunk is frozen and each head is trained separately.">
<defs><marker id="p262b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">One trunk, many heads</text>
<rect class="bxa" x="140" y="40" width="120" height="32" rx="5"/>
<text x="200" y="61" text-anchor="middle">photo</text>
<path class="ln" d="M200,72 V94" marker-end="url(#p262b)"/>
<rect class="bxa" x="110" y="94" width="180" height="48" rx="5"/>
<text class="h" x="200" y="115" text-anchor="middle">backbone</text>
<text class="s" x="200" y="132" text-anchor="middle">shared features</text>
<path class="ln" d="M200,142 V152 H104 V160" marker-end="url(#p262b)"/>
<path class="ln" d="M200,142 V152 H296 V160" marker-end="url(#p262b)"/>
<path class="ln" d="M200,142 V224 H104 V232" marker-end="url(#p262b)"/>
<path class="ln" d="M200,142 V224 H296 V232" marker-end="url(#p262b)"/>
<rect class="bx" x="16" y="160" width="176" height="52" rx="5"/>
<text x="104" y="181" text-anchor="middle">scene labels</text>
<text class="s m" x="104" y="199" text-anchor="middle">1000 logits</text>
<rect class="bx" x="208" y="160" width="176" height="52" rx="5"/>
<text x="296" y="181" text-anchor="middle">quality</text>
<text class="s m" x="296" y="199" text-anchor="middle">1 score</text>
<rect class="bx" x="16" y="232" width="176" height="52" rx="5"/>
<text x="104" y="253" text-anchor="middle">face embedding</text>
<text class="s m" x="104" y="271" text-anchor="middle">512-D</text>
<rect class="bx" x="208" y="232" width="176" height="52" rx="5"/>
<text x="296" y="253" text-anchor="middle">search vector</text>
<text class="s m" x="296" y="271" text-anchor="middle">D floats</text>
<text class="s m" x="20" y="315">Freeze the trunk, train a head.</text>
</svg>
<figcaption>The same features feed labels, quality, faces and search. A 1000-way classifier is just one head; the vector underneath it is the reusable asset.</figcaption>
</figure>

This contract explains two architectural moments that otherwise look like details.

**Global average pooling.** GoogLeNet replaced the giant fully connected stack with a global average pool over the last feature map. That turned the network's output from "1000 logits" into "a vector you can keep". The classifier became a single linear layer on top of a compact descriptor. Every modern backbone does this.

**Transfer.** Once the output is a vector, you can freeze the trunk and train a tiny head on your own data: your family, your dog, your apartment. The features transfer because early layers learn edges and textures, middle layers learn parts, and late layers learn objects and scenes. The organizer only needs the last vector; the lineage is the story of making that vector more useful.

## The lineage, era by era

Each architecture below is presented as: the measured problem, the fix, and what the organizer got from it.

Before 2012, the organizer's search would have been built from SIFT keypoints and a bag-of-visual-words index: hand-designed descriptors, then a nearest-neighbour lookup. The backbone replaces that entire hand-engineered stack with one learned function, which is why the lineage matters to a product and not just to a benchmark.

### 1998: LeNet-5, the template

[LeNet-5](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf) reads a 32×32 grayscale image through C1 (6 maps, 5×5 conv), S2 (2×2 subsample), C3 (16 maps), S4, C5 (120), F6 (84), output (10). About 60,000 trainable parameters. It was built to read handwritten digits and cheques, and it established the grammar every later CNN speaks: local receptive fields, shared weights, subsampling, and a fully connected classifier at the end.

**For the organizer:** in 1998 it can read the digits printed on a photo, not the photo. But the grammar is the point: convolution is the only layer that knows pixels are arranged in space.

### 2012: AlexNet, scale

[AlexNet](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) is 60 million parameters and eight layers, trained on two GTX 580 GPUs with 3 GB each because it did not fit on one. It won ILSVRC 2012 with 15.3% top-5 error, 10.8 points ahead of the runner-up. ReLU made deep nets train fast, dropout and augmentation fought overfitting.

**For the organizer:** for the first time "dog vs food vs person" is plausible on real photos. But 60M weights are 240 MB in fp32, it needs a GPU, and it is a single-label classifier. Nothing about that fits in a 2012 phone. It proved the task was learnable; it did not make it shippable.

### 2014: VGG and GoogLeNet, depth and width

[VGG](https://arxiv.org/abs/1409.1556) made a deliberate aesthetic choice: only 3×3 convolutions, stacked, with channels doubling every stage. VGG-16 is 138M parameters. Two 3×3 convs have the receptive field of one 5×5 but fewer weights and an extra nonlinearity. The VGG ensemble reached 7.3% top-5 on the ILSVRC test set, and a two-model ensemble 6.8%.

[GoogLeNet](https://arxiv.org/abs/1409.4842) went the other way: 22 layers with parameters, 6.67% top-5, and 12× fewer parameters than AlexNet. Its Inception module runs 1×1, 3×3, 5×5 and pooling branches in parallel and concatenates them; 1×1 convolutions shrink channels before the expensive 3×3 and 5×5. Global average pooling replaced the big FC stack. Auxiliary classifiers kept gradients alive mid-network.

**For the organizer:** VGG gave the world a generic feature extractor: its conv stack transferred to everything, at the cost of 138M parameters. GoogLeNet gave two things the organizer still uses. Multi-scale branches help when a pet fills the frame in one photo and is a speck in another. And global average pooling is what turns a classifier into an embedding machine.

### 2015: ResNet, the shortcut

The [ResNet](https://arxiv.org/abs/1512.03385) paper names a problem that is not overfitting and not vanishing gradients: the **degradation problem**. A 56-layer plain network has *higher training error* than a 20-layer one. Deeper is harder to optimize even when it could represent at least as much.

The fix is to learn a residual function: `y = F(x) + x`, with an identity shortcut. The network only has to learn the *change* from the identity, which is easy to push toward zero. ResNet-152 won ILSVRC 2015 with 3.57% top-5 (ensemble). ResNet-50 is roughly 26M parameters and 4.1 GFLOPs, and it stayed the default trunk in detection and segmentation code for years.

**For the organizer:** depth is what gives a hierarchy: edges → textures → parts → objects → scenes. ResNet made depth trainable and its features transfer better than VGG's at a fraction of the cost. The shortcut also became the structural basis for detection necks (FPN), segmentation skips (U-Net) and every transformer block that followed.

### 2017: DenseNet and SE, reuse and attention

[DenseNet](https://arxiv.org/abs/1608.06993) concatenates every layer's output into the input of every later layer, with a growth rate of `k = 32` new channels per layer. DenseNet-201 has 20M parameters and matches a ResNet-101 with more than 40M. The argument is feature reuse: no layer has to relearn what an earlier layer already found.

[Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507) adds a tiny block that pools each channel to one number, runs it through two FC layers, and rescales the channels by the result. SE-ResNet-50 is 3.87 GFLOPs, only 0.26% more than ResNet-50, and it won ILSVRC 2017 with a 2.251% top-5 error.

**For the organizer:** DenseNet helps when your own dataset is tiny (your family, not ImageNet), because features are reused rather than relearned. SE is cheap channel attention: "this photo is a portrait, so pay attention to the face-like channels" is exactly the kind of decision it learns.

One more plug-in from this era: [deformable convolutions](https://arxiv.org/abs/1703.06211) learn an offset for each sampling point, so the kernel can follow a curved edge or a moving pet instead of a fixed grid. That is the same idea as SE, one level down: let the network decide *where* and *what* to look at.

### 2017–2018: MobileNet, onto the phone

[MobileNet](https://arxiv.org/abs/1704.04861) factorises a standard convolution into a depthwise convolution (one filter per input channel) followed by a 1×1 pointwise convolution. For a 3×3 kernel the cost drops by roughly `1/N + 1/9`, about 8–9× when the output has many channels. The paper's headline: 4.2M parameters, 569M mult-adds, 70.6% top-1, versus 29.3M, 4866M and 71.7% for a standard conv net of similar design. Width and resolution multipliers then let you dial the model to the device.

[MobileNetV2](https://arxiv.org/abs/1801.04381) noticed that depthwise layers are cheap but memory-bound, and that ReLU destroys information in low-dimensional bottlenecks. Its inverted residual expands channels with a 1×1, does the depthwise conv in the wide space, and projects back linearly, with the shortcut joining the thin ends. Result: 72.0% top-1 with 3.4M parameters and 300M mult-adds.

[SqueezeNet](https://arxiv.org/abs/1602.07360) got AlexNet-level accuracy with 50× fewer parameters and under 0.5 MB after quantization. [ShuffleNet](https://arxiv.org/abs/1707.01083) added group pointwise convolutions plus a channel shuffle to mix groups.

**For the organizer:** this is the era where the product becomes possible on the device. 8.5× fewer mult-adds for 1.1 points of accuracy is the trade the phone forced. Every "tag your photos while you sleep, nothing uploaded" feature rests on this line of work.

### 2019: EfficientNet, scale all three dimensions

[EfficientNet](https://arxiv.org/abs/1905.11946) asked what happens if you scale depth, width *and* resolution together with a compound coefficient: `d = α^φ`, `w = β^φ`, `r = γ^φ`, subject to `α · β² · γ² ≈ 2`. The baseline B0 reaches 77.1% top-1 with 5.3M parameters and 0.39B FLOPs, against ResNet-50's 76.0% at 26M and 4.1B. B7 reaches 84.3% at 66M parameters and 600×600 input.

**For the organizer:** you have a compute budget per photo and a ladder of devices. Compound scaling gives the best accuracy per FLOP, and the B0…B7 family lets one codebase serve a watch, a phone and a server.

### 2020–2022: ViT, DeiT, Swin, ConvNeXt

[ViT](https://arxiv.org/abs/2010.11929) cut the image into 16×16 patches, embedded each patch as a token, added position embeddings, and ran a plain transformer encoder with a `[CLS]` token. ViT-B is 86M parameters, L 307M, H 632M. Trained on JFT-300M, ViT-H/14 reached 88.55% top-1 on ImageNet; trained on ImageNet alone it underperformed comparable CNNs. The inductive bias of convolution (locality, translation equivariance) is worth a lot of data, and the transformer has less of it.

[DeiT](https://arxiv.org/abs/2012.12877) showed you do not need JFT-300M: strong augmentation plus distillation from a conv teacher got an 86M ViT to 83.1% with no external data, and up to 85.2% distilled.

[Swin](https://arxiv.org/abs/2103.14030) brought the conv hierarchy back: local attention windows, shifted between blocks so information crosses windows, and stages that downsample. Cost becomes linear in image size, which matters at 12 MP.

[ConvNeXt](https://arxiv.org/abs/2201.03545) took a ResNet and modernised it with the ViT era's tricks: 7×7 depthwise convolutions, inverted bottlenecks, GELU, LayerNorm, fewer activations and norms. ConvNeXt-T/S/B/L reach 82.1/83.1/83.8/84.3% top-1 at 29/50/89/198M parameters, and 87.8% with ImageNet-22K pre-training. It is a pure CNN that matches transformers.

**For the organizer:** ViT says "one architecture for every modality, if you have the data". DeiT says "you can fine-tune it on your own". Swin says "you can afford high resolution". ConvNeXt says "you don't have to give up convolution's deployment simplicity". All four are relevant depending on whether the model runs on the phone or the server.

### 2021+: foundation models, label-free and promptable

[CLIP](https://arxiv.org/abs/2103.00020) trained an image encoder and a text encoder contrastively on 400M image-text pairs. Zero-shot, it matches the original ResNet-50 on ImageNet without seeing a single ImageNet training example. The text encoder turns a sentence into a vector in the same space as the photo.

[DINOv2](https://arxiv.org/abs/2304.07193) trained self-supervised ViTs (a 1B-parameter ViT-g on the curated LVD-142M dataset) and distilled them into small models that beat OpenCLIP features on many benchmarks without any labels.

[SAM](https://arxiv.org/abs/2304.02643) trained a promptable segmenter on 11M images and 1B+ masks: click a point or draw a box, get a mask. [SAM 2](https://arxiv.org/abs/2408.00714) extends it to video.

**For the organizer:** these are the end of the arc for a personal library. CLIP means "dog on the beach" works without ever training a dog classifier. DINOv2 means your unlabeled library can be clustered by visual similarity alone. SAM means "tap the dog" is a mask, not a bounding box. None of them needs your labels, which is exactly the constraint the organizer started with.

## The organizer's jobs, one by one

Now put the lineage to work. Each job below names the smallest model that does it and the number that decides the design.

### Ingest

Read EXIF before pixels. `DateTimeOriginal` is the shooting time; the file's mtime is when it was copied and is often wrong. `Orientation` has 8 possible values, and ignoring it means every portrait is sideways to the hash, the face detector and the classifier. EXIF also carries GPS, camera model, lens, ISO and exposure, which are free features for albums and quality.

HEIC is the format you cannot skip: Apple adopted HEIF in 2017, Android 10 in 2019, and a HEIC photo is about half the size of an equivalent-quality JPEG. Decode with Pillow + libheif, libvips for throughput, FFmpeg for video. Then resize once and cache the 224×224 tensor; never re-decode for each head.

### Dedupe

Three levels, three tools.

- **Exact:** SHA-256 of the file bytes. Same file copied twice → identical hash. Re-encoded → different.
- **Near:** a perceptual hash. `average_hash` thresholds an 8×8 grayscale image at its mean; `dhash` compares adjacent pixels in a 9×8 grid; `phash` keeps the low-frequency 8×8 DCT coefficients; `whash` uses wavelets. At the default `hash_size=8` each is a 64-bit value, and similarity is the Hamming distance (XOR + popcount), typically with a cutoff around 5–10. [ImageHash](https://github.com/JohannesBuchner/imagehash) implements all of them.
- **Semantic:** a backbone embedding and cosine distance, for the burst that has the same subject but a different crop, and for "same scene, different exposure".

The index matters at scale. A 64-bit hash can be banded (LSH) or searched by multi-index hashing; 50,000 hashes is a trivial brute force (50k XORs per query). A 512-D embedding is the opposite: a k-d tree degenerates to a linear scan in high dimensions, so use HNSW or IVF instead.

Always orient and resize *before* hashing. A 90° rotation changes every pixel and every hash.

### Quality

- **Blur:** convolve the grayscale image with the Laplacian and take the variance. Sharp edges give a wide spread of responses; blur gives a small one. Threshold is domain-dependent; PyImageSearch's default is 100 on 8-bit grayscale.
- **Exposure:** fraction of pixels clipped at 0 or 255, plus histogram spread.
- **Aesthetics:** [NIMA](https://arxiv.org/abs/1709.05424) predicts a 10-bin distribution over human scores 1–10 and trains with an Earth Mover's distance loss, which keeps the ordinal information a plain classifier throws away. Rank a burst by the mean of the distribution.

Do not delete on these scores. Rank, and let the user keep the last word. A blurry photo of a grandparent is worth more than a sharp photo of a wall.

### Labels

ImageNet's 1000 classes (about 1.2M training images) cover objects, not "beach sunset". The [Places](https://arxiv.org/abs/1610.02055) database made 10M scene photographs with scene categories; a scene head plus an object head covers both "where" and "what".

Two design choices matter more than the backbone here:

- **Multi-label, not softmax.** A photo is beach + dog + people + sunset at once. Use independent sigmoids per tag, or keep the shared embedding and score tags separately.
- **The long tail is personal.** "My dog", "my kitchen", "my colleague" are not in ImageNet. Use the backbone embedding and a few-shot head trained on a handful of your own photos, or a zero-shot text query with CLIP.

### Faces

The standard chain is detect → align → embed → cluster.

1. **Detect and align.** [MTCNN](https://arxiv.org/abs/1604.02878) runs three cascaded networks (P-Net, R-Net, O-Net) that propose boxes, refine them and output five landmarks. Align the face to a canonical crop before embedding; alignment is worth more than a bigger model.
2. **Embed.** [FaceNet](https://arxiv.org/abs/1503.03832) learned a 128-D Euclidean embedding with a triplet loss and reached 99.63% on LFW. [ArcFace](https://arxiv.org/abs/1801.07698) adds an angular margin to the softmax and produces 512-D features; its ResNet-50 embedding model is 160 MB and runs at 8.9 ms per face on a GPU.
3. **Cluster.** Faces are a density problem: one person has 10,000 photos, a wedding guest has 3. DBSCAN with a cosine threshold is the standard first cut; HDBSCAN handles the varying density better. The classic failure is single-linkage chaining: A is close to B and B to C, but A is not close to C, and transitive closure merges everybody into one blob. Use density, or add must-link/cannot-link constraints ("these are the same person", "these are not").
4. **Name once.** Store a cluster label, propagate it to new photos by nearest cluster, and re-cluster only when the user corrects you.

Faces are biometric data. Keep the embeddings on the device, encrypt them, and never upload them by default.

### Search and albums

- **Embeddings.** D = 384–1280 floats, L2-normalized, cosine similarity = dot product.
- **Index.** [FAISS](https://arxiv.org/abs/1702.08734) showed GPU-built billion-scale indexes; it connects 1B vectors in under 12 hours on 4 Maxwell Titan X GPUs. [HNSW](https://arxiv.org/abs/1603.09320) builds a multilayer proximity graph and descends greedily from the top layer: logarithmic-ish search, with `M` (neighbours) and `efSearch` (candidate list) as the recall/latency knobs.
- **Text.** CLIP's text encoder maps "dog on the beach" into the same space as the photo embeddings. A query is then just another vector search.
- **Albums.** Cluster the embeddings (HDBSCAN), or group by time and place first (that is what a "moment" is), then name the cluster. Auto-albums work best when they are dense *and* diverse: ten nearly identical shots of one birthday are one album, not ten.

Shipping organizers already do much of this. Google Photos searches People, Places and Things, groups faces (humans and pets) and surfaces Memories; it shares 15 GB across Google services and caps "compressed" uploads at 16 MP/1080p ([Google Photos](https://en.wikipedia.org/wiki/Google_Photos)). Apple Photos builds collections by people, pets, locations and events, and its search accepts sentences like "Me with ice cream" ([Apple Photos](https://en.wikipedia.org/wiki/Apple_Photos)).

### On-device

The runtime decides which backbone you can ship. [Core ML](https://developer.apple.com/documentation/coreml) on Apple platforms, [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite) on Android and edge, [ONNX](https://onnx.ai/) when you need one graph to run anywhere.

Do the memory arithmetic before choosing. 4.2M MobileNet parameters are 16.8 MB in fp32 and 4.2 MB in int8. AlexNet's 60M would be 240 MB in fp32, which is why 2012 did not ship. At batch 1 on a phone you are latency-bound and often memory-bandwidth-bound, not FLOP-bound; depthwise convolutions have low arithmetic intensity, which is why mobile architectures are built around them and why the same model can be faster on one phone than another with the same peak FLOPS.

## Two pieces of arithmetic

### Why depthwise separable is ~9× cheaper

A standard convolution with kernel `Dk×Dk`, `M` input channels, `N` output channels and `Df×Df` output spatial size costs `Dk·Dk·M·N·Df·Df` multiply-adds. Splitting it into a depthwise conv (`Dk·Dk·M·Df·Df`) and a pointwise 1×1 (`M·N·Df·Df`) gives the ratio:

`(Dk²·M·Df² + M·N·Df²) / (Dk²·M·N·Df²) = 1/N + 1/Dk²`

For a 3×3 kernel that is `1/N + 1/9`: with 512 output channels, about 0.113, i.e. 8.8× fewer multiply-adds.

<figure class="dg">
<svg viewBox="0 0 420 340" role="img" aria-label="Comparing a standard 3 by 3 convolution and a depthwise separable one on a 14 by 14 by 512 layer. Standard: 462 million multiply-adds. Separable: 0.9 million depthwise plus 51.4 million pointwise equals 52.3 million, 8.8 times fewer.">
<defs><marker id="p262c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Depthwise separable: 462M → 52M</text>
<text class="s m" x="20" y="52">standard 3×3 conv, 512 → 512, 14×14</text>
<rect class="bx" x="20" y="64" width="100" height="34" rx="4"/>
<text class="s mono" x="70" y="85" text-anchor="middle">14×14×512</text>
<path class="ln" d="M120,81 H150" marker-end="url(#p262c)"/>
<rect class="bxa" x="150" y="64" width="120" height="34" rx="4"/>
<text x="210" y="85" text-anchor="middle">3×3 conv</text>
<path class="ln" d="M270,81 H300" marker-end="url(#p262c)"/>
<rect class="bx" x="300" y="64" width="100" height="34" rx="4"/>
<text class="s mono" x="350" y="85" text-anchor="middle">14×14×512</text>
<text class="s mono" x="20" y="118">9 · 512 · 512 · 196 = 462M MACs</text>
<path class="gr" d="M20,136 H400"/>
<text class="s m" x="20" y="158">depthwise separable</text>
<rect class="bx" x="16" y="180" width="78" height="34" rx="4"/>
<text class="s mono" x="55" y="201" text-anchor="middle">14×14×512</text>
<path class="ln" d="M94,197 H110" marker-end="url(#p262c)"/>
<rect class="bxo" x="110" y="180" width="86" height="34" rx="4"/>
<text class="s" x="153" y="201" text-anchor="middle">3×3 DW</text>
<path class="ln" d="M196,197 H212" marker-end="url(#p262c)"/>
<rect class="bx" x="212" y="180" width="78" height="34" rx="4"/>
<text class="s mono" x="251" y="201" text-anchor="middle">14×14×512</text>
<path class="ln" d="M290,197 H306" marker-end="url(#p262c)"/>
<rect class="bxo" x="306" y="180" width="86" height="34" rx="4"/>
<text class="s" x="349" y="201" text-anchor="middle">1×1 PW</text>
<text class="s mono" x="20" y="240">DW: 9 · 512 · 196 = 0.9M</text>
<text class="s mono" x="20" y="260">PW: 512 · 512 · 196 = 51.4M</text>
<text class="s mono ok" x="20" y="280">total 52.3M → 8.8× fewer</text>
<text class="s m" x="20" y="308">ratio = 1/N + 1/Dk² = 1/512 + 1/9 ≈ 0.113</text>
</svg>
<figcaption>The pointwise 1×1 is now the expensive part: at large N the ratio approaches 1/9, and you cannot go below it with a 3×3 kernel.</figcaption>
</figure>

These are the exact numbers from MobileNet's Table 4 for one internal layer (`DK=3, M=512, N=512, DF=14`): 462M for the standard conv, 52.3M for the separable pair. Across the whole network the measured trade was 4866M → 569M MACs and 71.7% → 70.6% top-1.

### How many vectors can you search?

Memory first. One embedding is `D × 4` bytes in fp32:

- 50,000 photos × 384 floats × 4 B = **76.8 MB**. Fits in memory; exact cosine search is 19.2M multiply-adds per query, milliseconds on a phone.
- 1,000,000,000 photos × 512 floats × 4 B = **2.05 TB**. No longer fits, and brute force is 512 billion multiply-adds per query.

<figure class="dg">
<svg viewBox="0 0 400 330" role="img" aria-label="Two regimes. A personal library of 50,000 photos at 384 dimensions takes 76.8 megabytes, so exact brute-force search is fine. A billion vectors at 512 dimensions takes 2 terabytes, so an approximate index like HNSW or IVF is required.">
<text class="h" x="20" y="24">How many vectors can you search?</text>
<text class="s m" x="20" y="52">personal library: exact search is fine</text>
<rect class="bx" x="20" y="64" width="12" height="10"/>
<rect class="bx" x="36" y="64" width="12" height="10"/>
<rect class="bx" x="52" y="64" width="12" height="10"/>
<rect class="bx" x="68" y="64" width="12" height="10"/>
<rect class="bx" x="84" y="64" width="12" height="10"/>
<rect class="bx" x="100" y="64" width="12" height="10"/>
<rect class="bx" x="116" y="64" width="12" height="10"/>
<rect class="bx" x="132" y="64" width="12" height="10"/>
<rect class="bx" x="20" y="80" width="12" height="10"/>
<rect class="bx" x="36" y="80" width="12" height="10"/>
<rect class="bx" x="52" y="80" width="12" height="10"/>
<rect class="bx" x="68" y="80" width="12" height="10"/>
<rect class="bx" x="84" y="80" width="12" height="10"/>
<rect class="bx" x="100" y="80" width="12" height="10"/>
<rect class="bx" x="116" y="80" width="12" height="10"/>
<rect class="bx" x="132" y="80" width="12" height="10"/>
<rect class="bx" x="20" y="96" width="12" height="10"/>
<rect class="bx" x="36" y="96" width="12" height="10"/>
<rect class="bx" x="52" y="96" width="12" height="10"/>
<rect class="bx" x="68" y="96" width="12" height="10"/>
<rect class="bx" x="84" y="96" width="12" height="10"/>
<rect class="bx" x="100" y="96" width="12" height="10"/>
<rect class="bx" x="116" y="96" width="12" height="10"/>
<rect class="bx" x="132" y="96" width="12" height="10"/>
<text class="s m" x="156" y="76">50,000 × 384 floats</text>
<text class="s mono" x="156" y="96">= 76.8 MB</text>
<text class="s mono" x="20" y="128">query: 50,000 · 384 = 19.2M MACs</text>
<text class="s m" x="20" y="148">fits in RAM; brute force takes milliseconds</text>
<path class="gr" d="M20,168 H380"/>
<text class="s m" x="20" y="196">web-scale library: you need an index</text>
<path class="gr dash" d="M20,214 H160"/>
<circle class="fa" cx="40" cy="214" r="4"/>
<circle class="fa" cx="100" cy="214" r="4"/>
<circle class="fa" cx="150" cy="214" r="4"/>
<path class="gr dash" d="M20,244 H160"/>
<circle class="fa" cx="30" cy="244" r="4"/>
<circle class="fa" cx="70" cy="244" r="4"/>
<circle class="fa" cx="110" cy="244" r="4"/>
<circle class="fa" cx="150" cy="244" r="4"/>
<path class="gr dash" d="M20,274 H160"/>
<circle class="fa" cx="25" cy="274" r="4"/>
<circle class="fa" cx="50" cy="274" r="4"/>
<circle class="fa" cx="80" cy="274" r="4"/>
<circle class="fa" cx="110" cy="274" r="4"/>
<circle class="fa" cx="140" cy="274" r="4"/>
<circle class="fa" cx="155" cy="274" r="4"/>
<path class="gr" d="M40,214 V244"/>
<path class="gr" d="M100,214 V244"/>
<path class="gr" d="M150,214 V244"/>
<path class="gr" d="M70,244 V274"/>
<path class="gr" d="M110,244 V274"/>
<path class="gr" d="M150,244 V274"/>
<text class="s mono" x="176" y="220">1B × 512 × 4 B</text>
<text class="s mono" x="176" y="240">= 2.05 TB</text>
<text class="s m" x="176" y="262">HNSW: log-ish hops</text>
<text class="s m" x="176" y="282">IVF: probe a few cells</text>
<text class="s mono" x="20" y="312">brute force: 512B MACs per query</text>
</svg>
<figcaption>The same distance, two regimes: under a few million vectors exact search is the simplest correct answer; past that, the index is the product.</figcaption>
</figure>

That is why the retrieval half of the organizer is its own engineering problem. HNSW gives you a recall knob; IVF gives you a `nprobe` knob; metadata filters (person, date, place) often beat both by shrinking the candidate set first.

## The full timeline, compact

<figure class="dg">
<svg viewBox="0 0 400 520" role="img" aria-label="Timeline from 1998 to 2023. LeNet-5 1998, AlexNet 2012, VGG and GoogLeNet 2014, ResNet 2015, DenseNet MobileNet and SE 2017, MobileNetV2 2018, EfficientNet 2019, ViT and DeiT 2020, Swin 2021, ConvNeXt 2022, DINOv2 and SAM 2023.">
<text class="h" x="20" y="24">1998 → 2023: what each era solved</text>
<path class="gr" d="M70,50 V470"/>
<text class="s m" x="56" y="69" text-anchor="end">1998</text>
<circle class="fa" cx="70" cy="64" r="4"/>
<text x="84" y="64">LeNet-5</text>
<text class="s m" x="84" y="79">conv → pool → conv → pool → FC</text>
<text class="s m" x="56" y="107" text-anchor="end">2012</text>
<circle class="fa" cx="70" cy="102" r="4"/>
<text x="84" y="102">AlexNet</text>
<text class="s m" x="84" y="117">ReLU, dropout, two GPUs</text>
<text class="s m" x="56" y="145" text-anchor="end">2014</text>
<circle class="fa" cx="70" cy="140" r="4"/>
<text x="84" y="140">VGG + GoogLeNet</text>
<text class="s m" x="84" y="155">3×3 stacks; 1×1 bottlenecks</text>
<text class="s m" x="56" y="183" text-anchor="end">2015</text>
<circle class="fa" cx="70" cy="178" r="4"/>
<text x="84" y="178">ResNet</text>
<text class="s m" x="84" y="193">identity shortcuts, 152 layers</text>
<text class="s m" x="56" y="221" text-anchor="end">2017</text>
<circle class="fa" cx="70" cy="216" r="4"/>
<text x="84" y="216">DenseNet, MobileNet, SE</text>
<text class="s m" x="84" y="231">concat; depthwise; attention</text>
<text class="s m" x="56" y="259" text-anchor="end">2018</text>
<circle class="fa" cx="70" cy="254" r="4"/>
<text x="84" y="254">MobileNetV2</text>
<text class="s m" x="84" y="269">inverted residual, linear bottleneck</text>
<text class="s m" x="56" y="297" text-anchor="end">2019</text>
<circle class="fa" cx="70" cy="292" r="4"/>
<text x="84" y="292">EfficientNet</text>
<text class="s m" x="84" y="307">compound scaling of depth, width, res</text>
<text class="s m" x="56" y="335" text-anchor="end">2020</text>
<circle class="fa" cx="70" cy="330" r="4"/>
<text x="84" y="330">ViT + DeiT</text>
<text class="s m" x="84" y="345">patches + attention; distillation</text>
<text class="s m" x="56" y="373" text-anchor="end">2021</text>
<circle class="fa" cx="70" cy="368" r="4"/>
<text x="84" y="368">Swin</text>
<text class="s m" x="84" y="383">hierarchy, shifted windows</text>
<text class="s m" x="56" y="411" text-anchor="end">2022</text>
<circle class="fa" cx="70" cy="406" r="4"/>
<text x="84" y="406">ConvNeXt</text>
<text class="s m" x="84" y="421">CNN modernised with ViT tricks</text>
<text class="s m" x="56" y="449" text-anchor="end">2023</text>
<circle class="fo" cx="70" cy="444" r="4"/>
<text x="84" y="444">DINOv2 + SAM</text>
<text class="s m" x="84" y="459">label-free features; promptable masks</text>
</svg>
<figcaption>One row per era, not per paper. Topic 263 expands this into the full timeline and the family tree.</figcaption>
</figure>

| Era | Representative architecture | The problem it solved | What the organizer got |
| --- | --- | --- | --- |
| 1998 | LeNet-5 | Can a network read pixels at all? | The conv-pool-FC template |
| 2012 | AlexNet | Scale + ReLU + dropout | Real-photo classification becomes possible |
| 2014 | VGG, GoogLeNet | Depth; multi-scale; efficiency | Transferable features; GAP embeddings |
| 2015 | ResNet | Degradation at depth | Very deep, trainable, reusable trunk |
| 2017 | DenseNet, MobileNet, SE | Reuse; phone compute; channel attention | On-device inference; cheap accuracy |
| 2018 | MobileNetV2 | Memory-bound depthwise; linear bottleneck | 72% at 300M MACs |
| 2019 | EfficientNet | Scaling all dimensions | Accuracy per FLOP ladder |
| 2020 | ViT, DeiT | Attention without inductive bias; data hunger | One architecture, fine-tunable |
| 2021 | Swin | Quadratic attention at high resolution | Hierarchical, linear-cost features |
| 2022 | ConvNeXt | Modernising the CNN | Transformer accuracy, CNN deployment |
| 2023 | DINOv2, SAM | Labels; segmentation prompts | Unlabeled features; one-click masks |

Topic 263 takes this table apart paper by paper. Here it is only the organizer's-eye view.

## The family tree in one paragraph

AlexNet's conv stack became VGG's uniform 3×3 blocks; ResNet added identity shortcuts to those blocks; DenseNet changed the aggregation from addition to concatenation; SE added channel attention to any block; ConvNeXt took the ResNet block and modernised it with ViT-era choices. In parallel, GoogLeNet's Inception modules led to Inception-v3/v4 and Inception-ResNet. ResNet then became the trunk of the detection and segmentation world (Faster R-CNN, RetinaNet, Mask R-CNN) and of the transformer hybrids. MobileNet's depthwise factorisation led to MobileNetV2 and, with neural architecture search and compound scaling, to EfficientNet. On the other side, ViT led to DeiT, Swin, CLIP, DINOv2 and SAM. FaceNet's metric-learning idea led to ArcFace. And the retrieval half has its own line: k-d trees → LSH → HNSW → FAISS.

## A small organizer in code

```python
import hashlib
from PIL import Image, ImageOps
import imagehash

def fingerprint(path, embed):
    im = Image.open(path)
    im.draft("RGB", (448, 448))                    # JPEG: decode at reduced scale
    im = ImageOps.exif_transpose(im).convert("RGB")
    return {
        "exact": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "near": imagehash.dhash(im),               # 64-bit; compare by Hamming
        "vector": embed(im.resize((224, 224))),    # backbone: photo -> D floats
    }

def similar(query, vectors, k=10):                 # vectors: L2-normalized rows
    scores = vectors @ query
    return scores.argsort()[-k:][::-1]
```

The whole organizer is that dictionary plus three indexes: a dict on `exact`, a banded index on `near`, and HNSW on `vector`.

## What the thread teaches

1. **Every architecture is a fix for a measured problem, not a style.** Degradation → shortcut. Parameter blowup → 1×1 bottlenecks and depthwise. Data hunger → distillation and self-supervision. If you cannot name the measurement, you cannot justify the block.
2. **The trunk is the asset; the heads are disposable.** The moment global average pooling replaced the FC stack, one backbone started serving many tasks. Collect embeddings once, train heads forever.
3. **Where it runs decides what it is.** 60M parameters was a GPU stunt in 2012, 4.2M shipped in 2017, 1B is a cloud service in 2023. The organizer needs the phone model and the server model, and they should share an embedding space.
4. **Accuracy is not the only axis.** Params, MACs, memory bandwidth, latency and privacy trade against each other. A 1.1-point drop for 8.5× fewer MACs is a bargain on a phone and a waste on a server.
5. **Retrieval is half the product.** A vector you cannot search is a souvenir. The index (HNSW/IVF) and the metadata filters are as important as the backbone.
6. **Labels were the bottleneck, and the arc ends by removing them.** CLIP learns from text, DINOv2 from the images themselves, SAM from masks it generated. The personal photo library is the ultimate unlabeled dataset; the last fifteen years of architecture work are what finally made it usable without a single label.

## Recall

1. Why did ResNet need shortcuts if vanishing gradients were not the problem?
2. What does the ratio `1/N + 1/Dk²` tell you about where depthwise separable convolutions stop helping?
3. Why is a k-d tree a bad index for 512-D face embeddings?
4. Why is global average pooling the moment a classifier becomes a backbone?
5. Why must you apply EXIF orientation before perceptual hashing?
6. What did MobileNet trade for 8.5× fewer multiply-adds, and was it worth it on a phone?
7. Why do face clusters chain together under single-linkage, and what do you use instead?

<details><summary>Answers</summary>

1. The measured problem was *degradation*: a 56-layer plain net had higher **training** error than a 20-layer one. That is an optimization problem, not overfitting or vanishing gradients. An identity shortcut makes the residual function easy to learn (push `F(x)` to zero and you get the identity), so depth stops hurting.
2. For a 3×3 kernel the ratio is `1/N + 1/9`. As `N` grows, the pointwise 1×1 term `1/N` vanishes and you approach 1/9: about 9× is the floor for 3×3. You cannot get below that with a separable factorization; you would need a cheaper spatial operator.
3. Exact high-dimensional search degenerates: a k-d tree prunes almost nothing at 512-D and ends up visiting most points, i.e. brute force with overhead. Use an approximate index built for high dimensions: HNSW, IVF, or LSH.
4. Global average pooling turns the last feature map into a compact vector instead of a huge FC layer. That vector can be reused as an embedding for any head, which is what makes transfer learning and multi-task organizers practical.
5. A rotated photo has different pixels, so its perceptual hash is completely different even though it is the same picture. Normalize orientation first, then resize and hash, or your duplicates will not match.
6. It traded 1.1 points of top-1 (71.7% → 70.6%) for 8.5× fewer MACs and 7× fewer parameters (29.3M → 4.2M). On a phone, yes: that is the difference between running and not running.
7. Single-linkage merges clusters transitively: if A is close to B and B to C, A and C end up together even when they are far apart. Use a density method (DBSCAN/HDBSCAN) or add must-link/cannot-link constraints from user feedback.

</details>

## Sources

**Architectures and training**
- LeNet-5, LeCun et al., 1998: http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf
- AlexNet, Krizhevsky et al., 2012: https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
- VGG: https://arxiv.org/abs/1409.1556
- GoogLeNet / Inception: https://arxiv.org/abs/1409.4842
- ResNet: https://arxiv.org/abs/1512.03385
- DenseNet: https://arxiv.org/abs/1608.06993
- Squeeze-and-Excitation: https://arxiv.org/abs/1709.01507
- MobileNet: https://arxiv.org/abs/1704.04861
- MobileNetV2: https://arxiv.org/abs/1801.04381
- ShuffleNet: https://arxiv.org/abs/1707.01083
- SqueezeNet: https://arxiv.org/abs/1602.07360
- EfficientNet: https://arxiv.org/abs/1905.11946
- ViT: https://arxiv.org/abs/2010.11929
- DeiT: https://arxiv.org/abs/2012.12877
- Swin: https://arxiv.org/abs/2103.14030
- ConvNeXt: https://arxiv.org/abs/2201.03545
- Deformable convolutions: https://arxiv.org/abs/1703.06211
- RegNet: https://arxiv.org/abs/2003.13678

**Representation and foundation models**
- CLIP: https://arxiv.org/abs/2103.00020
- DINOv2: https://arxiv.org/abs/2304.07193
- SAM: https://arxiv.org/abs/2304.02643
- SAM 2: https://arxiv.org/abs/2408.00714
- SimCLR: https://arxiv.org/abs/2002.05709
- MoCo: https://arxiv.org/abs/1911.05722
- BYOL: https://arxiv.org/abs/2006.07733
- MAE: https://arxiv.org/abs/2111.06377

**Faces, quality, retrieval**
- FaceNet: https://arxiv.org/abs/1503.03832
- ArcFace: https://arxiv.org/abs/1801.07698
- MTCNN: https://arxiv.org/abs/1604.02878
- NIMA: https://arxiv.org/abs/1709.05424
- HNSW: https://arxiv.org/abs/1603.09320
- FAISS: https://arxiv.org/abs/1702.08734
- ImageNet: https://arxiv.org/abs/1409.0575
- Places: https://arxiv.org/abs/1610.02055

**Systems, formats and product docs**
- EXIF: https://en.wikipedia.org/wiki/Exif
- HEIF: https://en.wikipedia.org/wiki/High_Efficiency_Image_File_Format
- Perceptual hashing: https://en.wikipedia.org/wiki/Perceptual_hashing
- ImageHash: https://github.com/JohannesBuchner/imagehash
- Pillow image formats: https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html
- ExifTool: https://exiftool.org/
- libvips: https://www.libvips.org/
- FFmpeg: https://www.ffmpeg.org/
- Blur detection (variance of Laplacian): https://pyimagesearch.com/2015/09/07/blur-detection-with-opencv/
- DBSCAN: https://en.wikipedia.org/wiki/DBSCAN
- HDBSCAN: https://hdbscan.readthedocs.io/en/latest/
- k-d tree: https://en.wikipedia.org/wiki/K-d_tree
- Locality-sensitive hashing: https://en.wikipedia.org/wiki/Locality-sensitive_hashing
- Approximate nearest neighbour: https://en.wikipedia.org/wiki/Approximate_nearest_neighbor_search
- Core ML: https://developer.apple.com/documentation/coreml
- LiteRT: https://ai.google.dev/edge/litert
- ONNX: https://onnx.ai/
- Google Photos: https://en.wikipedia.org/wiki/Google_Photos
- Apple Photos: https://en.wikipedia.org/wiki/Apple_Photos

## Related on BackpropBytes

- [Architecture Evolution](../notes/architecture-evolution.html) — the long read for this same section, with the full narrative of each architecture.
- [Computer Vision](../parts/07-computer-vision.html) — the whole part, including the syllabus for this section.
- Topic 263, *The Full Timeline*, expands the timeline and the family tree below this thread.
