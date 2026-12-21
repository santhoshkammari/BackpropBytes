# 271 — Two-stage lineage: R-CNN → Fast → Faster → Mask

**Part:** 07 Computer Vision > Object Detection
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The question the lineage answers

Detection asks *what* is in the image, *where* each thing is, and *how many* there are. A classifier returns one label; a detector must return a variable-length set of boxes. The two-stage family answers with one strategy: first narrow the image down to a few hundred candidate regions (propose), then look closely at each candidate (classify and refine).

R-CNN, Fast R-CNN, Faster R-CNN and Mask R-CNN are four versions of that same answer. Each paper removes one bottleneck from the previous one, and the sequence is best read as an exercise in deleting redundant work: 2,000 CNN passes become 1, hand-designed proposals become a learned network, and boxes become pixel masks.

## 1. Before R-CNN: sliding windows and region proposals

The oldest detector is a sliding window: put a classifier on every location at every scale. It is exhaustive and simple, and it has two costs. The number of windows is enormous, and most of them contain only background. A window also has a fixed shape, so an object with a different aspect ratio is either cut off or distorted.

OverFeat (Sermanet et al., ICLR 2014, arXiv:1312.6229) made the sliding window efficient inside a ConvNet. Its key trick is to turn the fully connected layers into 1×1 convolutions, so a single forward pass over a large image produces classification scores for all window positions at once. Multi-scale scanning then reuses the same network at several input sizes. OverFeat won the ILSVRC 2013 localization task and reached 24.3% mAP on ILSVRC 2013 detection after the competition.

Region proposals take the other route: instead of scoring every window, generate a short list of boxes that probably contain *some* object, whatever its class. Selective Search (Uijlings, van de Sande, Gevers, Smeulders; IJCV 2013) is the classic algorithm:

1. Over-segment the image into small regions (Felzenszwalb–Huttenlocher graph segmentation).
2. Greedily merge the two most similar neighbouring regions. Similarity mixes colour-histogram intersection, SIFT-like texture histograms, a size term (so small regions merge early and all scales get proposals), and a fill term (so regions that fit inside each other merge first).
3. Record the bounding box of every region formed along the way, until the whole image is one region.
4. Diversify: repeat in several colour spaces with different subsets of the similarity measures, and pool the boxes.

The result is a small, data-driven, class-independent set of locations: 99% recall with a mean average best overlap of 0.879 at 10,097 locations (Uijlings et al., 2013). R-CNN runs it in "fast mode" and keeps about 2,000 boxes per image. Selective Search costs about 2 seconds per image on CPU, which later becomes the dominant cost of Fast R-CNN (Ren et al., 2015, arXiv:1506.01497).

The trade is clear. Proposals spend the classifier's budget only on plausible places, but they are hand-designed, CPU-bound, and have a recall ceiling. R-CNN measured about 98% proposal recall on PASCAL but only 91.6% on ILSVRC2013 validation at IoU 0.5 (Girshick et al., arXiv:1311.2524).

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Left: a sliding window visits every position on a grid at several scales, about 200,000 windows, most of them background. Right: selective search groups pixels into regions and returns about 2,000 boxes with 99 percent recall. Both feed a classifier.">
<text class="h" x="20" y="22">Sliding window</text>
<rect class="bx" x="20" y="36" width="170" height="120"/>
<line class="gr" x1="20" y1="66" x2="190" y2="66"/>
<line class="gr" x1="20" y1="96" x2="190" y2="96"/>
<line class="gr" x1="20" y1="126" x2="190" y2="126"/>
<line class="gr" x1="48" y1="36" x2="48" y2="156"/>
<line class="gr" x1="76" y1="36" x2="76" y2="156"/>
<line class="gr" x1="104" y1="36" x2="104" y2="156"/>
<line class="gr" x1="132" y1="36" x2="132" y2="156"/>
<line class="gr" x1="160" y1="36" x2="160" y2="156"/>
<rect class="bxa" x="48" y="66" width="56" height="30"/>
<rect class="ln dash" x="76" y="96" width="56" height="30"/>
<rect class="ln dash" x="132" y="36" width="56" height="30"/>
<text class="s ac" x="76" y="86" text-anchor="middle">cat?</text>
<text class="s m" x="104" y="116" text-anchor="middle">dog?</text>
<text class="s m" x="160" y="56" text-anchor="middle">bg?</text>
<text class="s wa" x="20" y="180">≈200,000 windows</text>
<text class="s m" x="20" y="200">classify every position × scale</text>
<text class="s m" x="20" y="220">most are background</text>
<line class="gr" x1="232" y1="14" x2="232" y2="236"/>
<text class="h" x="252" y="22">Region proposals</text>
<rect class="bx" x="252" y="36" width="170" height="120"/>
<rect class="bxa" x="262" y="48" width="56" height="42"/>
<rect class="bxo" x="316" y="70" width="52" height="46"/>
<rect class="bxw" x="286" y="106" width="60" height="38"/>
<rect class="ln dash" x="258" y="44" width="64" height="50"/>
<rect class="ln dash" x="312" y="66" width="60" height="54"/>
<text class="s ac" x="290" y="74" text-anchor="middle">merge</text>
<text class="s ok" x="342" y="96" text-anchor="middle">merge</text>
<text class="s wa" x="316" y="128" text-anchor="middle">merge</text>
<text class="s ok" x="252" y="180">≈2,000 boxes</text>
<text class="s m" x="252" y="200">group pixels by colour, texture, size</text>
<text class="s m" x="252" y="220">99% recall, ~2 s on CPU</text>
</svg>
<figcaption>A sliding window scores everything; selective search merges pixels into a short list of likely boxes, so the classifier runs 100× fewer times.</figcaption>
</figure>

## 2. R-CNN: propose and classify

R-CNN (Girshick, Donahue, Darrell, Malik; CVPR 2014, arXiv:1311.2524) put a deep CNN behind the proposal idea. The pipeline has four steps:

1. Run Selective Search in fast mode → about 2,000 proposals.
2. Warp each proposal to 227×227 RGB, after dilating the box by 16 pixels so that context survives the warp.
3. Forward each warped crop through a CNN pre-trained on ImageNet (AlexNet in the paper, VGG16 later) and read the 4,096-d fc7 feature.
4. Score each class with a class-specific linear SVM, refine the box with a class-specific regressor, and apply non-maximum suppression per class.

Three training details explain the result:

- **Fine-tuning.** Replace the 1,000-way ImageNet head with an (N+1)-way detection head (N classes plus background). A proposal is positive for a class if it overlaps a ground-truth box by IoU ≥ 0.5, otherwise background. Each mini-batch draws 32 positive windows and 96 background windows, at learning rate 0.001. Fine-tuning adds about 8 mAP (Girshick et al., 2014).
- **SVMs, not the softmax.** The SVM stage uses different labels: positives are ground-truth boxes, negatives are proposals with IoU < 0.3 with every ground truth. The 0.3 threshold came from a grid search; using 0.5 lost 5 mAP and using 0 lost 4. Because negatives are enormous, the SVMs are trained with hard negative mining.
- **Box regression.** A ridge regressor per class refines proposals that overlap a ground truth by IoU ≥ 0.6. The regularisation weight is λ = 1000, chosen on validation. Targets are centre shifts divided by proposal width/height and log width/height ratios, so the correction is scale-invariant. It adds 3–4 mAP and mainly fixes mislocalisation.

The results were a jump: 53.7 mAP on VOC 2010 (against 35.1 for the UVA system using the same proposals, and 33.4 for deformable part models), and 53.3 mAP on VOC 2012, more than 30% relative above the previous best of 40.9 (Girshick et al., 2014). On the 200-class ILSVRC2013 detection set R-CNN reached 31.4 mAP against 24.3 for OverFeat. The point was proven: CNN features transfer to detection, and region-based search beats dense sliding windows at the time.

## 3. R-CNN analysis: the cost of looking 2,000 times

The accuracy was real; the engineering was not. The critique that Fast R-CNN (arXiv:1504.08083) makes explicit:

- **No feature sharing.** Each of about 2,000 proposals gets its own full CNN forward pass. With VGG16 that is 47 seconds per image at test time, and 84 GPU hours to train (Girshick, 2015). Even the AlexNet-era number is 13 s/image on GPU, 53 s on CPU for proposals plus features (Girshick et al., 2014).
- **Disk storage.** Features for every proposal are cached to disk: 2,000 × 4,096 floats per image, hundreds of gigabytes for VGG16 over the training set.
- **A multi-stage pipeline.** CNN fine-tuning, SVM training and box regression are separate stages with separate caches and hyperparameters. There is no single objective.
- **Warping.** Forcing every proposal to 227×227 throws away aspect ratio and stretches objects.
- **Fixed proposals.** Recall is capped by Selective Search; the detector cannot learn where to look.
- **Box-only output.** There is no per-pixel answer, only a rectangle.

The paper's own error analysis (using Hoiem et al.'s tool) found mislocalisation to be the dominant error mode, which is why box regression was added. The ablations also showed where the power came from: without fine-tuning, pool5 features already gave 44.2 mAP and fc6 gave 46.2; fine-tuning raised fc7 to 54.2, and box regression to 58.5 on VOC 2007 with AlexNet (Girshick et al., 2014). The convolutional layers, not the huge fully connected ones, carry most of the representation.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="R-CNN: selective search makes 2,000 crops, each is warped to 227 by 227, the CNN runs 2,000 times, then SVMs and box regressors run per class. Training 84 GPU hours, test 47 seconds per image with VGG16.">
<defs><marker id="t271a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="92" height="46" rx="5"/>
<text class="s" x="66" y="49" text-anchor="middle">Selective</text>
<text class="s" x="66" y="65" text-anchor="middle">Search</text>
<text class="s m" x="66" y="92" text-anchor="middle">2,000 boxes</text>
<rect class="bx" x="132" y="30" width="70" height="46" rx="5"/>
<text class="s" x="167" y="49" text-anchor="middle">warp</text>
<text class="s m" x="167" y="65" text-anchor="middle">227×227</text>
<rect class="bxw" x="222" y="30" width="86" height="46" rx="5"/>
<text class="s" x="265" y="49" text-anchor="middle">CNN × 2,000</text>
<text class="s wa" x="265" y="65" text-anchor="middle">one per crop</text>
<rect class="bx" x="328" y="30" width="60" height="46" rx="5"/>
<text class="s" x="358" y="49" text-anchor="middle">4096-d</text>
<text class="s m" x="358" y="65" text-anchor="middle">feature</text>
<rect class="bx" x="408" y="30" width="52" height="46" rx="5"/>
<text class="s" x="434" y="49" text-anchor="middle">SVM</text>
<text class="s m" x="434" y="65" text-anchor="middle">+ box</text>
<path class="ln" d="M112,53 H130" marker-end="url(#t271a)"/>
<path class="ln" d="M202,53 H220" marker-end="url(#t271a)"/>
<path class="ln" d="M308,53 H326" marker-end="url(#t271a)"/>
<path class="ln" d="M388,53 H406" marker-end="url(#t271a)"/>
<text class="h" x="20" y="130">Where the time goes (VGG16)</text>
<rect class="bxw" x="20" y="144" width="340" height="26"/>
<text class="s" x="190" y="162" text-anchor="middle">2,000 CNN forward passes</text>
<rect class="bx" x="364" y="144" width="96" height="26"/>
<text class="s" x="412" y="162" text-anchor="middle">SVM + reg</text>
<text class="s wa" x="20" y="192">47 s / image at test</text>
<text class="s wa" x="20" y="212">84 GPU hours to train</text>
<text class="s m" x="20" y="240">Features cached to disk: hundreds of GB for VGG16.</text>
<text class="s ok" x="20" y="260">Insight: CNN features beat HOG. Problem: 2,000× redundant.</text>
</svg>
<figcaption>Nearly all the time is the same convolution recomputed for 2,000 overlapping crops; that redundancy is what the next paper removes.</figcaption>
</figure>

## 4. Fast R-CNN: share the convolution

Fast R-CNN (Girshick, ICCV 2015, arXiv:1504.08083) keeps the proposals but changes everything after them:

- **One conv pass.** Run the convolutional layers once on the whole image to get a shared feature map.
- **RoI pooling.** Project each proposal onto that map and max-pool the region into a fixed H×W grid (7×7 for VGG16). Any proposal size gives the same output size, so the fully connected layers still work.
- **One network.** Each pooled RoI goes through FC layers and then two sibling outputs: a softmax over K+1 classes and 4K class-specific box offsets. The SVM and the separate regressor are gone.
- **One loss.** L = L_cls + λ·L_reg, with λ = 1 and smooth L1 for the box target. Background RoIs contribute only to the classification term.
- **Full backprop.** Gradients flow through RoI pooling into the convolutional layers, which SPP-net could not do. Hierarchical sampling (2 images, 128 RoIs, 64 per image, 25% positive at IoU ≥ 0.5) makes this affordable: RoIs from one image share the forward and backward pass.
- **Truncated SVD.** After training, compress fc6 (25,088×4,096, keep 1,024 singular values) and fc7 (4,096×4,096, keep 256). Each FC becomes two linear layers with no nonlinearity. Test time falls from 0.32 s to 0.22 s for a 0.3 mAP drop (66.9 → 66.6 on VOC 2007).

The accounting: training is 9× faster than R-CNN (84 h → 9.5 h), testing is 213× faster with SVD (47 s → 0.22 s), and VOC 2007 mAP is higher (66.9 vs 66.0 with VGG16). Against SPP-net it trains 3× and tests 10× faster with better accuracy (Girshick, 2015). The detection network itself runs in 0.3 s per image; the remaining cost is Selective Search, about 2 s of CPU time, roughly 90% of the total. The proposal stage is now the bottleneck.

## 5. Faster R-CNN: learn the proposals

Faster R-CNN (Ren, He, Girshick, Sun; NeurIPS 2015, arXiv:1506.01497) replaces Selective Search with a Region Proposal Network trained on the same features:

- **RPN.** A 3×3 convolution slides over the shared feature map (256-d for ZF, 512-d for VGG16), followed by two sibling 1×1 convolutions: one predicts 2k objectness scores, the other 4k box offsets, for k anchors at each position.
- **Anchors.** k = 9 reference boxes: 3 scales (128², 256², 512² pixels of area) × 3 aspect ratios (1:1, 1:2, 2:1). A 1,000×600 image has about 20,000 anchors; ignoring those crossing the border leaves about 6,000 for training.
- **Labels.** An anchor is positive if it has IoU > 0.7 with any ground-truth box or is the best anchor for one; negative if IoU < 0.3 with all; the rest are ignored. Each image samples 256 anchors with up to 1:1 positive:negative.
- **Loss.** Objectness log loss plus smooth L1 box loss on positives only, normalised by 256 and about 2,400 anchors, with λ = 10.
- **Proposal layer.** Decode the offsets, clip to the image, NMS at IoU 0.7, keep the top 2,000 for training and 300 for testing. The marginal cost is about 10 ms per image.

Training alternates in four steps: train the RPN, train Fast R-CNN on its proposals, reinitialise the RPN with the detector's shared layers, then fine-tune the detector's own layers. Approximate joint training merges the two losses and is 25–50% faster (Ren et al., 2015).

The numbers make the case. With VGG16 the whole pipeline runs at 5 fps (198 ms: 141 ms conv, 10 ms proposals, 47 ms region-wise), against 0.5 fps (1,830 ms) for Selective Search + Fast R-CNN; with ZF it reaches 17 fps. VOC 2007 mAP is 73.2 with 07+12 training, and VOC 2012 is 70.4. With the small ZF net, 300 learned proposals score 59.9 against 58.7 for 2,000 Selective Search boxes.

A later addition matters for everything downstream: Feature Pyramid Networks (Lin et al., CVPR 2017, arXiv:1612.03144) run the RPN and the second stage on a multi-scale pyramid P2–P5 (strides 4–32), built with a top-down path plus lateral 1×1 connections. Each RoI is pooled from the level matching its size. FPN raised COCO AP with Faster R-CNN from 31.6 to 33.9 on minival, and it is the backbone Mask R-CNN uses.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: Fast R-CNN runs the CNN once, still uses selective search for 2,000 proposals at about 2 seconds on CPU, pools each RoI to 7 by 7 and feeds class and box heads. Bottom: Faster R-CNN replaces selective search with an RPN on the same features, about 10 milliseconds, keeps 300 proposals, and shares everything end to end.">
<defs><marker id="t271b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Fast R-CNN</text>
<rect class="bxa" x="20" y="34" width="80" height="40" rx="5"/>
<text class="s" x="60" y="51" text-anchor="middle">CNN × 1</text>
<text class="s m" x="60" y="67" text-anchor="middle">whole image</text>
<rect class="bxw" x="120" y="34" width="96" height="40" rx="5"/>
<text class="s" x="168" y="51" text-anchor="middle">Selective Search</text>
<text class="s wa" x="168" y="67" text-anchor="middle">≈2 s CPU</text>
<rect class="bx" x="236" y="34" width="72" height="40" rx="5"/>
<text class="s" x="272" y="51" text-anchor="middle">RoI pool</text>
<text class="s m" x="272" y="67" text-anchor="middle">7×7</text>
<rect class="bx" x="328" y="34" width="132" height="40" rx="5"/>
<text class="s" x="394" y="51" text-anchor="middle">FC → class + box</text>
<text class="s m" x="394" y="67" text-anchor="middle">one joint loss</text>
<path class="ln" d="M100,54 H118" marker-end="url(#t271b)"/>
<path class="ln" d="M216,54 H234" marker-end="url(#t271b)"/>
<path class="ln" d="M308,54 H326" marker-end="url(#t271b)"/>
<text class="s m" x="20" y="92">Proposals still dominate: the CNN is fast, Selective Search is not.</text>
<line class="gr" x1="20" y1="108" x2="460" y2="108"/>
<text class="h" x="20" y="132">Faster R-CNN</text>
<rect class="bxa" x="20" y="144" width="80" height="40" rx="5"/>
<text class="s" x="60" y="161" text-anchor="middle">CNN × 1</text>
<text class="s m" x="60" y="177" text-anchor="middle">shared map</text>
<rect class="bxo" x="120" y="144" width="96" height="40" rx="5"/>
<text class="s" x="168" y="161" text-anchor="middle">RPN</text>
<text class="s ok" x="168" y="177" text-anchor="middle">≈10 ms</text>
<rect class="bx" x="236" y="144" width="72" height="40" rx="5"/>
<text class="s" x="272" y="161" text-anchor="middle">300 boxes</text>
<text class="s m" x="272" y="177" text-anchor="middle">NMS 0.7</text>
<rect class="bx" x="328" y="144" width="132" height="40" rx="5"/>
<text class="s" x="394" y="161" text-anchor="middle">RoI pool → heads</text>
<text class="s m" x="394" y="177" text-anchor="middle">class + box</text>
<path class="la" d="M100,164 H118" marker-end="url(#t271b)"/>
<path class="la" d="M216,164 H234" marker-end="url(#t271b)"/>
<path class="la" d="M308,164 H326" marker-end="url(#t271b)"/>
<text class="s" x="20" y="210">RPN per position: 9 anchors → 2k scores + 4k offsets</text>
<text class="s m" x="20" y="230">3 scales 128², 256², 512² × 3 ratios 1:1, 1:2, 2:1</text>
<text class="s m" x="20" y="250">positive IoU &gt; 0.7 or best; negative &lt; 0.3; sample 256</text>
<text class="s m" x="20" y="270">loss: objectness + smooth L1 box, λ = 10</text>
<text class="s ok" x="20" y="292">5 fps with VGG16, 73.2 mAP VOC 2007</text>
<text class="s m" x="20" y="312">FPN later adds multi-scale features P2–P5.</text>
</svg>
<figcaption>Fast R-CNN makes the detector one network but leaves proposals on CPU; Faster R-CNN turns proposals into a small head on the same features, cutting 2 s to 10 ms.</figcaption>
</figure>

## 6. Mask R-CNN: instance masks

Mask R-CNN (He, Gkioxari, Dollár, Girshick; ICCV 2017, Marr Prize, arXiv:1703.06870) adds a third output to Faster R-CNN: for every RoI, a pixel mask. Two design choices make it work.

**A parallel mask head.** The mask branch is a small fully convolutional network applied to each RoI. It outputs K binary masks of m×m, one per class (m = 28 with FPN, 14 with C4), with a per-pixel sigmoid. The mask loss is average binary cross-entropy, and for an RoI of ground-truth class k it is computed only on mask k. This decouples mask from class: the classifiers do not compete pixel by pixel (as they would in an FCN's per-pixel softmax); the class head picks the label and the mask head only answers *where*. The total loss is L = L_cls + L_box + L_mask.

**RoIAlign.** RoI pooling rounds the RoI boundaries and the bin edges to integer feature-map coordinates. That is tolerable for classification but damaging for masks, where the error is a fraction of a pixel to several pixels depending on stride. RoIAlign removes all rounding: keep the real-valued box, split it into bins with real edges, and in each bin sample four points (2×2), each read by bilinear interpolation from the four surrounding feature cells, then average (max works about as well). At stride 16 the gain is about 3 mask AP (26.9 → 30.3); at stride 32 it is 7.3 AP (23.6 → 30.9), because misalignment grows with stride (He et al., 2017).

With an FPN backbone, each RoI is pooled from level k = ⌊4 + log2(√(wh)/224)⌋, clipped to {2,3,4,5}, so a small object reads a fine level and a large one a coarse level. The box head aligns 7×7×256 features; the mask head aligns 14×14×256 and after four 3×3 convolutions and a deconvolution predicts 28×28×K.

Results on COCO test-dev: mask AP 33.1 with ResNet-101-C4, 35.7 with ResNet-101-FPN and 37.1 with ResNeXt-101-FPN; box AP 38.2 and 39.8 for the latter two; 5 fps with ResNet-101-FPN. The same framework does human pose estimation by treating each of 17 keypoints as a one-hot 56×56 mask and applying an m²-way softmax over spatial positions (m² = 3,136), with a head of eight 3×3 512-d convolutions, a deconvolution and 2× bilinear upsampling; it reaches 63.1 keypoint AP with ResNet-50-FPN.

The lineage did not stop there. Cascade R-CNN (Cai & Vasconcelos, CVPR 2018, arXiv:1712.00726) noticed that a detection head trained at IoU 0.5 is not optimal on the higher-quality boxes produced by the previous head, and stacked three heads trained at IoU 0.5, 0.6, 0.7, each fed by the previous stage's refined boxes.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Mask R-CNN: RPN proposals go through RoIAlign, then three parallel heads: class, box and a mask head giving K masks of 28 by 28. Below, a 2 by 2 bin shows four sample points, each read by bilinear interpolation from four grid cells, instead of rounding the box to the grid. Mask AP 35.7 on COCO test-dev with ResNet-101-FPN.">
<defs><marker id="t271c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="24" width="84" height="42" rx="5"/>
<text class="s" x="62" y="42" text-anchor="middle">RPN</text>
<text class="s m" x="62" y="58" text-anchor="middle">proposals</text>
<rect class="bxa" x="124" y="24" width="84" height="42" rx="5"/>
<text class="s" x="166" y="42" text-anchor="middle">RoIAlign</text>
<text class="s m" x="166" y="58" text-anchor="middle">no rounding</text>
<rect class="bx" x="228" y="8" width="96" height="26" rx="4"/>
<text class="s" x="276" y="26" text-anchor="middle">class head</text>
<rect class="bx" x="228" y="42" width="96" height="26" rx="4"/>
<text class="s" x="276" y="60" text-anchor="middle">box head</text>
<rect class="bxo" x="228" y="76" width="96" height="26" rx="4"/>
<text class="s" x="276" y="94" text-anchor="middle">mask head</text>
<rect class="bx" x="344" y="8" width="116" height="26" rx="4"/>
<text class="s" x="402" y="26" text-anchor="middle">K+1 scores</text>
<rect class="bx" x="344" y="42" width="116" height="26" rx="4"/>
<text class="s" x="402" y="60" text-anchor="middle">4K offsets</text>
<rect class="bxo" x="344" y="76" width="116" height="26" rx="4"/>
<text class="s" x="402" y="94" text-anchor="middle">K × 28 × 28 masks</text>
<path class="ln" d="M104,45 H122" marker-end="url(#t271c)"/>
<path class="la" d="M208,45 H226" marker-end="url(#t271c)"/>
<path class="ln" d="M324,21 H342" marker-end="url(#t271c)"/>
<path class="ln" d="M324,55 H342" marker-end="url(#t271c)"/>
<path class="lo" d="M324,89 H342" marker-end="url(#t271c)"/>
<text class="h" x="20" y="150">RoIAlign: sample, don't round</text>
<text class="s m" x="20" y="172">feature grid</text>
<rect class="bx" x="20" y="182" width="200" height="100"/>
<line class="gr" x1="70" y1="182" x2="70" y2="282"/>
<line class="gr" x1="120" y1="182" x2="120" y2="282"/>
<line class="gr" x1="170" y1="182" x2="170" y2="282"/>
<line class="gr" x1="20" y1="232" x2="220" y2="232"/>
<line class="gr" x1="20" y1="207" x2="220" y2="207"/>
<line class="gr" x1="20" y1="257" x2="220" y2="257"/>
<rect class="bxa" x="38" y="190" width="88" height="58"/>
<rect class="ln dash" x="60" y="204" width="44" height="29"/>
<circle class="fa" cx="71" cy="218" r="3"/>
<circle class="fa" cx="93" cy="218" r="3"/>
<circle class="fa" cx="71" cy="240" r="3"/>
<circle class="fa" cx="93" cy="240" r="3"/>
<text class="s ac" x="140" y="270">real-valued RoI</text>
<text class="s m" x="244" y="196">RoIPool: round box and bins</text>
<text class="s wa" x="244" y="216">→ up to a cell of error</text>
<text class="s" x="244" y="244">RoIAlign: 4 bilinear samples / bin</text>
<text class="s ok" x="244" y="264">→ +3 AP at stride 16</text>
<text class="s ok" x="244" y="284">→ +7.3 AP at stride 32</text>
<text class="s m" x="20" y="298">Loss = L_cls + L_box + L_mask; mask loss only on the true class.</text>
</svg>
<figcaption>The mask head runs beside the class and box heads, and RoIAlign samples the feature grid at exact coordinates so masks line up with the image.</figcaption>
</figure>

## 7. The lineage in one view

| Model (year) | Proposals | Feature sharing | What it outputs | Cost removed |
| --- | --- | --- | --- | --- |
| R-CNN (2014) | Selective Search, ~2,000 | none: CNN per crop | class + box | hand-designed features |
| Fast R-CNN (2015) | Selective Search, ~2,000 | one conv pass, RoI pooling | softmax class + box, one loss | 2,000× CNN redundancy, SVMs, multi-stage training |
| Faster R-CNN (2015) | RPN, 300 at test | shared features with the detector | class + box | CPU proposal stage |
| Mask R-CNN (2017) | RPN + FPN | shared features, RoIAlign | class + box + mask | RoI quantization, box-only output |

Each step keeps the same skeleton (propose, then classify and refine) and deletes one external component: the per-proposal CNN, the SVM and regressor, the proposal algorithm, and finally the quantization that blocked pixel-level output. The two-stage trade-off remains latency for accuracy: the second stage only looks at a few hundred regions, which is why it stays accurate, and why it is slower than a one-stage detector that must classify a dense grid.

What survives today is the vocabulary: shared convolutional features, anchors, RoI pooling and RoIAlign, multi-task losses, FPN. Torchvision, Detectron2 and MMDetection all expose Faster R-CNN and Mask R-CNN as standard baselines, and Mask R-CNN's RoIAlign is reused far beyond detection, including in promptable segmentation models. The one-stage lineage (YOLO, SSD, RetinaNet) and DETR answer the same question with different trade-offs, but they inherit most of these pieces.

## Sources

- Girshick, Donahue, Darrell, Malik. *Rich feature hierarchies for accurate object detection and semantic segmentation.* CVPR 2014. https://arxiv.org/abs/1311.2524
- Girshick. *Fast R-CNN.* ICCV 2015. https://arxiv.org/abs/1504.08083
- Ren, He, Girshick, Sun. *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks.* NeurIPS 2015. https://arxiv.org/abs/1506.01497
- He, Gkioxari, Dollár, Girshick. *Mask R-CNN.* ICCV 2017. https://arxiv.org/abs/1703.06870
- He, Zhang, Ren, Sun. *Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition.* ECCV 2014. https://arxiv.org/abs/1406.4729
- Uijlings, van de Sande, Gevers, Smeulders. *Selective Search for Object Recognition.* IJCV 2013. https://doi.org/10.1007/s11263-013-0620-5
- Sermanet, Eigen, Zhang, Mathieu, Fergus, LeCun. *OverFeat.* ICLR 2014. https://arxiv.org/abs/1312.6229
- Lin, Dollár, Girshick, He, Hariharan, Belongie. *Feature Pyramid Networks for Object Detection.* CVPR 2017. https://arxiv.org/abs/1612.03144
- Cai, Vasconcelos. *Cascade R-CNN: Delving into High Quality Object Detection.* CVPR 2018. https://arxiv.org/abs/1712.00726
