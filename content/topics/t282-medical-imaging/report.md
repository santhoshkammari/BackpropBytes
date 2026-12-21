# 282 — Medical imaging

**Part:** 07 Computer Vision › Segmentation › Medical imaging
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## What the task is

Medical image segmentation gives every voxel of a scan a label: this is kidney, this is tumour, this is background. It is the most common task in biomedical imaging challenges (the Medical Segmentation Decathlon reports that about 70% of all biomedical image analysis challenges are segmentation challenges), and it is the step before measuring organ volume, planning radiotherapy, tracking a lesion over time or deciding on surgery ([MSD](https://arxiv.org/abs/2106.05735)).

The input is not a 224×224 RGB photo. It is a 3D volume: CT stores radiodensity in Hounsfield units on an absolute scale, MRI stores arbitrary intensities, voxels are often not cubes, and a training set may be 30 scans rather than a million photos ([nnU-Net 2018](https://arxiv.org/abs/1809.10486); [MSD](https://arxiv.org/abs/2106.05735)). Most of what makes medical imaging its own subfield is the consequence of those facts.

## Six properties that break the usual CV assumptions

1. **Three dimensions, and anisotropic ones.** A CT volume is `(D, H, W)`, not `(H, W, 3)`. Different scanners and protocols produce different voxel spacings, so the network sees a different physical scale for the same array shape. The nnU-Net paper resamples every patient to the median spacing of its dataset (third-order spline for images, nearest neighbour for masks) and notes that 3D segmentation often deteriorates on strongly anisotropic data ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).
2. **Intensity has no universal scale.** CT values are absolute Hounsfield units, so a window such as the [0.5, 99.5] percentile range is meaningful across patients. MRI intensities depend on the scanner and sequence, so nnU-Net z-scores each patient separately, and for CT it clips to the dataset's percentiles before z-scoring ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).
3. **Extreme class imbalance and tiny objects.** The foreground can be a fraction of a percent of the voxels: a 2 cm lesion inside a whole-body CT. The MSD was explicitly designed around "small data sets, unbalanced labels, multi-site data and small objects" ([MSD](https://arxiv.org/abs/2106.05735)). This is why Dice-based losses, which ignore the huge true-negative background, are standard for medical segmentation ([Generalised Dice](https://arxiv.org/abs/1707.03237)).
4. **Very few labelled cases.** Expert voxel-level annotation is slow and expensive, and the numbers are small (table below). The U-Net paper states the case plainly: "thousands of training images are usually beyond reach in biomedical tasks" ([U-Net](https://arxiv.org/abs/1505.04597)).
5. **Labels are ambiguous.** Two radiologists contouring the same tumour draw different boundaries. Inter-rater variability comes from image quality, experience and guideline clarity, and it is a real source of label noise ([inter-rater uncertainty](https://arxiv.org/abs/2202.07550)). KiTS21 collected three separate annotations for every region of interest for this reason ([KiTS21](https://arxiv.org/abs/2307.01984)).
6. **Memory, privacy and shift.** A full 512×512×N volume does not fit in GPU memory with gradients, so training is patch-based (nnU-Net uses 128³ patches with batch size 2 as its base configuration), and data cannot be freely pooled across hospitals ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A 2D photo is H by W by 3 colour channels with values 0 to 255. A medical scan is a stack of slices, D by H by W, with a different physical spacing in each axis and intensities that may be Hounsfield units or arbitrary MRI values.">
<text class="h" x="20" y="22">Same tensor idea, different data</text>
<text class="s m" x="20" y="46">natural image</text>
<rect class="bxa" x="30" y="58" width="110" height="80"/>
<text class="s mono" x="85" y="94" text-anchor="middle">H × W</text>
<text class="s mono" x="85" y="114" text-anchor="middle">× 3</text>
<text class="s" x="30" y="158">one plane, 8-bit RGB</text>
<text class="s m" x="30" y="176">0 … 255 per channel</text>
<line class="gr" x1="238" y1="40" x2="238" y2="200"/>
<text class="s m" x="258" y="46">medical volume</text>
<rect class="bx" x="268" y="70" width="90" height="66"/>
<rect class="bx" x="278" y="62" width="90" height="66"/>
<rect class="bxa" x="288" y="54" width="90" height="66"/>
<text class="s mono" x="333" y="94" text-anchor="middle">H × W</text>
<text class="s mono" x="333" y="112" text-anchor="middle">× D slices</text>
<text class="s" x="258" y="158">a stack, not a plane</text>
<text class="s wa" x="258" y="176">0.7 × 0.7 × 2.5 mm</text>
<text class="s m" x="258" y="194">a voxel is not a cube</text>
<text class="s m" x="20" y="226">intensity is not a colour:</text>
<text class="s mono" x="20" y="246">CT  : −1000 … +3000 HU (absolute)</text>
<text class="s mono" x="20" y="266">MRI : arbitrary units per scanner</text>
<text class="s ok" x="20" y="290">→ resample, then normalize per modality and per patient</text>
</svg>
<figcaption>A medical volume adds two axes of trouble: a depth dimension with a different physical spacing, and intensities whose meaning comes from the modality, not from a fixed 0–255 scale.</figcaption>
</figure>

## Small datasets and annotation

The table collects the labelled case counts that the papers actually report. For comparison, ImageNet-1k, the reference natural-image dataset, has 1,281,167 training photos across 1,000 classes ([ILSVRC](https://arxiv.org/abs/1409.0575)). The table is the single most important one on this page.

| dataset | modality | labelled cases | source |
|---|---|---:|---|
| BTCV (Beyond the Cranial Vault) | abdominal CT | 30 | [nnU-Net revisited, Table 1](https://arxiv.org/abs/2404.09556) |
| MSD Heart | cardiac MRI | 30 | [MSD](https://arxiv.org/abs/2106.05735) |
| MSD Prostate | prostate MRI | 48 | [MSD](https://arxiv.org/abs/2106.05735) |
| MSD Lung | chest CT | 96 | [MSD](https://arxiv.org/abs/2106.05735) |
| MSD Hippocampus | brain MRI | 195 | [MSD](https://arxiv.org/abs/2106.05735) |
| MSD Liver | abdominal CT | 201 | [MSD](https://arxiv.org/abs/2106.05735) |
| ACDC | cardiac MRI | 200 | [nnU-Net revisited, Table 1](https://arxiv.org/abs/2404.09556) |
| AMOS22 | abdominal CT | 360 | [nnU-Net revisited, Table 1](https://arxiv.org/abs/2404.09556) |
| KiTS23 | kidney CT | 489 | [nnU-Net revisited, Table 1](https://arxiv.org/abs/2404.09556) |
| BraTS21 | brain MRI | 1,251 train (2,040 patients in total) | [nnU-Net revisited](https://arxiv.org/abs/2404.09556); [BraTS 2021](https://arxiv.org/abs/2107.02314) |

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Log-scale bars of labelled cases. ImageNet-1k has about 1.2 million training photos. BraTS21 has 1251 volumes, KiTS23 489, AMOS22 360, ACDC 200, LiTS 131, MSD Prostate 48, MSD Heart 30 and BTCV 30.">
<text class="h" x="20" y="20">Labelled cases per dataset (log scale)</text>
<rect class="bxo" x="130" y="37" width="310" height="16"/>
<text class="s" x="122" y="50" text-anchor="end">ImageNet-1k</text>
<text class="s mono" x="434" y="50" text-anchor="end">1.2M photos</text>
<rect class="bxa" x="130" y="61" width="130" height="16"/>
<text class="s" x="122" y="74" text-anchor="end">BraTS21</text>
<text class="s mono" x="266" y="74">1,251</text>
<rect class="bxa" x="130" y="85" width="105" height="16"/>
<text class="s" x="122" y="98" text-anchor="end">KiTS23</text>
<text class="s mono" x="241" y="98">489</text>
<rect class="bxa" x="130" y="109" width="96" height="16"/>
<text class="s" x="122" y="122" text-anchor="end">AMOS22</text>
<text class="s mono" x="232" y="122">360</text>
<rect class="bxa" x="130" y="133" width="81" height="16"/>
<text class="s" x="122" y="146" text-anchor="end">ACDC</text>
<text class="s mono" x="217" y="146">200</text>
<rect class="bxa" x="130" y="157" width="69" height="16"/>
<text class="s" x="122" y="170" text-anchor="end">LiTS</text>
<text class="s mono" x="205" y="170">131</text>
<rect class="bxa" x="130" y="181" width="42" height="16"/>
<text class="s" x="122" y="194" text-anchor="end">MSD Prostate</text>
<text class="s mono" x="178" y="194">48</text>
<rect class="bxa" x="130" y="205" width="30" height="16"/>
<text class="s" x="122" y="218" text-anchor="end">MSD Heart</text>
<text class="s mono" x="166" y="218">30</text>
<rect class="bxa" x="130" y="229" width="30" height="16"/>
<text class="s" x="122" y="242" text-anchor="end">BTCV</text>
<text class="s mono" x="166" y="242">30</text>
<line class="ln" x1="130" y1="258" x2="440" y2="258"/>
<text class="s m" x="130" y="276" text-anchor="middle">10</text>
<text class="s m" x="192" y="276" text-anchor="middle">100</text>
<text class="s m" x="254" y="276" text-anchor="middle">1k</text>
<text class="s m" x="316" y="276" text-anchor="middle">10k</text>
<text class="s m" x="378" y="276" text-anchor="middle">100k</text>
<text class="s m" x="440" y="276" text-anchor="middle">1M</text>
<text class="s m" x="20" y="302">Each medical bar counts 3D volumes, not 2D photos; ImageNet counts single images.</text>
</svg>
<figcaption>On a log scale the gap is still three orders of magnitude or more: 30 to 1,251 labelled volumes against 1.2 million natural photos.</figcaption>
</figure>

Why so few? Voxel-level masks need a trained expert, often a radiologist, and the work is manual. Active-learning papers describe the bottleneck as the "expensive pixel-level annotation cost of medical images" ([active learning](https://arxiv.org/abs/2301.07670)), and AIDE starts from the same premise: high-performance methods rely on large training sets with high-quality manual annotations, which are hard to obtain clinically ([AIDE](https://arxiv.org/abs/2012.04885)). The U-Net's own ISBI training sets were *partially* annotated: 30 EM images, 35 phase-contrast images and 20 HeLa images ([U-Net](https://arxiv.org/abs/1505.04597)).

The field's answers to scarcity are worth knowing because they are the methods:

- **Augmentation.** U-Net's elastic deformations are the canonical example: random displacement fields on a coarse 3×3 grid with 10-pixel standard deviation, bicubic interpolation. This simulates realistic tissue deformation and was described as the key concept for training with very few annotated images ([U-Net](https://arxiv.org/abs/1505.04597)).
- **Transfer and self-supervision.** Pretrain on natural images or unlabelled medical data, fine-tune on the small labelled set (see the last section).
- **Active learning.** Pick the next case to annotate by uncertainty or expected error, instead of annotating at random ([active learning](https://arxiv.org/abs/2301.07670)).
- **Learning from imperfect labels.** AIDE trains on noisy, partial or sparse annotations rather than pretending they are perfect ([AIDE](https://arxiv.org/abs/2012.04885)).
- **Auto-configuration.** nnU-Net removes the hyperparameter search that would otherwise overfit a 30-case dataset ([nnU-Net 2021](https://www.nature.com/articles/s41592-020-01008-z)).
- **Foundation models.** SAM was trained on 11M images and 1B masks, and MedSAM adapted it on 1,570,263 medical image–mask pairs across 10 modalities ([SAM](https://arxiv.org/abs/2304.02643); [MedSAM](https://arxiv.org/abs/2304.12306)).

## Segmentation over classification

A classifier answers "is there a tumour in this scan?" A segmenter answers "which voxels are tumour?" The difference is not cosmetic:

- **Measurement.** Volume, diameter, shape and location come from the mask, and those feed staging, response assessment and surgery. The MSD lists radiotherapy planning and treatment-response monitoring as the clinical drivers ([MSD](https://arxiv.org/abs/2106.05735)).
- **Localisation.** U-Net's introduction makes the general point: the typical CNN output is a single class label, while biomedical tasks need a label per pixel ([U-Net](https://arxiv.org/abs/1505.04597)).
- **Multiple structures at once.** One forward pass can label 104 anatomical structures, which TotalSegmentator does for organ volumetry and surgical or radiotherapy planning ([TotalSegmentator](https://arxiv.org/abs/2208.05868)).

The cost is that evaluation is harder. Dice (DSC) is the default overlap score, but it is dominated by large structures and insensitive to boundary error. Metrics Reloaded was written because chosen metrics often do not reflect the clinical interest, and it recommends combining an overlap metric with a boundary or distance metric (HD95, NSD) chosen per problem ([Metrics Reloaded](https://arxiv.org/abs/2206.01653)). A tumour of 200 voxels can vanish inside a Dice of 0.99 on a whole-body scan. Always report per-class Dice *and* a boundary metric.

## U-Net for medical imaging (2015)

U-Net is the architecture that made this field practical, and it was designed for exactly these constraints ([U-Net](https://arxiv.org/abs/1505.04597)).

**Shape.** A contracting path (encoder) of repeated 3×3 unpadded convolutions + ReLU + 2×2 max pooling, doubling channels at every pool; a symmetric expanding path (decoder) of 2×2 up-convolutions that halve channels, concatenation with the corresponding cropped encoder feature map, and two 3×3 convolutions; a final 1×1 convolution to the class logits. On the original 572×572 input the output is 388×388, and the network has 23 convolutional layers ([U-Net](https://arxiv.org/abs/1505.04597)).

**Why it fits medical data.**

- **Few labels.** The skip connections give the decoder direct access to high-resolution detail, so the network does not have to relearn spatial precision from the bottleneck. Strong inductive bias, fewer examples needed.
- **Boundary precision.** A few pixels decide whether a tumour is "operable" or "invading", so blurry masks are clinically useless.
- **Arbitrary image size.** The overlap-tile strategy predicts large images piece by piece, with mirrored padding at the borders, so a 512×512 or larger scan is processed without resizing ([U-Net](https://arxiv.org/abs/1505.04597)).
- **Touching instances.** The pixel-wise weighted loss puts extra weight on the thin separation borders between cells, so the network learns to split touching objects instead of merging them into one blob ([U-Net](https://arxiv.org/abs/1505.04597)).

**Evidence.** On the ISBI 2015 cell-tracking sets it reached 92% IOU versus 83% for the second-best entry (PhC-U373) and 77.5% versus 46% (DIC-HeLa); on the EM neuronal-membrane task its warping error was 0.000353 against 0.000420 for the previous best ([U-Net](https://arxiv.org/abs/1505.04597)). The paper also reports 512×512 segmentation in under a second on a contemporary GPU.

## Encoder functionality: building "what" and throwing away "where"

The encoder is a stack of convolution + downsampling. At each level two things happen: the spatial grid gets smaller, and the channel dimension gets bigger. For the original U-Net with a 572² input:

| level | spatial size | channels | after |
|---|---:|---:|---|
| 1 | 572² | 64 | 2 convs → pool |
| 2 | 284² | 128 | 2 convs → pool |
| 3 | 140² | 256 | 2 convs → pool |
| 4 | 68² | 512 | 2 convs → pool |
| bottleneck | 32² | 1024 | 2 convs → 28² |

Two unpadded 3×3 convolutions per level shrink the grid by 4; each 2×2 max pool halves it. The arithmetic is worth doing once: 572 → 568 → 284 → 280 → 140 → 136 → 68 → 64 → 32 → 28.

What the stack learns is a hierarchy of features with a growing receptive field: edges and intensity gradients at the top, textures and blobs in the middle, organ-scale shapes at the bottleneck. The trade-off is the whole point of a U-Net: the bottleneck has strong semantics ("this region is a kidney") but weak spatial precision ("somewhere in this 28×28 map"). The nnU-Net paper describes it exactly this way: the encoder aggregates semantic information at the expense of spatial information, and in segmentation both are needed ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).

In 3D there is an extra choice: pool along all three axes or not? On anisotropic data, pooling the low-resolution axis too early destroys information, which is why nnU-Net decides the number of pooling operations per axis from the median shape and spacing, and why a 2D U-Net is sometimes the better model ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).

## Decoder and skip connections: putting "where" back

The decoder mirrors the encoder. At each level:

1. **Upsample** by 2 (in U-Net, a learned 2×2 up-convolution), halving channels.
2. **Concatenate** the encoder feature map of the same level. Because the encoder map is slightly larger (valid convolutions lost border pixels), it is cropped to match.
3. **Two 3×3 convolutions** fuse the two sources.

A concrete tensor walk at one level: the bottleneck is 1024 channels at 28²; the up-conv gives 512 channels at 56²; the encoder skip is 512 channels at 56²; concatenation gives 1024 channels at 56²; two convs give 512 channels at 52².

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="The encoder feature map carries sharp spatial detail with weaker semantics. The decoder feature map is upsampled and carries strong semantics with coarse space. Concatenating them gives both, and the following convolution learns to fuse them.">
<defs><marker id="p282sa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="p282sb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="p282sc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Why concatenate, not add</text>
<text class="s m" x="20" y="48">encoder skip</text>
<rect class="bxo" x="20" y="60" width="70" height="110"/>
<text class="s ok" x="55" y="190" text-anchor="middle">where</text>
<text class="s mono" x="55" y="208" text-anchor="middle">512 × 56²</text>
<text class="s m" x="55" y="226" text-anchor="middle">edges, borders</text>
<path class="lo" d="M90,115 H156" marker-end="url(#p282sa)"/>
<text class="s m" x="123" y="105" text-anchor="middle">copy</text>
<text class="s m" x="180" y="48">decoder</text>
<rect class="bxa" x="180" y="60" width="46" height="110"/>
<text class="s ac" x="203" y="190" text-anchor="middle">what</text>
<text class="s mono" x="203" y="208" text-anchor="middle">512 × 56²</text>
<text class="s m" x="203" y="226" text-anchor="middle">organ, tumour</text>
<path class="la" d="M226,115 H288" marker-end="url(#p282sb)"/>
<text class="s m" x="257" y="105" text-anchor="middle">concat</text>
<rect class="bx" x="300" y="60" width="60" height="110"/>
<text class="s" x="330" y="100" text-anchor="middle">1024</text>
<text class="s mono" x="330" y="120" text-anchor="middle">× 56²</text>
<text class="s m" x="330" y="190" text-anchor="middle">both kept</text>
<path class="ln" d="M360,115 H410" marker-end="url(#p282sc)"/>
<rect class="bxo" x="422" y="80" width="42" height="70"/>
<text class="s ok" x="443" y="170" text-anchor="middle">512</text>
<text class="s m" x="443" y="188" text-anchor="middle">conv</text>
<text class="s wa" x="20" y="248">add: 512 + 512 → 512, the two meanings are mixed</text>
</svg>
<figcaption>Concatenation keeps the sharp encoder detail and the semantic decoder context side by side; the next convolution learns how much of each to use, while addition would force them into one vector first.</figcaption>
</figure>

Why this matters clinically: without skips the decoder must reconstruct boundaries from a heavily compressed bottleneck. With skips, fine detail takes a shortcut. The nnU-Net paper states that this is what lets U-Net segment fine structures particularly well compared with FCN and earlier DeepLab ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)). Later variants (U-Net++, Attention U-Net) modify the skip path rather than the U shape itself ([U-Net review](https://arxiv.org/abs/2211.14830)).

There is a second benefit that is easy to miss: skips shorten the gradient path from the loss to the encoder. That helps optimization on small datasets as much as it helps localization.

## nnU-Net (2018→): the self-configuring U-Net

nnU-Net's insight is that the architecture was never the bottleneck. Adapting a U-Net to a new problem involves architecture, preprocessing, training and inference choices that interact, and tuning them by hand on a 30-case dataset is expensive, and with so few cases it is easy to tune to noise rather than signal ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)). So nnU-Net configures a plain U-Net from a fingerprint of the dataset.

The pipeline:

1. **Fingerprint the dataset.** Median image shape, voxel spacing, intensity statistics, foreground fraction, number of classes.
2. **Apply fixed rules.** Resample to median spacing; crop to nonzero; normalize by modality (CT percentiles + z-score, MRI per patient); set patch size from the median shape and GPU budget; set depth so feature maps stay ≥ 8 per axis (max 5 pools in 3D, 6 in 2D); set batch size inversely to patch volume; pick augmentation parameters.
3. **Train three configurations.** 2D U-Net (base 256×256 patch, batch 42, 30 feature maps), 3D U-Net (base 128³ patch, batch 2, 30 feature maps), and a 3D low-resolution cascade when the resampled volume is more than 4× the 3D patch voxel budget (in the 2018 MSD run: Heart, Liver, Lung, Pancreas) ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).
4. **Train with Dice + cross-entropy**, 5-fold cross-validation, mirroring/rotation/scaling/elastic/gamma augmentation.
5. **Infer and post-process:** sliding-window inference, test-time augmentation, model ensembling, and connected-component cleanup.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Dataset fingerprint goes into fixed rules, which configure three networks: 2D U-Net, 3D U-Net at full resolution, and a 3D low-resolution cascade. Training uses Dice plus cross-entropy, five folds and augmentation, then inference uses sliding windows, test-time augmentation and ensembling.">
<defs><marker id="p282na" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">nnU-Net: configure, don't invent</text>
<rect class="bxa" x="20" y="40" width="140" height="64" rx="6"/>
<text class="s" x="90" y="62" text-anchor="middle">dataset fingerprint</text>
<text class="s m" x="90" y="82" text-anchor="middle">shape · spacing</text>
<text class="s m" x="90" y="98" text-anchor="middle">intensity stats</text>
<path class="ln" d="M160,72 H178" marker-end="url(#p282na)"/>
<rect class="bx" x="180" y="40" width="140" height="64" rx="6"/>
<text class="s" x="250" y="62" text-anchor="middle">fixed rules</text>
<text class="s m" x="250" y="82" text-anchor="middle">patch · depth</text>
<text class="s m" x="250" y="98" text-anchor="middle">batch · normalize</text>
<path class="ln" d="M320,72 H338" marker-end="url(#p282na)"/>
<rect class="bxo" x="340" y="40" width="120" height="64" rx="6"/>
<text class="s" x="400" y="62" text-anchor="middle">3 configs</text>
<text class="s m" x="400" y="82" text-anchor="middle">2D · 3D</text>
<text class="s m" x="400" y="98" text-anchor="middle">cascade</text>
<rect class="bx" x="20" y="140" width="140" height="56" rx="6"/>
<text class="s" x="90" y="162" text-anchor="middle">2D U-Net</text>
<text class="s m" x="90" y="182" text-anchor="middle">256² · batch 42</text>
<rect class="bx" x="180" y="140" width="140" height="56" rx="6"/>
<text class="s" x="250" y="162" text-anchor="middle">3D U-Net</text>
<text class="s m" x="250" y="182" text-anchor="middle">128³ · batch 2</text>
<rect class="bx" x="340" y="140" width="120" height="56" rx="6"/>
<text class="s" x="400" y="162" text-anchor="middle">cascade</text>
<text class="s m" x="400" y="182" text-anchor="middle">if volume big</text>
<path class="ln" d="M90,104 V138" marker-end="url(#p282na)"/>
<path class="ln" d="M250,104 V138" marker-end="url(#p282na)"/>
<path class="ln" d="M400,104 V138" marker-end="url(#p282na)"/>
<path class="ln" d="M90,196 V216 H400 V196"/>
<path class="ln" d="M120,216 V238" marker-end="url(#p282na)"/>
<path class="ln" d="M355,216 V238" marker-end="url(#p282na)"/>
<rect class="bxa" x="20" y="240" width="200" height="56" rx="6"/>
<text class="s" x="120" y="262" text-anchor="middle">train: Dice + CE</text>
<text class="s m" x="120" y="282" text-anchor="middle">5 folds · augmentation</text>
<rect class="bxo" x="250" y="240" width="210" height="56" rx="6"/>
<text class="s" x="355" y="262" text-anchor="middle">infer: sliding window</text>
<text class="s m" x="355" y="282" text-anchor="middle">TTA · ensemble · cleanup</text>
<text class="s ok" x="20" y="312">Same U-Net, different data → different configuration, no manual tuning.</text>
</svg>
<figcaption>The fingerprint drives rules, the rules drive three U-Net configurations, and the same training and inference recipe is reused for every dataset.</figcaption>
</figure>

**Evidence.** nnU-Net topped the MSD phase-1 leaderboard, with the highest mean Dice across all classes on seven of the tasks (the exception was class 1 of BrainTumour), without any manual adjustment between datasets ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)). The MSD organizers later confirmed that the winning algorithm kept generalizing to other clinical problems two years on ([MSD](https://arxiv.org/abs/2106.05735)). The 2021 Nature Methods paper extended the evaluation to 23 public datasets and reported that nnU-Net surpasses most existing approaches, including highly specialized solutions ([nnU-Net 2021](https://www.nature.com/articles/s41592-020-01008-z)). TotalSegmentator is a good example of the payoff: 1,204 routine CT exams, 104 structures, mean Dice 0.943 on the test set, built on nnU-Net ([TotalSegmentator](https://arxiv.org/abs/2208.05868)).

## Does it still beat the newer Transformer and Mamba claims?

The claims are easy to find: TransUNet says Transformers make strong encoders and outperform competing methods on multi-organ and cardiac tasks ([TransUNet](https://arxiv.org/abs/2102.04306)); nnFormer says it significantly outperforms previous Transformer counterparts and gets "significantly lower HD95 and comparable DSC" to nnU-Net ([nnFormer](https://arxiv.org/abs/2109.03201)); U-Mamba says it outperforms state-of-the-art CNN-based and Transformer-based networks on four tasks ([U-Mamba](https://arxiv.org/abs/2401.04722)); Swin-UMamba says ImageNet pretraining is vital for Mamba and that it beats its closest counterpart by 2.72% on average across abdomen MRI, endoscopy and microscopy datasets ([Swin-UMamba](https://arxiv.org/abs/2402.03302)).

The 2024 re-benchmark, *nnU-Net Revisited*, tested those claims under a matched protocol and found most of them do not survive it ([nnU-Net revisited](https://arxiv.org/abs/2404.09556)). The identified pitfalls were inadequate baselines (comparing against an unconfigured U-Net), insufficient or unsuitable datasets, and ignored compute. The paper's summary: the recipe for state of the art is a CNN-based U-Net (ResNet or ConvNeXt variants), inside the nnU-Net framework, scaled to modern hardware. MedNeXt, a modernized convolutional network, had the best score on every dataset except KiTS. Mamba models landed close to nnU-Net; Transformers with comparable training mostly landed behind it.

| method | family | BTCV | ACDC | LiTS | BraTS21 | KiTS23 | AMOS22 |
|---|---|---:|---:|---:|---:|---:|---:|
| nnU-Net (original) | CNN | 83.08 | 91.54 | 80.09 | 91.24 | 86.04 | 88.64 |
| nnU-Net ResEnc L | CNN | 83.35 | 91.69 | 81.60 | 91.13 | 88.17 | 89.41 |
| MedNeXt L k5 | CNN | 85.04 | 92.62 | 82.34 | 91.50 | 87.74 | 89.73 |
| SwinUNETR | Transformer | 78.89 | 91.29 | 76.50 | 90.68 | 81.27 | 83.81 |
| nnFormer | Transformer | 80.86 | 92.40 | 77.40 | 90.22 | 75.85 | 81.55 |
| U-Mamba Bot | Mamba | 83.51 | 91.79 | 80.40 | 91.26 | 86.22 | 89.13 |
| U-Mamba Enc | Mamba | 82.41 | 91.22 | 80.27 | 90.91 | 86.34 | 88.38 |
| SwinUNETR outside nnU-Net (Auto3DSeg) | Transformer | 76.54 | 82.68 | 68.59 | 89.90 | 52.82 | 85.05 |

All values are DSC (%) from Table 1 of [nnU-Net revisited](https://arxiv.org/abs/2404.09556), five-fold cross-validation.

Three lessons:

- **Architecture claims need a matched recipe.** The same SwinUNETR scores 81.27 on KiTS inside nnU-Net and 52.82 in the Auto3DSeg pipeline. That 28-point gap is training and preprocessing, not attention.
- **The gap is dataset-dependent.** SwinUNETR is within 1 point on BraTS, and nnFormer is actually ahead on ACDC (92.40 vs 91.54). BraTS is saturated (little variance between methods) and BTCV is noisy, so a single-dataset win can be noise; ACDC, AMOS and KiTS separate methods best ([nnU-Net revisited](https://arxiv.org/abs/2404.09556)).
- **CNN priors still win in the low-data regime.** Convolutions bake in locality and translation equivariance, which is exactly what a 30-case dataset can learn from. Transformers and SSMs have to learn those priors from data.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Grouped bars of DSC for nnU-Net, SwinUNETR and U-Mamba on six datasets. nnU-Net and U-Mamba are close on every dataset. SwinUNETR is lower, most visibly on KiTS, AMOS and LiTS.">
<text class="h" x="20" y="20">DSC % on six datasets, 5-fold</text>
<line class="gr" x1="50" y1="50" x2="460" y2="50"/>
<line class="gr" x1="50" y1="90" x2="460" y2="90"/>
<line class="gr" x1="50" y1="130" x2="460" y2="130"/>
<line class="gr" x1="50" y1="170" x2="460" y2="170"/>
<line class="gr" x1="50" y1="210" x2="460" y2="210"/>
<line class="ln" x1="50" y1="250" x2="460" y2="250"/>
<line class="ln" x1="50" y1="50" x2="50" y2="250"/>
<text class="s m" x="44" y="254" text-anchor="end">0</text>
<text class="s m" x="44" y="214" text-anchor="end">20</text>
<text class="s m" x="44" y="174" text-anchor="end">40</text>
<text class="s m" x="44" y="134" text-anchor="end">60</text>
<text class="s m" x="44" y="94" text-anchor="end">80</text>
<text class="s m" x="44" y="54" text-anchor="end">100</text>
<rect class="bxa" x="60" y="83.8" width="16" height="166.2"/>
<rect class="bxw" x="76" y="92.2" width="16" height="157.8"/>
<rect class="bxo" x="92" y="82.98" width="16" height="167"/>
<text class="s m" x="84" y="268" text-anchor="middle">BTCV</text>
<rect class="bxa" x="128" y="66.9" width="16" height="183.1"/>
<rect class="bxw" x="144" y="67.4" width="16" height="182.6"/>
<rect class="bxo" x="160" y="66.42" width="16" height="183.6"/>
<text class="s m" x="152" y="268" text-anchor="middle">ACDC</text>
<rect class="bxa" x="196" y="89.8" width="16" height="160.2"/>
<rect class="bxw" x="212" y="97" width="16" height="153"/>
<rect class="bxo" x="228" y="89.2" width="16" height="160.8"/>
<text class="s m" x="220" y="268" text-anchor="middle">LiTS</text>
<rect class="bxa" x="264" y="67.5" width="16" height="182.5"/>
<rect class="bxw" x="280" y="68.6" width="16" height="181.4"/>
<rect class="bxo" x="296" y="67.48" width="16" height="182.5"/>
<text class="s m" x="288" y="268" text-anchor="middle">BraTS</text>
<rect class="bxa" x="332" y="77.9" width="16" height="172.1"/>
<rect class="bxw" x="348" y="87.5" width="16" height="162.5"/>
<rect class="bxo" x="364" y="77.56" width="16" height="172.4"/>
<text class="s m" x="356" y="268" text-anchor="middle">KiTS</text>
<rect class="bxa" x="400" y="72.7" width="16" height="177.3"/>
<rect class="bxw" x="416" y="82.4" width="16" height="167.6"/>
<rect class="bxo" x="432" y="71.74" width="16" height="178.3"/>
<text class="s m" x="424" y="268" text-anchor="middle">AMOS</text>
<rect class="bxa" x="60" y="288" width="12" height="12"/>
<text class="s" x="78" y="299">nnU-Net</text>
<rect class="bxw" x="160" y="288" width="12" height="12"/>
<text class="s" x="178" y="299">SwinUNETR</text>
<rect class="bxo" x="280" y="288" width="12" height="12"/>
<text class="s" x="298" y="299">U-Mamba</text>
</svg>
<figcaption>U-Mamba ties nnU-Net almost everywhere; SwinUNETR trails, most on KiTS and AMOS. The bars are DSC from the 2024 benchmark.</figcaption>
</figure>

## ImageNet transfer learning

Pretraining on ImageNet is the default in natural-image vision, and the medical field imported it wholesale. The evidence is more mixed than the habit suggests.

**Against relying on it.** *Transfusion* tested ImageNet transfer on two large medical imaging tasks and found it "surprisingly" offered little benefit to performance; simple, lightweight models trained properly performed comparably to ImageNet architectures. It traced part of the apparent gain to over-parameterization rather than sophisticated feature reuse ([Transfusion](https://arxiv.org/abs/1902.07208)). The same pattern appears outside medicine: from-scratch Mask R-CNN matched ImageNet-pretrained models on COCO once trained for more iterations ([Rethinking ImageNet pre-training](https://arxiv.org/abs/1811.08883)). nnU-Net's own models are trained from scratch ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).

**For using it carefully.** When labels are very scarce, pretraining helps more. Self-supervised pretraining followed by fine-tuning improved dermatology and chest X-ray classification in the low-label regime ([Big SSL](https://arxiv.org/abs/2101.05224)). Swin-UMamba reports that ImageNet-based pretraining is a major reason its Mamba model works, since Mamba models were previously trained from scratch ([Swin-UMamba](https://arxiv.org/abs/2402.03302)).

The practical rule: a CNN U-Net with strong augmentation and a proper recipe can be trained from scratch, while data-hungry backbones (ViT, Swin, Mamba) usually need pretraining to compete on small medical sets. Whichever you choose, compare against the from-scratch baseline on *your* data; the transfer gain is task- and label-budget-dependent, not a law.

## The practical recipe

If you have to build a medical segmentation system tomorrow:

1. **Start with nnU-Net** or an equivalent auto-configuring framework, not a bespoke architecture ([nnU-Net 2021](https://www.nature.com/articles/s41592-020-01008-z)).
2. **Preprocess like the modality demands:** resample to a common spacing, crop to nonzero, CT percentile-window plus z-score, MRI per-patient z-score ([nnU-Net 2018](https://arxiv.org/abs/1809.10486)).
3. **Train on patches**, infer with overlapping sliding windows and TTA.
4. **Use Dice + cross-entropy**, and watch per-class scores, not just the mean ([Generalised Dice](https://arxiv.org/abs/1707.03237)).
5. **Augment aggressively:** rotation, scaling, elastic, gamma, mirroring. It is the cheapest way to multiply a 30-case dataset ([U-Net](https://arxiv.org/abs/1505.04597); [nnU-Net 2018](https://arxiv.org/abs/1809.10486)).
6. **Report honest metrics:** per-class Dice, HD95 or NSD, five folds, and the standard deviation. One dataset and one split is not evidence ([Metrics Reloaded](https://arxiv.org/abs/2206.01653); [nnU-Net revisited](https://arxiv.org/abs/2404.09556)).

## Sources

- U-Net, Ronneberger et al. 2015: https://arxiv.org/abs/1505.04597
- nnU-Net 2018: https://arxiv.org/abs/1809.10486
- nnU-Net 2021 (Nature Methods): https://www.nature.com/articles/s41592-020-01008-z
- nnU-Net Revisited 2024: https://arxiv.org/abs/2404.09556
- Medical Segmentation Decathlon: https://arxiv.org/abs/2106.05735
- BraTS 2021: https://arxiv.org/abs/2107.02314
- KiTS21: https://arxiv.org/abs/2307.01984
- TransUNet: https://arxiv.org/abs/2102.04306
- nnFormer: https://arxiv.org/abs/2109.03201
- U-Mamba: https://arxiv.org/abs/2401.04722
- Swin-UMamba: https://arxiv.org/abs/2402.03302
- Transfusion: https://arxiv.org/abs/1902.07208
- Rethinking ImageNet pre-training: https://arxiv.org/abs/1811.08883
- Big Self-Supervised Models: https://arxiv.org/abs/2101.05224
- Segment Anything: https://arxiv.org/abs/2304.02643
- MedSAM: https://arxiv.org/abs/2304.12306
- TotalSegmentator: https://arxiv.org/abs/2208.05868
- Metrics Reloaded: https://arxiv.org/abs/2206.01653
- U-Net review: https://arxiv.org/abs/2211.14830
- AIDE (annotation-efficient): https://arxiv.org/abs/2012.04885
- Generalised Dice: https://arxiv.org/abs/1707.03237
- Inter-rater uncertainty: https://arxiv.org/abs/2202.07550
- Active learning: https://arxiv.org/abs/2301.07670
- ILSVRC / ImageNet: https://arxiv.org/abs/1409.0575
