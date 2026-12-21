# 286 — Motion, tracking & pose

**Part:** 07 Computer Vision > Beyond the Single Image — Motion, Video & 3D
**Status:** done
**Started:** 2026-12-22
**Method:** Search → deep-read sources → source notes → report

## The problem this topic solves

A single image has no velocity. As soon as the input is a video, three new questions appear, and each has its own subfield:

1. **Where did each pixel go?** Dense motion between two frames is *optical flow*.
2. **Which object is which over time?** Detections per frame must be linked into identities: *multi-object tracking* (MOT).
3. **What is the body doing?** Joint locations and their connections are *pose estimation*.

They compose into a pipeline: frames → flow → detections → tracked identities → per-object keypoints → action or behaviour. Each stage has its own benchmarks and failure modes, and errors compound downstream: a swapped identity ruins the pose track even when every keypoint is correct.

## 1. Optical flow

### 1.1 Brightness constancy and the aperture problem

Optical flow assumes a moving pixel keeps its intensity:

```
I(x, y, t) = I(x + dx, y + dy, t + dt)
```

A first-order Taylor expansion gives

```
Ix·u + Iy·v + It = 0        u = dx/dt, v = dy/dt
```

One equation, two unknowns. Along an edge only the motion normal to the edge is observable, which is the *aperture problem*. Every flow method is, at heart, an extra assumption that makes this system solvable (OpenCV optical-flow tutorial; Horn & Schunck 1981).

### 1.2 Local: Lucas–Kanade

Lucas and Kanade (IJCAI 1981) assume a small window of pixels shares one `(u, v)`. With `n` pixels the system is overdetermined and solved by least squares:

```
[u, v] = (AᵀA)⁻¹ Aᵀb      A = [Ix, Iy] per pixel, b = −It
```

The matrix `AᵀA` is the structure tensor. Its eigenvalues say whether the window is trackable: both large means a corner, one large means an edge, both small means flat. This is why Shi–Tomasi corners are the usual points fed to pyramidal LK. For large motion the images are downsampled into a pyramid and the flow is estimated coarse-to-fine, each level warping the next with the current estimate. LK is sparse and cheap; OpenCV's `calcOpticalFlowPyrLK` is the workhorse.

### 1.3 Global: Horn–Schunck

Horn and Schunck (Artificial Intelligence, 1981) add a smoothness penalty over the whole image:

```
E = ∬ (Ix·u + Iy·v + It)² + α²(‖∇u‖² + ‖∇v‖²) dx dy
```

It is solved iteratively (Euler–Lagrange, then Jacobi-like updates). The smoothness term fills in flat regions from the motion boundary, so the output is dense, but it is more noise-sensitive than local methods.

### 1.4 Dense classical: Farnebäck

Farnebäck (SCIA 2003, "Two-Frame Motion Estimation Based on Polynomial Expansion") approximates each neighbourhood with a quadratic polynomial and derives displacement from the polynomial coefficients, with a multi-scale scheme for large motion. It is OpenCV's default dense flow (`calcOpticalFlowFarneback`) and still a strong CPU baseline when no GPU is available.

### 1.5 Learned flow

| Method | Idea | Reported result |
|---|---|---|
| FlowNet (2015) | first CNN for flow; correlation layer; trained on synthetic Flying Chairs | 5–10 fps; generalises to Sintel and KITTI |
| FlowNet 2.0 (2016) | stacked warping, small-displacement subnet, data schedule | >50% lower error; faster variants up to 140 fps |
| SPyNet (2016) | classical pyramid, one learned update per level | 96% smaller than FlowNet |
| PWC-Net (2018) | pyramid + warping + cost volume | 17× smaller than FlowNet2, ~35 fps, best on Sintel final and KITTI 2015 at publication |
| LiteFlowNet (2018) | lightweight cascaded flow inference, feature warping | 30× smaller and 1.36× faster than FlowNet2, better on Sintel final and KITTI |
| RAFT (2020) | per-pixel features, 4D all-pairs correlation volumes, ConvGRU updates | Sintel final EPE 2.855; KITTI F1-all 5.10% |
| GMFlow (2022) | global matching with a transformer, one refinement | beats 31-refinement RAFT on Sintel |

The key architectural shift: FlowNet tried to regress flow in one pass. PWC-Net and RAFT instead estimate, warp and correct. RAFT keeps a flow field and repeatedly looks it up in a correlation volume, so the same small network handles large displacements through iteration rather than a bigger receptive field. Its 4D volume for a `128×128` image is `128×128×128×128` entries, which is why multi-scale lookups and a cheap recurrent unit matter.

### 1.6 Metrics and benchmarks

- **EPE** (end-point error): mean L2 distance between predicted and ground-truth flow vectors, in pixels.
- **KITTI F1-all**: percentage of pixels whose EPE is over 3 px *and* over 5% of the ground-truth magnitude. Driving scenes, real data, sparse ground truth from LiDAR.
- **MPI Sintel**: synthetic movie with naturalistic motion and a "final" pass that includes motion blur and atmospheric effects.
- Usual caveats: occluded pixels are excluded, and flow is only defined where brightness constancy roughly holds. Textureless regions and non-Lambertian surfaces are ill-posed for any method.

### 1.7 Where flow is used

Video stabilisation (estimate global motion, smooth it, warp back), frame interpolation, action recognition (two-stream networks feed a flow stream alongside RGB), video compression, and as a motion cue inside trackers and pose pipelines.

## 2. Multi-object tracking

### 2.1 Formulation

Given a video and a detector, output a set of trajectories `{(id, (box_1 ... box_T))}`. *Online* trackers use only the past; *offline* trackers may look ahead. The dominant family is **tracking-by-detection**: run a detector on every frame, then solve an association problem. Joint models detect and embed identity in one network, and end-to-end transformer trackers keep a set of track queries instead of an explicit assignment step.

Benchmarks: MOT17/MOT20 (pedestrians), DanceTrack (uniform appearance, extreme motion), KITTI (driving), plus wildlife and sports datasets.

### 2.2 SORT: Kalman + Hungarian

SORT (Bewley et al., ICIP 2016) is deliberately minimal:

- Each track holds a **Kalman filter** with a constant-velocity state `[x, y, s, r, ẋ, ẏ, ṡ, ṙ]` (centre, area, aspect ratio and their velocities). The filter predicts where the box will be next.
- New detections are matched to predictions with the **Hungarian algorithm** (Kuhn 1955) on the IoU cost matrix. Unmatched predictions coast; unmatched detections start new tracks. Tracks die after `max_age` misses and are confirmed after `min_hits` hits.

It updates at 260 Hz. The paper's blunt lesson: detection quality dominates. Swapping the detector changed tracking accuracy by up to 18.9%.

The Kalman filter (Kálmán 1960) is a recursive linear-Gaussian estimator: predict the state and its covariance with the motion model, then correct with the measurement weighted by the Kalman gain. The Hungarian algorithm solves the assignment problem in polynomial time (`O(n³)` for the shortest-path variant).

### 2.3 DeepSORT: appearance

DeepSORT (Wojke et al., 2017) adds a learned appearance descriptor per box, trained offline on a person re-identification dataset. Association combines the Mahalanobis distance from the Kalman prediction (gated) with cosine distance in embedding space, matched in a cascade so confident tracks are matched first. It reduced identity switches by 45% and lets identities survive longer occlusions. Cost: an extra CNN per detection.

### 2.4 ByteTrack: use every box

ByteTrack (Zhang et al., 2022) observed that trackers discard low-confidence boxes, exactly the ones that correspond to occluded objects. It associates in two rounds: first high-score detections with all tracks, then the remaining tracks with low-score detections, using IoU. No appearance model. On MOT17 test it reached 80.3 MOTA, 77.3 IDF1 and 63.1 HOTA at 30 FPS on a V100. The idea is generic: applying it to nine trackers improved IDF1 by 1–10 points.

### 2.5 Fixing SORT's motion model

- **OC-SORT** (Cao et al., CVPR 2023): a Kalman filter trusts its linear prediction during occlusion and accumulates error. OC-SORT uses observations to build a virtual trajectory and re-updates the filter, and adds observation-centric momentum. It runs at 700+ FPS on CPU and is especially strong on DanceTrack's non-linear motion.
- **BoT-SORT** (Aharon et al., 2022): camera-motion compensation, a better Kalman state vector, and appearance; 80.5 MOTA / 80.2 IDF1 / 65.0 HOTA on MOT17.

### 2.6 Joint detection and end-to-end tracking

- **FairMOT** (2020): CenterNet detector plus a re-ID branch, trained jointly, one pass over the image.
- **CenterTrack** (2020): takes two frames plus the previous detections and regresses centres and offsets; 67.3 MOTA on MOT17 at 22 FPS.
- **TransTrack** (2020) and **TrackFormer** (2021): DETR-style set prediction; the previous frame's object queries become the current frame's track queries. TransTrack reports 74.5 MOTA on MOT17.
- **MOTR** (2021/22): track queries persist through the whole video with tracklet-aware label assignment; +6.5 HOTA over ByteTrack on DanceTrack.

### 2.7 Metrics

- **MOTA** (CLEAR MOT, Bernardin & Stiefelhagen 2008): `1 − (FN + FP + IDSW) / GT`. A single number dominated by detection errors; an ID switch costs one error no matter how long the wrong identity persists.
- **MOTP**: average distance between matched boxes.
- **IDF1** (Ristani et al., 2016): the ratio of correctly identified detections to the average number of ground-truth and predicted detections. Identity-centric.
- **HOTA** (Luiten et al., IJCV 2020): `sqrt(DetA × AssA)`, averaged over localisation thresholds. It explicitly balances detection and association and decomposes into five error types.
- Also fragmentation, mostly-tracked / mostly-lost, FP and FN counts.

The lesson from the metric zoo: a tracker that finds every box but swaps identities can have high MOTA and poor IDF1. Report both, or HOTA.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="A track lifecycle. A new box starts tentative, becomes confirmed after min_hits matches, goes lost after a miss while the Kalman filter keeps predicting, is re-matched within max_age, and is deleted afterwards. ByteTrack adds a second matching round for low-score boxes before a track is declared lost.">
<defs><marker id="r286a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="r286b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Track lifecycle (SORT family)</text>
<rect class="bx" x="20" y="44" width="96" height="34" rx="4"/>
<text class="s" x="68" y="65" text-anchor="middle">tentative</text>
<rect class="bxa" x="136" y="44" width="96" height="34" rx="4"/>
<text class="s" x="184" y="65" text-anchor="middle">confirmed</text>
<rect class="bxw" x="252" y="44" width="96" height="34" rx="4"/>
<text class="s" x="300" y="65" text-anchor="middle">lost</text>
<rect class="bx" x="368" y="44" width="92" height="34" rx="4"/>
<text class="s" x="414" y="65" text-anchor="middle">deleted</text>
<path class="la" d="M116,61 H134" marker-end="url(#r286a)"/>
<text class="s m" x="124" y="38" text-anchor="middle">hits</text>
<path class="lw" d="M232,61 H250" marker-end="url(#r286b)"/>
<text class="s m" x="241" y="38" text-anchor="middle">miss</text>
<path class="lo" d="M252,86 C252,112 184,112 184,82" marker-end="url(#r286a)"/>
<text class="s ok" x="218" y="124" text-anchor="middle">re-matched</text>
<path class="lw" d="M348,61 H366" marker-end="url(#r286b)"/>
<text class="s m" x="357" y="38" text-anchor="middle">age</text>
<text class="s m" x="20" y="152">min_hits: matches before a track is reported</text>
<text class="s m" x="20" y="170">max_age: frames a lost track may coast</text>
<line class="gr" x1="20" y1="186" x2="460" y2="186"/>
<text class="h" x="20" y="210">ByteTrack: two rounds before "lost"</text>
<text class="s" x="20" y="232">round 1: high-score boxes · round 2: remaining tracks vs low-score boxes</text>
</svg>
<figcaption>A track is not a box in one frame: it has a state, a predicted motion and a lifetime, and ByteTrack squeezes one more match in before giving up.</figcaption>
</figure>

## 3. Pose estimation

### 3.1 Outputs

A pose is a set of keypoints with confidence per instance: 17 for COCO body, 33 for MediaPipe/BlazePose, 21 per hand, 68 or 468 for face, and task-specific skeletons for animals. Two output heads dominate:

- **Heatmaps** `(K, H/4, W/4)`, one channel per joint with a Gaussian around the true location; the coordinate is the argmax (or a soft-argmax for sub-pixel accuracy).
- **Direct regression** of `(x, y)` per joint, cheaper but historically less accurate; integral pose regression bridges the two.

### 3.2 Top-down

Detect every person, crop, run a keypoint network per crop.

- **Mask R-CNN** (He et al., 2017) added a keypoint head: a small heatmap branch on each RoI, with only a small overhead over the detector, and won the COCO keypoint track.
- **HRNet** (Sun et al., 2019) keeps a high-resolution branch alive in parallel with lower-resolution branches and fuses repeatedly, instead of recovering resolution at the end. It became the standard top-down backbone.
- **ViTPose** (2022): a plain, non-hierarchical ViT backbone with a light decoder; scales from 100M to 1B parameters and reaches 81.1 AP on COCO test-dev.
- **RTMPose** (2023): real-time engineering; RTMPose-m reaches 75.8 AP on COCO at 90+ FPS on an Intel i7 CPU and 430+ FPS on a GTX 1660 Ti.
- **BlazePose / MediaPipe** (2020): on-device; 33 keypoints, 30+ FPS on a Pixel 2, using both heatmaps and regression with a person detector and a pose tracker.

Top-down accuracy is high because each person is large in its crop, but cost grows linearly with the number of people.

### 3.3 Bottom-up

Find every keypoint in the image once, then group them.

- **OpenPose** (Cao et al., CVPR 2017): a two-branch network outputs part confidence maps and **Part Affinity Fields** (PAFs), 2D vector fields pointing from one joint to the next. Greedy matching along the PAF between candidate pairs assembles skeletons. It won the COCO 2016 keypoints challenge and runs in one pass regardless of crowd size.
- **HigherHRNet** (Cheng et al., CVPR 2020): high-resolution feature pyramid for scale-aware bottom-up estimation, 70.5 AP on COCO test-dev, robust on CrowdPose.

Grouping is the hard part: PAFs, associative embeddings, or learned identity maps. Overlapping bodies are where bottom-up loses.

### 3.4 Metrics

- **OKS** (COCO): for each visible joint, `exp(−d² / (2 s² k²))`, where `d` is the joint error, `s = sqrt(object area)` the scale, and `k` a per-joint constant (wrists are forgiving, noses are not). OKS is averaged over joints, then AP is averaged over OKS thresholds 0.50:0.05:0.95 with max 20 detections.
- **PCK / PCKh** (MPII): fraction of joints within a threshold, usually 0.5 × head segment length (PCKh@0.5).
- **MPJPE** for 3D: mean per-joint position error in millimetres; `MPJPE-PA` after Procrustes alignment to remove global rotation/scale.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="A 7 by 7 keypoint heatmap with a peak at the true joint. The coordinate is the argmax of the heatmap. OKS compares the predicted and true joint: a small error gives an OKS near 1, a large error gives near 0, and the tolerance is wider for a large object or a joint with a large constant k.">
<defs><marker id="r286c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Heatmap → coordinate → OKS</text>
<text class="s m" x="20" y="48">one channel per joint</text>
<rect class="bx" x="20" y="58" width="140" height="140"/>
<path class="gr" d="M40,58 V198 M60,58 V198 M80,58 V198 M100,58 V198 M120,58 V198 M140,58 V198 M20,78 H160 M20,98 H160 M20,118 H160 M20,138 H160 M20,158 H160 M20,178 H160"/>
<rect class="bxa" x="80" y="118" width="20" height="20"/>
<rect class="bx" x="60" y="98" width="20" height="20" fill-opacity="0.55"/>
<rect class="bx" x="100" y="118" width="20" height="20" fill-opacity="0.55"/>
<rect class="bx" x="80" y="98" width="20" height="20" fill-opacity="0.55"/>
<rect class="bx" x="80" y="138" width="20" height="20" fill-opacity="0.55"/>
<text class="s ac" x="90" y="133" text-anchor="middle">peak</text>
<text class="s m" x="90" y="216" text-anchor="middle">7×7, stride 4</text>
<path class="la" d="M166,128 H204" marker-end="url(#r286c)"/>
<text class="s" x="210" y="120">argmax →</text>
<text class="mono s ac" x="210" y="140">(x, y, conf)</text>
<text class="s m" x="20" y="244">OKS = mean exp(−d² / (2 s² k²)): wider tolerance for big objects and easy joints</text>
</svg>
<figcaption>The network outputs a blurred map, not a coordinate; the peak becomes the joint, and OKS turns the distance to the truth into a scale-aware score.</figcaption>
</figure>

### 3.5 3D pose and body models

Monocular 3D pose is ambiguous: many 3D configurations project to the same 2D joints. Two families:

- **Lifting**: estimate 2D keypoints, then predict 3D with a network. VideoPose3D (Pavllo et al., CVPR 2019) uses dilated temporal convolutions over 2D keypoints and a semi-supervised back-projection loss; it improved Human3.6M MPJPE by 6 mm (11% error reduction) over the previous best.
- **Model fitting**: fit a parametric body model such as SMPL (Loper et al., SIGGRAPH Asia 2015) to image evidence, often with a neural regressor predicting its parameters.

Multi-view setups triangulate and remove much of the ambiguity; monocular setups lean on priors and temporal context.

### 3.6 Pose tracking

PoseTrack (Andriluka et al., CVPR 2018) evaluates joint multi-person pose estimation and articulated tracking in video: per-frame poses plus persistent person IDs, scored with pose mAP and tracking metrics. Systems either track boxes first and pose per box, or pose first and associate skeletons (PoseFlow-style). Appearance and flow both help across occlusion.

### 3.7 Animals and objects

- **DeepLabCut** (Mathis et al., 2018): transfer-learn a human-pose network on a few hundred labelled frames; reaches human-level tracking of arbitrary body parts of mice, flies and more.
- **SLEAP** (Pereira et al., Nature Methods 2022): multi-animal pose tracking with both bottom-up (PAF-based) and top-down pipelines, identity tracking by motion or appearance, and speeds above 800 FPS at 1024×1024.
- **6D object pose**: predict 2D keypoints or pixel-wise vectors then solve PnP with RANSAC. PVNet (Peng et al., 2019) votes for keypoints from every pixel, which handles occlusion and truncation, and reports gains on LINEMOD, Occlusion LINEMOD and YCB-Video. FoundationPose (Wen et al., 2023) unifies model-based and model-free 6D pose estimation and tracking for novel objects at test time.

## 4. How the pieces fit

A wildlife or sports pipeline might run:

```
frames ──► optical flow ──► motion mask / stabilisation
        ──► detector ──► boxes ──► tracker (SORT/ByteTrack) ──► IDs
                                         └──► pose per ID ──► keypoint tracks
                                                                 └──► action / behaviour
```

Design choices that matter more than the paper numbers:

- **Online or offline?** A camera trap can batch-process; a robot cannot. Most online trackers are one frame behind by construction.
- **Detector first.** Both SORT and ByteTrack show that association improvements are small next to detector improvements.
- **Identity is the fragile part.** Occlusion, similar appearance and non-linear motion each break a different tracker (DanceTrack exists precisely to expose the last one).
- **Pose inherits the box.** A top-down pose model cannot recover from a missed detection; a bottom-up one can, but may merge overlapping animals.
- **Metrics select behaviour.** Optimise MOTA and you get a good detector; optimise IDF1 or HOTA and you get better identities.

## 5. Gotchas

- Optical flow assumes brightness constancy: night IR video, flickering lights and specular surfaces break it.
- Flow is undefined at occlusions; benchmarks exclude them, real systems must detect them (forward-backward consistency is the cheap check).
- Kalman filters assume linear motion. Dancers, athletes and fleeing animals do not move linearly; OC-SORT's observation-centric fix exists for this.
- Appearance embeddings trained on pedestrians transfer poorly to animals, where individuals often look identical.
- Heatmap resolution caps precision: a stride-4 map quantises joints to 4 px before any refinement.
- Left/right joints are a classic silent failure; flip tests expose it.
- MOTA is not comparable across datasets and rewards conservative trackers differently from IDF1; always report the metric pair.
- Pose "AP" on COCO is OKS-based AP, not IoU-based AP; the numbers are not comparable to detection AP.

## Sources

- Lucas & Kanade, *An Iterative Image Registration Technique with an Application to Stereo Vision*, IJCAI 1981 (OpenCV tutorial summarises the flow derivation: https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
- Horn & Schunck, *Determining Optical Flow*, Artificial Intelligence 17, 1981 (https://en.wikipedia.org/wiki/Horn%E2%80%93Schunck_method)
- Farnebäck, *Two-Frame Motion Estimation Based on Polynomial Expansion*, SCIA 2003 (https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
- FlowNet: https://arxiv.org/abs/1504.06852 · FlowNet 2.0: https://arxiv.org/abs/1612.01925 · SPyNet: https://arxiv.org/abs/1611.00850
- PWC-Net: https://arxiv.org/abs/1709.02371 · LiteFlowNet: https://arxiv.org/abs/1805.07036 · RAFT: https://arxiv.org/abs/2003.12039 · GMFlow: https://arxiv.org/abs/2111.13680
- Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960 (https://en.wikipedia.org/wiki/Kalman_filter)
- Kuhn, *The Hungarian Method for the Assignment Problem*, 1955 (https://en.wikipedia.org/wiki/Hungarian_algorithm)
- SORT: https://arxiv.org/abs/1602.00763 · DeepSORT: https://arxiv.org/abs/1703.07402 · ByteTrack: https://arxiv.org/abs/2110.06864
- OC-SORT: https://arxiv.org/abs/2203.14360 · BoT-SORT: https://arxiv.org/abs/2206.14651 · FairMOT: https://arxiv.org/abs/2004.01888 · CenterTrack: https://arxiv.org/abs/2004.01177
- TransTrack: https://arxiv.org/abs/2012.15460 · TrackFormer: https://arxiv.org/abs/2101.02702 · MOTR: https://arxiv.org/abs/2105.03247
- MOTChallenge: https://arxiv.org/abs/1504.01942 · DanceTrack: https://arxiv.org/abs/2111.14690 · HOTA: https://arxiv.org/abs/2009.07736
- CLEAR MOT (MOTA/MOTP): Bernardin & Stiefelhagen, EURASIP JIVP 2008 · IDF1: Ristani et al., ECCV workshop 2016 (both cited in https://github.com/cheind/py-motmetrics)
- OpenPose: https://arxiv.org/abs/1611.08050 · HRNet: https://arxiv.org/abs/1902.09212 · HigherHRNet: https://arxiv.org/abs/1908.10357 · Mask R-CNN: https://arxiv.org/abs/1703.06870
- BlazePose: https://arxiv.org/abs/2006.10204 · ViTPose: https://arxiv.org/abs/2204.12484 · RTMPose: https://arxiv.org/abs/2303.07399
- COCO keypoint evaluation (OKS, sigmas, AP range): https://cocodataset.org/#keypoints-eval and https://github.com/cocodataset/cocoapi (cocoeval.py)
- MPII Human Pose: http://human-pose.mpi-inf.mpg.de/ · PoseTrack: https://arxiv.org/abs/1710.10000
- VideoPose3D: https://arxiv.org/abs/1811.11742 · SMPL: Loper et al., ACM TOG 34(6), 2015
- DeepLabCut: https://arxiv.org/abs/1804.03142 · SLEAP: https://www.nature.com/articles/s41592-022-01426-1
- PVNet: https://arxiv.org/abs/1812.11788 · FoundationPose: https://arxiv.org/abs/2312.08344
