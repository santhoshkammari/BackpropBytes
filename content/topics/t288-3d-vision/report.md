# 3D vision

## Idea

A camera turns a 3D world into a 2D grid of numbers. 3D vision is the inverse problem: recover *where* things are, not just what they look like. Depth maps, point clouds, camera pose, 3D boxes, meshes and radiance fields are all answers to that question.

The projection throws one dimension away, so every 3D answer has to get it back from somewhere:

- a second view (stereo, multi-view stereo),
- a sensor that measures range directly (LiDAR, time-of-flight, structured light),
- motion over time (structure from motion, SLAM),
- or a learned prior about how the world usually looks (monocular depth estimation).

This note follows that chain: the geometry first, then depth from one image and from two, then the data structures (point clouds), then networks that consume them (PointNet), then the two workhorses of outdoor 3D perception (voxels and LiDAR detection).

Why it matters: a self-driving car needs metres, not pixels; a robot arm needs a grasp pose in 3D; AR needs to know which pixels are in front; a factory inspection cell needs to measure a part, not classify a photo.

## Spatial understanding fundamentals

### Every number needs a frame

A point `(x, y, z)` is meaningless until you say which coordinate frame it lives in. Real 3D pipelines juggle several:

- **World / map frame** — fixed, lets you accumulate over time.
- **Ego frame** — the vehicle or robot body.
- **Camera frame** — the optical centre, with the image plane in front.
- **LiDAR frame** — the spinning sensor.
- **Image frame** — pixels `(u, v)`.

KITTI is a good example of the trap: its camera coordinates are `x` right, `y` down, `z` forward, while its Velodyne coordinates are `x` forward, `y` left, `z` up. Mixing them silently rotates your scene by 90 degrees.

Frames are related by **rigid transforms**: a rotation `R` and a translation `t`,

```
X_cam = R · X_world + t
```

`R` is in SO(3) (`RᵀR = I`, `det R = +1`). In homogeneous coordinates the same transform is a 4×4 matrix, so a chain of frames is a chain of matrix products. Six numbers (3 rotation, 3 translation) describe the pose; Euler angles are convenient but gimbal-lock, quaternions are the usual internal representation.

### The pinhole camera

A 3D point `(X, Y, Z)` in the camera frame lands on the image plane by similar triangles:

```
u = fx · X / Z + cx
v = fy · Y / Z + cy
```

with the intrinsic matrix

```
K = [ fx   0   cx
      0    fy  cy
      0    0    1 ]
```

`fx`, `fy` are focal lengths in pixels, `(cx, cy)` is the principal point. In homogeneous form the whole camera is one 3×4 matrix:

```
s · [u, v, 1]ᵀ = K · [R | t] · [X, Y, Z, 1]ᵀ
```

OpenCV's documentation states plainly that `s` is an arbitrary projective scale, not a physical quantity: that single `s` is exactly the depth that the projection erased.

Real lenses bend straight lines. The standard model adds radial distortion `(k1, k2, k3)` and tangential distortion `(p1, p2)`, estimated during calibration with a checkerboard. Undistort before you project; otherwise a 2-pixel error at the image edge becomes a big 3D error.

### Depth is the missing coordinate

For every pixel there is a whole ray of 3D points that project to it. Given the depth `Z` you can pick one:

```
X = (u - cx) · Z / fx
Y = (v - cy) · Z / fy
```

So a **depth map plus intrinsics is a point cloud**. That single line connects the depth-estimation half of this note to the point-cloud half. Without `Z` you can only say "somewhere along this ray".

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: a 3D point goes through the camera projection to one pixel. Bottom: many 3D points along the same ray all land on the same pixel, so depth cannot be recovered from the image alone. Given Z, the pixel is backprojected to a point cloud.">
<defs><marker id="t288a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t288a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Forward: 3D point → pixel</text>
<circle class="fa" cx="40" cy="52" r="4"/><text class="s mono" x="52" y="56">(X, Y, Z)</text>
<path class="ln" d="M120,52 H168" marker-end="url(#t288a1)"/>
<rect class="bxa" x="170" y="34" width="120" height="36" rx="5"/><text class="s" x="230" y="56" text-anchor="middle">K [R | t]</text>
<path class="ln" d="M290,52 H338" marker-end="url(#t288a1)"/>
<rect class="bx" x="340" y="30" width="120" height="44" rx="4"/>
<text class="s mono" x="400" y="48" text-anchor="middle">u = fx·X/Z + cx</text>
<text class="s mono" x="400" y="64" text-anchor="middle">v = fy·Y/Z + cy</text>
<text class="h" x="20" y="112">Inverse: same pixel, many depths</text>
<circle class="fa" cx="40" cy="270" r="5"/><text class="s m" x="30" y="290">camera centre</text>
<line class="gr" x1="240" y1="150" x2="240" y2="270"/>
<text class="s m" x="246" y="164">image plane</text>
<circle class="fo" cx="240" cy="228" r="4"/><text class="s ok" x="232" y="222" text-anchor="end">pixel</text>
<circle class="fo" cx="300" cy="216" r="4"/>
<circle class="fw" cx="360" cy="204" r="4"/>
<circle class="fm" cx="420" cy="191" r="4"/>
<path class="la" d="M40,270 L420,191" marker-end="url(#t288a2)"/>
<text class="s ok" x="300" y="240">A</text>
<text class="s wa" x="360" y="228">B</text>
<text class="s m" x="428" y="187">C</text>
<text class="s" x="310" y="262">same ray, same pixel</text>
<text class="h" x="20" y="310">Given Z and K: X = (u−cx)·Z/fx, Y = (v−cy)·Z/fy</text>
<text class="s m" x="20" y="330">→ a point cloud in the camera frame</text>
</svg>
<figcaption>Projection is many-to-one: a pixel is a ray. Depth is what turns the ray back into a point.</figcaption>
</figure>

### Two views and the epipolar constraint

With two calibrated views, a point in the left image cannot match anywhere in the right one: it must lie on the **epipolar line**, the image of the ray in the other camera. This is the geometry behind stereo:

```
x'ᵀ · E · x = 0        E = [t]× · R   (essential matrix, calibrated)
x'ᵀ · F · x = 0        F = K'⁻ᵀ · E · K⁻¹   (fundamental matrix, pixels)
```

If the cameras are **rectified** (rotated so the image planes are parallel and the epipolar lines horizontal), matching reduces to searching along the same row. That is the single most important practical trick in stereo.

### Scale ambiguity

A monocular camera moving through a scene recovers geometry only **up to an unknown scale**: a small model filmed close up looks exactly like a large one filmed far away. Structure from motion gives you a consistent shape and camera path, not metres. Scale comes from something external: a known baseline (stereo), an IMU, GPS, or a learned prior. This is why monocular depth models are usually described as *relative* depth.

### Structure from motion and SLAM

- **SfM** (offline): detect features, match, estimate camera geometry, triangulate, then **bundle adjustment** jointly refines poses and 3D points by minimising reprojection error. COLMAP is the standard open pipeline for SfM and multi-view stereo.
- **SLAM** (online): the same estimation running on a robot, plus **loop closure**: recognising a place you have seen before and correcting accumulated drift. ORB-SLAM does tracking, local mapping and loop closing with the same ORB features throughout.

The output of SfM is a sparse point cloud and camera poses; multi-view stereo (MVSNet and friends) then densifies it.

### Sensors: what each one actually gives you

| Sensor | Measures | Dense? | Metric? | Typical failure |
|---|---|---|---|---|
| Monocular camera | 2D intensity | yes | no | scale, occlusion |
| Stereo camera | two views, disparity | yes | yes, with baseline | textureless, range limit |
| LiDAR | time-of-flight range, 360° | sparse | yes | rain, low reflectivity, sparsity at range |
| RGB-D (structured light / ToF) | depth + colour | yes | yes (short range) | sunlight, reflective surfaces |
| Radar | range and Doppler | very sparse | yes | low angular resolution |
| IMU / GPS | motion, position | — | yes | drift, no indoor GPS |

The rest of this note assumes you can convert between these: calibrate the camera, transform the LiDAR into the camera frame, and fuse.

## Monocular depth estimation

The task: one RGB image in, a depth (or inverse-depth) map out, one value per pixel.

It is possible at all because the world gives cues: perspective, texture gradients, occlusion, shading, defocus, the horizon line, familiar object sizes. A network learns those cues from data. But the cues are *priors*, not measurements, so the result is only as good as the prior and the data it saw.

### Relative vs metric

- **Relative depth** (or disparity / inverse depth): correct ordering and structure, but an unknown scale and shift. This is what most large models predict.
- **Metric depth**: metres. Needs metric supervision, camera intrinsics, or a second sensor.

The distinction is the most common source of broken downstream code. A beautiful depth visualisation is not a measurement. If your application needs metres (grasping, collision distance), you must either use a metric model, or fit scale (and sometimes shift) from a few known points.

### A short history

- **Eigen, Puhrsch & Fergus (2014)** showed a deep network can do it: a coarse global stack predicts the overall layout, a fine local stack refines details, and a **scale-invariant error** measures depth relations rather than absolute scale. It set the template for a decade.
- **MiDaS** (Ranftl et al., 2019/2020) attacked the data problem. Depth datasets disagree on scale and shift, so it predicts **disparity up to scale and shift** and trains with scale- and shift-invariant losses, mixing five diverse datasets (including 3D films). The result transfers zero-shot to unseen datasets.
- **Depth Anything** (Yang et al., 2024) scaled the data instead of the architecture: a data engine collected and automatically annotated about **62 million unlabeled images**, plus strong augmentation and semantic auxiliary supervision from a pretrained encoder. It is a foundation model for relative depth, and metric fine-tuning on NYUv2 and KITTI set new supervised numbers.
- **Depth Anything V2** (Yang et al., 2024) replaced labelled real images with synthetic labelled data, enlarged the teacher, and taught students through large-scale pseudo-labelled real images. Models span **25M to 1.3B parameters** and are more than **10× faster** than Stable-Diffusion-based depth models at the time, with better accuracy.

### Losses and metrics

Depth losses live in log or disparity space because that matches how depth errors feel: being 1 m off at 2 m is terrible, at 100 m is nothing.

- **Scale-invariant** (Eigen): work with `log d − log d*`; the error is insensitive to a global scale.
- **Scale- and shift-invariant** (MiDaS): align prediction and target by their scale and shift in disparity space, then compute a robust dense loss.
- **Ordinal / ranking**: compare which of two points is nearer (robust, easy to annotate).
- **SiLog**: variance of the log difference.
- **Edge-aware smoothness**: regularise flat regions, not object boundaries.

Standard evaluation metrics:

```
AbsRel = (1/N) Σ |d − d*| / d*
RMSE   = sqrt( (1/N) Σ (d − d*)² )
δ1     = fraction of pixels with max(d/d*, d*/d) < 1.25
```

Always check how a paper aligns prediction and ground truth before comparing numbers: a scale-and-shift alignment flatters a relative model, and clipping the evaluation range (e.g. KITTI to 80 m) changes the RMSE a lot.

### Where it fails, and what to do

- **Textureless walls, skies, transparent or mirror surfaces** have no reliable cue.
- **Scale**: never feed a monocular depth map into a metric planner without a scale source.
- **Dynamic objects** can be sharper or blurrier than the static scene.
- **Domain shift**: indoor NYU-trained models underperform on driving scenes and vice versa.
- **Occlusion boundaries** bleed; joint depth-edge refinement helps.

What it is genuinely good for: AR occlusion, depth-conditioned image generation (ControlNet), pseudo-LiDAR for detection, robotics navigation, 3D scene understanding, and as a strong prior inside a multi-sensor system.

## Stereo depth from disparity

A stereo rig is two cameras with a fixed, calibrated baseline `B`. After rectification the two images are row-aligned, so a point at the same world location appears at `x_L` in the left image and `x_R` in the right. The **disparity** is

```
d = x_L − x_R
```

From similar triangles: `x_L = f·X/Z` and `x_R = f·(X − B)/Z`, so

```
d = f · B / Z        ⇔        Z = f · B / d
```

OpenCV's depth-map tutorial gives exactly `disparity = B·f/Z`. Units matter: `f` in pixels, `B` in metres, `d` in pixels gives `Z` in metres.

### The error grows with the square of depth

Differentiate:

```
Z = fB/d   ⇒   dZ/dd = −fB/d² = −Z²/(fB)
ΔZ ≈ (Z² / (fB)) · Δd
```

Worked example with `f = 700 px`, `B = 0.5 m` (so `fB = 350 m·px`):

| Depth Z | Disparity d | Depth error for 1 px |
|---|---|---|
| 10 m | 35 px | 0.29 m |
| 25 m | 14 px | 1.79 m |
| 50 m | 7 px | 7.14 m |
| 100 m | 3.5 px | 28.6 m |

This is why stereo is a near-range sensor, why sub-pixel matching matters, and why long-range depth needs a larger baseline or another sensor. It also explains why depth networks often predict inverse depth: in disparity space the error is uniform, in depth space it explodes.

### The matching pipeline

Classical stereo is four steps:

1. **Matching cost** per candidate disparity: absolute differences, census transform (robust to exposure), normalised cross-correlation.
2. **Aggregation**: average or smooth costs in a window / along paths, because a single pixel is ambiguous.
3. **Disparity selection**: winner-take-all, or a global optimisation such as **semi-global matching** (SGM), which approximates a 2D smoothness MRF with 1D paths.
4. **Refinement**: sub-pixel parabola, left-right consistency check (a pixel is valid if the forward and backward matches agree), hole filling, median filter.

Deep stereo replaces steps 1-3 with a network:

- **PSMNet** (2018): siamese feature extractor, spatial pyramid pooling, a 4D cost volume, 3D convolutions, stacked hourglass refinement.
- **RAFT-Stereo** (2021): builds on the RAFT optical-flow idea; a multilevel correlation volume and ConvGRU iterations, refining disparity instead of predicting it once.
- **FoundationStereo** (2025): a large synthetic dataset (1M stereo pairs) and self-curation for zero-shot generalisation.

### Datasets

- **Middlebury** (Scharstein & Szeliski): carefully captured indoor pairs with ground-truth disparity; the reference for classical benchmarking.
- **KITTI 2015**: 200 training and 200 test scenes derived from the Scene Flow dataset, with moving objects and LiDAR-based ground truth.
- **Synthetic** (Scene Flow): perfect ground truth, used for pretraining.

### Failure modes

Textureless surfaces (a white wall), repetitive patterns (fences, glass facades), occlusions (visible in one eye only), transparent or specular objects, exposure differences, rolling shutter, and miscalibration. **Active stereo** (project a pattern, as Kinect does) fixes the textureless case in indoor settings.

Stereo vs monocular: stereo gives metric scale from the baseline and is much better at close range, but needs two synced cameras, a rigid rig, calibration, and it degrades with distance. Monocular has no baseline and needs a learned prior, but is cheap and works anywhere.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top view of a stereo rig: left and right camera centres separated by baseline B, a scene point P at depth Z. The same point lands at xL in the left image and xR in the right image; disparity d equals xL minus xR, and similar triangles give Z = f times B divided by d.">
<defs><marker id="t288b1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="t288b2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Stereo: depth from disparity</text>
<circle class="fa" cx="90" cy="150" r="5"/><circle class="fa" cx="270" cy="150" r="5"/>
<line class="la" x1="90" y1="150" x2="270" y2="150"/>
<text class="s ac" x="180" y="170" text-anchor="middle">B</text>
<circle class="fo" cx="150" cy="50" r="5"/><text class="s ok" x="160" y="46">P</text>
<path class="la" d="M150,50 L90,150" marker-end="url(#t288b1)"/>
<path class="la" d="M150,50 L270,150" marker-end="url(#t288b1)"/>
<path class="ln dash" d="M150,50 V150"/>
<text class="s" x="156" y="108">Z</text>
<path class="lo" d="M160,196 H198" marker-end="url(#t288b2)"/>
<text class="s ok" x="180" y="190" text-anchor="middle">d</text>
<text class="s wa" x="206" y="200">xL</text>
<text class="s wa" x="154" y="200" text-anchor="end">xR</text>
<rect class="bx" x="60" y="212" width="240" height="28" rx="3"/>
<text class="s m" x="68" y="230">left image</text>
<circle class="fw" cx="200" cy="226" r="4"/>
<rect class="bx" x="60" y="256" width="240" height="28" rx="3"/>
<text class="s m" x="68" y="274">right image</text>
<circle class="fw" cx="160" cy="270" r="4"/>
<text class="mono" x="320" y="210">d = f·B/Z</text>
<text class="mono ac" x="320" y="232">Z = f·B/d</text>
<text class="s m" x="320" y="258">1 px error at</text>
<text class="s m" x="320" y="274">50 m ≈ 7 m</text>
</svg>
<figcaption>The same point sits at xL in the left image and xR in the right; the shift is disparity, and depth is inversely proportional to it.</figcaption>
</figure>

## Point cloud representations

### What a point cloud is

```
P = { p_i }ᵢ₌₁…ₙ ,   p_i = (x, y, z [, intensity, ring, colour, normal, …])
```

A **set**, not a tensor with axes: no order, no connectivity, variable size. That is exactly what makes it easy to acquire and awkward for neural networks.

### How you get one

- **LiDAR**: fire a pulse, measure the round trip, `d = c·t/2` with `c = 299,792,458 m/s`. A spinning 64-beam KITTI Velodyne runs at **10 Hz** and produces about **100k points per cycle**. The beam pattern gives rings whose spacing grows with distance: the farther the surface, the sparser it is.
- **Time-of-flight / structured-light depth cameras**: per-pixel depth, then backproject with `K`. Short range, indoor.
- **SfM / multi-view stereo**: triangulated points from images.
- **Simulation**: render synthetic scenes with perfect depth.

### The representation zoo

| Representation | Shape | Good for | Cost |
|---|---|---|---|
| Raw point set | `(N, 3+C)` | exact geometry, no quantisation | unordered, sparse |
| Voxel grid | `(D, H, W, C)` | 3D convolution, occupancy networks | memory grows cubically |
| Pillars / columns | `(H, W, C)` | fast 2D conv on bird's-eye view | loses height detail |
| Bird's-eye view (BEV) | `(H, W, C)` | driving detection, no overlap | squashes z |
| Range image | `(beams, azimuth, C)` | compact, fast, 360° | occlusion, distortion |
| Multi-view / mesh | surface | rendering, simulation | topology, reconstruction |
| Implicit field | MLP or Gaussians | novel views, compression | slow or memory heavy |
| TSDF | `(D, H, W)` signed distance | fusion, mapping | fixed resolution |

Two extremes worth knowing:

- **Explicit**: a point cloud, a mesh, a voxel grid, Gaussians. Easy to inspect and edit; memory scales with resolution.
- **Implicit**: NeRF stores a function `(x, y, z, θ, φ) → (r, g, b, σ)` queried along rays; Occupancy Networks store a classifier "is this point inside the shape?"; 3D Gaussian Splatting goes back to explicit primitives for real-time rendering.

Open3D is the standard Python toolbox: read/write point clouds, voxel downsample, estimate normals, run KD-trees, reconstruct surfaces.

<figure class="dg">
<svg viewBox="0 0 520 330" role="img" aria-label="Four representations of 3D data: a raw point cloud as scattered points with shape N by 3; a voxel grid as stacked cubes with shape H by W by D; a bird's-eye-view or pillar map as a top-down grid with boxes; and an implicit field drawn as a blob queried by a ray, standing for NeRF or Gaussian splatting.">
<text class="h" x="20" y="22">Four ways to hold the same 3D scene</text>
<text class="s" x="20" y="46">raw points</text>
<circle class="fa" cx="40" cy="80" r="3"/><circle class="fo" cx="70" cy="66" r="3"/><circle class="fw" cx="96" cy="92" r="3"/><circle class="fa" cx="58" cy="112" r="3"/><circle class="fo" cx="120" cy="74" r="3"/><circle class="fw" cx="110" cy="118" r="3"/><circle class="fa" cx="82" cy="132" r="3"/><circle class="fo" cx="140" cy="104" r="3"/>
<text class="mono s m" x="20" y="156">(N, 3+C)</text>
<line class="gr" x1="170" y1="34" x2="170" y2="160"/>
<text class="s" x="190" y="46">voxels</text>
<rect class="bx" x="200" y="50" width="34" height="30"/><rect class="bxa" x="234" y="50" width="34" height="30"/><rect class="bx" x="268" y="50" width="34" height="30"/>
<rect class="bx" x="200" y="80" width="34" height="30"/><rect class="bx" x="234" y="80" width="34" height="30"/><rect class="bxa" x="268" y="80" width="34" height="30"/>
<rect class="bxa" x="200" y="110" width="34" height="30"/><rect class="bx" x="234" y="110" width="34" height="30"/><rect class="bx" x="268" y="110" width="34" height="30"/>
<text class="mono s m" x="190" y="158">(H, W, D, C)</text>
<line class="gr" x1="330" y1="34" x2="330" y2="160"/>
<text class="s" x="350" y="46">BEV / pillars</text>
<rect class="bx" x="352" y="58" width="140" height="84"/>
<path class="gr" d="M352,86 H492 M352,114 H492 M387,58 V142 M422,58 V142 M457,58 V142"/>
<rect class="bxo" x="358" y="62" width="24" height="20"/><rect class="bxo" x="426" y="92" width="28" height="18"/>
<text class="mono s m" x="350" y="156">(H, W, C)</text>
<line class="gr" x1="20" y1="190" x2="500" y2="190"/>
<text class="s" x="20" y="216">implicit field (NeRF / Gaussians)</text>
<ellipse class="bxa" cx="90" cy="270" rx="46" ry="34"/>
<circle class="fa" cx="30" cy="300" r="4"/><text class="s m" x="22" y="320">camera</text>
<defs><marker id="t288d1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="la" d="M36,296 L170,250" marker-end="url(#t288d1)"/>
<text class="s" x="180" y="252">query (x, y, z, θ, φ)</text>
<text class="s" x="180" y="270">→ colour + density</text>
<text class="s m" x="180" y="290">or thousands of Gaussians</text>
<text class="mono s m" x="180" y="310">(no fixed grid)</text>
</svg>
<figcaption>The same scene as points, as a regular grid, as a top-down map, or as a queryable function. Each choice fixes what a network can do next.</figcaption>
</figure>

## PointNet and permutation invariance

### The problem

A point cloud `{p1, …, pn}` has no canonical order. A network that consumed it as a sequence would give `n!` different answers to the same input. We need a function `f` with

```
f(p1, p2, …, pn) = f(p_π(1), …, p_π(n))   for every permutation π
```

The classical fix is to sort or voxelise. PointNet's fix is simpler: build the function out of symmetric operations.

### The architecture

```
per-point MLP h (shared weights):   n × 3   → n × 64 → n × 64 → n × 64 → n × 128 → n × 1024
symmetric aggregation:              g = max over i of h(p_i)      → 1024
global MLP γ:                       1024 → 512 → 256 → k classes
```

Because `h` is applied to each point independently and `max` does not care about order,

```
f(S) = γ( max_{p∈S} h(p) )
```

is permutation invariant by construction. The paper also uses `max` (not sum or mean) because it selects the most informative points: the points that achieve the max are the "critical points" that define the shape feature, and dropping non-critical points does not change the output at all.

### Why it works: the theorem

PointNet's authors prove that this form is a **universal approximator for continuous set functions** (under Hausdorff distance): with enough width, `γ ∘ max ∘ h` can approximate any continuous function on sets. They also bound the "bottleneck" dimension by the number of critical points in the input, which explains robustness to missing points and noise.

Two more pieces:

- **T-Net** alignment: a small network predicts a 3×3 transform applied to input coordinates, and a 64×64 transform applied to features. It is regularised toward orthogonality with `‖I − A Aᵀ‖²_F`, because an orthogonal transform loses no information.
- **Segmentation**: concatenate the global 1024-d feature to each point's local feature (e.g. 64-d) and run a per-point MLP. Classification needs one answer; segmentation needs one per point.

### The limits

Max pooling keeps only the strongest responses, and the shared MLP has no notion of neighbourhood. PointNet cannot tell a dense cluster from a few scattered points well, and it ignores local geometry. **PointNet++** fixes this with a hierarchy: farthest-point sampling to choose centres, ball queries to group neighbours, a PointNet on each group, and multi-scale grouping to handle non-uniform density. Later work (Point Transformer, KPConv, PointNeXt) adds attention or learned kernels on the same set.

<figure class="dg">
<svg viewBox="0 0 500 360" role="img" aria-label="PointNet: n points of 3 coordinates go through the same shared MLP, giving n per-point features of 1024. A max over points gives one 1024 global feature. A shuffled input reaches the same global feature because max ignores order. For segmentation, the global feature is concatenated with per-point features.">
<defs><marker id="t288e1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t288e2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">PointNet: shared MLP + max = order invariance</text>
<rect class="bx" x="20" y="46" width="22" height="14"/><rect class="bx" x="20" y="64" width="22" height="14"/><rect class="bx" x="20" y="82" width="22" height="14"/><rect class="bx" x="20" y="100" width="22" height="14"/>
<text class="mono s m" x="48" y="82">n×3</text>
<path class="ln" d="M84,80 H104" marker-end="url(#t288e1)"/>
<rect class="bxa" x="108" y="44" width="92" height="72" rx="5"/><text class="s" x="154" y="70" text-anchor="middle">shared MLP</text><text class="s m" x="154" y="88" text-anchor="middle">64→1024</text><text class="s m" x="154" y="106" text-anchor="middle">same weights</text>
<path class="ln" d="M200,80 H220" marker-end="url(#t288e1)"/>
<rect class="bx" x="224" y="46" width="22" height="14"/><rect class="bx" x="224" y="64" width="22" height="14"/><rect class="bx" x="224" y="82" width="22" height="14"/><rect class="bx" x="224" y="100" width="22" height="14"/>
<text class="mono s m" x="252" y="82">n×1024</text>
<path class="ln" d="M292,80 H312" marker-end="url(#t288e1)"/>
<path class="bxa" d="M310,52 L356,52 L342,108 L324,108 Z"/>
<text class="s ac" x="333" y="84" text-anchor="middle">max</text>
<path class="ln" d="M350,80 H366" marker-end="url(#t288e1)"/>
<rect class="bxo" x="370" y="62" width="110" height="36" rx="5"/><text class="s" x="425" y="85" text-anchor="middle">global 1024</text>
<rect class="bxw" x="20" y="186" width="22" height="14"/><rect class="bxw" x="20" y="204" width="22" height="14"/><rect class="bxw" x="20" y="222" width="22" height="14"/>
<text class="s wa" x="20" y="258">shuffled order</text>
<path class="la" d="M84,210 H104" marker-end="url(#t288e2)"/>
<rect class="bxa" x="108" y="180" width="92" height="60" rx="5"/><text class="s" x="154" y="206" text-anchor="middle">same MLP</text><text class="s m" x="154" y="224" text-anchor="middle">same weights</text>
<path class="la" d="M200,210 H232" marker-end="url(#t288e2)"/>
<path class="bxa" d="M232,182 L278,182 L264,238 L246,238 Z"/>
<text class="s ac" x="253" y="214" text-anchor="middle">max</text>
<path class="la" d="M270,210 H286" marker-end="url(#t288e2)"/>
<rect class="bxw" x="290" y="192" width="180" height="36" rx="5"/><text class="s ok" x="380" y="215" text-anchor="middle">same 1024-d vector</text>
<text class="s m" x="20" y="286">max(a,b,c) = max(c,a,b): the aggregation is symmetric,</text>
<text class="s m" x="20" y="306">so every permutation of the points gives the same output.</text>
<text class="s" x="20" y="330">Segmentation: concat global 1024 with each point's 64 features</text>
<text class="s m" x="20" y="348">→ per-point MLP → n × k labels</text>
</svg>
<figcaption>Order only matters if the operations do. Shared per-point weights plus a max give the same global vector for every permutation; segmentation re-attaches that vector to each point.</figcaption>
</figure>

## Voxel-based methods

### Voxelisation is quantisation

Pick a voxel size `(vx, vy, vz)` and an axis-aligned range. Every point falls into a cell:

```
i = floor((x − x_min) / vx)
j = floor((y − y_min) / vy)
k = floor((z − z_min) / vz)
```

The grid has shape `(D, H, W)` (or `(H, W, D)` depending on convention) and each occupied cell holds a feature: at minimum the mean point, often the full list of points inside.

The trade-off is immediate:

- Small voxels keep detail but explode memory and leave almost every cell empty.
- Large voxels are cheap but merge pedestrians with the ground.

KITTI car detection in VoxelNet, for example, used `0.4 × 0.2 × 0.2 m` voxels over `[-3, 1] × [-40, 40] × [0, 70.4] m`, giving a `10 × 400 × 352` grid with at most `T = 35` points sampled per voxel.

### Why sparsity is the whole story

A `400 × 352 × 10` grid has **1,408,000** cells. A KITTI sweep has about 100k points, so at most ~7% of cells can be occupied, and after sampling usually far fewer. A dense feature tensor with 128 channels at float32 would be

```
1,408,000 × 128 × 4 bytes ≈ 721 MB
```

for one sample, before any convolution. That is why the field moved from dense 3D convolution to **sparse convolution**: compute only at active sites, gather neighbours on demand, and store a hash of coordinates. SECOND is the classic sparse-conv LiDAR detector; spconv and TorchSparse are the usual kernels.

### The model family

- **VoxelNet** (Zhou & Tuzel, 2017): the first end-to-end voxel detector. Each voxel is encoded by VFE layers (`VFE-1(7, 32)`, `VFE-2(32, 128)`): per point a 7-d input (x, y, z, intensity, plus offsets to the voxel centre), a shared MLP, then a max over the `T` points. A 3D convolutional middle section and a region proposal network produce detections. It showed voxels beat hand-crafted bird's-eye-view features on KITTI.
- **SECOND** (Yan et al., 2018): sparse convolutions, plus improvements such as angle-bin regression and IoU-based box loss. Much faster and the backbone of many later detectors.
- **PointPillars** (Lang et al., 2019): no z bins at all. Each vertical column becomes a "pillar", a PointNet encodes its points into a `C`-d vector, and the pillars are scattered into a 2D pseudo-image `(C, H, W)` that a standard 2D CNN detects on. It reached **62 Hz** on KITTI (a faster variant 105 Hz) while beating many fusion methods.
- **PV-RCNN** (Shi et al., 2020): hybrid. A voxel CNN proposes boxes and also summarises the scene into a few thousand keypoints; RoI-grid pooling then gathers point-level features for refinement. Voxels for speed and proposals, points for accurate local geometry.
- **CenterPoint** (Yin et al., 2021): anchor-free. Detect object centres in a BEV heatmap, regress size, orientation and velocity, then refine with a second stage. Tracking becomes greedy closest-point matching. It reported **65.5 NDS and 63.8 AMOTA** on nuScenes for a single model.

<figure class="dg">
<svg viewBox="0 0 500 320" role="img" aria-label="LiDAR detection pipeline: a point cloud of N points is voxelised into a sparse volume with height times width times depth cells and C channels; sparse 3D convolutions turn it into a BEV feature map of height times width times C; a detection head predicts boxes; each box has centre x y z, size l w h and yaw, and non-maximum suppression keeps the best ones.">
<defs><marker id="t288f1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t288f2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">LiDAR → voxels → BEV → 3D boxes</text>
<text class="s m" x="20" y="48">point cloud</text>
<circle class="fa" cx="34" cy="76" r="2.5"/><circle class="fo" cx="48" cy="66" r="2.5"/><circle class="fw" cx="62" cy="86" r="2.5"/><circle class="fa" cx="42" cy="100" r="2.5"/><circle class="fo" cx="72" cy="104" r="2.5"/><circle class="fw" cx="58" cy="118" r="2.5"/><circle class="fa" cx="80" cy="76" r="2.5"/><circle class="fo" cx="30" cy="112" r="2.5"/>
<text class="mono s m" x="20" y="138">(N, 4)</text>
<path class="ln" d="M96,96 H126" marker-end="url(#t288f1)"/>
<rect class="bx" x="128" y="56" width="78" height="80"/>
<path class="gr" d="M128,76 H206 M128,96 H206 M128,116 H206 M154,56 V136 M180,56 V136"/>
<rect class="bxa" x="130" y="58" width="22" height="16"/><rect class="bxa" x="156" y="98" width="22" height="16"/><rect class="bxa" x="182" y="78" width="22" height="16"/><rect class="bxa" x="130" y="118" width="22" height="16"/>
<text class="s m" x="167" y="152" text-anchor="middle">voxelise</text>
<text class="mono s m" x="167" y="168" text-anchor="middle">(H, W, D, C)</text>
<path class="ln" d="M206,96 H226" marker-end="url(#t288f1)"/>
<rect class="bxa" x="228" y="60" width="110" height="72" rx="5"/><text class="s" x="283" y="88" text-anchor="middle">sparse 3D</text><text class="s" x="283" y="106" text-anchor="middle">conv</text><text class="s m" x="283" y="124" text-anchor="middle">active sites</text>
<path class="ln" d="M338,96 H354" marker-end="url(#t288f1)"/>
<rect class="bxo" x="356" y="56" width="110" height="80"/>
<path class="gr" d="M356,76 H466 M356,96 H466 M356,116 H466 M384,56 V136 M412,56 V136 M440,56 V136"/>
<rect class="bxw" x="386" y="58" width="26" height="18"/><rect class="bxw" x="414" y="98" width="24" height="18"/>
<text class="s m" x="411" y="152" text-anchor="middle">BEV feature map</text>
<text class="mono s m" x="411" y="168" text-anchor="middle">(H, W, C)</text>
<path class="ln" d="M411,136 V184" marker-end="url(#t288f1)"/>
<rect class="bxa" x="326" y="186" width="170" height="46" rx="5"/><text class="s" x="411" y="205" text-anchor="middle">detection head</text><text class="s m" x="411" y="223" text-anchor="middle">heatmap + boxes</text>
<path class="ln" d="M326,206 H296" marker-end="url(#t288f1)"/>
<rect class="bx" x="20" y="186" width="270" height="40" rx="5"/><text class="mono s" x="155" y="211" text-anchor="middle">box = (x, y, z, l, w, h, yaw)</text>
<path class="lo" d="M180,226 V248" marker-end="url(#t288f2)"/>
<rect class="bxo" x="90" y="250" width="180" height="36" rx="5"/><text class="s" x="180" y="273" text-anchor="middle">NMS → final detections</text>
<text class="s m" x="300" y="252">rotated IoU is</text><text class="s m" x="300" y="268">expensive: approximate</text><text class="s m" x="300" y="284">or use BEV overlap</text>
<text class="s wa" x="20" y="308">Over 90% of voxels are empty: dense 3D conv wastes work.</text>
</svg>
<figcaption>Voxelisation buys regularity at the price of sparsity; sparse convolution pays only for occupied cells, and the BEV map is where 2D detection heads do their work.</figcaption>
</figure>

## 3D object detection with LiDAR

### The task

Input: one LiDAR sweep (optionally a sequence). Output: a set of 3D boxes

```
(x, y, z, l, w, h, yaw)   + class + confidence   [+ velocity]
```

Seven degrees of freedom per box (eight with velocity). Note what is *not* usually regressed: pitch and roll, because cars sit on the ground plane. That assumption is worth remembering; it breaks on ramps, curbs and uneven terrain.

### The pipeline

```
points → representation → backbone → detection head → decode → NMS → (tracking)
```

The representation choice is the architectural decision: raw points (PointRCNN), voxels (VoxelNet, SECOND, PV-RCNN), pillars (PointPillars), range image, or BEV after any of those.

**Anchors.** Predefine boxes per class (car, pedestrian, cyclist) at several sizes and yaw bins, and assign ground-truth objects by IoU. The foreground is a tiny fraction of anchors, so focal loss or hard negative mining is standard. Anchor-free heads (CenterPoint) instead regress from object centres, which avoids enumerating orientations.

**IoU.** In 2D, box overlap is trivial. In 3D with yaw it is a rotated-volume intersection: many implementations compute BEV polygon intersection (exact or via a 2D grid) and multiply by the height overlap. This is one of the hidden costs of 3D detection.

**NMS.** After decoding, keep the highest-scoring box and suppress neighbours in BEV with an IoU threshold. Dense crowds of pedestrians make this harder than it looks.

### Metrics

- **KITTI AP**: precision-recall curves, average precision, with two variants: `AP_3D` (IoU of the 3D boxes) and `AP_BEV` (IoU of the flattened boxes). Cars use a 0.7 IoU threshold; pedestrians and cyclists 0.5. Objects are split easy / moderate / hard by height, occlusion and truncation, and the moderate column is the one people quote.
- **nuScenes**: `mAP` matches predictions to ground truth by 2D centre distance on the ground plane rather than IoU (a box can be near but badly sized), plus five true-positive error metrics: translation, scale, orientation, velocity, attribute. **NDS** is a weighted combination of mAP and those errors. A model that ranks well on mAP can still lose NDS by having sloppy boxes.

### Datasets

| Dataset | Size | Sensors | Notes |
|---|---|---|---|
| KITTI | 7481 train / 7518 test images, 80,256 labelled objects | 2 grey + 2 colour cameras, Velodyne HDL-64E at 10 Hz | the classic benchmark; single-sweep, small |
| Waymo Open | 1150 scenes × 20 s | multiple LiDARs and cameras | large, high quality; the 2020 paper claims 15× more diversity than the largest camera+LiDAR dataset at the time |
| nuScenes | 1000 scenes × 20 s | 6 cameras, 5 radars, 1 LiDAR | 23 classes, 8 attributes; 360°; full sensor suite |

KITTI is small by modern standards but still the cleanest comparison; Waymo and nuScenes are where scale and long-tail questions get answered.

### Model lineage

- **VoxelNet (2017)**: voxels end to end.
- **SECOND (2018)**: sparse conv, fast.
- **PointPillars (2018)**: pillars, 62 Hz.
- **PointRCNN (2018)**: stage 1 segments foreground points and proposes boxes directly from raw points; stage 2 refines in canonical coordinates.
- **PV-RCNN (2019)**: voxel proposals plus point keypoints, RoI-grid refinement.
- **CenterPoint (2020)**: centre-based, anchor-free, tracking by closest point.

Two-stage detectors usually win on accuracy, one-stage on speed; the gap has narrowed a lot.

### Other views and fusion

- **Range view** treats the LiDAR sweep as a spherical image (range, azimuth, elevation). It is compact and fast, but occlusion and the non-uniform angular density hurt.
- **Camera-LiDAR fusion** projects image features onto points (or the reverse), which helps with small, far or texture-rich objects.
- **Pseudo-LiDAR** converts image-based depth into a point cloud and runs a LiDAR detector on it; the 2019 paper argued that the representation gap, not depth quality alone, explained much of the accuracy gap.

### What is still hard

- **Sparsity at range**: a 64-beam sensor has only a few points on a car at 50 m. A 32-beam or solid-state sensor is worse.
- **Occlusion and truncation**: most of an object may be missing.
- **Domain shift**: different sensor, mounting height, weather, city. A model can drop 20 AP points on a new dataset.
- **Long tail**: the classes that matter in production (workers, animals, children, debris) are rare in benchmarks.
- **Annotation cost**: 3D boxes are slow for humans to draw.
- **Calibration and time sync**: a 20 ms offset at 20 m/s is 0.4 m of error.
- **Evaluation ≠ safety**: AP averages over boxes; safety needs worst-case, uncertainty and long-tail coverage.

### A practical decision table

| You need | Sensor | Representation | Family |
|---|---|---|---|
| metric depth indoors | RGB-D / stereo | depth map | stereo, ToF |
| metric depth outdoors, cheap | stereo | disparity | RAFT-Stereo, FoundationStereo |
| relative depth from one image | camera | image → depth map | MiDaS, Depth Anything |
| 3D boxes, fast | LiDAR | pillars / voxels | PointPillars, SECOND |
| 3D boxes, accurate | LiDAR (+ camera) | voxels + points | PV-RCNN, CenterPoint |
| reconstruction / novel views | camera | SfM → implicit or Gaussians | COLMAP + NeRF / 3DGS |
| localisation and mapping | camera, LiDAR, IMU | pose graph | ORB-SLAM, LIO-SAM |

## Sources

- Marr, D. *Vision: A Computational Investigation into the Human Representation and Processing of Visual Information.* 1982.
- Hartley, R. & Zisserman, A. *Multiple View Geometry in Computer Vision.* Cambridge, 2004.
- [OpenCV: Camera Calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) and [Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [OpenCV: Depth Map from Stereo Images](https://docs.opencv.org/4.x/dd/d53/tutorial_py_depthmap.html)
- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) · [Sensor setup](https://www.cvlibs.net/datasets/kitti/setup.php) · [3D object detection](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) · [Stereo](https://www.cvlibs.net/datasets/kitti/eval_stereo.php) · [Depth prediction](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction)
- [NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)
- Eigen, Puhrsch & Fergus. [Depth Map Prediction from a Single Image using a Multi-Scale Deep Network](https://arxiv.org/abs/1406.2283). NeurIPS 2014.
- Ranftl et al. [Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer](https://arxiv.org/abs/1907.01341). TPAMI 2020. (MiDaS)
- Yang et al. [Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data](https://arxiv.org/abs/2401.10891). CVPR 2024.
- Yang et al. [Depth Anything V2](https://arxiv.org/abs/2406.09414). NeurIPS 2024.
- [Monocular Depth Estimation from a Single Image: Progress and Opportunities](https://arxiv.org/abs/2609.01172). CVMJ.
- [Survey on Monocular Metric Depth Estimation](https://arxiv.org/abs/2501.11841).
- [Middlebury Stereo Vision](https://vision.middlebury.edu/stereo/) · Scharstein & Szeliski, *A taxonomy and evaluation of dense two-frame stereo correspondence algorithms*, IJCV 2002.
- Chang & Chen. [Pyramid Stereo Matching Network](https://arxiv.org/abs/1803.08669). CVPR 2018. (PSMNet)
- Lipson et al. [RAFT-Stereo: Multilevel Recurrent Field Transforms for Stereo Matching](https://arxiv.org/abs/2109.07547). 3DV 2021.
- Wen et al. [FoundationStereo: Zero-Shot Stereo Matching](https://arxiv.org/abs/2501.09898). CVPR 2025.
- [A Survey on Deep Stereo Matching in the Twenties](https://arxiv.org/abs/2407.07816).
- Qi et al. [PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593). CVPR 2017.
- Qi et al. [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413). NeurIPS 2017.
- [A Survey on Deep Learning Architectures for Point Cloud Classification and Segmentation](https://arxiv.org/abs/2605.17131).
- [Open3D: Point cloud](https://www.open3d.org/docs/latest/tutorial/geometry/pointcloud.html) and [Voxelization](https://www.open3d.org/docs/latest/tutorial/geometry/voxelization.html)
- Zhou & Tuzel. [VoxelNet: End-to-End Learning for Point Cloud Based 3D Object Detection](https://arxiv.org/abs/1711.06396). CVPR 2018.
- Yan, Mao & Li. [SECOND: Sparsely Embedded Convolutional Detection](https://www.mdpi.com/1424-8220/18/10/3337). Sensors 2018.
- Lang et al. [PointPillars: Fast Encoders for Object Detection from Point Clouds](https://arxiv.org/abs/1812.05784). CVPR 2019.
- Shi et al. [PV-RCNN: Point-Voxel Feature Set Abstraction for 3D Object Detection](https://arxiv.org/abs/1912.13192). CVPR 2020.
- Shi et al. [PointRCNN: 3D Object Proposal Generation and Detection from Point Cloud](https://arxiv.org/abs/1812.04244). CVPR 2019.
- Yin, Zhou & Krähenbühl. [Center-based 3D Object Detection and Tracking](https://arxiv.org/abs/2006.11275). CVPR 2021.
- Mousavian et al. [3D Bounding Box Estimation Using Deep Learning and Geometry](https://arxiv.org/abs/1612.00496). CVPR 2017.
- Wang et al. [Pseudo-LiDAR from Visual Depth Estimation](https://arxiv.org/abs/1812.07179). CVPR 2019.
- Chen et al. [DSGN: Deep Stereo Geometry Network for 3D Object Detection](https://arxiv.org/abs/2001.03398). CVPR 2020.
- Mildenhall et al. [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://arxiv.org/abs/2003.08934). ECCV 2020.
- Kerbl et al. [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://arxiv.org/abs/2308.04079). SIGGRAPH 2023.
- Mescheder et al. [Occupancy Networks: Learning 3D Reconstruction in Function Space](https://arxiv.org/abs/1812.03828). CVPR 2019.
- Yao et al. [MVSNet: Depth Inference for Unstructured Multi-view Stereo](https://arxiv.org/abs/1804.02505). ECCV 2018.
- [COLMAP](https://colmap.github.io/) · Mur-Artal et al. [ORB-SLAM: a Versatile and Accurate Monocular SLAM System](https://arxiv.org/abs/1502.00956). T-RO 2015 · [Past, Present, and Future of SLAM](https://arxiv.org/abs/1606.05830)
- Sun et al. [Scalability in Perception for Autonomous Driving: Waymo Open Dataset](https://arxiv.org/abs/1912.04838). CVPR 2020.
- Caesar et al. [nuScenes: A multimodal dataset for autonomous driving](https://arxiv.org/abs/1903.11027). CVPR 2020. · [nuScenes detection task](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md)
