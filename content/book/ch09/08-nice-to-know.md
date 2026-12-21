# Nice to Know

## Idea
Short tours of vision topics that show up in papers, job posts and production: motion, tracking, pose, video, visual search, super-resolution, 3D, and two plug-in blocks. One wildlife camera system ties them together.

## Picture
```mermaid
flowchart LR
    accTitle: Nice to Know
    accDescr: Flowchart: Raw camera video; Optical flow what moved; Multi-object tracking SORT, DeepSORT, ByteTrack; Pose estimation keypoints, skeleton; Video understanding 3D conv, video ...
  A["Raw camera video"] --> B["Optical flow<br/>what moved"]
  B --> C["Multi-object tracking<br/>SORT, DeepSORT, ByteTrack"]
  C --> D["Pose estimation<br/>keypoints, skeleton"]
  D --> E["Video understanding<br/>3D conv, video transformers"]
  E --> F["Behavior data"]
  A --> G["Visual search<br/>embeddings, metric learning"]
  A --> H["Super-resolution<br/>plausible, hallucinated detail"]
  A --> I["NeRF, Gaussian Splatting<br/>3D habitat model"]
  J["Deformable conv, SE blocks"] -.->|"improve backbones"| C
```

This section covers topics that did not fit neatly into CNN architectures, detection, or transfer learning but appear constantly in papers, job descriptions, and production systems. Video understanding, tracking, pose estimation, 3D reconstruction, visual search, super-resolution, plus architectural blocks that power much of this.

Before start: deep familiarity not needed. If you know what convolutional neural network does and roughly how object detection works, you have enough. We build each concept from ground up.

To keep things concrete, use one running scenario: building **wildlife monitoring system** for forest reserve. Cameras mounted on trees record animals 24/7. Job: build computer vision pipeline that turns raw footage into useful intelligence — what species are present, how many individuals, what they are doing, where they go. Every topic here solves one real part of that puzzle.

## Optical Flow

Wildlife cameras record video. First question: *what moved?* Not which objects sit in frame — that comes later — but which pixels shifted between frames, and where they went.

That is **optical flow**. Given two consecutive frames, it produces dense motion map — vector (dx, dy) for every pixel, showing where pixel moved. If nothing moved, all vectors are zero. If deer walked left, pixels on deer point left. If camera jiggled, everything gets small uniform shift.

Used to think optical flow was relic from classical computer vision that deep learning made obsolete. Wrong. Optical flow survives because it captures *motion itself*, separate from object identity. Detection model can tell you deer exists in frame 12. Optical flow can tell you something in that region moved 4 pixels left between frames 11 and 12, without knowing what it is.

Classical approaches — Lucas-Kanade (1981) and Farneback (2003) — assume nearby pixels move together and solve for motion that best explains brightness changes between frames. Good in simple settings. Weak on large motions, occlusion, and textureless regions.

Modern standard: **RAFT** (Recurrent All-Pairs Field Transforms, Teed & Deng, 2020). Interview version: both frames pass through shared CNN to produce feature maps. RAFT builds **all-pairs correlation volume** — for every pixel in frame 1, it computes similarity with every pixel in frame 2. Result: massive 4D tensor. If images are 128×128, volume is 128×128×128×128. Brute-force answer to "where might each pixel have gone?"

RAFT does not stop at one lookup. It keeps flow estimate and *iteratively refines* it through recurrent unit (ConvGRU). Each iteration looks up current estimate in correlation volume, uses local context, nudges flow toward better answer. Like focusing camera: each iteration sharpens picture. After 12–32 iterations, flow field converges.

Key insight: RAFT does not try to predict perfect flow in one shot. It allows error, then corrects iteratively. That refinement lets it handle large motions that break single-pass methods.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="RAFT: frame 1 and frame 2 go through a shared CNN. Their features build an all-pairs correlation volume of size H by W by H by W. A ConvGRU looks up the current flow in the volume and updates it, 12 to 32 times, giving a flow field of shape H by W by 2."><title>RAFT: frame 1 and frame 2 go through a shared CNN. Their features build an all-pairs correlation volume of size H by W by H by W. A ConvGRU looks up the current flow in the volume and updates it, 12 to 32 times, giving a flow field of shape H by W by 2.</title><desc>RAFT compares every pixel with every pixel once, then improves its flow guess again and again with a small recurrent unit.</desc>
<defs><marker id="b0908a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="b0908b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="20" y="30" width="100" height="34" rx="4"/><text class="s" x="70" y="52" text-anchor="middle">frame 1</text>
<rect class="bx" x="20" y="80" width="100" height="34" rx="4"/><text class="s" x="70" y="102" text-anchor="middle">frame 2</text>
<rect class="bx" x="160" y="30" width="110" height="84" rx="4"/><text class="s" x="215" y="68" text-anchor="middle">shared CNN</text><text class="s m" x="215" y="86" text-anchor="middle">same weights</text>
<path class="ln" d="M120,47 H158" marker-end="url(#b0908a)"/>
<path class="ln" d="M120,97 H158" marker-end="url(#b0908a)"/>
<rect class="bxw" x="310" y="30" width="150" height="84" rx="4"/><text class="s" x="385" y="58" text-anchor="middle">all-pairs</text><text class="s" x="385" y="76" text-anchor="middle">correlation</text><text class="mono s wa" x="385" y="98" text-anchor="middle">H×W×H×W</text>
<path class="ln" d="M270,72 H308" marker-end="url(#b0908a)"/>
<text class="s m" x="460" y="132" text-anchor="end">128×128 → 128×128×128×128</text>
<rect class="bxa" x="160" y="170" width="140" height="50" rx="4"/><text class="s" x="230" y="191" text-anchor="middle">ConvGRU</text><text class="s m" x="230" y="209" text-anchor="middle">update flow</text>
<path class="la" d="M385,142 V195 H302" marker-end="url(#b0908b)"/>
<text class="s ac" x="392" y="170">look up</text>
<text class="s ac" x="392" y="186">at current</text>
<text class="s ac" x="392" y="202">estimate</text>
<path class="la" d="M200,222 V246 H120 V196 H158" marker-end="url(#b0908b)"/>
<text class="s ac" x="24" y="190">repeat</text>
<text class="s ac" x="24" y="206">12–32×</text>
<path class="lo" d="M260,222 V252" marker-end="url(#b0908a)"/>
<rect class="bxo" x="200" y="254" width="120" height="30" rx="4"/><text class="mono s" x="260" y="274" text-anchor="middle">flow (H,W,2)</text>
<text class="s m" x="330" y="274">dx, dy per pixel</text>
</svg>
<figcaption>RAFT compares every pixel with every pixel once, then improves its flow guess again and again with a small recurrent unit.</figcaption>
</figure>

For wildlife system, optical flow is foundation layer. It tells us "something moved there" before detector runs. It feeds video stabilization, frame interpolation, and — next — tracking.

Limitation: optical flow knows nothing about objects. Pixel-level bookkeeping. Two deer side by side with overlapping motion vectors? Optical flow does not know two animals exist. Need different tool.

## Multi-Object Tracking

Wildlife cameras detect animals in single frames with object detector like YOLO. Frame 14 has three boxes: deer, deer, fox. Frame 15 also has three: deer, deer, fox. Hard question: which deer in frame 15 matches which deer from frame 14? Did left one stay left, or did they swap?

This is **multi-object tracking (MOT)**. Detection answers "where are things?" in one frame. Tracking answers "which thing is which?" across frames. Difference matters. Detection gives headcount per frame. Tracking gives individual trajectories — deer #7 walked from waterhole to tree line over 40 seconds.

Dominant approach is **tracking-by-detection**. Two clean steps. First, run detector independently on every frame. Second, link detections across frames into consistent identities. Nice decoupling: upgrade detector or linker independently.

Linking is where things get interesting. Border-crossing analogy: cars arrive every minute. Job is deciding which cars are new and which you saw before. You can use position — blue car at gate 3 last minute, blue car at gate 4 now, probably same car. Or use appearance for stronger match, like checking license plate.

**SORT** (Simple Online and Realtime Tracking, Bewley et al., 2016) uses position only. For each tracked object, SORT keeps **Kalman filter** — mathematical model that predicts next position from recent velocity. When new detections arrive, SORT uses **Hungarian algorithm** to find optimal matching between predicted positions and actual detections, minimizing total distance. Unmatched predictions become lost tracks. Unmatched detections become new tracks.

SORT is fast and works well when objects move predictably. Weak point: occlusion. If deer walks behind tree for three frames, track dies. When deer reappears, SORT creates new identity. Deer #7 becomes deer #12 for no good reason.

**DeepSORT** (Wojke et al., 2017) fixes this by adding appearance model — license-plate matching. Each detected box passes through small CNN that produces appearance embedding, compact vector describing what object looks like. During matching, DeepSORT uses both *where* object should be (Kalman prediction) and *what it looks like* (embedding similarity). Deer reappears from behind tree? Appearance embedding still matches stored embedding for deer #7, so identity survives occlusion.

Tradeoff: speed. Running CNN for every detection in every frame adds real latency, especially in crowded scenes.

**ByteTrack** (Zhang et al., 2022) takes cleverer path. Most trackers keep only high-confidence detections. ByteTrack says low-confidence detections, which other trackers throw away, are valuable for occluded objects. Partially hidden deer might get 30% confidence — too low for most trackers, still useful for ByteTrack. It runs association in two rounds: first match tracks with high-confidence detections, then match remaining tracks with low-confidence ones. No appearance CNN. State-of-the-art results.

ByteTrack's key idea is simple: do not throw away uncertain detections. Human tracker would do same. Blurry glimpse still helps maintain mental model.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="A deer, track 7, goes partly behind a tree and is detected with only 0.3 confidence, then comes back. SORT drops the weak box, the track dies, and the deer returns as new ID 12. DeepSORT loses it for a while but its appearance embedding matches, so it stays 7. ByteTrack uses the 0.3 box in a second matching round, so it stays 7 throughout."><title>A deer, track 7, goes partly behind a tree and is detected with only 0.3 confidence, then comes back. SORT drops the weak box, the track dies, and the deer returns as new ID 12. DeepSORT loses it for a while but its appearance embedding matches, so it stays 7. ByteTrack uses the 0.3 box in a second matching round, so it stays 7 throughout.</title><desc>Through a short occlusion, SORT gives the deer a new ID, DeepSORT re-finds it by looks, and ByteTrack keeps it by using the weak 0.3 box.</desc>
<defs><marker id="b0908c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="s" x="190" y="24" text-anchor="middle">in view</text>
<text class="s" x="300" y="24" text-anchor="middle">behind tree</text>
<text class="s" x="410" y="24" text-anchor="middle">back</text>
<text class="s m" x="300" y="40" text-anchor="middle">box conf 0.3</text>
<path class="ln" d="M140,50 H462" marker-end="url(#b0908c)"/>
<text class="s m" x="462" y="66" text-anchor="end">time</text>
<text class="h" x="20" y="98">SORT</text>
<rect class="bxa" x="150" y="80" width="80" height="28" rx="4"/><text class="s" x="190" y="99" text-anchor="middle">#7</text>
<rect class="bxw" x="260" y="80" width="80" height="28" rx="4"/><text class="s wa" x="300" y="99" text-anchor="middle">lost</text>
<rect class="bxw" x="370" y="80" width="80" height="28" rx="4"/><text class="s wa" x="410" y="99" text-anchor="middle">#12 new</text>
<text class="h" x="20" y="148">DeepSORT</text>
<rect class="bxa" x="150" y="130" width="80" height="28" rx="4"/><text class="s" x="190" y="149" text-anchor="middle">#7</text>
<rect class="bx dash" x="260" y="130" width="80" height="28" rx="4"/><text class="s m" x="300" y="149" text-anchor="middle">gap</text>
<rect class="bxo" x="370" y="130" width="80" height="28" rx="4"/><text class="s ok" x="410" y="149" text-anchor="middle">#7 looks</text>
<text class="h" x="20" y="198">ByteTrack</text>
<rect class="bxa" x="150" y="180" width="80" height="28" rx="4"/><text class="s" x="190" y="199" text-anchor="middle">#7</text>
<rect class="bxo" x="260" y="180" width="80" height="28" rx="4"/><text class="s ok" x="300" y="199" text-anchor="middle">#7 weak</text>
<rect class="bxo" x="370" y="180" width="80" height="28" rx="4"/><text class="s ok" x="410" y="199" text-anchor="middle">#7</text>
<line class="gr" x1="20" y1="224" x2="460" y2="224"/>
<text class="s" x="20" y="244">SORT: Kalman guess + Hungarian match, position only</text>
<text class="s" x="20" y="264">DeepSORT: + appearance embedding from a small CNN</text>
<text class="s" x="20" y="284">ByteTrack: round 1 high-conf, round 2 low-conf boxes</text>
</svg>
<figcaption>Through a short occlusion, SORT gives the deer a new ID, DeepSORT re-finds it by looks, and ByteTrack keeps it by using the weak 0.3 box.</figcaption>
</figure>

For wildlife system, tracking turns anonymous detections into named trajectories. Deer #7 visited waterhole at dawn, stayed 12 minutes, left northeast. That is conservation data. That is what researchers need.

Tracking tells us where each animal goes. Next question: what are they *doing*? Need body structure.

## Pose Estimation

Knowing deer #7 sits at coordinates (340, 220) is useful. Knowing deer #7 has head down, front legs bent, and drinking posture means behavior understanding. **Pose estimation** detects body **keypoints** — joints like elbows, knees, wrists, ankles, nose, and ears — and connects them into skeleton.

Two main strategies find these keypoints. Distinction matters in practice.

**Top-down** works like spotlight. First detect each individual with bounding box (YOLO, Faster R-CNN, any detector). Then crop each box and run specialized keypoint network on crop. Each animal gets close-up analysis. **HRNet** (High-Resolution Network, Sun et al., 2019) is gold standard here. Unlike networks that downsample hard and later recover detail, HRNet keeps high-resolution feature maps through whole forward pass. Result: precise keypoint localization. It never loses fine spatial detail needed to place joint exactly.

**Bottom-up** works like floodlight. Instead of finding individuals first, it detects *all* keypoints in whole image at once — every knee, elbow, nose, from every animal. Then it groups them: this knee, hip, and shoulder belong to one skeleton. **OpenPose** (Cao et al., 2017) pioneered this with **Part Affinity Fields (PAFs)** — vector fields encoding direction and strength of connection between adjacent body parts. If knee and hip have strong PAF between them, they belong to same individual.

Spotlight vs floodlight tradeoff is real. Top-down methods (HRNet) are more accurate per individual but slow down as scene gets crowded — each person needs separate forward pass. Bottom-up methods (OpenPose) run once regardless of crowd size but can struggle during grouping when bodies overlap. For wildlife cameras with 2–5 animals per frame, top-down works well. For stadium crowd, bottom-up is better.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Top-down: detect each animal, crop each box, run a keypoint network such as HRNet once per animal. Bottom-up: find all keypoints in the whole image in one pass, then group them into skeletons with Part Affinity Fields, as in OpenPose."><title>Top-down: detect each animal, crop each box, run a keypoint network such as HRNet once per animal. Bottom-up: find all keypoints in the whole image in one pass, then group them into skeletons with Part Affinity Fields, as in OpenPose.</title><desc>Top-down runs the keypoint net once per detected animal; bottom-up finds every keypoint in one pass and then groups them.</desc>
<defs><marker id="b0908d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Top-down (spotlight)</text>
<text class="h" x="255" y="24">Bottom-up (floodlight)</text>
<rect class="bx" x="20" y="38" width="205" height="30" rx="4"/><text class="s" x="122" y="58" text-anchor="middle">image</text>
<rect class="bx" x="20" y="86" width="205" height="30" rx="4"/><text class="s" x="122" y="106" text-anchor="middle">detector: one box each</text>
<rect class="bx" x="20" y="134" width="205" height="30" rx="4"/><text class="s" x="122" y="154" text-anchor="middle">crop each box</text>
<rect class="bxw" x="20" y="182" width="205" height="30" rx="4"/><text class="s" x="122" y="202" text-anchor="middle">HRNet × N animals</text>
<path class="la" d="M122,164 V180" marker-end="url(#b0908d)"/>
<path class="la" d="M122,68 V84" marker-end="url(#b0908d)"/>
<path class="la" d="M122,116 V132" marker-end="url(#b0908d)"/>
<rect class="bx" x="255" y="38" width="205" height="30" rx="4"/><text class="s" x="357" y="58" text-anchor="middle">image</text>
<rect class="bxa" x="255" y="86" width="205" height="30" rx="4"/><text class="s" x="357" y="106" text-anchor="middle">all keypoints, 1 pass</text>
<rect class="bx" x="255" y="134" width="205" height="30" rx="4"/><text class="s" x="357" y="154" text-anchor="middle">group by PAFs</text>
<rect class="bxo" x="255" y="182" width="205" height="30" rx="4"/><text class="s" x="357" y="202" text-anchor="middle">one skeleton each</text>
<path class="la" d="M357,68 V84" marker-end="url(#b0908d)"/>
<path class="la" d="M357,116 V132" marker-end="url(#b0908d)"/>
<path class="la" d="M357,164 V180" marker-end="url(#b0908d)"/>
<text class="s ok" x="20" y="236">+ precise per animal</text>
<text class="s wa" x="20" y="254">− slower as crowd grows</text>
<text class="s ok" x="255" y="236">+ cost same for any crowd</text>
<text class="s wa" x="255" y="254">− grouping fails on overlap</text>
<text class="s m" x="20" y="280">2–5 animals: top-down. Stadium crowd: bottom-up.</text>
</svg>
<figcaption>Top-down runs the keypoint net once per detected animal; bottom-up finds every keypoint in one pass and then groups them.</figcaption>
</figure>

**MediaPipe** (Google, 2019) deserves mention because it runs in real time on phone, not because it is most accurate. MediaPipe is top-down pipeline optimized hard for speed — lightweight detector, then small regression network instead of heatmaps. Less precision. Better deployment practicality. Good trade for prototyping or mobile apps.

For wildlife system, pose estimation turns tracking data ("deer #7 moved here") into behavior data ("deer #7 is drinking," "deer #7 is running"). Conservation biologists can ask questions like "how much time do deer spend at waterhole?" or "do animals show stress behaviors near hiking trails?" without watching thousands of hours of footage.

Pose estimation gives posture snapshot in one frame. Animal behavior unfolds over time — drinking motion is sequence of poses, not one pose. To understand actions across frames, need models that reason about video.

## Video Understanding

Everything so far processes one or two frames at time. Optical flow uses pairs. Detection and pose estimation use single frames. But understanding what is *happening* in video — grazing vs running vs fighting — needs many frames together. Question: how do you feed temporal image sequence into model?

Most intuitive answer: extend familiar 2D convolutions into time dimension. Standard 2D kernel slides across height and width. **3D convolution** adds third axis — height, width, *and* time (frames). Where 2D kernel might be 3×3 pixels, 3D kernel might be 3×3×3 — three pixels in each spatial direction and three frames deep. This lets kernel detect patterns spanning space and time, like paw moving downward across three consecutive frames.

**C3D** (Tran et al., 2015) first showed straightforward 3D ConvNets, stacked like VGG, could learn strong spatiotemporal features for action recognition. **I3D** (Carreira & Zisserman, 2017) improved this by taking 2D architectures pretrained on ImageNet and "inflating" them to 3D — copying 2D kernel weights along time axis to bootstrap 3D network. That reuses years of image-classification progress for video.

Limitation of 3D convolutions is same as 2D convolutions, worse: they are *local*. 3×3×3 kernel sees only 3 frames of context. To capture 5-second action at 30fps, you need 150 frames of context, which means very deep networks or very large kernels. Same frustration that pushed NLP toward attention. Same solution appears in video.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Left: a 2D 3 by 3 kernel slides over height and width of one frame. Right: a 3D 3 by 3 by 3 kernel also spans 3 frames in time. Below: a 3D kernel sees 3 frames, but a 5 second action at 30 fps spans 150 frames."><title>Left: a 2D 3 by 3 kernel slides over height and width of one frame. Right: a 3D 3 by 3 by 3 kernel also spans 3 frames in time. Below: a 3D kernel sees 3 frames, but a 5 second action at 30 fps spans 150 frames.</title><desc>A 3D kernel adds a time axis, so it can see a paw move across 3 frames, but long actions need far more context than one kernel holds.</desc>
<text class="h" x="20" y="24">2D conv: 3×3</text>
<text class="h" x="260" y="24">3D conv: 3×3×3</text>
<rect class="bx" x="40" y="50" width="120" height="120"/>
<rect class="bxa" x="70" y="80" width="45" height="45"/>
<path class="gr" d="M85,80 V125 M100,80 V125 M70,95 H115 M70,110 H115"/>
<text class="s m" x="100" y="190" text-anchor="middle">H × W, one frame</text>
<rect class="bx" x="300" y="78" width="110" height="100"/>
<rect class="bx" x="290" y="66" width="110" height="100"/>
<rect class="bx" x="280" y="54" width="110" height="100"/>
<path class="la" d="M302,96 l20,-20 M347,96 l20,-20 M302,141 l20,-20 M347,141 l20,-20"/>
<rect class="bxa" x="322" y="76" width="45" height="45" fill="none"/>
<rect class="bxa" x="302" y="96" width="45" height="45"/>
<text class="s m" x="345" y="200" text-anchor="middle">H × W × 3 frames</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<text class="s" x="20" y="236">context of one 3D kernel</text>
<rect class="bxa" x="210" y="226" width="5" height="14"/>
<text class="s ac" x="222" y="238">3 frames</text>
<text class="s" x="20" y="262">5 s action at 30 fps</text>
<rect class="bxw" x="210" y="252" width="250" height="14"/>
<text class="s wa" x="456" y="263" text-anchor="end">150 frames</text>
</svg>
<figcaption>A 3D kernel adds a time axis, so it can see a paw move across 3 frames, but long actions need far more context than one kernel holds.</figcaption>
</figure>

**Video Transformers** like **TimeSformer** (Bertasius et al., 2021) and **ViViT** (Arnab et al., 2021) replace 3D convolutions with self-attention over space and time. They split video into patches, like Vision Transformers do for images, but each patch now has spatial position and temporal position. Attention can directly relate patch in frame 1 to distant patch in frame 90 without passing signal through 89 intermediate layers. TimeSformer factors attention — first across space within each frame, then across time — making computation tractable.

More recent: **VideoMAE** (Tong et al., 2022) brings self-supervised pretraining to video. It masks 90% of video patches — much more aggressive than image masking — and trains model to reconstruct them. High masking works because video has huge temporal redundancy; neighboring frames are nearly identical. Result: strong video representations from unlabeled footage. Very relevant for wildlife system with terabytes of raw video and limited labels.

Two-stream approach matters as historical landmark. **Two-stream networks** (Simonyan & Zisserman, 2014) run RGB frames through one CNN and precomputed optical flow maps through second CNN, then fuse outputs. Appearance stream knows what things look like. Motion stream knows how they move. Elegant split. It dominated video understanding for years before 3D convolutions and transformers absorbed both jobs into one model.

For wildlife system, video understanding turns "there is deer in frame" into "deer #7 is engaged in territorial display behavior." That leap — pixels to behavior — makes system useful to researchers.

## Visual Search & Retrieval

Wildlife system has millions of animal detections after months of operation. Researcher photographs animal at another site and asks: "Have you seen this individual before?" We must search millions of stored images and find most similar ones. This is **visual search**. Engine is **embedding space**.

Core idea: take image, pass it through CNN or Vision Transformer backbone, extract feature vector from one of final layers. This vector — usually 128 to 2048 numbers — is image **embedding**. Think fingerprint. Two photos of same deer from different angles produce similar fingerprints. Deer and fox produce very different ones.

Raw features from ImageNet-pretrained backbone are decent embeddings, but they were trained for classification, not similarity. To build strong embedding space — similar images close together, dissimilar images far apart — you need **metric learning**: training with loss function designed for distance relationships.

**Contrastive loss** uses pairs. Take two images. If similar (same species, same individual), loss penalizes large distance between embeddings. If dissimilar, it penalizes small distance, but only up to margin — once far enough apart, loss stops caring. You sculpt embedding space: pull similar things together, push different things apart, but not infinitely far apart.

**Triplet loss** uses triplets: anchor image, positive (similar to anchor), negative (different from anchor). Loss says distance from anchor to positive should be smaller than distance from anchor to negative by at least margin. Formula: L = max(d(anchor, positive) - d(anchor, negative) + margin, 0). If positive is already closer than negative by more than margin, loss is zero — no gradient, nothing to fix. Hard part is mining good triplets. Random triplets are usually too easy; negative is already far away, model learns nothing. **Hard negative mining** — choosing negatives close to anchor — makes triplet loss work.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Triplet loss. The anchor and positive are photos of the same deer; the negative is another animal. Loss is max of d(anchor, positive) minus d(anchor, negative) plus margin, and zero. Before training the negative is too close; after training the positive is closer than the negative by at least the margin."><title>Triplet loss. The anchor and positive are photos of the same deer; the negative is another animal. Loss is max of d(anchor, positive) minus d(anchor, negative) plus margin, and zero. Before training the negative is too close; after training the positive is closer than the negative by at least the margin.</title><desc>Triplet loss pulls same-animal photos together and pushes others out until the negative is farther than the positive by the margin.</desc>
<text class="h" x="20" y="24">Before</text>
<text class="h" x="260" y="24">After</text>
<circle class="bxa" cx="110" cy="120" r="10"/><text class="s ac" x="110" y="104" text-anchor="middle">anchor</text>
<circle class="bxo" cx="190" cy="80" r="8"/><text class="s ok" x="190" y="64" text-anchor="middle">pos</text>
<circle class="bxw" cx="160" cy="170" r="8"/><text class="s wa" x="176" y="190">neg</text>
<line class="lo dash" x1="120" y1="115" x2="182" y2="84"/>
<line class="lw dash" x1="116" y1="128" x2="155" y2="163"/>
<text class="s wa" x="20" y="224">neg closer than pos:</text>
<text class="s wa" x="20" y="242">loss &gt; 0, push and pull</text>
<line class="gr" x1="240" y1="12" x2="240" y2="250"/>
<circle class="bxa" cx="330" cy="130" r="10"/><text class="s ac" x="330" y="114" text-anchor="middle">anchor</text>
<circle class="bxo" cx="362" cy="140" r="8"/><text class="s ok" x="374" y="158">pos</text>
<circle class="gr dash" cx="330" cy="130" r="44" fill="none"/>
<circle class="gr dash" cx="330" cy="130" r="80" fill="none"/>
<text class="s m" x="330" y="70" text-anchor="middle">margin</text>
<circle class="bxw" cx="420" cy="80" r="8"/><text class="s wa" x="420" y="64" text-anchor="middle">neg</text>
<text class="s m" x="262" y="224">gap ≥ margin:</text>
<text class="s ok" x="262" y="242">loss = 0, nothing to fix</text>
<text class="mono s" x="20" y="272">L = max(d(a,p) − d(a,n) + margin, 0)</text>
</svg>
<figcaption>Triplet loss pulls same-animal photos together and pushes others out until the negative is farther than the positive by the margin.</figcaption>
</figure>

**ArcFace** (Deng et al., 2019) takes different path that dominates face recognition and is spreading elsewhere. Instead of pairs or triplets, it modifies classification loss itself. It normalizes feature embeddings and classification weights to unit length, so dot product becomes cosine of angle between them. Then it adds fixed angular margin to correct class angle before softmax. Result: embeddings where same-class samples sit farther from decision boundaries. In embedding space, classes form tighter, more compact clusters.

Why does angular margin often beat Euclidean margin in practice? Best explanation: in high-dimensional spaces, cosine similarity is more stable than Euclidean distance. Distances concentrate in high dimensions, making absolute distances less meaningful, while angles stay discriminative.

Once embeddings are good, retrieval becomes nearest-neighbor search. Store embeddings in vector database — **FAISS**, **Milvus**, or **Pinecone** for managed cloud — and query by cosine or L2 similarity. In wildlife system, researcher photo gets embedded, then we retrieve 10 most similar embeddings in database, which map to 10 most visually similar sightings. If same individual appeared before, it should rank near top.

Same machinery powers reverse image search, "find similar products" on e-commerce sites, and face verification in security systems. Backbone, loss function, vector database — whole pipeline.

Limitation: embedding quality is everything. Mediocre embedding space makes whole system unreliable. Training strong embeddings also needs carefully curated pairs or triplets, which can be expensive to label.

## Image Super-Resolution

Some wildlife cameras are cheap. They capture grainy, low-resolution images, especially at night when infrared sensor activates. Researchers want to zoom in on distant animal and see enough detail to identify species, maybe individual. **Image super-resolution** trains model to upscale low-resolution image into higher-resolution version with plausible fine detail.

Standard approach is GAN-based. **ESRGAN** (Enhanced Super-Resolution GAN, Wang et al., 2018) uses generator to upscale image and discriminator to judge whether output looks like real high-resolution photo. Generator learns to add texture, sharpen edges, and synthesize detail that fools discriminator. **Real-ESRGAN** (Wang et al., 2021) extends this to real-world degradation — not clean benchmark downsampling, but messy blur, noise, and compression artifacts from actual cameras.

Results can be stunning. Blurry text becomes readable. Faces gain recognizable features. Fur texture appears where only smudge existed. But important truth: model is *hallucinating* that detail. It generates plausible-looking pixels from training patterns. It does not recover information lost during capture. If pixel was blurred beyond recognition, no neural network can know original value. It can only guess what looks realistic.

This distinction matters anywhere accuracy matters. For wildlife blog post, hallucinated fur texture is fine. For identifying individual animal by unique spot pattern, hallucinated spots are actively misleading. In medical imaging, hallucinated detail could cause false diagnoses. In forensic imaging, it could fabricate evidence.

Super-resolution is often presented as image "enhancement," as if model recovers hidden ground truth. Not true. It makes educated guess. Often very good guess, sometimes visually indistinguishable from reality — still guess. Know this. Calibrate trust accordingly.

For wildlife system, super-resolution helps make distant captures easier to inspect. Researcher gets cleaner image. But species identification and individual re-identification should happen on raw images, or minimally processed ones, not hallucinated outputs.

## Neural Radiance Fields & Gaussian Splatting

Different challenge for wildlife system: research team wants 3D map of forest habitat. They walked area and took photos from many angles. Goal: turn 2D photos into navigable 3D model.

**Neural Radiance Fields (NeRFs)** (Mildenhall et al., 2020) solved this with striking quality. NeRF represents 3D scene not as mesh or point cloud, but as neural network — small MLP with 5D input and output describing scene properties. Input is spatial position (x, y, z) plus viewing direction (θ, φ). Output is color (r, g, b) and **volume density** (σ) — opacity at that point. Solid surfaces have high density. Empty air has zero density. Semi-transparent objects like smoke or glass sit in between.

To render pixel in new view, shoot ray from camera through pixel into scene, sample many points along ray, query network for each point's color and density, then composite front-to-back with **differentiable volume rendering**. Dense points block ray; first dense thing ray hits dominates pixel color. Because whole rendering process is differentiable, you can train network by backpropagating through rendering — compare rendered images to real photos, reduce difference.

Give NeRF 50–100 photos with known camera positions, and it learns photorealistic novel views from almost any angle. Paper results were jaw-dropping. Intuition usually points to positional encoding — mapping coordinates through sinusoidal functions so network can learn high-frequency detail — plus implicit smoothness of neural networks.

Catch: speed. Rendering one pixel needs hundreds of network evaluations along ray. Rendering full image takes seconds. Fine for offline use. Bad for real-time exploration.

**3D Gaussian Splatting** (Kerbl et al., 2023) fixes speed by dropping neural-network scene representation entirely. Instead of implicit function, it represents scene as millions of tiny fuzzy 3D ellipsoids — **3D Gaussians**. Each Gaussian has position, shape (orientation and extent), color, and opacity. To render view, project all Gaussians onto camera plane — "splatting" — and alpha-composite them. No per-ray neural network evaluation. No volume sampling. Result: real-time rendering at 60+ frames per second.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="NeRF: a ray from the camera passes through a pixel; many points along it are sampled; for each, an MLP takes x, y, z and view angles theta, phi and returns color r, g, b and density sigma; the points are blended front to back into the pixel color. Gaussian Splatting instead projects millions of 3D Gaussians onto the image and blends them, with no network per ray."><title>NeRF: a ray from the camera passes through a pixel; many points along it are sampled; for each, an MLP takes x, y, z and view angles theta, phi and returns color r, g, b and density sigma; the points are blended front to back into the pixel color. Gaussian Splatting instead projects millions of 3D Gaussians onto the image and blends them, with no network per ray.</title><desc>NeRF asks a network about hundreds of points per pixel, so it is slow; Gaussian Splatting just projects ellipsoids and blends them.</desc>
<defs><marker id="b0908e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker><marker id="b0908g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="b0908f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">NeRF: query along each ray</text>
<path class="ln" d="M24,60 L44,48 V72 Z"/>
<text class="s m" x="20" y="92">camera</text>
<line class="ln" x1="70" y1="40" x2="70" y2="80"/>
<text class="s m" x="58" y="34">pixel</text>
<path class="la" d="M44,60 H452" marker-end="url(#b0908e)"/>
<circle class="fa" cx="110" cy="60" r="4"/><circle class="fa" cx="160" cy="60" r="4"/><circle class="fa" cx="210" cy="60" r="4"/><circle class="fa" cx="260" cy="60" r="4"/><circle class="fa" cx="310" cy="60" r="4"/><circle class="fa" cx="360" cy="60" r="4"/><circle class="fa" cx="410" cy="60" r="4"/>
<rect class="bxw" x="296" y="40" width="40" height="40" fill-opacity="0.6"/>
<text class="s wa" x="316" y="96" text-anchor="middle">surface</text>
<path class="ln" d="M210,66 V108" marker-end="url(#b0908f)"/>
<rect class="bx" x="60" y="110" width="300" height="40" rx="4"/>
<text class="mono s" x="210" y="135" text-anchor="middle">MLP(x,y,z,θ,φ) → (r,g,b,σ)</text>
<path class="ln" d="M210,150 V168" marker-end="url(#b0908f)"/>
<rect class="bxa" x="60" y="170" width="300" height="30" rx="4"/>
<text class="s" x="210" y="190" text-anchor="middle">blend front to back → pixel</text>
<text class="s wa" x="370" y="134">per point,</text>
<text class="s wa" x="370" y="150">100s per ray</text>
<line class="gr" x1="20" y1="214" x2="460" y2="214"/>
<text class="h" x="20" y="238">Gaussian Splatting</text>
<ellipse class="bxo" cx="60" cy="268" rx="22" ry="10"/>
<ellipse class="bxo" cx="96" cy="262" rx="12" ry="18" transform="rotate(30 96 262)"/>
<ellipse class="bxo" cx="130" cy="272" rx="16" ry="8"/>
<path class="lo" d="M156,266 H194" marker-end="url(#b0908g)"/>
<text class="s" x="200" y="262">project + blend:</text>
<text class="s ok" x="200" y="280">real time, 60+ fps</text>
</svg>
<figcaption>NeRF asks a network about hundreds of points per pixel, so it is slow; Gaussian Splatting just projects ellipsoids and blends them.</figcaption>
</figure>

Quality in 2024 rivals, sometimes beats, NeRFs while rendering orders of magnitude faster. Training is faster too — instead of gradient descent through neural network, you optimize parameters of individual Gaussians to match training views. Tradeoff: storage. Millions of Gaussians need more memory than compact neural network.

For wildlife system, 3D reconstruction lets researchers build navigable habitat models, measure terrain features, or plan camera placement from desk. Starting new 3D reconstruction project today? Begin with Gaussian Splatting.

## Deformable Convolutions

Now shift from applications to architectural building blocks — components you can plug into existing networks to improve them.

Standard convolution samples pixels on fixed rectangular grid. A 3×3 kernel always samples same 9 relative positions: top-left, top-center, top-right, and so on. This rigidity is strength and weakness. Strength: efficient and translation-equivariant. Weakness: nature is not rectangular.

Imagine wildlife camera captures snake curving through grass. Standard 3×3 kernel sees small square patch. It may catch part of body, but rectangular sampling grid does not follow snake's curve. It needs many layers of context to understand full shape.

**Deformable convolutions** (Dai et al., 2017) fix this by making sampling grid *learnable*. For each output location, network predicts set of 2D offsets — one (Δx, Δy) per sampling point. Kernel's 9 sampling positions shift by those offsets before feature extraction. Offsets are real-valued, not integer pixels, so network uses bilinear interpolation to sample fractional positions.

Crucial detail: offsets come from extra convolutional layer beside main convolution. It takes same input features and produces 2×k×k offset map (k is kernel size). During training, backpropagation flows through convolution weights and offset-prediction layer. Network learns *what* features to extract and *where* to look.

Visualize sampling positions on snake image. Nine points stretch and curve along body instead of sitting in rigid square. Kernel learns to deform itself to match feature geometry.

<figure class="dg">
<svg viewBox="0 0 480 260" role="img" aria-label="Left: a standard 3 by 3 conv samples 9 points on a fixed square grid, which only partly covers a curved snake. Right: a deformable conv adds a learned offset to each of the 9 points, so they bend along the snake. An extra conv predicts 2 times k times k offsets, 18 for k equals 3."><title>Left: a standard 3 by 3 conv samples 9 points on a fixed square grid, which only partly covers a curved snake. Right: a deformable conv adds a learned offset to each of the 9 points, so they bend along the snake. An extra conv predicts 2 times k times k offsets, 18 for k equals 3.</title><desc>A deformable conv learns where to sample: each of the 9 taps gets its own offset, so the kernel bends to fit the shape.</desc>
<defs><marker id="b0908h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">Standard 3×3</text>
<text class="h" x="260" y="24">Deformable 3×3</text>
<path class="ln" d="M20,180 C60,190 80,40 130,60 S190,170 220,120" fill="none"/>
<path class="ln" d="M260,180 C300,190 320,40 370,60 S430,170 460,120" fill="none"/>
<circle class="fa" cx="40" cy="70" r="5"/>
<circle class="fa" cx="80" cy="70" r="5"/>
<circle class="fa" cx="120" cy="70" r="5"/>
<circle class="fa" cx="40" cy="110" r="5"/>
<circle class="fa" cx="80" cy="110" r="5"/>
<circle class="fa" cx="120" cy="110" r="5"/>
<circle class="fa" cx="40" cy="150" r="5"/>
<circle class="fa" cx="80" cy="150" r="5"/>
<circle class="fa" cx="120" cy="150" r="5"/>
<path class="gr dash" d="M40,70 H120 V150 H40 Z M80,70 V150 M40,110 H120"/>
<circle class="fa" cx="271" cy="179" r="5"/><circle class="fa" cx="292" cy="155" r="5"/><circle class="fa" cx="311" cy="116" r="5"/><circle class="fa" cx="332" cy="79" r="5"/><circle class="fa" cx="363" cy="58" r="5"/><circle class="fa" cx="396" cy="79" r="5"/><circle class="fa" cx="419" cy="110" r="5"/><circle class="fa" cx="437" cy="133" r="5"/><circle class="fa" cx="456" cy="126" r="5"/>
<text class="s wa" x="20" y="206">fixed square: sees part</text>
<text class="s ok" x="260" y="206">points follow the curve</text>
<line class="gr" x1="20" y1="218" x2="460" y2="218"/>
<text class="s" x="20" y="240">extra conv predicts 2×k×k offsets (Δx, Δy):</text>
<text class="s m" x="20" y="256">k = 3 → 18 numbers per location, bilinear sampling</text>
</svg>
<figcaption>A deformable conv learns where to sample: each of the 9 taps gets its own offset, so the kernel bends to fit the shape.</figcaption>
</figure>

**Deformable DETR** (Zhu et al., 2021) applies same idea to attention — instead of attending to all positions uniformly, it learns to attend to small set of offset positions around each query. Result: more efficient attention and more relevant focus.

In wildlife system, deformable convolutions help detect animals of many shapes and orientations — coiled snake, bird with spread wings, deer partly occluded by branches — without specialized augmentation for every geometric case.

## Squeeze-and-Excitation Blocks

Convolutional layer produces many channels — each channel acts like feature detector for different pattern. One channel may respond to horizontal edges, another to green textures, another to circular shapes. Typical convolution treats all channels equally. But for any image, some channels matter much more than others. Forest scene does not need "brick texture" channel at full volume.

**Squeeze-and-Excitation (SE) blocks** (Hu et al., 2018) add simple mechanism that lets network learn which channels matter for each input. This is **channel attention**.

Process has two steps. First, **squeeze**: each channel's full spatial feature map is reduced to one number with global average pooling. If you start with 7×7×512 feature map, you get 512-dimensional vector. Each number summarizes one channel's overall activation. This is "what is present?" summary.

Second, **excitation**: summary vector passes through small two-layer fully connected bottleneck network — first down to, say, 512/16 = 32 neurons (with ReLU), then back up to 512 neurons (with sigmoid). Output is 512 values between 0 and 1 — one per channel. These are learned importance weights. Multiply each channel by its weight, and channels that matter for current input get amplified while unhelpful ones get suppressed.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="SE block on a 7 by 7 by 512 feature map. Squeeze: global average pool gives 512 numbers. Excitation: a fully connected layer down to 32 with ReLU, then up to 512 with sigmoid, gives 512 weights between 0 and 1. Scale: each channel is multiplied by its weight, giving 7 by 7 by 512 again."><title>SE block on a 7 by 7 by 512 feature map. Squeeze: global average pool gives 512 numbers. Excitation: a fully connected layer down to 32 with ReLU, then up to 512 with sigmoid, gives 512 weights between 0 and 1. Scale: each channel is multiplied by its weight, giving 7 by 7 by 512 again.</title><desc>An SE block squeezes each channel to one number, learns a 0 to 1 weight per channel, and rescales the map so useful channels get louder.</desc>
<defs><marker id="b0908i" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="30" y="44" width="60" height="60"/><rect class="bx" x="24" y="38" width="60" height="60"/><rect class="bx" x="18" y="32" width="60" height="60"/>
<text class="mono s" x="54" y="126" text-anchor="middle">7×7×512</text>
<path class="la" d="M96,68 H124" marker-end="url(#b0908i)"/>
<text class="s m" x="110" y="58" text-anchor="middle">GAP</text>
<rect class="bxa" x="126" y="30" width="16" height="80"/>
<text class="mono s" x="134" y="126" text-anchor="middle">512</text>
<path class="la" d="M142,70 H170" marker-end="url(#b0908i)"/>
<rect class="bx" x="172" y="54" width="16" height="32"/>
<text class="mono s" x="180" y="126" text-anchor="middle">32</text>
<text class="s m" x="180" y="46" text-anchor="middle">ReLU</text>
<path class="la" d="M188,70 H216" marker-end="url(#b0908i)"/>
<rect class="bxo" x="218" y="30" width="16" height="80"/>
<text class="mono s" x="226" y="126" text-anchor="middle">512</text>
<text class="s m" x="226" y="22" text-anchor="middle">sigmoid</text>
<path class="lo" d="M234,70 H300"/>
<text class="s ok" x="267" y="62" text-anchor="middle">× each</text>
<rect class="bx" x="322" y="44" width="60" height="60"/><rect class="bx" x="316" y="38" width="60" height="60"/><rect class="bx" x="310" y="32" width="60" height="60"/>
<path class="lo" d="M300,70 H308"/>
<text class="mono s" x="346" y="126" text-anchor="middle">7×7×512</text>
<text class="s" x="134" y="150" text-anchor="middle">squeeze</text>
<text class="s" x="203" y="150" text-anchor="middle">excite</text>
<text class="s" x="300" y="150" text-anchor="middle">scale</text>
<line class="gr" x1="20" y1="166" x2="460" y2="166"/>
<text class="s" x="20" y="188">weights for one forest image:</text>
<text class="s" x="20" y="216">animal shape</text><rect class="bxo" x="150" y="204" width="200" height="16"/><text class="mono s ok" x="358" y="216">→ up</text>
<text class="s" x="20" y="244">green texture</text><rect class="bxw" x="150" y="232" width="40" height="16"/><text class="mono s wa" x="198" y="244">→ down</text>
<text class="s m" x="20" y="276">512 → 32 → 512 keeps it tiny</text>
</svg>
<figcaption>An SE block squeezes each channel to one number, learns a 0 to 1 weight per channel, and rescales the map so useful channels get louder.</figcaption>
</figure>

Bottleneck matters because it keeps SE block lightweight. Going from 512 to 32 and back forces network to learn compressed, generalizable channel relationship instead of memorizing arbitrary per-channel weights. Parameter count added by SE block is negligible compared with layers it modifies.

SENet won 2017 ImageNet competition, improving top-1 accuracy by about 1% across many architectures at minimal computational cost. Since then, SE blocks or close variants have been added to EfficientNet, RegNet, MobileNetV3, and many more. This is classic neural-architecture free lunch — drop in, get small consistent gain, move on.

For wildlife system, SE blocks help classification backbone focus on species-relevant features while suppressing irrelevant background textures. In forest scene full of green foliage, block learns to turn down "green texture" channels and turn up "animal shape" channels, adapting attention to current input.

## Stepping Back

We started at pixel level with optical flow — raw motion between frames. Then tracking, where detections gain persistent identities. Then pose estimation for body posture, and video understanding for behavior over time. After that came visual search with learned embeddings, super-resolution for low-quality captures, 3D reconstruction with NeRFs and Gaussian Splatting, and two architectural blocks — deformable convolutions and SE blocks — that improve networks behind all of it.

Next time you see job posting asking for "experience with multi-object tracking" or paper citing "deformable attention," goal is simple: no more nod-and-change-subject. Have concrete mental model of what happens under hood. Then dig into implementation details with confidence.

## Recall
1. What does optical flow produce, and how does RAFT estimate it?
2. How do SORT, DeepSORT and ByteTrack differ in how they link detections across frames?
3. What is the difference between top-down and bottom-up pose estimation?
4. Why did video models move from 3D convolutions to video transformers, and why can VideoMAE mask 90% of patches?
5. What do contrastive loss, triplet loss and ArcFace each do for an embedding space?
6. Why must super-resolution output be trusted carefully?
7. How does Gaussian Splatting get real-time rendering compared with NeRF?
8. What do the squeeze and excitation steps of an SE block do?

<details><summary>Answers</summary>

1. A dense motion map: a vector (dx, dy) for every pixel between two frames. RAFT builds an all-pairs correlation volume between the frames' features and iteratively refines a flow estimate with a ConvGRU (12–32 iterations).
2. SORT uses position only: a Kalman filter predicts each track, and the Hungarian algorithm matches predictions to detections. DeepSORT adds a CNN appearance embedding so identities survive occlusion. ByteTrack keeps low-confidence detections and matches in two rounds (high-confidence first, then low), without an appearance CNN.
3. Top-down detects each individual first, then runs a keypoint network (e.g. HRNet) on each crop: more accurate, slower in crowds. Bottom-up detects all keypoints at once and groups them (e.g. OpenPose with Part Affinity Fields): one pass regardless of crowd size, but grouping can fail when bodies overlap.
4. 3D convolutions are local (a 3×3×3 kernel sees 3 frames), so long actions need very deep nets. Transformers like TimeSformer and ViViT attend across space and time directly. Video has huge temporal redundancy, so heavy masking still leaves enough to reconstruct.
5. Contrastive loss pulls similar pairs together and pushes dissimilar pairs apart up to a margin. Triplet loss makes anchor-positive distance smaller than anchor-negative distance by a margin (needs hard negative mining). ArcFace normalizes embeddings and weights and adds an angular margin to the correct class, giving tighter class clusters.
6. The model hallucinates plausible detail from training patterns; it does not recover lost information. That is fine for display but misleading for identification, medical or forensic use.
7. It represents the scene as millions of 3D Gaussians (position, shape, color, opacity) and projects ("splats") them onto the camera plane, with no per-ray network evaluations, reaching 60+ FPS.
8. Squeeze: global average pooling turns each channel map into one number. Excitation: a small bottleneck FC network (e.g. 512 → 32 → 512, ReLU then sigmoid) outputs a 0–1 weight per channel, which scales each channel up or down.

</details>

## Related on BackpropBytes
- [07 Computer Vision](../parts/07-computer-vision.html)
- [07 Computer Vision · Full syllabus](../syllabus/07-computer-vision.html)
- [11 Retrieval, Search & Generative Models](../parts/11-retrieval-search-generative-models.html)
- [06 Sequence Models & Transformers](../parts/06-sequence-models-transformers.html)
