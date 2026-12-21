# 295 — Production systems

**Part:** 07 Computer Vision
**Status:** done
**Started:** 2026-12-22
**Method:** Hunt primary sources -> read them like code -> point notes -> grow the report

## What we are looking at

This is not "how to train a detector". It is everything between a checkpoint and a decision someone trusts: putting the model on live traffic without breaking things, decoding and sampling video fast enough, keeping an object's identity stable across frames, proving a new model is actually better, noticing when the world moves away from the model, turning uncertain frames into labels, and rolling it all out with a way back.

The model is the small part. Sculley et al. describe real ML systems as a thin ML core surrounded by configuration, data collection and verification, feature extraction, process management, serving infrastructure, analysis tools and monitoring, and conclude that "it is common to incur massive ongoing maintenance costs in real-world ML systems" (Source: https://papers.nips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf). CD4ML makes the same point from the delivery side: an ML application changes along three axes at once, "the code itself, the model, and the data" (Source: https://martinfowler.com/articles/cd4ml.html). In vision the data axis is a camera feed, so it never stops changing.

The eight sections below follow the eight items in the task. The running example is a video alerting product: cameras in, boxes and tracks out, an operator or an action decides what to do with them.

## 1. Offline-to-online transition

Offline metrics are a proxy, and a weak one. The model meets a distribution the test set never had: new camera models, night, rain, lens dirt, re-encoding artifacts, a new uniform color, a shifted camera angle. The Rules of ML spend several rules on exactly this gap, for example "Rule #31: Beware that if you join data from a table at training and serving time, the data in the table may change", and they warn separately about stale models and feedback loops between a model and the data it generates (Source: https://developers.google.com/machine-learning/guides/rules-of-ml).

The transition is therefore a ladder of gates, not a switch. Each gate answers a narrower question than the one before:

- **Offline eval** - is it better on a frozen set? Includes slices (night, small objects, each camera) and latency on the target GPU. Cheap, low confidence.
- **Shadow** - does it behave on real traffic? Mirror a small share of inputs, run the candidate, compare with the champion, act on nothing. Catches crashes, absurd outputs, latency surprises. Costs roughly one extra inference per shadowed stream.
- **Canary** - does it harm a small slice? Act on 1-5% of traffic with automatic rollback on guardrails. A canary release is "a technique to reduce the risk of introducing a new software version in production by slowly rolling out the change to a small subset of users before rolling it out to the entire infrastructure" (Source: https://martinfowler.com/bliki/CanaryRelease.html).
- **A/B test** - is it better? Randomized, powered, a pre-registered product metric. This is a decision tool, not a safety check.
- **Ramp** - 5 -> 25 -> 50 -> 100% with a bake time at each step and the old version kept warm for rollback.

Two numbers keep the ladder honest. First, a canary at 5% of traffic with a 20% error rate only adds 1% to the global error rate: if you watch the global rate you will miss it, so thresholds belong to the canary slice. Second, most ideas do not work. Microsoft's experimentation team reports that "only about 1/3 of ideas improve the metrics they were designed to improve" (Source: https://www.exp-platform.com/Documents/2009-02_ControlledExperiments.pdf). An offline win is a prior, not proof.

The offline/online gap has a test-suite name too. Monitor 3 of the ML Test Score asks that "Training and serving features compute the same values" (Source: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/). Share the preprocessing code between the two paths and log both the raw input and the preprocessed tensor at serving.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Five gates from offline evaluation to full rollout: offline eval, shadow, canary, A/B test and ramp to 100 percent. Each gate has the evidence it produces and what it can catch.">
<defs><marker id="r295aa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">Five gates, each answering one question</text>
<rect class="bxa" x="16" y="36" width="150" height="44" rx="6"/>
<text x="91" y="63" text-anchor="middle">offline eval</text>
<text class="s" x="180" y="52">Is it better on the frozen set?</text>
<text class="s m" x="180" y="68">slices: night, small objects, each camera</text>
<path class="ln" d="M91,80 V94" marker-end="url(#r295aa)"/>
<rect class="bxa" x="16" y="96" width="150" height="44" rx="6"/>
<text x="91" y="123" text-anchor="middle">shadow</text>
<text class="s" x="180" y="112">Does it behave on real traffic?</text>
<text class="s m" x="180" y="128">mirror 1-5%; compare to champion; no impact</text>
<path class="ln" d="M91,140 V154" marker-end="url(#r295aa)"/>
<rect class="bxa" x="16" y="156" width="150" height="44" rx="6"/>
<text x="91" y="183" text-anchor="middle">canary</text>
<text class="s" x="180" y="172">Does it harm a small slice?</text>
<text class="s m" x="180" y="188">1-5% traffic; auto-rollback on error rate, p99</text>
<path class="ln" d="M91,200 V214" marker-end="url(#r295aa)"/>
<rect class="bxa" x="16" y="216" width="150" height="44" rx="6"/>
<text x="91" y="243" text-anchor="middle">A/B test</text>
<text class="s" x="180" y="232">Is it better for users?</text>
<text class="s m" x="180" y="248">randomized, powered, one pre-registered metric</text>
<path class="ln" d="M91,260 V274" marker-end="url(#r295aa)"/>
<rect class="bxo" x="16" y="276" width="150" height="44" rx="6"/>
<text x="91" y="303" text-anchor="middle">ramp to 100%</text>
<text class="s" x="180" y="292">Is it safe everywhere?</text>
<text class="s m" x="180" y="308">5 → 25 → 50 → 100%; bake time; rollback warm</text>
</svg>
<figcaption>Each gate is cheaper to reverse than the next: a bad model should die as low on the ladder as possible.</figcaption>
</figure>

## 2. Streaming inference

Video is an unbounded, often out-of-order stream. The Dataflow model frames the design space as a trade between correctness, latency and cost on unbounded data (Source: https://research.google/pubs/the-dataflow-model-a-practical-approach-to-balancing-correctness-latency-and-cost-in-massive-scale-unbounded-out-of-order-data-processing/). Flink's docs make the two clocks concrete: processing time is "the system time of the machine that is executing the respective operation", the simplest option with the best latency but no determinism; event time is "the time that each individual event occurred on its originating device", which needs watermarks and waits for out-of-order data (Source: https://nightlies.apache.org/flink/flink-docs-release-1.20/docs/concepts/time/).

A typical pipeline, with the cost of each stage:

1. **Ingest** - RTSP, WebRTC or files. Network loss shows up here as gaps, not errors.
2. **Demux and decode** - CPU or NVDEC. Decoding is the hidden cost: every pixel must be materialized before any model sees it.
3. **Sample** - decide which frames are worth decoding further (§3).
4. **Preprocess** - resize, letterbox, normalize, color convert. On GPU this should overlap with inference.
5. **Batch** - dynamic batching trades latency for throughput.
6. **Infer** - the serving engine (Triton, TensorRT, ONNX Runtime).
7. **Postprocess** - NMS, thresholds, coordinate mapping back to the source.
8. **Track** - per-stream state (§4).
9. **Business logic** - zones, dwell time, counts.
10. **Sink** - alert, database, clip writer.

Serving engines have specific answers to the streaming shape. Triton's dynamic batcher groups requests up to `max_batch_size` and waits at most `max_queue_delay_microseconds` (Source: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html). Stateful models keep per-stream state keyed by a sequence ID (Source: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/state_management.html). Decoupled models send many responses per request, possibly out of order, which is why they need gRPC streaming rather than plain HTTP (Source: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/decoupled_models.html). In ensembles, `max_inflight_requests` bounds how much intermediate tensor memory a burst can pin (Source: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/server_guide/model_pipelines.html). Rate limiting, response caching and per-model metrics are built in too (Sources: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/rate_limiter.html, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/response_cache.html, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html).

The most important design choice is what to do when the consumer is slower than the producer. An unbounded queue converts overload into latency and then into memory death; blocking the producer converts it into latency only. For video, drop: a stale frame is worth less than a fresh one. Reactive Streams states the principle: back pressure is "an integral part of this model in order to allow the queues which mediate between threads to be bounded" (Source: https://www.reactive-streams.org/). Make the policy explicit and per camera - drop-oldest by default - so one dead camera cannot starve the others.

DeepStream is a useful industrial reference for the same decisions. `interval` is documented as the "Interval for inferencing (number of batched buffers skipped)" (Source: https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html). When nvinfer runs as a secondary classifier with a tracker upstream, it caches the classification per object ID and infers again only when the object is first seen or its bounding-box area grows by 20% or more (same source). That is the whole production mindset in one config flag: do not run the expensive model when the answer cannot have changed.

The arithmetic is sobering. At 30 fps, one hour is 108,000 frames. A 640x640 RGB uint8 frame is 1.23 MB, so one hour decoded is about 132 GB. Sampling at 1 fps keeps 3,600 frames, about 4.4 GB - a 30x cut before any model runs.

<figure class="dg">
<svg viewBox="0 0 420 470" role="img" aria-label="One video stream through nine stages: camera, decode, sample, bounded queue, batch, model, postprocess, tracker, alert. The dashed return from the model to the queue is backpressure: when the GPU lags, the queue drops old frames instead of growing.">
<defs><marker id="r295ba" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r295bb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">One stream, end to end</text>
<rect class="bx" x="16" y="34" width="160" height="34" rx="5"/>
<text x="96" y="56" text-anchor="middle">camera / RTSP</text>
<text class="s m" x="186" y="56">unbounded input</text>
<path class="ln" d="M96,68 V80" marker-end="url(#r295ba)"/>
<rect class="bx" x="16" y="82" width="160" height="34" rx="5"/>
<text x="96" y="104" text-anchor="middle">decode (CPU or NVDEC)</text>
<text class="s m" x="186" y="104">often the hidden cost</text>
<path class="ln" d="M96,116 V128" marker-end="url(#r295ba)"/>
<rect class="bxa" x="16" y="130" width="160" height="34" rx="5"/>
<text x="96" y="152" text-anchor="middle">sample frames</text>
<text class="s m" x="186" y="152">drop first: stride, scene, motion</text>
<path class="ln" d="M96,164 V176" marker-end="url(#r295ba)"/>
<rect class="bxo" x="16" y="178" width="160" height="34" rx="5"/>
<text x="96" y="200" text-anchor="middle">bounded queue</text>
<text class="s m" x="186" y="200">drop oldest; never grow</text>
<path class="ln" d="M96,212 V224" marker-end="url(#r295ba)"/>
<rect class="bx" x="16" y="226" width="160" height="34" rx="5"/>
<text x="96" y="248" text-anchor="middle">dynamic batch</text>
<text class="s m" x="186" y="248">queue delay: latency ↔ throughput</text>
<path class="ln" d="M96,260 V272" marker-end="url(#r295ba)"/>
<rect class="bxa" x="16" y="274" width="160" height="34" rx="5"/>
<text x="96" y="296" text-anchor="middle">model (Triton)</text>
<text class="s m" x="186" y="296">the scarce GPU</text>
<path class="ln" d="M96,308 V320" marker-end="url(#r295ba)"/>
<rect class="bx" x="16" y="322" width="160" height="34" rx="5"/>
<text x="96" y="344" text-anchor="middle">NMS / postprocess</text>
<text class="s m" x="186" y="344">thresholds are product decisions</text>
<path class="ln" d="M96,356 V368" marker-end="url(#r295ba)"/>
<rect class="bxo" x="16" y="370" width="160" height="34" rx="5"/>
<text x="96" y="392" text-anchor="middle">tracker</text>
<text class="s m" x="186" y="392">per-stream state; keeps IDs stable</text>
<path class="ln" d="M96,404 V416" marker-end="url(#r295ba)"/>
<rect class="bx" x="16" y="418" width="160" height="34" rx="5"/>
<text x="96" y="440" text-anchor="middle">alert / store</text>
<text class="s m" x="186" y="440">idempotent sink: (camera, pts)</text>
<path class="lw dash" d="M16,291 H8 V195 H14" marker-end="url(#r295bb)"/>
</svg>
<figcaption>Nine stages; the dashed return is backpressure. When the GPU lags, the queue drops old frames instead of growing without bound.</figcaption>
</figure>

## 3. Frame sampling

Two frames 33 ms apart are almost identical, so running the model on every frame is paying for redundancy. Sampling is not only an optimization: it sets the temporal resolution of everything downstream, including evaluation.

The common strategies, from dumbest to smartest:

- **Every frame** - maximum recall, maximum cost.
- **Fixed stride** - keep every k-th frame, or use FFmpeg's `fps` filter, which converts to a target frame rate by dropping or duplicating frames (Source: https://ffmpeg.org/ffmpeg-filters.html).
- **Keyframes only** - I-frames are cheap to seek to and decode, but spacing is uneven and controlled by the encoder.
- **Scene change** - sample at cuts (PySceneDetect's content-aware detector: https://www.scenedetect.com/docs/), good for indexing, bad for slow events inside a long shot.
- **Motion-adaptive** - sample more when pixel difference or optical flow is high; spends the budget where the picture changes.
- **Clip-level sparse sampling** - TSN splits a video into segments and samples one snippet per segment, "combines a sparse temporal sampling strategy and video-level supervision" and covers the whole clip with a handful of forward passes (Source: https://arxiv.org/abs/1608.00859). SlowFast goes the other way: a slow pathway at low frame rate for spatial semantics plus a light, fast pathway at high frame rate for motion (Source: https://arxiv.org/abs/1812.03982).

The hard limit is Nyquist: to see an event you need more than two samples per event period (Source: https://en.wikipedia.org/wiki/Nyquist%E2%80%93Shannon_sampling_theorem). A 0.1 s event gets 4 samples at 30 fps, 1 at 5 fps, and can fall entirely between samples at 1 fps. No model can recover what sampling never captured - the ceiling is set before inference.

Sampling also changes the metric. Evaluating a tracker at 1 fps is a different task from evaluating it at 30 fps, and a detection mAP measured on keyframes is not comparable to one measured on every frame. Keep the evaluation sampling identical to the serving sampling, and report the rate next to every number.

<figure class="dg">
<svg viewBox="0 0 500 240" role="img" aria-label="A one-second timeline with tick marks at 30 fps, 5 fps and 1 fps. A 0.1 second event band is crossed by four samples at 30 fps, one sample at 5 fps and none at 1 fps.">
<text class="h" x="12" y="20">Sampling sets the ceiling</text>
<text class="s wa" x="300" y="40" text-anchor="middle">0.1 s event</text>
<rect class="bxw dash" x="280" y="46" width="40" height="150"/>
<text class="s" x="12" y="80">30 fps</text>
<text class="s ok" x="12" y="94">4 hits</text>
<text class="s" x="12" y="130">5 fps</text>
<text class="s ok" x="12" y="144">1 hit</text>
<text class="s" x="12" y="180">1 fps</text>
<text class="s wa" x="12" y="194">0 hits</text>
<path class="ln" d="M80,70 V84"/> <path class="ln" d="M93,70 V84"/> <path class="ln" d="M107,70 V84"/> <path class="ln" d="M120,70 V84"/> <path class="ln" d="M133,70 V84"/> <path class="ln" d="M147,70 V84"/> <path class="ln" d="M160,70 V84"/> <path class="ln" d="M173,70 V84"/> <path class="ln" d="M187,70 V84"/> <path class="ln" d="M200,70 V84"/> <path class="ln" d="M213,70 V84"/> <path class="ln" d="M227,70 V84"/> <path class="ln" d="M240,70 V84"/> <path class="ln" d="M253,70 V84"/> <path class="ln" d="M267,70 V84"/> <path class="ln" d="M280,70 V84"/> <path class="ln" d="M293,70 V84"/> <path class="ln" d="M307,70 V84"/> <path class="ln" d="M320,70 V84"/> <path class="ln" d="M333,70 V84"/> <path class="ln" d="M347,70 V84"/> <path class="ln" d="M360,70 V84"/> <path class="ln" d="M373,70 V84"/> <path class="ln" d="M387,70 V84"/> <path class="ln" d="M400,70 V84"/> <path class="ln" d="M413,70 V84"/> <path class="ln" d="M427,70 V84"/> <path class="ln" d="M440,70 V84"/> <path class="ln" d="M453,70 V84"/> <path class="ln" d="M467,70 V84"/> <path class="ln" d="M480,70 V84"/>
<path class="ln" d="M80,120 V134"/> <path class="ln" d="M160,120 V134"/> <path class="ln" d="M240,120 V134"/> <path class="ln" d="M320,120 V134"/> <path class="ln" d="M400,120 V134"/> <path class="ln" d="M480,120 V134"/>
<path class="ln" d="M80,170 V184"/> <path class="ln" d="M480,170 V184"/>
<path class="ln" d="M80,206 H480"/>
<text class="s m" x="80" y="224" text-anchor="middle">0 s</text>
<text class="s m" x="480" y="224" text-anchor="middle">1 s</text>
</svg>
<figcaption>A 0.1 s event: 4 samples at 30 fps, 1 at 5 fps, 0 at 1 fps. The model only ever sees what the sampler kept.</figcaption>
</figure>

## 4. Temporal consistency

Per-frame outputs are noisy: boxes jitter, a class flips, one missed detection splits an object into two. Temporal consistency means the output is a function of a window of frames, not a single frame. In production the workhorse is a tracker sitting between the detector and the business logic.

- **SORT** - a Kalman filter predicts each track's next box, the Hungarian algorithm matches detections to predictions by IoU. It has no appearance model, yet "updates at a rate of 260 Hz which is over 20x faster than other state-of-the-art trackers", and changing the detector improved tracking by up to 18.9% (Source: https://arxiv.org/abs/1602.00763).
- **DeepSORT** - adds an appearance descriptor and a Mahalanobis gate, so a track survives a brief overlap with another object (Source: https://arxiv.org/abs/1703.07402).
- **ByteTrack** - associates almost every box, including low-confidence ones, in a second stage: low-score boxes are matched against existing tracks by similarity, which recovers occluded objects and filters background. It reports 80.3 MOTA, 77.3 IDF1 and 63.1 HOTA on the MOT17 test set at 30 FPS on a single V100 (Source: https://arxiv.org/abs/2110.06864).
- **BoT-SORT** - adds camera motion compensation and optional ReID on top of ByteTrack-style association (Source: https://arxiv.org/abs/2206.14221).

A track has a lifecycle: it is tentative when born, confirmed after enough hits, lost after misses, removed when the track buffer expires - and it can be revived by a re-identification match. The `max_age` / track-buffer value is a product decision: too short and a person crossing behind a pillar becomes two people; too long and two different people merge into one track.

At the track level you can apply cheap smoothing that would be wrong per frame: hysteresis on the class (switch only after k of n frames agree), voting over the track's history, box smoothing, dwell-time accumulation. Online tracking is causal and is what live alerts can use; offline two-pass tracking can use future frames and is fine for reports.

Metrics matter because they point at different failures. MOTA lumps misses, false positives and ID switches into one number; IDF1 measures identity preservation; HOTA balances detection and association. For an alerting product the honest operational metrics are usually false alerts per camera-hour and ID switches per real object, not mAP.

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Track lifecycle. A detection either matches an existing track or starts a tentative one. Tentative becomes confirmed after three hits. Confirmed emits a stable ID, becomes lost on a miss, and a lost track is either re-matched or removed after max age.">
<defs><marker id="r295ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r295cb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker><marker id="r295cc" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">A track is a state machine</text>
<rect class="bxa" x="16" y="120" width="110" height="38" rx="5"/>
<text x="71" y="144" text-anchor="middle">detections</text>
<rect class="bx" x="180" y="40" width="120" height="38" rx="5"/>
<text x="240" y="64" text-anchor="middle">TENTATIVE</text>
<rect class="bxo" x="180" y="120" width="110" height="38" rx="5"/>
<text x="235" y="144" text-anchor="middle">CONFIRMED</text>
<rect class="bxw" x="180" y="200" width="110" height="38" rx="5"/>
<text x="235" y="224" text-anchor="middle">LOST</text>
<rect class="bxo" x="350" y="120" width="110" height="38" rx="5"/>
<text x="405" y="144" text-anchor="middle">emit track</text>
<rect class="bx" x="350" y="200" width="110" height="38" rx="5"/>
<text x="405" y="224" text-anchor="middle">REMOVED</text>
<path class="ln" d="M126,132 H178" marker-end="url(#r295ca)"/>
<text class="s m" x="152" y="124" text-anchor="middle">match</text>
<path class="ln" d="M71,120 V59 H178" marker-end="url(#r295ca)"/>
<text class="s m" x="128" y="51" text-anchor="middle">no match</text>
<path class="lo" d="M240,78 V118" marker-end="url(#r295cb)"/>
<text class="s ok" x="248" y="102">3 hits</text>
<path class="lo" d="M290,139 H348" marker-end="url(#r295cb)"/>
<text class="s ok" x="319" y="116" text-anchor="middle">ID stable</text>
<path class="lw" d="M235,158 V198" marker-end="url(#r295cc)"/>
<text class="s wa" x="243" y="182">miss</text>
<path class="ln" d="M180,219 H160 V158 H178" marker-end="url(#r295ca)"/>
<text class="s m" x="154" y="192" text-anchor="end">re-match</text>
<path class="lw" d="M290,219 H348" marker-end="url(#r295cc)"/>
<text class="s wa" x="319" y="211" text-anchor="middle">max_age</text>
<text class="s m" x="16" y="280">n hits to confirm · max_age (track buffer) to forget · ReID can revive a lost ID</text>
</svg>
<figcaption>Identity is a state machine, not a per-frame label: confirm, coast through misses, then forget.</figcaption>
</figure>

## 5. A/B testing vision models

Online experiments are how you find out whether any of this helped. The Expedia/Microsoft/Airbnb-style literature is blunt about the prerequisites: random assignment ("The key here is 'random.' Users cannot be distributed 'any old which way'"), a trustworthy metric, and a check that the split actually happened. The last one has a name: a **sample ratio mismatch** (SRM), detected with a chi-square test on the observed vs expected ratio, and "most of the time, SRM implies a severe selection bias, enough to render the experiment results invalid" (Source: https://www.exp-platform.com/Documents/2013-02OnlineControlledExperiments.pdf).

Vision specifics:

- **Randomize the right unit.** A camera or a site, not a frame. Randomizing frames means the same object is sometimes seen by the treatment and sometimes by the control, which contaminates both. Cameras are independent streams, which makes camera-level splits clean - but shared GPU capacity means latency interference leaks across variants, so measure latency per variant separately.
- **One primary metric, plus guardrails.** Primary: a product metric (false alerts per camera-hour, missed events, operator minutes). Guardrails: p99 latency, dropped frames, GPU cost, crash rate. Detection quality (mAP on an audit sample) is a diagnostic, not the decision.
- **You cannot label all traffic.** Combine a cheap proxy (confidence distribution, alert volume, track stability) with a labeled audit sample and confidence intervals. A proxy can move while quality does not.
- **Power it up front.** Use a sample-size calculator before the test (https://www.evanmiller.org/ab-testing/sample-size.html). Rare events (one incident per camera-week) need many camera-weeks, not one afternoon.
- **Cover the cycle.** At least a week, ideally two: day/night, weekday/weekend, weather. Avoid novelty effects.
- **Do not peek and stop.** Sequential looks inflate false positives; fix the duration in advance or use methods designed for continuous monitoring.
- **Watch multiplicity.** Ten metrics at p < 0.05 give you a "win" for free; pre-register one primary.

Canary and A/B are different tools and should not be conflated: the canary is a safety gate with automatic rollback, the A/B test is a decision with statistics. Argo Rollouts is a concrete canary implementation: a rollout is a list of steps such as `setWeight` and `pause`, optionally with an `AnalysisRun` that promotes or aborts based on metrics (Source: https://argoproj.github.io/argo-rollouts/features/canary/).

## 6. System monitoring

Google SRE's four golden signals are still the right skeleton: "latency, traffic, errors, and saturation. If you can only measure four metrics of your user-facing system, focus on these four" (Source: https://sre.google/sre-book/monitoring-distributed-systems/). For a vision service, add the signals that only exist in video: frames in and out per second, queue depth per camera, dropped frames, decode failures, time since the last frame per camera, GPU utilization and memory (DCGM: https://github.com/NVIDIA/dcgm-exporter), batch-size distribution, and stage latency - decode, preprocess, infer, postprocess, track.

Slos turn these into promises: for example "99% of frames end to end within 500 ms" or "99.9% of cameras deliver a frame every minute". The error budget is 1 - SLO; an error budget policy decides what happens when it is spent (Source: https://sre.google/sre-book/service-level-objectives/). Page on symptoms that mean users are affected; keep causes on dashboards (Source: https://sre.google/sre-book/monitoring-distributed-systems/).

Two statistical traps. Averages hide tails: "If you run a web service with an average latency of 100 ms at 1,000 requests per second, 1% of requests might easily take 5 seconds" (same source). And percentiles do not average: p99 across replicas is not the mean of their p99s; compute it from merged histograms (Source: https://prometheus.io/docs/practices/histograms/).

Model-level monitoring is a second stack on top of the service one:

- **Invariants and schema** - resolution, aspect ratio, brightness, timestamp monotonicity, class counts. The ML Test Score calls these Data 1-2 and Monitor 1-2 (Source: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/).
- **Drift** - PSI for binned distributions (conventionally < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant; these cutoffs are conventions, and sensitivity depends heavily on sample size and bin count - see NannyML's method comparison: https://nannyml.readthedocs.io/en/stable/), plus KS for continuous features (https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test), chi-square for categorical, Jensen-Shannon and Wasserstein as alternatives. A NeurIPS 2019 study of dataset-shift detection found that two-sample testing on pretrained-classifier embeddings performed best across their shifts, and that domain-discriminating approaches were most useful for characterizing whether a shift is harmful (Source: https://arxiv.org/abs/1810.11953).
- **Performance without labels** - proxy metrics, label-free estimators (confidence-based, NannyML CBPE/DDM), and a delayed audit sample. The annotation queue is part of the monitoring system.
- **Staleness** - the model is a dependency like any other. Model 4 in the ML Test Score asks that the impact of model staleness be known, and Monitor 4 checks that the model is not too stale (Source: https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/).

Alert hygiene decides whether any of this survives contact with on-call: every page actionable, owned and runbooked; `for:` durations to stop flapping; dedupe by camera group; and an explicit retention policy for logs (with PII redaction), because the logs are what let you reproduce a bad decision a week later.

<figure class="dg">
<svg viewBox="0 0 480 290" role="img" aria-label="Four monitoring layers. Input data feeds service health, which feeds model quality, which feeds business outcomes. Lower layers are causes, upper layers are symptoms.">
<text class="h" x="16" y="20">Four layers: causes below, symptoms above</text>
<rect class="bxw" x="16" y="36" width="448" height="48" rx="6"/>
<text class="h" x="28" y="56">business</text>
<text class="s m" x="28" y="74">false alerts · missed events · operator minutes</text>
<text class="s wa" x="452" y="56" text-anchor="end">page</text>
<rect class="bx" x="16" y="96" width="448" height="48" rx="6"/>
<text class="h" x="28" y="116">model quality</text>
<text class="s m" x="28" y="134">audit mAP · confidence · drift PSI bands</text>
<text class="s m" x="452" y="116" text-anchor="end">dash</text>
<rect class="bxa" x="16" y="156" width="448" height="48" rx="6"/>
<text class="h" x="28" y="176">service</text>
<text class="s m" x="28" y="194">golden signals · queue depth · dropped frames</text>
<text class="s ac" x="452" y="176" text-anchor="end">page</text>
<rect class="bx" x="16" y="216" width="448" height="48" rx="6"/>
<text class="h" x="28" y="236">input / data</text>
<text class="s m" x="28" y="254">schema · brightness · time skew · decode fails</text>
<text class="s m" x="452" y="236" text-anchor="end">log</text>
</svg>
<figcaption>Debug downward, page upward: the input layer explains, the business layer decides whether anyone cares.</figcaption>
</figure>

## 7. Annotation pipelines

Labels are the bottleneck: "Labeling training data is increasingly the largest bottleneck in deploying machine learning systems" (Source: https://arxiv.org/abs/1711.10160). A production annotation pipeline is a loop, not a queue:

**collect -> dedupe -> select -> pre-label -> human label -> QA -> version -> train -> evaluate -> deploy -> collect errors -> ...**

- **Select.** Active learning picks the next batch from a pool: uncertainty sampling, diversity, query-by-committee, expected model change (Source: https://burrsettles.com/pub/settles.activelearning.pdf). For video, select tracks or clips, not frames - one label should cover many frames - and keep a random slice so the dataset is not only hard cases.
- **Pre-label.** Model predictions as an editable starting point (Label Studio's ML backend does exactly this: https://github.com/HumanSignal/label-studio). It is a big speedup and a big anchoring risk: hide predictions on a fraction of items for blind QA.
- **QA.** Written guidelines, gold questions with known answers, consensus on a sample, adjudication of disagreements. Measure agreement, not just volume: Cohen's kappa is kappa = (p_o - p_e) / (1 - p_e), which corrects for chance agreement (https://en.wikipedia.org/wiki/Cohen%27s_kappa); Krippendorff's alpha handles more than two raters and missing labels (https://en.wikipedia.org/wiki/Krippendorff%27s_alpha). A kappa around 0.6-0.8 is conventionally "substantial"; below that, the guideline, not the annotator, is usually the problem.
- **Programmatic labels.** Labeling functions plus a label model (Snorkel) let experts encode heuristics instead of labeling every item. The Snorkel authors report that experts build models 2.8x faster and improve performance by an average 45.5% versus seven hours of hand labeling, landing within 3.60% of models trained on large curated sets (Source: https://arxiv.org/abs/1711.10160). Use it to bootstrap, never to replace the gold set.
- **Version and trace.** A dataset version pinned by hash (DVC: https://dvc.org/doc), with lineage from model version to training data, documented in a model card (https://arxiv.org/abs/1810.03993) or a datasheet (https://arxiv.org/abs/1803.09010).
- **Vision details.** Boxes, polygons, masks and track IDs; temporal propagation of masks; COCO JSON as the interchange format (https://cocodataset.org/#format-data); and privacy work - faces, plates, homes - before anything is stored.

The subtle failure mode is that annotation quality is a moving target: annotators drift, guidelines change, pre-label models improve. Store the annotator, the guideline version and the model that pre-labeled each item, or you cannot explain a metric jump six months later.

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="The annotation loop. Unlabeled pool, select batch, pre-label, human label, QA with kappa and gold questions, dataset version, train and eval, deploy and monitor, then back to the pool with new errors.">
<defs><marker id="r295da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="16" y="20">The label flywheel</text>
<rect class="bx" x="16" y="30" width="150" height="36" rx="5"/>
<text x="91" y="53" text-anchor="middle">unlabeled pool</text>
<rect class="bxa" x="314" y="30" width="150" height="36" rx="5"/>
<text x="389" y="53" text-anchor="middle">select batch</text>
<rect class="bx" x="314" y="100" width="150" height="36" rx="5"/>
<text x="389" y="123" text-anchor="middle">pre-label</text>
<rect class="bxa" x="16" y="100" width="150" height="36" rx="5"/>
<text x="91" y="123" text-anchor="middle">human label</text>
<rect class="bx" x="16" y="170" width="150" height="36" rx="5"/>
<text x="91" y="193" text-anchor="middle">QA: kappa, gold</text>
<rect class="bxo" x="314" y="170" width="150" height="36" rx="5"/>
<text x="389" y="193" text-anchor="middle">dataset version</text>
<rect class="bxa" x="314" y="240" width="150" height="36" rx="5"/>
<text x="389" y="263" text-anchor="middle">train + eval</text>
<rect class="bxo" x="16" y="240" width="150" height="36" rx="5"/>
<text x="91" y="263" text-anchor="middle">deploy + monitor</text>
<path class="ln" d="M166,42 H312" marker-end="url(#r295da)"/>
<text class="s m" x="239" y="34" text-anchor="middle">what to label next</text>
<path class="ln" d="M389,66 V98" marker-end="url(#r295da)"/>
<text class="s m" x="381" y="86" text-anchor="end">pre-annotate</text>
<path class="ln" d="M314,112 H168" marker-end="url(#r295da)"/>
<text class="s m" x="241" y="104" text-anchor="middle">correct + adjudicate</text>
<path class="ln" d="M91,136 V168" marker-end="url(#r295da)"/>
<text class="s m" x="99" y="156">measure agreement</text>
<path class="ln" d="M166,182 H312" marker-end="url(#r295da)"/>
<text class="s m" x="239" y="174" text-anchor="middle">freeze a version</text>
<path class="ln" d="M389,206 V238" marker-end="url(#r295da)"/>
<text class="s m" x="381" y="226" text-anchor="end">retrain</text>
<path class="ln" d="M314,252 H168" marker-end="url(#r295da)"/>
<text class="s m" x="241" y="244" text-anchor="middle">ship behind gates</text>
<path class="ln" d="M16,258 H8 V48 H14" marker-end="url(#r295da)"/>
<text class="s m" x="16" y="290">errors become new data</text>
</svg>
<figcaption>Selection makes labeling cheaper, pre-labeling makes it faster, QA makes it trustworthy, versioning makes it repeatable.</figcaption>
</figure>

## 8. Deployment playbook

A checklist with exit criteria. Each step is reversible; the next one is not.

**0. Frame it.** Define the online metric, the guardrails and the baseline (heuristic or current model) before writing code. A product without ML is a valid first launch, and a simple heuristic is a valid baseline.

**1. Package.** Container with pinned dependencies, weights by content hash, config as code, a model registry entry. MLflow's registry gives versions, lineage to the run that produced the model, and aliases such as `@champion` / `@challenger` so deployment code points at an alias, not a path (Source: https://mlflow.org/docs/latest/ml/model-registry/).

**2. Offline gate.** Frozen eval set plus slices; latency, memory and throughput measured on the target hardware (Triton's model analyzer exists for this: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_analyzer.html); error analysis of the failures, not just the score.

**3. Shadow.** Mirror 1-5% of streams, diff the candidate against the champion, watch latency at double load. No user impact, so anything goes wrong silently - make the diff report part of the exit criteria.

**4. Canary.** 1-5% of traffic, automatic analysis, automatic rollback. Rollback triggers: error rate, p99 latency, GPU memory, dropped frames, crash loop. Kubernetes probes should keep a broken pod out of rotation: readiness for traffic, liveness for restarts, startup for slow model loads (Source: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/). A Deployment's RollingUpdate defaults are 25% max unavailable and 25% max surge (Source: https://kubernetes.io/docs/concepts/workloads/controllers/deployment/), which is far too coarse for a model canary - use an explicit canary controller or a separate canary Deployment instead.

**5. A/B.** Camera-level randomization, pre-registered primary metric, power analysis, at least a week, SRM check before reading the result.

**6. Ramp.** 5 -> 25 -> 50 -> 100% with a bake time and the old version warm at each step. Keep the rollback path one command and practice it.

**7. Operate.** Dashboards (golden signals plus model signals), alerts with runbooks, on-call ownership, and data capture for retraining.

**8. Close the loop.** Audit sample -> annotation queue -> retrain -> back to step 2. Staleness is a monitored condition, not a surprise (ML Test Score Monitor 4).

**9. Rollback drill.** Do it once per quarter. Target: under five minutes, and know whether you revert the model artifact, the config, or both.

The anti-patterns are worth listing because each one looks like progress:

- A "canary" with no automatic rollback is just a slow rollout.
- An A/B test randomized per frame, or stopped when it looks good.
- An offline win treated as an online proof.
- Monitoring CPU while the model silently sees black frames.
- An unbounded queue that hides backlog until OOM.
- Retraining without a fixed eval set, so nobody can tell whether the new model is better.
- An annotation pipeline without agreement metrics, so nobody can tell whether the labels are right.
- Preprocessing that differs by one line between training and serving.

## What to remember

- The model is a small part of the system; the system is what you operate.
- Sample before you infer: the sampler sets the ceiling for every downstream metric.
- Keep identity stable with a tracker; per-frame labels are not an identity.
- Gate every release: offline -> shadow -> canary -> A/B -> ramp, each with a rollback.
- Most ideas fail; only a randomized online test tells you which ones worked.
- Monitor inputs, service, model and business separately - causes below, symptoms above.
- Labels are the bottleneck, so make the loop fast, agreement-aware and versioned.
