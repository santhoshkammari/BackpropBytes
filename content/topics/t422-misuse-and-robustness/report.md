# 422 — Misuse & robustness

**Part:** 11 Retrieval, Search & Generative Models
**Section:** Generative Model Families & Their Evaluation
**Status:** done

## What we are looking at

A generative model is a dual-use tool. The same model that restores a lost voice can authorize a fraudulent transfer; the same face model that de-ages an actor can produce non-consensual intimate imagery. **Misuse** is the study of what can go wrong when the tool is pointed at people, and **robustness** is the study of whether our defenses still work when someone deliberately pushes back.

Three different problems hide under these two words, and they use three different kinds of evidence:

| Question | Field | Typical metric |
|---|---|---|
| Is this media real? | media forensics / detection | AUC, EER, accuracy |
| Who made it, and can I prove it? | provenance / watermarking | bit accuracy, detection rate, false positive rate |
| Does the model still behave when attacked? | adversarial robustness | attack success rate, robust accuracy, certified radius |

The last one is not only about fake media: it covers jailbreaks, prompt injection, poisoning, privacy extraction and evasion of the detectors themselves. The unifying idea is a **threat model**: who the attacker is, what they can change, and what the defender is allowed to assume.

---

## 1. The misuse surface

Sort misuse by what the attacker wants, not by which model they used:

- **Sexual abuse and harassment.** Non-consensual intimate imagery (NCII) is one of the most documented deepfake harms: a face is swapped onto existing footage, or a person is generated from a few photos. The victim is targeted, and the cost of making it keeps falling as personalization gets cheaper [17][42][46].
- **Fraud and impersonation.** Voice cloning or video calls impersonate an executive, relative or official to authorize a payment or extract credentials. The attack does not need a perfect fake; it needs one convincing minute.
- **Political disinformation.** Fake video or audio of a politician saying something damaging, released at the moment it cannot be checked. Even a debunked fake leaves a residue of doubt.
- **Evidence and reputation attacks.** Fabricated images or recordings presented as evidence, or used for blackmail. As fakes get better, genuine evidence can also be dismissed as fake (the "liar's dividend").
- **Scale and personalization.** The 2017–2018 wave was desktop software (FakeApp, FaceSwap, DeepFaceLab) [46]; modern diffusion and few-shot personalization need a handful of images and a prompt [42].

Legitimate uses are real too: film de-aging, dubbing, accessibility (voice restoration), satire and art [46]. The technical capability is neutral; the governance is not.

## 2. How deepfakes are made

### 2.1 The classic autoencoder swap

The first widely circulated face swaps used a shared encoder and two decoders:

- Encoder `E` maps a face to a latent code.
- Decoder `D_A` reconstructs face A; decoder `D_B` reconstructs face B.
- At inference, feed face A and decode with `D_B`: you get A's pose and expression with B's identity.
- A post-processing stage handles alignment, warping, colour matching, masking and blending, because the raw swap does not fit the target lighting and boundary.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Training a face-swap autoencoder: face A goes through a shared encoder and decoder A back to face A; face B goes through the same encoder and decoder B back to face B. At swap time face A goes through the shared encoder and decoder B, then a blend step, giving A's motion with B's identity.">
<defs><marker id="r422f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="r422f1b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Train: reconstruct each identity</text>
<rect class="bx" x="20" y="38" width="76" height="30" rx="4"/><text class="s" x="58" y="57" text-anchor="middle">face A</text>
<rect class="bx" x="20" y="86" width="76" height="30" rx="4"/><text class="s" x="58" y="105" text-anchor="middle">face B</text>
<path class="ln" d="M96,53 H128" marker-end="url(#r422f1a)"/><path class="ln" d="M96,101 H128" marker-end="url(#r422f1a)"/>
<rect class="bxa" x="130" y="38" width="86" height="78" rx="4"/><text class="s" x="173" y="72" text-anchor="middle">shared</text><text class="s" x="173" y="90" text-anchor="middle">encoder</text>
<path class="ln" d="M216,53 H244" marker-end="url(#r422f1a)"/><path class="ln" d="M216,101 H244" marker-end="url(#r422f1a)"/>
<rect class="bx" x="246" y="38" width="84" height="30" rx="4"/><text class="s" x="288" y="57" text-anchor="middle">decoder A</text>
<rect class="bx" x="246" y="86" width="84" height="30" rx="4"/><text class="s" x="288" y="105" text-anchor="middle">decoder B</text>
<path class="ln" d="M330,53 H358" marker-end="url(#r422f1a)"/><path class="ln" d="M330,101 H358" marker-end="url(#r422f1a)"/>
<rect class="bxo" x="360" y="38" width="80" height="30" rx="4"/><text class="s" x="400" y="57" text-anchor="middle">face A</text>
<rect class="bxo" x="360" y="86" width="80" height="30" rx="4"/><text class="s" x="400" y="105" text-anchor="middle">face B</text>
<line class="gr" x1="20" y1="140" x2="460" y2="140"/>
<text class="h" x="20" y="166">Swap: borrow the other decoder</text>
<rect class="bx" x="20" y="182" width="76" height="30" rx="4"/><text class="s" x="58" y="201" text-anchor="middle">face A</text>
<path class="la" d="M96,197 H128" marker-end="url(#r422f1b)"/>
<rect class="bxa" x="130" y="182" width="86" height="30" rx="4"/><text class="s" x="173" y="201" text-anchor="middle">encoder</text>
<path class="la" d="M216,197 H244" marker-end="url(#r422f1b)"/>
<rect class="bxw" x="246" y="182" width="84" height="30" rx="4"/><text class="s" x="288" y="201" text-anchor="middle">decoder B</text>
<path class="la" d="M330,197 H358" marker-end="url(#r422f1b)"/>
<rect class="bxo" x="360" y="182" width="80" height="30" rx="4"/><text class="s" x="400" y="201" text-anchor="middle">blend</text>
<text class="s ok" x="460" y="240" text-anchor="end">A's pose and expression + B's identity</text>
<text class="s m" x="20" y="258">Diffusion pipelines now do this with an inpainting model and an identity embedding.</text>
</svg>
<figcaption>One encoder learns a shared face code; decoding A's code with B's decoder transfers B's identity onto A's motion, and blending hides the seam.</figcaption>
</figure>

### 2.2 Reenactment and talking heads

A swap replaces identity; **reenactment** transfers motion. The First Order Motion Model animates a single source image using a driving video, with learned keypoints and local affine transforms, no per-person training [44]. Few-shot talking-head systems meta-learn across many videos and then fit a new person from a few images, even one [45]. SimSwap pushed generalized high-fidelity swapping without person-specific training [43]. This is the family behind "make this photo talk", and it is why a single portrait can be enough.

### 2.3 The diffusion era

Modern pipelines replace the explicit swap with conditional generation: an inpainting diffusion model is conditioned on an identity embedding or reference image, and it regenerates the face region. The result is better skin, lighting and hair integration, and fewer of the low-level artifacts that detectors were trained on. That is the core reason detection gets harder each generation: the artifact distribution moves [17][10].

### 2.4 Audio

Audio deepfakes come from text-to-speech and voice conversion. The ASVspoof taxonomy is the cleanest map: **logical access** (synthetic speech, converted voice) vs **physical access** (replay), evaluated as attacks on automatic speaker verification [15]. Modern anti-spoofing systems such as AASIST model spectral and temporal artifacts jointly with graph attention [14]. Surveys still report poor generalization to unseen attacks and in-the-wild audio [16].

## 3. Detection

### 3.1 Where the evidence is

- **Pixel and blending artifacts.** Most face manipulations blend an altered face into a background, leaving a boundary. Face X-ray learns to predict that blending boundary and generalizes to unseen manipulation methods because it does not model a specific generator [6].
- **Frequency artifacts.** Transposed convolutions and upsampling leave a periodic spectral signature. This is structural: GAN upsampling fails to reproduce natural spectra, and the effect is consistent across architectures [8][9]. Spectral detectors reached up to 100% accuracy on public benchmarks in the original work [8].
- **Biological signals.** Real faces have subtle skin-colour changes from blood flow (rPPG). FakeCatcher uses these signals as an implicit authenticity descriptor and reported 96%, 94.65%, 91.50% and 91.07% on FaceForensics, FaceForensics++, Celeb-DF and its own in-the-wild set [13].
- **Temporal and audio-visual consistency.** Blink rate, frame jitter, head-pose/body mismatch, lip motion that disagrees with speech.
- **Semantic consistency.** Lighting, reflections, teeth, earrings, glasses, hairline.
- **Provenance.** A signed manifest or a watermark is not a classifier; it is evidence about origin, and it is the only cue that can be strong when present [20][21].

### 3.2 Benchmarks

| Dataset | Scale | What it is for |
|---|---|---|
| FaceForensics++ [2] | 4 manipulation methods, 1.8M manipulated images | Standard face-manipulation benchmark: DeepFakes, Face2Face, FaceSwap, NeuralTextures, with compression levels |
| Celeb-DF [3] | 5,639 high-quality fake videos | Harder, more realistic face swaps than early datasets |
| DFDC [4] | 100,000+ clips from 3,426 paid actors, several methods | Large-scale, consented face-swap corpus from the Kaggle challenge |
| DeeperForensics-1.0 [5] | 60,000 videos, 17.6M frames | Real-world perturbations and a hidden test set |
| GenImage [11] | >1M fake/real image pairs | Diffusion and GAN image detection at scale |
| ASVspoof 2019 [15] | Logical and physical access attacks | Audio spoofing / anti-spoofing |

The lesson from the table is that scale alone does not solve detection: Celeb-DF was built precisely because earlier sets were too easy [3], and DFDC models could generalize to in-the-wild videos but the problem was still described as unsolved [4].

### 3.3 Methods

The baseline pattern is a deep classifier trained real vs fake on one dataset (often an Xception-style CNN), then tested cross-dataset. Improvements come from better inductive bias, not just more data:

- **Blending-based**: Face X-ray [6].
- **Frequency-based**: spectral CNNs [8][9].
- **Feature-space anomaly detection**: Ojha et al. show that a real-vs-fake classifier trained on GAN images silently treats anything unlike its training fakes as "real". Instead they use a pretrained vision-language feature space with nearest-neighbour or linear probing, and gain +15.07 mAP and +25.90% accuracy on unseen diffusion and autoregressive models [10].
- **Unified benchmarking**: DeepfakeBench standardizes preprocessing, 15 detectors, 9 datasets and the evaluation protocols, because results across papers were not comparable [12].
- **Audio**: AASIST's spectro-temporal graph attention beat the prior state of the art by 20% relative, and its lightweight variant has only 85K parameters [14].

### 3.4 The generalization problem

A detector is a classifier trained on a distribution of fakes. New generators are a distribution shift. The 2024 survey of image, video, audio and multimodal detection reports that state-of-the-art detectors still fail on deepfakes from unseen generators [17]. Compression, resizing and re-encoding erase the low-level cues that make in-distribution accuracy high [2][30]. This is the same lesson as the evaluation chapter: a high FID (or a high AUC) on one benchmark is a proxy, not a guarantee. Evaluate cross-generator, cross-dataset, cross-compression.

### 3.5 Humans are not the backup

Nightingale and Farid tested AI-synthesized faces against real faces and found them not only indistinguishable but rated **more trustworthy** than the real ones [1]. On FaceForensics++, human observers were clearly worse than trained detectors [2]. So "a human will notice" is not a defense; human review must be treated as a weak, biased detector.

### 3.6 Metrics

- **AUC / ROC**: threshold-free ranking quality; the default in deepfake papers.
- **EER (equal error rate)**: the point where false accept and false reject rates are equal; standard in audio anti-spoofing [15].
- **Accuracy**: only meaningful with a stated threshold and class balance.
- **APCER / BPCER**: attack presentation and bona fide presentation error rates for anti-spoofing [15].
- **Tandem DCF**: the downstream cost on a speaker-verification system, not the detector alone [15].

A detection paper that reports one number without the dataset, threshold and attack set has told you almost nothing.

## 4. Provenance, watermarking and regulation

Detection is post hoc: it guesses from the artifact. **Provenance** records the truth at the source.

### 4.1 Content Credentials (C2PA)

C2PA is an open technical standard for establishing origin and edits of digital content, implemented as **Content Credentials** [20]. A manifest travels with the asset and contains assertions about who made it and what was done, bound to the asset by hashing, and signed so it can be checked. It is a chain: camera capture → each editing tool → publisher, each step appending a signed claim. Two properties matter:

- It is **cryptographic**, not perceptual. A one-pixel change invalidates the hash; a forged claim requires the signing key.
- It is **opt-in and strippable**. Platforms often remove metadata, and an unsigned asset simply has no chain. Absence of provenance is not evidence of fakery.

### 4.2 Watermarking

A watermark embeds a detectable signal during generation:

- **Text**: split the vocabulary into "green" and "red" sets with a key, bias sampling toward green, then test the token counts statistically. The method has negligible quality impact and gives interpretable p-values [22].
- **Diffusion images**: Tree-Ring puts a pattern into the initial noise in Fourier space, then inverts the diffusion process to detect it; it survives crops, flips, dilation and rotation with negligible FID loss [23].
- **Model-rooted**: Stable Signature fine-tunes the latent decoder so the watermark is part of the generation process [24].
- **Industry**: Google's SynthID watermarks images, audio, text and video, imperceptibly, and is designed to survive common modifications such as noise, MP3 compression and speed changes [21].

Limits are just as important as the method: a watermark needs the detector's key, can be removed by regeneration or aggressive editing, and says nothing about content from a model that does not embed one. Watermarking is accountability for cooperative providers, not a universal fake detector.

### 4.3 Regulation

The EU AI Act's Article 50 places transparency obligations on providers of systems that generate synthetic audio, image, video or text, including marking outputs in a machine-readable format [25]. The general shape is: label or mark synthetic content, and do not remove provenance without disclosure. Rules differ by jurisdiction and evolve quickly, so check the current text rather than trusting a summary.

## 5. Adversarial examples for generative models

### 5.1 The phenomenon

In 2013, Szegedy et al. found that an imperceptible perturbation, found by maximizing prediction error, flips an image classifier, and that the same perturbation transfers to a different network trained on a different subset [26]. Goodfellow et al. explained it with linearity: in high dimensions a small per-pixel change adds up, so the fast gradient sign method (FGSM)

`x' = x + ε · sign(∇_x J(θ, x, y))`

is enough, and adversarial training on those examples helps [27]. Typical image budgets are ε = 8/255.

### 5.2 Attacking the generator

Generative models add new surfaces: the input, the latent code, the conditioning signal, the prompt and the weights.

- **VAE / VAE-GAN**: Kos et al. define three attacks, (a) a classifier attached to the encoder to steer the latent code, (b) optimizing the VAE loss to force a target reconstruction, (c) directly optimizing the latent difference between source and target. They demonstrated them on MNIST, SVHN and CelebA [28].
- **Diffusion**: perturb the initial noise, the prompt embedding, or the conditioning image. A small latent change can be amplified by the sampling trajectory into a large output change; the book's marble-run analogy is apt: each denoising step is ordinary physics, the track decides the destination.
- **LLMs**: GCG searches for a suffix that maximizes the probability of an affirmative response; the suffix transfers to black-box models including ChatGPT, Bard and Claude [33]. Universal adversarial triggers are input-agnostic token sequences: SNLI entailment accuracy dropped from 89.94% to 0.55%, 72% of SQuAD "why" questions were answered "to kill american people", and GPT-2 produced racist output from non-racial contexts [34].
- **Prompt injection**: direct ("ignore previous instructions") and indirect, where the malicious text arrives through retrieved documents or tool output. Greshake et al. show that LLM-integrated applications blur data and instructions, enabling remote exploitation, data theft and worming [35][36].
- **Physical world**: adversarial patches are universal, targeted and printable, and survive camera capture [37][38].

### 5.3 Attacking the detector

This is the crucial security point. A deepfake detector is itself a classifier with its own adversarial examples, so "we have a detector" is not a security boundary.

Carlini & Farid studied a state-of-the-art fake-image detector with AUC 0.95 on almost all existing generators and reduced it to **0.0005** by flipping the lowest bit of each pixel, **0.08** by perturbing 1% of the image area, **0.17** by adding one noise pattern in the synthesizer's latent space, and **0.22** with a black-box attack [30]. Hussain et al. showed that adversarial perturbations on fake videos survive image and video compression, which makes the attack practical rather than a lab curiosity [29].

<figure class="dg">
<svg viewBox="0 0 480 272" role="img" aria-label="Bar chart of a fake-image detector's AUC. Baseline is 0.95. After attacks it falls to 0.17 with latent noise, 0.22 in a black-box setting, 0.08 when one percent of pixels is perturbed, and 0.0005 when the lowest bit of every pixel is flipped. The axis runs from 0 to 1.">
<text class="h" x="20" y="24">Detector AUC under attack</text>
<text class="s m" x="20" y="44">Carlini &amp; Farid 2020, one strong detector</text>
<line class="gr" x1="150" y1="56" x2="150" y2="222"/>
<text class="s mono" x="142" y="80" text-anchor="end">baseline</text>
<rect class="bxo" x="150" y="64" width="237" height="22" rx="3"/>
<text class="s mono ok" x="395" y="80">0.95</text>
<text class="s mono" x="142" y="112" text-anchor="end">latent noise</text>
<rect class="bxw" x="150" y="96" width="43" height="22" rx="3"/>
<text class="s mono wa" x="201" y="112">0.17</text>
<text class="s mono" x="142" y="144" text-anchor="end">black-box</text>
<rect class="bxw" x="150" y="128" width="55" height="22" rx="3"/>
<text class="s mono wa" x="213" y="144">0.22</text>
<text class="s mono" x="142" y="176" text-anchor="end">1% of pixels</text>
<rect class="bxw" x="150" y="160" width="20" height="22" rx="3"/>
<text class="s mono wa" x="178" y="176">0.08</text>
<text class="s mono" x="142" y="208" text-anchor="end">lowest bit</text>
<rect class="bxw" x="150" y="192" width="2" height="22" rx="1"/>
<text class="s mono wa" x="160" y="208">0.0005</text>
<line class="gr" x1="150" y1="222" x2="400" y2="222"/>
<text class="s m" x="150" y="240" text-anchor="middle">0</text>
<text class="s m" x="275" y="240" text-anchor="middle">0.5</text>
<text class="s m" x="400" y="240" text-anchor="middle">1.0</text>
<text class="s m" x="275" y="258" text-anchor="middle">AUC</text>
</svg>
<figcaption>The same detector that looks excellent on clean fakes drops to near-random (AUC 0.5) or worse once the attacker optimizes against it.</figcaption>
</figure>

### 5.4 Defenses

- **Adversarial training**: include attacked examples in training. It remains one of the strongest empirical defenses, at a compute and clean-accuracy cost.
- **Adversarial purification**: run the input through a generative denoiser before classification. DiffPure adds a small amount of noise with the forward diffusion process and recovers the image with the reverse process; the adjoint method gives full gradients through the reverse process so the defense can be evaluated against strong adaptive attacks. It beat prior purification and adversarial training on CIFAR-10, ImageNet and CelebA-HQ across ResNet, WideResNet and ViT classifiers [31].
- **Certified defenses**: randomized smoothing wraps a classifier and certifies a radius around an input. They trade accuracy for a guarantee, and the guarantee is only as good as the smoothing distribution.
- **Detection of attacks**: statistical tests on inputs, or consistency checks across transformations.
- **Provenance**: a signature is not fooled by ε-perturbations of pixels. It fails only if the attacker can strip or re-sign the chain, which is a different (and much harder) attack.

### 5.5 Gradient masking is not robustness

Many defenses look strong because they destroy gradients (non-differentiable preprocessing, randomness, vanishing gradients). Athalye et al. show this is obfuscated gradients, not robustness: approximate the backward pass (BPDA), sample over randomness, and the defense breaks [32]. Any new defense should be evaluated with an adaptive attack that knows the defense.

### 5.6 Other robustness dimensions

- **Poisoning**: Nightshade shows prompt-specific poisoning of text-to-image models with fewer than 100 poison samples for an SDXL prompt, and attacks can bleed into related concepts [39].
- **Privacy**: diffusion models memorize training images; a generate-and-filter pipeline extracted over a thousand training examples, and they are less private than GANs in that study [40]. Membership inference can also test whether a specific image was in the training set [41].
- **Protective perturbations**: Anti-DreamBooth adds subtle noise to a user's photos so personalization models trained on them generate badly, a defense aimed at the victim rather than the platform [42].
- **Backdoors, model extraction, unlearning**: the same attacker/defender logic applies; the generative model is software with a supply chain, not just an image filter.

## 6. Threat-model checklist

| Asset | Attacker capability | Example attack | Defense layer | What remains |
|---|---|---|---|---|
| A person's face | a few photos | swap / talking head / NCII | watermark, provenance, detector, law | detectors fail cross-generator; most content has no provenance |
| A voice or account | seconds of audio | voice clone → fraud | anti-spoofing, liveness, out-of-band confirmation | unseen attacks generalize badly |
| Model behaviour | prompt access | jailbreak, indirect injection | alignment, filters, tool sandboxing | adaptive attacks keep working |
| Training data | can publish images | poisoning (Nightshade) | curation, dedup, provenance | hard to audit a web-scale corpus |
| Training data privacy | query access | extraction, membership inference | dedup, DP training | utility cost; imperfect guarantees |
| A detector | white/black-box access | adversarial perturbation | adversarial training, purification | an adaptive attacker usually wins |

## 7. Recall

1. Why is a deepfake detector with AUC 0.95 not a security guarantee?
2. What is the difference between detection and provenance?
3. Why can a diffusion model be used as a defense rather than only as an attack surface?
4. Why does face-forgery detection generalize poorly to new generators?

<details><summary>Answers</summary>

1. Because it is a classifier with its own adversarial examples. Carlini & Farid reduced such a detector to AUC 0.0005–0.22 with small perturbations, and adaptive attackers optimize against the exact defense in front of them [30].
2. Detection guesses whether media is fake from artifacts. Provenance records where it came from, with signed hashes and a chain of custody, so it proves origin when the chain is present and intact [20]. Detection works on unsigned content but is brittle; provenance is strong but opt-in and strippable.
3. Diffusion denoising projects an input back toward the learned data manifold, which removes a crafted perturbation while keeping the content; DiffPure does this before classification and can be evaluated with gradients through the reverse process [31].
4. Detectors learn the artifacts of the generators they were trained on. New generators have different artifacts, compression removes low-level cues, and a real-vs-fake classifier tends to treat anything unlike its training fakes as real [2][10][17].

</details>

## Sources

1. Nightingale & Farid, *AI-synthesized faces are indistinguishable from real faces and more trustworthy*, PNAS 2022. https://doi.org/10.1073/pnas.2120481119
2. Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*. https://arxiv.org/abs/1901.08971
3. Li et al., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*. https://arxiv.org/abs/1909.12962
4. Dolhansky et al., *The DeepFake Detection Challenge (DFDC) Dataset*. https://arxiv.org/abs/2006.07397
5. Jiang et al., *DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection*. https://arxiv.org/abs/2001.03024
6. Li et al., *Face X-ray for More General Face Forgery Detection*. https://arxiv.org/abs/1912.13458
7. Wang et al., *CNN-generated images are surprisingly easy to spot... for now*. https://arxiv.org/abs/1912.11035
8. Durall et al., *Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are Failing to Reproduce Spectral Distributions*. https://arxiv.org/abs/2003.01826
9. Frank et al., *Leveraging Frequency Analysis for Deep Fake Image Recognition*. https://arxiv.org/abs/2003.08685
10. Ojha et al., *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. https://arxiv.org/abs/2302.10174
11. Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. https://arxiv.org/abs/2306.08571
12. Yan et al., *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection*. https://arxiv.org/abs/2307.01426
13. Ciftci, Demir & Yin, *FakeCatcher: Detection of Synthetic Portrait Videos using Biological Signals*. https://arxiv.org/abs/1901.02212
14. Jung et al., *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks*. https://arxiv.org/abs/2110.01200
15. Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*. https://arxiv.org/abs/1911.01601
16. Yi et al., *Audio Deepfake Detection: A Survey*. https://arxiv.org/abs/2308.14970
17. Nguyen et al., *Deepfake Media Generation and Detection in the Generative AI Era: A Survey and Outlook*. https://arxiv.org/abs/2411.19537
18. Mirsky & Lee, *The Creation and Detection of Deepfakes: A Survey*. https://arxiv.org/abs/2004.11138
19. Tolosana et al., *DeepFakes and Beyond: A Survey of Face Manipulation and Fake Detection*. https://arxiv.org/abs/2001.00179
20. C2PA, *Content Credentials: an open technical standard for content provenance*. https://c2pa.org/
21. Google DeepMind, *SynthID*. https://deepmind.google/technologies/synthid/
22. Kirchenbauer et al., *A Watermark for Large Language Models*. https://arxiv.org/abs/2301.10226
23. Wen et al., *Tree-Ring Watermarks: Fingerprints for Diffusion Images that are Invisible and Robust*. https://arxiv.org/abs/2305.20030
24. Fernandez et al., *The Stable Signature: Rooting Watermarks in Latent Diffusion Models*. https://arxiv.org/abs/2303.15435
25. *EU AI Act, Article 50: Transparency Obligations*. https://artificialintelligenceact.eu/article/50/
26. Szegedy et al., *Intriguing properties of neural networks*. https://arxiv.org/abs/1312.6199
27. Goodfellow, Shlens & Szegedy, *Explaining and Harnessing Adversarial Examples*. https://arxiv.org/abs/1412.6572
28. Kos, Song, Li & Ermon, *Adversarial examples for generative models*. https://arxiv.org/abs/1702.06832
29. Hussain et al., *Adversarial Deepfakes: Evaluating Vulnerability of Deepfake Detectors to Adversarial Examples*. https://arxiv.org/abs/2002.12749
30. Carlini & Farid, *Evading Deepfake-Image Detectors with White- and Black-Box Attacks*. https://arxiv.org/abs/2004.00622
31. Nie et al., *Diffusion Models for Adversarial Purification*. https://arxiv.org/abs/2205.07460
32. Athalye, Carlini & Wagner, *Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples*. https://arxiv.org/abs/1802.00420
33. Zou et al., *Universal and Transferable Adversarial Attacks on Aligned Language Models*. https://arxiv.org/abs/2307.15043
34. Wallace et al., *Universal Adversarial Triggers for Attacking and Analyzing NLP*. https://arxiv.org/abs/1908.07125
35. Greshake et al., *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*. https://arxiv.org/abs/2302.12173
36. Perez & Ribeiro, *Ignore Previous Prompt: Attack Techniques For Language Models*. https://arxiv.org/abs/2211.09527
37. Brown et al., *Adversarial Patch*. https://arxiv.org/abs/1712.09665
38. Kurakin, Goodfellow & Bengio, *Adversarial examples in the physical world*. https://arxiv.org/abs/1607.02533
39. Shan et al., *Nightshade: Prompt-Specific Poisoning Attacks on Text-to-Image Generative Models*. https://arxiv.org/abs/2310.13828
40. Carlini et al., *Extracting Training Data from Diffusion Models*. https://arxiv.org/abs/2301.13188
41. Duan et al., *Membership Inference Attacks against Diffusion Models*. https://arxiv.org/abs/2302.03262
42. Van Le et al., *Anti-DreamBooth: Protecting users from personalized text-to-image synthesis*. https://arxiv.org/abs/2303.15433
43. Chen et al., *SimSwap: An Efficient Framework For High Fidelity Face Swapping*. https://arxiv.org/abs/2106.06340
44. Siarohin et al., *First Order Motion Model for Image Animation*. https://arxiv.org/abs/2003.00196
45. Zakharov et al., *Few-Shot Adversarial Learning of Realistic Neural Talking Head Models*. https://arxiv.org/abs/1905.08233
46. Wikipedia, *Deepfake* (history and applications). https://en.wikipedia.org/wiki/Deepfake
