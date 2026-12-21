# Self-supervised & representation learning

## Idea

A model never sees the world. It sees numbers, and those numbers are a **representation** chosen by someone or learned by something. Representation learning is the project of learning the map from raw data to features that make the rest of the job easy. **Self-supervised learning** (SSL) is the modern engine for it: it manufactures a supervised-looking target out of the data itself, so terabytes of unlabeled text, images, audio and video become training signal.

The one-line version: *don't engineer the features, engineer the objective that makes good features the easiest thing to learn.*

This note follows the curriculum's arc: why representations matter, what "good" means (including compactness and disentanglement), where hand-crafted features came from and where they stop, how autoencoders and bottlenecks work, and how the self-supervised families (generative, masked, contrastive, non-contrastive, with distillation as a cross-cutting trick) actually differ.

## 1. Why representation learning

### The feature-engineering era

Classical ML is a two-stage machine: a human-designed feature map `φ(x)`, then a shallow model (linear regression, SVM, tree, k-means). The model is only as good as `φ`. Decades of computer vision went into SIFT, HOG, Haar wavelets and color histograms; speech went into MFCCs; NLP went into n-grams and TF-IDF. These features encode real domain knowledge, and they still win in small-data, tabular, signal-processing and interpretability-critical settings.

But they have a structural ceiling. A human has to guess which invariances and interactions matter, and each new domain needs a new feature factory. Worse, a linear model on raw pixels cannot express the target function, while a local kernel on raw pixels needs exponentially many examples to cover the space.

### The curse of dimensionality is the real argument

Smoothness alone gives local generalization: if `x ≈ y` then `f(x) ≈ f(y)`. In `d` raw dimensions the number of regions needed to approximate a function grows exponentially with the number of relevant interacting factors. That is the curse of dimensionality. A good representation is a change of coordinates that makes the target simple: fewer interacting factors, smoother dependence, ideally linear.

This is the argument in [Bengio, Courville & Vincent's representation-learning review](https://arxiv.org/abs/1206.5538): the point of depth and of learned features is not "more parameters" but *re-use* and *abstraction*. A distributed code with `k` active units out of `N` can distinguish up to `2^k` input regions with only `O(N)` parameters, whereas one-hot codes (clusters, nearest neighbours, decision-tree leaves) need about one parameter per region. That counting argument is the mathematical reason a neural code is more sample-efficient than a lookup table.

### The manifold hypothesis

Real data concentrates near a low-dimensional surface inside a high-dimensional space: images of faces vary in pose, lighting, identity, not in all `10^6` pixel directions equally. If that is true, the useful coordinates are the manifold coordinates, and representation learning is manifold learning with a parametric, scalable map. PCA finds a linear subspace; autoencoders and modern SSL find nonlinear charts.

### Depth, abstraction and transfer

Stacking lets features be defined in terms of other features: edges, then motifs, then parts, then objects. This is [the hierarchy prior](https://arxiv.org/abs/1206.5538) and it is why depth gives exponentially more expressive circuits per parameter than width for some function families.

The economic argument is transfer. A representation learned on one large unlabeled corpus can be reused for many tasks: one backbone, many heads. That is the definition of a foundation model, and it is why pretraining moved from a niche unsupervised trick to the centre of the field.

### The empirical record

- [Hinton & Salakhutdinov (Science 2006)](https://doi.org/10.1126/science.1127647) trained deep autoencoders layer by layer and showed that a small bottleneck code can reconstruct digits better than PCA, and that the learned code helps classification. This was the proof of concept that a learned nonlinear code is a *better* representation than the classical linear one.
- AlexNet (Krizhevsky, Sutskever & Hinton, NeurIPS 2012) cut ImageNet top-5 error from roughly 26% (best classical pipelines) to 15.3% with learned convolutional features. The features, not the classifier, were the breakthrough.
- [word2vec](https://arxiv.org/abs/1301.3781) (Mikolov et al. 2013) showed that a simple predictive objective on raw text yields vectors where semantic similarity is geometric: `king − man + woman ≈ queen`.
- BERT, GPT, CLIP, DINO and their descendants turned this into the default: pretrain on unlabeled data, adapt with a small head.

## 2. What makes a representation useful

"There is no single best representation" is the honest answer, but there are useful criteria. The review lists a set of *priors* a representation can express: smoothness, multiple explanatory factors, a hierarchical organization, semi-supervised sharing of factors, shared factors across tasks, manifold structure, natural clustering, temporal and spatial coherence, sparsity, and simple dependencies between factors.

Translating those priors into properties you can measure:

- **Sufficiency (informativeness).** `Z` keeps what is needed about the target `Y`: high `I(Z;Y)`. A representation that throws away the answer is useless no matter how pretty.
- **Minimality (compactness).** `Z` does not keep what is not needed about the input: low `I(X;Z)`, low entropy, low effective dimension. This is the compression side.
- **Invariance.** `Z` is unchanged by nuisance transformations (translation, lighting, speaker, style). Invariance is a *directed* form of minimality: discard exactly the directions the task does not care about.
- **Smoothness / stability.** Small input changes produce small code changes: a bounded Lipschitz constant. This is what makes interpolation and downstream optimization behave.
- **Linearity of factors.** In a good high-level code, the factors relate through simple, often linear, dependencies; that is why a linear probe is a meaningful test.
- **Sparsity / distributedness.** Each input activates few units, each unit participates in many concepts. This buys the exponential region count above.
- **Disentanglement.** Coordinates line up with independent generative factors. Stronger than sparsity: it is about *which* coordinate, not just how many.
- **Identifiability.** The representation is recoverable up to a symmetry (permutation, scaling, rotation within a factor subspace). Without identifiability, "the model learned the factors" is a story, not a claim.
- **Hierarchy.** Abstract factors built from concrete ones.

Two of these are in the curriculum by name, so they get their own sections: **compactness** (§3) and **disentanglement** (§4).

### How to measure a representation

No single number. The standard battery:

1. **Reconstruction / likelihood** for autoencoders and generative models: how much information survived.
2. **Linear probe**: freeze the encoder, fit logistic regression on top. Measures linear separability; sensitive to regularization and preprocessing.
3. **k-NN / few-shot**: measures metric quality, less sensitive to probe capacity.
4. **Fine-tune**: measures adaptability, but confounds representation with optimization.
5. **Transfer**: run the same frozen features on several downstream datasets.
6. **Intrinsic diagnostics**: effective rank, participation ratio, feature variance, alignment and uniformity, dead units, mutual-information estimates.
7. **Disentanglement metrics** when ground-truth factors exist: MIG, DCI, SAP, FactorVAE score.

The important habit: a representation is good *for something*. Report the protocol, the probe, the augmentation and the dataset. A "better representation" claim with one probe on one dataset is not a claim yet.

## 3. Compactness

Compactness is the compression half of representation quality: the code should be short, low-entropy, low-dimensional or sparse, rather than a verbatim copy of the input. There are two related senses, and mixing them causes confusion.

**(a) Description length / dimensionality.** `Z` is compact if it can be described in few bits, has low entropy, or lives in few effective dimensions. Formal tools:

- **Minimum Description Length** (Rissanen 1978): the best model is the one that gives the shortest total code for the data plus the model. Representation learning is model selection where the "model" is a feature map.
- **Rate-distortion** (Shannon 1959): minimize the rate `I(X;Z)` subject to a distortion constraint `E[d(X, X̂)] ≤ D`. Compression is only meaningful relative to a distortion measure.
- **Information bottleneck** ([Tishby, Pereira & Bialek 1999](https://arxiv.org/abs/physics/0004057); [Tishby & Zaslavsky 2015](https://arxiv.org/abs/1503.02406)): for the Markov chain `Y → X → Z`, minimize `I(X;Z) − β I(Z;Y)`. This is rate-distortion with a *semantic* distortion: the thing you must not lose is the information about `Y`, not pixel fidelity.

**(b) Sparse support.** `Z` is compact if only a few coordinates are active for any input, even when the ambient dimension is large. This is the sparse-coding sense ([Olshausen & Field 1996](https://doi.org/10.1038/381607a0)), and it is why an overcomplete code can still be "compact": the *effective* number of degrees of freedom per example is small. An `L1` penalty, a KL penalty toward a low activation rate, or a top-k activation constraint all implement it.

### Why compactness helps

- Fewer degrees of freedom means less overfitting and better sample complexity downstream.
- A narrow bottleneck makes memorization impossible, so the only way to lower reconstruction error is to capture structure.
- Short codes are cheaper to store, search and transfer.
- Compression forces abstraction: nuisance variation is expensive to keep, so it gets dropped first.

### Why too much compactness hurts

The extreme compact code is a constant: `z = c` for every input. It has zero rate, zero entropy and zero information. It is also useless. The rate-distortion curve has a knee, not a maximum. Move left and you save bits but lose predictive information; move right and you keep everything but learn nothing general. `β` in a β-VAE is exactly a knob on this trade-off, and collapse is exactly what happens at the far left.

This is the single most important compactness fact: **compactness is only good subject to sufficiency.** A representation that is minimal but not sufficient is a failed representation. The IB objective makes the trade-off explicit; the autoencoder makes it architectural.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A rate-distortion curve. As the rate, the information kept about the input, grows, the information kept about the target rises quickly, reaches a knee, then flattens. Left of the knee the code is too small and loses the target. Right of it extra rate only memorizes the input. The useful budget is the knee.">
<line class="ln" x1="60" y1="230" x2="450" y2="230"/>
<line class="ln" x1="60" y1="230" x2="60" y2="40"/>
<text class="s m" x="450" y="250" text-anchor="end">rate  I(X;Z)</text>
<text class="s m" x="46" y="40" text-anchor="end">info</text>
<text class="s m" x="80" y="46" text-anchor="middle">I(Z;Y)</text>
<path class="la" d="M60,230 C110,170 150,120 200,100 C260,80 340,76 430,74"/>
<line class="ln dash" x1="60" y1="230" x2="430" y2="60"/>
<text class="s m" x="356" y="50" text-anchor="middle">reconstruction</text>
<circle class="fa" cx="200" cy="100" r="4"/>
<line class="gr dash" x1="200" y1="230" x2="200" y2="104"/>
<text class="s ac" x="200" y="248" text-anchor="middle">knee</text>
<text class="s wa" x="105" y="150" text-anchor="middle">too small:</text>
<text class="s wa" x="105" y="166" text-anchor="middle">collapse</text>
<text class="s ok" x="272" y="122" text-anchor="middle">useful budget</text>
<text class="s m" x="382" y="100" text-anchor="middle">extra rate:</text>
<text class="s m" x="382" y="116" text-anchor="middle">memorize x</text>
<text class="s" x="60" y="272">compact means move left · useful means stay on the curve</text>
</svg>
<figcaption>The knee is the compactness sweet spot: left of it information about the target is lost, right of it only the input is memorized.</figcaption>
</figure>

### Compactness in practice

- Watch **effective rank** (the entropy of the normalized singular values) rather than nominal width. A 512-unit layer can have effective rank 12. [RankMe](https://arxiv.org/abs/2210.02885) shows that the effective rank of a self-supervised embedding correlates well with downstream performance, which makes it a useful early-warning signal when no labels exist.
- Watch **dead units**: a unit that never fires is compactness without information.
- Watch **reconstruction vs probe**: if reconstruction improves while probe accuracy falls, you are moving right along the curve into memorization; if both fall, you moved left past the knee.

## 4. Disentanglement

Disentanglement is compactness with a coordinate system: the representation should use *separate* coordinates for *separate* generative factors, so that changing one factor changes one coordinate (or one independent subspace) and leaves the others alone. It is the difference between "compressed" and "compressed in the right basis."

[Bengio et al.](https://arxiv.org/abs/1206.5538) frame it as separating the explanatory factors of variation. The review is careful about the distinction from invariance: invariant features deliberately lose information, whereas disentangled features should preserve as much as practical while organizing it. [Higgins et al. 2018](https://arxiv.org/abs/1812.02230) give a group-theoretic definition: the latent space decomposes into subspaces, and each generative factor's transformation acts only on its own subspace.

<figure class="dg">
<svg viewBox="0 0 480 268" role="img" aria-label="Two latent spaces. Left, entangled: the axes are rotated, so changing factor 1 moves both z1 and z2. Right, disentangled: factor 1 moves only z1 and factor 2 only z2, so each coordinate carries one factor.">
<defs><marker id="t170r4a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ahw" d="M0,0L10,5L0,10z"/></marker><marker id="t170r4b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aho" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">entangled</text>
<line class="ln" x1="30" y1="196" x2="220" y2="196"/>
<line class="ln" x1="30" y1="196" x2="30" y2="48"/>
<text class="s m" x="220" y="214" text-anchor="end">z1</text>
<text class="s m" x="18" y="52" text-anchor="end">z2</text>
<circle class="fm" cx="70" cy="160" r="3"/>
<circle class="fm" cx="90" cy="140" r="3"/>
<circle class="fm" cx="110" cy="120" r="3"/>
<circle class="fm" cx="130" cy="100" r="3"/>
<circle class="fm" cx="80" cy="150" r="3"/>
<circle class="fm" cx="100" cy="130" r="3"/>
<circle class="fm" cx="120" cy="110" r="3"/>
<circle class="fm" cx="140" cy="90" r="3"/>
<circle class="fm" cx="85" cy="175" r="3"/>
<circle class="fm" cx="105" cy="155" r="3"/>
<circle class="fm" cx="125" cy="135" r="3"/>
<line class="lw" x1="60" y1="176" x2="160" y2="76" marker-end="url(#t170r4a)"/>
<text class="s wa" x="166" y="74">f1</text>
<line class="lo" x1="60" y1="76" x2="160" y2="176" marker-end="url(#t170r4b)"/>
<text class="s ok" x="166" y="184">f2</text>
<text class="s" x="125" y="244" text-anchor="middle">z1 = f1 + f2, z2 = f1 − f2</text>
<text class="s m" x="125" y="260" text-anchor="middle">each factor moves both axes</text>
<line class="gr" x1="250" y1="40" x2="250" y2="230"/>
<text class="h" x="270" y="22">disentangled</text>
<line class="ln" x1="270" y1="196" x2="460" y2="196"/>
<line class="ln" x1="270" y1="196" x2="270" y2="48"/>
<text class="s m" x="460" y="214" text-anchor="end">z1</text>
<text class="s m" x="258" y="52" text-anchor="end">z2</text>
<circle class="fm" cx="310" cy="170" r="3"/>
<circle class="fm" cx="350" cy="170" r="3"/>
<circle class="fm" cx="390" cy="170" r="3"/>
<circle class="fm" cx="430" cy="170" r="3"/>
<circle class="fm" cx="310" cy="140" r="3"/>
<circle class="fm" cx="350" cy="140" r="3"/>
<circle class="fm" cx="390" cy="140" r="3"/>
<circle class="fm" cx="430" cy="140" r="3"/>
<circle class="fm" cx="310" cy="110" r="3"/>
<circle class="fm" cx="350" cy="110" r="3"/>
<circle class="fm" cx="390" cy="110" r="3"/>
<circle class="fm" cx="430" cy="110" r="3"/>
<circle class="fm" cx="310" cy="80" r="3"/>
<circle class="fm" cx="350" cy="80" r="3"/>
<circle class="fm" cx="390" cy="80" r="3"/>
<circle class="fm" cx="430" cy="80" r="3"/>
<line class="lw" x1="300" y1="185" x2="430" y2="185" marker-end="url(#t170r4a)"/>
<text class="s wa" x="434" y="189">f1</text>
<line class="lo" x1="290" y1="180" x2="290" y2="70" marker-end="url(#t170r4b)"/>
<text class="s ok" x="294" y="64">f2</text>
<text class="s" x="365" y="244" text-anchor="middle">z1 = f1, z2 = f2</text>
<text class="s m" x="365" y="260" text-anchor="middle">each factor moves one axis</text>
</svg>
<figcaption>Disentanglement is a choice of basis: on the left the factors are mixed across axes, on the right each axis is one factor.</figcaption>
</figure>

### Why anyone wants it

- **Interpretability**: axis 3 means "smile", not a superposition of smile and glasses.
- **Compositional generalization**: recombine known factors in new ways.
- **Controlled generation**: change one attribute at a time.
- **Fairness and robustness**: isolate a sensitive attribute from the rest.
- **Causality**: a factor-aligned representation is a step toward causal variables.

### The ICA lineage

Independent Component Analysis ([Comon 1994](https://doi.org/10.1016/0165-1684%2894%2990029-9)) is the classical solution. Assume `x = A s`, with independent, non-Gaussian sources `s`. Then `A` is identifiable up to permutation and scaling, and recovering `s` is disentanglement in the linear case. Limits: linear mixing only, at most one Gaussian source, and no guarantee that the independent components are the semantically meaningful factors. Nonlinear ICA is non-identifiable in general: [Hyvärinen & Pajunen (1999)](https://doi.org/10.1016/S0893-6080%2898%2900140-3) showed that infinitely many nonlinear maps produce the same independent latent distribution. Without extra structure, "recover the true factors" is ill-posed.

### The VAE lineage

Variational autoencoders ([Kingma & Welling 2013](https://arxiv.org/abs/1312.6114)) give a probabilistic encoder-decoder with an explicit bottleneck: maximize the ELBO

`E_q[log p(x|z)] − KL(q(z|x) || p(z))`

with a Gaussian prior. The KL term is a rate penalty; the reconstruction term is the distortion. That is an information-bottleneck-shaped objective in disguise.

- **β-VAE** (Higgins et al. 2017; intuitions in [Burgess et al. 2018](https://arxiv.org/abs/1804.03599)) multiplies the KL term by `β > 1`. Higher `β` means a tighter bottleneck, more independence pressure, and (empirically) more axis-aligned codes, at the cost of blurrier reconstructions.
- **β-TCVAE** ([Chen et al. 2018](https://arxiv.org/abs/1802.04942)) decomposes the aggregate KL into index-code mutual information, **total correlation**, and dimension-wise KL. Only total correlation is the independence term; penalizing it directly is cleaner than raising `β` on everything.
- **FactorVAE** ([Kim & Mnih 2018](https://arxiv.org/abs/1802.05983)) penalizes total correlation explicitly with a density-ratio estimator.
- **AnnealedVAE** (Burgess et al. 2018) gradually increases the bottleneck capacity during training, which avoids the early collapse of the KL term.

The recurring result: the objective can encourage factorized codes, but reconstruction pressure, the prior and the data's true factor structure all fight it.

### Identifiability, done properly

The modern reframing is not "make the VAE disentangle" but "state the assumptions under which the factors are identifiable." [Khemakhem et al. 2020](https://arxiv.org/abs/1907.04809) show that a nonlinear ICA model is identifiable if the latent factors are conditionally in an exponential family given an observed auxiliary variable (a label, a task, a time index). Time-contrastive learning, iVAE and related methods all trade "unsupervised magic" for "a little structure plus a proof." That is a better deal.

### Metrics and the reality check

Metrics need ground-truth factors, which means synthetic data (dSprites, Shapes3D, MPI3D) or a lucky dataset. The usual ones:

- **MIG** (mutual information gap): the gap between the best and second-best latent for each factor, normalized.
- **DCI** (disentanglement, completeness, informativeness): regress factors on latents.
- **SAP**: average difference between top two latents per factor.
- **FactorVAE score / β-VAE score**: majority-class classifiers on single-factor traversals.

They disagree with each other, and they are sensitive to the classifier. The decisive critique is [Locatello et al. 2019](https://arxiv.org/abs/1811.12359): theoretically, unsupervised disentanglement is impossible without an inductive bias in the model or the data; empirically, on the same model class, different random seeds and hyperparameters produce wildly different disentanglement scores. Their conclusion is not "give up" but "stop claiming the algorithm does it; say what inductive bias you injected."

### Practical stance

Disentanglement is a means, not the end. If your downstream task needs invariance, optimize invariance directly. If it needs controllable generation, use the structure you actually have (labels, time, multiple views). If you are evaluating a method, evaluate on the downstream task first and the metric second.

## 5. Hand-crafted features

Before representation learning was a field, feature engineering *was* machine learning. A short tour of the ones that mattered:

- **SIFT** (Lowe, IJCV 2004; doi:10.1023/B:VISI.0000029664.99615.94). Find scale-space extrema of a difference-of-Gaussians, refine keypoints, assign orientation, and describe a 16×16 patch as 4×4 cells × 8 orientation bins = a 128-dim vector, normalized for illumination. Scale- and rotation-invariant. It powered image matching, panorama stitching, object retrieval and SLAM for years.
- **HOG** (Dalal & Triggs, CVPR 2005; doi:10.1109/CVPR.2005.177). Histograms of oriented gradients over overlapping blocks, contrast-normalized. Combined with an SVM it was the state of the art in pedestrian detection and a standard visual descriptor.
- **Haar-like features + boosting** (Viola & Jones 2001): real-time face detection from integral images.
- **Audio: MFCCs.** Short-time spectrum → mel filterbank → log → DCT. A compact, decorrelated summary of timbre that is still a common front end in speech pipelines.
- **Text: bag-of-words and TF-IDF.** Count words, down-weight words that appear everywhere. Still a strong baseline for classification and retrieval.
- **Domain features**: gene expression panels, sensor statistics, clinical scores, financial ratios. In tabular ML these remain competitive because the data has little translation symmetry to exploit and the sample is small.

### What they get right

- Strong inductive bias: SIFT "knows" about scale and rotation, MFCC "knows" about cochlear frequency resolution.
- Sample-efficient: no millions of examples needed.
- Interpretable, deterministic, cheap, debuggable.
- They still win when data is small, when the domain has known physics, or when every bit of latency and every explanation matters.

### Where they stop

- They are task-specific: a feature set designed for faces does not transfer to molecules.
- They miss interactions a human did not anticipate.
- They saturate as data grows: adding data helps a learned representation much more than a fixed one.
- They are not end-to-end differentiable, so they cannot co-adapt to the model.
- They bake in the designer's assumptions about nuisance and invariance, including the wrong ones.

The modern position is not "hand-crafted bad." It is: hand-crafted features are a prior, learned features are a prior learned from data, and the best pipeline picks whichever prior fits the data budget.

## 6. Learned feature discovery

A representation can be discovered without labels in several distinct ways:

- **Variance-based linear**: PCA. Directions of greatest variance, decorrelated coordinates, optimal linear reconstruction. Fast, global, but blind to anything nonlinear.
- **Independence-based linear**: ICA. Finds statistically independent directions, which for non-Gaussian sources recovers the mixing matrix up to permutation and sign.
- **Parts-based linear**: NMF (Lee & Seung 1999). Non-negativity forces additive, part-like components; this is why NMF faces look like noses and eyebrows while PCA faces look like ghosts.
- **Sparse coding**: learn an overcomplete dictionary such that each input is a sparse combination of atoms ([Olshausen & Field 1996](https://doi.org/10.1038/381607a0)). The learned atoms resemble V1 simple-cell receptive fields. This was the crucial demonstration that a generic objective (sparsity + reconstruction) rediscovers biological structure.
- **Vector quantization**: k-means centroids as a dictionary; Coates & Ng (2012, *Learning Feature Representations with K-means*) showed that k-means features are surprisingly competitive with sparse coding on vision benchmarks when scaled and pooled.
- **Neural networks**: layers of nonlinear features trained end-to-end (supervised) or by a pretext objective (self-supervised). The hierarchy is the point: each layer composes the previous one.
- **Embeddings**: word2vec, GloVe, fastText. Distributional semantics: words in similar contexts get similar vectors (Firth 1957: "you shall know a word by the company it keeps").
- **Pretrained foundation models**: the current default. A large transformer trained on a generic objective yields features that transfer to tasks it never saw.

The trend across this list is a shift from *specifying the feature family* to *specifying the objective and letting the data choose the features*. That shift is what "representation learning" names.

## 7. Autoencoders and encoder–decoders

### The shape

An autoencoder is a pair:

- encoder `f_θ : X → Z`
- decoder `g_φ : Z → X̂`

trained to minimize a reconstruction loss `L(x, g(f(x)))`, optionally plus a regularizer `Ω(z)` or a prior. The code `z` is the representation; the decoder exists only to force the encoder to keep what matters.

The classic settings:

- **Undercomplete** (`dim Z < dim X`): the bottleneck itself is the regularizer.
- **Overcomplete** (`dim Z ≥ dim X`) with sparsity, noise, or a Jacobian penalty: the bottleneck is no longer width, so the regularizer has to do the work.
- **Denoising**: reconstruct `x` from a corrupted `x̃`, which forces the code to capture the stable structure rather than the noise.
- **Probabilistic / variational**: `z` is a distribution, the decoder is a likelihood, and the objective is an ELBO.
- **Discrete**: `z` is a codebook index.

### The linear case is PCA

A single-layer linear autoencoder with squared error learns a subspace spanned by the top principal components of the data ([Bourlard & Kamp 1988](https://doi.org/10.1007/BF00332918); Baldi & Hornik 1989). It is not the same parameterization as PCA (no orthonormality constraint), but the reconstruction-optimal subspace is the principal subspace. This is the cleanest fact in the whole area: an autoencoder is a generalization of PCA, and the bottleneck is what prevents the trivial identity solution.

With nonlinear activations and enough capacity, the autoencoder can do much more than PCA: a curved manifold can be flattened. But the same capacity can also memorize. That tension is why the autoencoder's regularizer, not its architecture alone, decides whether it learns a representation or a copy.

### The family

- **Sparse autoencoder** (Ng 2011, CS294A notes): penalize activations (`L1`, or KL to a small target average). Overcomplete codes with few active units; the basis is a dictionary.
- **Denoising autoencoder** ([Vincent et al. 2008](https://doi.org/10.1145/1390156.1390294)): corrupt input, reconstruct clean. Stacked denoising autoencoders were a major pretraining method. The denoising objective also connects to score matching (Vincent 2011).
- **Contractive autoencoder** (Rifai et al. 2011): penalize the Frobenius norm of the encoder Jacobian, `||∂f/∂x||_F^2`. This makes the code locally invariant and captures the tangent directions of the data manifold.
- **Variational autoencoder** ([Kingma & Welling 2013](https://arxiv.org/abs/1312.6114)): amortized variational inference; the KL term regularizes the code toward a prior and the reparameterization trick makes it trainable. It is both an autoencoder and a generative model.
- **VQ-VAE** ([van den Oord et al. 2017](https://arxiv.org/abs/1711.00937)): discrete codebook, straight-through gradients, learned prior over codes. Discrete codes are compact and pair naturally with autoregressive priors.
- **MAE** ([He et al. 2022](https://arxiv.org/abs/2111.06377)): mask most patches, encode only the visible ones, decode to reconstruct pixels. The asymmetry makes it fast and scalable.

### Encoder–decoders beyond reconstruction

The encoder-decoder pattern is broader than the autoencoder:

- **Sequence-to-sequence** (Sutskever et al. 2014; Cho et al. 2014): encode a source sentence into a state, decode the target. The fixed-state bottleneck was the motivation for attention.
- **U-Net** (Ronneberger et al. 2015): encoder-decoder with skip connections for segmentation; the skips bypass the bottleneck to preserve detail.
- **Transformer encoder-decoder** ([Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)): cross-attention replaces the fixed bottleneck.
- **Multimodal dual encoders**: separate encoders for image and text, trained to align (CLIP).

The choice of reconstruction loss encodes an assumption: MSE is Gaussian noise, binary cross-entropy is Bernoulli, categorical cross-entropy is a categorical distribution, perceptual/adversarial losses are a learned distribution over textures. Choose the loss that matches what "same thing" means.

## 8. Bottleneck importance

The bottleneck is the part of an autoencoder that decides what cannot pass. It is where the representation is actually defined.

### What the bottleneck does

1. **Prevents the identity solution.** Without any constraint, a sufficiently expressive encoder-decoder can learn `f = identity`, and the "representation" is just the input.
2. **Forces abstraction.** If the code is narrow, the decoder can only succeed if the code keeps the factors that matter and drops the rest.
3. **Sets the invariance.** Whatever the code cannot represent is, by construction, invariant. This is why a bottleneck trained on one task gives features invariant to that task's nuisance.
4. **Controls capacity and sample complexity.** A lower-dimensional code has fewer parameters downstream and needs fewer examples.
5. **Defines the Markov chain for information-theoretic analysis.** For `Y → X → Z`, the data-processing inequality says `I(Z;Y) ≤ I(X;Y)`: you cannot create information, only keep it.

### How to impose a bottleneck

- **Width**: fewer units than input.
- **Sparsity**: few active units (`L1`, `L0`, top-k, KL to a target rate).
- **Noise**: denoising corruption or VAE sampling.
- **KL / rate penalty**: β-VAE, information bottleneck.
- **Quantization**: a finite codebook.
- **Masking**: the encoder never sees the part it must predict (MAE, BERT).
- **Architectural asymmetry**: a predictor on one side only, a stop-gradient, an EMA teacher.

### The failure modes

- **Too wide**: identity or memorization; reconstruction is perfect and the code is useless.
- **Too narrow**: underfitting; the code cannot hold the factors, so both reconstruction and downstream accuracy drop.
- **Wrong penalty**: compress the signal and keep the noise.
- **Bypassed**: skip connections (U-Net) let detail flow around the bottleneck. Great for segmentation, less great if you wanted a semantic code.
- **Collapse**: the extreme case where the code is constant. Loss is zero, information is zero.

### Collapse and its cures

In self-supervised learning with two views, the simplest objective "make `z1` and `z2` equal" has a trivial optimum: output a constant. Every non-contrastive method is a different way of breaking that symmetry.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Two augmented views go through an encoder to embeddings z1 and z2, and an agreement loss pulls them together. Pulling only for agreement leads to collapse, a constant embedding with zero loss. Three example cures break the symmetry: negatives that repel other examples, a predictor plus stop-gradient plus an EMA teacher, and redundancy reduction.">
<defs><marker id="t170r3a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The collapse problem</text>
<rect class="bx" x="20" y="40" width="100" height="36" rx="5"/>
<text class="s" x="70" y="62" text-anchor="middle">view x1</text>
<rect class="bx" x="20" y="90" width="100" height="36" rx="5"/>
<text class="s" x="70" y="112" text-anchor="middle">view x2</text>
<rect class="bxa" x="160" y="40" width="110" height="86" rx="5"/>
<text class="s" x="215" y="70" text-anchor="middle">encoder f</text>
<text class="s m" x="215" y="88" text-anchor="middle">shared weights</text>
<line class="la" x1="120" y1="58" x2="156" y2="70" marker-end="url(#t170r3a)"/>
<line class="la" x1="120" y1="108" x2="156" y2="96" marker-end="url(#t170r3a)"/>
<rect class="bxo" x="310" y="40" width="70" height="30" rx="4"/>
<text class="s mono" x="345" y="60" text-anchor="middle">z1</text>
<rect class="bxo" x="310" y="96" width="70" height="30" rx="4"/>
<text class="s mono" x="345" y="116" text-anchor="middle">z2</text>
<line class="lo" x1="270" y1="55" x2="306" y2="55" marker-end="url(#t170r3a)"/>
<line class="lo" x1="270" y1="111" x2="306" y2="111" marker-end="url(#t170r3a)"/>
<line class="lo" x1="345" y1="70" x2="345" y2="94" marker-end="url(#t170r3a)"/>
<text class="s ok" x="352" y="86">agree</text>
<rect class="bxw" x="20" y="150" width="440" height="44" rx="5"/>
<text class="s" x="240" y="168" text-anchor="middle">trivial solution: z1 = z2 = constant</text>
<text class="s m" x="240" y="185" text-anchor="middle">loss = 0, representation = 0 bits</text>
<text class="h" x="20" y="224">What breaks the symmetry</text>
<rect class="bx" x="20" y="236" width="130" height="52" rx="5"/>
<text class="s" x="85" y="255" text-anchor="middle">negatives</text>
<text class="s m" x="85" y="272" text-anchor="middle">SimCLR, MoCo</text>
<rect class="bx" x="164" y="236" width="130" height="52" rx="5"/>
<text class="s" x="229" y="255" text-anchor="middle">predictor + stop-grad</text>
<text class="s m" x="229" y="272" text-anchor="middle">BYOL, SimSiam</text>
<rect class="bx" x="308" y="236" width="132" height="52" rx="5"/>
<text class="s" x="374" y="255" text-anchor="middle">redundancy reduction</text>
<text class="s m" x="374" y="272" text-anchor="middle">Barlow, VICReg</text>
</svg>
<figcaption>Agreement alone is satisfied by a constant. Every successful method adds a second force: repulsion, asymmetry, decorrelation, masking or sharpening.</figcaption>
</figure>

The five families of cure:

- **Negatives** (SimCLR, MoCo): repel other examples, so a constant code is penalized.
- **Asymmetry** (BYOL, SimSiam): a predictor on one branch and a stop-gradient on the other. The target is not optimized, so the two branches cannot collapse together trivially.
- **Redundancy reduction** (Barlow Twins, VICReg): require each embedding dimension to have unit variance and be uncorrelated with the others. This forbids the constant solution without negatives.
- **Masked targets** (BERT, MAE): the two "views" are not two augmentations of the same input; one is a masked input and the other is the hidden content. There is no collapse because the target is not produced by the same encoder branch.
- **Clustering / sharpening** (SwAV, DINO): assign codes to prototypes, balance the assignments (centering) and sharpen them. The balancing prevents all examples landing in one cluster.

### Bottlenecks in modern LLMs

Large language models do not have an explicit low-dimensional bottleneck layer. Their compression is implicit: the next-token objective, parameter sharing, finite context and finite width all limit what can be kept. The residual stream is high-dimensional, and [superposition](https://arxiv.org/abs/2209.10652) lets a model store more features than it has dimensions by spreading them across nearly orthogonal directions. That is why individual neurons are polysemantic, and why [sparse autoencoders](https://arxiv.org/abs/2309.08600) are used to recover a more monosemantic, overcomplete basis. The bottleneck story and the interpretability story are the same story seen from two ends.

## 9. Self-supervised learning

### Definition

Self-supervised learning builds a supervised-looking objective from unlabeled data. Take an input, hide part of it, transform it, or pair it with another view, and define a target from the data itself. The **pretext task** is the artificial objective; the **representation** is the product; the head that solved the pretext task is thrown away.

Why it works is not mysterious: the pretext task encodes an assumption about what is stable and what is nuisance. Predicting a masked word forces syntax and semantics; predicting a masked patch forces object and texture structure; agreeing across augmentations forces invariance to the augmentation family.

### Unsupervised, self-supervised, semi-supervised

The three words get used interchangeably and should not be:

- **Unsupervised** learning finds structure with no labels and no target: clustering, density estimation, dimensionality reduction. The output is structure, not a predictor.
- **Self-supervised** learning has no human labels either, but it *does* have a target: a function of the input itself (the next token, the masked patch, the other view). The output is a representation plus a predictor for the pretext task. Every SSL method is unsupervised in the label sense, but not every unsupervised method is self-supervised: k-means has no pretext target.
- **Semi-supervised** learning has a few labels and many unlabeled examples, and uses both (self-training, label propagation, consistency regularization).

Transfer learning is the bridge: pretrain self-supervised on a large unlabeled pool, then adapt to a small labeled task by linear probe, fine-tune or prompting. That is the modern pipeline in one sentence.

### Taxonomy

<figure class="dg">
<svg viewBox="0 0 480 286" role="img" aria-label="Self-supervised learning branches into four families. Generative predicts the next token or reconstructs the input, as in GPT and autoencoders. Masked hides part of the input and predicts it, as in BERT and MAE. Contrastive pulls two views together and pushes other examples away, as in SimCLR and MoCo. Non-contrastive pulls views together while preventing collapse by asymmetry or redundancy reduction, as in BYOL, Barlow Twins and DINO.">
<defs><marker id="t170r2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Four ways to make a label from data</text>
<rect class="bxa" x="150" y="36" width="180" height="36" rx="5"/>
<text class="s" x="240" y="58" text-anchor="middle">unlabeled data x</text>
<line class="ln" x1="240" y1="72" x2="240" y2="88" marker-end="url(#t170r2a)"/>
<line class="ln" x1="240" y1="88" x2="70" y2="88"/>
<line class="ln" x1="240" y1="88" x2="410" y2="88"/>
<line class="ln" x1="70" y1="88" x2="70" y2="106" marker-end="url(#t170r2a)"/>
<line class="ln" x1="180" y1="88" x2="180" y2="106" marker-end="url(#t170r2a)"/>
<line class="ln" x1="300" y1="88" x2="300" y2="106" marker-end="url(#t170r2a)"/>
<line class="ln" x1="410" y1="88" x2="410" y2="106" marker-end="url(#t170r2a)"/>
<rect class="bx" x="20" y="110" width="100" height="66" rx="5"/>
<text class="s" x="70" y="131" text-anchor="middle">generative</text>
<text class="s m" x="70" y="149" text-anchor="middle">next token,</text>
<text class="s m" x="70" y="164" text-anchor="middle">reconstruct x</text>
<rect class="bx" x="130" y="110" width="100" height="66" rx="5"/>
<text class="s" x="180" y="131" text-anchor="middle">masked</text>
<text class="s m" x="180" y="149" text-anchor="middle">hide a part,</text>
<text class="s m" x="180" y="164" text-anchor="middle">predict it</text>
<rect class="bx" x="240" y="110" width="120" height="66" rx="5"/>
<text class="s" x="300" y="131" text-anchor="middle">contrastive</text>
<text class="s m" x="300" y="149" text-anchor="middle">views agree,</text>
<text class="s m" x="300" y="164" text-anchor="middle">others repel</text>
<rect class="bx" x="354" y="110" width="106" height="66" rx="5"/>
<text class="s" x="407" y="131" text-anchor="middle">non-contrastive</text>
<text class="s m" x="407" y="149" text-anchor="middle">agree, but</text>
<text class="s m" x="407" y="164" text-anchor="middle">no negatives</text>
<rect class="bxo" x="20" y="204" width="100" height="52" rx="5"/>
<text class="s" x="70" y="224" text-anchor="middle">GPT, AE</text>
<text class="s m" x="70" y="241" text-anchor="middle">dense target</text>
<rect class="bxo" x="130" y="204" width="100" height="52" rx="5"/>
<text class="s" x="180" y="224" text-anchor="middle">BERT, MAE</text>
<text class="s m" x="180" y="241" text-anchor="middle">ratio matters</text>
<rect class="bxo" x="240" y="204" width="120" height="52" rx="5"/>
<text class="s" x="300" y="224" text-anchor="middle">SimCLR, MoCo</text>
<text class="s m" x="300" y="241" text-anchor="middle">InfoNCE</text>
<rect class="bxo" x="354" y="204" width="106" height="52" rx="5"/>
<text class="s" x="407" y="224" text-anchor="middle">BYOL, DINO</text>
<text class="s m" x="407" y="241" text-anchor="middle">Barlow, VICReg</text>
<line class="gr" x1="70" y1="176" x2="70" y2="202"/>
<line class="gr" x1="180" y1="176" x2="180" y2="202"/>
<line class="gr" x1="300" y1="176" x2="300" y2="202"/>
<line class="gr" x1="407" y1="176" x2="407" y2="202"/>
<text class="s m" x="240" y="278" text-anchor="middle">same idea: the target is a function of x, not a human label</text>
</svg>
<figcaption>The families differ in what they hide and how they stop the trivial solution, not in whether labels are used: none are.</figcaption>
</figure>

- **Generative / autoregressive**: predict the next token (GPT), or reconstruct the input (autoencoders, VQ-VAE). The target is dense and the objective is a likelihood.
- **Masked**: hide a subset and predict it from the rest. BERT masks 15% of tokens (80% replaced by `[MASK]`, 10% by a random token, 10% unchanged); MAE masks 75% of image patches. The masking ratio is a design knob: too little and the task is easy, too much and it is impossible.
- **Contrastive**: two views of the same input are positive; other examples are negatives. InfoNCE is the standard loss.
- **Non-contrastive**: two views agree, but collapse is prevented without negatives, by asymmetry or redundancy reduction.
- **Predictive pretext**: rotation prediction ([Gidaris et al. 2018](https://arxiv.org/abs/1803.07728)), jigsaw ([Noroozi & Favaro 2016](https://arxiv.org/abs/1603.09246)), temporal order ([Misra et al. 2016](https://arxiv.org/abs/1603.08561)), colorization ([Zhang et al. 2016](https://arxiv.org/abs/1603.08511)), inpainting ([Pathak et al. 2016](https://arxiv.org/abs/1604.07379)).
- **Multimodal**: pair modalities and predict/align across them (CLIP, audio-video, image-caption).

### InfoNCE, the loss that made contrastive learning work

Given an anchor `a`, a positive `p`, and `K` negatives `n_i`:

```text
loss = -log( exp(sim(a,p)/τ) / ( exp(sim(a,p)/τ) + Σ_i exp(sim(a,n_i)/τ) ) )
```

This is a `(K+1)`-way cross-entropy: identify the positive among the negatives. [Oord, Li & Vinyals 2018](https://arxiv.org/abs/1807.03748) show it is a lower bound on the mutual information between anchor and positive (up to a constant), and that the bound gets tighter as `K` grows. That single fact explains a lot of engineering:

- More negatives → better estimate → bigger batches (SimCLR) or a memory queue (MoCo).
- Temperature `τ` controls how hard the softmax is; small `τ` focuses on the hardest negatives.
- The encoder is the representation; the projection head that computes the loss is usually discarded.

[Wang & Isola 2020](https://arxiv.org/abs/2005.10242) give a clean geometric decomposition: the contrastive loss asymptotically optimizes **alignment** (positive pairs close) and **uniformity** (features spread on the hypersphere). Alignment without uniformity collapses; uniformity without alignment is random features.

### The methods

- **SimCLR** ([Chen et al. 2020](https://arxiv.org/abs/2002.05709)): strong augmentation composition, shared encoder, projection head, NT-Xent, very large batch. Its ablation is the clearest statement of what matters: the composition of augmentations, a nonlinear projection head and a temperature-scaled normalized loss matter more than raw batch size.
- **MoCo** ([He et al. 2020](https://arxiv.org/abs/1911.05722)): a momentum encoder and a queue of negatives. Decouples the number of negatives from the batch size.
- **CPC** ([Oord et al. 2018](https://arxiv.org/abs/1807.03748)): predict future latents from past latents with InfoNCE. The first clean bridge from predictive coding to contrastive representation learning.
- **BYOL** ([Grill et al. 2020](https://arxiv.org/abs/2006.07733)): online network with a predictor, target network as an EMA of the online network, MSE between normalized predictions and targets, no negatives. The asymmetry (predictor + stop-gradient on the target) is what prevents collapse.
- **SimSiam** ([Chen & He 2021](https://arxiv.org/abs/2011.10566)): the same architecture without momentum. Ablations show stop-gradient is essential; the EMA is a stabilizer, not the mechanism.
- **Barlow Twins** ([Zbontar et al. 2021](https://arxiv.org/abs/2103.03230)): compute the cross-correlation matrix of the two view embeddings and push it to the identity. Diagonal = invariance, off-diagonal = redundancy reduction. No negatives, no predictor, no EMA.
- **VICReg** ([Bardes et al. 2022](https://arxiv.org/abs/2105.04906)): explicitly three terms: variance (hinge on std per dimension), invariance (MSE), covariance (off-diagonal). The same mathematics as Barlow, in a more interpretable form.
- **DINO** ([Caron et al. 2021](https://arxiv.org/abs/2104.14294)): self-distillation between a student and an EMA teacher, cross-entropy over prototypes, centering and sharpening to avoid collapse. On ViTs it produces features with emergent segmentation.
- **DINOv2** ([Oquab et al. 2023](https://arxiv.org/abs/2304.07193)) and **DINOv3** ([Meta 2025](https://arxiv.org/abs/2508.10104)): curated data, scaling, and dense-feature stabilization. DINOv3's Gram anchoring is an explicit fix for dense-feature collapse, and the line is the strongest evidence that SSL backbones can compete with weakly supervised ones.

### Masked modeling

Masked language modeling (BERT) and masked image modeling (MAE) are conceptually simpler than contrastive methods: the target is the hidden content, so there is no collapse. The engineering is in the masking distribution and the decoder. BERT's bidirectional encoder sees both sides; GPT's causal mask makes the same next-token task into a generative model. MAE's asymmetric encoder (only visible patches) plus a light decoder makes 75% masking cheap.

### Multimodal

[CLIP](https://arxiv.org/abs/2103.00020) trains an image encoder and a text encoder with a symmetric InfoNCE over matched image-text pairs (400 million pairs in the paper). At inference, zero-shot classification is dot-product retrieval against text embeddings of class names. It is the clean demonstration that a representation aligned across modalities is a product in itself.

### What SSL actually learns

The augmentation family is the specification. `RandomResizedCrop` says position and scale are nuisance; color jitter says color is nuisance; horizontal flip says mirror is nuisance. That is a set of assumptions, and the model will exploit any shortcut the assumptions allow. If you then evaluate on a task where color matters, the representation looks bad, not because it failed to learn but because it learned the invariance you asked for.

### Theory

- Contrastive learning can be analyzed as learning a representation from *latent classes*: positives share a class, negatives do not, and downstream error is bounded by a supervised loss on the learned features plus a term measuring how well the representation clusters the classes ([Saunshi et al. 2019](https://arxiv.org/abs/1902.09229)).
- Alignment/uniformity ([Wang & Isola 2020](https://arxiv.org/abs/2005.10242)) gives the geometric picture.
- Non-contrastive methods are analyzed as spectral methods, kernel methods, or implicit asymmetric whitening. The honest summary: there are several partial explanations and no single accepted theory.

## 10. Representation as the goal: foundation models

The last decade's shift is that the representation is no longer a side effect of a task model; it is the product. Pretrain once on a broad objective, then adapt:

- **Linear probe**: freeze, fit a linear classifier. The cheapest honesty test.
- **k-NN**: no training at all, just metric quality.
- **Fine-tune**: update all parameters; strongest, most expensive, most prone to overfitting small targets.
- **Parameter-efficient adaptation**: adapters, LoRA ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)), prefix tuning. Freeze the representation, learn a low-rank update.
- **Prompting / in-context learning**: the task is specified in the input; no weight change.

Scaling laws (Kaplan et al. 2020; Hoffmann et al. 2022) make the economic case: representation quality improves predictably with data, parameters and compute, so a single large pretraining run amortizes across many tasks.

Two interpretability threads close the loop:

- **The linear representation hypothesis** ([Park et al. 2023](https://arxiv.org/abs/2311.03658)): concepts are directions, and semantic operations are vector arithmetic. word2vec analogies were the early evidence; probing and steering in LLMs are the modern ones.
- **Superposition and sparse autoencoders** ([Elhage et al. 2022](https://arxiv.org/abs/2209.10652); [Cunningham et al. 2023](https://arxiv.org/abs/2309.08600)): models represent more features than dimensions by using nearly orthogonal directions, which makes neurons polysemantic; an overcomplete sparse autoencoder recovers a more monosemantic basis. This is representation learning used as a microscope on representation learning.

The [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (Huh et al. 2024) observes that representations across models and modalities are converging: as models get better, they measure similarity between data points more similarly. If true, it suggests a shared statistical structure of the world that good representations approximate, independent of the objective.

## 11. Practical workflow and failure modes

**Workflow**

1. Start from a strong pretrained representation unless the domain shift is large or you need control over the objective. Fine-tuning a good backbone beats training a small one from scratch on almost every realistic dataset.
2. Match the objective to the modality and the downstream task: masked modeling for text-like discrete data, contrastive or distillation for images/audio, reconstruction when you need generation, predictive coding for sequences.
3. Always evaluate with at least two protocols (linear probe and k-NN, or probe and fine-tune). One number is not evidence.
4. Watch collapse diagnostics: per-dimension variance, effective rank, k-NN accuracy, reconstruction. A loss that goes to zero while rank goes to zero is collapse, not success.
5. Keep the augmentation policy honest: the invariance you train is the invariance you get. Do not augment away information your downstream task needs.
6. Report data, compute, batch size, negatives, temperature and epochs. SSL results are notoriously sensitive to all of them.

**Failure modes**

- **Collapse**: constant or low-rank embeddings. Detect by variance/rank; cure by the symmetry breakers in §8.
- **Shortcut learning**: the model solves the pretext task with a nuisance cue (e.g., matching JPEG artifacts instead of content). Cross-dataset transfer exposes it.
- **Augmentation mismatch**: train-time invariances that hurt test-time discrimination.
- **Negative-sampling bias**: easy negatives dominate; hard negatives are noisy; false negatives (same class, different image) are common in small batches.
- **Batch-size dependence**: contrastive methods need many negatives; non-contrastive methods avoid negatives but still benefit from large batches for stability.
- **Probe confounds**: probe capacity, regularization, feature normalization, and the choice of layer all change the ranking of representations.
- **Data leakage**: pretraining data overlapping the downstream test set, especially in foundation models. This is the biggest open evaluation problem in the field.
- **Over-interpreting t-SNE/UMAP**: the 2-D picture is a visualization, not evidence of cluster structure; distances between clusters are not meaningful.
- **Metric gaming**: optimizing a disentanglement or FID score rather than the downstream outcome.

## 12. The shortest summary

- A representation is a coordinate system; learning it is choosing coordinates in which the target is simple.
- Good means sufficient and minimal, with the right invariances, measured by more than one probe.
- Compactness is compression: low rate, low entropy, low effective rank or few active units. It helps only if the code still predicts.
- Disentanglement is compression in the right basis: one coordinate per factor. Identifiability requires assumptions; unsupervised disentanglement without inductive bias is provably impossible.
- Hand-crafted features are priors written by humans; learned features are priors estimated from data.
- Autoencoders are the basic machine: encoder, decoder, reconstruction, regularizer. Linear + MSE is PCA; the bottleneck is what stops the identity.
- The bottleneck is the representation. Too wide, no abstraction; too narrow, no information; no symmetry breaker, collapse.
- Self-supervised learning manufactures the target. The families differ in what they hide and how they avoid collapse, not in whether they use labels: they do not.
- Evaluate the encoder, not the pretext head, and always say which probe you used.

## Sources

Primary sources used for this note (all links checked against the paper record):

- Bengio, Courville & Vincent. *Representation Learning: A Review and New Perspectives.* IEEE TPAMI 2013. https://arxiv.org/abs/1206.5538
- Hinton & Salakhutdinov. *Reducing the Dimensionality of Data with Neural Networks.* Science 2006. https://doi.org/10.1126/science.1127647
- Olshausen & Field. *Emergence of simple-cell receptive field properties by learning a sparse code for natural images.* Nature 1996. https://doi.org/10.1038/381607a0
- Comon. *Independent component analysis, a new concept?* Signal Processing 1994. https://doi.org/10.1016/0165-1684%2894%2990029-9
- Tishby, Pereira & Bialek. *The Information Bottleneck Method.* Allerton 1999. https://arxiv.org/abs/physics/0004057
- Tishby & Zaslavsky. *Deep Learning and the Information Bottleneck Principle.* ITW 2015. https://arxiv.org/abs/1503.02406
- Kingma & Welling. *Auto-Encoding Variational Bayes.* ICLR 2014. https://arxiv.org/abs/1312.6114
- Higgins et al. *beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR 2017. (Follow-up intuitions: Burgess et al., *Understanding disentangling in beta-VAE*, https://arxiv.org/abs/1804.03599)
- Chen, Li, Grosse & Duvenaud. *Isolating Sources of Disentanglement in Variational Autoencoders.* NeurIPS 2018. https://arxiv.org/abs/1802.04942
- Kim & Mnih. *Disentangling by Factorising.* ICML 2018. https://arxiv.org/abs/1802.05983
- Higgins et al. *Towards a Definition of Disentangled Representations.* 2018. https://arxiv.org/abs/1812.02230
- Khemakhem, Kingma, Monti & Hyvärinen. *Variational Autoencoders and Nonlinear ICA: A Unifying Framework.* AISTATS 2020. https://arxiv.org/abs/1907.04809
- Locatello et al. *Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations.* ICML 2019. https://arxiv.org/abs/1811.12359
- Vincent et al. *Extracting and Composing Robust Features with Denoising Autoencoders.* ICML 2008. https://doi.org/10.1145/1390156.1390294
- van den Oord, Vinyals & Kavukcuoglu. *Neural Discrete Representation Learning (VQ-VAE).* NeurIPS 2017. https://arxiv.org/abs/1711.00937
- He et al. *Masked Autoencoders Are Scalable Vision Learners.* CVPR 2022. https://arxiv.org/abs/2111.06377
- Devlin et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. https://arxiv.org/abs/1810.04805
- Mikolov et al. *Efficient Estimation of Word Representations in Vector Space.* 2013. https://arxiv.org/abs/1301.3781
- van den Oord, Li & Vinyals. *Representation Learning with Contrastive Predictive Coding.* 2018. https://arxiv.org/abs/1807.03748
- Chen et al. *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR).* ICML 2020. https://arxiv.org/abs/2002.05709
- He et al. *Momentum Contrast for Unsupervised Visual Representation Learning (MoCo).* CVPR 2020. https://arxiv.org/abs/1911.05722
- Grill et al. *Bootstrap Your Own Latent (BYOL).* NeurIPS 2020. https://arxiv.org/abs/2006.07733
- Chen & He. *Exploring Simple Siamese Representation Learning (SimSiam).* CVPR 2021. https://arxiv.org/abs/2011.10566
- Zbontar et al. *Barlow Twins: Self-Supervised Learning via Redundancy Reduction.* ICML 2021. https://arxiv.org/abs/2103.03230
- Bardes, Ponce & LeCun. *VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning.* ICLR 2022. https://arxiv.org/abs/2105.04906
- Caron et al. *Emerging Properties in Self-Supervised Vision Transformers (DINO).* ICCV 2021. https://arxiv.org/abs/2104.14294
- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR 2024. https://arxiv.org/abs/2304.07193
- Meta AI. *DINOv3.* 2025. https://arxiv.org/abs/2508.10104
- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021. https://arxiv.org/abs/2103.00020
- Wang & Isola. *Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere.* ICML 2020. https://arxiv.org/abs/2005.10242
- Saunshi et al. *A Theoretical Analysis of Contrastive Unsupervised Representation Learning.* ICML 2019. https://arxiv.org/abs/1902.09229
- Gidaris, Singh & Komodakis. *Unsupervised Representation Learning by Predicting Image Rotations.* ICLR 2018. https://arxiv.org/abs/1803.07728
- Noroozi & Favaro. *Unsupervised Learning of Visual Representations by Solving Jigsaw Puzzles.* ECCV 2016. https://arxiv.org/abs/1603.09246
- Elhage et al. *Toy Models of Superposition.* Transformer Circuits 2022. https://arxiv.org/abs/2209.10652
- Cunningham et al. *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* 2023. https://arxiv.org/abs/2309.08600
- Park et al. *The Linear Representation Hypothesis and the Geometry of Large Language Models.* ICML 2024. https://arxiv.org/abs/2311.03658
- Huh et al. *The Platonic Representation Hypothesis.* ICML 2024. https://arxiv.org/abs/2405.07987
- Schölkopf et al. *Towards Causal Representation Learning.* IEEE TPAMI 2021. https://arxiv.org/abs/2102.11107
- Garrido et al. *RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.* ICML 2023. https://arxiv.org/abs/2210.02885
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. https://arxiv.org/abs/2106.09685
- Achille & Soatto. *Emergence of Invariance and Disentanglement in Deep Representations.* JMLR 2018. https://arxiv.org/abs/1706.01350
- LeCun, Bengio & Hinton. *Deep Learning.* Nature 2015. https://doi.org/10.1038/nature14539
