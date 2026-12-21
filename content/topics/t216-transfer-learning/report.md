# 216 — Transfer learning

**Part:** 05 Deep Learning > Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation
**Status:** done
**Started:** 2026-12-21
**Method:** read the primary paper of each sub-topic → cross-check its claims in a second source (survey or later paper) → keep only what both support

## The idea in one paragraph

A model that has learned something on one distribution almost never starts from zero on the next. Transfer learning makes that formal: given a source domain and task $(D_S, T_S)$ and a target $(D_T, T_T)$, use the knowledge in the source to improve the target predictive function, where either the domains or the tasks differ (Pan & Yang 2010; [Zhuang et al. 2020](https://arxiv.org/abs/1911.02685)). A domain is a feature space plus its marginal, $D=\{X, P(X)\}$; a task is a label space plus the function to learn, $T=\{Y, f\}$ ([Zhuang et al. 2020](https://arxiv.org/abs/1911.02685), Definition 1). In deep learning this collapses into one practical question: you have weights trained on something big, and a small something else to do. How much of the weights do you move, and how do you keep from destroying what is already there?

## The taxonomy: what is being transferred

The classic survey splits transfer by the relationship between source and target, and by what knowledge is shared (Pan & Yang 2010; [Zhuang et al. 2020](https://arxiv.org/abs/1911.02685)):

- **Inductive** transfer: the target task differs from the source task, with labelled target data (this is the setting ULMFiT calls "inductive transfer learning", citing Pan & Yang). **Transductive** transfer: the task is the same and only the domain changes; **unsupervised** transfer has no labelled target data at all.
- **By what is shared**: instances (reuse or reweight samples), features (a shared representation), parameters/models (shared weights or priors), or relations (structure between entities).
- **Homogeneous vs heterogeneous**: same feature space or not. Heterogeneous transfer also has to adapt the feature space itself ([Zhuang et al. 2020](https://arxiv.org/abs/1911.02685)).
- **Negative transfer**: the transferred knowledge makes the target learner worse. It depends on how relevant the source is and how much knowledge actually overlaps ([Zhuang et al. 2020](https://arxiv.org/abs/1911.02685)).

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Transfer learning split into four kinds by what is shared: instances, features, parameters and relations. Instances means reusing or reweighting samples; features means a shared representation, the default in deep learning; parameters means shared weights or priors; relations means structure between entities. A note says negative transfer is when the source hurts the target.">
<defs><marker id="t216a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">What is transferred</text>
<rect class="bxa" x="170" y="34" width="140" height="32" rx="6"/>
<text x="240" y="55" text-anchor="middle">transfer learning</text>
<path class="ln" d="M240,66 V84 H125 V102" marker-end="url(#t216a)"/>
<path class="ln" d="M240,66 V84 H355 V102" marker-end="url(#t216a)"/>
<path class="ln" d="M125,84 V114 H125 V140" marker-end="url(#t216a)"/>
<path class="ln" d="M355,84 V114 H355 V140" marker-end="url(#t216a)"/>
<rect class="bx" x="20" y="104" width="210" height="36" rx="6"/>
<text class="h" x="125" y="127" text-anchor="middle">instances</text>
<rect class="bx" x="250" y="104" width="210" height="36" rx="6"/>
<text class="h" x="355" y="127" text-anchor="middle">features</text>
<rect class="bx" x="20" y="142" width="210" height="36" rx="6"/>
<text class="h" x="125" y="165" text-anchor="middle">parameters</text>
<rect class="bx" x="250" y="142" width="210" height="36" rx="6"/>
<text class="h" x="355" y="165" text-anchor="middle">relations</text>
<text class="s m" x="125" y="194" text-anchor="middle">reweight or reuse samples</text>
<text class="s m" x="355" y="194" text-anchor="middle">shared representation (DL)</text>
<text class="s m" x="125" y="212" text-anchor="middle">shared weights or priors</text>
<text class="s m" x="355" y="212" text-anchor="middle">structure between entities</text>
<path class="gr" d="M20,232 H460"/>
<text class="s wa" x="20" y="256">negative transfer: the source knowledge hurts the target</text>
<text class="s m" x="20" y="276">in deep learning the weights are the features, so the last three kinds merge</text>
</svg>
<figcaption>The four classic kinds of transfer; once the model is a network, features and parameters are the same weights.</figcaption>
</figure>

## 1. The pretrain–finetune paradigm

**Pretrain.** Train a model on a large, broad, usually unlabelled corpus with a self-supervised objective: masked language modelling in BERT ([Devlin et al. 2018](https://arxiv.org/abs/1810.04805)), span corruption in a text-to-text framework in T5 ([Raffel et al. 2019](https://arxiv.org/abs/1910.10683)), next-token prediction in GPT-3 ([Brown et al. 2020](https://arxiv.org/abs/2005.14165)), or image-text contrastive matching in CLIP ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)).

**Fine-tune.** Take the same weights and train on a small labelled set with the task loss, usually with a fresh head. BERT needs "just one additional output layer" to be fine-tuned on a wide range of tasks, and got new state of the art on eleven NLP tasks: GLUE 80.5% (+7.7 points), MultiNLI 86.7%, SQuAD v1.1 F1 93.2, SQuAD v2.0 F1 83.1 ([Devlin et al. 2018](https://arxiv.org/abs/1810.04805)).

**Why it works.** Yosinski et al. (2014) quantify how generality fades with depth. First-layer features are Gabor-like filters and colour blobs, nearly universal across datasets; by the last layer they are specific to the source task. They identify two separate causes of transfer loss: the specialization of higher layers, and optimization difficulties from splitting a network between co-adapted neurons. Either can dominate depending on where you cut, transferability falls as the tasks get more distant, and yet transferred features from distant tasks still beat random ones. Their most surprising result: initialization from transferred features gives a generalization boost that *lingers* after fine-tuning ([Yosinski et al. 2014](https://arxiv.org/abs/1411.1792)).

**The NLP version that made it standard.** ULMFiT made the three-stage recipe explicit: general-domain language-model pretraining, fine-tuning of that LM on the target data, then fine-tuning a classifier on top ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146)). Its pretraining corpus was WikiText-103: 28,595 Wikipedia articles, 103M words. On six text-classification tasks it cut error by 18–24% on the majority of datasets, and with 100 labelled examples it matched training from scratch on 100× more data ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146)).

**Why it scales.** Pretraining does not just give a better starting point; it changes how much target data you need. Hernandez et al. (2021) define the "effective data transferred" as the amount of from-scratch data needed to reach the same loss, and find that pretraining effectively multiplies the fine-tuning dataset size, following a power law in parameter count and fine-tuning data size ([Hernandez et al. 2021](https://arxiv.org/abs/2102.01293)).

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="One pretraining run on broad data produces a weight set theta. Three adaptation paths leave it: a new head for task A, full fine-tuning for task B, and a small inserted adapter for task C. The note says pretraining is paid once and adaptation is paid per task.">
<defs><marker id="t216b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Pay once, adapt many times</text>
<rect class="bxa" x="20" y="60" width="150" height="76" rx="6"/>
<text class="h" x="95" y="84" text-anchor="middle">pretrain</text>
<text class="s m" x="95" y="104" text-anchor="middle">self-supervised</text>
<text class="s m" x="95" y="120" text-anchor="middle">broad data</text>
<rect class="bxo" x="210" y="74" width="110" height="48" rx="6"/>
<text x="265" y="96" text-anchor="middle">weights θ</text>
<text class="s m" x="265" y="113" text-anchor="middle">shared</text>
<path class="ln" d="M170,98 H206" marker-end="url(#t216b)"/>
<rect class="bx" x="360" y="30" width="100" height="40" rx="6"/>
<text class="s" x="410" y="47" text-anchor="middle">task A</text>
<text class="s m" x="410" y="62" text-anchor="middle">head only</text>
<rect class="bx" x="360" y="86" width="100" height="40" rx="6"/>
<text class="s" x="410" y="103" text-anchor="middle">task B</text>
<text class="s m" x="410" y="118" text-anchor="middle">fine-tune all</text>
<rect class="bx" x="360" y="142" width="100" height="40" rx="6"/>
<text class="s" x="410" y="159" text-anchor="middle">task C</text>
<text class="s m" x="410" y="174" text-anchor="middle">PEFT</text>
<path class="ln" d="M320,92 L356,56" marker-end="url(#t216b)"/>
<path class="ln" d="M320,98 H356" marker-end="url(#t216b)"/>
<path class="ln" d="M320,104 L356,156" marker-end="url(#t216b)"/>
<text class="s m" x="20" y="196">one expensive run, then a cheap run per task</text>
<text class="s m" x="20" y="216">BERT-base 110M · BERT-large 340M · GPT-3 175B</text>
</svg>
<figcaption>The weights are trained once and then reused by many cheap adaptations: a new head, a full fine-tune, or a small inserted module.</figcaption>
</figure>

**When it fails.** If the source and target are unrelated, transfer hurts (negative transfer). If the target set is tiny and the model huge, fine-tuning is unstable (see 4). And if the pretraining objective does not match the downstream task, the gain shrinks: T5 was built exactly to compare pretraining objectives, architectures and transfer approaches under one text-to-text framework ([Raffel et al. 2019](https://arxiv.org/abs/1910.10683)).

## 2. Foundation models

The term for the end state of this paradigm is **foundation model**: "models trained on broad data at scale and adaptable to a wide range of downstream tasks" ([Bommasani et al. 2021](https://arxiv.org/abs/2108.07258)). Three words in that report do most of the work:

- **Emergence**: capabilities appear at scale that smaller models do not have, so behaviour is hard to predict by extrapolation. Wei et al. (2022) define an ability as *emergent* if it is absent in smaller models and present in larger ones, and show these jumps cannot be predicted by extrapolating smaller-model performance ([Wei et al. 2022](https://arxiv.org/abs/2206.07682)).
- **Homogenization**: almost everything is built on the same handful of base models, which is powerful leverage but means the defects of the base are inherited by every downstream model ([Bommasani et al. 2021](https://arxiv.org/abs/2108.07258)).
- **Adaptation is the product**: the pretrained model is "critically central yet incomplete" ([Bommasani et al. 2021](https://arxiv.org/abs/2108.07258)).

Concrete scale markers: BERT-base has 110M parameters and BERT-large 340M ([Devlin et al. 2018](https://arxiv.org/abs/1810.04805)); GPT-3 has 175B, "10x more than any previous non-sparse language model" ([Brown et al. 2020](https://arxiv.org/abs/2005.14165)); CLIP was trained on 400M image-text pairs ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)); LLaMA-13B outperforms GPT-3 (175B) on most benchmarks, which is the point of a smaller model trained longer ([Touvron et al. 2023](https://arxiv.org/abs/2302.13971)).

The adaptation layer has its own lineage. **Instruction tuning** fine-tunes on many tasks described in words: FLAN takes a 137B model, tunes it on over 60 NLP tasks verbalized as instructions, and beats zero-shot GPT-3 (175B) on 20 of 25 tasks ([Wei et al. 2021](https://arxiv.org/abs/2109.01652)). **RLHF** fine-tunes on human preferences: InstructGPT's 1.3B model is preferred to the 175B GPT-3 despite having 100× fewer parameters ([Ouyang et al. 2022](https://arxiv.org/abs/2203.02155)).

The foundation-model framing matters for this topic because it moves the economic centre of gravity: pretraining is paid once by few actors, adaptation is paid by everyone, and the interesting engineering questions become about *how little you can change* (PEFT, topic 218), *how you avoid forgetting* (topic 217), and *how you compress* (topic 219).

## 3. Feature extraction (a frozen backbone)

**What it is.** Remove the classifier, treat the rest as a fixed function, and train a small head on its activations. CS231n states it precisely: take an ImageNet-pretrained ConvNet (1.2M images, 1000 categories), drop the last fully connected layer, and train a linear classifier on the remaining 4096-dimensional "CNN codes" (ReLU applied, as during pretraining) ([CS231n notes](https://cs231n.github.io/transfer-learning/)).

**Evidence that it is a strong baseline.** DeCAF showed that deep convolutional activations trained on a large fixed set of objects can be re-purposed to novel generic tasks, and compared different network levels as fixed features ([Donahue et al. 2013](https://arxiv.org/abs/1310.1531)). Razavian et al. then took OverFeat features and a linear SVM and reported results consistently superior to highly tuned state-of-the-art systems on all their visual classification tasks ([Razavian et al. 2014](https://arxiv.org/abs/1403.6382)). In the modern self-supervised setting, the same protocol is called **linear probing**: freeze the representation, train a linear classifier. A linear classifier on SimCLR features reaches 76.5% top-1, matching a supervised ResNet-50 ([Chen et al. 2020](https://arxiv.org/abs/2002.05709)); MoCo uses the identical frozen-features-then-linear-classifier protocol ([He et al. 2019](https://arxiv.org/abs/1911.05722)).

**How good are the features, really?** Kornblith et al. compared 16 classification networks on 12 datasets and found a strong correlation between ImageNet accuracy and transfer accuracy: $r = 0.99$ for fixed features, $r = 0.96$ for fine-tuned ([Kornblith et al. 2018](https://arxiv.org/abs/1805.08974)). Two warnings came with it: many common regularization tricks slightly improve ImageNet accuracy while producing *worse* penultimate features for transfer, and on two small fine-grained datasets ImageNet pretraining gave minimal benefit. So "better on the source benchmark" is a good but imperfect proxy for "better to transfer".

**When to freeze.** The CS231n decision table is still the clearest summary: small and similar target → linear classifier on the codes; large and similar → fine-tune through the network; small and very different → linear classifier from an *earlier* layer; large and very different → train from scratch, though initialization from pretrained weights often still helps ([CS231n notes](https://cs231n.github.io/transfer-learning/)). Freezing is also the honest way to measure a representation (probing), which is why it survives as an evaluation protocol long after it stopped being the default for deployment.

**Caveats.** Which layer you tap matters (Yosinski et al.: generality fades with depth), the pooling choice matters (last token vs mean vs max), and a strong head can hide how weak the features are.

## 4. Fine-tuning

**What it is.** Continue backpropagation into the pretrained weights, usually with a smaller learning rate for them than for the new head. You can fine-tune all layers or keep the early ones fixed ([CS231n notes](https://cs231n.github.io/transfer-learning/)).

**Evidence.** Fine-tuned ImageNet models transfer with $r = 0.96$ against ImageNet accuracy ([Kornblith et al. 2018](https://arxiv.org/abs/1805.08974)); BERT fine-tunes with one extra layer ([Devlin et al. 2018](https://arxiv.org/abs/1810.04805)); T5 systematically compares full fine-tuning against other transfer approaches ([Raffel et al. 2019](https://arxiv.org/abs/1910.10683)). In-distribution, fine-tuning usually beats a linear probe. Out of distribution, it can lose: across 10 shift datasets, fine-tuning had on average 2% higher in-distribution accuracy but 7% lower out-of-distribution accuracy than linear probing ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)).

**It is brittle.** Dodge et al. fine-tuned BERT hundreds of times per GLUE dataset while varying only the seed (2,100 trials released) and found substantial spread; weight initialization and data order contribute comparably, many runs on small datasets diverge partway, and early stopping is the practical fix ([Dodge et al. 2020](https://arxiv.org/abs/2002.06305)). Mosbach et al. tested the two usual explanations and rejected both: the instability is not catastrophic forgetting and not simply the small dataset size, but optimization difficulty with vanishing gradients; a simple, strong baseline removes much of it ([Mosbach et al. 2020](https://arxiv.org/abs/2006.04884)). Zhang et al. point at a non-standard optimizer with biased gradient estimates, the limited applicability of parts of BERT to downstream tasks, and the habit of using a fixed small number of iterations; they propose re-initializing lower layers and early stopping ([Zhang et al. 2020](https://arxiv.org/abs/2006.05987)).

**What fine-tuning is actually doing.** BitFit trains only the bias terms and is competitive with full fine-tuning on small-to-medium data, which supports the hypothesis that fine-tuning mostly *exposes* knowledge already induced by language-model training rather than learning new task-specific linguistic knowledge ([Ben Zaken et al. 2021](https://arxiv.org/abs/2106.10199)). That is a useful mental model: you are not teaching from scratch, you are steering.

**The cost that created PEFT.** Full fine-tuning keeps a full copy of the model per task, plus gradients and optimizer state. Adapters add 3.6% of the parameters and land within 0.4% of full fine-tuning on GLUE ([Houlsby et al. 2019](https://arxiv.org/abs/1902.00751)); prefix tuning learns 0.1% of the parameters and matches fine-tuning with full data ([Li & Liang 2021](https://arxiv.org/abs/2101.00190)); LoRA cuts trainable parameters by 10,000× and GPU memory by 3× versus fine-tuning GPT-3 175B with Adam ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)); QLoRA fine-tunes a 65B model on a single 48GB GPU in 24 hours ([Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)). The PEFT lineage is topic 218; here it is enough to see it as "fine-tuning with a much smaller update set".

## 5. Conservative adaptation

**The problem.** At step 0 the new head is random, so its gradient is large and its loss is high. If the backbone moves at the same time, the pretrained features are distorted before the head means anything. Kumar et al. prove this in an overparameterized two-layer linear network and measure it: fine-tuning with a fixed or random head changes the lower layers while learning the head ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)).

**The tools** (all of them keep the solution near the pretrained one):

- **Gradual unfreezing**: unfreeze the last layer first, train it for an epoch, then the next, until all are unfrozen ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146)).
- **L2-SP**: add an L2 penalty pulling weights toward the pretrained values, i.e. an explicit inductive bias toward the initial model ([Li et al. 2018](https://arxiv.org/abs/1802.01483)).
- **Mixout**: stochastically mix the current parameters with the pretrained ones, so the regularization strength adapts along the trajectory ([Lee et al. 2020](https://arxiv.org/abs/1909.11299)).
- **LP-FT**: linear probe first, then fine-tune. It beats both extremes: about 1% better in-distribution and 10% better out-of-distribution than full fine-tuning on the 10 shift datasets ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054)).
- **WiSE-FT**: average the zero-shot and fine-tuned weights. It improves accuracy under distribution shift by 4–6 percentage points over prior work while adding 1.6 points on ImageNet ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)).
- **Model soups**: average the weights of several models fine-tuned with different hyperparameters. No extra inference cost; the resulting ViT-G reached 90.94% top-1 on ImageNet ([Wortsman et al. 2022](https://arxiv.org/abs/2203.05482)).
- **Surgical fine-tuning**: tune only a contiguous subset of layers. It matches or beats full fine-tuning, and *which* subset depends on the shift: for image corruptions, tuning the first few layers works best ([Lee et al. 2023](https://arxiv.org/abs/2210.11466)).
- **Early stopping** and **smaller learning rates for the backbone** ([Dodge et al. 2020](https://arxiv.org/abs/2002.06305); [CS231n notes](https://cs231n.github.io/transfer-learning/)).

**Why it is not just "train less".** The intrinsic-dimensionality result explains why a tiny subspace can be enough: optimizing only 200 trainable parameters randomly projected into the full space gets a RoBERTa model to 90% of full fine-tuning performance on MRPC, pretraining lowers the intrinsic dimension, and larger models tend to have lower intrinsic dimension ([Aghajanyan et al. 2020](https://arxiv.org/abs/2012.13255)). Conservative adaptation is the empirical version of that: stay in the low-dimensional neighbourhood where the pretrained solution lives, and you keep both its accuracy and its robustness.

## 6. Discriminative learning rates

**The idea.** Give each layer (or block) its own learning rate, smaller as you go down the stack:

$$\theta^{l}_{t} = \theta^{l}_{t-1} - \eta^{l}\,\nabla_{\theta^{l}} J(\theta)$$

This is ULMFiT's *discriminative fine-tuning*: "as different layers capture different types of information, they should be fine-tuned to different extents" ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146)). Their recipe: tune the top-layer rate $\eta^{L}$, then set $\eta^{l-1} = \eta^{l}/2.6$ for lower layers. The 2.6 is empirical, not derived. They pair it with **slanted triangular learning rates** (linear warm-up then linear decay; in their setup `cut_frac = 0.1`, `ratio = 32`, `η_max = 0.01`) ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146)).

**In the Transformer era** the same knob is called layer-wise learning-rate decay: $\eta^{l} = \eta^{L}\cdot \text{decay}^{\,L-l}$. ELECTRA's fine-tuning hyperparameters use decay 0.8 for Base and Small, 0.9 for Large ([Clark et al. 2020](https://arxiv.org/abs/2003.10555), Table 7). In vision, CS231n's advice is the same idea in two groups: a smaller rate for the fine-tuned ConvNet weights than for the newly initialized classifier, because the pretrained weights are already good and should not be distorted quickly ([CS231n notes](https://cs231n.github.io/transfer-learning/)).

**Why it works.** Three reasons that stack: lower layers hold more general features (Yosinski et al. 2014) and need less change; their gradients can be larger and noisier, so an equal nominal rate moves them further; and the head is the only part that *must* change a lot, since it starts random. With Adam, the per-parameter scaling already normalizes gradient magnitude, so the layer ratio acts as a prior on how far each layer is allowed to move.

**In practice.** Build parameter groups (one per block), tune the top rate and the decay on validation, and combine with warm-up plus decay rather than a constant rate. The ratio interacts with weight decay and with the number of epochs; a too-steep ladder is indistinguishable from freezing.

## 7. Domain adaptation

**Setup.** Labelled source data, unlabelled (or few-label) target data, the same label space, different joint distributions. The three shifts to name are (Kouw & Loog 2019): **prior shift** $P(Y)$, **covariate shift** $P(X)$, **concept shift** $P(Y\mid X)$ ([Kouw & Loog 2019](https://arxiv.org/abs/1812.11806)).

**The theory.** The target risk is bounded by the source risk plus a complexity term plus a divergence between the two domains plus $\lambda$, the error of the ideal joint hypothesis:

$$R_T(\eta) \;\le\; R_S(\eta) \;+\; \sqrt{\tfrac{4}{n}\left(d\log\tfrac{2en}{d}+\log\tfrac{4}{\delta}\right)} \;+\; \hat{d}_{\mathcal H\Delta\mathcal H}(S,T) \;+\; \lambda$$

Theorem 2 of DANN restates exactly this bound (Ben-David et al. 2006, in [Ganin et al. 2016](https://arxiv.org/abs/1505.07818)). The middle term is the one adaptation can shrink; $\lambda$ is irreducible when the domains genuinely disagree about labels.

<figure class="dg">
<svg viewBox="0 0 480 292" role="img" aria-label="Top: the target error as a bar of three parts, source risk plus divergence plus lambda. Under each: what you measure, what you minimize, what you cannot remove. Bottom: five adaptation tools in two rows: reweight, align with MMD or CORAL, adversarial DANN, augment features, self-train.">
<text class="h" x="20" y="22">Why adaptation can work</text>
<text class="s m" x="20" y="54">target error is bounded by the sum of</text>
<rect class="bx" x="20" y="66" width="150" height="30" rx="4"/>
<text class="s" x="95" y="86" text-anchor="middle">source risk</text>
<text x="180" y="86" text-anchor="middle">+</text>
<rect class="bxa" x="200" y="66" width="130" height="30" rx="4"/>
<text class="s" x="265" y="86" text-anchor="middle">divergence</text>
<text x="340" y="86" text-anchor="middle">+</text>
<rect class="bxw" x="350" y="66" width="80" height="30" rx="4"/>
<text class="s" x="390" y="86" text-anchor="middle">λ</text>
<text class="s m" x="95" y="114" text-anchor="middle">measured on source</text>
<text class="s m" x="265" y="114" text-anchor="middle">minimized by adaptation</text>
<text class="s m" x="390" y="114" text-anchor="middle">irreducible</text>
<text class="s m" x="20" y="136">λ = error of the ideal joint hypothesis; bound from Ben-David et al., restated in DANN</text>
<text class="h" x="20" y="168">The tools</text>
<rect class="bx" x="20" y="180" width="130" height="40" rx="6"/>
<text class="s" x="85" y="196" text-anchor="middle">reweight</text>
<text class="s m" x="85" y="212" text-anchor="middle">importance weights</text>
<rect class="bx" x="170" y="180" width="130" height="40" rx="6"/>
<text class="s" x="235" y="196" text-anchor="middle">align</text>
<text class="s m" x="235" y="212" text-anchor="middle">MMD · CORAL</text>
<rect class="bx" x="320" y="180" width="130" height="40" rx="6"/>
<text class="s" x="385" y="196" text-anchor="middle">adversarial</text>
<text class="s m" x="385" y="212" text-anchor="middle">DANN</text>
<rect class="bx" x="95" y="234" width="130" height="40" rx="6"/>
<text class="s" x="160" y="250" text-anchor="middle">augment</text>
<text class="s m" x="160" y="266" text-anchor="middle">domain-specific copies</text>
<rect class="bx" x="245" y="234" width="130" height="40" rx="6"/>
<text class="s" x="310" y="250" text-anchor="middle">self-train</text>
<text class="s m" x="310" y="266" text-anchor="middle">pseudo-labels</text>
</svg>
<figcaption>The bound has one part you measure, one you can shrink and one you cannot; the methods below attack the middle part from different angles.</figcaption>
</figure>

**The methods**, following Kouw & Loog's categories ([Kouw & Loog 2019](https://arxiv.org/abs/1812.11806)):

- **Importance weighting**: reweight source samples so the weighted source looks like the target.
- **Subspace mapping / statistic alignment**: CORAL aligns the second-order statistics of source and target with a linear transform, in "four lines of Matlab", without target labels ([Sun et al. 2016](https://arxiv.org/abs/1511.05547)); Deep CORAL does it on layer activations ([Sun & Saenko 2016](https://arxiv.org/abs/1607.01719)).
- **Domain-invariant representations**: DAN embeds the task-specific layers in an RKHS and matches mean embeddings with multi-kernel MMD ([Long et al. 2015](https://arxiv.org/abs/1502.02791)). DANN adds a domain classifier and a gradient-reversal layer, so the feature extractor is trained to maximize the domain classifier's loss while the classifier minimizes its own: this directly optimizes the $\mathcal H$-divergence term ([Ganin et al. 2016](https://arxiv.org/abs/1505.07818)). CDAN conditions the adversarial game on the classifier's predictions, with multilinear and entropy conditioning ([Long et al. 2018](https://arxiv.org/abs/1705.10667)).
- **Feature augmentation**: Daumé's "frustratingly easy" trick copies the features once per domain (a preprocessing step, "10 lines of Perl"), and beat the state of the art on a range of datasets ([Daumé 2007](https://arxiv.org/abs/0907.1815)).
- **Self-training**: PET turns a task into cloze-style phrases, uses the pretrained LM to assign soft labels to unlabelled data, then trains a standard supervised model on the result ([Schick & Schütze 2020](https://arxiv.org/abs/2001.07676)).
- **Pretraining as adaptation**: CLIP's text encoder turns any label set into a task, which is why it transfers zero-shot to over 30 datasets ([Radford et al. 2021](https://arxiv.org/abs/2103.00020)).

**Reality check.** Classic unsupervised DA benchmarks are small and the target labels are used only for evaluation. When a few target labels exist, semi-supervised DA or plain fine-tuning usually wins, and when the shift is large the bound's $\lambda$ term is what actually hurts, which no alignment loss can fix.

## 8. Few-shot learning

**Setup.** $N$-way $K$-shot: a support set with $N$ classes and $K$ examples each, and a query set to classify ([Finn et al. 2017](https://arxiv.org/abs/1703.03400) uses "N-way, K-shot" and a batch of $N K$ examples for each gradient). Training is episodic: sample tasks, not examples. Zero-shot is $K=0$, with the class described some other way (text, attributes).

**Four families:**

1. **Metric-based.** Matching Networks learn a network that maps a small labelled support set and a query to a label, with no fine-tuning to adapt to new classes; one-shot ImageNet went from 87.6% to 93.2%, Omniglot from 88.0% to 93.8% ([Vinyals et al. 2016](https://arxiv.org/abs/1606.04080)). Prototypical Networks compute a class prototype as the mean of the support embeddings and classify a query by distance to the nearest prototype, a simpler inductive bias that works better in the limited-data regime ([Snell et al. 2017](https://arxiv.org/abs/1703.05175)).
2. **Optimization-based / meta-learning.** MAML trains the parameters so that a few gradient steps on a new task give good generalization: it trains the model to be easy to fine-tune, and is model-agnostic ([Finn et al. 2017](https://arxiv.org/abs/1703.03400)).
3. **Pretrain and adapt without gradients.** GPT-3 does few-shot learning purely in context, with no gradient updates or fine-tuning, at 175B parameters ([Brown et al. 2020](https://arxiv.org/abs/2005.14165)). CLIP does zero-shot by matching images to text prompts and reaches 76.2% on ImageNet, about the accuracy of a supervised ResNet-50 ([Radford et al. 2021](https://arxiv.org/abs/2103.00020), Table 1).
4. **Small-set fine-tuning and prompting.** BiT with 10 examples per class reaches 76.8% on ILSVRC and 97.0% on CIFAR-10 ([Kolesnikov et al. 2019](https://arxiv.org/abs/1912.11370)). PET uses cloze-style patterns in the low-resource regime ([Schick & Schütze 2020](https://arxiv.org/abs/2001.07676)).

**The honest assessment.** Chen et al. compared representative few-shot methods and found that deeper backbones significantly reduce the differences between them, that a modified baseline is competitive with the state of the art, and that in a realistic cross-domain setting a baseline with standard fine-tuning compares favourably against the meta-learning methods ([Chen et al. 2019](https://arxiv.org/abs/1904.04232)). Meta-Dataset made the benchmark harder by mixing many datasets with different domains and class counts ([Triantafillou et al. 2019](https://arxiv.org/abs/1903.03096)). The lesson: few-shot is not a different kind of learning from transfer; it is transfer with a tiny labelled target set, sometimes with a task distribution to meta-train on, and the pretrained representation does most of the work.

## Choosing a strategy

| Target labels | Target similar to source? | Default |
| --- | --- | --- |
| many | yes | full fine-tune (with early stopping, several seeds) |
| many | no | full fine-tune or continued pretraining on target data |
| few | yes | linear probe first, then conservative fine-tune (LP-FT) |
| few | no | earlier-layer features, domain adaptation, or more pretraining |
| many tasks | any | PEFT (topic 218) |
| none | any | zero-shot / prompting |

## Pitfalls

- **Leaking the test distribution.** Unlabelled target data is often test data. Adapting on it is transductive, and reporting accuracy on the same data is leakage.
- **Judging by in-distribution accuracy.** Fine-tuning can win ID and lose OOD ([Kumar et al. 2022](https://arxiv.org/abs/2202.10054); [Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)).
- **One seed.** Fine-tuning variance is large ([Dodge et al. 2020](https://arxiv.org/abs/2002.06305)).
- **Forgetting.** Aggressive fine-tuning overwrites the source skills ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146) observed the error rising after early epochs with plain fine-tuning); the continual-learning fixes are topic 217.
- **Freezing the wrong thing.** Splitting between co-adapted layers can hurt more than the layer specialization does ([Yosinski et al. 2014](https://arxiv.org/abs/1411.1792)).
- **A learning rate that is right for the head and wrong for the backbone** ([CS231n notes](https://cs231n.github.io/transfer-learning/)).
- **Assuming bigger source model = better transfer.** Not always ([Kornblith et al. 2018](https://arxiv.org/abs/1805.08974); [Hendrycks et al. 2020](https://arxiv.org/abs/2004.06100) found larger models are not necessarily more robust, and distillation can be harmful).

## Recall

1. Why can you usually freeze the first layers and fine-tune the last ones?
2. What is the difference between feature extraction, fine-tuning and PEFT?
3. Why do discriminative learning rates give lower layers a smaller step?
4. What are the three conceptual terms of the domain-adaptation bound?
5. What is an $N$-way $K$-shot episode?
6. When does transfer learning hurt?

<details><summary>Answers</summary>

1. Early layers learn general features (edges, colour blobs) that many tasks share, while later layers become specific to the source task ([Yosinski et al. 2014](https://arxiv.org/abs/1411.1792)).
2. Feature extraction trains only a head on frozen activations; fine-tuning updates the pretrained weights too; PEFT updates a small inserted or selected set of parameters while leaving the rest frozen.
3. Lower layers hold more general information and need less change; their gradients can be larger, so the same nominal rate would move them further ([Howard & Ruder 2018](https://arxiv.org/abs/1801.06146); [Clark et al. 2020](https://arxiv.org/abs/2003.10555)).
4. Source risk, the divergence between source and target, and $\lambda$, the error of the ideal joint hypothesis ([Ganin et al. 2016](https://arxiv.org/abs/1505.07818), Theorem 2).
5. A task with $N$ classes and $K$ labelled examples per class in the support set, plus a query set; training samples tasks, not examples ([Finn et al. 2017](https://arxiv.org/abs/1703.03400)).
6. On negative transfer: when the source and target are weakly related, the transferred knowledge can reduce target performance ([Zhuang et al. 2020](https://arxiv.org/abs/1911.02685)).

</details>

## Related on BackpropBytes

- [05 Deep Learning](../parts/05-deep-learning.html)
- [Nice to know: Training Deep Networks](../notes/training-deep-networks-nice-to-know-training-deep-networks.html)
- [05 Deep Learning · Full syllabus](../syllabus/05-deep-learning.html)

## Sources

- Pan & Yang (2010), *A Survey on Transfer Learning*, IEEE TKDE.
- Zhuang et al. (2020), *A Comprehensive Survey on Transfer Learning*: https://arxiv.org/abs/1911.02685
- Yosinski et al. (2014), *How transferable are features in deep neural networks?*: https://arxiv.org/abs/1411.1792
- Donahue et al. (2013), *DeCAF*: https://arxiv.org/abs/1310.1531
- Razavian et al. (2014), *CNN Features off-the-shelf*: https://arxiv.org/abs/1403.6382
- Kornblith et al. (2018), *Do Better ImageNet Models Transfer Better?*: https://arxiv.org/abs/1805.08974
- CS231n, *Transfer Learning* notes: https://cs231n.github.io/transfer-learning/
- Devlin et al. (2018), *BERT*: https://arxiv.org/abs/1810.04805
- Raffel et al. (2019), *T5*: https://arxiv.org/abs/1910.10683
- Howard & Ruder (2018), *ULMFiT*: https://arxiv.org/abs/1801.06146
- Hernandez et al. (2021), *Scaling Laws for Transfer*: https://arxiv.org/abs/2102.01293
- Bommasani et al. (2021), *On the Opportunities and Risks of Foundation Models*: https://arxiv.org/abs/2108.07258
- Wei et al. (2022), *Emergent Abilities of Large Language Models*: https://arxiv.org/abs/2206.07682
- Brown et al. (2020), *Language Models are Few-Shot Learners*: https://arxiv.org/abs/2005.14165
- Radford et al. (2021), *CLIP*: https://arxiv.org/abs/2103.00020
- Touvron et al. (2023), *LLaMA*: https://arxiv.org/abs/2302.13971
- Wei et al. (2021), *FLAN*: https://arxiv.org/abs/2109.01652
- Ouyang et al. (2022), *InstructGPT*: https://arxiv.org/abs/2203.02155
- Chen et al. (2020), *SimCLR*: https://arxiv.org/abs/2002.05709
- He et al. (2019), *MoCo*: https://arxiv.org/abs/1911.05722
- Kumar et al. (2022), *Fine-Tuning can Distort Pretrained Features (LP-FT)*: https://arxiv.org/abs/2202.10054
- Wortsman et al. (2022), *Robust fine-tuning of zero-shot models (WiSE-FT)*: https://arxiv.org/abs/2109.01903
- Wortsman et al. (2022), *Model soups*: https://arxiv.org/abs/2203.05482
- Li et al. (2018), *Explicit Inductive Bias for Transfer Learning (L2-SP)*: https://arxiv.org/abs/1802.01483
- Lee et al. (2020), *Mixout*: https://arxiv.org/abs/1909.11299
- Lee et al. (2023), *Surgical Fine-Tuning*: https://arxiv.org/abs/2210.11466
- Aghajanyan et al. (2020), *Intrinsic Dimensionality*: https://arxiv.org/abs/2012.13255
- Clark et al. (2020), *ELECTRA*: https://arxiv.org/abs/2003.10555
- Dodge et al. (2020), *Fine-Tuning Pretrained Language Models*: https://arxiv.org/abs/2002.06305
- Mosbach et al. (2020), *On the Stability of Fine-tuning BERT*: https://arxiv.org/abs/2006.04884
- Zhang et al. (2020), *Revisiting Few-sample BERT Fine-tuning*: https://arxiv.org/abs/2006.05987
- Ben Zaken et al. (2021), *BitFit*: https://arxiv.org/abs/2106.10199
- Houlsby et al. (2019), *Parameter-Efficient Transfer Learning for NLP*: https://arxiv.org/abs/1902.00751
- Li & Liang (2021), *Prefix-Tuning*: https://arxiv.org/abs/2101.00190
- Hu et al. (2021), *LoRA*: https://arxiv.org/abs/2106.09685
- Dettmers et al. (2023), *QLoRA*: https://arxiv.org/abs/2305.14314
- Kouw & Loog (2019), *An introduction to domain adaptation and transfer learning*: https://arxiv.org/abs/1812.11806
- Ganin et al. (2016), *Domain-Adversarial Training of Neural Networks (DANN)*: https://arxiv.org/abs/1505.07818
- Sun et al. (2016), *Return of Frustratingly Easy Domain Adaptation (CORAL)*: https://arxiv.org/abs/1511.05547
- Sun & Saenko (2016), *Deep CORAL*: https://arxiv.org/abs/1607.01719
- Long et al. (2015), *Learning Transferable Features with Deep Adaptation Networks (DAN)*: https://arxiv.org/abs/1502.02791
- Long et al. (2018), *Conditional Adversarial Domain Adaptation (CDAN)*: https://arxiv.org/abs/1705.10667
- Daumé (2007), *Frustratingly Easy Domain Adaptation*: https://arxiv.org/abs/0907.1815
- Schick & Schütze (2020), *Exploiting Cloze Questions (PET)*: https://arxiv.org/abs/2001.07676
- Vinyals et al. (2016), *Matching Networks for One Shot Learning*: https://arxiv.org/abs/1606.04080
- Snell et al. (2017), *Prototypical Networks for Few-shot Learning*: https://arxiv.org/abs/1703.05175
- Finn et al. (2017), *Model-Agnostic Meta-Learning (MAML)*: https://arxiv.org/abs/1703.03400
- Kolesnikov et al. (2019), *Big Transfer (BiT)*: https://arxiv.org/abs/1912.11370
- Chen et al. (2019), *A Closer Look at Few-shot Classification*: https://arxiv.org/abs/1904.04232
- Triantafillou et al. (2019), *Meta-Dataset*: https://arxiv.org/abs/1903.03096
- Hendrycks et al. (2020), *Pretrained Transformers Improve Out-of-Distribution Robustness*: https://arxiv.org/abs/2004.06100
