# 217 — Continual learning (fighting catastrophic forgetting)

**Part:** 05 Deep Learning > Training Lifecycle & Reuse — Checkpoints, Curricula, Transfer, PEFT, Distillation > Continual learning (fighting catastrophic forgetting)
**Status:** done
**Started:** 2026-12-21
**Method:** primary papers (arXiv) -> cross-check with surveys -> write

## What we are looking at

**Continual learning (CL)** is training one model on a *sequence* of tasks or data distributions instead of one fixed dataset, and keeping what it learned earlier. The failure it fights is **catastrophic forgetting**: after training on task B, the network's accuracy on task A collapses.

The effect is old and well documented. McCloskey & Cohen (1989) showed that connectionist networks lose previously learned associations when trained on new ones; French's 1999 review in *Trends in Cognitive Sciences* named the phenomenon *catastrophic forgetting in connectionist networks*; Goodfellow et al. (2013) confirmed it across modern gradient-based optimizers and activation functions [arXiv:1312.6211](https://arxiv.org/abs/1312.6211). Parisi et al.'s review calls it "catastrophic forgetting or interference" and links it to the biological need for both stability and plasticity [arXiv:1802.07569](https://arxiv.org/abs/1802.07569).

The literature usually splits methods into four families: **replay** (rehearsal), **regularization**, **architecture** (including **masking**), and **hybrid** combinations. De Lange et al.'s TPAMI survey compares 11 methods and 4 baselines under one protocol [arXiv:1909.08383](https://arxiv.org/abs/1909.08383); Wang et al.'s survey frames the whole field as a stability-plasticity trade-off plus intra/inter-task generalization under a resource budget [arXiv:2302.00487](https://arxiv.org/abs/2302.00487).

<figure class="dg">
<svg viewBox="0 0 400 330" role="img" aria-label="Four stacked rows, one per family of continual-learning methods: replay, regularization, architecture and hybrid, each with its one-line strategy and example methods.">
<text class="h" x="16" y="22">Four families of continual-learning methods</text>
<rect class="bx" x="16" y="38" width="368" height="66" rx="6"/>
<text class="h ac" x="30" y="60">Replay</text>
<text class="s" x="30" y="80">keep a few old samples</text>
<text class="s mono m" x="30" y="96">ER · MIR · DER++ · iCaRL</text>
<rect class="bx" x="16" y="110" width="368" height="66" rx="6"/>
<text class="h ac" x="30" y="132">Regularization</text>
<text class="s" x="30" y="152">make key weights stiff</text>
<text class="s mono m" x="30" y="168">EWC · SI · MAS · LwF</text>
<rect class="bx" x="16" y="182" width="368" height="66" rx="6"/>
<text class="h ac" x="30" y="204">Architecture</text>
<text class="s" x="30" y="224">give each task its own parts</text>
<text class="s mono m" x="30" y="240">PNN · PackNet · HAT · SupSup</text>
<rect class="bx" x="16" y="254" width="368" height="66" rx="6"/>
<text class="h ac" x="30" y="276">Hybrid</text>
<text class="s" x="30" y="296">replay + distillation + fixes</text>
<text class="s mono m" x="30" y="312">iCaRL · DER++ · BiC</text>
</svg>
<figcaption>The four families differ in what they spend: data memory (replay), capacity (architecture), or a penalty on weights (regularization); hybrids mix them.</figcaption>
</figure>

## The core idea: stability vs plasticity

A network has one set of weights and two demands on it:

- **Stability** — keep the weights that encode old tasks.
- **Plasticity** — move the weights enough to fit the new task.

Plain SGD satisfies the second and ignores the first. The trade-off is unavoidable when tasks share parameters: any method must decide *which* weights may move. That single decision explains the families:

- Replay: move anything, but show old data again so the loss still "sees" it.
- Regularization: move less on weights that mattered before.
- Architecture/masking: move only weights that belong to the new task.

## The three scenarios (decide this first)

van de Ven & Tolias's *Three scenarios for continual learning* is the reference taxonomy [arXiv:1904.07734](https://arxiv.org/abs/1904.07734). It classifies a setting by "whether at test time task identity is provided and — in case it is not — whether it must be inferred":

| Scenario | Task identity at train | Task identity at test | Example |
|---|---|---|---|
| **Task-IL** (task-incremental) | yes | yes | multi-head network, one head per task |
| **Domain-IL** (domain-incremental) | yes | no | permuted MNIST: same labels, shifted inputs |
| **Class-IL** (class-incremental) | yes | no | new classes arrive; must tell all classes apart |

The paper's headline finding still drives the field: under split and permuted MNIST, **regularization approaches such as EWC fail in Class-IL, and replaying previous experiences seems required** [arXiv:1904.07734](https://arxiv.org/abs/1904.07734). Task identity is what makes the difference: a task-aware method can use a separate head or mask, while Class-IL forces one classifier to compare new classes against all old ones.

A later refinement (van de Ven, Tuytelaars & Tolias, *Three types of incremental learning*, Nature Machine Intelligence, 2022) adds the same distinction and treats context-dependent learning explicitly. The practical rule is unchanged: **report which scenario you are in, because the same method can look great in Task-IL and useless in Class-IL.**

## Task-incremental learning

Task-IL is the easiest setting because the model knows which task a test input belongs to. It may use a separate head per task, a separate mask per task, or a task embedding. Methods that look weak elsewhere work here:

- **Multi-head fine-tuning**: share the trunk, one classifier head per task. Forgetting in the trunk still happens, but the old head is untouched.
- **EWC** [arXiv:1612.00796](https://arxiv.org/abs/1612.00796), **HAT** [arXiv:1801.01423](https://arxiv.org/abs/1801.01423), **SupSup** [arXiv:2006.14769](https://arxiv.org/abs/2006.14769), **PackNet** [arXiv:1711.05769](https://arxiv.org/abs/1711.05769), **progressive networks** [arXiv:1606.04671](https://arxiv.org/abs/1606.04671).
- **Hypernetworks** that generate weights from a task embedding [arXiv:1906.00695](https://arxiv.org/abs/1906.00695).

The catch: Task-IL can hide the real problem. If your app gets no task id at inference, your Task-IL number is not evidence. Class-IL and Domain-IL are the honest tests for a single deployed classifier.

## Why forgetting happens: interference in one equation

Take task A, then task B, and update with B's loss only:

```
θ ← θ − η ∇L_B(θ)
```

The first-order change in A's loss is:

```
ΔL_A ≈ −η ∇L_A(θ)ᵀ ∇L_B(θ)
```

If the two gradients point in opposite directions (negative inner product), A's loss **increases** on every B step. Forgetting is not a mystery: it is the overlap between the updates the two tasks want.

Near A's optimum, A's loss is a quadratic bowl with curvature given by its Hessian:

```
L_A(θ) ≈ L_A(θ*_A) + ½ (θ − θ*_A)ᵀ H_A (θ − θ*_A)
```

For a probabilistic model trained with log-likelihood, the Fisher information `F` equals the expected Hessian at the optimum. EWC literally replaces `H_A` with the diagonal Fisher and adds the bowl as a penalty: stay in the low-curvature directions (cheap for A), move in the high-curvature ones (expensive). That is the whole idea in one line.

<figure class="dg">
<svg viewBox="0 0 400 260" role="img" aria-label="One-dimensional sketch. The old task A has a loss bowl with its minimum at theta star A. The new task B has a bowl further right. A dashed EWC penalty centered on theta star A pulls the solution back, so the combined optimum lands between the two minima, near A.">
<path class="ln" d="M40,210 H380"/>
<path class="ln" d="M40,210 V40"/>
<text class="s m" x="380" y="228" text-anchor="end">parameter θ</text>
<text class="s m" x="44" y="34">loss</text>
<path class="la" d="M50,80 Q140,290 230,80"/>
<path class="lo" d="M220,80 Q300,290 380,80"/>
<path class="ln dash" d="M50,100 Q140,195 230,100"/>
<path class="gr dash" d="M140,210 V70"/>
<text class="s mono m" x="140" y="60" text-anchor="middle">θ*_A</text>
<circle class="fa" cx="190" cy="170" r="4"/>
<text class="s ac" x="198" y="164">EWC optimum</text>
<text class="s m" x="140" y="204" text-anchor="middle">A</text>
<text class="s m" x="300" y="204" text-anchor="middle">B</text>
<path class="la" d="M40,245 H70"/>
<text class="s" x="76" y="249">old task A</text>
<path class="lo" d="M160,245 H190"/>
<text class="s" x="196" y="249">new task B</text>
<path class="ln dash" d="M280,245 H310"/>
<text class="s" x="316" y="249">EWC penalty</text>
</svg>
<figcaption>EWC adds a quadratic penalty shaped like task A's loss bowl; the new optimum sits between B's minimum and A's, nearer A when λ is large.</figcaption>
</figure>

Two more failure modes sit beside interference:

- **Classifier bias.** In Class-IL the last layer drifts toward the newest classes because their data dominate the last epochs. BiC corrects it with a two-parameter linear model on a balanced validation set and reported +11.1% on ImageNet and +13.2% on MS-Celeb-1M over the prior state of the art [arXiv:1905.13260](https://arxiv.org/abs/1905.13260).
- **Loss of plasticity.** After thousands of tasks a network may stop being able to learn at all, even with replay: on an ImageNet task sequence, binary classification dropped from 89% on an early task to 77% (about linear-network level) on task 2000. L2 regularization plus weight perturbation eased it, and *continual backpropagation* (re-initializing rarely used units) maintained plasticity [arXiv:2306.13812](https://arxiv.org/abs/2306.13812).

## Replay methods

Replay (rehearsal) stores a small sample of old data and trains on it together with the new data. It is the simplest family and usually the strongest.

**Experience replay (ER).** Rolnick et al. keep a buffer of all past events, mix on-policy and off-policy learning, and use behavioral cloning on replayed actions. They assume **no task boundaries** and still "substantially reduce catastrophic forgetting in both Atari and DMLab domains, even matching the performance of methods that require task identities". They also report that random discarding from a bounded buffer performs almost as well as an unbounded one [arXiv:1811.11682](https://arxiv.org/abs/1811.11682).

**Which samples to keep.** Reservoir sampling gives a uniform-ish sample of the stream; ring buffers keep the most recent; class-balanced buffers keep every class; iCaRL uses *herding*, greedily picking exemplars so the running exemplar mean stays close to the class mean [arXiv:1611.07725](https://arxiv.org/abs/1611.07725).

**Which samples to replay.** MIR retrieves the samples "whose prediction will be most negatively impacted by the foreseen parameters update", measured by the loss increase after a virtual update. It gives "consistent gains in performance and greatly reduced forgetting" for both generative and experience replay [arXiv:1908.04742](https://arxiv.org/abs/1908.04742).

**Gradient constraints.** GEM stores an episodic memory and solves a quadratic program so that the new update does not increase any old task's loss; A-GEM replaces the per-task constraints with one average-gradient constraint, which is "almost as computationally and memory efficient as EWC" while matching or beating GEM [arXiv:1706.08840](https://arxiv.org/abs/1706.08840), [arXiv:1812.00420](https://arxiv.org/abs/1812.00420).

**Logit replay.** DER++ stores past *logits* as well as labels and matches them with an MSE term, plus cross-entropy on stored labels. It is a strong, simple baseline for *general* CL where task boundaries blur [arXiv:2004.07211](https://arxiv.org/abs/2004.07211).

**Generative replay.** Instead of storing data, train a generator and replay generated old samples: Deep Generative Replay pairs a generator with a solver [arXiv:1705.08690](https://arxiv.org/abs/1705.08690); LAMOL does it for language tasks by having the model generate pseudo-samples of previous tasks [arXiv:1909.03329](https://arxiv.org/abs/1909.03329). It avoids storing raw data, but costs a model and accumulates generation drift.

<figure class="dg">
<svg viewBox="0 0 400 310" role="img" aria-label="Replay data flow. A new batch and an old batch from the buffer are shuffled into one minibatch, passed through the model, and scored with cross-entropy on new data plus cross-entropy and distillation on replayed data; then the weights update and the new batch is pushed into the buffer.">
<rect class="bx" x="16" y="28" width="160" height="40" rx="6"/>
<text class="s" x="96" y="53" text-anchor="middle">new batch (task B)</text>
<rect class="bxa" x="224" y="28" width="160" height="40" rx="6"/>
<text class="s" x="304" y="53" text-anchor="middle">old batch from buffer</text>
<rect class="bx" x="16" y="104" width="368" height="40" rx="6"/>
<text class="s" x="200" y="129" text-anchor="middle">shuffle into one minibatch</text>
<rect class="bx" x="16" y="178" width="368" height="44" rx="6"/>
<text class="s" x="200" y="196" text-anchor="middle">forward + loss</text>
<text class="s mono m" x="200" y="213" text-anchor="middle">CE(new) + CE(replay) + KD(old logits)</text>
<rect class="bxo" x="16" y="252" width="368" height="40" rx="6"/>
<text class="s" x="200" y="277" text-anchor="middle">backprop, update θ, push new batch into buffer</text>
<path class="ln" d="M96,68 V104" marker-end="url(#r17a)"/>
<path class="ln" d="M304,68 V104" marker-end="url(#r17a)"/>
<path class="ln" d="M200,144 V178" marker-end="url(#r17a)"/>
<path class="ln" d="M200,222 V252" marker-end="url(#r17a)"/>
<defs><marker id="r17a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>The replay loop: every step mixes current data with a sample of the past, and the buffer is refreshed with the current batch.</figcaption>
</figure>

**Costs.** Replay stores data (privacy, legal, memory), and its compute grows with the replay ratio. With a fixed memory budget, the more tasks, the fewer samples each task keeps. That is why Class-IL methods that look good at 10 tasks can collapse at 100.

## Regularization methods

Regularization keeps the loss on the new task but adds a penalty for moving weights that mattered.

**LwF (Learning without Forgetting).** Train on new data only; add a distillation loss that matches the *old model's* softened outputs on the new inputs. No old data is stored. Li & Hoiem report it performs "similarly to multitask learning that uses original task data we assume unavailable" [arXiv:1606.09282](https://arxiv.org/abs/1606.09282).

**EWC (Elastic Weight Consolidation).** After task A, compute the diagonal Fisher `F_i` and keep `θ*_A`. Train on B with:

```
L(θ) = L_B(θ) + Σ_i (λ/2) F_i (θ_i − θ*_{A,i})²
```

`λ` sets how important the old task is relative to the new one. For a third task, the two quadratic penalties add into one. Kirkpatrick et al. demonstrate it on permuted-MNIST classification and several Atari games [arXiv:1612.00796](https://arxiv.org/abs/1612.00796). The Fisher is computed from first-order derivatives, is positive semi-definite, and approximates the Hessian near a minimum.

**SI (Synaptic Intelligence).** Online importance: during training, each synapse accumulates the product of its gradient and its parameter change along the trajectory, normalized by the path length. Parameters that took a long, consistent path to lower the loss become important, and the same quadratic penalty is applied. It needs no extra pass over old data [arXiv:1703.04200](https://arxiv.org/abs/1703.04200).

**MAS (Memory Aware Synapses).** Importance is the sensitivity of the learned *output* to each parameter, accumulated unsupervised over incoming data (no labels needed), then penalized. The paper also shows a connection between a local version and Hebb's rule [arXiv:1711.09601](https://arxiv.org/abs/1711.09601).

**RWalk.** Generalizes EWC++ (an efficient online EWC) and Path Integral from a KL-divergence perspective, and introduces two metrics, **forgetting** and **intransigence** [arXiv:1801.10112](https://arxiv.org/abs/1801.10112).

**GPM (Gradient Projection Memory).** A different constraint: after each task, take the SVD of the network's activations and store the subspace that mattered; for the next task, project the gradient orthogonal to it, so updates cannot overwrite the old representation. It needs no replay buffer and no quadratic penalty [arXiv:2103.09762](https://arxiv.org/abs/2103.09762).

**Shared limits.**

- One quadratic anchor per old task: memory is O(#tasks × #params) unless you merge them.
- `λ` is a blunt instrument: too large and the model cannot learn the new task (*intransigence*), too small and it forgets.
- Importance is estimated at the end of a task (EWC) or online (SI, MAS) and is noisy with a diagonal approximation.
- They need task identity for separate heads and, per van de Ven & Tolias, they mostly fail in Class-IL.

## Architecture methods

Architecture methods change the network so tasks use different parameters.

**Progressive networks (PNN).** Add a new column of layers for each task, with lateral connections to all previous columns. They are "immune to forgetting" and transfer via lateral connections, at the cost of parameters growing linearly with tasks [arXiv:1606.04671](https://arxiv.org/abs/1606.04671).

**PackNet.** Train a task, prune 50% or 75% of the *current task's* weights by magnitude, retrain, then freeze them; the freed capacity goes to the next task. Prior-task weights are never modified, so old accuracy is preserved by construction. Mallya & Lazebnik pack three fine-grained tasks into one ImageNet-trained VGG-16 with accuracies close to separate networks [arXiv:1711.05769](https://arxiv.org/abs/1711.05769).

**Hypernetworks.** A task embedding generates the target weights; only the generated weight realizations need to be remembered, and a simple regularizer keeps them. von Oswald et al. report long task sequences with memories kept in a compressive regime [arXiv:1906.00695](https://arxiv.org/abs/1906.00695).

**PEFT for pretrained models.** Adapters add small trainable modules per task: 3.6% of parameters per task and within 0.4% of full fine-tuning on GLUE [arXiv:1902.00751](https://arxiv.org/abs/1902.00751). Prompt methods (L2P, DualPrompt, CODA-Prompt) learn a prompt pool on a frozen ViT and select prompts per input, rehearsal-free [arXiv:2112.08654](https://arxiv.org/abs/2112.08654), [arXiv:2204.04799](https://arxiv.org/abs/2204.04799), [arXiv:2211.13218](https://arxiv.org/abs/2211.13218). CODA-Prompt learns prompt components with input-conditioned weights and reports up to +4.5% average accuracy over DualPrompt [arXiv:2211.13218](https://arxiv.org/abs/2211.13218).

**Costs.** Capacity grows with tasks (PNN), or is capped and order-dependent (PackNet), and inference usually needs the task id to pick the column/mask/adapter. In the foundation-model era the frozen backbone makes this family cheap again: adapters or prompts per task are small.

## Masking approaches

Masking is the sharpest form of architecture: keep one set of weights `W` and learn a mask `m_t` per task, so the task uses `W ⊙ m_t`.

**Piggyback** learns binary masks on top of a fixed, pretrained network, storing 1 bit per parameter per task, and reports performance comparable to dedicated fine-tuned networks without forgetting or task competition [arXiv:1801.06519](https://arxiv.org/abs/1801.06519).

**SupSup (Supermasks in Superposition)** uses a randomly initialized, *fixed* base network and finds a subnetwork (supermask) per task. If task identity is missing at test time, it infers the mask by gradient-based minimization of output entropy over a linear superposition of masks; "a single gradient step is often sufficient ... even among 2500 tasks". Masks can be stored as attractors in a fixed-size Hopfield network [arXiv:2006.14769](https://arxiv.org/abs/2006.14769).

**HAT (Hard Attention to the Task)** learns a sigmoid gate per layer and unit, conditioned on a task embedding, annealed to a near-step function. The gate is multiplied by the cumulative mask of previous tasks, and a sparsity penalty keeps each task's mask small. It reports cutting forgetting rates by 45% to 80% [arXiv:1801.01423](https://arxiv.org/abs/1801.01423).

<figure class="dg">
<svg viewBox="0 0 400 250" role="img" aria-label="Three rows of twelve weight slots, one row per task. Task A owns the first five, task B owns six in the middle, task C owns four near the end; unused cells are dashed.">
<text class="h" x="16" y="22">Masks over the same 12 weights</text>
<text class="s m" x="52" y="67" text-anchor="end">task A</text>
<rect class="bxa" x="60" y="50" width="26" height="24"/><rect class="bxa" x="86" y="50" width="26" height="24"/><rect class="bxa" x="112" y="50" width="26" height="24"/><rect class="bxa" x="138" y="50" width="26" height="24"/><rect class="bxa" x="164" y="50" width="26" height="24"/><rect class="bx dash" x="190" y="50" width="26" height="24"/><rect class="bx dash" x="216" y="50" width="26" height="24"/><rect class="bx dash" x="242" y="50" width="26" height="24"/><rect class="bx dash" x="268" y="50" width="26" height="24"/><rect class="bx dash" x="294" y="50" width="26" height="24"/><rect class="bx dash" x="320" y="50" width="26" height="24"/><rect class="bx dash" x="346" y="50" width="26" height="24"/>
<text class="s m" x="52" y="107" text-anchor="end">task B</text>
<rect class="bx" x="60" y="90" width="26" height="24"/><rect class="bx" x="86" y="90" width="26" height="24"/><rect class="bx" x="112" y="90" width="26" height="24"/><rect class="bxo" x="138" y="90" width="26" height="24"/><rect class="bxo" x="164" y="90" width="26" height="24"/><rect class="bxo" x="190" y="90" width="26" height="24"/><rect class="bxo" x="216" y="90" width="26" height="24"/><rect class="bxo" x="242" y="90" width="26" height="24"/><rect class="bxo" x="268" y="90" width="26" height="24"/><rect class="bx dash" x="294" y="90" width="26" height="24"/><rect class="bx dash" x="320" y="90" width="26" height="24"/><rect class="bx dash" x="346" y="90" width="26" height="24"/>
<text class="s m" x="52" y="147" text-anchor="end">task C</text>
<rect class="bx" x="60" y="130" width="26" height="24"/><rect class="bx" x="86" y="130" width="26" height="24"/><rect class="bx" x="112" y="130" width="26" height="24"/><rect class="bx" x="138" y="130" width="26" height="24"/><rect class="bx" x="164" y="130" width="26" height="24"/><rect class="bx" x="190" y="130" width="26" height="24"/><rect class="bx" x="216" y="130" width="26" height="24"/><rect class="bxw" x="242" y="130" width="26" height="24"/><rect class="bxw" x="268" y="130" width="26" height="24"/><rect class="bxw" x="294" y="130" width="26" height="24"/><rect class="bxw" x="320" y="130" width="26" height="24"/><rect class="bx dash" x="346" y="130" width="26" height="24"/>
<rect class="bxa" x="24" y="176" width="16" height="12"/>
<text class="s m" x="48" y="187">learned by A</text>
<rect class="bxo" x="24" y="202" width="16" height="12"/>
<text class="s m" x="48" y="213">learned by B</text>
<rect class="bxw" x="24" y="228" width="16" height="12"/>
<text class="s m" x="48" y="239">learned by C · dashed = unused</text>
</svg>
<figcaption>Each task gets its own mask over shared weights; a task can only overwrite a weight its mask owns, which is why masking forgets nothing.</figcaption>
</figure>

**Trade-offs.** Forgetting is near zero by construction. The price is capacity (finite weights, growing tasks), mask storage (1 bit or a float per parameter per task), and task inference when identity is missing (SupSup's entropy trick is one answer). Masks also usually leave batch-norm statistics shared across tasks, since only weights are masked.

## Hybrid methods

Most strong methods combine families.

- **iCaRL** = replay (herded exemplars) + distillation + nearest-exemplar-mean classifier, designed for class-incremental learning [arXiv:1611.07725](https://arxiv.org/abs/1611.07725).
- **DER++** = replay + logit distillation [arXiv:2004.07211](https://arxiv.org/abs/2004.07211).
- **BiC** = replay + a bias-correction layer for the class-imbalance drift [arXiv:1905.13260](https://arxiv.org/abs/1905.13260).
- **GEM / A-GEM** = episodic memory + a gradient constraint [arXiv:1706.08840](https://arxiv.org/abs/1706.08840), [arXiv:1812.00420](https://arxiv.org/abs/1812.00420).
- **GDumb** = replay alone: store samples with a greedy sampler, then train from scratch on a balanced buffer at test time. Mai et al.'s survey finds it "outperforms many recently proposed methods in medium-size datasets" [arXiv:2101.10423](https://arxiv.org/abs/2101.10423). It is the cheapest sanity check you can run.

The practical default for a new problem is a replay + distillation baseline with a class-balanced buffer and a bias-correction step, then add complexity only if the measured BWT says you need it.

## Evaluation protocols

The standard bookkeeping is the accuracy matrix `R`, where `R[i,j]` is the test accuracy on task `j` after training through task `i` (Lopez-Paz & Ranzato, GEM) [arXiv:1706.08840](https://arxiv.org/abs/1706.08840):

```
ACC = (1/T) Σ_i R[T,i]                     # final average accuracy
BWT = (1/(T−1)) Σ_i (R[T,i] − R[i,i])      # backward transfer, >0 means old tasks improved
FWT = (1/(T−1)) Σ_i (R[i−1,i] − b̄_i)       # forward transfer vs random baseline b
```

`BWT` is the forgetting number: it compares each task's accuracy *now* with its accuracy right after it was learned. `FWT` measures whether earlier tasks helped later ones. RWalk adds **forgetting** (average drop from each task's best past accuracy) and **intransigence** (how much worse the model is on a new task than a model trained on it alone) [arXiv:1801.10112](https://arxiv.org/abs/1801.10112).

Always report the baselines too: **fine-tuning** (lower bound), **oracle multi-task** (upper bound trained on all data jointly), and **GDumb** or a plain replay baseline. A single number without a scenario and a buffer size is not comparable to anything.

<figure class="dg">
<svg viewBox="0 0 400 240" role="img" aria-label="A three by three accuracy matrix R. Rows are the model after tasks A, B and C; columns are the tasks. The diagonal cells are when each task was just learned, and the last row is the final model. ACC averages the last row; BWT compares the last row with the diagonal.">
<text class="h" x="16" y="22">The evaluation matrix R</text>
<text class="s m" x="140" y="44" text-anchor="middle">task A</text>
<text class="s m" x="220" y="44" text-anchor="middle">task B</text>
<text class="s m" x="300" y="44" text-anchor="middle">task C</text>
<text class="s m" x="94" y="72" text-anchor="end">after A</text>
<text class="s m" x="94" y="112" text-anchor="end">after B</text>
<text class="s m" x="94" y="152" text-anchor="end">after C</text>
<rect class="bxo" x="100" y="48" width="80" height="40"/><rect class="bx" x="180" y="48" width="80" height="40"/><rect class="bx" x="260" y="48" width="80" height="40"/>
<rect class="bx" x="100" y="88" width="80" height="40"/><rect class="bxo" x="180" y="88" width="80" height="40"/><rect class="bx" x="260" y="88" width="80" height="40"/>
<rect class="bxa" x="100" y="128" width="80" height="40"/><rect class="bxa" x="180" y="128" width="80" height="40"/><rect class="bxo" x="260" y="128" width="80" height="40"/>
<text class="s mono" x="140" y="72" text-anchor="middle">R₁,₁</text><text class="s mono" x="220" y="72" text-anchor="middle">R₁,₂</text><text class="s mono" x="300" y="72" text-anchor="middle">R₁,₃</text>
<text class="s mono" x="140" y="112" text-anchor="middle">R₂,₁</text><text class="s mono" x="220" y="112" text-anchor="middle">R₂,₂</text><text class="s mono" x="300" y="112" text-anchor="middle">R₂,₃</text>
<text class="s mono" x="140" y="152" text-anchor="middle">R₃,₁</text><text class="s mono" x="220" y="152" text-anchor="middle">R₃,₂</text><text class="s mono" x="300" y="152" text-anchor="middle">R₃,₃</text>
<path class="la" d="M100,176 H340"/>
<text class="s ac" x="100" y="200">ACC = mean of the last row</text>
<text class="s ok" x="100" y="224">BWT = last row − diagonal</text>
</svg>
<figcaption>The matrix separates "how good is the final model" (last row) from "what happened to each task along the way" (diagonal vs last row).</figcaption>
</figure>

**Protocol choices that change the answer.**

- **Scenario**: Task-IL / Domain-IL / Class-IL (van de Ven & Tolias) [arXiv:1904.07734](https://arxiv.org/abs/1904.07734).
- **Task order and seeds**: report mean ± std over several orders; CL results are order-sensitive.
- **Buffer size and compute**: methods with more memory or epochs look better. The class-incremental survey explicitly "advocates fair comparison by aligning the memory budget in evaluation" [arXiv:2302.03648](https://arxiv.org/abs/2302.03648).
- **Online vs offline**: one pass over the stream is much harder than many epochs; A-GEM introduced a protocol where each example is seen once and hyperparameters are chosen on a disjoint set of tasks [arXiv:1812.00420](https://arxiv.org/abs/1812.00420).
- **iid vs streaming test**: CLEAR, a real-world image benchmark spanning 2004-2014, finds that "mainstream CL evaluation protocols that train and test on iid data artificially inflate performance" and proposes streaming protocols that always test on the near future [arXiv:2201.06289](https://arxiv.org/abs/2201.06289).
- **Pretrained vs from scratch**: frozen foundation models make rehearsal-free methods viable; Zhou et al. survey that branch [arXiv:2401.16386](https://arxiv.org/abs/2401.16386).

**Benchmarks and tools.** Split-MNIST, Permuted-MNIST, Split-CIFAR-100, CIFAR-100 Class-IL, TinyImageNet, ImageNet-R, CLEAR [arXiv:2201.06289](https://arxiv.org/abs/2201.06289), TRACE for LLMs [arXiv:2310.06762](https://arxiv.org/abs/2310.06762). Libraries: Avalanche [arXiv:2104.00405](https://arxiv.org/abs/2104.00405), [arXiv:2302.01766](https://arxiv.org/abs/2302.01766); Mammoth (code released with DER++) at https://github.com/aimagelab/mammoth.

## Real-world scenarios

**Large language models.** Continual instruction tuning is the current frontier. TRACE has 8 datasets spanning domain tasks, multilingual, code and math; after training on it, aligned LLMs lose general and instruction-following ability. The concrete example: llama2-chat 13B fell from 28.8% to 2% on GSM8K [arXiv:2310.06762](https://arxiv.org/abs/2310.06762). Luo et al. find forgetting in 1b-7b models during continual instruction tuning, and that within that range the larger model forgets *more* in absolute terms, likely because it starts higher [arXiv:2308.08747](https://arxiv.org/abs/2308.08747). Surveys of the area: [arXiv:2402.01364](https://arxiv.org/abs/2402.01364), [arXiv:2404.16789](https://arxiv.org/abs/2404.16789). Standard mitigations are a low learning rate, parameter-efficient adapters (LoRA/adapters), replay of a small pretraining/instruction mix, and distillation from the previous checkpoint. LAMOL's lesson still applies: generating pseudo-samples of old tasks works for language [arXiv:1909.03329](https://arxiv.org/abs/1909.03329).

**Class-incremental deployment.** New products, faces, intents or document types arrive while the model serves. iCaRL-style exemplar replay + distillation, bias correction, and a nearest-mean classifier are the classic recipe [arXiv:1611.07725](https://arxiv.org/abs/1611.07725), [arXiv:1905.13260](https://arxiv.org/abs/1905.13260). The class-incremental survey is the map [arXiv:2302.03648](https://arxiv.org/abs/2302.03648).

**Reinforcement learning and agents.** Rolnick et al. replay in Atari and DMLab without task boundaries [arXiv:1811.11682](https://arxiv.org/abs/1811.11682); progressive networks were evaluated on Atari and 3D mazes [arXiv:1606.04671](https://arxiv.org/abs/1606.04671). Agents also face loss of plasticity over long lifetimes [arXiv:2306.13812](https://arxiv.org/abs/2306.13812).

**Robotics, autonomous systems, sensors.** Lifelong learning for automated vehicles, motion forecasting, WiFi sensing under activity and domain changes, and continual deepfake detection are all instances of the same stream problem: a deployed model meets a changing world with no clean task boundary. The medical-imaging survey is a good domain map [arXiv:2405.13482](https://arxiv.org/abs/2405.13482).

**On-device and personalization.** The memory budget is the constraint; replay buffers must be tiny, and masks/adapters are attractive because they are small per task [arXiv:2006.14769](https://arxiv.org/abs/2006.14769), [arXiv:1902.00751](https://arxiv.org/abs/1902.00751).

**Privacy-constrained streams.** If raw data cannot be stored, the options are generative replay [arXiv:1705.08690](https://arxiv.org/abs/1705.08690), regularization [arXiv:1612.00796](https://arxiv.org/abs/1612.00796), or architecture/masks [arXiv:1711.05769](https://arxiv.org/abs/1711.05769). Each buys privacy with compute or capacity.

**Streaming, no boundaries.** In production there may be no task markers at all: data just drifts. This is *general continual learning* / online CL: DER++ [arXiv:2004.07211](https://arxiv.org/abs/2004.07211), ER [arXiv:1811.11682](https://arxiv.org/abs/1811.11682), and the online-CL survey [arXiv:2101.10423](https://arxiv.org/abs/2101.10423).

## A practical recipe

1. **Name the scenario** (Task-IL, Domain-IL, Class-IL; online or offline; is task identity available at test?). Everything else follows.
2. **Run the baselines first**: fine-tuning (lower bound), joint multi-task training (upper bound), GDumb/plain replay.
3. **Start with replay + distillation**, a class-balanced buffer, and a bias-correction step if classes accumulate. Tune the buffer size against your real memory budget.
4. **If you cannot store data**: EWC/MAS/SI, generative replay, or frozen-backbone adapters/prompts.
5. **If task identity exists at test**: multi-head or masks (HAT/PackNet/SupSup) are a clean win.
6. **Watch plasticity**, not only forgetting: after long streams the model may stop learning [arXiv:2306.13812](https://arxiv.org/abs/2306.13812).
7. **Report ACC, BWT, FWT**, plus the forgetting/intransigence pair, mean ± std over task orders and seeds, under the same memory budget as the baselines.
8. **For LLMs**, measure general ability (not only the new task) before and after fine-tuning; TRACE exists because the drop is easy to miss [arXiv:2310.06762](https://arxiv.org/abs/2310.06762).

## Sources

- Kirkpatrick et al., *Overcoming catastrophic forgetting in neural networks*, PNAS 2017 — https://arxiv.org/abs/1612.00796
- van de Ven & Tolias, *Three scenarios for continual learning*, 2019 — https://arxiv.org/abs/1904.07734
- van de Ven, Tuytelaars & Tolias, *Three types of incremental learning*, Nature Machine Intelligence, 2022
- Lopez-Paz & Ranzato, *Gradient Episodic Memory for Continual Learning*, NeurIPS 2017 — https://arxiv.org/abs/1706.08840
- Chaudhry et al., *Efficient Lifelong Learning with A-GEM*, ICLR 2019 — https://arxiv.org/abs/1812.00420
- Rebuffi et al., *iCaRL: Incremental Classifier and Representation Learning*, CVPR 2017 — https://arxiv.org/abs/1611.07725
- Li & Hoiem, *Learning without Forgetting*, ECCV 2016 — https://arxiv.org/abs/1606.09282
- Zenke et al., *Continual Learning Through Synaptic Intelligence*, ICML 2017 — https://arxiv.org/abs/1703.04200
- Aljundi et al., *Memory Aware Synapses*, ECCV 2018 — https://arxiv.org/abs/1711.09601
- Chaudhry et al., *Riemannian Walk for Incremental Learning*, ECCV 2018 — https://arxiv.org/abs/1801.10112
- Parisi et al., *Continual Lifelong Learning with Neural Networks: A Review*, Neural Networks 2019 — https://arxiv.org/abs/1802.07569
- De Lange et al., *A continual learning survey: Defying forgetting in classification tasks*, TPAMI 2021 — https://arxiv.org/abs/1909.08383
- Wang et al., *A Comprehensive Survey of Continual Learning: Theory, Method and Application*, TPAMI 2024 — https://arxiv.org/abs/2302.00487
- Zhou et al., *Class-Incremental Learning: A Survey*, TPAMI 2024 — https://arxiv.org/abs/2302.03648
- Mai et al., *Online Continual Learning in Image Classification: An Empirical Survey*, Neurocomputing 2022 — https://arxiv.org/abs/2101.10423
- Rusu et al., *Progressive Neural Networks*, 2016 — https://arxiv.org/abs/1606.04671
- Mallya & Lazebnik, *PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning*, CVPR 2018 — https://arxiv.org/abs/1711.05769
- Serrà et al., *Overcoming catastrophic forgetting with hard attention to the task*, ICML 2018 — https://arxiv.org/abs/1801.01423
- Mallya et al., *Piggyback: Adapting a Single Network to Multiple Tasks by Learning to Mask Weights*, ECCV 2018 — https://arxiv.org/abs/1801.06519
- Wortsman et al., *Supermasks in Superposition*, NeurIPS 2020 — https://arxiv.org/abs/2006.14769
- von Oswald et al., *Continual learning with hypernetworks*, ICLR 2020 — https://arxiv.org/abs/1906.00695
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019 — https://arxiv.org/abs/1902.00751
- Wang et al., *Learning to Prompt for Continual Learning*, CVPR 2022 — https://arxiv.org/abs/2112.08654
- Wang et al., *DualPrompt: Complementary Prompting for Rehearsal-free Continual Learning*, ECCV 2022 — https://arxiv.org/abs/2204.04799
- Smith et al., *CODA-Prompt*, CVPR 2023 — https://arxiv.org/abs/2211.13218
- Rolnick et al., *Experience Replay for Continual Learning*, NeurIPS 2019 — https://arxiv.org/abs/1811.11682
- Aljundi et al., *Online Continual Learning with Maximally Interfered Retrieval*, NeurIPS 2019 — https://arxiv.org/abs/1908.04742
- Shin et al., *Continual Learning with Deep Generative Replay*, NeurIPS 2017 — https://arxiv.org/abs/1705.08690
- Sun et al., *LAMOL: LAnguage MOdeling for Lifelong Language Learning*, ICLR 2020 — https://arxiv.org/abs/1909.03329
- Buzzega et al., *Dark Experience for General Continual Learning*, NeurIPS 2020 — https://arxiv.org/abs/2004.07211
- Wu et al., *Large Scale Incremental Learning* (BiC), CVPR 2019 — https://arxiv.org/abs/1905.13260
- Saha et al., *Gradient Projection Memory for Continual Learning*, ICLR 2021 — https://arxiv.org/abs/2103.09762
- Lomonaco et al., *Avalanche: an End-to-End Library for Continual Learning*, 2021 — https://arxiv.org/abs/2104.00405
- Carta et al., *Avalanche: A PyTorch Library for Deep Continual Learning*, 2023 — https://arxiv.org/abs/2302.01766
- Lin et al., *The CLEAR Benchmark: Continual LEArning on Real-World Imagery*, NeurIPS 2021 Datasets & Benchmarks — https://arxiv.org/abs/2201.06289
- Wang et al., *TRACE: A Comprehensive Benchmark for Continual Learning in Large Language Models*, 2023 — https://arxiv.org/abs/2310.06762
- Luo et al., *An Empirical Study of Catastrophic Forgetting in Large Language Models During Continual Fine-tuning*, 2023 — https://arxiv.org/abs/2308.08747
- Dohare et al., *Maintaining Plasticity in Deep Continual Learning*, 2023 (published in Nature, 2024) — https://arxiv.org/abs/2306.13812
- Goodfellow et al., *An Empirical Investigation of Catastrophic Forgetting in Gradient-Based Neural Networks*, 2013 — https://arxiv.org/abs/1312.6211
- Wu et al., *Continual Learning for Large Language Models: A Survey*, 2024 — https://arxiv.org/abs/2402.01364
- Shi et al., *Continual Learning of Large Language Models: A Comprehensive Survey*, 2024 — https://arxiv.org/abs/2404.16789
- Zhou et al., *Continual Learning with Pre-Trained Models: A Survey*, IJCAI 2024 — https://arxiv.org/abs/2401.16386
- Qazi et al., *Continual Learning in Medical Imaging: A Survey and Practical Analysis*, 2024 — https://arxiv.org/abs/2405.13482
- Prabhu et al., *GDumb: A Simple Approach that Questions Our Progress in Continual Learning*, ECCV 2020
- French, *Catastrophic forgetting in connectionist networks*, Trends in Cognitive Sciences, 1999
- McCloskey & Cohen, *Catastrophic interference in connectionist networks: The sequential learning problem*, Psychology of Learning and Motivation, 1989
