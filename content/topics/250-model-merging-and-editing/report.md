# 250 — Model merging and editing

**Part:** 06 Sequence Models & Transformers
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Two ways to change a model without retraining it. **Merging** combines whole checkpoints that share an architecture: average their weights, add their differences, or stitch their layers. **Editing** targets a specific fact or behavior and writes it into a small set of weights, leaving the rest alone. Both operate in weight space, both cost far less than a training run, and both only work because of the shape of a pretrained model's loss landscape.

<figure class="dg">
<svg viewBox="0 0 480 230" role="img" aria-label="One pretrained model branches into three fine-tuning runs with different learning rates; their weights are averaged into a single soup model that costs the same to run as one model.">
<defs><marker id="m250a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Sweep the hyperparameters, keep them all</text>
<rect class="bx" x="20" y="92" width="110" height="40" rx="6"/>
<text x="75" y="116" text-anchor="middle">pretrained θ0</text>
<rect class="bxa" x="180" y="30" width="120" height="32" rx="5"/>
<text class="s" x="240" y="50" text-anchor="middle">run A · lr 1e-4</text>
<rect class="bxa" x="180" y="96" width="120" height="32" rx="5"/>
<text class="s" x="240" y="116" text-anchor="middle">run B · lr 2e-4</text>
<rect class="bxa" x="180" y="162" width="120" height="32" rx="5"/>
<text class="s" x="240" y="182" text-anchor="middle">run C · lr 5e-4</text>
<path class="ln" d="M130,104 C150,104 160,46 180,46" marker-end="url(#m250a)"/>
<path class="ln" d="M130,112 H180" marker-end="url(#m250a)"/>
<path class="ln" d="M130,120 C150,120 160,178 180,178" marker-end="url(#m250a)"/>
<rect class="bxo" x="350" y="88" width="110" height="48" rx="6"/>
<text x="405" y="108" text-anchor="middle">soup θ*</text>
<text class="s m" x="405" y="126" text-anchor="middle">one model</text>
<path class="ln" d="M300,46 C325,46 330,104 350,104" marker-end="url(#m250a)"/>
<path class="ln" d="M300,112 H350" marker-end="url(#m250a)"/>
<path class="ln" d="M300,178 C325,178 330,120 350,120" marker-end="url(#m250a)"/>
<text class="s ok" x="240" y="216" text-anchor="middle">inference cost = one model, not three</text>
</svg>
<figcaption>Average the fine-tuned runs into one model: better accuracy than the best single run, at the cost of one.</figcaption>
</figure>

---

## Why merging exists: the checkpoint wastage problem

The standard hyperparameter search keeps one model and throws the rest away. Model soups states the waste plainly: the conventional recipe is to "train multiple models with various hyperparameters and pick the individual model which performs best on a held-out validation set, discarding the remainder" ([2203.05482](https://arxiv.org/abs/2203.05482)). Every discarded run cost the same GPU hours as the winner.

Merging keeps them all and combines them. MergeKit's paper describes the appeal: merging "facilitates the creation of multitask models without the need for additional training" ([2403.13257](https://arxiv.org/abs/2403.13257)). DARE pushes the same point further, absorbing abilities "without retraining or GPUs" ([2311.03099](https://arxiv.org/abs/2311.03099)). And because the output is still a single model, "we may average many models without incurring any additional inference or memory costs" (model soups). You pay once at merge time and serve one model.

That is the economic engine of the field: fine-tuning produces many checkpoints, and merging turns them into one better checkpoint for free at inference.

## Model soups

Wortsman et al. (ICML 2022, [2203.05482](https://arxiv.org/abs/2203.05482)) noticed that models fine-tuned from the same pretrained checkpoint "often appear to lie in a single low error basin", so their weights can simply be averaged.

Three recipes:
- **Uniform soup**: average every fine-tuned model.
- **Greedy soup**: sort the runs by validation accuracy, add them one at a time, and keep a run only if held-out accuracy does not drop.
- **Learned soup**: learn per-model averaging weights on held-out data.

The headline result: a greedy soup of 58 fine-tuned ViT-G/14 models, all from a JFT-3B pretrained backbone, reached **90.94% top-1 on ImageNet**, a state of the art at the time, with no extra inference cost compared with a single model ([Ultralytics glossary](https://www.ultralytics.com/glossary/model-soups)). Greedy tends to beat uniform because a bad run is simply not added.

The same idea appears earlier as Stochastic Weight Averaging (SWA, [1803.05407](https://arxiv.org/abs/1803.05407)): average the weights at several points along the SGD trajectory with a cyclical or constant learning rate, and you land in a flatter, better-generalizing optimum.

A soup is not an ensemble. An ensemble runs N models and averages their predictions; a soup runs one model. It only works when all the ingredients are close enough in weight space that their average is also a good model.

## Weight-space neighborhoods: why averaging works at all

Averaging two arbitrary networks normally destroys both. The literature explains when it does not.

- **Same basin after pretraining.** Neyshabur et al. ([2008.11687](https://arxiv.org/abs/2008.11687)): "when training from pre-trained weights, the model stays in the same basin in the loss landscape and different instances of such model are similar in feature space and close in parameter space." This is the key fact behind soups and task arithmetic: the fine-tunes are perturbations of one point, not independent solutions.
- **Linear mode connectivity under SGD noise.** Frankle et al. ([1912.05671](https://arxiv.org/abs/1912.05671)) found that "standard vision models become stable to SGD noise early in training. From then on, the outcome of optimization is determined to a linearly connected region" — two runs are connected by a straight line on which loss stays low.
- **Mode connectivity.** Garipov et al. ([1802.10026](https://arxiv.org/abs/1802.10026)) showed that "the optima of these complex loss functions are in fact connected by simple curves over which training and test accuracy are nearly constant". Minima are not isolated wells; they sit on connected valleys.
- **Permutation symmetry.** Independently trained models are not in the same basin as-is, because hidden units can be permuted without changing the function. Git Re-Basin ([2209.04836](https://arxiv.org/abs/2209.04836)) argues that after accounting for permutation symmetries the landscape often contains "(nearly) a single basin", aligns units, and demonstrates "zero-barrier linear mode connectivity between independently trained ResNet models on CIFAR-10".

The practical rule: merging works when the models share an ancestor. If they were trained independently, you must first align them (permutation matching) or you are averaging unrelated coordinates.

One interpolation detail: plain linear interpolation can shrink the norm when two vectors point in different directions. SLERP (spherical linear interpolation) walks along the hypersphere instead, keeping the magnitude. MergeKit offers both (`linear`, `slerp`).

## Task arithmetic

Ilharco et al. (ICLR 2023, [2212.04089](https://arxiv.org/abs/2212.04089)) turned the averaging picture into an algebra.

Define the **task vector** τ = θ_ft − θ_pre: the direction in weight space that moves the pretrained model toward the task. Then edit with θ_new = θ_pre + λ τ.

Three operations, all from the paper:
- **Negation** (λ = −1): "Negating a task vector decreases performance on the target task, with little change in model behavior on control tasks." It forgets.
- **Addition**: "adding task vectors together can improve performance on multiple tasks at once."
- **Analogy**: for "A is to B as C is to D", τ_D = τ_C + (τ_B − τ_A), and "combining task vectors from three of the tasks can improve performance on the fourth, even when no data from the fourth task is used for training."

Why can you add them? Task vectors for different tasks are nearly orthogonal, so adding one barely rotates another. Interference grows as you add more tasks, which is exactly what TIES and DARE attack.

<figure class="dg">
<svg viewBox="0 0 480 240" role="img" aria-label="A task vector points from the pretrained weights to the fine-tuned weights. Adding it keeps the task, subtracting it forgets the task, and adding two task vectors keeps both tasks.">
<defs><marker id="m250b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Task vector: the arrow from pre to fine-tuned</text>
<circle class="fa" cx="100" cy="70" r="6"/>
<text class="s" x="100" y="92" text-anchor="middle">θ_pre</text>
<circle class="fo" cx="320" cy="70" r="6"/>
<text class="s" x="320" y="92" text-anchor="middle">θ_ft</text>
<path class="la" d="M106,70 H308" marker-end="url(#m250b)"/>
<text class="s ac" x="207" y="56" text-anchor="middle">τ = θ_ft − θ_pre</text>
<text class="s mono" x="20" y="136">θ_pre + 1·τ</text>
<rect class="bxo" x="180" y="118" width="280" height="26" rx="4"/><text class="s" x="320" y="136" text-anchor="middle">target task improves</text>
<text class="s mono" x="20" y="176">θ_pre − 1·τ</text>
<rect class="bxw" x="180" y="158" width="280" height="26" rx="4"/><text class="s" x="320" y="176" text-anchor="middle">target forgotten, control tasks stay</text>
<text class="s mono" x="20" y="216">θ_pre + τB + τC</text>
<rect class="bxa" x="180" y="198" width="280" height="26" rx="4"/><text class="s" x="320" y="216" text-anchor="middle">both tasks improve</text>
</svg>
<figcaption>One direction per task: add it, subtract it, or add two of them.</figcaption>
</figure>

## TIES-Merging

Yadav et al. (NeurIPS 2023, [2306.01708](https://arxiv.org/abs/2306.01708)) name two sources of interference when merging many task vectors:
1. **Redundant parameter values**: most parameters barely moved during fine-tuning, yet they are averaged as if they mattered.
2. **Sign disagreement**: one model wants +0.8 at a coordinate, another wants −0.2; averaging gives +0.3, which neither wanted.

TIES = **T**rim, **E**lect sign, **M**erge:
1. **Trim**: keep only the top-k% of each task vector by magnitude, zero the rest (k = 20% in their defaults).
2. **Elect sign**: at each coordinate, sum the magnitudes of positive values and of negative values separately; the larger sum wins the coordinate's sign.
3. **Disjoint merge**: average only the values that agree with the elected sign; discard the disagreeing ones.

Then θ = θ_init + λ τ_merged with λ = 1. The paper reports that k = 20% and λ = 1 work well without a validation set, and average gains of 2.3% on NLP and 1.7% on vision tasks over the strongest prior merging baseline.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="TIES on one parameter: three task vectors are trimmed to their largest values, the sign with the largest total magnitude is elected, and only values agreeing with that sign are averaged before being added to the base model.">
<defs><marker id="m250c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">TIES on one parameter</text>
<text class="s m" x="20" y="56">τ at this coordinate</text>
<rect class="bxa" x="140" y="38" width="90" height="26" rx="4"/><text class="s mono" x="185" y="56" text-anchor="middle">τA +0.8</text>
<rect class="bxw" x="240" y="38" width="90" height="26" rx="4"/><text class="s mono" x="285" y="56" text-anchor="middle">τB −0.2</text>
<rect class="bxa" x="340" y="38" width="90" height="26" rx="4"/><text class="s mono" x="385" y="56" text-anchor="middle">τC +0.4</text>
<path class="ln" d="M240,64 V82" marker-end="url(#m250c)"/>
<rect class="bx" x="20" y="84" width="440" height="46" rx="5"/>
<text class="h" x="32" y="104">1 · TRIM</text>
<text class="s m" x="32" y="122">keep the top-k% by |τ| (k = 20%)</text>
<text class="s mono" x="446" y="112" text-anchor="end">+0.8  0  +0.4</text>
<path class="ln" d="M240,130 V148" marker-end="url(#m250c)"/>
<rect class="bx" x="20" y="150" width="440" height="46" rx="5"/>
<text class="h" x="32" y="170">2 · ELECT SIGN</text>
<text class="s m" x="32" y="188">Σ+ = 1.2 beats Σ− = 0.2</text>
<text class="s mono" x="446" y="178" text-anchor="end">sign = +</text>
<path class="ln" d="M240,196 V214" marker-end="url(#m250c)"/>
<rect class="bx" x="20" y="216" width="440" height="46" rx="5"/>
<text class="h" x="32" y="236">3 · DISJOINT MERGE</text>
<text class="s m" x="32" y="254">average only values that agree with the sign</text>
<text class="s mono" x="446" y="244" text-anchor="end">(0.8 + 0.4) / 2 = 0.6</text>
<text class="l mono" x="240" y="294" text-anchor="middle">θ = θ0 + λ · 0.6</text>
<text class="s m" x="240" y="314" text-anchor="middle">the disagreeing −0.2 is not averaged in</text>
</svg>
<figcaption>Trim the noise, settle the sign conflict, then average only the agreeing values.</figcaption>
</figure>

## DARE

Yu et al. (ICML 2024, [2311.03099](https://arxiv.org/abs/2311.03099)) start from an observation about SFT deltas: they are tiny ("typically small (within 0.002)") and extremely redundant. So drop most of them at random and rescale what survives:

Δ' = m ⊙ Δ / (1 − p), with m ~ Bernoulli(1 − p).

The rescale keeps the expectation right: dropping 90% and multiplying survivors by 10 approximates the original vector. The paper shows "90% or even 99%" of delta parameters can be eliminated without hurting the model, and that DARE is a drop-in preprocessing step before any merge method (`dare_linear`, or DARE + TIES). A merged 7B model ranked first among 7B models on the Open LLM Leaderboard at the time (`supermario_v2`).

The follow-up DELLA ([2406.11617](https://arxiv.org/abs/2406.11617)) replaces the uniform drop with magnitude-aware sampling (MAGPRUNE): within a row, larger deltas are more likely to survive. It reports an average improvement of 2.4 points over delta-pruning baselines (3.6 over TIES, 1.2 over DARE) and 11.1 over task arithmetic with no pruning.

<figure class="dg">
<svg viewBox="0 0 480 220" role="img" aria-label="DARE drops delta parameters at random with probability p, then rescales the survivors by one over one minus p, so the expected value is unchanged. With p equal to 0.7, three in ten survive and each is multiplied by 3.3.">
<defs><marker id="m250d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">DARE: drop, then rescale</text>
<text class="s m" x="20" y="48">Δ = θ_ft − θ_pre, one row of parameters</text>
<rect class="bx" x="20" y="58" width="40" height="28"/><text class="s mono" x="40" y="77" text-anchor="middle">δ1</text>
<rect class="bx" x="64" y="58" width="40" height="28"/><text class="s mono" x="84" y="77" text-anchor="middle">δ2</text>
<rect class="bx" x="108" y="58" width="40" height="28"/><text class="s mono" x="128" y="77" text-anchor="middle">δ3</text>
<rect class="bx" x="152" y="58" width="40" height="28"/><text class="s mono" x="172" y="77" text-anchor="middle">δ4</text>
<rect class="bx" x="196" y="58" width="40" height="28"/><text class="s mono" x="216" y="77" text-anchor="middle">δ5</text>
<rect class="bx" x="240" y="58" width="40" height="28"/><text class="s mono" x="260" y="77" text-anchor="middle">δ6</text>
<rect class="bx" x="284" y="58" width="40" height="28"/><text class="s mono" x="304" y="77" text-anchor="middle">δ7</text>
<rect class="bx" x="328" y="58" width="40" height="28"/><text class="s mono" x="348" y="77" text-anchor="middle">δ8</text>
<rect class="bx" x="372" y="58" width="40" height="28"/><text class="s mono" x="392" y="77" text-anchor="middle">δ9</text>
<rect class="bx" x="416" y="58" width="40" height="28"/><text class="s mono" x="436" y="77" text-anchor="middle">δ10</text>
<path class="ln" d="M240,92 V110" marker-end="url(#m250d)"/>
<text class="s" x="252" y="105">mask ~ Bernoulli(1 − p), then ÷ (1 − p)</text>
<rect class="bxo" x="20" y="116" width="40" height="28"/><text class="s mono" x="40" y="135" text-anchor="middle">3.3δ</text>
<rect class="bx dash" x="64" y="116" width="40" height="28"/><text class="s m" x="84" y="135" text-anchor="middle">0</text>
<rect class="bx dash" x="108" y="116" width="40" height="28"/><text class="s m" x="128" y="135" text-anchor="middle">0</text>
<rect class="bx dash" x="152" y="116" width="40" height="28"/><text class="s m" x="172" y="135" text-anchor="middle">0</text>
<rect class="bxo" x="196" y="116" width="40" height="28"/><text class="s mono" x="216" y="135" text-anchor="middle">3.3δ</text>
<rect class="bx dash" x="240" y="116" width="40" height="28"/><text class="s m" x="260" y="135" text-anchor="middle">0</text>
<rect class="bx dash" x="284" y="116" width="40" height="28"/><text class="s m" x="304" y="135" text-anchor="middle">0</text>
<rect class="bx dash" x="328" y="116" width="40" height="28"/><text class="s m" x="348" y="135" text-anchor="middle">0</text>
<rect class="bxo" x="372" y="116" width="40" height="28"/><text class="s mono" x="392" y="135" text-anchor="middle">3.3δ</text>
<rect class="bx dash" x="416" y="116" width="40" height="28"/><text class="s m" x="436" y="135" text-anchor="middle">0</text>
<text class="s ok" x="20" y="180">p = 0.7: 3 in 10 kept, each × 3.3; expected value unchanged</text>
<text class="s m" x="20" y="206">SFT deltas are tiny (within 0.002): 90–99% can be dropped</text>
</svg>
<figcaption>Random drop plus rescale: throw away most of the delta, keep the vector's expected value.</figcaption>
</figure>

## Frankenmerging

Not every merge is arithmetic. Sometimes you want a different model *shape*: more layers, or a donor's embeddings with your own blocks. MergeKit's `passthrough` method copies tensors unchanged, and `slices` selects layer ranges from different models:

```yaml
slices:
  - sources:
    - model: psmathur/orca_mini_v3_13b
      layer_range: [0, 24]
  - sources:
    - model: garage-bAInd/Platypus2-13B
      layer_range: [20, 40]
merge_method: passthrough
dtype: float16
```

That config stacks layers 0–23 of the first 40-layer model and layers 20–39 of the second into a 44-layer model. This layer-stacking is how depth is grown without training. Goliath-120b was assembled exactly this way: two fine-tuned Llama-2 70B models (Xwin and Euryale) interleaved by layer ranges (0–16 from Xwin, 8–24 from Euryale, 17–32 from Xwin, …), which the model card describes as "combining 2x finetuned Llama-2 70B into one" ([HF model card](https://huggingface.co/alpindale/goliath-120b)). SOLAR's Depth Up-Scaling is the same instinct: repeat and stitch layers to raise depth, then continue pretraining ([2312.15166](https://arxiv.org/abs/2312.15166)).

It is surgery, not averaging. The output config must be adjusted (layer count, rotary settings, norms), the donors must be architecture- and tokenizer-compatible, and nothing guarantees the stitched model is coherent. Overlapping ranges, as in Goliath, are a deliberate choice about which donor's layers to trust.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Frankenmerging stacks layer ranges: take layers 0 to 23 from model A and layers 20 to 39 from model B, giving a 44-layer model.">
<defs><marker id="m250e" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Frankenmerging: stack layer ranges</text>
<text class="s" x="20" y="58">model A</text>
<rect class="bx" x="90" y="40" width="330" height="26" rx="4"/>
<rect class="bxa" x="90" y="40" width="198" height="26" rx="4"/>
<text class="s" x="189" y="58" text-anchor="middle">0–23 · take</text>
<text class="s m" x="354" y="58" text-anchor="middle">24–39</text>
<text class="s" x="20" y="106">model B</text>
<rect class="bx" x="90" y="88" width="330" height="26" rx="4"/>
<rect class="bxo" x="255" y="88" width="165" height="26" rx="4"/>
<text class="s m" x="172" y="106" text-anchor="middle">0–19</text>
<text class="s" x="337" y="106" text-anchor="middle">20–39 · take</text>
<path class="ln" d="M240,120 V142" marker-end="url(#m250e)"/>
<text class="h" x="20" y="164">merged model: 44 layers</text>
<rect class="bxa" x="90" y="174" width="198" height="28" rx="4"/><text class="s" x="189" y="193" text-anchor="middle">A 0–23 · 24 layers</text>
<rect class="bxo" x="288" y="174" width="165" height="28" rx="4"/><text class="s" x="370" y="193" text-anchor="middle">B 20–39 · 20 layers</text>
<text class="s m" x="240" y="234" text-anchor="middle">config: num_hidden_layers = 44</text>
</svg>
<figcaption>Layer ranges are copied whole: 24 layers from A plus 20 from B make a deeper model.</figcaption>
</figure>

## MergeKit in practice

MergeKit ([2403.13257](https://arxiv.org/abs/2403.13257), EMNLP 2024 Industry; [repo](https://github.com/arcee-ai/mergekit)) is the tool most open-weight merges run through. A merge is a YAML file:

```yaml
models:
  - model: base
  - model: math-sft
    parameters: {weight: 0.6, density: 0.2}
  - model: code-sft
    parameters: {weight: 0.4, density: 0.2}
merge_method: ties
base_model: base
parameters: {normalize: true, int8_mask: true}
dtype: bfloat16
```

Key fields: `merge_method`, `models` (whole models) or `slices` (layer ranges), `base_model` for task-vector methods, `parameters` (weights, densities, and per-tensor filters like `filter: mlp`), and `dtype`.

The method list is a small museum of this chapter: `linear`, `slerp`, `nuslerp`, `multislerp`, `karcher`, `task_arithmetic`, `ties`, `dare_linear`, `dare_ties`, `della`, `breadcrumbs`, `sce`, `model_stock`, `nearswap`, `arcee_fusion`, `passthrough`.

Two engineering facts matter. MergeKit uses an out-of-core approach with lazy tensor loading, so merges run "entirely on CPU or accelerated with as little as 8 GB of VRAM" ([README](https://github.com/arcee-ai/mergekit)). And parameters can be gradients (lists interpolated across tensors) or filtered per tensor name, which is how the `ties.yml` example gives each model a different density ramp (`density: [1, 0.7, 0.1]`) and a weight gradient.

The paper notes that "thousands of models have been merged by the open-source community", many of them topping the Open LLM Leaderboard. Merging became a cheap way to produce a strong checkpoint without a training run.

## Editing models: ROME and MEMIT

Merging changes a model's overall behavior; editing changes one fact. ROME (Meng et al., NeurIPS 2022, [2202.05262](https://arxiv.org/abs/2202.05262)) first locates where a fact lives using causal tracing: corrupt the subject tokens, see which internal activations restore the prediction, and the blame concentrates in "middle-layer feed-forward modules ... while processing subject tokens".

That suggests the MLP acts like a key-value memory: the subject representation is a key, the predicted fact is a value. ROME writes a new pair with a **rank-one update** to the MLP weights: choose Δ so that key k* maps to the new value v*, while other keys' outputs change as little as possible (a least-squares constraint). It is evaluated on zsRE and on CounterFact, scoring efficacy (does the edit work), generalization (does it hold for paraphrases), and specificity (do unrelated facts stay).

MEMIT (Meng et al., ICLR 2023, [2210.07229](https://arxiv.org/abs/2210.07229)) scales it: instead of one layer, spread the edit over a range of critical mid-layer MLP modules, and solve for all of them together. It updates "thousands of associations for GPT-J (6B) and GPT-NeoX (20B)", orders of magnitude more than single-edit methods.

The limits: edits are local and can leak into related facts, many edits interact, and evaluation is only as good as the counterfactual test set. Editing is surgery on a memory that was never designed to be edited.

<figure class="dg">
<svg viewBox="0 0 480 270" role="img" aria-label="ROME treats a middle-layer MLP as a key-value memory: the subject token makes a key, and a rank-one weight update writes a new value for that key while leaving other keys almost unchanged.">
<defs><marker id="m250f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">ROME: edit one key-value pair in an MLP</text>
<rect class="bx" x="20" y="44" width="140" height="34" rx="5"/><text class="s" x="90" y="66" text-anchor="middle">subject: Eiffel Tower</text>
<path class="ln" d="M160,61 H195" marker-end="url(#m250f)"/>
<rect class="bxa" x="195" y="44" width="80" height="34" rx="5"/><text class="s mono" x="235" y="66" text-anchor="middle">key k*</text>
<path class="ln" d="M275,61 H310" marker-end="url(#m250f)"/>
<rect class="bx" x="310" y="32" width="150" height="58" rx="5"/><text class="s" x="385" y="56" text-anchor="middle">FF weights W</text><text class="s mono" x="385" y="76" text-anchor="middle">W ← W + Δ</text>
<path class="ln" d="M385,90 V118" marker-end="url(#m250f)"/>
<rect class="bxo" x="280" y="120" width="180" height="30" rx="4"/><text class="s" x="370" y="140" text-anchor="middle">k* → 1924 (new)</text>
<text class="s m" x="20" y="180">other keys</text>
<rect class="bx" x="120" y="162" width="310" height="26" rx="3"/><text class="s" x="275" y="180" text-anchor="middle">k1 → Paris, k2 → France … unchanged</text>
<text class="s m" x="20" y="216">target key</text>
<rect class="bxo" x="120" y="198" width="310" height="26" rx="3"/><text class="s" x="275" y="216" text-anchor="middle">k* → 1924</text>
<text class="s" x="20" y="250">solve Δ to hit k* with least change to the other keys</text>
</svg>
<figcaption>A fact is a key-value pair in an MLP; ROME writes one pair with a rank-one weight update.</figcaption>
</figure>

## Evaluating a merge

Merging is easy to run and hard to trust. MergeBench ([2505.10833](https://arxiv.org/abs/2505.10833), NeurIPS 2025 D&B) standardizes the comparison on Llama and Gemma models from 2B to 9B across five domains — instruction following, mathematics, multilingual understanding, coding, safety — with eight merging methods, measuring multi-task performance, forgetting, and runtime.

Its findings are sobering: "model merging tends to perform better on stronger base models", coefficient tuning and sparsification "improve knowledge retention", but a "gap for in-domain performance compared to multi-task models" remains, along with real compute cost at scale. The survey ([2408.07666](https://arxiv.org/abs/2408.07666)) organizes the same space and lists where it fails: mismatched architectures or initializations, interference, and evaluation.

Rules of thumb from the sources:
- Same architecture, same tokenizer, shared ancestor — otherwise align or don't merge.
- Tune the coefficient λ on held-out data; 1.0 is a default, not a law.
- Sparsify (TIES/DARE) when merging more than two or three models.
- Evaluate the tasks you care about, not just the average: merges trade one skill for another.

## The single fact

Merging and editing both work because fine-tuned models live in one connected basin around their pretrained ancestor: weights can be added, averaged, pruned, and overwritten and still land on a working model. The arithmetic is easy; the hard part is knowing when the models are close enough for it to mean anything.

## Source list

1. Wortsman et al., *Model soups*, arXiv [2203.05482](https://arxiv.org/abs/2203.05482) (ICML 2022)
2. Ilharco et al., *Editing Models with Task Arithmetic*, arXiv [2212.04089](https://arxiv.org/abs/2212.04089) (ICLR 2023)
3. Yadav et al., *TIES-Merging*, arXiv [2306.01708](https://arxiv.org/abs/2306.01708) (NeurIPS 2023)
4. Yu et al., *Language Models are Super Mario (DARE)*, arXiv [2311.03099](https://arxiv.org/abs/2311.03099) (ICML 2024)
5. Goddard et al., *Arcee's MergeKit*, arXiv [2403.13257](https://arxiv.org/abs/2403.13257) (EMNLP 2024 Industry)
6. MergeKit repository and README, [github.com/arcee-ai/mergekit](https://github.com/arcee-ai/mergekit)
7. MergeKit merge method guide, [docs/merge_methods.md](https://github.com/arcee-ai/mergekit/blob/main/docs/merge_methods.md)
8. MergeKit examples, [ties.yml](https://github.com/arcee-ai/mergekit/blob/main/examples/ties.yml) and [orcamini-platy-44layer.yml](https://github.com/arcee-ai/mergekit/blob/main/examples/orcamini-platy-44layer.yml)
9. Meng et al., *Locating and Editing Factual Associations in GPT (ROME)*, arXiv [2202.05262](https://arxiv.org/abs/2202.05262) (NeurIPS 2022); [rome.baulab.info](https://rome.baulab.info/)
10. Meng et al., *Mass-Editing Memory in a Transformer (MEMIT)*, arXiv [2210.07229](https://arxiv.org/abs/2210.07229) (ICLR 2023); [memit.baulab.info](https://memit.baulab.info/)
11. Frankle et al., *Linear Mode Connectivity and the Lottery Ticket Hypothesis*, arXiv [1912.05671](https://arxiv.org/abs/1912.05671) (ICML 2020)
12. Neyshabur et al., *What is being transferred in transfer learning?*, arXiv [2008.11687](https://arxiv.org/abs/2008.11687) (NeurIPS 2020)
13. Garipov et al., *Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs*, arXiv [1802.10026](https://arxiv.org/abs/1802.10026) (NeurIPS 2018)
14. Ainsworth et al., *Git Re-Basin*, arXiv [2209.04836](https://arxiv.org/abs/2209.04836)
15. Izmailov et al., *Averaging Weights Leads to Wider Optima and Better Generalization (SWA)*, arXiv [1803.05407](https://arxiv.org/abs/1803.05407) (UAI 2018)
16. Yang et al., *Model Merging in LLMs, MLLMs, and Beyond*, arXiv [2408.07666](https://arxiv.org/abs/2408.07666)
17. He et al., *MergeBench*, arXiv [2505.10833](https://arxiv.org/abs/2505.10833) (NeurIPS 2025 D&B)
18. Deep et al., *DELLA-Merging*, arXiv [2406.11617](https://arxiv.org/abs/2406.11617)
19. Kim et al., *SOLAR 10.7B: Depth Up-Scaling*, arXiv [2312.15166](https://arxiv.org/abs/2312.15166) (NAACL 2024 Industry)
20. *Slerp*, [Wikipedia](https://en.wikipedia.org/wiki/Slerp)
21. *Model Soups* glossary, [Ultralytics](https://www.ultralytics.com/glossary/model-soups)
22. Goliath-120b model card, [Hugging Face](https://huggingface.co/alpindale/goliath-120b)
