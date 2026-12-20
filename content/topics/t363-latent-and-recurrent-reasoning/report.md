# 363 — Latent and recurrent reasoning

**Part:** 09 Large Language Models > Reasoning & Frontiers > Latent and recurrent reasoning
**Status:** done
**Started:** 2026-12-20
**Method:** Primary papers (arXiv full text) → official code/README → independent ARC Prize analysis → source notes → report

## The problem: a transformer spends the same compute on every token

A standard LLM does one fixed-depth forward pass per generated token. The depth of that pass is the same for "2 + 2" and for a proof, so hard problems get no more computation than easy ones (Geiping et al., §1: https://arxiv.org/abs/2502.05171; Wang et al., §1: https://arxiv.org/abs/2506.21734).

Chain-of-thought (CoT) is the usual fix: write intermediate steps as tokens. Each written token is fed back into the context, so the model gets another full forward pass to read it (Hao et al., §1: https://arxiv.org/abs/2412.06769). That works, but it has three costs:

- **It needs reasoning data.** Long CoT traces must be collected or generated, and the model has to be trained to produce them (Geiping et al., §2).
- **It is slow and memory-heavy.** Every reasoning token costs a decode step and a longer context (Geiping et al., §2).
- **It commits early.** A sampled token is one path; alternatives are gone unless the model explicitly backtracks (Hao et al., §1).

Latent reasoning keeps the intermediate state in the continuous hidden space instead of projecting it to words. Two families do this:

1. **Feed the hidden state back as the next input** (Coconut). The model reasons in continuous thoughts, then decodes an answer when it switches back to language mode (Hao et al., §3).
2. **Loop the same block over a hidden state** (recurrent depth). More iterations at test time mean more compute, with the same parameters (Geiping et al., §3; Wang et al., §2).

<figure class="dg">
<svg viewBox="0 0 500 210" role="img" aria-label="Top: chain of thought writes a token, runs a forward pass, reads it, and repeats, so the context grows. Bottom: latent recurrence runs the same block over a state for r iterations, so compute grows but the context does not.">
<text class="h" x="20" y="22">Chain of thought: compute lives in the context</text>
<rect class="bx" x="20" y="34" width="70" height="30" rx="4"/>
<text class="s" x="55" y="53" text-anchor="middle">token</text>
<path class="ln" d="M90,49 H130" marker-end="url(#t363a)"/>
<rect class="bxa" x="132" y="34" width="90" height="30" rx="4"/>
<text class="s" x="177" y="53" text-anchor="middle">forward pass</text>
<path class="ln" d="M222,49 H262" marker-end="url(#t363a)"/>
<rect class="bx" x="264" y="34" width="70" height="30" rx="4"/>
<text class="s" x="299" y="53" text-anchor="middle">token</text>
<path class="ln" d="M334,49 H374" marker-end="url(#t363a)"/>
<rect class="bxa" x="376" y="34" width="90" height="30" rx="4"/>
<text class="s" x="421" y="53" text-anchor="middle">forward pass</text>
<text class="s m" x="20" y="80">context grows every step: more memory, more decode time</text>
<text class="h" x="20" y="116">Latent recurrence: compute lives in the state</text>
<rect class="bx" x="20" y="128" width="80" height="30" rx="4"/>
<text class="s" x="60" y="147" text-anchor="middle">state s0</text>
<rect class="bxa" x="120" y="128" width="100" height="30" rx="4"/>
<text class="s" x="170" y="147" text-anchor="middle">block R</text>
<rect class="bxa" x="240" y="128" width="100" height="30" rx="4"/>
<text class="s" x="290" y="147" text-anchor="middle">block R</text>
<rect class="bxa" x="360" y="128" width="100" height="30" rx="4"/>
<text class="s" x="410" y="147" text-anchor="middle">block R</text>
<path class="la" d="M100,143 H118" marker-end="url(#t363b)"/>
<path class="la" d="M220,143 H238" marker-end="url(#t363b)"/>
<path class="la" d="M340,143 H358" marker-end="url(#t363b)"/>
<text class="s ac" x="170" y="176" text-anchor="middle">same weights</text>
<text class="s ac" x="290" y="176" text-anchor="middle">same weights</text>
<text class="s ac" x="410" y="176" text-anchor="middle">same weights</text>
<text class="s m" x="20" y="200">r iterations = r times the compute, one fixed-size context</text>
<defs><marker id="t363a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker><marker id="t363b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>CoT buys depth by adding tokens; latent recurrence buys depth by reusing one block.</figcaption>
</figure>

## 1. Recurrent depth at scale: Huginn

The clearest "scale it up" demonstration is Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (https://arxiv.org/abs/2502.05171). The model is called Huginn and the checkpoint is on Hugging Face (https://huggingface.co/tomg-group-umd/huginn-0125).

### Architecture: prelude, core, coda

Three groups of transformer layers (Geiping et al., §3.1):

| Group | Role | Layers in the 3.5B model |
|---|---|---|
| Prelude `P` | embed input tokens into latent space | 2 |
| Core `R` | the recurrent block, applied `r` times | 4, shared |
| Coda `C` | un-embed and predict the next token | 2 |

With input `x`, embedded input `e = P(x)`, a random initial state `s0 ~ N(0, σ²I)` and `r` iterations:

```text
s_i = R(e, s_(i-1))   for i = 1..r
p    = C(s_r)
```

Two design details matter (Geiping et al., §3.1):

- **Input injection.** `e` goes into the core block at *every* iteration, not just at the start. The paper's analogy is gradient descent: the update needs the data at each step, or the iteration has no stable data-dependent solution.
- **Random initial state.** Starting from noise and iterating makes the final state less dependent on the initialization ("path independence"), which is what lets the model run more iterations at test time than it saw in training.

The core block is an adapter that concatenates `s` and `e` back to width `h`, then the transformer layers. At `r = 32`, the 8 unique layers unfold to `2 + 4·32 + 2 = 132` effective layers (Geiping et al., §3.2).

### Training: random depth, truncated backprop

- For each sequence, sample the number of iterations `r` from a log-normal Poisson distribution (mean `r̄ = 32`, σ = 1/2). The model is trained on the *expectation* over depths, so it works at any depth at test time (Geiping et al., §3.3, Eq. 1–2).
- Backprop only through the last `k = 8` iterations. Activation memory is then independent of `r`, which is what makes the heavy-tailed depth distribution affordable. The prelude still gets gradients because `e` is injected every step (Geiping et al., §3.3).

The large run: 3.5B parameters (1.5B prelude+coda, 1.5B core, 0.5B embedding), 800B tokens on AMD MI250X GPUs at Oak Ridge Frontier, context 4096 (Geiping et al., §4.1–4.2; https://huggingface.co/tomg-group-umd/huginn-0125).

### What test-time scaling buys

- Benchmark scores rise with recurrence at inference. On GSM8K CoT (strict/flexible): 34.80/42.08 at `r = 32`, versus 0.00/0.00 at `r = 1` and 32.60/34.57 without a system prompt (Geiping et al., Table 2 and Table 4).
- The authors describe the compute at high `r` as equivalent to a 50B-parameter dense transformer at inference, from a 3.5B-parameter model (Geiping et al., abstract, §5.1). The model card gives the memory rule `num_steps · 1.5B + 2B` materialized parameters.
- The non-recurrent twin trained on the same data for 180B tokens is clearly worse on harder tasks (ARC-C 26.96 vs 29.18; GSM8K CoT 1.82/2.20 vs 9.02/10.24 at the same 180B checkpoint) (Geiping et al., Table 4).
- Saturation is task-dependent: easy tasks converge in a handful of iterations, harder ones keep improving; ARC-C also uses more iterations when more few-shot examples are in context (Geiping et al., §5.3).
- The recurrence makes some inference tricks free: per-token adaptive exits (KL threshold 5·10⁻⁴), KV-cache sharing, warm-start continuous CoT, and self-speculative decoding (Geiping et al., §6.1–6.4).
- Probing the latent trajectory shows arithmetic-like behavior emerging: states orbit in a plane for numbers, and some tokens act like "sliders" that count iterations (Geiping et al., §7).

This is the "scaling test-time compute with recurrent depth" leg of the topic: latent iteration is a third scaling axis beside more parameters and more CoT tokens.

## 2. Coconut: feed the thought back as an embedding

Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space* (https://arxiv.org/abs/2412.06769), keep the LLM but change what goes into the next position.

Normally the model maps the last hidden state `h_t` through the LM head to a token and embeds that token again. Coconut skips both steps: in "latent mode" the last hidden state is used directly as the next input embedding (Hao et al., §3). Special `<bot>` and `<eot>` tokens mark the start and end of latent mode.

Training is a multi-stage curriculum. Stage `k` replaces the first `k` language reasoning steps with `k·c` continuous thoughts, supervised by the loss on the remaining text (Hao et al., §3). The continuous thought is never trained to reproduce the removed words; it only has to help predict what comes next.

Results (GPT-2 base, Hao et al., Table 1):

| Method | GSM8K acc | ProntoQA acc | ProsQA acc | ProsQA tokens |
|---|---:|---:|---:|---:|
| CoT | 42.9 | 98.8 | 77.5 | 49.4 |
| No-CoT | 16.5 | 93.8 | 76.7 | 8.2 |
| Coconut | 34.1 | 99.8 | 97.0 | 14.2 |

Coconut loses to CoT on GSM8K but wins on the search-heavy ProsQA with far fewer tokens. Probing the latent thoughts shows why: a continuous thought can hold several candidate next steps at once, so the model behaves like a breadth-first search that prunes paths, instead of a greedy decode that commits to one (Hao et al., §4). The Huginn paper frames Coconut as a limited form of depth recurrence, trained by finetuning rather than from scratch (Geiping et al., §6.3).

## 3. HRM: two timescales, one answer

Wang et al., *Hierarchical Reasoning Model* (https://arxiv.org/abs/2506.21734; code https://github.com/sapientinc/HRM), is the paper that made tiny recurrent reasoners famous. It has 27M parameters and trains on about 1000 examples, with no pretraining and no CoT data.

### The two modules

HRM keeps two hidden states and two networks (Wang et al., §2):

- **H module** (high level): updated once per cycle; slow, abstract planning.
- **L module** (low level): updated every step; fast, detailed computation.

For `N` cycles of `T` low-level steps:

```text
z_L^i = f_L(z_L^(i-1), z_H^(i-1), x)
z_H^i = f_H(z_H^(i-1), z_L^i)   only when i mod T == 0
```

The paper calls the effect **hierarchical convergence**. A plain RNN converges too fast: once its state reaches a fixed point, later steps do nothing. Here the L module converges within a cycle, then the H update changes the context and "resets" L, so the system keeps doing useful work for many steps (Wang et al., §2, "Hierarchical convergence").

### Deep supervision

The whole forward pass is a *segment*. HRM runs up to `N_sup = 16` segments on the same example. Each segment starts from the previous segment's `(z_H, z_L)`, but those states are `detach()`ed, so gradients do not flow across segments (Wang et al., §2, "Deep supervision"; pseudocode in Fig. 4).

Each segment computes a loss and takes an optimizer step. The result is very deep computation without backpropagating through all of it: the paper counts `n_layers · (n+1) · T · N_sup = 4 · 3 · 2 · 16 = 384` effective layers from 4-layer modules (Wang et al., §2; arithmetic also in Jolicoeur-Martineau, §2.6).

### One-step gradient instead of BPTT

Backprop through the whole unrolled recurrence costs `O(T)` memory. HRM instead assumes the recurrence reaches a fixed point, applies the Implicit Function Theorem, and approximates the gradient by backpropagating only the last `f_L` and `f_H` evaluations. That gives `O(1)` memory (Wang et al., §2, "Approximate gradient"; the argument follows the Deep Equilibrium Model of Bai et al., 2019).

### ACT by Q-learning

A `Q` head reads `z_H` and predicts values for `halt` and `continue`. The halt target is 1 when the current answer is correct; the continue target is the best Q value at the next segment. This is trained as an episodic MDP. ACT is used during *training* to stop early and move to fresh data; at test time the full `M_max` segments can be run, and more segments improve some tasks (Wang et al., §2, "ACT" and "Inference-time scaling").

### Results and independent check

The paper reports 40.3% on ARC-AGI-1 (public evaluation), 55% on Sudoku-Extreme and 74.5% on Maze-Hard with 27M parameters (Wang et al., abstract and §1; the Sudoku/Maze numbers are also in Jolicoeur-Martineau, Table 4).

ARC Prize verified HRM independently and analyzed which part does the work (https://arcprize.org/blog/hrm-analysis):

- Verified scores are lower: ARC-AGI-1 32% and ARC-AGI-2 2% on the semi-private sets, versus 40.3% public evaluation.
- The "hierarchical" H/L architecture had only a small effect; a same-size plain transformer came within ~5 points without tuning.
- The **outer refinement loop** (deep supervision) was the big driver: going from 1 to 2 loops added 13 points, and 1 to 8 loops roughly doubled public-eval performance.
- Cross-task transfer was limited: training only on the 400 evaluation tasks still reached 31%, versus 41%, suggesting the model is closer to zero-pretraining test-time training than to a general reasoner.
- Augmentation mattered, but 300 augmentations were close to 1000.

## 4. TRM: three nested loops

Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks* (https://arxiv.org/abs/2510.04871; code https://github.com/SamsungSAILMontreal/TinyRecursiveModels), simplifies HRM to one 2-layer network and gets better generalization.

### The reinterpretation

The HRM "hierarchy" is renamed into two ordinary variables (Jolicoeur-Martineau, §4.2):

- `z_H` is just the current embedded answer `y`.
- `z_L` is a latent reasoning feature `z` that does not decode to a solution directly, but helps produce the next answer.

So there is no hierarchy: the model keeps the question `x`, a proposed answer `y`, and a reasoning state `z`. It updates `z` from `(x, y, z)`, then updates `y` from `(z, y)`.

### The three nested loops

The TRM pseudocode (Jolicoeur-Martineau, Fig. 3) has three nested loops:

```text
for each supervision step (up to N_sup = 16):     # outer: deep supervision
    for T-1 cycles without gradient:               # middle: answer refinement
        for i in 1..n:  z = net(x, y, z)           # inner: latent reasoning
        y = net(y, z)
    for i in 1..n:  z = net(x, y, z)               # one cycle with gradient
    y = net(y, z)
    detach y, z
```

With the paper's defaults `T = 3` and `n = 6` (README: `H_cycles=3`, `L_cycles=6`):

| Loop | Count | What it does |
|---|---|---|
| Outer (deep supervision) | up to 16 | carry `(y, z)`, detach, step optimizer |
| Middle (deep recursion) | `T = 3` | `T-1` no-grad cycles improve `y` and `z`, 1 cycle with gradient |
| Inner (latent recursion) | `n = 6` | update `z` six times before touching `y` |

### Phase A and Phase B

Inside one latent recursion there are two phases:

- **Phase A (reasoning):** `z = net(x, y, z)`, repeated `n` times. The answer `y` is held fixed while the reasoning state is refined.
- **Phase B (refining):** `y = net(y, z)`. The improved reasoning state is used to update the answer.

Then the answer cycles repeat: Phase A again from the improved `y`, Phase B again, and so on.

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="One TRM latent recursion: six updates of the latent state z with the answer y fixed, then one update of the answer y from z. The cycle repeats three times, then the states are detached and the supervision step ends.">
<text class="h" x="20" y="22">One answer cycle (T = 1 of 3), n = 6</text>
<text class="s m" x="20" y="52">Phase A: reason</text>
<rect class="bxa" x="130" y="34" width="70" height="30" rx="4"/>
<text class="s mono" x="165" y="53" text-anchor="middle">net(x,y,z)</text>
<rect class="bxa" x="216" y="34" width="70" height="30" rx="4"/>
<text class="s mono" x="251" y="53" text-anchor="middle">net(x,y,z)</text>
<rect class="bxa" x="302" y="34" width="70" height="30" rx="4"/>
<text class="s mono" x="337" y="53" text-anchor="middle">net(x,y,z)</text>
<text class="s m" x="400" y="53">× 6</text>
<path class="la" d="M200,49 H214" marker-end="url(#t363c)"/>
<path class="la" d="M286,49 H300" marker-end="url(#t363c)"/>
<text class="s m" x="130" y="82">y is fixed; only z changes</text>
<text class="s m" x="20" y="122">Phase B: refine</text>
<rect class="bxo" x="130" y="104" width="70" height="30" rx="4"/>
<text class="s mono" x="165" y="123" text-anchor="middle">net(y,z)</text>
<text class="s ok" x="216" y="123">new answer y</text>
<path class="la" d="M372,49 V104 H202" marker-end="url(#t363c)"/>
<text class="s m" x="20" y="164">repeat the cycle T = 3 times, then:</text>
<rect class="bxw" x="130" y="176" width="150" height="30" rx="4"/>
<text class="s mono" x="205" y="195" text-anchor="middle">detach(y, z)</text>
<text class="s m" x="292" y="195">next supervision step</text>
<text class="s m" x="20" y="232">outer loop = up to 16 supervision steps, each one optimizer step</text>
<defs><marker id="t363c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
</svg>
<figcaption>Phase A spends the compute on z; Phase B turns z into a better answer.</figcaption>
</figure>

### What TRM changed from HRM

| Change | HRM | TRM | Effect on Sudoku-Extreme (Jolicoeur-Martineau, Table 1) |
|---|---|---|---|
| Networks | two, 4 layers each | one network, 2 layers | 82.4 → 87.4 |
| Gradient through recursion | 1-step approximation (last 2) | full backward through one complete recursion | 56.5 → 87.4 |
| Recursion before the gradient step | none | `T-1` no-grad cycles | part of the above |
| ACT | Q-learning, two forward passes | halt BCE only, one forward pass | 86.1 (with ACT) vs 87.4 |
| Weight averaging | none | EMA | 79.9 → 87.4 |
| Attention | self-attention | MLP for small fixed context (Sudoku) | 74.7 → 87.4 |

The ablation is the important lesson: the 1-step gradient approximation (borrowed from HRM) is the single biggest loss. Backpropagating through a full recursion, at 2 layers, is much better. Also note that a 4-layer model with `n = 3` was worse (79.5) than the 2-layer model with `n = 6` (87.4): with little data, more depth overfits, and more recursion generalizes.

### Results

From Jolicoeur-Martineau, Tables 4–5 (ARC with 2 tries):

| Model | Params | ARC-AGI-1 | ARC-AGI-2 | Sudoku-Extreme | Maze-Hard |
|---|---:|---:|---:|---:|---:|
| HRM | 27M | 40.3 | 5.0 | 55.0 | 74.5 |
| TRM | 7M | 44.6 | 7.8 | 87.4 | 85.3 |

For reference, the same paper lists DeepSeek R1 (671B) at 15.8/1.3 ARC-1/2, o3-mini-high at 34.5/3.0, and Gemini 2.5 Pro 32K at 37.0/4.9 (Jolicoeur-Martineau, Table 5). The abstract rounds TRM to 45% and 8%.

The "100x" framing: the comparison is parameter efficiency. TRM has ~4x fewer parameters than HRM and roughly 10⁵ fewer than a 671B LLM, while scoring higher than most of those LLMs on ARC-AGI-1. It is not a 100x speedup claim, and the paper itself does not claim general reasoning: these are supervised puzzle solvers, not generative models (Jolicoeur-Martineau, §6).

## 5. Deep supervision, in one place

Deep supervision is the outer loop shared by HRM and TRM:

1. Run a segment (a full forward pass through the recurrence).
2. Compute the loss on the segment's answer.
3. Detach the hidden state, backprop within the segment only, take an optimizer step.
4. Repeat with the detached state as the new starting point.

Why it helps:

- **Memory stays flat.** The graph is only one segment deep, however many segments run (Wang et al., §2).
- **It is a residual connection through depth.** Each segment can only improve on the last one, which is why 16 segments behave like a network hundreds of layers deep (Jolicoeur-Martineau, §2.6).
- **It regularizes.** Detaching is a 1-step approximation of the gradient of the recursive process, and the paper notes it works better than Jacobian-based regularization for deep equilibrium models (Wang et al., §2).

The independent ARC Prize ablation is the strongest evidence: deep supervision doubled ARC accuracy (19% to 39%), while hierarchical recursion only moved it from 35.7% to 39.0% (quoted in Jolicoeur-Martineau, §1; https://arcprize.org/blog/hrm-analysis).

## 6. Adaptive computation time, in one place

ACT (Graves, 2016: https://arxiv.org/abs/1603.08983) lets a recurrent network learn how many steps to take between input and output. It is deterministic and differentiable: a halting unit produces a probability per step, and the network is trained with a cost penalty for the ponder time.

How each model uses it:

- **HRM:** a Q-head predicts halt/continue values; Q-learning targets come from the next segment. TRM notes that this needs an extra forward pass to compute the continue target (Jolicoeur-Martineau, §3.2). It saves training time (less than 2 segments on average on Sudoku-Extreme) and the paper shows inference-time scaling by raising `M_max` (Wang et al., §2).
- **TRM:** drops the continue loss and the extra pass; a single BCE loss trains the halt head. Accuracy was not hurt (86.1 with full ACT vs 87.4 with the simpler halt head), so the halting is optional overhead, not the source of the gains (Jolicoeur-Martineau, §4.6).
- **Huginn:** no trained halting at all; it exits when the KL divergence between successive latent steps falls below a threshold, zero-shot (Geiping et al., §6.1).

## What is solid, what is open

Solid:

- Recurrence in depth is a real compute axis: the same weights run more times buy accuracy, and the model can be trained on a distribution of depths (Geiping et al.; Wang et al.; Jolicoeur-Martineau).
- On small-data puzzle tasks, a tiny recurrent network trained from scratch beats much larger pretrained LLMs (HRM 27M, TRM 7M on ARC-AGI-1).
- Deep supervision is the part of HRM that matters most in independent ablation (ARC Prize).
- Simpler is better in this regime: one 2-layer network with full recursion beat two 4-layer networks with a 1-step gradient (TRM).

Open:

- **Why recursion generalizes is not explained.** TRM's own conclusion says the question remains open, with overfitting as a suspicion.
- **These are supervised solvers, not generative reasoners** (TRM conclusion). Extending them to multiple valid answers and open-ended tasks is future work.
- **ARC numbers are public-eval.** Semi-private verification is lower for HRM, and no such verification exists yet for TRM in these papers.
- **The "hierarchy" story is weak.** HRM's H/L split is best read as answer + latent state (TRM's reinterpretation), not as a brain hierarchy.
- **Scaling is untested.** 7M and 27M parameters are tiny; whether the same recursion recipe wins on large models is the next question.

## Sources

- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, arXiv:2502.05171 (full text v2, model card).
- Wang et al., *Hierarchical Reasoning Model*, arXiv:2506.21734 (full text v4, official code).
- Jolicoeur-Martineau, *Less is More: Recursive Reasoning with Tiny Networks*, arXiv:2510.04871 (full text v1, official code).
- Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut), arXiv:2412.06769 (full text v4).
- Graves, *Adaptive Computation Time for Recurrent Neural Networks*, arXiv:1603.08983 (abstract).
- Dehghani et al., *Universal Transformers*, arXiv:1807.03819 (abstract).
- ARC Prize Foundation, *The Hidden Drivers of HRM's Performance on ARC-AGI*, https://arcprize.org/blog/hrm-analysis.
- Bai et al., *Deep Equilibrium Models*, NeurIPS 2019 (cited by both HRM and TRM).
