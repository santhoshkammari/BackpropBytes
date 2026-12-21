# 204 — Reproducibility: Fighting Nondeterminism

**Part:** 05 Deep Learning > Making Training Work — Regularization, Debugging, Monitoring, Tuning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

A training run is a long chain of floating-point operations fed by pseudo-random numbers. Two runs of the same script, on the same data, with the same seed, can still end with different losses. The job of "reproducibility" is to know exactly which differences are intentional (a new seed, a new data order) and which are noise (a kernel that summed in a different order, an algorithm the GPU driver picked by timing it).

The framing that keeps this sane: reproducibility is a property of a **pipeline**, not of a single `manual_seed()` call. A seed controls the *stream* of random numbers. It does not control the order in which a GPU adds them, the algorithm cuDNN picks, the library versions, or the order in which files came back from the filesystem.

PyTorch states the limit plainly: "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds." (https://docs.pytorch.org/docs/stable/notes/randomness.html). Everything in this note is about narrowing that gap and measuring what is left.

---

## 1. The word problem: four different claims

Before touching a seed, separate the claims. Plesser's history of the terminology (Frontiers in Neuroinformatics, 2018, https://doi.org/10.3389/fninf.2017.00076) collects the Association for Computing Machinery definitions:

- **Repeatability** (same team, same experimental setup): "a researcher can reliably repeat her own computation."
- **Replicability** (different team, same experimental setup): "an independent group can obtain the same result using the author's own artifacts."
- **Reproducibility** (different team, different experimental setup): "an independent group can obtain the same result using artifacts which they develop completely independently."

Plesser also notes the terminologies conflict: many machine-learning papers say "reproducible" when the ACM would say "replicable". Whichever words you use, write down which of the three you mean.

Two more words that get mixed in:

- **Determinism** is a property of a program: given the same inputs and the same environment, it produces exactly the same output, bit for bit. This is the narrowest claim.
- **Statistical reproducibility** is the widest: a new seed, a new machine, or a new implementation still reaches the same *conclusion* ("A beats B by more than noise").

<figure class="dg">
<svg viewBox="0 0 480 250" role="img" aria-label="Three rows: Repeat asks for the same bits from the same team, machine and seed; Replicate asks for the same number from the author's artifacts on a new machine; Reproduce asks for the same conclusion from independent code and data.">
<text class="h" x="20" y="22">Three questions hidden in "reproducible"</text>
<rect class="bxo" x="20" y="38" width="440" height="54" rx="6"/>
<text class="h" x="36" y="61">Repeat</text>
<text class="s m" x="36" y="81">same team · same machine · same seed</text>
<text class="s ok" x="444" y="70" text-anchor="end">same bits</text>
<rect class="bxa" x="20" y="104" width="440" height="54" rx="6"/>
<text class="h" x="36" y="127">Replicate</text>
<text class="s m" x="36" y="147">different team · author's artifacts · new machine</text>
<text class="s ac" x="444" y="136" text-anchor="end">same number ± drift</text>
<rect class="bx" x="20" y="170" width="440" height="54" rx="6"/>
<text class="h" x="36" y="193">Reproduce</text>
<text class="s m" x="36" y="213">different team · independent code and data</text>
<text class="s m" x="444" y="202" text-anchor="end">same conclusion</text>
</svg>
<figcaption>Top to bottom the claim gets weaker and the evidence gets stronger: bits, then numbers, then the conclusion.</figcaption>
</figure>

Why bother with the weaker claims? Because a single number from a single seed is a weak measurement. Picard scanned up to 10,000 seeds on CIFAR-10 and found "it is surprisingly easy to find an outlier that performs much better or much worse than the average" (https://arxiv.org/abs/2109.08203). Bouthillier et al. modelled the whole benchmarking process and found variance from data sampling, parameter initialization and hyperparameter choice all matter; adding more sources of variation to an imperfect estimator can approach the ideal estimator at a 51-fold reduction in compute cost (https://arxiv.org/abs/2103.03098). Henderson et al. reached the same conclusion for reinforcement learning: non-determinism in environments plus intrinsic method variance make reported improvements hard to interpret without significance metrics (https://arxiv.org/abs/1709.06560). Melis et al. showed the evaluation setup itself can flip conclusions: standard LSTMs, properly regularized and tuned, beat newer architectures on language modelling (https://arxiv.org/abs/1707.05589).

So: determinism is a tool for debugging. Reproducibility is a claim about a report. Do not confuse the two.

---

## 2. Where nondeterminism enters

Four layers, from "you asked for it" to "the universe did it":

| Layer | Examples | What controls it |
|---|---|---|
| **Randomness** | weight init, dropout, augmentation, shuffle order, worker seeds | seeds, generator objects, data order |
| **Numerics** | reduction order, atomics, split-K, TF32, fp16 reductions | deterministic flags, dtypes, kernel choice |
| **Environment** | library versions, CUDA/driver/cuDNN/NCCL, GPU model and count, CPU, hash seed | lockfiles, containers, recorded versions |
| **Experiment** | hyperparameters, data version and splits, metric, evaluation code | config files, data hashes, git commit |

Most "it doesn't reproduce" stories die at layer 3 or 4, not at the GPU. A missing `git commit`, an unrecorded tokenizer version or a shuffled DataFrame costs more reproductions than atomics do.

The rest of this note walks the layers in the order a practitioner meets them: seeding, data order, stochastic ops, GPU numerics, cuDNN, deterministic algorithms, checklist.

---

## 3. Seeding

A seed is the initial state of a pseudo-random number generator (PRNG). Same PRNG, same seed, same sequence of calls -> same numbers.

**Every library has its own generator.** Seeding one does not seed the others:

- Python: `random.seed(0)` (https://docs.python.org/3/library/random.html).
- NumPy global legacy RNG: `np.random.seed(0)`.
- NumPy modern generators: `np.random.default_rng(0)` returns a `Generator` object; it is *not* the global RNG. PyTorch's docs warn that libraries may use `Generator` objects "and those will need to be seeded consistently as well" (https://docs.pytorch.org/docs/stable/notes/randomness.html).
- PyTorch CPU and CUDA: `torch.manual_seed(0)` seeds "the RNG for all devices (both CPU and CUDA)"; `torch.cuda.manual_seed_all(0)` seeds all GPUs. Each CUDA device has its own generator.

**Hash order is a hidden seed.** Python hashes strings with a per-process salt by default, so the iteration order of a `set` of strings changes between runs. `PYTHONHASHSEED` fixes it, and it must be set *before the interpreter starts* (https://docs.python.org/3/using/cmdline.html). If a dataset is built from a set, or a dict keyed by strings, this alone changes the data order.

**Workers get derived seeds.** In a `DataLoader` with `num_workers > 0`, each worker's PyTorch seed is `base_seed + worker_id`, where `base_seed` comes from the main process RNG (or from the `generator` argument). The docs explicitly warn that "seeds for other libraries may be duplicated upon initializing workers", so `worker_init_fn` should seed NumPy and `random` too (https://docs.pytorch.org/docs/stable/data.html).

**Seeding well:**

```python
import random, numpy as np, torch
SEED = 0
random.seed(SEED)
np.random.seed(SEED)                 # legacy global RNG
torch.manual_seed(SEED)              # CPU + all CUDA devices
# plus one generator per concern, instead of sharing the global stream:
data_gen = torch.Generator().manual_seed(SEED)
```

**A seed is not a result.** The same seed on a different PyTorch release, a different GPU or CPU instead of GPU can produce different numbers -- PyTorch says so in the first paragraph of its reproducibility notes. Report the seed *and* the environment.

**Seeds are for error bars, not for model selection.** Choosing the seed that scored best on the test set is a hyperparameter search over one number with no held-out data, and it inflates the reported result. Run N seeds, report mean and standard deviation, and pick the configuration by validation performance averaged over seeds.

HuggingFace's `TrainingArguments` reflects this split: `seed` (default 42) for training, `data_seed` for the data samplers, and `full_determinism` to enable `enable_full_determinism()` for distributed runs at a performance cost (https://huggingface.co/docs/transformers/main_classes/trainer).

---

## 4. Data order

If the model and the seed are fixed, the order of examples is the next biggest lever. Different order = different gradients = different weights, even in exact arithmetic.

**The chain, in order:**

1. **The sampler decides the indices.** `DataLoader(shuffle=True)` builds a `RandomSampler`. Its randomness comes from the global torch RNG unless you pass `generator=g`; passing a dedicated generator keeps data order independent of model-side random calls.
2. **The main process sends indices to workers.** For map-style datasets, "any shuffle randomization is done in the main process" (DataLoader docs).
3. **Each worker transforms its share.** Worker `i` starts from `base_seed + i`; if augmentations use NumPy or `random`, seed those in `worker_init_fn` or the workers repeat each other's random numbers.
4. **Batches come back.** With `in_order=True` (default) they are returned in the order produced. The docs warn that `in_order=False` "can harm reproducibility" and skew the data distribution.
5. **Next epoch.** A new epoch needs `sampler.set_epoch(epoch)` in distributed training, or `DistributedSampler` shuffles identically every epoch (source: `torch/utils/data/distributed.py`, installed torch).

**Padding is duplication.** `DistributedSampler(drop_last=False)` adds extra indices so every rank gets the same count. Some samples are therefore seen twice per epoch; `drop_last=True` removes the tail instead. Which one you picked changes the effective dataset and must be recorded.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A generator with seed 0 feeds a RandomSampler, which yields indices 3, 2, 1, 4. Indices fan out to worker 0 with seed base plus 0 and worker 1 with seed base plus 1; each worker augments and tokenizes, then batches return in order to the training step.">
<defs><marker id="p204da" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One epoch of data, in order</text>
<rect class="bxa" x="20" y="38" width="140" height="42" rx="5"/>
<text class="s mono" x="90" y="55" text-anchor="middle">torch.Generator</text>
<text class="s mono" x="90" y="71" text-anchor="middle">seed = 0</text>
<path class="ln" d="M160,59 H198" marker-end="url(#p204da)"/>
<rect class="bx" x="200" y="38" width="120" height="42" rx="5"/>
<text class="s mono" x="260" y="63" text-anchor="middle">RandomSampler</text>
<path class="ln" d="M320,59 H358" marker-end="url(#p204da)"/>
<rect class="bx" x="360" y="38" width="100" height="42" rx="5"/>
<text class="s" x="410" y="55" text-anchor="middle">indices</text>
<text class="s mono ok" x="410" y="71" text-anchor="middle">3, 2, 1, 4</text>
<path class="ln" d="M410,80 V96 H130 V116" marker-end="url(#p204da)"/>
<path class="ln" d="M410,80 V96 H350 V116" marker-end="url(#p204da)"/>
<rect class="bx" x="40" y="120" width="180" height="44" rx="5"/>
<text class="s mono" x="130" y="138" text-anchor="middle">worker 0</text>
<text class="s m" x="130" y="155" text-anchor="middle">seed = base + 0</text>
<rect class="bx" x="260" y="120" width="180" height="44" rx="5"/>
<text class="s mono" x="350" y="138" text-anchor="middle">worker 1</text>
<text class="s m" x="350" y="155" text-anchor="middle">seed = base + 1</text>
<path class="ln" d="M130,164 V186" marker-end="url(#p204da)"/>
<path class="ln" d="M350,164 V186" marker-end="url(#p204da)"/>
<rect class="bx" x="40" y="190" width="180" height="36" rx="5"/>
<text class="s" x="130" y="213" text-anchor="middle">augment / tokenize</text>
<rect class="bx" x="260" y="190" width="180" height="36" rx="5"/>
<text class="s" x="350" y="213" text-anchor="middle">augment / tokenize</text>
<path class="ln" d="M130,226 V244 H218" marker-end="url(#p204da)"/>
<path class="ln" d="M350,226 V244 H262" marker-end="url(#p204da)"/>
<rect class="bxo" x="120" y="248" width="240" height="36" rx="5"/>
<text class="s" x="240" y="271" text-anchor="middle">batches, in order -> training step</text>
<text class="s m" x="20" y="310">Seed 0 gives 3, 2, 1, 4; seed 1 gives 4, 2, 0, 5.</text>
</svg>
<figcaption>The sampler is the single source of order; workers only transform their share, each from a derived seed.</figcaption>
</figure>

**Other order leaks:**

- `os.listdir()` returns entries "in arbitrary order" (Python docs). Sort it, or a dataset built from folder order changes between runs and filesystems.
- `glob()` order is filesystem-dependent; sort it.
- `set` / `dict` iteration of strings depends on the hash seed.
- Database queries without `ORDER BY` return arbitrary order.
- `drop_last=False` gives a smaller last batch whose size depends on dataset length.
- Different batch size changes the shape of every reduction, so it changes the numbers even with the same data. A concrete check: one SGD step on a batch of 8 versus two accumulated batches of 4 (each loss divided by 2) left the weights different by 3.7e-9 -- small, but training amplifies it.

**Resuming is where order quietly breaks.** A checkpoint that stores only model weights restarts the sampler from epoch 0 and the RNG from a fresh seed. To continue exactly, save the epoch, the sampler's state (or `set_epoch`), the generator state, and the RNG states of every library. HuggingFace's docs are blunt about a related trap: `ignore_data_skip` controls whether the Trainer fast-forwards the data to the checkpoint step; skipping "will begin faster (as that skipping step can take a long time) but will not yield the same results as the interrupted training would have."

---

## 5. Stochastic operations

Any operation that draws from an RNG is part of one long sequence: weight init, dropout, data augmentation, random crops, masking, negative sampling, noise, shuffling. Two consequences follow.

**1. Call order is part of the program.** Adding one draw shifts every later draw. With torch:

```python
torch.manual_seed(0); a = torch.randn(3)
torch.manual_seed(0); _ = torch.randn(1); b = torch.randn(3)
torch.equal(a, b)   # False
```

**2. Separate generators decouple unrelated code.** With `g1`, `g2` each seeded once, drawing from `g2` between two `g1` draws leaves the second `g1` draw unchanged. That is the practical fix for "I added an augmentation and my dropout mask changed".

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Top: one shared stream feeding init, shuffle, an extra draw, augment and dropout, where the extra draw shifts every later value. Bottom: separate streams per concern, seed A to init, seed B to shuffle and augment, seed C to dropout, seed D to workers, where adding a call in one row leaves the others unchanged.">
<defs><marker id="p204rb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">One shared stream</text>
<rect class="bx" x="20" y="32" width="76" height="30" rx="4"/>
<text class="s" x="58" y="52" text-anchor="middle">init</text>
<rect class="bx" x="104" y="32" width="76" height="30" rx="4"/>
<text class="s" x="142" y="52" text-anchor="middle">shuffle</text>
<rect class="bxa" x="188" y="32" width="76" height="30" rx="4"/>
<text class="s ac" x="226" y="52" text-anchor="middle">extra</text>
<rect class="bx" x="272" y="32" width="76" height="30" rx="4"/>
<text class="s" x="310" y="52" text-anchor="middle">augment</text>
<rect class="bx" x="356" y="32" width="76" height="30" rx="4"/>
<text class="s" x="394" y="52" text-anchor="middle">dropout</text>
<path class="ln" d="M96,47 H100" marker-end="url(#p204rb)"/>
<path class="ln" d="M180,47 H184" marker-end="url(#p204rb)"/>
<path class="la" d="M264,47 H268" marker-end="url(#p204rb)"/>
<path class="ln" d="M348,47 H352" marker-end="url(#p204rb)"/>
<text class="s wa" x="20" y="84">the extra call shifts every later draw: dropout gets a different mask</text>
<text class="h" x="20" y="120">One stream per concern</text>
<rect class="bxa" x="20" y="134" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="153" text-anchor="middle">seed A</text>
<path class="ln" d="M116,148 H156" marker-end="url(#p204rb)"/>
<rect class="bx" x="160" y="134" width="200" height="28" rx="4"/>
<text class="s" x="260" y="153" text-anchor="middle">weight init</text>
<rect class="bxa" x="20" y="170" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="189" text-anchor="middle">seed B</text>
<path class="ln" d="M116,184 H156" marker-end="url(#p204rb)"/>
<rect class="bx" x="160" y="170" width="200" height="28" rx="4"/>
<text class="s" x="260" y="189" text-anchor="middle">shuffle + augment</text>
<rect class="bxa" x="20" y="206" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="225" text-anchor="middle">seed C</text>
<path class="ln" d="M116,220 H156" marker-end="url(#p204rb)"/>
<rect class="bx" x="160" y="206" width="200" height="28" rx="4"/>
<text class="s" x="260" y="225" text-anchor="middle">dropout</text>
<rect class="bxa" x="20" y="242" width="96" height="28" rx="4"/>
<text class="s mono" x="68" y="261" text-anchor="middle">seed D</text>
<path class="ln" d="M116,256 H156" marker-end="url(#p204rb)"/>
<rect class="bx" x="160" y="242" width="200" height="28" rx="4"/>
<text class="s" x="260" y="261" text-anchor="middle">DataLoader workers</text>
<text class="s ok" x="20" y="296">adding a call in one row leaves the other rows untouched</text>
</svg>
<figcaption>Shared RNG couples unrelated code; one generator per concern makes each stream independent.</figcaption>
</figure>

**Toolbox:**

- `torch.Generator(device=...)` for an explicit stream; pass it to `DataLoader(generator=...)`, `torch.randn(..., generator=g)`, `nn.Dropout` does not take one directly, so set the global seed/state around it.
- `torch.random.fork_rng()` saves and restores RNG state around a block -- useful for evaluation or a one-off sample that should not perturb training.
- `model.eval()` turns dropout off; it does not turn off augmentation in your data pipeline.
- CUDA generators are per device; seeding device 0 does not seed device 1 (use `manual_seed_all`).
- JAX has no global RNG: keys are explicit values, `jax.random.split` makes independent keys, and reusing a key is a bug (JEP 263, https://jax.readthedocs.io/en/latest/jep/263-prng.html).
- NumPy's `SeedSequence.spawn(n)` gives independent child streams for parallel work (https://numpy.org/doc/stable/reference/random/parallel.html).
- Python's `random` docs note the sequence is reproducible "as long as multiple threads are not running", and that algorithms may change across Python versions.

**Libraries use their own RNG.** torchvision transforms use the global torch RNG; albumentations uses NumPy/random; some tokenizers or samplers carry a `random.Random` instance. Audit the packages you call, not just your own code.

---

## 6. GPU nondeterminism

Here is the whole mechanism in one sentence: **floating-point addition is not associative, and a GPU chooses the order of additions by how it schedules threads and blocks.**

Concrete, exact examples (float32):

- `1e8 + (-1e8) + 1`: left to right gives `1.0`; right to left gives `0.0`, because `-1e8 + 1` rounds straight back to `-1e8`.
- A sequential sum of 64 random floats gave `30.201648712158203`; the same 64 values summed pairwise (a tree) gave `30.201641082763672`.
- Summing one million random floats in order gave `499635.4375`; summing the reversed tensor gave `499635.375`.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Two groupings of 1e8, -1e8 and 1: left to right gives 1.0 because the big numbers cancel first; right to left gives 0.0 because -1e8 plus 1 rounds back to -1e8. Below, 64 random floats sum to 30.201648712158203 sequentially and 30.201641082763672 pairwise.">
<text class="h" x="20" y="22">Adding floats is not associative</text>
<text class="s mono" x="20" y="52">((1e8 + -1e8) + 1)</text>
<text class="s mono ok" x="300" y="52">= 1.0</text>
<text class="s m" x="20" y="72">the big numbers cancel first, so the 1 survives</text>
<text class="s mono" x="20" y="110">(1e8 + (-1e8 + 1))</text>
<text class="s mono wa" x="300" y="110">= 0.0</text>
<text class="s m" x="20" y="130">-1e8 + 1 rounds back to -1e8: the 1 is lost</text>
<path class="gr" d="M20,150 H460"/>
<text class="h" x="20" y="176">The same 64 random floats, two summation orders</text>
<rect class="bx" x="20" y="188" width="210" height="52" rx="5"/>
<text class="s" x="125" y="208" text-anchor="middle">sequential</text>
<text class="s mono" x="125" y="228" text-anchor="middle">30.201648712158203</text>
<rect class="bxa" x="250" y="188" width="210" height="52" rx="5"/>
<text class="s" x="355" y="208" text-anchor="middle">pairwise (tree)</text>
<text class="s mono" x="355" y="228" text-anchor="middle">30.201641082763672</text>
<text class="s m" x="20" y="266">Same inputs, same count, different answer.</text>
</svg>
<figcaption>Different addition order, different last bits. A GPU's thread schedule decides that order.</figcaption>
</figure>

**Where the order comes from on a GPU:**

- **Parallel reductions.** Warps and blocks each add a partial sum, then combine. How many, in what order, depends on the kernel and the launch configuration.
- **Atomics.** `index_add_`, `scatter_add_`, embedding backward, and fused attention backward accumulate into the same memory from many threads. `atomicAdd` does not define an order. The PyTorch docs list these ops as nondeterministic, and the SDPA determinism table says the FlashAttention backward "uses non-deterministic atomic operations by default" while EfficientAttention "may split work across keys (num_splits_key > 1)". With `warn_only=True` the fused backends keep their nondeterministic paths and only warn.
- **GEMM internals.** cuBLAS may pick different internal implementations across concurrent streams; its docs say bit-wise reproducibility holds "when executed on GPUs with the same architecture and the same number of SMs", not across toolkit versions, and not with multiple streams unless the workspace is configured.
- **Precision switches.** TF32 rounds mantissas before multiplying (`torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`); reduced-precision reductions accumulate in fp16/bf16 for speed (`allow_fp16_reduced_precision_reduction`, `allow_bf16_reduced_precision_reduction`). Each changes the numbers, so record them.
- **Different hardware.** A100 vs H100, driver versions, SM counts: different kernels and different reduction trees. PyTorch does not guarantee any of it across platforms.

**Why a tiny difference matters.** Training is a chaotic iterated map. A 1e-7 difference in one gradient changes the next step slightly, which changes data-independent quantities (loss, which examples produce the largest gradient, optimizer moments), and after thousands of steps the two runs can be visibly different. Short runs matching is not evidence that long runs will.

**How to measure it:** run the same step twice in one process and compare with `torch.equal` (bitwise) or `torch.testing.assert_close(..., rtol=0, atol=0)`. If they differ, print the max absolute difference and the relative one. Do it before blaming the data pipeline.

---

## 7. cuDNN algorithms

cuDNN is NVIDIA's library of deep-learning primitives (convolutions, pooling, normalization, attention, RNNs). For one convolution call there are many valid implementations -- different tiling, different use of tensor cores, different accumulation orders -- and cuDNN must pick one.

Two selection modes, exposed by PyTorch:

- `torch.backends.cudnn.benchmark = True`: cuDNN runs several candidate algorithms for each new input shape, times them, and caches the fastest. The choice persists for the process. Because timing is noisy and machine-dependent, "the benchmark may select different algorithms on subsequent runs, even on the same machine" (PyTorch reproducibility notes). Different algorithm -> different numerics.
- `torch.backends.cudnn.benchmark = False`: cuDNN uses its heuristics and picks deterministically for the same shape/version. Faster to start, possibly slower per step.

But `benchmark=False` fixes only *which* algorithm is chosen, not whether that algorithm is deterministic. The same PyTorch page: even with benchmarking off, "that algorithm itself may be nondeterministic, unless either `torch.use_deterministic_algorithms(True)` or `torch.backends.cudnn.deterministic = True` is set." The latter controls only cuDNN convolution behaviour, not other PyTorch ops.

In modern cuDNN (v8+ frontend), the choice is over engines and execution plans rather than the old fixed algorithm enums; `torch.backends.cudnn.benchmark_limit` caps how many cuDNN v8 algorithms are tried when benchmarking (https://docs.pytorch.org/docs/stable/backends.html). The shape of the tensor matters: the benchmark cache is per shape, so a new sequence length or batch size can trigger a fresh (and different) choice.

Practical rule: while debugging, `benchmark=False` and `deterministic=True`; when chasing throughput and only comparing distributions, `benchmark=True` is fine but then you cannot attribute a small metric change to your code.

cuDNN's own documentation also publishes which operations support determinism (https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/reference/determinism.html); check the version you ship with.

---

## 8. Deterministic algorithms

PyTorch exposes a single switch that asks every operation to use a deterministic implementation, and to fail loudly when it cannot:

```python
torch.use_deterministic_algorithms(True)        # warn_only=False by default
# or, to keep running and just warn:
torch.use_deterministic_algorithms(True, warn_only=True)
```

What the docs promise (https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html):

- Normally nondeterministic ops switch to a deterministic implementation where one exists. Examples: CUDA `Conv1d/2d/3d`, `cumsum` for floating/complex CUDA tensors, `index_add` on CUDA, `scatter_add_` on CUDA, `index_copy`, `gather` backward, `Embedding` backward, `interpolate` bilinear backward.
- Ops with no deterministic implementation raise `RuntimeError` (or warn with `warn_only=True`). Examples: `AvgPool3d` backward on CUDA, `AdaptiveAvgPool2d` backward, `NLLLoss` on CUDA, `grid_sample` backward, `EmbeddingBag(mode='max')` backward, `histc`, weighted `bincount`, `put_`.
- It also switches Inductor (torch.compile) into deterministic mode: no matmul padding, no template autotuning, no Triton config autotuning for reductions, no benchmark-based reordering.

Two caveats from the same page:

1. It cannot detect in-place operations on overlapping memory or an `out=` argument that aliases its input; the write order there is still undefined.
2. It is a per-op guarantee, not a whole-program guarantee. Seeds, data order and library versions are still yours to control.

**cuBLAS needs its workspace configured.** Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) *before CUDA is initialized*. cuBLAS's own docs explain why: with multiple streams sharing a handle, the library may choose different internal workspaces; the two settings trade memory for deterministic behaviour (`:4096:8` adds about 24 MiB of GPU footprint, `:16:8` may limit performance) (https://docs.nvidia.com/cuda/cublas/index.html).

**Other frameworks:**

- TensorFlow: `tf.config.experimental.enable_op_determinism()` makes ops deterministic for the same inputs and hardware, "at the expense of lower performance" (https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism).
- JAX: randomness is explicit (keys), so there is no global seed to leak; determinism of the compiled computation is still subject to XLA kernel selection and GPU reductions.
- NumPy/Python: deterministic by default on one thread; the docs only promise the sequence for a given seed and version.

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="A stack of four determinism layers, from narrowest to widest: cudnn.benchmark false fixes algorithm choice; cudnn.deterministic true restricts convolutions; use_deterministic_algorithms covers all PyTorch ops or errors; CUBLAS_WORKSPACE_CONFIG fixes cuBLAS. Seeds and data order are outside the stack.">
<text class="s m" x="20" y="20">seeds choose the path; these flags keep it from wobbling</text>
<rect class="bx" x="90" y="36" width="300" height="50" rx="5"/>
<text class="s mono" x="240" y="56" text-anchor="middle">cudnn.benchmark = False</text>
<text class="s m" x="240" y="74" text-anchor="middle">same algorithm each run</text>
<rect class="bx" x="65" y="100" width="350" height="50" rx="5"/>
<text class="s mono" x="240" y="120" text-anchor="middle">cudnn.deterministic = True</text>
<text class="s m" x="240" y="138" text-anchor="middle">deterministic convolution kernels</text>
<rect class="bxa" x="40" y="164" width="400" height="50" rx="5"/>
<text class="s mono" x="240" y="184" text-anchor="middle">use_deterministic_algorithms(True)</text>
<text class="s m" x="240" y="202" text-anchor="middle">all PyTorch ops: deterministic or error</text>
<rect class="bxw" x="15" y="228" width="450" height="50" rx="5"/>
<text class="s mono" x="240" y="248" text-anchor="middle">CUBLAS_WORKSPACE_CONFIG = :4096:8</text>
<text class="s m" x="240" y="266" text-anchor="middle">deterministic cuBLAS workspace (set before CUDA starts)</text>
<text class="s ok" x="240" y="304" text-anchor="middle">cost: speed. benefit: a difference means your code changed.</text>
</svg>
<figcaption>The flags nest: algorithm choice, then convolutional kernels, then every PyTorch op, plus cuBLAS's workspace. None of them seed anything.</figcaption>
</figure>

---

## 9. Reproducibility checklist

Two checklists, for two different jobs.

### A. Reporting a research result

The Machine Learning Reproducibility Checklist v2.0 (Pineau, April 2020, https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf), used in the NeurIPS reproducibility program (https://arxiv.org/abs/2003.12206), asks for:

- **Models and algorithms:** a clear description of the mathematical setting, algorithm and model; assumptions; complexity analysis.
- **Theoretical claims:** a clear statement and a complete proof.
- **Datasets:** statistics (number of examples), train/validation/test splits, excluded data and preprocessing, a link to the dataset, and for new data the collection process and quality control.
- **Shared code:** dependency specification, training code, evaluation code, pretrained models, and a README with a results table and the exact command for each result.
- **Reported results:** the hyperparameter range and selection method, all final hyperparameters, the exact number of runs, the definition of each metric, central tendency and variation (mean and error bars), average runtime or energy cost, and the computing infrastructure.

### B. A run card for every experiment you launch

The research checklist is for a paper; this is for the person (or agent) who has to rerun *this* job next month:

1. **Code:** git remote, branch, commit hash, and `git status` (clean?).
2. **Environment:** OS, Python, lockfile (`uv.lock`, `pip freeze`, conda env), PyTorch, CUDA, driver, cuDNN, NCCL, GPU model and count, CPU, and the thread environment (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`).
3. **Data:** dataset name and version, split files and their hashes, preprocessing code version, tokenizer version.
4. **Seeds:** the run seed, plus any data/augmentation/model seeds, and `PYTHONHASHSEED`.
5. **Flags:** `cudnn.benchmark`, `cudnn.deterministic`, `use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG`, TF32 settings, AMP dtype.
6. **Command:** the exact entry point and config file, with no interactive state.
7. **Hardware and tolerance:** what the result should match bitwise, and what only statistically.
8. **Checkpoint:** model, optimizer, scheduler, scaler, epoch, sampler state, and RNG states (`torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`, NumPy, Python).
9. **Metrics:** every run's result, not only the best; mean and standard deviation over N seeds.
10. **Verification:** run twice with one seed and diff the weights bitwise; run 3-5 seeds and report the spread; run once on another machine and compare statistically.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="A run card with twelve checkbox items in two columns: code at commit, lockfile and versions, CUDA driver cuDNN, GPU model and count, dataset and split hash, all seeds, determinism flags, exact command, checkpoint including RNG, metrics over N seeds, expected result and tolerance, two-run check.">
<text class="h" x="20" y="22">Run card: what to record</text>
<rect class="bx" x="20" y="42" width="12" height="12" rx="2"/><text class="s" x="40" y="53">code @ commit</text>
<rect class="bx" x="20" y="70" width="12" height="12" rx="2"/><text class="s" x="40" y="81">lockfile + versions</text>
<rect class="bx" x="20" y="98" width="12" height="12" rx="2"/><text class="s" x="40" y="109">CUDA / driver / cuDNN</text>
<rect class="bx" x="20" y="126" width="12" height="12" rx="2"/><text class="s" x="40" y="137">GPU model + count</text>
<rect class="bx" x="20" y="154" width="12" height="12" rx="2"/><text class="s" x="40" y="165">dataset + split hash</text>
<rect class="bx" x="20" y="182" width="12" height="12" rx="2"/><text class="s" x="40" y="193">all seeds</text>
<rect class="bx" x="20" y="210" width="12" height="12" rx="2"/><text class="s" x="40" y="221">determinism flags</text>
<rect class="bx" x="20" y="238" width="12" height="12" rx="2"/><text class="s" x="40" y="249">exact command</text>
<rect class="bx" x="20" y="266" width="12" height="12" rx="2"/><text class="s" x="40" y="277">checkpoint + RNG</text>
<rect class="bx" x="20" y="294" width="12" height="12" rx="2"/><text class="s" x="40" y="305">metrics over N seeds</text>
<rect class="bx" x="250" y="42" width="12" height="12" rx="2"/><text class="s" x="270" y="53">expected result + tolerance</text>
<rect class="bx" x="250" y="70" width="12" height="12" rx="2"/><text class="s" x="270" y="81">two-run bitwise check</text>
<rect class="bx" x="250" y="98" width="12" height="12" rx="2"/><text class="s" x="270" y="109">git status clean?</text>
<rect class="bx" x="250" y="126" width="12" height="12" rx="2"/><text class="s" x="270" y="137">data order + sampler</text>
<rect class="bx" x="250" y="154" width="12" height="12" rx="2"/><text class="s" x="270" y="165">num_workers, batch size</text>
<rect class="bx" x="250" y="182" width="12" height="12" rx="2"/><text class="s" x="270" y="193">hash seed</text>
<rect class="bx" x="250" y="210" width="12" height="12" rx="2"/><text class="s" x="270" y="221">eval metric + code</text>
<rect class="bx" x="250" y="238" width="12" height="12" rx="2"/><text class="s" x="270" y="249">hardware tolerance</text>
<rect class="bx" x="250" y="266" width="12" height="12" rx="2"/><text class="s" x="270" y="277">artifact / log path</text>
<rect class="bx" x="250" y="294" width="12" height="12" rx="2"/><text class="s" x="270" y="305">who ran it, when</text>
</svg>
<figcaption>Twelve fields turn "it worked on my machine" into a claim someone else can check.</figcaption>
</figure>

---

## 10. A practical recipe

1. **Decide the claim.** Debugging a bug: go for bitwise determinism on one machine. Comparing methods: go for statistical reproducibility over seeds. A paper: report both.
2. **Seed everything, once, in one function.** Python, NumPy global, each NumPy `Generator`, torch CPU + all CUDA devices, plus one generator per concern.
3. **Fix the environment.** Same container, same lockfile, same CUDA/cuDNN/driver, same GPU count. Record them.
4. **Fix data order.** Dedicated generator for the sampler, sorted file lists, `worker_init_fn` for NumPy/random, `set_epoch` in distributed, save the sampler state on checkpoint.
5. **Turn the determinism knobs on while debugging:** `benchmark=False`, `cudnn.deterministic=True`, `use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
6. **Prove it.** Run twice, compare weights with `torch.equal`. If they differ, bisect: same data batch? same forward? same backward? same optimizer step? (Print a hash of each.)
7. **Then measure for real.** Turn off the slow flags if you need speed, run N seeds, and report mean ± sd (and min/max) rather than the best run.
8. **Store the run card** next to the result.

## Myths and gotchas

- **"I set the seed, so it's reproducible."** It only fixes the RNG stream. Kernel choice, hardware and library versions still vary.
- **"Same seed + same code = same result on CPU and GPU."** PyTorch explicitly says no.
- **"`cudnn.benchmark=False` makes convolutions deterministic."** It makes the *choice* deterministic; the chosen algorithm may still be nondeterministic.
- **"Deterministic mode is free."** The docs warn deterministic ops are often slower; `fill_uninitialized_memory` alone costs time.
- **"More workers = more randomness."** Not if each worker is seeded from `base_seed + worker_id`; but changing `num_workers` can still change the order in which transforms consume randomness.
- **"A single run is a result."** Seed variance can be larger than the effect you are measuring.
- **"Reproducible means the code runs."** That is repeatability of the execution, not of the result.
- **"Bitwise equal on my machine means bitwise equal everywhere."** No: cuBLAS only promises it for the same architecture and SM count, and not across toolkit versions.

## Sources

1. PyTorch, Reproducibility: https://docs.pytorch.org/docs/stable/notes/randomness.html
2. PyTorch, torch.use_deterministic_algorithms: https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
3. PyTorch, torch.backends (cuDNN flags): https://docs.pytorch.org/docs/stable/backends.html
4. PyTorch, torch.utils.data (workers, samplers, generator): https://docs.pytorch.org/docs/stable/data.html
5. PyTorch, CUDA semantics (TF32, reduced-precision reductions): https://docs.pytorch.org/docs/stable/notes/cuda.html
6. NVIDIA, cuBLAS -- Results Reproducibility: https://docs.nvidia.com/cuda/cublas/index.html
7. NVIDIA, cuDNN determinism support: https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/reference/determinism.html
8. NVIDIA, NCCL environment variables: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html
9. Python, random: https://docs.python.org/3/library/random.html
10. Python, command line and environment (PYTHONHASHSEED): https://docs.python.org/3/using/cmdline.html
11. NumPy, Random Generator: https://numpy.org/doc/stable/reference/random/generator.html
12. NumPy, Parallel random number generation: https://numpy.org/doc/stable/reference/random/parallel.html
13. TensorFlow, tf.config.experimental.enable_op_determinism: https://www.tensorflow.org/api_docs/python/tf/config/experimental/enable_op_determinism
14. JAX, JEP 263 PRNG design: https://jax.readthedocs.io/en/latest/jep/263-prng.html
15. HuggingFace, Trainer / TrainingArguments: https://huggingface.co/docs/transformers/main_classes/trainer
16. Henderson et al., Deep Reinforcement Learning that Matters (AAAI 2018): https://arxiv.org/abs/1709.06560
17. Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks: https://arxiv.org/abs/2103.03098
18. Picard, Torch.manual_seed(3407) is all you need: https://arxiv.org/abs/2109.08203
19. Pineau et al., Improving Reproducibility in Machine Learning Research: https://arxiv.org/abs/2003.12206
20. Raff, A Step Toward Quantifying Independently Reproducible Machine Learning Research: https://arxiv.org/abs/1909.06674
21. Kapoor and Narayanan, Leakage and the Reproducibility Crisis in ML-based Science: https://arxiv.org/abs/2207.07048
22. Dodge et al., Show Your Work: Improved Reporting of Experimental Results: https://arxiv.org/abs/1909.03004
23. Melis et al., On the State of the Art of Evaluation in Neural Language Models: https://arxiv.org/abs/1707.05589
24. Plesser, Reproducibility vs. Replicability: A Brief History of a Confused Terminology: https://doi.org/10.3389/fninf.2017.00076
25. Pineau, The Machine Learning Reproducibility Checklist v2.0: https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf
