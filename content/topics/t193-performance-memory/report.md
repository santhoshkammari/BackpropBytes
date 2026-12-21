# 193 — Performance & memory

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines -> deep-read like code -> point notes -> grow report

## What we are looking at

Training speed and training memory are one problem seen from two sides. Every step has a time budget (GPU kernels, plus the CPU gaps between them) and a memory budget (weights, gradients, optimizer state, activations, workspace, fragmentation). Making one cheaper usually makes the other more expensive: a bigger batch raises throughput and memory; checkpointing lowers memory and adds compute; CUDA graphs remove launch overhead and reserve a private memory pool.

The professional order is always the same: **measure, attribute, then change one thing.** Profiling tells you whether you are kernel-bound, launch-bound or memory-bound. Memory accounting tells you which part of the ledger is the peak. Only then do you reach for mixed precision, checkpointing, `torch.compile`, or allocator settings.

This note covers the eight lines of the topic: profiling and analysis, memory accounting, tensor memory management, memory profiling and optimization, gradient checkpointing, `torch.compile`, graph breaks, and `torch.compile` optimization.

## The one-sentence model

**A step costs time and bytes; profile to find the binding constraint, account for every byte (state, activations, workspace, fragmentation), then trade one resource for the other deliberately.**

## 1. Profiling and analysis

`torch.profiler` records CPU and accelerator events through Kineto/CUPTI and turns them into a table or a trace ([PyTorch docs: torch.profiler](https://docs.pytorch.org/docs/stable/profiler.html)). The API is a context manager:

```python
with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./log"),
    record_shapes=True, profile_memory=True, with_stack=True,
) as prof:
    for step, batch in enumerate(loader):
        train_step(batch)
        prof.step()
```

The pieces that matter:

- **Activities** choose what is recorded: CPU ops, CUDA kernels and runtime, or XPU. CUDA tracing needs CUPTI; without it you get CUDA time in the table but not in the JSON trace.
- **Schedule** is a state machine over steps: `wait` (off), `warmup` (tracing but discarded, so startup skew does not pollute the result), `active` (recorded), `repeat`. `prof.step()` advances it. Without a schedule, everything is recorded and long jobs produce enormous traces.
- **`record_shapes`** stores operator input shapes; **`with_stack`** stores file and line; **`profile_memory`** tracks allocation and deallocation. All three add overhead, and `record_shapes=True` temporarily holds references to tensors, which can block reference-count optimizations.
- **Output**: `prof.key_averages().table(sort_by="self_cuda_time_total")` ranks kernels by the time spent in the kernel itself (not in children). `export_chrome_trace("trace.json")` gives the timeline; the TensorBoard handler writes it for the TensorBoard plugin.

Reading a trace: the CPU lane shows Python and kernel launches, the GPU lane shows the kernels. A full GPU lane means you are kernel-bound; gaps in the GPU lane while the CPU is busy mean you are launch- or Python-bound. Those are different fixes: bigger fused kernels and a better batch for the first, CUDA graphs or fewer graph breaks for the second.

<figure class="dg">
<svg viewBox="0 0 480 262" role="img" aria-label="A profiler schedule bar with wait, warmup and active regions over two lanes. The CPU lane has many short launch blocks; the GPU lane has kernels with a long idle gap where the CPU cannot feed it. Only active steps are kept.">
<defs><marker id="r193pn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Profiler schedule and the two lanes</text>
<rect class="bxw" x="40" y="32" width="70" height="22"/>
<rect class="bx" x="110" y="32" width="70" height="22"/>
<rect class="bxo" x="180" y="32" width="270" height="22"/>
<text class="s" x="75" y="47" text-anchor="middle">wait</text>
<text class="s" x="145" y="47" text-anchor="middle">warmup</text>
<text class="s" x="315" y="47" text-anchor="middle">active: recorded (3 steps)</text>
<text class="s" x="20" y="88">CPU</text>
<rect class="bxa" x="40" y="96" width="34" height="22"/><text class="s" x="57" y="111" text-anchor="middle">fwd</text>
<rect class="bxa" x="78" y="96" width="34" height="22"/><text class="s" x="95" y="111" text-anchor="middle">bwd</text>
<rect class="bxa" x="116" y="96" width="42" height="22"/><text class="s" x="137" y="111" text-anchor="middle">opt</text>
<rect class="bxa" x="176" y="96" width="34" height="22"/><text class="s" x="193" y="111" text-anchor="middle">fwd</text>
<rect class="bxa" x="214" y="96" width="34" height="22"/><text class="s" x="231" y="111" text-anchor="middle">bwd</text>
<rect class="bxa" x="252" y="96" width="42" height="22"/><text class="s" x="273" y="111" text-anchor="middle">opt</text>
<rect class="bxa" x="312" y="96" width="34" height="22"/><text class="s" x="329" y="111" text-anchor="middle">fwd</text>
<rect class="bxa" x="350" y="96" width="34" height="22"/><text class="s" x="367" y="111" text-anchor="middle">bwd</text>
<rect class="bxa" x="388" y="96" width="62" height="22"/><text class="s" x="419" y="111" text-anchor="middle">next step</text>
<text class="s" x="20" y="148">GPU</text>
<rect class="bxo" x="40" y="156" width="76" height="22"/><text class="s" x="78" y="171" text-anchor="middle">kernels</text>
<rect class="bxo" x="176" y="156" width="76" height="22"/><text class="s" x="214" y="171" text-anchor="middle">kernels</text>
<rect class="bxo" x="312" y="156" width="138" height="22"/><text class="s" x="381" y="171" text-anchor="middle">kernels</text>
<rect class="bxw dash" x="116" y="156" width="60" height="22"/>
<text class="s wa" x="146" y="171" text-anchor="middle">idle</text>
<text class="s wa" x="146" y="196" text-anchor="middle">GPU starves while CPU launches</text>
<path class="ln" d="M40,214 H450" marker-end="url(#r193pn)"/>
<text class="s m" x="40" y="232">time →</text>
<text class="s m" x="450" y="232" text-anchor="end">prof.step() moves the schedule</text>
</svg>
<figcaption>Warmup absorbs the first-step skew; in the active window, compare the CPU and GPU lanes before optimizing anything.</figcaption>
</figure>

For microbenchmarks, `torch.utils.benchmark.Timer` measures small pieces with warmup and statistics, and CUDA events (`torch.cuda.Event(enable_timing=True)`, `record()`, `synchronize()`, `elapsed_time`) time GPU work without the CPU timer's launch noise. For system-level questions (NCCL, driver, OS, multi-process), an external timeline profiler such as NVIDIA Nsight Systems is the right tool; `torch.profiler` answers the PyTorch-level question.

## 2. Memory accounting

The GPU memory ledger for one training step:

1. **Parameters** — `P` values.
2. **Gradients** — one per parameter, `P`.
3. **Optimizer state** — Adam keeps two moments, `2P`.
4. **High-precision master weights** — usually `P` in fp32 when mixed precision is on.
5. **Activations** — every tensor the backward pass needs, proportional to tokens and layers.
6. **Workspace** — cuBLAS/cuDNN scratch, NCCL buffers, CUDA-graph pools.
7. **Fragmentation and cache** — reserved but not live.

The standard mixed-precision arithmetic, in bytes per parameter: 2 (bf16 weight) + 2 (bf16 grad) + 4 (fp32 master) + 8 (Adam m and v) = **16 bytes/parameter**. For 1B parameters that is 16 GB before a single activation. The book's scaling chapter arrives at the same 16 GB and then adds activations for the 18-24 GB total. In pure inference, the same model is 2 bytes/parameter in bf16 (or 1 in int8), which is why training needs far more than serving.

The three numbers every PyTorch user must keep apart ([PyTorch docs: CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management)):

- **allocated** (`torch.cuda.memory_allocated`) — bytes in blocks that live tensors use.
- **reserved** (`torch.cuda.memory_reserved`) — bytes in every segment the caching allocator holds, including cached free blocks.
- **what `nvidia-smi` shows** — reserved plus the CUDA context and any allocations made outside PyTorch (NCCL is a common one).

So `reserved >= allocated`, and `reserved - allocated` is the reusable cache, some of which can be trapped as fragmentation. `torch.cuda.empty_cache()` returns only completely free segments to the driver; it cannot free live tensors and cannot move them to close gaps. `torch.cuda.memory_stats()` exposes the details (`allocated_bytes`, `reserved_bytes`, `inactive_split_bytes`, `num_ooms`, `num_alloc_retries`), and `torch.cuda.memory_summary()` prints them in human form.

<figure class="dg">
<svg viewBox="0 0 480 246" role="img" aria-label="Three nested bars. nvidia-smi shows 24 GB; reserved is 20 GB of cached segments; allocated is 14 GB of live tensors. The 6 GB between reserved and allocated is cached memory, and 4 GB is CUDA context outside PyTorch.">
<text class="h" x="20" y="20">Three numbers, one GPU</text>
<text class="s m" x="40" y="42">nvidia-smi: 24 GB</text>
<rect class="bx" x="40" y="50" width="400" height="110"/>
<text class="s m" x="40" y="62" text-anchor="start">+ CUDA context, other libs</text>
<rect class="bxa" x="40" y="72" width="333" height="88"/>
<text class="s" x="52" y="92">reserved: 20 GB</text>
<text class="s m" x="52" y="108">segments held by the allocator</text>
<rect class="bxo" x="40" y="120" width="233" height="40"/>
<text class="s" x="52" y="137">allocated: 14 GB</text>
<text class="s m" x="52" y="153">live tensors</text>
<path class="ln" d="M273,164 V180 H373"/>
<path class="ln" d="M273,164 V170"/>
<path class="ln" d="M373,164 V170"/>
<text class="s" x="323" y="196" text-anchor="middle">6 GB cached, not live</text>
<text class="s m" x="240" y="222" text-anchor="middle">fragmentation: free blocks too small to reuse</text>
</svg>
<figcaption>Allocated is what your tensors use; reserved is what PyTorch holds; nvidia-smi is reserved plus everything outside PyTorch.</figcaption>
</figure>

For per-phase peaks, call `torch.cuda.reset_peak_memory_stats()` before the phase and read `max_memory_allocated()` after it. That separates forward, backward and optimizer peaks, which is exactly what tells you whether activations or optimizer state is the binding term.

## 3. Tensor memory management

A tensor is metadata over a storage: a pointer into a byte buffer plus dtype, shape, stride and storage offset ([PyTorch docs: Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html)). View ops (`view`, `transpose`, `permute`, `expand`, slicing, `detach`, ...) create a new tensor object over the same storage; no bytes move. Writing through a view changes the base, and keeping any view alive keeps the whole storage alive.

That last property is the classic leak: a saved `big[0:1]` slice holds the entire `big` allocation hostage even after `big` is deleted. `.clone()` copies the small piece into its own storage; `detach()` does not (it only cuts the autograd edge). `reshape()` may return a view or a copy; `contiguous()` copies only when the layout is not already contiguous.

<figure class="dg">
<svg viewBox="0 0 480 252" role="img" aria-label="One storage of eight cells with three tensor objects above it. The base is shape 2 by 4 with stride 4,1. The transpose is shape 4 by 2 with stride 1,4. The slice is shape 2 by 2 with offset 1. All share the same bytes; a clone would get a new storage.">
<defs><marker id="r193va" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Tensor objects share one storage</text>
<rect class="bxa" x="20" y="32" width="140" height="62" rx="5"/>
<text class="s" x="30" y="50">base</text>
<text class="s m" x="30" y="66">shape (2, 4)</text>
<text class="s m" x="30" y="82">stride (4, 1), off 0</text>
<rect class="bxa" x="170" y="32" width="140" height="62" rx="5"/>
<text class="s" x="180" y="50">base.T</text>
<text class="s m" x="180" y="66">shape (4, 2)</text>
<text class="s m" x="180" y="82">stride (1, 4), off 0</text>
<rect class="bxa" x="320" y="32" width="140" height="62" rx="5"/>
<text class="s" x="330" y="50">base[:, 1:3]</text>
<text class="s m" x="330" y="66">shape (2, 2)</text>
<text class="s m" x="330" y="82">stride (4, 1), off 1</text>
<path class="la" d="M90,94 V142" marker-end="url(#r193va)"/>
<path class="la" d="M240,94 V142" marker-end="url(#r193va)"/>
<path class="la" d="M390,94 V142" marker-end="url(#r193va)"/>
<rect class="bx" x="40" y="146" width="50" height="34"/><text class="mono" x="65" y="168" text-anchor="middle">0</text>
<rect class="bxa" x="90" y="146" width="50" height="34"/><text class="mono" x="115" y="168" text-anchor="middle">1</text>
<rect class="bxa" x="140" y="146" width="50" height="34"/><text class="mono" x="165" y="168" text-anchor="middle">2</text>
<rect class="bx" x="190" y="146" width="50" height="34"/><text class="mono" x="215" y="168" text-anchor="middle">3</text>
<rect class="bx" x="240" y="146" width="50" height="34"/><text class="mono" x="265" y="168" text-anchor="middle">4</text>
<rect class="bxa" x="290" y="146" width="50" height="34"/><text class="mono" x="315" y="168" text-anchor="middle">5</text>
<rect class="bxa" x="340" y="146" width="50" height="34"/><text class="mono" x="365" y="168" text-anchor="middle">6</text>
<rect class="bx" x="390" y="146" width="50" height="34"/><text class="mono" x="415" y="168" text-anchor="middle">7</text>
<text class="s m" x="40" y="202">no data moved: only shape, stride and offset changed</text>
<text class="s ok" x="40" y="222">.clone() = new storage</text>
<text class="s wa" x="200" y="222">.detach() = same storage, no graph</text>
<text class="s m" x="40" y="242">an in-place write through any of them is visible in all</text>
</svg>
<figcaption>Views are cheap because they only rewrite metadata; the price is aliasing, and a small view can keep a large storage alive.</figcaption>
</figure>

Autograd adds a second owner: tensors needed for backward are saved on the graph and stay alive until their gradient is computed (or the graph is freed). `retain_graph=True`, a stored loss tensor, or a reference cycle can keep the whole graph alive. `torch.autograd.graph.saved_tensors_hooks(pack, unpack)` lets you intercept exactly those saved tensors, for example to offload them to CPU or disk, or to compress them ([PyTorch docs: Autograd notes](https://docs.pytorch.org/docs/stable/notes/autograd.html)). In-place operations are the other autograd trap: they bump the storage's version counter, and backward raises if it needed the old value.

Pinned host memory belongs in this picture too. `pin_memory=True` on a DataLoader, then `.to(device, non_blocking=True)`, overlaps the host-to-device copy with compute; overusing pinned memory is its own resource problem.

## 4. Memory profiling and optimization

The memory profiler is a different tool from the time profiler. `torch.cuda.memory._record_memory_history()` records every allocation, free and segment event with a stack trace; `_dump_snapshot("snap.pickle")` writes it; `pytorch.org/memory_viz` (or `torch/cuda/_memory_viz.py`) renders it ([PyTorch docs: Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)). The two views:

- **Active Memory Timeline** — every live tensor over time. The forward ramp, the backward peak and the optimizer transient are visible at a glance; hover a block to see where it was allocated.
- **Allocator State History** — segments split into blocks, with OOM events. This is where fragmentation becomes visible: reserved memory exists but no single free block is big enough.

Two caveats from the docs: the snapshot sees only memory allocated through PyTorch's allocator (not NCCL or raw CUDA calls), and snapshot files grow by several KB per event, so bound `max_entries` on long jobs. `torch.profiler.profile(profile_memory=True)` gives the same allocation data inside a time trace, and `torch.cuda.memory_summary()` is the quick text version.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Memory over one training step. It starts at the state baseline, ramps up during forward as activations are saved, peaks at the end of forward, falls during backward as activations are freed, has a transient during the optimizer step, and returns to baseline.">
<defs><marker id="r193ma" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Peak memory over one step</text>
<path class="fa" opacity="0.18" d="M40,200 L90,200 L130,120 L200,80 L250,110 L300,150 L340,140 L370,105 L400,175 L440,180 L440,200 Z"/>
<path class="la" d="M40,200 L90,200 L130,120 L200,80 L250,110 L300,150 L340,140 L370,105 L400,175 L440,180"/>
<path class="ln" d="M30,220 H450" marker-end="url(#r193ma)"/>
<path class="ln" d="M34,220 V60"/>
<text class="s m" x="40" y="238">step start</text>
<text class="s m" x="440" y="238" text-anchor="end">next step</text>
<text class="s m" x="16" y="150" text-anchor="middle" transform="rotate(-90 16 150)">GB</text>
<path class="ln dash" d="M30,200 H450"/>
<text class="s m" x="40" y="214">state: weights, grads, Adam</text>
<text class="s" x="200" y="70" text-anchor="middle">peak</text>
<path class="ln" d="M200,76 V86"/>
<text class="s m" x="120" y="108" text-anchor="middle">forward: save</text>
<text class="s m" x="120" y="122" text-anchor="middle">activations</text>
<text class="s m" x="300" y="172" text-anchor="middle">backward: free</text>
<text class="s m" x="300" y="186" text-anchor="middle">activations</text>
<text class="s m" x="370" y="92" text-anchor="middle">optimizer</text>
<text class="s m" x="370" y="78" text-anchor="middle">transient</text>
</svg>
<figcaption>The peak is usually at the end of forward, not after the optimizer step; measure each phase with reset_peak_memory_stats to know which one binds.</figcaption>
</figure>

The optimization ladder, in the order that usually pays:

1. **Find the peak phase.** Forward (activations), backward (saved tensors plus gradients), optimizer (transient buffers), or data loading (pinned buffers).
2. **Shrink activations.** Mixed precision halves their bytes; scaled dot-product attention (FlashAttention) stops materializing the `s×s` score matrix; checkpointing trades compute for the rest.
3. **Shrink model state.** Shard parameters, gradients and optimizer state across ranks (FSDP/ZeRO), or use an 8-bit optimizer. This is the only lever that beats 16 bytes/parameter.
4. **Shrink the peak, not the average.** Micro-batch down plus gradient accumulation keeps the effective batch while capping live memory; `optimizer.zero_grad(set_to_none=True)` lets the gradient buffers be freed instead of zeroed.
5. **Stop leaks.** Do not accumulate loss tensors (each holds its graph): `total += loss.item()`, not `total += loss`. Break reference cycles and `gc.collect()` before blaming the allocator. Use `torch.inference_mode()` for evaluation.
6. **Tune the allocator last.** `PYTORCH_ALLOC_CONF=expandable_segments:True` reduces fragmentation from changing shapes; `empty_cache()` at a boundary, never per step.

## 5. Gradient checkpointing

Also called activation checkpointing or activation recomputation. In a normal forward pass every intermediate is kept for backward. Checkpointing runs a segment of the model but keeps only its **inputs** (and any tensors passed in `args`); during backward it re-invokes the segment to rebuild the intermediates, then differentiates through it. It is "a technique that trades compute for memory" ([PyTorch docs: torch.utils.checkpoint](https://docs.pytorch.org/docs/stable/checkpoint.html)).

```python
from torch.utils.checkpoint import checkpoint

def forward(self, x):
    x = checkpoint(self.block1, x, use_reentrant=False)
    x = checkpoint(self.block2, x, use_reentrant=False)
    return self.head(x)
```

The arithmetic: split `n` layers into `k` segments. You store `k` segment inputs and at most `n/k` activations while backpropagating one segment, so peak memory is `O(n/k) + O(k)`, minimized at `k = √n` giving `O(√n)`. The cost is one extra forward pass per step. The paper that made this standard measured **30% additional runtime** for a 1000-layer ResNet and reduced its memory from 48 GB to 7 GB ([Chen et al., 2016](https://arxiv.org/abs/1604.06174)). You can go further with recursive nesting: `O(log n)` memory at `O(n log n)` extra forward cost.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="A curve of memory units for 16 layers against the number of checkpoint segments k. The cost 16 over k plus k falls from 17 at k=1 to a minimum of 8 at k=4, then rises back to 17 at k=16.">
<defs><marker id="r193ca" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">16 layers: memory = 16/k + k</text>
<path class="ln" d="M50,220 H450" marker-end="url(#r193ca)"/>
<path class="ln" d="M50,220 V50"/>
<text class="s m" x="440" y="240" text-anchor="end">segments k</text>
<text class="s m" x="18" y="140" text-anchor="middle" transform="rotate(-90 18 140)">peak units</text>
<path class="la" d="M50,59 L77,126 L130,144 L237,126 L450,59"/>
<circle class="fa" cx="50" cy="59" r="4"/><circle class="fa" cx="77" cy="126" r="4"/><circle class="fa" cx="130" cy="144" r="5"/><circle class="fa" cx="237" cy="126" r="4"/><circle class="fa" cx="450" cy="59" r="4"/>
<text class="s" x="50" y="46" text-anchor="middle">17</text>
<text class="s" x="77" y="112" text-anchor="middle">10</text>
<text class="s ok" x="130" y="164" text-anchor="middle">8 at k = 4</text>
<text class="s" x="237" y="112" text-anchor="middle">10</text>
<text class="s" x="450" y="46" text-anchor="middle">17</text>
<text class="s m" x="50" y="202">k = 1: store all</text>
<text class="s m" x="450" y="202" text-anchor="end">k = n: checkpoint each</text>
<text class="s m" x="60" y="262">cost: one extra forward per step, about 30% wall clock</text>
</svg>
<figcaption>Too few segments stores too many activations; too many stores too many segment inputs. The square-root point is the minimum.</figcaption>
</figure>

Practical details from the API:

- **`use_reentrant=False` is recommended.** The non-reentrant version records the autograd graph, supports nested structures and non-tensor inputs, supports all backward APIs, and can stop recomputation as soon as all needed activations exist (`early_stop`, on by default). The reentrant version runs forward under `no_grad`, always recomputes the whole function, requires at least one input and output with `requires_grad=True`, and only supports `torch.autograd.backward()` without `inputs`.
- **RNG is preserved by default** (`preserve_rng_state=True`) so dropout during recomputation matches the original forward. That costs a little time; turn it off only when you do not need bit-identical results.
- **The checkpointed function must be deterministic.** If it depends on a global or other mutable state that differs between forward and backward, you get an error or silently wrong gradients.
- **Checkpoint selectively.** Recompute cheap pointwise ops, keep expensive matmuls and anything with a large saved tensor. `torch.compile` does a version of this automatically: its min-cut partitioner chooses the cheapest set of tensors to save across the forward/backward cut and rematerializes the rest.

## 6. torch.compile

`torch.compile` is the front end of PyTorch 2's compiler stack ([PyTorch docs: torch.compiler](https://docs.pytorch.org/docs/stable/torch.compiler.html)). The pipeline:

1. **TorchDynamo** hooks CPython's frame evaluation, reads the model's bytecode, and captures PyTorch operations into an FX graph. It guards the assumptions it made (shapes, dtypes, values); a failed guard triggers a recompile, up to `torch._dynamo.config.recompile_limit` (default **8**), after which it falls back to eager.
2. **AOTAutograd** traces the forward and the backward together as a joint graph, decomposes high-level ops, and partitions the joint graph into a forward graph and a backward graph, wrapped in an `autograd.Function`. The default partitioner saves what backward reads; the min-cut partitioner saves the cheapest cut and recomputes the rest.
3. **TorchInductor**, the default backend, lowers the Prim-level graph to a loop-level IR, fuses, plans memory, and generates Triton kernels on GPU or C++/OpenMP on CPU.

The `mode` argument picks a preset ([`torch.compile` API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)):

- **`"default"`** — balanced compile time and runtime.
- **`"reduce-overhead"`** — uses CUDA graphs to cut Python launch overhead; useful for small batches, at the cost of extra memory because the graph workspace is cached.
- **`"max-autotune"`** — benchmarks Triton/template matmuls and convolutions and enables CUDA graphs on GPU; slowest compile, often fastest run.
- **`"max-autotune-no-cudagraphs"`** — the same tuning without CUDA graphs.

First calls are slow: compile time is seconds to minutes for common models and can be 30 minutes to hours for large ones. Shapes are the other lever: `dynamic=None` (default) compiles statically first and switches to dynamic kernels after a shape-triggered recompile; `dynamic=True` tries dynamic up front; `dynamic=False` always specializes.

## 7. Graph breaks

A graph break is what happens when Dynamo meets Python it cannot trace. It compiles the FX graph it has so far, runs the unsupported code eagerly, and resumes tracing with a new graph ([PyTorch docs: torch.compile troubleshooting](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)). Common causes: data-dependent control flow (`if x.sum() > 0`), `.item()`/`.data_ptr()`, printing and logging, many Python built-ins, C extensions, and unsupported library calls.

Breaks cost three ways: fusion is lost across the cut, the eager region pays Python dispatch, and data may have to be materialized or synchronized between graph and eager worlds (especially with `.item()`). A break in the middle of the forward hurts much more than one in preprocessing.

How to find them:

- `TORCH_LOGS="graph_breaks"` prints each break's location and reason.
- `torch._dynamo.explain(fn)(*args)` runs the function and reports graph count, break count, and the reason for each break.
- `fullgraph=True` turns the first break into an error, which is the right setting while you are fixing a model.
- `tlparse` (or `TORCH_TRACE` plus the parser) turns the whole log stream into a report with per-frame graphs and recompiles.

How to fix them: restructure so control flow depends on constants, use `torch.cond` for real tensor-dependent branches, set `torch._dynamo.config.capture_scalar_outputs = True` for scalar outputs, move logging out of the compiled region or wrap it with `torch.compiler.disable`, and wrap untraceable code in a custom op with a correct schema. `torch._dynamo.allow_in_graph` is an unsafe escape hatch (no guards), and suppressing errors (`suppress_errors=True`) silently falls back to eager, which hides the problem.

## 8. torch.compile optimization

What the backend actually does for you ([PyTorch 2.x overview](https://pytorch.org/get-started/pytorch-2-x)):

- **Vertical fusion** merges a producer into its consumer so the intermediate never goes to memory. **Horizontal fusion** merges independent kernels (batching, grouped GEMM, combo kernels) to share launches.
- **Epilogue fusion** folds pointwise work into a matmul or convolution template.
- **Memory planning** frees or reuses a buffer after its last read, lowering the peak.
- **Rematerialization** (min-cut) recomputes cheap tensors in backward instead of saving them, a compiler-managed form of checkpointing.
- **Max-autotune** benchmarks candidate Triton configurations and external kernels (cuBLAS/cuDNN) and keeps the fastest; CUDA graphs then remove launch overhead.

<figure class="dg">
<svg viewBox="0 0 480 280" role="img" aria-label="Unfused: a 4 MB input is read by a cos kernel that writes a 4 MB temporary, then a relu kernel reads it and writes a 4 MB output, 16 MB of traffic. Fused: one kernel reads 4 MB and writes 4 MB, 8 MB of traffic.">
<defs><marker id="r193fa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="20">Why fusion wins: HBM traffic</text>
<text class="s m" x="20" y="40">1M float32 = 4 MB</text>
<text class="h" x="140" y="62" text-anchor="middle">unfused: 2 kernels</text>
<rect class="bxa" x="20" y="72" width="90" height="30" rx="4"/>
<text class="s" x="65" y="92" text-anchor="middle">input 4 MB</text>
<path class="la" d="M110,87 H130" marker-end="url(#r193fa)"/>
<rect class="bx" x="132" y="72" width="80" height="30" rx="4"/>
<text class="s" x="172" y="92" text-anchor="middle">cos</text>
<path class="la" d="M212,87 H232" marker-end="url(#r193fa)"/>
<rect class="bxw" x="234" y="72" width="100" height="30" rx="4"/>
<text class="s" x="284" y="92" text-anchor="middle">temp 4 MB</text>
<path class="la" d="M284,102 V122" marker-end="url(#r193fa)"/>
<rect class="bx" x="234" y="124" width="100" height="30" rx="4"/>
<text class="s" x="284" y="144" text-anchor="middle">relu</text>
<path class="la" d="M334,139 H354" marker-end="url(#r193fa)"/>
<rect class="bxo" x="356" y="124" width="104" height="30" rx="4"/>
<text class="s" x="408" y="144" text-anchor="middle">output 4 MB</text>
<text class="s wa" x="20" y="184">16 MB moved: read, write, read, write</text>
<text class="h" x="140" y="214" text-anchor="middle">fused: 1 kernel</text>
<rect class="bxa" x="20" y="224" width="90" height="30" rx="4"/>
<text class="s" x="65" y="244" text-anchor="middle">input 4 MB</text>
<path class="la" d="M110,239 H150" marker-end="url(#r193fa)"/>
<rect class="bxo" x="152" y="224" width="130" height="30" rx="4"/>
<text class="s" x="217" y="244" text-anchor="middle">cos + relu</text>
<path class="la" d="M282,239 H322" marker-end="url(#r193fa)"/>
<rect class="bxo" x="324" y="224" width="136" height="30" rx="4"/>
<text class="s" x="392" y="244" text-anchor="middle">output 4 MB</text>
</svg>
<figcaption>The fused kernel moves 8 MB instead of 16 MB: the temporary never reaches HBM.</figcaption>
</figure>

How to tune it:

1. **Establish a baseline.** Time eager and compiled on the same batch after warmup, with `torch.cuda.synchronize()` around the measurement.
2. **Turn on `fullgraph=True` while developing.** Fix or deliberately disable the breaking regions; then relax it.
3. **Read the logs.** `TORCH_LOGS="graph_breaks,recompiles,guards,perf_hints"` says why it broke, recompiled, or failed to use CUDA graphs.
4. **Stabilize shapes.** Pad sequences/buckets, or accept dynamic shapes; watch `recompile_limit` (8) and the "hit config.recompile_limit" message.
5. **Pick the mode by workload.** Small kernels and launch-bound: `reduce-overhead`. Large matmuls: `max-autotune`. Everything else: default.
6. **Check memory.** Compiled code can use less (fusion, rematerialization, memory planning) or more (CUDA graph pools, workspace, autotune caches). Measure with the same snapshot tool.

## The single fact

**Time and memory are one budget: profile to find the binding constraint, account for every byte (16 bytes per parameter in mixed precision, activations on top, fragmentation in the reserve), and trade deliberately: checkpointing pays compute for memory, CUDA graphs pay memory for launch time, and `torch.compile` pays compile time for fused kernels and a smaller backward graph.**

## Deep reads

### Source 1: PyTorch docs — torch.profiler
**URL:** https://docs.pytorch.org/docs/stable/profiler.html
- "PyTorch Profiler is a tool that allows the collection of performance metrics during training and inference."
- `schedule(wait, warmup, active, repeat)`: "The profiler will skip the first skip_first steps, then wait for wait steps, then do the warmup for the next warmup steps, then do the active recording for the next active steps."
- `record_shapes` "save information about operator's input shapes"; `profile_memory` "track tensor memory allocation/deallocation"; `with_stack` "record source information (file and line number) for the ops."
- "Enabling shape and stack tracing results in additional overhead. When record_shapes=True is specified, profiler will temporarily hold references to the tensors; that may further prevent certain optimizations that depend on the reference count and introduce extra tensor copies."

### Source 2: PyTorch docs — Understanding CUDA Memory Usage
**URL:** https://docs.pytorch.org/docs/stable/torch_cuda_memory.html
- "To debug CUDA memory use, PyTorch provides a way to generate memory snapshots that record the state of allocated CUDA memory at any point in time, and optionally record the history of allocation events that led up to that snapshot."
- "Any memory allocated directly from CUDA APIs in C++ ... or via third-party Python bindings ... will not be visible in the PyTorch memory profiler. NCCL ... is a common example."
- "The Active Memory Timeline shows all the live tensors over time in the snapshot on a particular GPU."
- "Looking at the state of memory during an OOM may provide insight into why an allocation failed even though reserved memory still exists."

### Source 3: PyTorch docs — CUDA semantics, memory management
**URL:** https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management
- "PyTorch uses a caching memory allocator to speed up memory allocations. This allows fast memory deallocation without device synchronizations. However, the unused memory managed by the allocator will still show as if used in nvidia-smi."
- "You can use memory_allocated() and max_memory_allocated() to monitor memory occupied by tensors, and use memory_reserved() and max_memory_reserved() to monitor the total amount of memory managed by the caching allocator."
- "Calling empty_cache() releases all unused cached memory from PyTorch so that those can be used by other GPU applications. However, the occupied GPU memory by tensors will not be freed so it can not increase the amount of GPU memory available for PyTorch."
- `expandable_segments` "instructs the allocator to create CUDA allocations that can later be expanded ... Normally for large (>2MB) allocations, the allocator calls cudaMalloc to get allocations that are the same size as what the user requests."

### Source 4: PyTorch docs — Tensor Views
**URL:** https://docs.pytorch.org/docs/stable/tensor_view.html
- "View tensor shares the same underlying data with its base tensor. Supporting View avoids explicit data copy, thus allows us to do fast and memory efficient reshaping, slicing and element-wise operations."
- "Since views share underlying data with its base tensor, if you edit the data in the view, it will be reflected in the base tensor as well."
- "No data movement occurs when creating a view, view tensor just changes the way it interprets the same data."
- "reshape(), reshape_as() and flatten() can return either a view or new tensor, user code shouldn't rely on whether it's view or not."

### Source 5: PyTorch docs — Autograd notes, saved tensors
**URL:** https://docs.pytorch.org/docs/stable/notes/autograd.html
- "Some operations need intermediary results to be saved during the forward pass in order to execute the backward pass."
- "You can control how PyTorch does packing / unpacking with Hooks for saved tensors."
- "The hooks defined with this context manager are thread-local."

### Source 6: PyTorch docs — torch.utils.checkpoint
**URL:** https://docs.pytorch.org/docs/stable/checkpoint.html
- "Activation checkpointing is a technique that trades compute for memory. By default, tensors computed during the forward pass are kept alive until they are used in gradient computations in the backward pass. To reduce this memory usage, tensors produced in the passed function are not kept alive until the backward pass."
- "It is recommended that you use use_reentrant=False."
- "Non-reentrant checkpoint stops recomputation as soon as all needed intermediate activations have been recomputed."
- "By default, checkpointing includes logic to juggle the RNG state such that checkpointed passes making use of RNG (through dropout for example) have deterministic output as compared to non-checkpointed passes."

### Source 7: Chen, Xu, Zhang, Guestrin — Training Deep Nets with Sublinear Memory Cost (2016)
**URL:** https://arxiv.org/abs/1604.06174
- "We design an algorithm that costs O(√n) memory to train a n layer network, with only the computational cost of an extra forward pass per mini-batch."
- "Setting k=√n, we get the cost of O(2√n). This algorithm only requires an additional forward pass during training, but reduces the memory cost to be sub-linear."
- "The sublinear allocation strategy costs 30% additional runtime compared to the normal strategy."
- "We can reduce the memory cost of a 1,000-layer deep residual network from 48G to 7G on ImageNet problems."

### Source 8: Korthikanti et al. — Reducing Activation Recomputation in Large Transformer Models (2022)
**URL:** https://arxiv.org/abs/2205.05198
- Activation memory per transformer layer (fp16, no parallelism): `sbh(34 + 5as/h)`.
- The `34` is the attention block's 11 plus the MLP's 19 plus two layer-norm inputs of 2 each; the `5as/h` term is the quadratic attention matrix.
- "Full activation recomputation" reduces it to `sbh(2)`.
- Selective recomputation keeps the cheap-to-recompute parts only, giving `sbh(10 + 24/t)` under tensor parallelism.

### Source 9: PyTorch docs — torch.compile API
**URL:** https://docs.pytorch.org/docs/stable/generated/torch.compile.html
- `fullgraph`: "If True, then we require that the entire function be capturable into a single graph. If this is not possible (that is, if there are graph breaks), then this will raise an error."
- `recompile_limit` "defaults to 8; at which point we will fall back to eager."
- `"reduce-overhead" is a mode that reduces the overhead of python with CUDA graphs ... Reduction of overhead can come at the cost of more memory usage, as we will cache the workspace memory required for the invocation."
- `"max-autotune" is a mode that leverages Triton or template based matrix multiplications ... It enables CUDA graphs by default on GPU.`

### Source 10: PyTorch docs — torch.compiler
**URL:** https://docs.pytorch.org/docs/stable/torch.compiler.html
- "TorchDynamo ... uses a CPython feature called the Frame Evaluation API to safely capture PyTorch graphs."
- "TorchInductor is the default torch.compile deep learning compiler ... For NVIDIA, AMD and Intel GPUs, it leverages OpenAI Triton as the key building block."
- "AOT Autograd captures not only the user-level code, but also backpropagation, which results in capturing the backwards pass ahead-of-time."

### Source 11: PyTorch docs — torch.compile troubleshooting
**URL:** https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html
- "When encountering code that can't be traced, a graph break occurs. A graph break involves compiling the FX graph has been determined so far, running the unsupported code, then resuming tracing after the unsupported code with a new FX graph."
- "Graph breaks occur on things like: Data-dependent if-statements, Many Python built-in functions, C functions."
- `TORCH_LOGS="graph_breaks"`: "logs locations of graph breaks in user code and the reason for the graph break."
- "Cold-start (uncached) compilation time typically ranges from seconds to minutes for common or benchmarked models. Larger models may take upwards of 30 minutes to a few hours."

### Source 12: PyTorch docs — Frequently Asked Questions
**URL:** https://docs.pytorch.org/docs/stable/torch.compiler_faq.html
- "Each pair of forward and backward graph are (optionally) min-cut partitioned to save the minimal state between forward and backward."
- "The main reason you won't see the speedups you'd like to by using dynamo is excessive graph breaks."
- `torch._dynamo.explain` "runs TorchDynamo on the supplied function and aggregates the graph breaks that are encountered."
- "If you encounter an out-of-memory (OOM) error only with torch.compile ... If CUDA graphs are enabled ... try disabling them ... CUDA graphs can increase memory usage by retaining memory in a separate pool."

### Source 13: PyTorch docs — CUDAGraph Trees
**URL: https://docs.pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html
- "Using a separate memory pool between eager allocations and cudagraph allocations may increase the memory of your program if there is substantial memory allocated to both."
- "CUDA Graph Trees use a single memory pool across all graph captures."
- "Nvidia uses 64 KB of device memory per kernel launch in CUDAGraph, up until CUDA 12.4 and Driver Version 550+."
- CUDA graphs require the same kernels with the same arguments and memory addresses; dynamic shapes force re-recording.

### Source 14: PyTorch docs — Automatic Mixed Precision
**URL:** https://docs.pytorch.org/docs/stable/amp.html
- "autocast should wrap only the forward pass(es) of your network, including the loss computation(s). Backward passes under autocast are not recommended."
- Ops are grouped by policy: those that autocast to float16, those that autocast to float32, and those that promote to the widest input type.
- `GradScaler` is needed for float16 because of its narrow range; bfloat16 has float32's exponent range.

### Source 15: PyTorch blog — Understanding GPU Memory (1 and 2)
**URLs:** https://pytorch.org/blog/understanding-gpu-memory-1 / https://pytorch.org/blog/understanding-gpu-memory-2
- Snapshot capture: `_record_memory_history(max_entries=...)`, `_dump_snapshot(file)`, `_record_memory_history(enabled=None)`.
- "It is easy to see the rise of memory in the forward pass and the fall during the backward pass."
- Reference cycles keep tensors alive and show up as memory that accumulates across iterations; the Reference Cycle Detector finds them, and removing them "will also directly lower the maximum GPU memory usage".

## What is still missing

- A hands-on Nsight Systems walkthrough (kernel occupancy, NCCL overlap, OS-level stalls).
- Distributed memory: FSDP/ZeRO sharding, communication buffers, and overlap.
- KV-cache memory for inference; paged attention and serving engines.
- Inductor internals: IR, scheduler, autotuning, generated code reading.
- CPU-side profiling of the data pipeline and pinned-memory tuning.
- Custom allocators, multi-process GPU sharing, and unified memory.

## Next targets

- Topic 194: Practice & tooling.
