# 088 — Data loading and training coordination

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Data loading coordinates with the training loop through a producer/consumer model with a queue between them: two things produce work and the consumer (the training loop) consumes one. The pipeline stages run in worker subprocesses — sample production (`__getitem__` or `__iter__`), read/decode/parse/transform, and collate/batch construction — then cross the process boundary into the main training process, where the batch then does the host-to-device transfer (`to(device, non_blocking=True)`) before the forward step. The training loop waits at the queue: `num_workers` increases the number of concurrent producers; `prefetch_factor` increases the queue depth; `persistent_workers` keeps the workers alive between epochs; `collate_fn` is a producer-stage choice; `batch_size` sets fetches per step and the consumer's workload; `pin_memory` is where a finished batch lives in memory — pinned memory lets the DMA engine copy directly from it instead of staging through a temporary pinned buffer. Overlap — the DataPrefetcher pattern that transfers batch N+1 to the GPU while the GPU computes batch N — needs pinned source memory, DMA-hardware, and a separate CUDA stream, and only helps when the transfer is a meaningful fraction of the step. The level set was the mechanism; this is the coordination.

<figure class="dg">
<svg viewBox="0 0 480 386" role="img" aria-label="Producer and consumer: 4 worker processes each run getitem and collate_fn and fill a queue of 2 batch slots, so about 4 times 2 batches are in flight. Batches cross the process boundary into the main process, which moves the batch to the device, then runs forward, backward and the optimizer step."><title>Producer and consumer: 4 worker processes each run getitem and collate_fn and fill a queue of 2 batch slots, so about 4 times 2 batches are in flight. Batches cross the process boundary into the main process, which moves the batch to the device, then runs forward, backward and the optimizer step.</title><desc>Each DataLoader knob is a part of this picture: producers, queue slots, memory placement, and the work in one step.</desc>
<defs><marker id="d110a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="240" y="22" text-anchor="middle">producers, queue, consumer</text>
<text class="s ac" x="240" y="44" text-anchor="middle">num_workers = 4 producers</text>
<rect class="bxa" x="17" y="54" width="100" height="64" rx="5"/><text x="67" y="74" text-anchor="middle">worker 0</text><text class="s mono" x="67" y="92" text-anchor="middle">__getitem__</text><text class="s mono" x="67" y="108" text-anchor="middle">collate_fn</text>
<rect class="bxa" x="132" y="54" width="100" height="64" rx="5"/><text x="182" y="74" text-anchor="middle">worker 1</text><text class="s mono" x="182" y="92" text-anchor="middle">__getitem__</text><text class="s mono" x="182" y="108" text-anchor="middle">collate_fn</text>
<rect class="bxa" x="247" y="54" width="100" height="64" rx="5"/><text x="297" y="74" text-anchor="middle">worker 2</text><text class="s mono" x="297" y="92" text-anchor="middle">__getitem__</text><text class="s mono" x="297" y="108" text-anchor="middle">collate_fn</text>
<rect class="bxa" x="362" y="54" width="100" height="64" rx="5"/><text x="412" y="74" text-anchor="middle">worker 3</text><text class="s mono" x="412" y="92" text-anchor="middle">__getitem__</text><text class="s mono" x="412" y="108" text-anchor="middle">collate_fn</text>
<rect class="bx" x="37" y="128" width="60" height="20"/><rect class="bx" x="37" y="152" width="60" height="20"/>
<rect class="bx" x="152" y="128" width="60" height="20"/><rect class="bx" x="152" y="152" width="60" height="20"/>
<rect class="bx" x="267" y="128" width="60" height="20"/><rect class="bx" x="267" y="152" width="60" height="20"/>
<rect class="bx" x="382" y="128" width="60" height="20"/><rect class="bx" x="382" y="152" width="60" height="20"/>
<path class="la" d="M67,172 V184 M182,172 V184 M297,172 V184 M412,172 V184 M412,184 H60"/>
<path class="la" d="M60,184 V272" marker-end="url(#d110a)"/>
<text class="s ac" x="250" y="200" text-anchor="middle">prefetch_factor = 2 slots each</text>
<text class="s" x="250" y="218" text-anchor="middle">in flight ≈ 4 × 2 × batch bytes</text>
<path class="ln dash" d="M10,236 H470"/>
<text class="s m" x="470" y="252" text-anchor="end">process boundary</text>
<rect class="bxo" x="12" y="274" width="80" height="36" rx="5"/><text x="52" y="297" text-anchor="middle">batch</text>
<rect class="bxa" x="106" y="274" width="80" height="36" rx="5"/><text x="146" y="297" text-anchor="middle">H2D</text>
<rect class="bx" x="200" y="274" width="80" height="36" rx="5"/><text x="240" y="297" text-anchor="middle">forward</text>
<rect class="bx" x="294" y="274" width="80" height="36" rx="5"/><text x="334" y="297" text-anchor="middle">backward</text>
<rect class="bx" x="388" y="274" width="80" height="36" rx="5"/><text x="428" y="297" text-anchor="middle">step</text>
<path class="ln" d="M92,292 H104" marker-end="url(#d110a)"/>
<path class="ln" d="M186,292 H198" marker-end="url(#d110a)"/>
<path class="ln" d="M280,292 H292" marker-end="url(#d110a)"/>
<path class="ln" d="M374,292 H386" marker-end="url(#d110a)"/>
<text class="s ac" x="52" y="328" text-anchor="middle">pin_memory</text>
<text class="s mono" x="146" y="328" text-anchor="middle">to(device)</text>
<text class="s m" x="240" y="354" text-anchor="middle">main process: the one consumer</text>
<text class="s ac" x="240" y="374" text-anchor="middle">batch_size = fetches per step</text>
</svg>
<figcaption>Each DataLoader knob is a part of this picture: producers, queue slots, memory placement, and the work in one step.</figcaption>
</figure>

## Deep reads

### Source 1: programmer.ie — DataLoader: Where Is the Training Loop Actually Waiting?
**URL:** https://www.programmer.ie/books/pytorch-from-first-principles/06-chapter/
**Author:** programmer.ie, PyTorch from First Principles

- "The system that runs looks more like this, and the arrow in the middle is the one that matters: PRODUCER → storage/source → sample production (`__getitem__` or `__iter__`) → read/decode/parse/transform → collate/batch construction → worker process → process boundary → main training process → prepared batch."
- "Once a batch has crossed into the training process, it still has further to go: CPU batch → host-to-device transfer → forward → backward → optimizer step."
- "Two things produce work and one thing consumes it, with a queue between them. Every `DataLoader` argument that people treat as a magic speed knob is a property of some part of that picture."
- Table: `num_workers` = concurrency, `prefetch_factor` = queue depth, `persistent_workers` = producer lifespan, `collate_fn` = production path, `batch_size` = fetches per step, `pin_memory` = memory placement.
- "`prefetch_factor` is queue depth." "Prefetching hides variance in production latency: it lets a worker that got ahead cover for a worker that fell behind. ... Queue depth buys tolerance for irregular production. It cannot raise the average rate of a producer that is permanently too slow."
- "in-flight batch memory ≈ num_workers × prefetch_factor × batch bytes."
- Overlap: "Current PyTorch guidance identifies three requirements for that form of overlap: pinned source memory, hardware with available DMA capability, and scheduling the transfer on a separate non-default CUDA stream."
- "If the very next thing you do is a forward pass on the copied batch, the dependency forces a wait, and you have an asynchronous copy that overlaps nothing."

<figure class="dg">
<svg viewBox="0 0 480 256" role="img" aria-label="Without overlap the GPU copies batch N, computes it, then copies N plus 1 and computes it. With the DataPrefetcher, a separate copy stream moves batch N plus 1 while the compute stream works on batch N, so the next copy hides under compute."><title>Without overlap the GPU copies batch N, computes it, then copies N plus 1 and computes it. With the DataPrefetcher, a separate copy stream moves batch N plus 1 while the compute stream works on batch N, so the next copy hides under compute.</title><desc>On a separate stream the copy of the next batch runs during the current compute, so the copy time drops out of each step.</desc>
<defs><marker id="d110b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="24">no overlap: copy, then compute</text>
<text class="s" x="10" y="55">one stream</text>
<rect class="bxw" x="100" y="36" width="70" height="28"/><text class="s" x="135" y="55" text-anchor="middle">copy N</text>
<rect class="bxa" x="170" y="36" width="100" height="28"/><text class="s" x="220" y="55" text-anchor="middle">compute N</text>
<rect class="bxw" x="270" y="36" width="70" height="28"/><text class="s" x="305" y="55" text-anchor="middle">copy N+1</text>
<rect class="bxa" x="340" y="36" width="100" height="28"/><text class="s" x="390" y="55" text-anchor="middle">compute N+1</text>
<text class="h" x="10" y="100">DataPrefetcher: 2 streams</text>
<text class="s" x="10" y="133">copy stream</text>
<rect class="bxw" x="100" y="114" width="70" height="28"/><text class="s" x="135" y="133" text-anchor="middle">copy N</text>
<rect class="bxw" x="170" y="114" width="70" height="28"/><text class="s" x="205" y="133" text-anchor="middle">copy N+1</text>
<rect class="bxw" x="270" y="114" width="70" height="28"/><text class="s" x="305" y="133" text-anchor="middle">copy N+2</text>
<text class="s" x="10" y="167">compute</text>
<rect class="bx dash" x="100" y="148" width="70" height="28"/><text class="s m" x="135" y="167" text-anchor="middle">wait</text>
<rect class="bxa" x="170" y="148" width="100" height="28"/><text class="s" x="220" y="167" text-anchor="middle">compute N</text>
<rect class="bxa" x="270" y="148" width="100" height="28"/><text class="s" x="320" y="167" text-anchor="middle">compute N+1</text>
<rect class="bxa" x="370" y="148" width="100" height="28"/><text class="s" x="420" y="167" text-anchor="middle">compute N+2</text>
<text class="s ok" x="10" y="200">copy of N+1 hides under compute of N</text>
<text class="s m" x="10" y="220">needs: pinned memory, DMA engine, non-default stream</text>
<path class="ln" d="M100,240 H468" marker-end="url(#d110b)"/>
<text class="s m" x="90" y="244" text-anchor="end">time</text>
</svg>
<figcaption>On a separate stream the copy of the next batch runs during the current compute, so the copy time drops out of each step.</figcaption>
</figure>

### Source 2: PyTorch docs — data loading optimization
**URL:** https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
**Author:** PyTorch Documentation

- "To measure the real-world impact of each optimization, we define a reusable training loop that accepts a DataLoader and returns timing and loss."
- "Each worker maintains a queue of batches (controlled by `prefetch_factor`). Workers prepare batches in parallel and transfer them to the main process."
- DataPrefetcher: "Prefetches data to GPU while previous batch is being processed." "The DataPrefetcher shows its greatest benefit when H2D transfer time overlaps meaningfully with GPU compute."
- Benchmark: baseline → `num_workers=4, prefetch_factor=2` (3.31x) → `pin_memory=True` (3.33x) → DataPrefetcher overlapping H2D (3.75x).
- `pin_memory`: "Pinned memory cannot be swapped to disk by the OS. This enables faster DMA transfers to GPU. The CPU-to-GPU transfer can happen asynchronously."
- `/dev/shm` warning: too many workers can exhaust `/dev/shm`.

<figure class="dg">
<svg viewBox="0 0 480 236" role="img" aria-label="Bar chart of speedup over the baseline: baseline 1x, num_workers 4 with prefetch_factor 2 gives 3.31x, adding pin_memory gives 3.33x, adding the DataPrefetcher gives 3.75x."><title>Bar chart of speedup over the baseline: baseline 1x, num_workers 4 with prefetch_factor 2 gives 3.31x, adding pin_memory gives 3.33x, adding the DataPrefetcher gives 3.75x.</title><desc>More workers give the big jump; pinning adds a little, and overlapping the GPU copy adds the last step to 3.75x.</desc>
<text class="h" x="10" y="22">speedup over baseline</text>
<path class="gr" d="M244,36 V190 M308,36 V190 M372,36 V190"/>
<rect class="bx" x="180" y="40" width="64" height="28"/><text class="s" x="170" y="59" text-anchor="end">baseline</text><text class="s" x="250" y="59">1x</text>
<rect class="bxa" x="180" y="78" width="212" height="28"/><text class="s" x="170" y="97" text-anchor="end">workers=4, prefetch=2</text><text class="s" x="398" y="97">3.31x</text>
<rect class="bxa" x="180" y="116" width="213" height="28"/><text class="s" x="170" y="135" text-anchor="end">+ pin_memory</text><text class="s" x="399" y="135">3.33x</text>
<rect class="bxo" x="180" y="154" width="240" height="28"/><text class="s" x="170" y="173" text-anchor="end">+ DataPrefetcher</text><text class="s ok" x="426" y="173">3.75x</text>
<path class="ln" d="M180,36 V190 H440"/>
<text class="s m" x="180" y="208" text-anchor="middle">0</text>
<text class="s m" x="244" y="208" text-anchor="middle">1x</text>
<text class="s m" x="308" y="208" text-anchor="middle">2x</text>
<text class="s m" x="372" y="208" text-anchor="middle">3x</text>
<text class="s m" x="10" y="228">each row adds one change to the row above</text>
</svg>
<figcaption>More workers give the big jump; pinning adds a little, and overlapping the GPU copy adds the last step to 3.75x.</figcaption>
</figure>

### Source 3: Victor Guerra — Data Loading & Batching
**URL:** https://blog.vguerra.net/notes/dataloader-and-batching/
**Author:** Victor Guerra

- "PyTorch splits this into three abstractions: Dataset (reads a single sample from underlying storage), Sampler (decides the order samples are accessed, by producing a sequence of indices), DataLoader (the orchestrator: consults the Sampler for indices, fetches samples from the Dataset (optionally in parallel across workers), collates them into batches, and yields batches to the training/validation loop)."
- "The GPU should always have a batch ready. Levers: raise `num_workers` until GPU utilization stops improving. Start near #CPU cores; SSDs saturate more workers than spinning disks. `pin_memory=True` on GPU — consistent DMA speedup, negligible cost. Raise `prefetch_factor` if workers are fast but stalls remain."
- `pin_memory`: "Normally CPU tensors live in pageable memory. Copying to GPU is then a two-step process: CUDA first copies into a temporary pinned buffer, then DMAs to the GPU. With `pin_memory=True`, the DataLoader allocates batch tensors directly in pinned memory, eliminating the first copy and letting the DMA start immediately."

## The single fact

The training loop coordinates with the DataLoader through a queue between producers and consumer: `prefetch_factor` is queue depth, `pin_memory` is memory placement, overlap needs a separate stream with a meaningful transfer fraction — the loop waits where the batch crosses the process boundary.

## Source list

1. `programmerie-waiting.md` — the producer/consumer/queue model, `prefetch_factor` = queue depth, overlap requirements
2. `pytorchdocs-optimization.md` — the benchmarked knobs, DataPrefetcher overlap, DMA
3. `vguerra-dataloader.md` — the orchestration lineage, throughput knobs, pin_memory DMA
