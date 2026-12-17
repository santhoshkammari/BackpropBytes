# 088 — Data loading and training coordination

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

Data loading coordinates with the training loop through a producer/consumer model with a queue between them: two things produce work and the consumer (the training loop) consumes one. The pipeline stages run in worker subprocesses — sample production (`__getitem__` or `__iter__`), read/decode/parse/transform, and collate/batch construction — then cross the process boundary into the main training process, where the batch then does the host-to-device transfer (`to(device, non_blocking=True)`) before the forward step. The training loop waits at the queue: `num_workers` increases the number of concurrent producers; `prefetch_factor` increases the queue depth; `persistent_workers` keeps the workers alive between epochs; `collate_fn` is a producer-stage choice; `batch_size` sets fetches per step and the consumer's workload; `pin_memory` is where a finished batch lives in memory — pinned memory lets the DMA engine copy directly from it instead of staging through a temporary pinned buffer. Overlap — the DataPrefetcher pattern that transfers batch N+1 to the GPU while the GPU computes batch N — needs pinned source memory, DMA-hardware, and a separate CUDA stream, and only helps when the transfer is a meaningful fraction of the step. The level set was the mechanism; this is the coordination.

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

### Source 2: PyTorch docs — data loading optimization
**URL:** https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
**Author:** PyTorch Documentation

- "To measure the real-world impact of each optimization, we define a reusable training loop that accepts a DataLoader and returns timing and loss."
- "Each worker maintains a queue of batches (controlled by `prefetch_factor`). Workers prepare batches in parallel and transfer them to the main process."
- DataPrefetcher: "Prefetches data to GPU while previous batch is being processed." "The DataPrefetcher shows its greatest benefit when H2D transfer time overlaps meaningfully with GPU compute."
- Benchmark: baseline → `num_workers=4, prefetch_factor=2` (3.31x) → `pin_memory=True` (3.33x) → DataPrefetcher overlapping H2D (3.75x).
- `pin_memory`: "Pinned memory cannot be swapped to disk by the OS. This enables faster DMA transfers to GPU. The CPU-to-GPU transfer can happen asynchronously."
- `/dev/shm` warning: too many workers can exhaust `/dev/shm`.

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
