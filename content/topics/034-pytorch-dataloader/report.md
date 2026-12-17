# 034 — PyTorch DataLoader

**Part:** Python & Scientific Computing
**Status:** research complete, 5 sources deep

## What we are looking at
How your training loop actually loads data — the DataLoader, Datasets, samplers, batch collation, prefetch, pin memory, num_workers.

## Research log

### Sources collected (12 notes)

Official docs — `topics/034-pytorch-dataloader/notes/official-docs.md`
- The full DataLoader constructor signature, batch collation, sampler contract, `pin_memory` semantics, `prefetch_factor` = 2 batches per worker, `persistent_workers`.
- Weak on: runtime internals, performance numbers, industry trade-offs.

Source code — `topics/034-pytorch-dataloader/notes/dataloader-source.md`
- Real data flow: `index_queue` -> worker processes -> `worker_result_queue` -> `pin_memory_thread` -> `data_queue` -> output.
- Daemonic shutdown logic; `__del__` paths; `check_worker_number_rationality` warning on too many workers.
- Weak on: `./_utils/worker.py` isn't in this file.

Samplers — `topics/034-pytorch-dataloader/notes/sampler-source.md`
- Sequential, Random, SubsetRandom, WeightedRandom (`torch.multinomial`), BatchSampler (drop_last via zip trick).
- Weak on: no usage guidance, no DistributedSampler (separate file).

Dataset — `topics/034-pytorch-dataloader/notes/dataset-source.md`
- `Dataset` (get/len/getitems), `IterableDataset` (streaming, `get_worker_info`, one copy per worker replica).
- `Subset`, `ConcatDataset`, `ChainDataset`, `StackDataset`, `random_split`.
- Weak on: no real-world custom dataset examples (CSV, images), no torchvision wrappers.

Tutorial — `topics/034-pytorch-dataloader/notes/optimization-tutorial.md`
- Measured speedups: baseline → 3.31x (workers) → 3.73x (persistent) → 11.62x (`__getitems__`).
- `/dev/shm` exhaustion; `file_system` sharing strategy; `in_order` trade-off.

Distributed sampler — `topics/034-pytorch-dataloader/notes/distributed-sampler.md`
- `DistributedSampler` sharding by rank with `set_epoch(epoch)` needed before each iterator creation.
- Weak on: no DDP overviews, no multi-node.

MinatoLoader paper — `topics/034-pytorch-dataloader/notes/minato-loader-paper.md`
- PyTorch DataLoader wastes ~76% of GPU time. Root cause: sync batch construction + per-sample preprocessing-time variability → head-of-line blocking.
- Fix design: per-sample timeout, fast/slow queues, decoupled batch construction. 90.45% GPU utilization vs 46.4%.

NVIDIA DALI evaluator — `topics/034-pytorch-dataloader/notes/nvidia-dali-bottleneck.md`
- Diagnostic: baseline vs "no overhead" loader → how much can optimize.
- 22.71x speedup example → data loading bottleneck detected.

Industry/forums — `topics/034-pytorch-dataloader/notes/forums-bottleneck.md`
- Real case: S3-streaming training, single DataLoader cannot saturate network. Tuning num_workers/prefetch_factor didn't help. Multiple worker processes (more processes = more I/O streams) is the practical fix.

Interview — `topics/034-pytorch-dataloader/notes/coding-interview.md`
- Interview standard: build custom Dataset, batch+shuffle, use multiprocessing. Optimization answers: pin_memory=True, mixed precision, profiler.

Custom samplers — `topics/034-pytorch-dataloader/notes/apxml-samplers.md`
- sampler vs shuffle conflict; weighted sampler for class imbalance (1/class_count).

Codecademy — `topics/034-pytorch-dataloader/notes/codecademy-dataloader.md`
- Beginner-level intro. The `DataLoader(dataset, batch_size=2, shuffle=True)` + `for batch_idx, (features, labels) in enumerate(dataloader)` pattern.

### Key facts confirmed from reading
1. DataLoader is a layer between Dataset and model, handles batching/shuffling/multiprocessing. [official-docs]
2. `batch_size` requires `collate_fn` (default is `default_collate`). `drop_last` is applied there. [official-docs]
3. `num_workers` spins up `num_workers` subprocesses, one per dataset fetch. Gets recreated per iterator unless persistent. [dataloader-source]
4. `pin_memory` only helps when data goes to GPU (page-locked memory for DMA). [official-docs]
5. `prefetch_factor=2` (default) means 2 batches per worker loaded ahead. [official-docs]
6. Head-of-line blocking: sync collation means one slow sample waits the whole batch. This is the real bottleneck. [minato]
7. Distributed training needs `set_epoch()` before each epoch's iterator. [distributed-sampler]
8. Industry fix when workers don't help: shuffle datasets manually, load into RAM, or use dedicated frameworks (DALI, MinatoLoader). [forums]

### What is missing
- Custom dataset examples with images/CSV (one per sample type).
- How `torchvision.datasets` (ImageFolder etc.) wrap the Dataset class.
- DataLoader source: `torch/utils/data/_utils/worker.py` internals (never read).
- The DAG/`torch.utils.data.datapipes` system (alternative to Dataset/Dataloader).
- Test/method: no code run in this session.

### Where to look next
- `docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html` — real custom dataset example.
- `torch.utils.data.datapipes` docs — the graph-based alternative.
- The actual benchmark code behind `intermediate_data_loading_tutorial` (run it if GPU available).
