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

<figure class="dg">
<svg viewBox="0 0 480 492" role="img" aria-label="DataLoader data flow with two workers: the sampler makes batches of indices, each worker has its own index_queue, each worker process loads dataset items and collates a batch, results go to worker_result_queue, the pin_memory_thread in the main process copies them to pinned RAM, then data_queue feeds the training loop."><title>DataLoader data flow with two workers: the sampler makes batches of indices, each worker has its own index_queue, each worker process loads dataset items and collates a batch, results go to worker_result_queue, the pin_memory_thread in the main process copies them to pinned RAM, then data_queue feeds the training loop.</title><desc>Indices go out to each worker on its own queue; whole batches come back on one shared queue, get pinned, and reach your loop.</desc>
<defs><marker id="d043a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bx" x="130" y="16" width="220" height="36" rx="5"/>
<text x="240" y="39" text-anchor="middle">sampler + batching</text>
<path class="ln" d="M200,52 L142,84" marker-end="url(#d043a)"/>
<path class="ln" d="M280,52 L338,84" marker-end="url(#d043a)"/>
<rect class="bx" x="40" y="86" width="180" height="34" rx="5"/>
<text class="s mono" x="130" y="107" text-anchor="middle">index_queue 0</text>
<rect class="bx" x="260" y="86" width="180" height="34" rx="5"/>
<text class="s mono" x="350" y="107" text-anchor="middle">index_queue 1</text>
<rect class="ln dash" x="24" y="136" width="432" height="96" rx="8"/>
<text class="s m" x="240" y="152" text-anchor="middle">workers: 2 batches ahead</text>
<path class="ln" d="M130,120 V160" marker-end="url(#d043a)"/>
<path class="ln" d="M350,120 V160" marker-end="url(#d043a)"/>
<rect class="bxa" x="40" y="162" width="180" height="58" rx="5"/>
<text x="130" y="184" text-anchor="middle">worker 0</text>
<text class="s" x="130" y="206" text-anchor="middle">dataset[i] + collate</text>
<rect class="bxa" x="260" y="162" width="180" height="58" rx="5"/>
<text x="350" y="184" text-anchor="middle">worker 1</text>
<text class="s" x="350" y="206" text-anchor="middle">dataset[i] + collate</text>
<path class="ln" d="M130,220 L198,262" marker-end="url(#d043a)"/>
<path class="ln" d="M350,220 L282,262" marker-end="url(#d043a)"/>
<rect class="bx" x="120" y="264" width="240" height="34" rx="5"/>
<text class="s mono" x="240" y="285" text-anchor="middle">worker_result_queue</text>
<path class="ln" d="M240,298 V318" marker-end="url(#d043a)"/>
<rect class="bxa" x="120" y="320" width="240" height="48" rx="5"/>
<text class="s mono" x="240" y="340" text-anchor="middle">pin_memory_thread</text>
<text class="s m" x="240" y="359" text-anchor="middle">copies to pinned RAM</text>
<text class="s m" x="372" y="348">main process</text>
<path class="ln" d="M240,368 V388" marker-end="url(#d043a)"/>
<rect class="bx" x="120" y="390" width="240" height="34" rx="5"/>
<text class="s mono" x="240" y="411" text-anchor="middle">data_queue</text>
<path class="ln" d="M240,424 V444" marker-end="url(#d043a)"/>
<rect class="bxo" x="120" y="446" width="240" height="34" rx="5"/>
<text x="240" y="468" text-anchor="middle">your training loop</text>
</svg>
<figcaption>Indices go out to each worker on its own queue; whole batches come back on one shared queue, get pinned, and reach your loop.</figcaption>
</figure>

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

<figure class="dg">
<svg viewBox="0 0 500 195" role="img" aria-label="Bar chart of DataLoader tutorial speedups: baseline 1x, adding workers 3.31x, persistent workers 3.73x, batched __getitems__ 11.62x."><title>Bar chart of DataLoader tutorial speedups: baseline 1x, adding workers 3.31x, persistent workers 3.73x, batched __getitems__ 11.62x.</title><desc>Workers give 3.31x, persistent workers 3.73x, and fetching a batch at once with __getitems__ reaches 11.62x.</desc>
<text class="h" x="20" y="24">Tutorial speedup vs baseline</text>
<text x="140" y="61" text-anchor="end">baseline</text>
<rect class="bx" x="150" y="44" width="25" height="24"/>
<text class="s" x="181" y="61">1x</text>
<text x="140" y="97" text-anchor="end">+ workers</text>
<rect class="bxa" x="150" y="80" width="82.75" height="24"/>
<text class="s" x="238.75" y="97">3.31x</text>
<text x="140" y="133" text-anchor="end">+ persistent</text>
<rect class="bxa" x="150" y="116" width="93.25" height="24"/>
<text class="s" x="249.25" y="133">3.73x</text>
<text x="140" y="169" text-anchor="end">+ __getitems__</text>
<rect class="bxo" x="150" y="152" width="290.5" height="24"/>
<text class="s ok" x="446.5" y="169">11.62x</text>
</svg>
<figcaption>Workers give 3.31x, persistent workers 3.73x, and fetching a batch at once with __getitems__ reaches 11.62x.</figcaption>
</figure>

Distributed sampler — `topics/034-pytorch-dataloader/notes/distributed-sampler.md`
- `DistributedSampler` sharding by rank with `set_epoch(epoch)` needed before each iterator creation.
- Weak on: no DDP overviews, no multi-node.

MinatoLoader paper — `topics/034-pytorch-dataloader/notes/minato-loader-paper.md`
- PyTorch DataLoader wastes ~76% of GPU time. Root cause: sync batch construction + per-sample preprocessing-time variability → head-of-line blocking.
- Fix design: per-sample timeout, fast/slow queues, decoupled batch construction. 90.45% GPU utilization vs 46.4%.

<figure class="dg">
<svg viewBox="0 0 480 352" role="img" aria-label="Two timelines. Standard loader: four samples s0 to s3 load at once, s2 is slow, so the batch is ready only when s2 ends and the GPU is idle until then. MinatoLoader: s2 hits a timeout and goes to a slow queue, the batch is filled with fast samples, and the GPU starts training early. The paper reports GPU use going from 46.4% to 90.45%."><title>Two timelines. Standard loader: four samples s0 to s3 load at once, s2 is slow, so the batch is ready only when s2 ends and the GPU is idle until then. MinatoLoader: s2 hits a timeout and goes to a slow queue, the batch is filled with fast samples, and the GPU starts training early. The paper reports GPU use going from 46.4% to 90.45%.</title><desc>One slow sample holds the whole batch and leaves the GPU idle; a per-sample timeout moves it aside so training starts sooner.</desc>
<text class="h" x="20" y="22">Standard: batch waits for slowest</text>
<text class="s" x="20" y="46">s0</text>
<rect class="bxa" x="80" y="34" width="60" height="14"/>
<text class="s" x="20" y="66">s1</text>
<rect class="bxa" x="80" y="54" width="50" height="14"/>
<text class="s" x="20" y="86">s2</text>
<rect class="bxw" x="80" y="74" width="250" height="14"/>
<text class="s" x="20" y="106">s3</text>
<rect class="bxa" x="80" y="94" width="70" height="14"/>
<text class="s wa" x="205" y="86" text-anchor="middle">slow sample</text>
<path class="lo dash" d="M330,30 V146"/>
<text class="s ok" x="336" y="46">batch ready</text>
<text class="s" x="20" y="137">GPU</text>
<rect class="bx dash" x="80" y="124" width="250" height="18"/>
<text class="s m" x="205" y="137" text-anchor="middle">idle</text>
<rect class="bxo" x="330" y="124" width="110" height="18"/>
<text class="s" x="385" y="137" text-anchor="middle">train</text>
<text class="h" x="20" y="180">MinatoLoader: timeout on slow one</text>
<text class="s" x="20" y="204">s0</text>
<rect class="bxa" x="80" y="192" width="60" height="14"/>
<text class="s" x="20" y="222">s1</text>
<rect class="bxa" x="80" y="210" width="50" height="14"/>
<text class="s" x="20" y="240">s2</text>
<rect class="bxw" x="80" y="228" width="90" height="14"/>
<text class="s" x="20" y="258">s3</text>
<rect class="bxa" x="80" y="246" width="70" height="14"/>
<text class="s" x="20" y="276">s4</text>
<rect class="bxa" x="80" y="264" width="80" height="14"/>
<text class="s wa" x="176" y="240">too slow: goes to slow queue</text>
<path class="lw dash" d="M170,188 V280"/>
<text class="s wa" x="170" y="293" text-anchor="middle">timeout</text>
<text class="s" x="20" y="313">GPU</text>
<rect class="bx dash" x="80" y="300" width="90" height="18"/>
<text class="s m" x="125" y="313" text-anchor="middle">idle</text>
<rect class="bxo" x="170" y="300" width="110" height="18"/>
<text class="s" x="225" y="313" text-anchor="middle">train</text>
<text class="s ok" x="290" y="313">starts early</text>
<text class="s m" x="20" y="342">paper: GPU use 46.4% → 90.45%</text>
</svg>
<figcaption>One slow sample holds the whole batch and leaves the GPU idle; a per-sample timeout moves it aside so training starts sooner.</figcaption>
</figure>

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
