# 087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The DataLoader is the loading pipeline between the dataset and the training loop. In single-process mode (`num_workers=0`, the default), data fetching runs in the same process and may block computing. In multi-process mode (`num_workers=k > 0`), the sampler and BatchSampler run in the main process, which sends index lists to workers through per-worker index queues. Each worker calls `dataset[i]` (a pickled copy of the dataset, collate_fn, and worker_init_fn) and then `collate_fn`, and returns the batch through a shared result queue, with tensors passed in shared memory. Shuffle randomization is done in the main process because it guides loading by assigning indices to load. With `pin_memory=True`, a main-process thread (`_pin_memory_loop`) copies each batch into page-locked memory before you do the host-to-device copy with `batch.to(device, non_blocking=True)`. Workers are seeded deterministically: the main process draws `base_seed` from the loader's generator (or the global RNG), and worker `w` seeds `torch.manual_seed(base_seed + w)`, `random.seed(base_seed + w)`, and NumPy's RNG. At the end of an iteration, workers shut down, or the iterator is garbage collected. The DataLoader's `torch.utils.data.get_worker_info()` lets dataset code configure each replica independently.

<figure class="dg">
<svg viewBox="0 0 480 526" role="img" aria-label="DataLoader with two workers: in the main process the sampler feeds the BatchSampler, which puts index lists into one index queue per worker. Each worker process runs dataset of i and collate_fn and puts the batch into a shared result queue with tensors in shared memory. Back in the main process the pin memory thread copies the batch to page-locked memory, and the training loop moves it to the device."><title>DataLoader with two workers: in the main process the sampler feeds the BatchSampler, which puts index lists into one index queue per worker. Each worker process runs dataset of i and collate_fn and puts the batch into a shared result queue with tensors in shared memory. Back in the main process the pin memory thread copies the batch to page-locked memory, and the training loop moves it to the device.</title><desc>Indices are made in the main process, loading and collating happen in the workers, and batches come back through one shared queue.</desc>
<defs><marker id="d109a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="gr dash" x="10" y="10" width="460" height="70" rx="6"/>
<text class="s m" x="20" y="27">main process</text>
<rect class="bxa" x="40" y="34" width="120" height="34" rx="5"/><text x="100" y="56" text-anchor="middle">sampler</text>
<rect class="bxa" x="200" y="34" width="150" height="34" rx="5"/><text x="275" y="56" text-anchor="middle">BatchSampler</text>
<path class="la" d="M160,51 H198" marker-end="url(#d109a)"/>
<path class="la" d="M250,68 V84 H125 V98" marker-end="url(#d109a)"/>
<path class="la" d="M300,68 V84 H355 V98" marker-end="url(#d109a)"/>
<rect class="bx" x="40" y="100" width="170" height="34" rx="5"/><text x="125" y="122" text-anchor="middle">index queue 0</text>
<rect class="bx" x="270" y="100" width="170" height="34" rx="5"/><text x="355" y="122" text-anchor="middle">index queue 1</text>
<rect class="gr dash" x="10" y="146" width="460" height="104" rx="6"/>
<text class="s m" x="240" y="162" text-anchor="middle">worker processes</text>
<path class="la" d="M125,134 V166" marker-end="url(#d109a)"/>
<path class="la" d="M355,134 V166" marker-end="url(#d109a)"/>
<rect class="bxa" x="40" y="168" width="170" height="70" rx="5"/>
<text x="125" y="188" text-anchor="middle">worker 0</text>
<text class="s mono" x="125" y="208" text-anchor="middle">dataset[i]</text>
<text class="s mono" x="125" y="226" text-anchor="middle">collate_fn</text>
<rect class="bxa" x="270" y="168" width="170" height="70" rx="5"/>
<text x="355" y="188" text-anchor="middle">worker 1</text>
<text class="s mono" x="355" y="208" text-anchor="middle">dataset[i]</text>
<text class="s mono" x="355" y="226" text-anchor="middle">collate_fn</text>
<path class="la" d="M125,238 L184,274" marker-end="url(#d109a)"/>
<path class="la" d="M355,238 L296,274" marker-end="url(#d109a)"/>
<rect class="bx" x="110" y="276" width="260" height="46" rx="5"/>
<text x="240" y="295" text-anchor="middle">result queue (shared)</text>
<text class="s m" x="240" y="313" text-anchor="middle">tensors in shared memory</text>
<rect class="gr dash" x="10" y="344" width="460" height="172" rx="6"/>
<text class="s m" x="20" y="361">main process</text>
<path class="la" d="M240,322 V368" marker-end="url(#d109a)"/>
<rect class="bxa dash" x="110" y="370" width="260" height="64" rx="5"/>
<text class="mono" x="240" y="390" text-anchor="middle">_pin_memory_loop</text>
<text class="s" x="240" y="408" text-anchor="middle">copy to page-locked memory</text>
<text class="s m" x="240" y="425" text-anchor="middle">only if pin_memory=True</text>
<path class="la" d="M240,434 V456" marker-end="url(#d109a)"/>
<rect class="bxo" x="50" y="458" width="380" height="46" rx="5"/>
<text x="240" y="477" text-anchor="middle">training loop</text>
<text class="s mono" x="240" y="495" text-anchor="middle">batch.to(device, non_blocking=True)</text>
</svg>
<figcaption>Indices are made in the main process, loading and collating happen in the workers, and batches come back through one shared queue.</figcaption>
</figure>

## Deep reads

### Source 1: PyTorch docs — torch.utils.data
**URL:** https://docs.pytorch.org/docs/stable/data.md
**Author:** PyTorch Documentation

- "A `DataLoader` uses single-process data loading by default."
- "Within a Python process, the Global Interpreter Lock (GIL) prevents true fully parallelizing Python code across threads. To avoid blocking computation code with data loading, PyTorch provides an easy switch to perform multi-process data loading by simply setting the argument `num_workers` to a positive integer."
- "In this mode, each time an iterator of a DataLoader is created (e.g. when you call `enumerate(dataloader)`), `num_workers` worker processes are created. At this point, the `dataset`, `collate_fn`, and `worker_init_fn` are passed to each worker."
- "This means that dataset access together with its internal IO, transforms (including `collate_fn`) runs in the worker process."
- "For map-style datasets, the main process generates the indices using `sampler` and sends them to the workers. So any shuffle randomization is done in the main process which guides loading by assigning indices to load."
- "After several iterations, the loader worker processes will consume the same amount of CPU memory as the parent process for all Python objects in the parent process which are accessed from the worker processes."
- "It is generally not recommended to return CUDA tensors in multi-process loading because of many subtleties in using CUDA and sharing CUDA tensors in multiprocessing. Instead, we recommend using automatic memory pinning (i.e. setting `pin_memory=True`), which enables fast data transfer to CUDA-enabled GPUs."

### Source 2: Sebastian Raschka — PyTorch DataPipes and DataLoaders
**URL:** https://sebastianraschka.com/blog/2022/datapipes.html
**Author:** Sebastian Raschka

- "The problem for us: we can use PyTorch's DataLoader that does precisely that. The DataLoader lets us specify the number of background processes for loading the next batch of data, while we are simultaneously training the model."
- "A DataLoader allows us to iterate over the dataset, creating mini-batches of data from the samples that are loaded."
- "We can avoid the bottleneck by loading data in a different thread/process, i.e., running the data loading asynchronously to the training loop."
- "It provides a nice interface for combining a dataset and a sampler, and for loading the data in batches with (or without) multiprocessing."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="Timeline: with num_workers equal to 0 the main process loads then trains, one after the other, and finishes 3 batches. With 2 workers loading in the background, training runs back to back and finishes 5 batches in the same time."><title>Timeline: with num_workers equal to 0 the main process loads then trains, one after the other, and finishes 3 batches. With 2 workers loading in the background, training runs back to back and finishes 5 batches in the same time.</title><desc>Workers load the next batches while the main process trains, so the training loop stops waiting on data.</desc>
<defs><marker id="d109b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="ah" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="10" y="24">num_workers=0: load, then train</text>
<text x="10" y="57">main</text>
<rect class="bxw" x="90" y="38" width="60" height="28"/><text class="s" x="120" y="57" text-anchor="middle">load</text>
<rect class="bxa" x="150" y="38" width="60" height="28"/><text class="s" x="180" y="57" text-anchor="middle">train</text>
<rect class="bxw" x="210" y="38" width="60" height="28"/><text class="s" x="240" y="57" text-anchor="middle">load</text>
<rect class="bxa" x="270" y="38" width="60" height="28"/><text class="s" x="300" y="57" text-anchor="middle">train</text>
<rect class="bxw" x="330" y="38" width="60" height="28"/><text class="s" x="360" y="57" text-anchor="middle">load</text>
<rect class="bxa" x="390" y="38" width="60" height="28"/><text class="s" x="420" y="57" text-anchor="middle">train</text>
<text class="s wa" x="10" y="90">training waits for every load: 3 batches</text>
<text class="h" x="10" y="126">num_workers=2: load in background</text>
<text x="10" y="159">worker 0</text>
<rect class="bxw" x="90" y="140" width="60" height="28"/><text class="s" x="120" y="159" text-anchor="middle">b1</text>
<rect class="bxw" x="210" y="140" width="60" height="28"/><text class="s" x="240" y="159" text-anchor="middle">b3</text>
<rect class="bxw" x="330" y="140" width="60" height="28"/><text class="s" x="360" y="159" text-anchor="middle">b5</text>
<text x="10" y="193">worker 1</text>
<rect class="bxw" x="150" y="174" width="60" height="28"/><text class="s" x="180" y="193" text-anchor="middle">b2</text>
<rect class="bxw" x="270" y="174" width="60" height="28"/><text class="s" x="300" y="193" text-anchor="middle">b4</text>
<rect class="bxw" x="390" y="174" width="60" height="28"/><text class="s" x="420" y="193" text-anchor="middle">b6</text>
<text x="10" y="227">main</text>
<rect class="bx dash" x="90" y="208" width="60" height="28"/><text class="s m" x="120" y="227" text-anchor="middle">wait</text>
<rect class="bxa" x="150" y="208" width="60" height="28"/><text class="s" x="180" y="227" text-anchor="middle">b1</text>
<rect class="bxa" x="210" y="208" width="60" height="28"/><text class="s" x="240" y="227" text-anchor="middle">b2</text>
<rect class="bxa" x="270" y="208" width="60" height="28"/><text class="s" x="300" y="227" text-anchor="middle">b3</text>
<rect class="bxa" x="330" y="208" width="60" height="28"/><text class="s" x="360" y="227" text-anchor="middle">b4</text>
<rect class="bxa" x="390" y="208" width="60" height="28"/><text class="s" x="420" y="227" text-anchor="middle">b5</text>
<text class="s ok" x="10" y="260">training runs back to back: 5 batches</text>
<path class="ln" d="M90,280 H458" marker-end="url(#d109b)"/>
<text class="s m" x="80" y="284" text-anchor="end">time</text>
</svg>
<figcaption>Workers load the next batches while the main process trains, so the training loop stops waiting on data.</figcaption>
</figure>

### Source 3: ML Interview Notes — Data Pipelines: Dataset, DataLoader, Samplers, and Collation
**URL:** https://mlinterviewnotes.com/courses/pytorch/14-data-pipelines/
**Author:** ML Interview Notes

- "The sampler and batch sampler run in the main process, which sends index lists to workers through per-worker queues. Each worker calls `dataset[i]` for its indices and then `collate_fn`, and returns the batch through a shared result queue, with tensors passed in shared memory."
- "With `pin_memory=True`, a main-process thread (`_pin_memory_loop` in `_utils/pin_memory.py`) copies each batch into page-locked memory. The host-to-device copy is yours: `batch.to(device, non_blocking=True)`."
- "With `num_workers=0` everything runs inline, which is the setting for debugging: breakpoints in `__getitem__` work."
- "The main process draws `base_seed` from `loader.generator`... Worker `w` then calls `torch.manual_seed(base_seed + w)` and `random.seed(base_seed + w)`."
- "IterableDataset duplication: every worker iterates its own full copy, so `k` workers yield the stream `k` times."
- "The DataLoader `torch.utils.data.get_worker_info()` returns various useful information in a worker process (including the worker id, dataset replica, initial seed)."

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="The main process draws one base_seed; worker w seeds torch and random with base_seed plus w. With an IterableDataset and 2 workers, each worker walks its own full copy of the stream, so every item comes out twice."><title>The main process draws one base_seed; worker w seeds torch and random with base_seed plus w. With an IterableDataset and 2 workers, each worker walks its own full copy of the stream, so every item comes out twice.</title><desc>Seeds differ by worker id, but an IterableDataset is not split: k workers repeat the stream k times.</desc>
<defs><marker id="d109c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="24">one base seed, one seed per worker</text>
<rect class="bxa" x="20" y="64" width="130" height="36" rx="5"/>
<text class="mono" x="85" y="87" text-anchor="middle">base_seed</text>
<text class="s m" x="20" y="118">from loader.generator</text>
<rect class="bx" x="250" y="40" width="210" height="30" rx="5"/><text class="s mono" x="355" y="60" text-anchor="middle">w0: base_seed + 0</text>
<rect class="bx" x="250" y="80" width="210" height="30" rx="5"/><text class="s mono" x="355" y="100" text-anchor="middle">w1: base_seed + 1</text>
<rect class="bx" x="250" y="120" width="210" height="30" rx="5"/><text class="s mono" x="355" y="140" text-anchor="middle">w2: base_seed + 2</text>
<path class="la" d="M150,82 L248,55" marker-end="url(#d109c)"/>
<path class="la" d="M150,82 L248,95" marker-end="url(#d109c)"/>
<path class="la" d="M150,82 L248,135" marker-end="url(#d109c)"/>
<text class="s m" x="460" y="170" text-anchor="end">used by torch.manual_seed, random.seed</text>
<text class="h" x="20" y="204">IterableDataset, k = 2 workers</text>
<text x="20" y="233">worker 0</text>
<rect class="bx" x="110" y="214" width="34" height="28"/><text class="mono" x="127" y="233" text-anchor="middle">a</text>
<rect class="bx" x="144" y="214" width="34" height="28"/><text class="mono" x="161" y="233" text-anchor="middle">b</text>
<rect class="bx" x="178" y="214" width="34" height="28"/><text class="mono" x="195" y="233" text-anchor="middle">c</text>
<text class="s m" x="226" y="233">full copy of the stream</text>
<text x="20" y="267">worker 1</text>
<rect class="bx" x="110" y="248" width="34" height="28"/><text class="mono" x="127" y="267" text-anchor="middle">a</text>
<rect class="bx" x="144" y="248" width="34" height="28"/><text class="mono" x="161" y="267" text-anchor="middle">b</text>
<rect class="bx" x="178" y="248" width="34" height="28"/><text class="mono" x="195" y="267" text-anchor="middle">c</text>
<text class="s m" x="226" y="267">full copy of the stream</text>
<text class="s wa" x="20" y="294">loader yields the stream 2 times: every item twice</text>
</svg>
<figcaption>Seeds differ by worker id, but an IterableDataset is not split: k workers repeat the stream k times.</figcaption>
</figure>

## The single fact

The DataLoader's pipeline: the main process's sampler sends index lists through per-worker queues to worker processes that run `__getitem__` and `collate_fn` and return batches via a shared result queue with tensors in shared memory; `pin_memory=True` prepends a main-process pin thread, and each worker is seeded `base_seed + worker_id`.

## Source list

1. `pytorch-docs-dataloader.md` — single- vs multi-process data loading, num_workers, map-style, pin_memory
2. `raschka-datapipes.md` — the why: data loading as the training bottleneck, the background worker pipeline
3. `mlinterviewdata-pipelines.md` — end-to-end data path: sampler → BatchSampler → fetch → collate → shared memory → pinning → worker seeding
