# 191 — Data pipeline

**Part:** 05 Deep Learning
**Status:** done
**Started:** 2026-12-21
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

A training step is only as fast as the batch it waits for. The data pipeline is everything between bytes on disk and a pinned batch on its way to the accelerator: a `Dataset` that fetches one sample, a sampler that decides the order, a `DataLoader` that batches and ships work to worker processes, a collate function that turns a list of samples into tensors, and the queue and shared-memory machinery that hands the batch back to the training loop. This report follows one batch through that pipeline, then covers the things that break in practice: duplicated data, dead workers, exhausted `/dev/shm`, and a GPU sitting idle because the CPU side is the bottleneck.

## The pipeline in one picture

<figure class="dg">
<svg viewBox="0 0 480 440" role="img" aria-label="One batch's trip: the sampler and batch sampler in the main process send an index list to a worker process. The worker reads files, shards or a database through dataset indexing and transforms, then collate turns the list of samples into one batch. The batch goes into a shared result queue, a pin-memory thread copies it to page-locked memory, and the training loop moves it to the device for forward, backward and step.">
<defs><marker id="d191a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">One batch's trip</text>
<rect class="gr dash" x="10" y="34" width="460" height="70" rx="6"/>
<text class="s m" x="20" y="50">main process</text>
<rect class="bxa" x="30" y="58" width="130" height="34" rx="5"/>
<text x="95" y="80" text-anchor="middle">Sampler</text>
<rect class="bxa" x="200" y="58" width="180" height="34" rx="5"/>
<text x="290" y="80" text-anchor="middle">BatchSampler</text>
<path class="la" d="M160,75 H198" marker-end="url(#d191a)"/>
<text class="s mono m" x="20" y="122">index list: [7, 2, 9, 4]</text>
<rect class="gr dash" x="10" y="134" width="460" height="96" rx="6"/>
<text class="s m" x="20" y="150">worker process</text>
<rect class="bx" x="20" y="158" width="110" height="64" rx="5"/>
<text class="s" x="75" y="180" text-anchor="middle">files</text>
<text class="s" x="75" y="198" text-anchor="middle">shards</text>
<text class="s" x="75" y="216" text-anchor="middle">database</text>
<rect class="bxa" x="155" y="158" width="140" height="64" rx="5"/>
<text class="s mono" x="225" y="180" text-anchor="middle">dataset[i]</text>
<text class="s" x="225" y="198" text-anchor="middle">decode · transform</text>
<text class="s m" x="225" y="216" text-anchor="middle">__getitem__ or __iter__</text>
<rect class="bx" x="320" y="158" width="140" height="64" rx="5"/>
<text class="s mono" x="390" y="180" text-anchor="middle">collate_fn</text>
<text class="s" x="390" y="198" text-anchor="middle">list of samples</text>
<text class="s" x="390" y="216" text-anchor="middle">→ one batch</text>
<path class="la" d="M130,190 H153" marker-end="url(#d191a)"/>
<path class="la" d="M295,190 H318" marker-end="url(#d191a)"/>
<rect class="bx" x="110" y="254" width="260" height="46" rx="5"/>
<text x="240" y="274" text-anchor="middle">result queue</text>
<text class="s m" x="240" y="292" text-anchor="middle">tensors in shared memory</text>
<path class="la" d="M390,222 V240 H240 V252" marker-end="url(#d191a)"/>
<rect class="bxa dash" x="110" y="322" width="260" height="46" rx="5"/>
<text class="mono" x="240" y="342" text-anchor="middle">_pin_memory_loop</text>
<text class="s m" x="240" y="360" text-anchor="middle">copy to page-locked memory</text>
<path class="la" d="M240,300 V320" marker-end="url(#d191a)"/>
<rect class="bxo" x="60" y="386" width="360" height="44" rx="5"/>
<text class="mono" x="240" y="405" text-anchor="middle">x.to(device, non_blocking=True)</text>
<text class="s m" x="240" y="422" text-anchor="middle">forward · backward · step</text>
<path class="la" d="M240,368 V384" marker-end="url(#d191a)"/>
</svg>
<figcaption>Indices are made in the main process; workers fetch, transform and collate; batches come back through shared memory and are pinned before the device copy.</figcaption>
</figure>

The `DataLoader` is not a dataset and not a model: it is an iterator over batches. The dataset is the source, the sampler is the order, the workers are the producers, and collate is the packer. Everything else is buffering and bookkeeping.

## 1. Dataset and DataLoader: the contract

There are two dataset protocols, both duck-typed:

- **Map-style** (`Dataset`): `__len__` plus `__getitem__(i)` returning one sample. The sampler may ask for any index in any order, so shuffling, sharding and random access are free.
- **Iterable-style** (`IterableDataset`): `__iter__` returning a stream. Use it when the data is a stream or the shard format does not support random access (tar shards, logs, message queues).

Map-style datasets may also implement `__getitems__(indices)`. When it exists, the fetcher calls it once per batch instead of calling `__getitem__` N times (verified in `_utils/fetch.py` and with torch 2.13). This is where one batched SQL query or one vectorized read pays off.

A minimal map-style dataset:

```python
class PathDataset(Dataset):
    def __init__(self, paths, transform=None):
        self.paths = paths              # cheap: metadata only
        self.transform = transform      # must be picklable for spawn

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        sample = decode(self.paths[i])  # expensive work lives here
        return self.transform(sample) if self.transform else sample
```

Rules that keep the contract sane:

- `__init__` builds an index; it does not load the data. It runs once in the parent, then each worker gets a copy.
- `__getitem__` is independent: no "current index" state, because workers call it in an arbitrary order.
- Return CPU tensors or plain Python objects; never return CUDA tensors from a worker.
- `dataset[i]` is one sample and `len(dataset)` is the number of samples. Keep that meaning.

`DataLoader(dataset)` is the glue: it combines the dataset with a sampler and a batch sampler, optionally moves the work into worker processes, and yields batches. `len(loader)` is `ceil(len(sampler) / batch_size)`; with the default sampler that is `ceil(len(dataset) / batch_size)`. For iterable-style data it is only an estimate, `len(dataset) / batch_size` with rounding by `drop_last`, because PyTorch trusts the dataset to handle multi-process sharding correctly.

### Map-style vs iterable-style

<figure class="dg">
<svg viewBox="0 0 480 320" role="img" aria-label="Top: with a map-style dataset the sampler hands indices 7, 2, 9, 4 to two workers, worker 0 gets 7 and 9, worker 1 gets 2 and 4, and each sample is loaded once. Bottom: with an iterable dataset each worker iterates the whole stream a b c d, so every item appears twice; splitting with get_worker_info, keeping i mod 2 equal to the worker id, gives each item once.">
<defs><marker id="d191b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">map-style: sampler picks indices</text>
<text class="s m" x="20" y="44">4 indices, 2 workers</text>
<rect class="bx" x="20" y="54" width="32" height="24" rx="4"/><text class="mono s" x="36" y="71" text-anchor="middle">7</text>
<rect class="bx" x="60" y="54" width="32" height="24" rx="4"/><text class="mono s" x="76" y="71" text-anchor="middle">2</text>
<rect class="bx" x="100" y="54" width="32" height="24" rx="4"/><text class="mono s" x="116" y="71" text-anchor="middle">9</text>
<rect class="bx" x="140" y="54" width="32" height="24" rx="4"/><text class="mono s" x="156" y="71" text-anchor="middle">4</text>
<path class="la" d="M172,66 L198,57" marker-end="url(#d191b)"/>
<path class="la" d="M172,66 L198,91" marker-end="url(#d191b)"/>
<rect class="bx" x="200" y="44" width="120" height="26" rx="5"/><text class="s mono" x="260" y="62" text-anchor="middle">w0: 7, 9</text>
<rect class="bx" x="200" y="78" width="120" height="26" rx="5"/><text class="s mono" x="260" y="96" text-anchor="middle">w1: 2, 4</text>
<text class="s ok" x="340" y="66">each sample</text>
<text class="s ok" x="340" y="84">loaded once</text>
<path class="gr" d="M20,120 H460"/>
<text class="h" x="20" y="146">iterable-style: every worker gets a copy</text>
<text class="s m" x="20" y="172">w0</text>
<rect class="bxw" x="60" y="156" width="30" height="24" rx="4"/><text class="mono s" x="75" y="173" text-anchor="middle">a</text>
<rect class="bxw" x="94" y="156" width="30" height="24" rx="4"/><text class="mono s" x="109" y="173" text-anchor="middle">b</text>
<rect class="bxw" x="128" y="156" width="30" height="24" rx="4"/><text class="mono s" x="143" y="173" text-anchor="middle">c</text>
<rect class="bxw" x="162" y="156" width="30" height="24" rx="4"/><text class="mono s" x="177" y="173" text-anchor="middle">d</text>
<text class="s m" x="20" y="202">w1</text>
<rect class="bxw" x="60" y="186" width="30" height="24" rx="4"/><text class="mono s" x="75" y="203" text-anchor="middle">a</text>
<rect class="bxw" x="94" y="186" width="30" height="24" rx="4"/><text class="mono s" x="109" y="203" text-anchor="middle">b</text>
<rect class="bxw" x="128" y="186" width="30" height="24" rx="4"/><text class="mono s" x="143" y="203" text-anchor="middle">c</text>
<rect class="bxw" x="162" y="186" width="30" height="24" rx="4"/><text class="mono s" x="177" y="203" text-anchor="middle">d</text>
<text class="s wa" x="220" y="178">both walk the stream</text>
<text class="s wa" x="220" y="196">→ every item twice</text>
<path class="gr" d="M20,220 H460"/>
<text class="s ok" x="20" y="244">split: keep i % 2 == worker id</text>
<text class="s m" x="20" y="274">w0</text>
<rect class="bxo" x="60" y="258" width="30" height="24" rx="4"/><text class="mono s" x="75" y="275" text-anchor="middle">a</text>
<rect class="bxo" x="128" y="258" width="30" height="24" rx="4"/><text class="mono s" x="143" y="275" text-anchor="middle">c</text>
<text class="s m" x="20" y="304">w1</text>
<rect class="bxo" x="94" y="288" width="30" height="24" rx="4"/><text class="mono s" x="109" y="305" text-anchor="middle">b</text>
<rect class="bxo" x="162" y="288" width="30" height="24" rx="4"/><text class="mono s" x="177" y="305" text-anchor="middle">d</text>
<text class="s ok" x="220" y="284">each item once</text>
</svg>
<figcaption>Map-style workers get disjoint indices; iterable-style workers each get the whole stream unless the dataset splits it with get_worker_info.</figcaption>
</figure>

## 2. Custom Dataset

The shape of a good custom dataset is the same in every domain: index in `__init__`, fetch in `__getitem__`, optional batch fetch in `__getitems__`.

- **Images:** store paths or shard offsets; open, decode and transform one image in `__getitem__`. Do not keep an open image file on the dataset object. `torchvision.io.decode_jpeg` is deprecated since torchvision 0.29 in favor of TorchCodec, and GPU decode is available in TorchCodec, DALI and nvJPEG.
- **Text:** store token arrays or an Arrow table; return `torch.tensor(ids)` and let the collate function pad.
- **Big arrays:** memory-map them (`np.memmap`, `h5py`, Arrow) so the OS pages in only the slices you touch instead of loading everything in `__init__`.
- **Databases:** keep the connection out of `__init__`; open it lazily per worker process.

Two gotchas that cost real debugging time:

- **Open handles and fork.** A file object or HDF5 handle opened in the parent is inherited by `fork` workers and shared between processes, which corrupts reads and positions. Open it lazily in `__getitem__` (keyed by PID) or in `worker_init_fn`.
- **Subclassing `Subset`.** If you override `Subset.__getitem__`, you must also override `__getitems__`, or the DataLoader raises `NotImplementedError` (verified with torch 2.13). PyTorch added this guard because `Subset.__getitems__` bypasses your custom logic.

## 3. DataLoader: the knobs

The constructor defaults: `batch_size=1`, `shuffle=False`, `sampler=None`, `batch_sampler=None`, `num_workers=0`, `collate_fn=None` (meaning `default_collate`), `pin_memory=False`, `drop_last=False`, `timeout=0`, `worker_init_fn=None`, `prefetch_factor=None` (2 when workers are on), `persistent_workers=False`, `in_order=True`.

- `batch_size=None` disables auto-batching: the dataset must return whole batches. It is mutually exclusive with `drop_last` (verified).
- `shuffle=True` is sugar for `RandomSampler`; passing both `shuffle` and `sampler` raises (verified).
- `batch_sampler` is mutually exclusive with `batch_size`, `shuffle`, `sampler` and `drop_last`.
- `drop_last=True` keeps every batch the same shape, which matters for BatchNorm and fixed-shape kernels. For an iterable dataset it drops the last non-full batch of each worker's replica.
- `prefetch_factor` is per worker: the loader queues `prefetch_factor × num_workers` batches in total, and each worker has at most `prefetch_factor` tasks outstanding.
- `persistent_workers=True` keeps the worker processes, and their dataset copies, alive between epochs. It requires `num_workers > 0`.
- `in_order=False` returns a batch as soon as any worker finishes. It removes head-of-line blocking but can skew an imbalanced dataset and complicates checkpointing.
- `timeout > 0` makes a stuck worker raise instead of hanging forever.

## 4. Batch collation

Collation is the boundary between "samples" and "a batch". `default_collate`:

- stacks tensors along a new dimension 0 (equal shapes required),
- converts NumPy arrays and Python numbers to tensors,
- leaves strings and bytes as a list,
- recurses into mappings, namedtuples and sequences, preserving the structure.

So a dataset returning `{"x": tensor, "y": "cat"}` gives `{"x": tensor[B, ...], "y": ["cat", ...]}`. This is verified behavior, not documentation only.

What it cannot do:

- Variable-length sequences. `torch.stack` raises `RuntimeError: stack expects each tensor to be equal size`.
- Ragged images, variable-size boxes, prompts of different lengths.

Write a custom collate for those:

```python
def pad_collate(batch):
    xs, ns = zip(*batch)
    x = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True)
    mask = torch.arange(x.size(1))[None, :] < torch.tensor(ns)[:, None]
    return x, mask
```

<figure class="dg">
<svg viewBox="0 0 480 330" role="img" aria-label="Three samples of token ids with lengths 3, 2 and 4 are padded to the longest length 4, giving a 3 by 4 grid where the extra cells are zero. A mask records which cells are real. default_collate alone can only stack tensors of equal shape.">
<text class="h" x="20" y="22">collate_fn: samples to one batch</text>
<text class="s m" x="20" y="46">3 samples of token ids</text>
<rect class="bx" x="20" y="58" width="34" height="24" rx="4"/><text class="mono s" x="37" y="75" text-anchor="middle">5</text>
<rect class="bx" x="58" y="58" width="34" height="24" rx="4"/><text class="mono s" x="75" y="75" text-anchor="middle">9</text>
<rect class="bx" x="96" y="58" width="34" height="24" rx="4"/><text class="mono s" x="113" y="75" text-anchor="middle">2</text>
<text class="s m" x="146" y="75">len 3</text>
<rect class="bx" x="20" y="90" width="34" height="24" rx="4"/><text class="mono s" x="37" y="107" text-anchor="middle">7</text>
<rect class="bx" x="58" y="90" width="34" height="24" rx="4"/><text class="mono s" x="75" y="107" text-anchor="middle">1</text>
<text class="s m" x="146" y="107">len 2</text>
<rect class="bx" x="20" y="122" width="34" height="24" rx="4"/><text class="mono s" x="37" y="139" text-anchor="middle">4</text>
<rect class="bx" x="58" y="122" width="34" height="24" rx="4"/><text class="mono s" x="75" y="139" text-anchor="middle">8</text>
<rect class="bx" x="96" y="122" width="34" height="24" rx="4"/><text class="mono s" x="113" y="139" text-anchor="middle">6</text>
<rect class="bx" x="134" y="122" width="34" height="24" rx="4"/><text class="mono s" x="151" y="139" text-anchor="middle">3</text>
<text class="s m" x="184" y="139">len 4</text>
<defs><marker id="d191c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<path class="la" d="M100,152 V184" marker-end="url(#d191c)"/>
<text class="s" x="112" y="172">pad to the longest (4)</text>
<text class="s m" x="140" y="206" text-anchor="end">0</text>
<text class="s m" x="140" y="234" text-anchor="end">1</text>
<text class="s m" x="140" y="262" text-anchor="end">2</text>
<rect class="bx" x="150" y="192" width="44" height="26" rx="3"/><text class="mono s" x="172" y="210" text-anchor="middle">5</text>
<rect class="bx" x="194" y="192" width="44" height="26" rx="3"/><text class="mono s" x="216" y="210" text-anchor="middle">9</text>
<rect class="bx" x="238" y="192" width="44" height="26" rx="3"/><text class="mono s" x="260" y="210" text-anchor="middle">2</text>
<rect class="gr dash" x="282" y="192" width="44" height="26" rx="3"/><text class="mono s m" x="304" y="210" text-anchor="middle">0</text>
<rect class="bx" x="150" y="220" width="44" height="26" rx="3"/><text class="mono s" x="172" y="238" text-anchor="middle">7</text>
<rect class="bx" x="194" y="220" width="44" height="26" rx="3"/><text class="mono s" x="216" y="238" text-anchor="middle">1</text>
<rect class="gr dash" x="238" y="220" width="44" height="26" rx="3"/><text class="mono s m" x="260" y="238" text-anchor="middle">0</text>
<rect class="gr dash" x="282" y="220" width="44" height="26" rx="3"/><text class="mono s m" x="304" y="238" text-anchor="middle">0</text>
<rect class="bx" x="150" y="248" width="44" height="26" rx="3"/><text class="mono s" x="172" y="266" text-anchor="middle">4</text>
<rect class="bx" x="194" y="248" width="44" height="26" rx="3"/><text class="mono s" x="216" y="266" text-anchor="middle">8</text>
<rect class="bx" x="238" y="248" width="44" height="26" rx="3"/><text class="mono s" x="260" y="266" text-anchor="middle">6</text>
<rect class="bx" x="282" y="248" width="44" height="26" rx="3"/><text class="mono s" x="304" y="266" text-anchor="middle">3</text>
<text class="s" x="340" y="210">pad = 0</text>
<text class="s" x="340" y="228">mask says</text>
<text class="s" x="340" y="246">which are real</text>
<text class="s wa" x="20" y="298">default_collate stacks equal shapes only:</text>
<text class="s mono wa" x="20" y="318">stack expects each tensor to be equal size</text>
</svg>
<figcaption>Padding turns a ragged batch into a rectangle; the mask keeps the padded zeros out of the loss. default_collate alone cannot do this.</figcaption>
</figure>

Collate runs in the worker when `num_workers > 0`. That has consequences: it must be picklable under `spawn` (top-level function, no lambda), it inherits the worker's thread limits, and an exception there comes back wrapped (`ExceptionWrapper`) with the worker traceback attached.

## 5. Worker management

What happens when you call `iter(loader)` with `num_workers=k`:

1. The main process draws `base_seed` from `loader.generator` or the global RNG.
2. It starts k daemon processes. Under `fork` they inherit the dataset; under `spawn` or `forkserver` it is pickled to them.
3. Each worker seeds itself: `torch.manual_seed(base_seed + id)`, `random.seed(base_seed + id)`, and NumPy from `_generate_state(base_seed, id)`.
4. `worker_init_fn(id)` runs after seeding and before loading.
5. The worker loops: get an index list, call `dataset[i]` (or `__getitems__`), call `collate_fn`, put the batch in the result queue.
6. Workers exit at the end of the iterator or when it is garbage collected. `persistent_workers=True` keeps them for the next epoch.

<figure class="dg">
<svg viewBox="0 0 480 380" role="img" aria-label="The life of a worker: creating the iterator draws a base seed, spawns k daemon processes, each worker seeds itself with base seed plus its id, runs worker_init_fn, loops fetching, collating and queueing batches, and exits at the end of the iterator or when it is deleted. get_worker_info returns the id, worker count, seed and dataset copy.">
<defs><marker id="d191d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">The life of a worker</text>
<rect class="bxa" x="20" y="40" width="200" height="34" rx="5"/><text class="mono s" x="120" y="62" text-anchor="middle">iter(loader)</text>
<rect class="bx" x="20" y="94" width="200" height="34" rx="5"/><text class="mono s" x="120" y="116" text-anchor="middle">draw base_seed</text>
<rect class="bx" x="20" y="148" width="200" height="34" rx="5"/><text class="s" x="120" y="170" text-anchor="middle">spawn k daemon processes</text>
<rect class="bxa" x="20" y="202" width="200" height="34" rx="5"/><text class="mono s" x="120" y="224" text-anchor="middle">seed = base_seed + id</text>
<rect class="bx" x="20" y="256" width="200" height="34" rx="5"/><text class="mono s" x="120" y="278" text-anchor="middle">worker_init_fn(id)</text>
<rect class="bx" x="20" y="310" width="200" height="34" rx="5"/><text class="s" x="120" y="332" text-anchor="middle">loop: fetch · collate · queue</text>
<path class="la" d="M120,74 V92" marker-end="url(#d191d)"/>
<path class="la" d="M120,128 V146" marker-end="url(#d191d)"/>
<path class="la" d="M120,182 V200" marker-end="url(#d191d)"/>
<path class="la" d="M120,236 V254" marker-end="url(#d191d)"/>
<path class="la" d="M120,290 V308" marker-end="url(#d191d)"/>
<rect class="gr dash" x="260" y="190" width="200" height="112" rx="6"/>
<text class="s h" x="274" y="212">get_worker_info()</text>
<text class="s mono" x="274" y="234">id</text>
<text class="s mono" x="274" y="254">num_workers</text>
<text class="s mono" x="274" y="274">seed</text>
<text class="s mono" x="274" y="294">dataset (this copy)</text>
<text class="s m" x="20" y="366">persistent_workers=True keeps them for the next epoch</text>
</svg>
<figcaption>Seeding happens before worker_init_fn, so the init hook can reuse get_worker_info().seed to seed NumPy, random or an augmentation library.</figcaption>
</figure>

`get_worker_info()` returns `None` in the main process and a `WorkerInfo` in a worker with `id`, `num_workers`, `seed` and `dataset` (that worker's copy). The standard use is sharding an iterable dataset:

```python
def __iter__(self):
    info = torch.utils.data.get_worker_info()
    worker_id, n = (0, 1) if info is None else (info.id, info.num_workers)
    for i, sample in enumerate(self.stream()):
        if i % n == worker_id:
            yield sample
```

For map-style data you do not shard: the sampler already hands out disjoint indices. For iterable data each worker gets the whole stream unless you split it, so k workers yield every item k times. Verified with 2 workers over `[0, 1, 2, 3]`: the loader yields `[0, 0, 1, 1, 2, 2, 3, 3]`.

Other worker facts:

- `torch.set_num_threads(1)` is called inside each worker, so workers do not oversubscribe torch's thread pool. Third-party pools (OpenCV, BLAS) still can; cap them in `worker_init_fn` where possible.
- Workers are daemonic, so a dataset that starts its own multiprocessing pool inside a worker fails.
- CUDA in a worker is a trap: do not initialize CUDA in the parent and then fork. Return CPU tensors and let `pin_memory` handle the transfer.
- Under `spawn`, the main module is imported in every worker: guard the entry point with `if __name__ == "__main__":` and keep the dataset, collate and init functions at module top level. Lambdas cannot be pickled.
- Worker memory: pages of parent objects that a worker reads are copied. Overall usage is roughly `num_workers × parent size`. NumPy, Pandas and Arrow buffers are not refcounted per element, so storing your index in them avoids the blowup.

## 6. DataLoader optimization

Measure first. If GPU utilization is low and time in the loader is comparable to time in the step, the pipeline is the bottleneck. Two cheap measurements: time per batch with and without the loader, and a profiler trace (or `nvidia-smi dmon`) to see the idle gaps.

The ladder, roughly in order of payoff:

1. **`num_workers`**: start with 2-4 per GPU, increase until throughput plateaus. Too many workers add IPC, memory and shm pressure. If transforms are cheap, 0 workers can win.
2. **`pin_memory=True`** plus `.to(device, non_blocking=True)`. Pinning is itself a copy, so it pays only when the host-to-device copy is significant. With workers, a dedicated thread does the pinning; with `num_workers=0` it happens inline and blocks. `pin_memory=True` is disabled with a warning when no accelerator is present.
3. **`persistent_workers=True`** when epochs are short or dataset setup is expensive.
4. **`prefetch_factor`** to smooth uneven workers (default 2, more means more memory).
5. **Make `__getitem__` cheaper**: vectorize transforms, decode on the GPU (DALI, nvJPEG, TorchCodec), remove Python loops, implement `__getitems__`, memory-map storage, use fewer and larger files (shards).
6. **Replace the stage** if you are still CPU-bound: DALI (GPU decode and augmentation), FFCV (single-file `.beton` format and a compiled pipeline), torchdata.nodes (composable nodes with state).

The PyTorch data-loading tutorial's own numbers (synthetic 512-sample dataset, 5 ms transform, 10 epochs) show the shape: 31.39 s baseline, then 9.92 s with 4 workers (3.16x), 9.77 s with `pin_memory` (3.21x), 8.49 s with persistent workers (3.70x), and 2.15 s with `__getitems__` (14.57x over baseline). Workers give the big jump; pinning and persistence are incremental; removing per-sample overhead is the next big jump.

<figure class="dg">
<svg viewBox="0 0 480 310" role="img" aria-label="Horizontal bars of the tutorial's elapsed times: baseline 31.39 seconds, 4 workers 9.92, plus pin_memory 9.77, plus persistent workers 8.49, plus __getitems__ 2.15. The two big drops are parallel workers and batched fetching.">
<text class="h" x="20" y="22">Same run, one change at a time (s)</text>
<text class="s" x="140" y="62" text-anchor="end">baseline</text>
<rect class="bxw" x="150" y="46" width="280" height="22" rx="3"/>
<text class="s" x="438" y="62">31.39</text>
<text class="s" x="140" y="102" text-anchor="end">4 workers</text>
<rect class="bxa" x="150" y="86" width="88" height="22" rx="3"/>
<text class="s" x="246" y="102">9.92</text>
<text class="s" x="140" y="142" text-anchor="end">+ pin_memory</text>
<rect class="bxa" x="150" y="126" width="87" height="22" rx="3"/>
<text class="s" x="245" y="142">9.77</text>
<text class="s" x="140" y="182" text-anchor="end">+ persistent</text>
<rect class="bxa" x="150" y="166" width="76" height="22" rx="3"/>
<text class="s" x="234" y="182">8.49</text>
<text class="s" x="140" y="222" text-anchor="end">+ __getitems__</text>
<rect class="bxo" x="150" y="206" width="19" height="22" rx="3"/>
<text class="s" x="177" y="222">2.15</text>
<text class="s m" x="20" y="262">synthetic benchmark from the PyTorch data loading tutorial</text>
<text class="s m" x="20" y="280">your numbers depend on the model, disk and transforms</text>
<text class="s ok" x="20" y="302">big jumps: parallel workers, then less per-sample work</text>
</svg>
<figcaption>The bar lengths are the tutorial's measured times, not a promise for your workload; the useful pattern is the two big drops.</figcaption>
</figure>

## 7. Dataset and DataLoader with multiprocessing

What crosses the process boundary:

- at startup: the dataset, `collate_fn` and `worker_init_fn` (pickled under spawn/forkserver, inherited under fork),
- per batch: a list of indices (main → worker) and a batch of tensors (worker → main).

Tensors are not copied through the queue: `torch.multiprocessing` moves the storage into shared memory and sends only a handle. That is why a large batch does not pay a matching pickling cost, and why `/dev/shm` fills up.

The two classic crashes:

- **`DataLoader worker (pid ...) is killed by signal: Bus error`** or `ERROR: Unexpected bus error encountered in worker`: the worker hit SIGBUS, usually because `/dev/shm` is full. Docker defaults `/dev/shm` to 64 MB. In-flight bytes are roughly `batch bytes × num_workers × prefetch_factor` (plus the pin buffer). Fix it with `--shm-size` or `--ipc=host`, fewer workers, a smaller `prefetch_factor` or batch, or a tensor-light collate. After crashes, orphaned `/dev/shm/torch_*` segments can hold space until removed.
- **`killed by signal: Killed`** (SIGKILL): usually the OOM killer, so it is RAM, not shm. Worker memory is roughly k × parent, so shrink the dataset's Python objects or the worker count.

<figure class="dg">
<svg viewBox="0 0 480 340" role="img" aria-label="Top: one parent process holds the dataset, and each of four workers can copy every parent page it reads, so memory is about four times the parent. Bottom: batches travel from workers through /dev/shm to the main process, with roughly batch times workers times prefetch bytes in flight. A bus error means shared memory is full; SIGKILL means RAM is full.">
<defs><marker id="d191f" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<text class="h" x="20" y="22">Where the memory goes</text>
<rect class="bxa" x="20" y="40" width="200" height="40" rx="5"/>
<text class="s" x="120" y="64" text-anchor="middle">parent: dataset + code</text>
<text class="s m" x="240" y="64">1 copy</text>
<rect class="bx" x="20" y="100" width="100" height="34" rx="5"/><text class="s" x="70" y="122" text-anchor="middle">worker 0</text>
<rect class="bx" x="130" y="100" width="100" height="34" rx="5"/><text class="s" x="180" y="122" text-anchor="middle">worker 1</text>
<rect class="bx" x="240" y="100" width="100" height="34" rx="5"/><text class="s" x="290" y="122" text-anchor="middle">worker 2</text>
<rect class="bx" x="350" y="100" width="100" height="34" rx="5"/><text class="s" x="400" y="122" text-anchor="middle">worker 3</text>
<text class="s wa" x="20" y="160">each worker can copy every page it reads</text>
<text class="s wa" x="20" y="178">RSS ≈ num_workers × parent</text>
<path class="gr" d="M20,196 H460"/>
<text class="h" x="20" y="220">Batches in flight</text>
<rect class="bx" x="20" y="236" width="90" height="34" rx="5"/><text class="s" x="65" y="257" text-anchor="middle">workers</text>
<rect class="bxw" x="150" y="236" width="160" height="34" rx="5"/><text class="s" x="230" y="257" text-anchor="middle">/dev/shm</text>
<rect class="bx" x="350" y="236" width="90" height="34" rx="5"/><text class="s" x="395" y="257" text-anchor="middle">main</text>
<path class="la" d="M110,253 H148" marker-end="url(#d191f)"/>
<path class="la" d="M310,253 H348" marker-end="url(#d191f)"/>
<text class="s mono" x="20" y="292">in flight ≈ batch × workers × prefetch</text>
<text class="s m" x="20" y="310">Docker defaults /dev/shm to 64 MB</text>
<text class="s wa" x="20" y="330">bus error = shm full · SIGKILL = RAM full</text>
</svg>
<figcaption>Worker copies and in-flight batches are two different memory problems with two different fixes: fewer workers or smaller objects for RAM, more /dev/shm or fewer in-flight batches for shm.</figcaption>
</figure>

Start methods:

- **`fork`** (default on Linux for Python < 3.14): fast, no pickling of the dataset, but unsafe with threads (CUDA, OpenMP, a background thread) and it shares copy-on-write pages.
- **`spawn`** (default on Windows and macOS): a fresh interpreter, requires the `__main__` guard and picklable objects, slower startup, safer.
- **`forkserver`** (default on Linux for Python ≥ 3.14): a clean server process forks the workers; safer than fork, cheaper than spawn.
- Override per loader with `multiprocessing_context="spawn"`.

Distributed training adds a sampler, not a new loader: `DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=...)`. Call `sampler.set_epoch(epoch)` every epoch or every rank shuffles identically forever. `drop_last=True` keeps ranks equal. With `drop_last=False` the sampler pads by repeating samples so every rank gets the same number of steps.

Checkpointing: plain `DataLoader` has no state, so a resumed job restarts the epoch. `StatefulDataLoader` from torchdata adds `state_dict()` and `load_state_dict()` for mid-epoch resume, including across workers.

Alternatives when you outgrow the standard loader:

- **Hugging Face `datasets`**: Arrow-backed, zero-copy tensor conversion with `with_format("torch")`, and it can be passed straight to a DataLoader; streaming mode gives an iterable dataset.
- **WebDataset**: tar shards with shard-level splitting and shuffling, built for streaming.
- **FFCV**: one `.beton` file per dataset, quasi-random sampling, a compiled pipeline.
- **DALI**: GPU decode and augmentation; `device="mixed"` lets a CPU reader feed a GPU decoder such as nvJPEG.
- **torchdata.nodes**: composable nodes with `state_dict`/`load_state_dict`, the successor direction to DataPipes.

## The single fact

The DataLoader is a bounded producer-consumer pipeline: main-process indices go out, worker-built batches come back through shared memory, and every knob is either parallelism (workers), buffering (prefetch), transfer (pin_memory) or per-sample cost (your `__getitem__` and collate) — tune the one that is actually the bottleneck.

## Source list

1. PyTorch docs, `torch.utils.data` — dataset types, DataLoader arguments, multi-process loading, randomness, memory pinning. https://docs.pytorch.org/docs/stable/data.html
2. PyTorch docs, Multiprocessing best practices — tensor sharing, start methods, CUDA. https://docs.pytorch.org/docs/stable/notes/multiprocessing.html
3. PyTorch tutorial, Data Loading Optimization in PyTorch — worker, pinning, persistence and `__getitems__` timings, `/dev/shm`, sharing strategies. https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
4. PyTorch tutorial, A guide on good usage of `non_blocking` and `pin_memory()` — why manual pinning in the main thread is blocking. https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html
5. PyTorch source, `torch/utils/data/dataloader.py`, `dataset.py`, `_utils/worker.py`, `_utils/fetch.py`, `_utils/collate.py`, `_utils/pin_memory.py` — defaults, seeding, queue sizes, daemon workers, pin thread, `__getitems__`, Subset guard. https://github.com/pytorch/pytorch/tree/main/torch/utils/data
6. PyTorch forum, Shm error in docker — `/dev/shm` exhaustion and `--ipc=host` / `--shm-size`. https://discuss.pytorch.org/t/shm-error-in-docker/22755
7. Tanel Pärnamaa, Using PyTorch + NumPy? You're making a mistake. — duplicated augmentations across workers and the NumPy seeding fix. https://tanelp.github.io/posts/a-bug-that-plagues-thousands-of-open-source-ml-projects/
8. WebDataset sharding docs and the PyTorch blog on efficient I/O — tar shards, shard-level splitting and shuffling. https://rom1504.github.io/webdataset/sharding/
9. Hugging Face `datasets`, Use with PyTorch — Arrow-backed datasets, `with_format("torch")`, streaming. https://huggingface.co/docs/datasets/use_with_pytorch
10. TorchData, `StatefulDataLoader` and `torchdata.nodes` — mid-epoch checkpointing, composable nodes. https://meta-pytorch.org/data/main/torchdata.stateful_dataloader.html
11. FFCV: Accelerating Training by Removing Data Bottlenecks (CVPR 2023) — the `.beton` format and the measured cost of per-sample processing. https://arxiv.org/abs/2306.12517
12. NVIDIA DALI, Using DALI in PyTorch and the decoder docs — GPU decode and augmentation, `device="mixed"` with nvJPEG. https://docs.nvidia.com/deeplearning/dali/main-user-guide/docs/examples/frameworks/pytorch/pytorch-basic_example.html
13. torchvision, `decode_jpeg` docs — deprecated in favor of TorchCodec. https://docs.pytorch.org/vision/stable/generated/torchvision.io.decode_jpeg.html
14. Towards Data Science, How to boost PyTorch Dataset using memory-mapped files. https://towardsdatascience.com/how-to-boost-pytorch-dataset-using-memory-mapped-files-6893bff27b99
