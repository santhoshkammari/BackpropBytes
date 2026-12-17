# 087 — PyTorch DataLoader — How Your Training Loop Actually Loads Data

**Part:** Python & Scientific Computing
**Status:** done
**Started:** 2026-10-24
**Method:** Hunt goldmines → deep-read like code → point notes → grow report

## What we are looking at

The DataLoader is the loading pipeline between the dataset and the training loop. In single-process mode (`num_workers=0`, the default), data fetching runs in the same process and may block computing. In multi-process mode (`num_workers=k > 0`), the sampler and BatchSampler run in the main process, which sends index lists to workers through per-worker index queues. Each worker calls `dataset[i]` (a pickled copy of the dataset, collate_fn, and worker_init_fn) and then `collate_fn`, and returns the batch through a shared result queue, with tensors passed in shared memory. Shuffle randomization is done in the main process because it guides loading by assigning indices to load. With `pin_memory=True`, a main-process thread (`_pin_memory_loop`) copies each batch into page-locked memory before you do the host-to-device copy with `batch.to(device, non_blocking=True)`. Workers are seeded deterministically: the main process draws `base_seed` from the loader's generator (or the global RNG), and worker `w` seeds `torch.manual_seed(base_seed + w)`, `random.seed(base_seed + w)`, and NumPy's RNG. At the end of an iteration, workers shut down, or the iterator is garbage collected. The DataLoader's `torch.utils.data.get_worker_info()` lets dataset code configure each replica independently.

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

### Source 3: ML Interview Notes — Data Pipelines: Dataset, DataLoader, Samplers, and Collation
**URL:** https://mlinterviewnotes.com/courses/pytorch/14-data-pipelines/
**Author:** ML Interview Notes

- "The sampler and batch sampler run in the main process, which sends index lists to workers through per-worker queues. Each worker calls `dataset[i]` for its indices and then `collate_fn`, and returns the batch through a shared result queue, with tensors passed in shared memory."
- "With `pin_memory=True`, a main-process thread (`_pin_memory_loop` in `_utils/pin_memory.py`) copies each batch into page-locked memory. The host-to-device copy is yours: `batch.to(device, non_blocking=True)`."
- "With `num_workers=0` everything runs inline, which is the setting for debugging: breakpoints in `__getitem__` work."
- "The main process draws `base_seed` from `loader.generator`... Worker `w` then calls `torch.manual_seed(base_seed + w)` and `random.seed(base_seed + w)`."
- "IterableDataset duplication: every worker iterates its own full copy, so `k` workers yield the stream `k` times."
- "The DataLoader `torch.utils.data.get_worker_info()` returns various useful information in a worker process (including the worker id, dataset replica, initial seed)."

## The single fact

The DataLoader's pipeline: the main process's sampler sends index lists through per-worker queues to worker processes that run `__getitem__` and `collate_fn` and return batches via a shared result queue with tensors in shared memory; `pin_memory=True` prepends a main-process pin thread, and each worker is seeded `base_seed + worker_id`.

## Source list

1. `pytorch-docs-dataloader.md` — single- vs multi-process data loading, num_workers, map-style, pin_memory
2. `raschka-datapipes.md` — the why: data loading as the training bottleneck, the background worker pipeline
3. `mlinterviewdata-pipelines.md` — end-to-end data path: sampler → BatchSampler → fetch → collate → shared memory → pinning → worker seeding
