# 11. Data pipeline and tokenizer

> Scope: `megatron/core/datasets/` (`indexed_dataset.py`, `gpt_dataset.py`, `gpt_fim_dataset.py`, `blended_dataset.py`, `blended_megatron_dataset_builder.py`, `data_schedule.py`, `data_schedule_utils.py`, `megatron_dataset.py`, `helpers.cpp`), `megatron/training/datasets/` (`providers.py`, `data_samplers.py`, `sft_dataset.py`, `varlen_dataset.py`), `megatron/core/tokenizers/`. Source: Megatron-LM commit abadb1d.

## In one picture

```mermaid
flowchart TD
    B["raw .bin token file"] --> I["IndexedDataset: .bin + .idx, mmap or file reader"]
    I --> G["GPTDataset: document, sample and shuffle indices"]
    G --> BL["BlendedDataset: mixes several datasets by weight"]
    BL --> DL["DataLoader with a Megatron sampler"]
    DL --> PS["packing scheduler (optional): pack to seqlen, dynamic CP"]
    PS --> TR["training loop: batch on this rank"]
    T["tokenizer + metadata.json"] --> G
    F["FIM transform"] --> G
    S["SFT / varlen datasets"] --> DL
```

The pipeline turns a flat token file into the exact batch a rank needs at step `n`, deterministically, so a run can be resumed from `consumed_samples`.

## What this part does

**Inputs:** one or more tokenized datasets on disk (`.bin` + `.idx`), blend weights, a tokenizer, the sequence length, and the parallelism layout.

**Outputs:** for each training step, a batch dict on every rank: `tokens`, `labels`, `loss_mask`, `position_ids`, `attention_mask` (or `cu_seqlens` for packed sequences), and optionally `document_ids`.

The layers, bottom up:

1. **Low level** – `IndexedDataset`: random access to a token stream by document and offset.
2. **Mid level** – `GPTDataset` (or `BERTDataset`, `T5Dataset`, `SFTDataset`, `VarlenDataset`): cuts the stream into training samples of `seq_length`.
3. **Top level** – `BlendedDataset`: mixes several mid-level datasets according to weights.
4. **Loader** – samplers split the global batch across DP ranks; the packing scheduler can regroup samples.

## File map

| Path | What it is |
| - | - |
| `datasets/indexed_dataset.py` (1108 lines) | `IndexedDataset`, `IndexedDatasetBuilder`, `DType`, `_IndexWriter`, `_IndexReader`, bin readers: `_MMapBinReader`, `_FileBinReader`, `_S3BinReader`, `_MultiStorageClientBinReader`. |
| `datasets/gpt_dataset.py` (1018 lines) | `GPTDatasetConfig`, `GPTDataset`, `_build_document_index`, `_build_shuffle_index`, `_get_ltor_masks_and_position_ids`, `MockGPTDataset`. |
| `datasets/gpt_fim_dataset.py` | `GPTFIMDatasetConfig`, `GPTFIMDataset`: fill-in-the-middle transforms. |
| `datasets/blended_dataset.py` | `BlendedDataset`: weighted mixture, with a per-rank split. |
| `datasets/blended_megatron_dataset_builder.py` | `BlendedMegatronDatasetBuilder.build()`. |
| `datasets/megatron_dataset.py` | `MegatronDataset` base: cache paths, unique description hash. |
| `datasets/data_schedule.py` (926 lines) | `BasePackingScheduler`, `DpBalancedScheduler`, `DefaultDynamicCPScheduler`, `wrap_data_iterator`, `get_batch_on_this_rank_for_sequence_packing`. |
| `datasets/data_schedule_utils.py` | Helpers: sample grouping, padding, cu_seqlens building. |
| `datasets/helpers.cpp` / `helpers.py` | C++ fast path for building the sample index (optional build). |
| `training/datasets/providers.py` | `build_gpt_datasets`, `is_dataset_built_on_rank`, `call_dataset_provider`. |
| `training/datasets/data_samplers.py` | `build_pretraining_data_loader`, `MegatronPretrainingSampler`, `MegatronPretrainingRandomSampler`, `MegatronFullValidationSampler`. |
| `training/datasets/sft_dataset.py` | `SFTDataset` (chat-formatted data, loss mask on assistant tokens). |
| `training/datasets/varlen_dataset.py` | `VarlenDataset`: variable-length samples for packing, converters from alpaca / sharegpt / messages / raw text. |
| `core/tokenizers/` | `MegatronTokenizer`, `MegatronTokenizerBase`, text libraries (`sentencepiece`, `huggingface`, `tiktoken`, `byte-level`, `sft`, ...), vision tokenizers, chat templates, reasoning/tool parsers. |

## How it works, step by step

### 1. IndexedDataset: the on-disk format

`IndexedDataset` (`indexed_dataset.py:607`) is a memory-mapped array of token ids plus an index. The builder (`:933`) writes two files per dataset:

- `*.bin` – the raw tokens, concatenated document after document.
- `*.idx` – a header (dtype code, element size, document count) plus, per document, its start offset and length.

`_IndexReader` (`:239`) parses the header and exposes `sizes`, `pointers` and document boundaries. `_MMapBinReader` (`:395`) maps the `.bin` file with `numpy.memmap`; `_FileBinReader` (`:433`) reads on demand; S3 and MultiStorage readers do the same over object storage (`object_storage_utils.py`). `__getitem__(i)` returns document `i` as a numpy array; `get(i, offset, length)` returns a slice.

The format is the same as GPT-NeoX / original Megatron's `preprocess_data.py` output, so existing tokenized corpora load unchanged.

### 2. GPTDataset: cutting documents into samples

`GPTDataset` (`gpt_dataset.py:158`) wraps `IndexedDataset` and builds three arrays once, then caches them:

| Array | Shape | Meaning |
| - | - | - |
| `document_index` | 1-D | Ordered document ids (the documents assigned to this split). |
| `sample_index` | 2-D | For each sample: `(document index, offset)` at its start and end. |
| `shuffle_index` | 1-D | A random permutation of the sample range. |

`_build_document_sample_shuffle_indices()` (`:495`) splits the token stream into `seq_length + 1`-token samples (the `+1` gives labels shifted by one), possibly spanning several documents, and writes the three `.npy` files under a cache directory keyed by a hash of the config. With `defer_npy_index_mmap` it only writes paths and mmaps lazily.

`__getitem__(idx)` (`:282`) maps `idx` through `shuffle_index`, reads the document slices, pads the last sample if short, and returns `tokens`, `labels`, `loss_mask`, `position_ids` and `attention_mask` (causality is implicit, so the mask is usually not materialized). `_get_ltor_masks_and_position_ids()` (`:820`) builds them left-to-right, resetting at EOD when `reset_position_ids` / `reset_attention_mask` are set, and zeroing the loss on the EOD token when `eod_mask_loss`.

### 3. Blend: mixing corpora

`BlendedDataset` (`blended_dataset.py`) takes N mid-level datasets and weights `w_i`, and exposes a single index space where dataset `i` contributes `w_i` of the samples. Each rank builds only the portion it needs, so the mixture is consistent across ranks without every rank holding every dataset. `--data-path` takes a space-separated list of prefixes and `--data-args` (or the weights in `--data-path`'s sibling argument) their weights; for example `--data-path a b c --data-args "1.0 2.0 1.0"`. `--split` gives the train/valid/test proportions (for example `99 1 0`), or `--train-data-path` etc. per split.

`BlendedMegatronDatasetBuilder` (`blended_megatron_dataset_builder.py:30`) orchestrates: validate the blend, compute sample counts, build one low-level dataset per path (only on the ranks that need it, per `is_built_on_rank`), and wrap them in blends.

### 4. Samplers and the DataLoader

`build_pretraining_data_loader()` (`data_samplers.py:45`) picks a batch sampler:

- **`single`** – `MegatronPretrainingSampler` (`:148`): each DP rank takes a contiguous chunk of `micro_batch_size` samples at `consumed_samples` offset. Together the DP ranks consume every sample exactly once per "epoch". Deterministic and resumable.
- **`cyclic`** – `MegatronPretrainingRandomSampler` (`:311`): shuffles by epoch with a seed, optionally shards by rank (`data_sharding`).
- **full validation** – `MegatronFullValidationSampler` (`:226`): covers the whole validation set exactly once.

The `torch.utils.data.DataLoader` uses `num_workers`, `pin_memory`, `persistent_workers` and an explicit generator seeded from the global seed, so worker RNG is reproducible.

### 5. Packing and dynamic context parallelism

`data_schedule.py` reshapes samples into efficient batches when `--sequence-packing-scheduler` or dynamic CP is enabled:

- `BasePackingScheduler` (`:85`) defines `get_required_sample_keys()` and `run(data_iterator, num_microbatches, ...)`.
- `DpBalancedScheduler` (`:155`) packs sequences in their original order up to `max_seqlen_per_dp_cp_rank * cp_size`, so every DP×CP rank gets a balanced token count.
- `DefaultDynamicCPScheduler` (`:440`) additionally chooses a CP size per batch from the actual token counts, so short batches do not pay for a large CP.
- `wrap_data_iterator()` (`:503`) returns the scheduled iterator; `get_batch_on_this_rank_for_sequence_packing()` (`:623`) slices the packed batch to this rank's CP/TP view and builds `cu_seqlens` (THD format) plus the padding mask.

This is where data meets the packed-sequence attention of section 06: a batch of variable-length documents becomes one flat `[t, h]` tensor with `PackedSeqParams`.

### 6. FIM and SFT variants

- **FIM** (`gpt_fim_dataset.py`): `GPTFIMDataset` transforms a sample with fill-in-the-middle. It splits a document into prefix / middle / suffix and permutes them (PSM or SOP order) at a configurable rate, which teaches an LLM to infill code. It reuses the GPT index machinery and overrides `_query_document_sample_shuffle_indices`.
- **SFT** (`sft_dataset.py`): `SFTDataset` reads chat-formatted records, applies the tokenizer's chat template, and builds a `loss_mask` that is 1 only on assistant tokens. `SFTLowLevelDataset` decouples storage from tokenization.
- **Varlen** (`varlen_dataset.py`): `VarlenDataset` keeps samples unpadded for packing; converters accept alpaca, sharegpt, a messages list, or raw text (`_alpaca_to_messages`, `_sharegpt_to_messages`, `_select_converter`).

### 7. Tokenizers

`MegatronTokenizer.from_pretrained(path, metadata_path=...)` (`megatron_tokenizer.py:36`) reads a `metadata.json` next to the tokenizer files. The metadata names a `library` and a `class_name`/`class_path`; `check_if_safe_class()` guards against executing arbitrary remote code unless `trust_remote_class=True`. Supported text libraries (`TEXT_LIBRARIES`): `sentencepiece`, `huggingface`, `megatron`, `tiktoken`, `byte-level`, `null-text`, `sft`. Vision has `multimodal` and `null-multimodal`.

All implementations subclass `MegatronTokenizerBase`, so the training loop only sees `tokenize`, `detokenize`, `vocab_size`, special-token ids, and `apply_chat_template`. `text/parsers/` holds reasoning and tool-call parsers (DeepSeek-R1, Nemotron-v3, Qwen3-coder) that turn raw generation into `reasoning_content` and tool calls.

### 8. The `.idx` file, byte by byte

The index file is a fixed header followed by three flat arrays. `_IndexWriter` (`indexed_dataset.py:129`) writes it, `_IndexReader` (`:239`) reads it:

| Bytes | Content |
| - | - |
| 9 | Magic header (`_INDEX_HEADER`) |
| 8 | Version, `<Q`, always `1` |
| 1 | Dtype code, `<B` (see `DType`, `:57`) |
| 8 | Sequence count, `<Q` |
| 8 | Document count, `<Q` |
| `4 × sequences` | Sequence lengths, `int32` |
| `8 × sequences` | Sequence pointers into the `.bin` file, `int64` |
| `8 × (documents + 1)` | Document indices, `int64` |
| `1 × sequences` | Sequence modes, `int8`, only for multimodal datasets |

The dtype codes are `uint8=1, int8=2, int16=3, int32=4, int64=5, float64=6, float32=7, uint16=8`. Token data is usually `uint16` (vocabularies under 65536) or `int32`, which is why `DType.optimal_dtype(cardinality)` (`:114`) returns `uint16` below 65500 and `int32` above it.

Everything is read with `numpy.frombuffer` over a `numpy.memmap` of the `.idx` file (`:286`). Opening a dataset is therefore O(1): nothing is copied, and the OS pages in only the arrays that are touched. `IndexedDataset.__init__` checks the invariants afterwards: `sequence_lengths.shape[0] == document_indices[-1] == len(index) == sequence_count` (`:670`), so a truncated or mismatched pair of files fails at load time, not mid-run.

Access has three shapes (`:786`):

- `dataset[i]` returns sequence `i` as a numpy array (plus its mode if multimodal).
- `dataset[a:b]` returns a list of sequences. The slice must be contiguous (`step != 1` raises), because it does one big read from `sequence_pointers[a]` and splits it at the cumulative lengths (`:826`).
- `dataset.get(i, offset, length)` returns a slice of sequence `i`: it adds `offset × dtype_size` to the pointer and reads `length` tokens (`:861`). This is the call `GPTDataset` uses to stitch a sample out of document fragments.

The bin readers are interchangeable: `_MMapBinReader` (`:395`) for local files, `_FileBinReader` (`:433`) for on-demand reads, `_S3BinReader` (`:496`) and `_MultiStorageClientBinReader` (`:582`) for object storage (mmap must be off there). Pickling (`__getstate__`, `:732`) stores the path and flags, not the mapping, so every DataLoader worker re-opens the files in its own process.

### 9. IndexedDatasetBuilder: how a corpus is written

`IndexedDatasetBuilder` (`:933`) is the write side. It keeps `sequence_lengths`, `document_indices` (starting at `[0]`) and the open `.bin` handle, and offers:

| Method | Use |
| - | - |
| `add_item(tensor, mode=0)` (`:955`) | Append one sequence. |
| `add_document(tensor, lengths, modes=None)` (`:969`) | Append a document made of several sequences and record its boundary. |
| `add_documents(ak.Array, eod_token=...)` (`:989`) | Batched jagged write (needs `awkward`): flattens a chunk of documents, optionally inserts an EOD between them, and extends the index in one go. |
| `end_document()` (`:1046`) | Close the current document after a series of `add_item` calls. |
| `add_index(path_prefix)` (`:1050`) | Append an existing dataset whole, for concatenating corpora. |
| `finalize()` | Write the `.idx` file through `_IndexWriter`. |

The sequence/document split is the important design point: a **sequence** is the unit of random access and the unit stored in `sequence_lengths`, while a **document** groups sequences and is only represented by `document_indices` (document `d` starts at sequence `document_indices[d]`). GPT preprocessing writes one sequence per document, but the format allows a document to contain many sequences, which is what multimodal data uses (each sequence is an image or a text piece, each document a sample).

### 10. From a sample index to a batch tensor

`GPTDataset.__getitem__` (`gpt_dataset.py:282`) is the hot path, and it is worth following the exact order:

1. `idx = shuffle_index[idx]` (`:433`). The three index arrays are loaded lazily with `mmap_mode='r'` when `defer_npy_index_mmap` is set (`:420`).
2. `sample_index[idx]` and `sample_index[idx + 1]` give the `(document, offset)` of the sample's start and end (`:436`).
3. If both ends are in the same document, one `dataset.get(doc, offset, length + add_extra_token_to_sequence)` call returns the whole sample (`:443`).
4. Otherwise the sample spans documents, and the loop (`:460`) reads the first document from its offset to the end, every middle document whole (`length=None`), and the last from 0 to its end offset. Each part's length is kept in `document_lengths`.
5. The parts are concatenated, then shifted: with `add_extra_token_to_sequence`, `tokens = text[:-1]` and `labels = text[1:]` (`:298`); without it, `labels = roll(text, -1)` and the last label becomes the pad token (`:303`).
6. `_get_ltor_masks_and_position_ids()` (`:820`) builds the causal mask, the loss mask and the position ids. When `reset_position_ids`, `reset_attention_mask` and `eod_mask_loss` are all off, the result is identical for every sample and is cached (`masks_and_position_ids_are_cacheable`, `:188`); the loss mask is cloned on each access because it is modified in place (`:328`).
7. Padding is neutralized: `loss_mask[labels == pad] = 0`, and pad ids in `tokens`/`labels` are mapped to 0 so the embedding lookup stays in range (`:332`). The `idx is None` sample, used to pad a batch, gets an all-zero loss mask (`:339`).
8. With `inter_document_masking` (`:342`), the sample is already THD: `cu_seqlens` is the cumulative sum of `document_lengths` (with the extra token and the padding folded into the last document), `max_seqlen` is its largest gap, position ids are reset per document, and `cu_seqlens` is padded to `sequence_length + 1` entries so samples with different document counts can be stacked by the default collate (`:377`).
9. The returned dict has one of three shapes: the THD variant (`tokens, labels, loss_mask, position_ids, cu_seqlens, max_seqlen`), the masked variant (adds `attention_mask`), or the minimal variant (`:390`).

Note that `attention_mask` is only materialized when `create_attention_mask` is set. For ordinary causal attention the mask is implicit in the kernel, so building it would be pure waste.

### 11. The three index arrays and their caches

`_build_document_sample_shuffle_indices()` (`:495`) produces exactly three arrays:

| Array | Built by | Meaning |
| - | - | - |
| `document_index` | `_build_document_index()` (`:754`) | Ordered document ids for this split, repeated per epoch and shuffled with a `numpy.random.RandomState(seed)`. If the final epoch is short (`< 80%` of a full epoch, `:591`), it is kept separate so its samples do not mix with full epochs. |
| `sample_index` | `helpers.build_sample_idx()` (`:638`) | `(document, offset)` at each sample boundary, shape `[num_samples + 1, 2]`. The C++ fast path in `helpers.cpp` is used when built; otherwise the Python version runs. |
| `shuffle_index` | `_build_shuffle_index()` (`:788`) | A permutation of the sample range. The first `num_samples` entries (one epoch) are shuffled, and any remaining entries are shuffled separately, so epoch boundaries are preserved. |

The cache file names are `{unique_description_hash}-{ClassName}-{Split}-{description.txt,document_index.npy,sample_index.npy,shuffle_index.npy}` under `--data-cache-path`, or `<data prefix>/cache/GPTDataset_indices` if no cache path is given (`:525`). The hash comes from the dataset description (paths, split, sequence length, seed, tokenizer), so changing `--seq-length` or the seed invalidates the cache automatically. Only rank 0 builds when the cache misses (`:558`); the other ranks then read the files.

Three cache knobs change the behavior: `fast_cache_load` skips the file-existence check and asserts nothing about index consistency (`:540`, `:669`); `defer_npy_index_mmap` does not build the arrays at all, only records their paths, and `__len__` computes the sample count arithmetically instead (`:259`); and `mmap_bin_files` controls whether the `.bin` file is mapped or read on demand. On a shared filesystem, the first option is what makes a restart of hundreds of ranks cheap.

### 12. Determinism and resume

Data position is part of the checkpoint: `consumed_samples` is stored by §12 and passed to `build_pretraining_data_loader(dataset, consumed_samples)` on restart, so the run continues at the same sample, not just the same step.

- **`single`** (`MegatronPretrainingSampler`, `data_samplers.py:148`): a global batch of `micro_batch_size × dp_size` is consumed in order, and rank `r` takes the `r`-th microbatch slice of it. Contiguous, deterministic, trivially resumable.
- **`cyclic`** (`MegatronPretrainingRandomSampler`, `:311`): `epoch = consumed_samples // active_total_samples`, and the permutation is `torch.randperm(bucket_size, generator=manual_seed(epoch))` (`:376`). With `data_sharding` each rank shuffles its own bucket (`:369`); without it, the shuffled stream is strided across ranks (`idx_range_active[rank::dp_size]`, `:388`). The last incomplete batch is dropped.
- **full validation** (`MegatronFullValidationSampler`, `:226`): covers the validation set exactly once, for `--full-validation`.

The `DataLoader` gets its own `torch.Generator` seeded from `torch.initial_seed()` (`:135`). The comment explains why: the default generator would be drawn when the iterator is created, which is after `load_checkpoint()` has restored the RNG state, so the seed would depend on checkpoint timing. With a private generator, worker RNG is reproducible. `_worker_init_fn` (`:22`) also installs exit-signal handling in workers so Ctrl-C does not hang.

### 13. The packing scheduler in detail

Packing exists because a batch of variable-length samples wastes compute on padding. The scheduler concatenates samples into flat THD tensors up to a token budget per DP×CP rank, so every rank does real work on nearly every token.

`BasePackingScheduler` (`data_schedule.py:85`) holds the budget and the grid: `max_seqlen_per_dp_cp_rank`, `cp_size`, `dp_size`, `microbatch_group_size_per_vp_stage`, `pad_sequences` and `max_num_seqs`. Its `get_required_sample_keys()` (`:114`) is the contract with the dataset: `tokens`, `labels`, `loss_mask`, `position_ids`, `original_seq_len`, `padded_seq_len`. `run()` (`:122`) consumes the raw iterator and returns a scheduled one.

- **`DpBalancedScheduler`** (`:155`): the physical capacity is `max_seqlen_per_dp_cp_rank × cp_size` (`:160`). It walks samples in their original order and greedily fills a microbatch while the packed length fits (`:183`), where each sample's cost comes from `get_packed_sequence_length()` (`data_schedule_utils.py:48`): with padding on and `cp_size > 1`, the length is rounded up to a multiple of `2 × cp_size` (zigzag padding). It then moves samples between groups so the number of packed groups is a multiple of `dp_size` (times the VPP group size), because every DP rank must receive the same number of microbatches (`:201`).
- **`DefaultDynamicCPScheduler`** (`:440`): sorts samples longest first (`:466`), then repeatedly calls `next_dynamic_cp_group_packing_aware()` (`data_schedule_utils.py:699`), which chooses a CP size from the allowed set for each group. Short groups run with a small CP and do not pay for the full one; `align_sample_id_groups()` (`:994`) rebalances the groups when VPP needs them aligned.

`wrap_data_iterator()` (`:503`) builds the scheduler from `--sequence-packing-scheduler` (`dp_balanced` or `default_dynamic_cp`), takes `dp`, `dp_cp`, `tp`, `pp` from the `ProcessGroupCollection`, computes the alignment (`get_packed_sequence_alignment()`, `data_schedule_utils.py:29`: `lcm(2 × sp, 32 × sp)` when MXFP8 is active, plus any user-requested alignment), and shrinks the capacity to a multiple of it (`:553`).

After the scheduler has formed the packed global batch, `get_batch_on_this_rank_for_sequence_packing()` (`:623`) slices it to this rank's CP/TP view, builds `cu_seqlens`, the padded `cu_seqlens_padded` and the THD padding mask (`_build_thd_padding_mask()`, `:43`), and returns `(tokens, labels, loss_mask, attention_mask, position_ids, packed_seq_params, padding_mask)`. When `--cuda-graph-thd-max-packed-sequences` is set, `_pad_packed_graph_metadata()` (`data_schedule_utils.py:56`) pads the metadata to a fixed number of documents and sets `max_seqlen` to a stable upper bound, so CUDA graphs can capture the packed path (§13).

### 14. SFT and varlen data

The SFT path reuses the `MegatronDataset` scaffolding but replaces the token-index logic with conversation handling.

- **`SFTLowLevelDataset`** (`sft_dataset.py:41`) only reads records from disk. Tokenization happens later, in `SFTDataset` workers, so it parallelizes.
- **`SFTDataset.__getitem__`** (`:137`) takes one record, merges its conversations, splits them at every `system` message (`_split_conversations`, `:102`), and tokenizes each with `tokenize_conversation(return_target=True)`. Several conversations are packed into one `sequence_length` sample, each padded to `padding_divisor` (`_calculate_padding_divisor`, `:117`: TP×2, CP×2, and also ×DP when dynamic CP is on), and `cu_seqlens` records the boundaries. `targets` is the loss mask: 1 on assistant tokens only.
- **`VarlenDataset`** (`varlen_dataset.py:311`) returns **one conversation per sample, unpadded** (only aligned to the pad granularity), plus `original_seq_len`/`padded_seq_len` for the scheduler. It truncates to `sequence_length + 1` and keeps an EOD at the end (`:400`), so a truncated assistant turn still has a stop token. `varlen_sbhd_validation` mode instead pads to `sequence_length + 1` and returns a conventional masked sample, as a numerical reference for the THD path (`:417`).
- **Converters** (`:212`) turn the raw record into a messages list: `_alpaca_to_messages`, `_sharegpt_to_messages`, `_messages_passthrough`, or `_raw_text_loader` for plain text.

## Key data structures

| Name | File | Main fields |
| - | - | - |
| `IndexedDataset` | `indexed_dataset.py:607` | `path_prefix`, `bin_reader`, `index`, `sequence_lengths`, `document_indices`, `_mmap_index`. |
| `IndexedDatasetBuilder` | `indexed_dataset.py:933` | `dtype`, `output_file` (.bin), `_IndexWriter` (.idx), `add_document`, `finalize`. |
| `GPTDatasetConfig` | `gpt_dataset.py:26` | `random_seed`, `sequence_length`, `reset_position_ids`, `reset_attention_mask`, `eod_mask_loss`, `blend`, `blend_per_split`, `split`, `path_to_cache`, `tokenizer`, `mmap_bin_files`, `fast_cache_load`. |
| `GPTDataset` | `gpt_dataset.py:158` | `dataset` (IndexedDataset), `document_index`, `sample_index`, `shuffle_index`, `config`, cached masks. |
| `BlendedDataset` | `blended_dataset.py` | `datasets`, `weights`, `size`, `_split` (this rank's share). |
| `MegatronPretrainingSampler` | `data_samplers.py:148` | `total_samples`, `consumed_samples`, `micro_batch_size`, `data_parallel_rank`, `data_parallel_size`, `drop_last`. |
| `BasePackingScheduler` | `data_schedule.py:85` | `max_seqlen_per_dp_cp_rank`, `cp_size`, `dp_size`, `microbatch_group_size_per_vp_stage`, `pad_sequences`, `max_num_seqs`. |

## Pseudocode

```python
# --- one-time setup ---
dataset = IndexedDataset("corpus")                     # mmap .bin, parse .idx
gpt = GPTDataset(dataset, indices, num_samples, Split.train, config)
#   builds: document_index, sample_index, shuffle_index (cached as .npy)

blend = BlendedDataset([gpt_a, gpt_b], weights=[0.5, 0.5], size=...)

loader = DataLoader(blend, batch_sampler=MegatronPretrainingSampler(
    total_samples=len(blend), consumed_samples=ckpt.consumed_samples,
    micro_batch_size=mbs, data_parallel_rank=dp_rank, data_parallel_size=dp_size))

if packing: iterator = wrap_data_iterator(loader, scheduler=DpBalancedScheduler(...))

# --- each step ---
for batch in iterator:            # dict of tensors on this rank
    tokens, labels, loss_mask, position_ids = batch["tokens"], batch["labels"], ...
    loss = model(tokens, position_ids, labels=labels, loss_mask=loss_mask)
```

## Knobs

| Knob | Read in | Meaning |
| - | - | - |
| `--data-path`, `--data-args`, `--split` | `GPTDatasetConfig.blend`, `split` | Dataset prefixes, blend weights, train/valid/test proportions. |
| `--seq-length` | `GPTDatasetConfig.sequence_length` | Sample length. |
| `--dataloader-type` | `DataloaderConfig.dataloader_type` | `single`, `cyclic`, `external`. |
| `--num-workers`, `--pin-memory`, `--persistent-workers` | DataLoader | Worker and transfer settings. |
| `--data-sharding` | `MegatronPretrainingRandomSampler` | Shard the shuffled stream by rank. |
| `--mmap-bin-files`, `--fast-cache-load` | `GPTDatasetConfig` | How the `.bin`/index are read. |
| `--reset-position-ids`, `--reset-attention-mask`, `--eod-mask-loss` | `GPTDatasetConfig` | EOD handling in the sample builder. |
| `--tokenizer-type`, `--tokenizer-model` | `MegatronTokenizer` | Which tokenizer library and files to load. |
| `--fim-rate`, `--fim-split-sample`, `--fim-fragment-sample` | `GPTFIMDatasetConfig` | Fill-in-the-middle rates. |
| `--sequence-packing-scheduler` | `data_schedule.py` | Enable packing (`DpBalancedScheduler` / dynamic CP). |
| `--sft`, `--chat-template` | `SFTDataset` | Supervised fine-tuning data and formatting. |

## How it connects

- **Gets from §01:** `build_train_valid_test_data_iterators` is called during init; the loop asks for `batch` in `train_step`.
- **Gets from §02:** DP rank and size decide which slice of the data each rank reads.
- **Gets from §06:** the packing scheduler feeds `PackedSeqParams` (THD) and `cu_seqlens` into attention and MoE.
- **Gives to §05:** the batch is the unit the DP all-reduce is averaged over; global batch size is `micro_batch_size × num_microbatches × DP`.
- **Gives to §12:** `consumed_samples` is checkpointed and restored, so data position is part of a resume.
- **Gives to §14/§15:** inference and RL reuse the tokenizer and the SFT/varlen datasets.

## Not confirmed

- I did not run the data pipeline. The flow is read from the code.
- The exact blend-weight argument syntax has changed over releases; the README and `arguments.py` are the source of truth for a given version.
- The packing scheduler has several modes (static/dynamic CP, VPP-aware groups). I described the default path, not every branch.
- `helpers.cpp` is an optional compiled fast path; when it is not built, Python `build_sample_idx` runs instead.
