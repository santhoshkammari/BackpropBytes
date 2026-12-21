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
