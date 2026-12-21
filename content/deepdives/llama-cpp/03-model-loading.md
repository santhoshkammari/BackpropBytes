# 03. Model loading, memory mapping and saving

> Scope: `src/llama-model-loader.{cpp,h}`, `src/llama-mmap.{cpp,h}`, `src/llama-model.cpp` (creation and loading), `src/llama-model-saver.{cpp,h}`, `src/llama-io.{cpp,h}`, `src/llama-hparams.*` (loading side), `src/llama.cpp` (init from file). Source: llama.cpp commit 6a72ead.

## In one picture

Loading a model has three jobs. Read the GGUF file and build a table of tensors. Ask the architecture code to make one ggml tensor per weight. Give each tensor memory on a device and fill it, by copying bytes or by mapping the file.

The code splits these jobs into separate objects:

- `llama_model_loader` reads the file(s) and owns the metadata, tensor table, files and memory maps.
- `llama_file`, `llama_mmap` and `llama_mlock` do the low-level I/O over `fopen`/`open`, `mmap` and `mlock`.
- `llama_model_base` and each architecture class (`llama_model_llama`, ...) turn names into real tensors and choose their devices.
- `llama_model_saver` writes a loaded model back to GGUF.
- `llama_io_write_i` and `llama_io_read_i` are byte-stream interfaces for saving and restoring runtime state.

```mermaid
flowchart LR
    A["llama_model_load_from_file"] --> B["llama_model_loader"]
    B --> C["llama_file"]
    B --> D["llama_mmap"]
    B --> E["gguf metadata context"]
    B --> F["weights_map: name to file offset"]
    A --> G["llama_model_create by arch"]
    G --> H["load_hparams"]
    G --> I["load_vocab"]
    G --> J["load_tensors"]
    J --> K["load_arch_tensors: create_tensor"]
    J --> L["backend buffers per buffer type"]
    J --> M["load_all_data"]
    M --> C
    M --> D
    N["llama_model_save_to_file"] --> O["llama_model_saver"]
    O --> P["gguf_write_to_file"]
    Q["llama_io_write_i / read_i"] --> R["KV cache state save and restore"]
```

## What this part does

This part answers one question. How does a `.gguf` file on disk become a set of ggml tensors that the graph can use?

The answer has five stages.

1. **Metadata and tensor table.** `gguf_init_from_file()` parses the GGUF header, key-value pairs and tensor info, with `no_alloc = true` so no tensor data is read. The loader keeps the `gguf_context` and the `ggml_context` that holds the tensor metadata.
2. **File handling.** Each shard gets a `llama_file` (buffered or direct I/O). A `llama_mmap` maps it into the address space when the load mode allows it. A `llama_mlock` pins pages so the kernel cannot swap them.
3. **Tensor creation.** `create_tensor()` checks each weight's name, shape and type. It picks a buffer type (`ggml_backend_buffer_type_t`) that the device supports for the operation that will use the weight, and makes the ggml tensor in a context for that buffer type.
4. **Allocation and data load.** One backend buffer is allocated per context, or one per file range when mmap is active. `load_all_data()` copies bytes or points tensors at mapped pages, and reports progress per tensor.
5. **Saving.** `llama_model_saver` copies hyperparameters, vocabulary and every tensor into a fresh GGUF context and writes it with `gguf_write_to_file()`.

## File map

| File | Lines | Role |
| --- | ---: | --- |
| `src/llama-model-loader.h` | 286 | Declares `llama_model_loader`, `llama_tensor_weight`, the `TENSOR_*` flags and the `lazy_read` helper. |
| `src/llama-model-loader.cpp` | 2084 | Implements the loader: GGUF open, split discovery, key getters, tensor creation, mmap setup, data load. |
| `src/llama-mmap.h` | 91 | Declares `llama_file`, `llama_mmap`, `llama_mlock`, `llama_prefetch`. |
| `src/llama-mmap.cpp` | 1140 | POSIX and Windows implementations of the three I/O wrappers, plus aligned direct I/O reads. |
| `src/llama-model.cpp` | 4008 | Model base class. Loading parts: `llama_model_base::load_hparams`, `load_vocab`, `load_tensors`, `create_tensor`, `load_tensors_hadamard`. |
| `src/llama-model-saver.h` | 39 | Declares `llama_model_saver`. |
| `src/llama-model-saver.cpp` | 622 | Builds a GGUF context from a live model and writes it. |
| `src/llama-io.h` | 40 | Abstract `llama_io_write_i` / `llama_io_read_i` byte streams. |
| `src/llama-io.cpp` | 20 | String helpers: length prefix plus bytes. |
| `src/llama-hparams.h` | 620 | Hyperparameter fields. |
| `src/llama-hparams.cpp` | 381 | Derives per-layer values (for example `n_layer()` = `n_layer_all - n_layer_nextn`). |
| `src/llama.cpp` | 614 | Public entry points: `llama_model_load_from_file`, `_from_splits`, `_from_file_ptr`, `init_from_user`, `save_to_file`. |

## How it works, step by step

### 3.1 Entry points

All public load functions go through `llama_model_load_from_file_impl()` in `src/llama.cpp`. It checks that exactly one source is given: a `gguf_context`, a path, or an open `FILE *`. It installs a default progress callback that prints one dot per percent when the caller passes none.

Then it calls `llama_model_load()`, which does the real sequence and returns a pair of status and model pointer.

```mermaid
flowchart TD
    S["llama_model_load()"] --> C1["llama_model_loader ctor"]
    C1 --> C2["gguf_init_from_file with no_alloc"]
    C2 --> C3["build weights_map from tensor metadata"]
    C3 --> C4["open split files, reject duplicate names"]
    C4 --> C5["llama_model_create chooses arch class"]
    C5 --> C6["load_hparams then load_vocab"]
    C6 --> C7["load_tensors"]
    C7 --> C8["assign layers to devices"]
    C8 --> C9["load_arch_tensors: create_tensor per weight"]
    C9 --> C10["done_getting_tensors: counts and scales"]
    C10 --> C11["init_mappings: mmap the files"]
    C11 --> C12["allocate one buffer per context"]
    C12 --> C13["load_all_data: copy or map each tensor"]
    C13 --> C14["unmap file ranges that were not used"]
    C14 --> C15["model ready"]
```

Status codes: `0` is success, `-1` is error, `-2` means the progress callback cancelled the load. On `-2` the model is dropped and the caller gets `nullptr`.

### 3.2 Opening the GGUF and building the tensor table

The constructor `llama_model_loader::llama_model_loader()` is at `src/llama-model-loader.cpp:543`. Its first job is the main file.

```cpp
// simplified
struct ggml_context * ctx = NULL;
struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx };
metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
metadata = metadata_ptr.get();
get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
llm_kv = LLM_KV(llm_arch_from_string(arch_name));
files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
contexts.emplace_back(ctx);
for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
    if (weights_map.find(cur->name) != weights_map.end()) {
        throw std::runtime_error("invalid model: tensor is duplicated");
    }
    n_elements += ggml_nelements(cur);
    n_bytes    += ggml_nbytes(cur);
    weights_map.emplace(cur->name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
}
```

`metadata_ptr` is a `gguf_context_ptr`, a smart pointer. `contexts` keeps the metadata `ggml_context` alive, because the tensor-info `ggml_tensor` objects live there.

The `weights_map` is a `std::map<std::string, llama_tensor_weight, weight_name_comparer>`. The comparator parses `blk.%d.` with `sscanf`, so a lower block number comes first. That gives a deterministic, layer-ordered walk later.

Each `llama_tensor_weight` stores the shard index `idx`, the absolute data offset `offs`, and a pointer to the metadata tensor. The constructor computes the offset and checks it:

```cpp
offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
    throw std::runtime_error("tensor data is not within the file bounds, model is corrupted or incomplete");
}
```

The first condition catches integer overflow. The second catches a truncated file.

This matters for sharded models. In a split file the tensor-data offset is relative to that shard, not to the first file. So the loader never trusts the main metadata offset for subsidiary files. It builds one unified index over all shards.

### 3.3 Split files

After the main file, the constructor reads `LLM_KV_SPLIT_COUNT` (`split.n_split`), which is optional. If it is greater than one, the model is a multi-part file.

The rules are:

- The model must be loaded with the first split. `LLM_KV_SPLIT_NO` of the given file must be 0, else the loader throws "illegal split file idx".
- `llama_get_list_splits()` builds the expected names with `llama_split_prefix()` and `llama_split_path()`. For example, `model-00002-of-00004.gguf` gives the prefix `model` and four paths.
- Explicit paths (`llama_model_load_from_splits`) win over generated ones when the file names match. Extra paths are appended after the backbone.
- Every backbone shard's own `split.no` is checked against its position. Extra shards are exempt.
- Tensor names must be unique across shards, with one exception. An extra PLE-only shard (`per_layer_token_embd.weight`) may replace the table in the model. The old size is subtracted and the new size added.

The PLE case exists because the per-layer embedding table can ship separately. Each extra shard is probed with a metadata-only `gguf_init_from_file()` and checked with `is_ple_only()`. If one is found, shard order validation is relaxed and a missing shard is skipped with a log message. At the end, `LLM_KV_SPLIT_TENSORS_COUNT` is compared with the number of tensors found. A mismatch is an error unless extras are in use. A final check makes sure exactly one split was skipped and that the declared tensor count matches.

### 3.3.1 Embedded GGUF and user metadata

Two other sources are supported.

- **`FILE * file`**: `gguf_init_from_file_ptr()` reads from an already open stream. The `llama_file` wraps the handle without owning it (`owns_fp = false`). With mmap, the GGUF data section must be aligned to the CPU buffer alignment. The loader checks `gguf_get_data_offset(metadata) % tensor_align` and refuses to map otherwise.
- **`gguf_context * metadata`** (`llama_model_init_from_user`): the caller already parsed the metadata. `files` stays empty. This is the "virtual" mode. `create_tensor()` then makes tensors from metadata only, and `load_all_data()` calls the caller's `set_tensor_data()` callback for every tensor.

### 3.4 File type and metadata dump

After the tensor table is built, the constructor guesses the file type. It counts tensors per `ggml_type` and takes the most common one, maps it to a `llama_ftype`, and marks it guessed with `LLAMA_FTYPE_GUESSED`. A real `general.file_type` key overrides the guess.

Then it logs every metadata key with its type and a shortened value, plus a count per tensor type. With `LLAMA_TRACE` set, it also logs every tensor with shard, shape and size.

Finally, if mmap was requested but `llama_mmap::SUPPORTED` is false, it warns and disables mmap. It stores `check_tensors`, `no_alloc` and `load_mtp` for later.

### 3.5 Reading metadata values: the GKV templates

Metadata access is a template layer in namespace `GGUFMeta` (`src/llama-model-loader.cpp:110`). `GGUFMeta::GKV<T>` knows the expected `gguf_type` for a C++ type `T` and the matching `gguf_get_val_*()` function. `get_kv()` throws on a type mismatch.

On top of this, `llama_model_loader` offers:

| Method | Use |
| --- | --- |
| `get_key(key, value, required)` | One scalar, with a KV override if present. |
| `get_arr(key, vector/array, required)` | A typed array, with element-type and length checks. |
| `get_arr_n(key, n, required)` | Only the length of an array. |
| `get_key_or_arr(key, array, n, required)` | A scalar repeated `n` times, or an array of exactly `n`. Used for per-layer values. |

Every one of them throws when `required` is true and the key is missing. When `required` is false, the caller keeps its default value. This is how optional metadata is handled everywhere in the code.

### 3.6 `llama_file`: buffered or direct I/O

`llama_file` (`src/llama-mmap.h:20`) hides its platform code behind a pimpl. The POSIX implementation is in `src/llama-mmap.cpp`. Normal mode opens with `ggml_fopen()`, measures the size by seeking to the end, and seeks back. Direct I/O (`LLAMA_LOAD_MODE_DIRECT_IO`) tries `open(path, O_RDONLY | O_DIRECT)`, with the alignment from `fstat().st_blksize`.

Direct I/O has strict rules: offset, length and destination address must be multiples of the block size. `read_raw_unsafe()` does the raw read. `read_aligned_chunk()` rounds the offset down and the end up, stages through an aligned buffer of at most `LLAMA_DIRECT_IO_BUFFER_SIZE` (64 MiB), and copies only the wanted bytes. On `EFAULT`, `EINVAL` or `EIO` the code closes the descriptor, reopens the file buffered, and continues with a warning. Windows uses the same logic with a `FILE_FLAG_NO_BUFFERING` handle.

### 3.7 `llama_mmap`: mapping a file

`llama_mmap` maps a whole file read-only. On POSIX (`llama_mmap::impl` in `src/llama-mmap.cpp`):

```cpp
int fd = file->file_id();
int flags = MAP_SHARED;
if (numa) { prefetch = 0; }
posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
```

Three tuning steps follow:

- **Prefetch.** `ranges_complement(lazy_ranges, min(size, prefetch))` gives the non-lazy ranges, and each gets `POSIX_MADV_WILLNEED`. Prefetching a lazy tensor would defeat lazy loading.
- **Lazy ranges.** These get `POSIX_MADV_RANDOM`, because they are read row by row.
- **NUMA.** The whole mapping gets `POSIX_MADV_RANDOM`, and prefetch is disabled.

`mapped_fragments` starts as `[0, size)`. `unmap_fragment(first, last)` aligns the range to pages, calls `munmap()`, and splits the fragment list. The destructor unmaps only the fragments that remain mapped, so a partly used file gives back unused pages. On Windows the code uses `CreateFileMappingA` and `MapViewOfFile`, and `unmap_fragment()` does nothing.

### 3.8 `llama_mlock`: locking pages

`llama_mlock` pins pages in RAM so the kernel cannot swap them out. `init(ptr)` records the base address. `grow_to(target_size)` rounds the target up to the page size and locks only the new part with `mlock()`.

On failure it prints a hint to raise `RLIMIT_MEMLOCK` (`ulimit -l`) and sets `failed_already`. Later calls then do nothing. One failed lock does not stop the load. The rest just stays pageable.

### 3.9 `llama_prefetch`: warming ranges

`llama_prefetch(llama_memory_ranges)` (`src/llama-mmap.cpp`) merges overlapping page-aligned ranges and calls `madvise(MADV_WILLNEED)` on each. Windows uses one `PrefetchVirtualMemory` call. Merging matters: adjacent tensor ranges become one advice call.

### 3.10 `init_mappings`: building the maps

`llama_model_loader::init_mappings()` (`src/llama-model-loader.cpp:1598`) runs after all tensors are created. It runs when mmap is on, or when any tensor is lazy:

```cpp
for (uint32_t idx = 0; idx < files.size(); idx++) {
    bool is_numa = /* ask the CPU backend: ggml_backend_cpu_is_numa */;
    const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;
    auto mapping = std::make_unique<llama_mmap>(files[idx].get(), prefetch_size, is_numa, lazy.for_file(idx));
    mmaps_used.emplace_back(mapping->size(), 0);
    if (mlock_mmaps) { /* one llama_mlock per mapping, init to mapping->addr() */ }
    mappings.emplace_back(std::move(mapping));
}
for (const auto & it : weights_map) { size_data += ggml_nbytes(it.second.tensor); }
```

`prefetch_size = -1` means "prefetch the whole file". The last loop sets `size_data`, the progress denominator. It also grows in `create_tensor()` for duplicated tensors.

### 3.11 `create_tensor`: from a name to a ggml tensor

`llama_model_loader::create_tensor()` (`src/llama-model-loader.cpp:1220`) is the heart of the loader. The architecture code calls it through `llama_model_base::create_tensor()`. A call carries:

- `hparams`, and four buffer-type lists: CPU, input layer, output layer, repeating layer.
- `LLM_TN_IMPL tn`: the tensor name builder (arch, tensor kind, suffix, block id, expert id).
- `ne`: the expected shape.
- `flags`: a bit mask of `TENSOR_*`.

The function works in this order.

**1. One context per buffer type.** `ctx_for_buft()` looks up `ctx_map` with the key `{ buft, is_lazy }`. On a miss it creates a `ggml_context` with `no_alloc = true` and room for `n_tensors + 1 + 2*n_layer` tensor headers. Lazy tensors get their own context, because they have their own buffer type and lifetime.

**2. Metadata lookup and sanity checks.** `buft_for_tensor()` starts from the metadata tensor:

- A missing tensor is an error, unless `TENSOR_NOT_REQUIRED` is set, which returns `nullptr`.
- `token_embd.weight` with `TENSOR_DUPLICATED` is treated as `output.weight`. Some models use one tensor for both roles, but the two uses are different operations.
- `llm_tensor_info_for()` gives the layer kind (input, output, repeating) and the operation (for example `GGML_OP_MUL_MAT`).
- Unused tensors are logged and skipped when the op is `GGML_OP_NONE` or `TENSOR_SKIP` is set. Their bytes leave `size_data`.

**3. Scale checks.** For a matmul weight the matching `.scale` or `.input_scale` tensor is looked up. A type that needs a scale but has none is an error ("re-convert the model"). So is a scale of the wrong shape: it must be scalar, one value per output channel, or one per expert.

**4. Buffer type selection.**

- If the tensor is lazy, the CPU buffer type is used (`lazy_read::buft()`), and matmul weights are recorded in `matmul_weight_bufts`.
- Otherwise the buffer list depends on the layer kind. A user override (`tensor_buft_overrides`, a regular expression on the name) wins. An override to the CPU buffer type is re-resolved against the CPU extra buffer list. Without an override, `select_weight_buft()` returns the first buffer type whose device supports the operation. With mmap, a host buffer for a GPU is replaced by the plain CPU buffer type, because a second host copy is wasted.
- A tensor that gets a different buffer type than the first in its list is counted in `n_tensors_moved`.

**5. Support test.** `weight_buft_supported()` builds a tiny graph for the real op with the real weight: `ggml_get_rows`, `ggml_mul_mat_ext`, `ggml_mul_mat_id_ext`, `ggml_add`, `ggml_rope_ext`, `ggml_ssm_conv`, `ggml_ssm_scan`, and so on. A zero-size buffer is attached to the weight temporarily, then `ggml_backend_dev_supports_op(dev, op_tensor)` answers. This is how the loader avoids, for example, a `Q4_K` weight on a backend that cannot multiply it.

**6. Virtual mode.** When `files` is empty, the tensor type comes from `gguf_find_tensor()` (or F32 if absent). A synthetic metadata tensor is built from `ne` and the type, and `ggml_dup_tensor()` creates the real tensor. `TENSOR_SKIP_IF_VIRTUAL` returns `nullptr` before this. Architecture code uses it for alternative layouts, such as a fused QKV tensor that does not exist when the caller supplies tensors one by one.

**7. Normal mode.** `check_tensor_dims()` verifies the shape. With `TENSOR_ALLOW_RESHAPE` only the element count is checked. Otherwise every dimension is checked, and extra dimensions must be 1. Then:

- With `TENSOR_READ_LAZY`, `lazy.add()` decides whether this tensor is read on demand. It records the file range only when `w` is given (`no_alloc` passes `nullptr`).
- The metadata copy may be reshaped. `GGML_ASSERT(ggml_nbytes(&t_meta) == ggml_nbytes(cur))` guarantees the byte size is unchanged.
- With `TENSOR_DUPLICATED`, an existing tensor with the same name in the same context is returned. This shares one tensor between two places, for example `tok_embd` and `output`.
- Otherwise `ggml_dup_tensor()` makes the tensor. `n_created` grows, or `size_data` grows for a duplicate, because duplicate bytes are loaded twice.

### 3.12 `done_getting_tensors`: the final checks

`llama_model_loader::done_getting_tensors()` (`src/llama-model-loader.cpp:1557`) runs after the architecture created every tensor. It has three checks.

1. **Scales exist.** Collect all created names across contexts. For each tensor whose type needs a scale, build the expected name (`foo.weight` becomes `foo.scale`) and check it is present. A missing scale is an error.
2. **Count.** `n_created` must not exceed `n_tensors`. A smaller count is an error, unless `partial` is true. That flag is for a GGUF that also holds a sibling model, for example an MTP part. At this commit `load_tensors()` calls it with the default `false`.
3. **Report.** Tensors moved away from their preferred buffer type are reported: the first one and the count.

### 3.13 `load_all_data`: filling the tensors

`llama_model_loader::load_all_data()` (`src/llama-model-loader.cpp:1740`) does the actual transfer, one ggml context at a time.

It starts by choosing an upload strategy.

- **Async upload** needs: no mmap, no `check_tensors`, a first buffer whose type is the device default, and a device that supports `async`, `host_buffer` and `events`. Then it allocates four pinned host staging buffers of 1 MiB (64 MiB plus twice the alignment for direct I/O) and four events.
- **Without mmap**, tensors in non-host memory are sorted first and biggest first, so the staging buffer is largest while fewest weights are resident.

Then it walks the tensors in order.

```cpp
// simplified
for (ggml_tensor * cur : tensors) {
    const llama_tensor_weight * w = get_weight(cur->name);
    if (!w) continue;                              // tensor of a sibling model
    if (progress_callback && !progress_callback((float) size_done / size_data, ud)) return false;
    const size_t n = ggml_nbytes(cur);

    if (use_mmap || lazy.has(cur)) {
        uint8_t * data = (uint8_t *) mappings[w->idx]->addr() + w->offs;
        ggml_backend_buffer_t buf = nullptr;
        for (auto & b : bufs) {                        // find the buffer around this tensor
            const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(b);
            if (base && base <= data && data + n <= base + ggml_backend_buffer_get_size(b)) { buf = b; break; }
        }
        if (check_tensors) validate_later(cur, data, n);   // std::async
        if (buf && cur->data == nullptr) {
            ggml_backend_tensor_alloc(buf, cur, data);        // tensor points into the mapping
            if (lmlocks && !lazy.has(cur)) lmlocks[w->idx]->grow_to(w->offs + n);
            mmaps_used[w->idx].first  = min(first,  w->offs);
            mmaps_used[w->idx].second = max(second, w->offs + n);
        } else {
            ggml_backend_tensor_set(cur, data, 0, n);          // copy
        }
    } else if (ggml_backend_buffer_is_host(cur->buffer)) {
        files[w->idx]->seek(w->offs, SEEK_SET);
        files[w->idx]->read_raw(cur->data, n);
        if (check_tensors) validate_later(cur, cur->data, n);
    } else if (upload_backend) {
        // read aligned chunks into pinned memory, ggml_backend_tensor_set_async, event per chunk
    } else {
        // direct I/O or buffered fallback: read the aligned range into a staging buffer,
        // then ggml_backend_tensor_set(cur, data, 0, n)
    }
    size_done += n;
}
```

Some details in that loop matter.

- With mmap, a file's tensors may live in several host buffers, because each buffer wraps one mapping range. The code looks for the buffer whose `[base, base+size)` holds the data pointer.
- In the mmap path the tensor is attached with `ggml_backend_tensor_alloc()`. No bytes are copied; the kernel reads pages on demand. `mmaps_used` records the lowest and highest used offsets per file, so unused head and tail can be unmapped later.
- `grow_to()` is skipped for lazy tensors. Locking them would fault in the whole tensor, which is what lazy loading avoids.

At the end:

- Pending events are synchronized and freed, and host buffers and the upload backend are released.
- All validation futures are collected. Any invalid tensor makes the function throw "found tensors with invalid data".
- When `size_done >= size_data`, unused parts of every mapping are unmapped: `[0, mmaps_used.first)` and `[mmaps_used.second, size)`.
- The progress callback is called once with `1.0f`. Its return value is still honored, because allocations must be freed on cancel.

### 3.14 `check_tensors`

`--check-tensors` validates the tensor data itself, not just the metadata. Two places call `ggml_validate_row_data(type, data, size)`:

- `load_data_range()` checks every range it reads.
- `load_all_data()` checks each tensor, in the mmap and host-buffer paths, through `std::async` futures. The checks run in parallel with the next reads and are joined before the function returns.

The validation knows the block layout of each quantized type. It catches NaN or out-of-range scales and similar corruption. It is off by default, because it costs time.

### 3.15 `llama_model_base::load_tensors`: placing weights on devices

`llama_model_base::load_tensors()` (`src/llama-model.cpp:1882`) is where all the pieces meet.

**1. Load mode resolution.** `use_mlock` is true for `MLOCK` and `MMAP_MLOCK`. In `AUTO` mode, mmap is disabled if any device reports `caps.mmap_support == false`. Lazy `AUTO` becomes `OFF` in the same case.

**2. Buffer type lists.** `make_cpu_buft_list()` builds the CPU list: the CPU default type, then extra types such as repack or AMX when `use_extra_bufts` is set. For every GPU, `make_gpu_buft_list()` builds the device list and appends the CPU list as a fallback.

**3. Split points.** If `tensor_split` is null or all zeros, each device's share is its free memory (host memory when a device reports zero). The shares become normalized cumulative fractions.

**4. Layer assignment.** `i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`. `get_layer_buft_list(il)` returns the CPU below that point. Above it, `std::upper_bound` on the split fractions picks the device. The input layer always stays on the CPU, because offloading it has little benefit. The output layer is treated as layer `n_layer_all`.

**5. Tensor creation.** `load_arch_tensors(ml)` is the per-architecture function. For Llama, `llama_model_llama::load_arch_tensors()` in `src/models/llama.cpp` creates `tok_embd`, `output_norm`, and then per layer the attention and FFN weights. For example:

```cpp
tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
output    = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
if (output == NULL) {
    output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
}
```

After that, K/V cache scales are created for every layer that has a KV cache. `post_arch_tensors(ml)` does any architecture-specific extra work.

**6. Bookkeeping.** `done_getting_tensors()` runs. `tensors_by_name` is filled from every context. `load_prec_policy(ml)` reads the per-tensor precision policy.

**7. Mapping.** Prefetch is disabled when mmap is on, mlock is off, some layers are on a GPU, and the model (minus lazy tensors) is larger than host RAM. Prefetching would only evict earlier shards. Then `init_mappings(prefetch, use_mlock ? &mlock_mmaps : nullptr)` builds the maps.

**8. Buffers.** For every context:

- Empty contexts are skipped. Lazy contexts add their size to `lazy_size`.
- If mmap (or a mapped lazy context) is in use, the buffer type is the device default, and the device supports `buffer_from_host_ptr`, one buffer is created per file range from `get_mapping_ranges(idx, ctx)`. Each wraps mapping pages directly: no copy, and a device buffer pins only what this context reads.
- Otherwise one buffer is allocated for the whole context with `ggml_backend_alloc_ctx_tensors_from_buft()`. With `no_alloc` a dummy zero-size buffer is attached to every tensor. With mlock, every host buffer is locked.
- Every buffer is marked `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, so the scheduler prefers the backend that holds a weight.

`get_mapping_ranges()` merges the ranges of this context's tensors and subtracts the ranges of other contexts' tensors. A tensor mapped in several contexts (the token embedding) is not "foreign". Without this, a Metal buffer would pin data its context never reads, such as lazy tensors or MoE tensors kept on the CPU.

**9. Data.** `no_alloc` returns before any data is read. Without mmap, contexts whose first buffer is not host memory are moved first. Then `load_all_data()` runs per context, and `false` (cancelled) makes `load_tensors()` return false. Finally the mappings move into the model (`pimpl->mappings`, `pimpl->mapping_paths`), the per-layer embedding scale is read back, and `load_tensors_hadamard()` builds the Hadamard rotation tensors when the model declares them.

### 3.16 Hyperparameters and vocabulary

`llama_model_base::load_hparams()` (`src/llama-model.cpp:1602`) reads the metadata into `llama_hparams`.

- All scalar GGUF key-values are copied into `gguf_kv` as strings, and a few string arrays are kept.
- `load_hparams_hadamard()` reads the optional `prism.hadamard.*` group and validates it.
- Core keys follow: `context_length`, `embedding_length`, `block_count`, expert counts, head counts and FFN lengths. Per-layer values use `get_key_or_arr()` on zero-filled arrays. `n_head_kv` defaults to `n_head`.
- `load_arch_hparams(ml)` reads architecture-specific keys. The description string, file type and RoPE type are set.

`llama_hparams` derives values instead of storing them. For example `n_layer()` returns `n_layer_all - n_layer_nextn` (`src/llama-hparams.cpp:375`). So the next-token-prediction layers are loaded from the file but not counted as normal layers.

`llama_model_base::load_vocab()` is short: `vocab.load(ml, LLM_KV(arch))`.

### 3.17 Saving a model back to GGUF

The public function is `llama_model_save_to_file()` (`src/llama.cpp:492`):

```cpp
void llama_model_save_to_file(const struct llama_model * model, const char * path_model) {
    llama_model_saver ms(model);
    ms.add_kv_from_model();
    ms.add_tensors_from_model();
    ms.save(path_model);
}
```

The `llama_model_saver` constructor creates an empty GGUF context with `gguf_init_empty()` and asserts `llama_arch_supports_save(model->arch)` (`src/llama-arch.cpp`). Saving is not implemented for every architecture.

**Metadata.** `add_kv_from_model()` writes, in order: `general.architecture` and `general.name`; vocabulary size, context length, embedding length and block count; per-layer FFN lengths; expert counts and flags; the tokenizer model, token list, types, scores, merges and special-token ids; then attention, RoPE and SSM parameters. Some keys are left as comments (`// add_kv(... ???)`) because the value is not stored in the model.

The template `add_kv(key, container, per_layer)` first checks whether all per-layer values are equal. If they are, it writes one scalar. Otherwise it writes an array, with the gguf element type chosen from the C++ value type.

**Tensors.** `add_tensors_from_model()` adds the model-level tensors in a fixed order: `tok_embd`, `output_norm`, `output`, and many optional ones. It then walks every `llama_layer` as an array of `ggml_tensor *` and adds each tensor once. A `std::unordered_set<const ggml_tensor *>` prevents double adds, because looped architectures alias one physical tensor in several cache slots. Weight scales from `model->w_scales.scale` and `model->w_scales.input_scale` are added last, sorted by name.

`add_tensor()` skips null pointers. For a repeated name it asserts that the name is one of the RoPE frequency tables (`rope_freqs.weight`, `rope_factors_long.weight`, `rope_factors_short.weight`) and skips it. Any other duplicate aborts. Otherwise `gguf_add_tensor()` records the tensor's name, shape and type.

**Writing.** `save()` calls `gguf_write_to_file(gguf_ctx, path_model, false)`. The `false` means "not metadata only": the file gets the header, key-values, tensor info and tensor data. The result is a fresh, dense GGUF that holds only what the model object knows. Metadata never stored in the object is lost.

### 3.18 `llama-io`: the byte-stream interface

`llama_io_write_i` and `llama_io_read_i` (`src/llama-io.h`) are abstract byte streams: `write`/`read` for raw bytes, `write_tensor`/`read_tensor` for tensor slices, `layout_only()` when the stream only counts bytes, and `n_bytes()` for the count so far.

`discard()` drops tensor data that was read but not applied, for example after a failed restore. `src/llama-io.cpp` adds `write_string` and `read_string`: a `uint32_t` length, then the bytes.

The concrete implementations live in `src/llama-context.cpp`: `llama_io_write_host`, `llama_io_read_host`, `llama_io_write_file`, `llama_io_read_file`, `llama_io_write_device`, `llama_io_read_device`, `llama_io_write_layout` and `llama_io_write_dummy`. The KV cache uses them to save and restore state to a file or to device memory.

## Key data structures

### `llama_model_loader` (`src/llama-model-loader.h:30`)

| Field | Type | Meaning |
| --- | --- | --- |
| `n_kv`, `n_tensors` | `int` | Count in the metadata, and number of weights in `weights_map`. |
| `n_created` | `int` | Tensors really created by the architecture. |
| `n_elements`, `n_bytes` | `uint64_t`, `size_t` | Total parameters and total weight bytes. |
| `use_mmap`, `use_direct_io` | `bool` | Resolved from `llama_load_mode`. |
| `check_tensors`, `no_alloc`, `load_mtp` | `bool` | Load options. |
| `lazy` | `lazy_read` | Mode, recorded ranges per file and tensor names for on-demand reads. |
| `files` | `llama_files` | One `llama_file` per shard. |
| `ftype`, `fver` | enums | File type and GGUF version. |
| `mappings` | `llama_mmaps` | One memory map per shard, when mapping is used. |
| `weights_map` | `std::map<std::string, llama_tensor_weight, weight_name_comparer>` | The unified tensor table. |
| `kv_overrides` | `std::unordered_map<std::string, llama_model_kv_override>` | User metadata overrides. |
| `tensor_buft_overrides` | pointer | User buffer-type patterns. |
| `metadata_ptr`, `metadata` | `gguf_context_ptr`, raw | Owned GGUF metadata. `metadata` may point outside. |
| `set_tensor_data`, `set_tensor_data_ud` | function, void pointer | Callback for the virtual mode. |
| `contexts` | `std::vector<ggml_context_ptr>` | Metadata contexts of all shards. |
| `arch_name`, `llm_kv` | string, `LLM_KV` | Architecture name and key builder. |
| `size_done`, `size_data` | `size_t` | Progress numerator and denominator. |
| `mmaps_used` | `std::vector<std::pair<size_t,size_t>>` | Used [first, last) per mapping, for unmapping the rest. |
| `ctx_map` | `std::map<ctx_key, ggml_context_ptr, ctx_key_comparator>` | One context per buffer type, plus lazy flag. |
| `matmul_weight_bufts` | `std::unordered_map<std::string, buft>` | Where each matmul weight was placed, so its scale follows. |
| `n_tensors_moved`, `first_tensor_moved_*` | various | Debug info about buffer-type fallbacks. |

### `llama_model_loader::llama_tensor_weight`

| Field | Meaning |
| --- | --- |
| `idx` | Index of the shard in `files`. |
| `offs` | Absolute byte offset of the tensor data in that shard. |
| `tensor` | Metadata tensor from the GGUF context. |

### `TENSOR_*` flags

| Flag | Effect |
| --- | --- |
| `TENSOR_NOT_REQUIRED` | Missing tensor is not an error. |
| `TENSOR_DUPLICATED` | Share an existing tensor with the same name in the same context, or load a second copy of the bytes. |
| `TENSOR_SKIP` | Do not create the tensor even if the file has it. |
| `TENSOR_SKIP_IF_VIRTUAL` | Return null in virtual mode (no files). |
| `TENSOR_ALLOW_RESHAPE` | Check only the element count, not the exact shape. |
| `TENSOR_READ_LAZY` | Allow on-demand reads, requires mmap. |
| `TENSOR_NO_SCALE` | The weight has no dequantization scale. A type that needs one is an error. |

### `llama_file`, `llama_mmap`, `llama_mlock`

| Class | Platform state | API |
| --- | --- | --- |
| `llama_file` | POSIX: `fd`, `FILE * fp`, `size`, `alignment`. Windows: two handles, buffered and direct. | `tell`, `size`, `seek`, `read_raw`, `read_raw_unsafe`, `read_aligned_chunk`, `read_u32`, `write_raw`, `write_u32`, `read_alignment`, `has_direct_io`. |
| `llama_mmap` | POSIX: `addr`, `size`, `mapped_fragments`. Windows: `hMapping`, `addr`, `size`. | `addr`, `size`, `unmap_fragment(first, last)`, static `SUPPORTED`. |
| `llama_mlock` | `addr`, locked `size`, `failed_already`. | `init(ptr)`, `grow_to(target)`, static `SUPPORTED`. |

### `llama_model::impl` (`src/llama-model.cpp:1476`)

| Field | Meaning |
| --- | --- |
| `n_elements`, `n_bytes` | Totals for `llama_model_n_params()` and `size()`. |
| `desc_str`, `ftype` | Human-readable description and file type. |
| `mappings`, `mapping_paths` | Memory maps kept for the model's lifetime. |
| `mlock_bufs`, `mlock_mmaps` | Locked buffer and mapping objects. |
| `ctxs_bufs` | Pairs of tensor context and the backend buffers allocated for it. Owns both. |
| `lazy_size` | Bytes read on demand. |
| `cpu_buft_list`, `gpu_buft_list` | Buffer-type lists per device. |
| `dev_input`, `dev_output`, `dev_layer` | Device plus buffer list per layer slot. |

### `lazy_read` (`src/llama-model-loader.h:88`)

| Member | Meaning |
| --- | --- |
| `mode` | `LLAMA_LAZY_MODE_OFF`, `AUTO` or `ON`. |
| `ranges` | Per file index, the byte ranges of lazy tensors. |
| `tensors` | Names of the lazy tensors. |

`add()` decides. In `AUTO`, tensors of 4 GiB or less are not lazy, because the overhead is not worth it. It also refuses when mmap is not supported.

## Pseudocode

The three core mechanisms, simplified.

### Loading one tensor (from `create_tensor`)

```cpp
// simplified
ggml_tensor * create_tensor(hparams, buft_cpu, buft_in, buft_out, buft_layer, tn, ne, flags) {
    const ggml_tensor * meta = get_tensor_meta(tn.str());
    if (!meta) {
        if (flags & TENSOR_NOT_REQUIRED) return nullptr;
        throw "missing tensor";
    }
    if (flags & TENSOR_READ_LAZY) {
        is_lazy = lazy.add(tn.str(), meta, no_alloc ? nullptr : &require_weight(tn.str()));
    }
    ggml_tensor t_meta = *meta;                    // shape/type from the file
    if (flags & TENSOR_ALLOW_RESHAPE) reshape(t_meta, ne);
    ggml_backend_buffer_type_t buft = choose_buft(t_meta, tn, hparams, flags);
    ggml_context * ctx = ctx_for_buft(buft);
    if (flags & TENSOR_DUPLICATED) {
        if (ggml_tensor * t = ggml_get_tensor(ctx, tn.str())) return t;   // share it
    }
    ggml_tensor * t = ggml_dup_tensor(ctx, &t_meta);
    ggml_set_name(t, t_meta.name);
    if (flags & TENSOR_DUPLICATED) size_data += ggml_nbytes(&t_meta); else n_created++;
    return t;
}
```

### Choosing a buffer type

```cpp
// simplified
ggml_backend_buffer_type_t choose_buft(meta, tn, hparams, flags) {
    op = llm_tensor_info_for(tn.tensor).op;
    if (op == GGML_OP_NONE || (flags & TENSOR_SKIP)) { size_data -= ggml_nbytes(meta); return nullptr; }
    scale = fetch_scale_meta(tn);
    if (is_matmul_weight && needs_scale(meta->type) && !scale) throw "requires a weight scale";
    if (is_lazy) return lazy_read::buft();                       // CPU
    const buft_list_t * list = list_for_layer(info.layer);       // in, out or repeating
    if (tensor_buft_overrides) for (pattern : overrides) if (regex_search(tn.str(), pattern)) return pattern.buft;
    buft = select_weight_buft(hparams, meta, scale, op, list);   // first supported
    if (!buft) throw "no compatible buffer type";
    if (use_mmap && buft is a host type of a device) buft = cpu_buft;
    return buft;
}
```

### Load loop, mmap branch

```cpp
// simplified
for (ggml_tensor * cur : tensors) {
    const auto * w = get_weight(cur->name);
    if (!w) continue;
    if (progress_callback && !progress_callback(float(size_done) / size_data, ud)) return false;

    const size_t n = ggml_nbytes(cur);
    if (use_mmap || lazy.has(cur)) {
        uint8_t * data = (uint8_t *) mappings[w->idx]->addr() + w->offs;
        ggml_backend_buffer_t buf = buffer_containing(bufs, data, n);
        if (check_tensors) queue_validation(cur, data, n);
        if (buf && cur->data == nullptr) {
            ggml_backend_tensor_alloc(buf, cur, data);
            if (lmlocks && !lazy.has(cur)) lmlocks[w->idx]->grow_to(w->offs + n);
            mmaps_used[w->idx] = expand(mmaps_used[w->idx], w->offs, w->offs + n);
        } else {
            ggml_backend_tensor_set(cur, data, 0, n);
        }
    } else {
        // host buffer: seek + read; else: async upload or staging buffer + tensor_set
    }
    size_done += n;
}
if (size_done >= size_data) {
    for each mapping: unmap [0, used.first) and [used.second, size);
    if (progress_callback) return progress_callback(1.0f, ud);
}
return true;
```

## Knobs

| Knob | Where | Effect |
| --- | --- | --- |
| `-lm, --load-mode MODE` | `common/arg.cpp:2726` | `auto` (default), `none`, `mmap`, `mlock`, `mmap+mlock`, `dio`. Sets `llama_model_params::load_mode`. `auto` uses mmap unless a device does not support it. |
| `-lzm, --lazy-mode MODE` | `common/arg.cpp:2745` | `on`, `auto` (default, only tensors over 4 GiB), `off`. Needs mmap. |
| `--check-tensors` | `common/arg.cpp:2993` | Validate tensor data while loading. Slower, but catches corruption. |
| `-ot, --override-tensor PATTERN=BUFT` | `common/arg.cpp:2790` | Force a buffer type for tensors whose name matches a regex. |
| `--no-host` | `common/arg.cpp:2474` | Bypass the host buffer, so extra buffer types can be used. |
| `--repack` / `-nr, --no-repack` | `common/arg.cpp:2466` | Enable or disable extra CPU buffer types (weight repacking). |
| `-ngl, --n-gpu-layers` | `llama_model_params::n_gpu_layers` | How many layers go to a device. Negative means all. |
| `--split-mode`, `--tensor-split`, `--main-gpu` | `llama_model_params` | How layers or tensors are spread across devices. |
| `LLAMA_TRACE` | environment | Log every tensor with shard, shape and size while the loader runs. |
| `progress_callback` | `llama_model_params` | Called per tensor with a value in [0, 1]. Returning false cancels the load. |
| `no_alloc` | `llama_model_params`, used by `common/fit.cpp` | Load metadata and simulate allocations to measure memory. No tensor data is read. |
| `load_mtp` | `llama_model_params` | Load MTP layers. |

## How it connects

- **GGUF format (file-format section).** The loader consumes `gguf_context`. Keys, types and tensor info come from `ggml/src/gguf.cpp`. The loader adds the policy: required keys, overrides, per-layer arrays and split rules.
- **Architecture and graph.** `llm_kv`, `LLM_TN_IMPL` and `llm_tensor_info_for()` come from `llama-arch`. Every architecture class implements `load_arch_hparams`, `load_arch_tensors` and `build_arch_graph`. A wrong shape fails at load, not at inference.
- **Backends and devices.** Buffer types come from `ggml_backend_dev_buffer_type()`, `ggml_backend_dev_host_buffer_type()` and `ggml_backend_dev_supports_op()`. The scheduler later relies on the `GGML_BACKEND_BUFFER_USAGE_WEIGHTS` mark.
- **Quantization.** The file type is guessed from tensor types. Weights and their scales must come in matching pairs. `llama-quant.cpp` reuses `load_data_range()` and `unmap_weight()` to read weights and release pages after quantizing.
- **KV cache state (context section).** `llama_io_write_i` and `llama_io_read_i` are shared by model-state and KV-cache-state saving.
- **Memory planning.** `no_alloc`, `memory_breakdown()` and `lazy_size()` let `common/fit.cpp` predict memory before a real load.

## Not confirmed

- The brief mentions `llama_mlock_fallback`. No function with that name exists at commit 6a72ead. The closest behaviour is `llama_mlock::impl::grow_to()` in `src/llama-mmap.cpp`, which sets `failed_already` after a failed `mlock()` and stops trying.
- The brief mentions `llama_model::load`. No such member exists at this commit. The sequence is the static `llama_model_load()` in `src/llama.cpp`, which calls the virtual `load_hparams`, `load_vocab` and `load_tensors` on `llama_model_base`.
- LoRA saving: `llama_model_saver` only saves full models, through `llama_model_save_to_file()`. No LoRA path was found in `src/llama-model-saver.cpp`.
- `gguf_init_from_file()` and `gguf_write_to_file()` live in `ggml/src/gguf.cpp`, outside this scope. Their internal steps are not described here.
- `ggml_validate_row_data()` is implemented in ggml, outside this scope. Only its two call sites are described.
- `buffer_from_host_ptr` behaviour depends on each backend (Metal, CUDA, ...). The loader side is described; the backend internals are not.
