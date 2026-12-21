# 02. The GGUF file format

> Scope: `ggml/include/gguf.h`, `ggml/src/gguf.cpp`, `gguf-py/gguf/` (`constants.py`, `gguf.py`, `gguf_reader.py`, `gguf_writer.py`, `quants.py`, `metadata.py`, `vocab.py`, `tensor_mapping.py`), `gguf-py/scripts/`, `tools/gguf-split/`, `examples/gguf/`, `docs/gguf*` if present. Source: llama.cpp commit 6a72ead.

## In one picture

GGUF is one binary file that holds a whole model. It has metadata as key-value pairs (KV), a table that describes each tensor, and the raw tensor bytes. `ggml/include/gguf.h` declares the C API. `ggml/src/gguf.cpp` is the C++ implementation of the reader and the writer. `gguf-py/gguf/` is a second implementation in Python, used by the conversion and quantization scripts. `tools/gguf-split/gguf-split.cpp` cuts one GGUF file into several files and joins them again. `examples/gguf/gguf.cpp` is a small round-trip demo. llama.cpp itself reads GGUF in `src/llama-model-loader.cpp`.

```mermaid
flowchart TD
    A["gguf.h API"] --> B["gguf.cpp reader"]
    A --> C["gguf.cpp writer"]
    B --> D["gguf_context"]
    C --> D
    D --> E["llama-model-loader"]
    E --> F["llama_model hparams and weights"]
    G["gguf-py GGUFReader"] --> H["convert and quant scripts"]
    I["gguf-py GGUFWriter"] --> H
    J["gguf-split"] --> B
    J --> C
    K["examples/gguf"] --> A
```

## What this part does

The GGUF subsystem has five jobs.

1. Define one file layout that any tool can read and write. The comment block at the top of `gguf.h` (lines 1-33) is the normative description.
2. Parse a file safely. `gguf_init_from_reader` in `gguf.cpp` checks every count, type and offset before it trusts them.
3. Serialize a `gguf_context` back to bytes. `gguf_write_out` does this for two writer backends, a memory buffer and a `FILE *`.
4. Mirror the same format in Python so that conversion tools can build GGUF files. `GGUFWriter` and `GGUFReader` do this in `gguf-py/gguf/`.
5. Split and merge large files. `gguf-split` does this with the same C++ API.

The format is deliberately simple. It is a header, a list of KV records, a list of tensor info records, and a blob. There is no compression and no checksum. All numbers are little or big endian as the host wrote them, and there is no endianness flag in the file. Section 10 explains how readers detect a swapped file.

## File map

| Path | Size | Role |
| --- | --- | --- |
| `ggml/include/gguf.h` | 212 lines | Public C API and the layout comment. Magic, version, type enum, function declarations. |
| `ggml/src/gguf.cpp` | 1752 lines | Full C++ reader and writer. Internal structs `gguf_kv`, `gguf_tensor_info`, `gguf_context`, `gguf_reader`, `gguf_writer_base`, `gguf_writer_buf`, `gguf_writer_file`. |
| `gguf-py/gguf/constants.py` | 8209 lines | Numeric constants and string keys. `Keys` namespaces, `GGUFValueType`, `GGMLQuantizationType`, `LlamaFileType`, `MODEL_ARCH`, `MODEL_TENSOR`, `GGML_QUANT_SIZES`. |
| `gguf-py/gguf/gguf.py` | 15 lines | Compatibility shim. Re-imports the package when run as a script. |
| `gguf-py/gguf/gguf_reader.py` | 406 lines | `GGUFReader`, `ReaderField`, `ReaderTensor` on top of `np.memmap`. |
| `gguf-py/gguf/gguf_writer.py` | 1993 lines | `GGUFWriter` with the `WriterState` machine, sharding, endianness and all typed `add_*` helpers. |
| `gguf-py/gguf/quants.py` | 1545 lines | numpy quantize and dequantize per `GGMLQuantizationType`, plus `byteswap`, `BYTESWAP_FIELDS`, shape helpers. |
| `gguf-py/gguf/metadata.py` | 731 lines | `Metadata` class. Collects authorship and sampler metadata from model cards and configs, then writes it to the writer. |
| `gguf-py/gguf/vocab.py` | 980 lines | `SpecialVocab`, `SentencePieceVocab`, `BpeVocab`, `LlamaHfVocab`. Turns tokenizer files into GGUF token arrays. |
| `gguf-py/gguf/tensor_mapping.py` | 3727 lines | `TensorNameMap`. Maps HF tensor names to GGUF tensor names per architecture. |
| `gguf-py/gguf/utility.py` | 340 lines | Small helpers. `size_label`, `naming_convention`, and safe-tensor access classes. |
| `gguf-py/gguf/lazy.py` | 293 lines | `LazyNumpyTensor` and `LazyChunkedTensor`. Delay data loading until it is needed. |
| `gguf-py/gguf/scripts/` | 7 scripts | `gguf_dump.py`, `gguf_new_metadata.py`, `gguf_set_metadata.py`, `gguf_convert_endian.py`, `gguf_bpw.py`, `gguf_hash.py`, `gguf_editor_gui.py`. |
| `gguf-py/examples/` | 2 files | `reader.py` and `writer.py`. Minimal use of the package. |
| `tools/gguf-split/gguf-split.cpp` | 23504 bytes | `split_strategy` and `gguf_merge` on top of the C API. Plus `README.md` and `tests.sh`. |
| `examples/gguf/gguf.cpp` | 8761 bytes | Writes a file with every KV type, then reads it back and checks the tensor data. |
| `src/llama-model-loader.cpp` | consumer | Reads the metadata with `gguf_init_from_file` and `gguf_find_key`/`gguf_get_*`. |

Note: the brief lists `gguf-py/scripts/` and `docs/gguf*`. Neither exists at this commit. The scripts live in `gguf-py/gguf/scripts/` and there is no `docs/gguf*` file.

## How it works, step by step

### Step 1: the exact binary layout

The layout is described in `gguf.h` lines 1-33 and implemented on the read side in `gguf_init_from_reader` and on the write side in `gguf_write_out`.

| Order | Field | Encoding |
| --- | --- | --- |
| 1 | Magic | 4 bytes, `"GGUF"` (`GGUF_MAGIC`) |
| 2 | Version | `uint32_t`, currently 3 (`GGUF_VERSION`) |
| 3 | `n_tensors` | 64-bit integer, signed in C++, unsigned in Python |
| 4 | `n_kv` | 64-bit integer |
| 5 | KV records | `n_kv` times, see below |
| 6 | Tensor info records | `n_tensors` times, see below |
| 7 | Padding | Zero bytes up to the alignment, only if `n_tensors > 0` |
| 8 | Tensor data blob | Padded tensor bytes, concatenated |

One KV record is:

- the key as a string,
- the value type as `int32_t` (an `enum gguf_type`),
- if the type is `GGUF_TYPE_ARRAY`: the element type as `int32_t`, the element count as `uint64_t`, then the elements,
- otherwise: the value itself.

One tensor info record is:

- the tensor name as a string,
- the number of dimensions as `uint32_t`,
- one `int64_t` for each dimension,
- the tensor data type as `int32_t` (a `ggml_type` from `ggml.h`),
- the offset of the tensor data from the start of the blob, as `uint64_t`.

A string is a `uint64_t` length followed by that many bytes. There is no null terminator. Keys and tensor names must not contain null bytes. String values may contain null bytes (header comment, lines 26-27). All enums are stored as 32-bit integers. All bool values are stored as one byte, an `int8_t` with value 0 or 1 (header comment, lines 28-29).

The unit test `gguf-py/tests/test_gguf_reader_validation.py` shows the header bytes in one line: `b'GGUF' + struct.pack('<IQQ', 3, 1, 0)` is magic, version 3, one tensor and zero KV pairs.

Two details are worth remembering.

- The header counts are written in the order tensors first, then KV pairs. Both `gguf_init_from_reader` and `gguf_write_out` follow that order.
- The alignment is relative to the start of the GGUF data, not to the start of the file. The comment in `gguf_reader::start()` in `gguf.cpp` says this. That matters when a GGUF blob sits at a non-zero offset inside another file, which `gguf_init_from_file_ptr` supports.

### Step 2: the metadata value types

`enum gguf_type` in `gguf.h` (lines 54-69) has 13 real types. The same ids are in `GGUFValueType` in `constants.py` (line 7932).

| Id | Type | Bytes | Short name |
| --- | --- | --- | --- |
| 0 | `GGUF_TYPE_UINT8` | 1 | `u8` |
| 1 | `GGUF_TYPE_INT8` | 1 | `i8` |
| 2 | `GGUF_TYPE_UINT16` | 2 | `u16` |
| 3 | `GGUF_TYPE_INT16` | 2 | `i16` |
| 4 | `GGUF_TYPE_UINT32` | 4 | `u32` |
| 5 | `GGUF_TYPE_INT32` | 4 | `i32` |
| 6 | `GGUF_TYPE_FLOAT32` | 4 | `f32` |
| 7 | `GGUF_TYPE_BOOL` | 1 | `bool` |
| 8 | `GGUF_TYPE_STRING` | variable | `str` |
| 9 | `GGUF_TYPE_ARRAY` | variable | `arr` |
| 10 | `GGUF_TYPE_UINT64` | 8 | `u64` |
| 11 | `GGUF_TYPE_INT64` | 8 | `i64` |
| 12 | `GGUF_TYPE_FLOAT64` | 8 | `f64` |

`GGUF_TYPE_COUNT` marks the end of the enum. Two `static_assert(GGUF_TYPE_COUNT == 13)` lines in `gguf.cpp` guard the C++ tables `GGUF_TYPE_SIZE` and `GGUF_TYPE_NAME`. `gguf_type_size` returns 0 for strings and arrays because their size is not fixed. `gguf_type_name` returns the short name or null.

A value is held in memory in `struct gguf_kv`. Numeric values and numeric arrays go into `std::vector<int8_t> data` as raw bytes. Strings and string arrays go into `std::vector<std::string> data_string`. The member `is_array` says whether the record was an array, and `type` is the element type. `get_ne()` returns the element count. `get_val<T>(i)` reinterprets the byte vector as `T` and asserts that the requested type matches.

The reader has one important rule: a bool is read as `int8_t` and is true when it is not zero (`gguf_reader::read(bool &)`). So a writer from any language can store any non-zero byte for true.

### Step 3: reading a file

All parsing happens in one static function, `gguf_init_from_reader` (`gguf.cpp` line 442). Four public entry points wrap it with different sources.

| Entry point | Source | Notes |
| --- | --- | --- |
| `gguf_init_from_file` | path | Opens with `ggml_fopen(fname, "rb")`, then calls the file-pointer version. |
| `gguf_init_from_file_ptr` | `FILE *` | Starts at the current position, not at 0. |
| `gguf_init_from_buffer` | memory | Copies through a callback over `const void * data`. |
| `gguf_init_from_callback` | user callback | Takes `gguf_reader_callback_t`, `max_chunk_read` and `max_expected_size`. |

The common helper is `struct gguf_reader`. It holds a callback, a userdata pointer, a `max_chunk_read` limit, a `start_offset`, a mutable `data_offset` and `nbytes_remain`. Its `read_raw` method reads in chunks that are at most `max_chunk_read` bytes. Its `seek` moves within the remaining window. It refuses to go past `data_offset + nbytes_remain`.

`gguf_init_from_reader` then does these steps, and stops with a log message and a null return on the first error.

1. Read 4 bytes and compare them with `"GGUF"`.
2. Read `version`. Reject 0. Reject a version whose low 16 bits are zero, because that suggests swapped endianness. Reject 1 with "GGUFv1 is no longer supported". Reject anything above `GGUF_VERSION` (3).
3. Read `n_tensors`, then `n_kv`. Reject negative values and values too large for `size_t` indexing.
4. Loop over the KV records. Reject an empty key, a key with a null byte, and a duplicate key. A `std::unordered_set<std::string> seen_keys` detects duplicates. Reject an unknown value type.
5. After the KV loop, read `general.alignment`. If present, it must be `uint32_t`. Then `ctx->alignment` is that value or `GGUF_DEFAULT_ALIGNMENT` (32). Reject an alignment that is zero or not a power of two.
6. Loop over the tensor info records. Reject a name with a null byte, a name of 64 bytes or more (`GGML_MAX_NAME`), a duplicate name, more than 4 dimensions (`GGML_MAX_DIMS`), a negative dimension, a shape product that overflows `int64_t`, an unknown `ggml_type`, and a row size that is not a multiple of the type block size.
7. Compute `t.nb[]` from the type size and the shape.
8. Read the tensor data offset.

After the tensor loop the reader seeks to `start() + GGML_PAD(tell() - start(), alignment)`. This skipped padding becomes `ctx->offset`, the absolute position of the data blob. The reader then computes `ctx->size` as the sum of `GGML_PAD(ggml_nbytes(t), alignment)` for each tensor. It also requires each stored offset to equal the running total. So the offsets must be exactly contiguous with padding, in the order of the tensor info records. A file with a gap is rejected.

The last part is optional. If `params.ctx` is not null, the reader builds a `ggml_context`.

- With `params.no_alloc = true`, it allocates only tensor metadata, `n_tensors * ggml_tensor_overhead()` bytes, and creates empty `ggml_tensor` objects.
- With `params.no_alloc = false`, it also allocates one 1-D `GGML_TYPE_I8` tensor named `"GGUF tensor data binary blob"` with `ctx->size` bytes, reads the whole blob into it, and points each created tensor's `data` to `blob + offset`.

The example `examples/gguf/gguf.cpp` shows all three uses: read only tensor info (`ctx = NULL`), read with data, and write.

### Step 4: writing a file

Writing is built on `struct gguf_writer_base`. It has a `written_bytes` counter, a virtual `write` for one byte, one byte vector or a raw buffer, and a virtual `write_tensor_data`. There are two subclasses: `gguf_writer_buf` appends to `std::vector<int8_t>`, and `gguf_writer_file` writes with `fputc`/`fwrite` and throws `std::runtime_error` on a short write.

The template function `gguf_write_out` writes everything in this order:

1. the four magic bytes,
2. `ctx->version`,
3. `n_tensors`, then `n_kv`,
4. each KV record with `write(const struct gguf_kv &)`,
5. each tensor info record with `write_tensor_meta`,
6. padding up to `ctx->alignment`,
7. unless `only_meta` is set, each tensor's data with `write_tensor_data`.

`write(const gguf_kv &)` writes the key, then the type. For arrays it writes `GGUF_TYPE_ARRAY`, the element type and the element count. Then it writes the payload. Numeric types write the stored byte vector as one block. Bool writes one byte per element. Strings write a length-prefixed string per element.

`write_tensor_meta` always writes `n_dims = GGML_MAX_DIMS` (4) and all four dimensions. The comment explains why: `ggml_n_dims()` drops dimensions with size 0, and that would change the tensor shape on a round trip. The Python writer instead writes the real number of dimensions, and the C++ reader fills the missing dimensions with 1. Both are valid.

`write_tensor_data` checks `ggml_is_contiguous`, gets `ggml_nbytes`, copies from host memory if the buffer is a host buffer, otherwise calls `ggml_backend_tensor_get`. Then it pads with zero bytes.

`gguf.h` documents three ways to use the writer:

- `gguf_write_to_file(ctx, fname, false)` writes metadata and data in one pass.
- `gguf_write_to_file(ctx, fname, true)` writes metadata only. The caller appends tensor data afterwards.
- Write a placeholder first, then tensor data, then metadata at offset 0. `gguf_get_meta_size` and `gguf_get_meta_data` support this. `gguf-split` merge uses exactly this pattern.

### Step 5: the Python reader

`GGUFReader.__init__` in `gguf_reader.py` memory-maps the file with `np.memmap`. It then walks the same layout.

- It checks the magic with `self._get(offs, np.uint32, override_order = '<')[0] != GGUF_MAGIC`.
- It reads the version and sets `byte_order = 'S'` (swapped) when the low 16 bits are zero.
- It reads the two 64-bit counts into `GGUF.tensor_count` and `GGUF.kv_count` fields.
- `_build_fields` reads each KV record into a `ReaderField`.
- `_build_tensor_info` reads each tensor info record.
- It reads `general.alignment`, checks the type, checks power of two and that it is not larger than the file, then pads `offs` to the alignment.
- `self.data_offset = offs`.
- `_build_tensors` creates the `ReaderTensor` list.

A `ReaderField` is a `NamedTuple` with `offset`, `name`, `parts`, `data` and `types`. `parts` holds the raw numpy arrays of each piece, for example the length and bytes of a string. `data` holds indexes into `parts` for the real values. `contents()` turns them back into Python values: it decodes strings, expands arrays and returns scalars as plain lists. `_get_field_parts` is recursive so nested arrays work. Each array element is parsed by the same function.

A `ReaderTensor` holds `name`, `tensor_type`, `shape`, `n_elements`, `n_bytes`, `data_offset`, `data` and `field`. `_build_tensors` computes `n_bytes = n_elems * type_size // block_size` using `GGML_QUANT_SIZES`. For F16, F32, F64, I8, I16, I32 and I64 it views the data with the matching numpy type. For every quantized type it keeps the data as `uint8` and reshapes with `quant_shape_to_byte_shape`.

The reader rejects duplicate tensor names and tensor data that would run past the file size. The tests in `gguf-py/tests/test_gguf_reader_validation.py` cover the guards against a huge `n_dims`, a dimension product that wraps `uint64` and an offset near `2**64`.

### Step 6: the Python writer

`GGUFWriter` is a state machine over `WriterState`: `NO_FILE`, `EMPTY`, `HEADER`, `KV_DATA`, `TI_DATA`, `WEIGHTS`. Each method checks the state and moves it forward. The output is a list `self.fout` of open files, one per shard, and parallel lists `self.tensors` and `self.kv_data`.

| Method | What it writes |
| --- | --- |
| `write_header_to_file` | Magic, version, tensor count, KV count for every shard. Calls `add_shard_kv_data` first. |
| `write_kv_data_to_file` | Every KV record, with `_pack_val`. |
| `write_ti_data_to_file` | Every tensor info record: name, `n_dims`, dims from last to first, dtype, offset. Offsets accumulate with `ggml_pad(nbytes, alignment)`. |
| `write_tensors_to_file` | Calls `write_ti_data_to_file`, pads, then writes each tensor and its padding. |
| `flush`, `close` | Flush and close all shard files. |

The header is written by `_pack("<I", GGUF_MAGIC, skip_pack_prefix = True)`, `_pack("I", GGUF_VERSION)`, `_pack("Q", len(tensors))` and `_pack("Q", len(kv_data))`. `_pack` adds `<` or `>` from `self.endianess` unless the prefix is skipped. `GGUFEndian.LITTLE` is the default.

`add_key_value` stores a `GGUFValue` in `self.kv_data[0]`. If the key is already there, it logs a warning and overwrites it. `add_string` and `add_array` silently ignore empty values. `add_custom_alignment` rejects a non power of two and also stores `general.alignment`.

`add_tensor_info` records shape, dtype and byte size, and starts a new shard when `split_max_tensors` or `split_max_size` is reached. `add_tensor` optionally byteswaps the data when the tensor endianness differs from the file endianness, and can spill tensor data to a `tempfile.SpooledTemporaryFile` when `use_temp_file` is set.

The shard file names come from `SHARD_NAME_FORMAT = "{:s}-{:05d}-of-{:05d}.gguf"`, which is the same pattern as `llama_split_path` in `src/llama.cpp`. `add_shard_kv_data` writes `split.no` (`uint16`), `split.count` (`uint16`) and `split.tensors.count` (`int32`) into every shard. The model metadata stays in the first shard only.

### Step 7: the rest of the gguf-py package

- `constants.py` is the dictionary of the format. `Keys` is a nested namespace of string templates. Examples: `Keys.General.ARCHITECTURE = "general.architecture"`, `Keys.LLM.CONTEXT_LENGTH = "{arch}.context_length"`, `Keys.Split.LLM_KV_SPLIT_NO = "split.no"`. The file also holds `GGUF_MAGIC = 0x46554747`, `GGUF_VERSION = 3`, `GGUF_DEFAULT_ALIGNMENT = 32`, the enums `MODEL_ARCH`, `MODEL_TENSOR`, `GGMLQuantizationType`, `LlamaFileType`, `TokenType`, `GGUFEndian`, `GGUFValueType`, and the table `GGML_QUANT_SIZES` that maps each quant type to a block size and a type size.
- `metadata.py` has class `Metadata`, a bag of optional fields: author, license, tags, base models, datasets and sampler defaults. `Metadata.load` reads the model card (`README.md`), `config.json` and `generation_config.json`, applies heuristics in `apply_metadata_heuristic`, then lets an override file win. `set_gguf_meta_model` writes everything through the `add_*` methods of `GGUFWriter`.
- `vocab.py` turns tokenizer files into the token arrays GGUF needs. `SentencePieceVocab` reads `tokenizer.model` and yields `(bytes, score, TokenType)` for every token. `BpeVocab` reads `vocab.json` and `merges.txt`. `LlamaHfVocab` uses `transformers`. `SpecialVocab` finds special token ids, merges, chat template and normalizer flags, and `add_to_gguf` calls the matching writer methods (`add_bos_token_id`, `add_token_merges`, `add_chat_template`, and so on).
- `tensor_mapping.py` maps names between ecosystems. `TensorNameMap.mappings_cfg` lists HF names per `MODEL_TENSOR`, for example `"model.embed_tokens"` and `"tok_embeddings"` both map to `TOKEN_EMBD`. Block mappings are expanded for `bid in range(n_blocks)`. `get_tensor_name_map(arch, n_blocks)` returns the map used by converters.
- `quants.py` implements quantization in numpy. `quantize` and `dequantize` dispatch to one `__Quant` subclass per type, each registered with `__init_subclass__(qtype=...)`. `BYTESWAP_FIELDS` lists the multi-byte fields inside each quant block, for example `Q4_K: ((0, np.uint16), (2, np.uint16))` for `d` and `dmin`. `byteswap` uses it because raw quant bytes are `uint8` and a plain byteswap would not touch the block scales.
- `utility.py` holds `size_label`, `naming_convention`, and `SafetensorsLocal`/`SafetensorRemote` for streaming tensor data from disk or from Hugging Face.
- `gguf/scripts/` are the command line tools. `gguf_dump.py` prints fields and tensors from a `GGUFReader`. `gguf_convert_endian.py` byteswaps a file in place. `gguf_new_metadata.py` copies a file while adding, changing or removing KV pairs. `gguf_set_metadata.py` edits simple values. `gguf_editor_gui.py` is a Qt editor.
- `gguf-py/examples/writer.py` and `reader.py` are the smallest complete examples.

### Step 8: how llama.cpp uses the metadata at load time

The loader opens the first shard with `gguf_init_from_file(fname, params)` where `no_alloc` is true (`llama_model_loader` constructor in `src/llama-model-loader.cpp` line 581). It reads `general.architecture` into `arch_name`, converts it with `llm_arch_from_string`, and builds an `LLM_KV` helper.

`LLM_KV::operator()` in `src/llama-arch.cpp` (line 1446) takes a key enum, looks up its template in `LLM_KV_NAMES`, and formats the architecture name into `{arch}`. For example `LLM_KV_CONTEXT_LENGTH` becomes `llama.context_length`.

`llama_model_loader::get_key` then finds the key with `gguf_find_key` and converts the value with the `GGUFMeta::GKV` templates. `llama-model.cpp` calls it in `load_hparams`:

- `ml.get_key(LLM_KV_CONTEXT_LENGTH, hparams.n_ctx_train);` (line 1641)
- `ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd);` (line 1643)
- `ml.get_key(LLM_KV_BLOCK_COUNT, hparams.n_layer_all);` (line 1655)

The third argument `required = false` makes a key optional. `get_arr` and `get_arr_n` read array values such as the tokenizer token list. `get_key_or_arr` accepts a scalar or an array, for example `LLM_KV_EXPERT_USED_COUNT` at line 1661.

Split files are handled here too. The loader reads `split.count` (line 610). If it is more than 1, it requires `split.no == 0` in the main file, derives the other file names with `llama_get_list_splits`, and checks `split.no` in each shard. Section 03 covers the model parameters in detail.

### Step 9: splitting and merging with gguf-split

A single GGUF file for a large model can be many gigabytes. Some upload targets limit the size of one file, and some machines prefer smaller files. gguf-split cuts on tensor boundaries, because a tensor must stay whole.

The split path:

1. `gguf_split` opens the input and calls `gguf_init_from_file` with `no_alloc = true`. So only metadata is loaded.
2. `split_strategy` creates one output `gguf_context` per shard in advance, because the split count must be known before writing.
3. The first output gets all input KV pairs with `gguf_set_kv`. Every output gets `split.no` (0-based), `split.count` (placeholder 0) and `split.tensors.count`.
4. For each tensor, `should_split` decides whether to start a new shard. In `MODE_TENSOR` it splits every `n_split_tensors` tensors (default 128). In `MODE_SIZE` it splits when the padded running size would pass `n_bytes_split`.
5. `gguf_add_tensor` records each tensor in its shard. The offsets are recomputed by the context.
6. The final split count is written into every shard.
7. `write()` writes metadata with `gguf_get_meta_data`, then copies each tensor's raw bytes from `data_offset + tensor_offset` of the input and adds zero padding to 32 bytes.

The merge path is the reverse:

1. It reads all shards' metadata, checks `split.no` and `split.count` on each shard, and takes the KV pairs from shard 0. It sets `split.count` to 0 in the copy so that merging the merged file again is not triggered.
2. It collects every tensor into one output context and checks the total against `split.tensors.count`.
3. It writes a metadata placeholder, copies every tensor's bytes in order with padding, optionally deletes the shard files, then seeks to 0 and writes the real metadata.

The file name pattern is `"%s-%05d-of-%05d.gguf"`, produced by `llama_split_path` and parsed by `llama_split_prefix` in `src/llama.cpp`.

```mermaid
flowchart LR
    A["input.gguf"] --> B["gguf_init_from_file no_alloc"]
    B --> C["split_strategy"]
    C --> D["shard 0 metadata plus split keys"]
    C --> E["shard 1 split keys only"]
    C --> F["shard N split keys only"]
    D --> G["copy tensor bytes and pad"]
    E --> G
    F --> G
    G --> H["output-00001-of-0000N.gguf files"]
```

### Step 10: compatibility rules

| Topic | Rule | Where |
| --- | --- | --- |
| Endianness | There is no flag in the file. A reader detects a swapped file from the version field. A version of 3 read on a big endian host as little endian bytes gives `0x03000000`, whose low 16 bits are 0. | `gguf.cpp` lines 481-491; `GGUFReader.__init__`; `gguf_dump.py` `get_file_host_endian` |
| Endianness, tensor blocks | Quant block scale fields need a targeted byteswap. Raw quant data is `uint8`, so a plain byteswap misses them. | `quants.BYTESWAP_FIELDS`, `quants._byteswap_blocks`, `gguf_convert_endian.py` |
| Version | 3 is current. The C++ reader accepts 2 and 3. It rejects 0, 1, and anything above 3. The Python reader accepts `[2, 3]`. | `gguf_init_from_reader`; `READER_SUPPORTED_VERSIONS` |
| Alignment | Default 32. `general.alignment` must be `uint32` and a non-zero power of two. Python also rejects an alignment larger than the file. | `gguf.cpp` lines 608-622; `GGUFReader.__init__`; `add_custom_alignment` |
| Duplicate keys | The C++ reader rejects them. The Python reader raises `KeyError`. The Python writer warns and overwrites. | `seen_keys`; `_push_field`; `add_key_value` |
| Duplicate tensor names | Rejected by both readers. `gguf_add_tensor` aborts. | `seen_tensor_names`; `_build_tensors`; `gguf.cpp` line 1409 |
| Tensor offsets | Must be exactly contiguous with alignment padding, in order. | `gguf_init_from_reader` size loop |
| Truncated or hostile input | Counts, string lengths, dims and products are bounded before use. | `GGUF_MAX_STRING_LENGTH`, `GGUF_MAX_ARRAY_ELEMENTS`, overflow checks |

## Key data structures

| Struct or class | File | Main fields | Purpose |
| --- | --- | --- | --- |
| `gguf_context` | `gguf.cpp` | `version`, `kv`, `info`, `alignment`, `offset`, `size`, `data` | In-memory image of the file metadata and tensor table. `data` points at the blob when loaded. |
| `gguf_kv` | `gguf.cpp` | `key`, `is_array`, `type`, `data`, `data_string` | One metadata record. |
| `gguf_tensor_info` | `gguf.cpp` | `t` (`ggml_tensor`), `offset` | Tensor table entry. The `ggml_tensor` holds only name, shape, strides and type. |
| `gguf_reader` | `gguf.cpp` | `callback`, `userdata`, `max_chunk_read`, `start_offset`, `data_offset`, `nbytes_remain` | Bounds-checked streaming reader over any source. |
| `gguf_init_params` | `gguf.h` | `no_alloc`, `ctx` | Controls whether a `ggml_context` is created and whether data is read. |
| `gguf_writer_base` | `gguf.cpp` | `written_bytes` | Abstract writer. Subclasses `gguf_writer_buf` and `gguf_writer_file`. |
| `ReaderField` | `gguf_reader.py` | `offset`, `name`, `parts`, `data`, `types` | One decoded field. `contents()` gives the Python value. |
| `ReaderTensor` | `gguf_reader.py` | `name`, `tensor_type`, `shape`, `n_elements`, `n_bytes`, `data_offset`, `data`, `field` | One tensor as a numpy view. |
| `GGUFReader` | `gguf_reader.py` | `data`, `fields`, `tensors`, `alignment`, `data_offset`, `byte_order`, `endianess` | Read-only view of a file. |
| `GGUFWriter` | `gguf_writer.py` | `fout`, `path`, `tensors`, `kv_data`, `state`, `endianess`, `data_alignment` | Builds files shard by shard. |
| `TensorInfo` | `gguf_writer.py` | `shape`, `dtype`, `nbytes`, `tensor` | One tensor waiting to be written. |
| `GGUFValue` | `gguf_writer.py` | `value`, `type`, `sub_type` | One KV value. |

## Pseudocode

Reading one KV record. Simplified from `gguf_init_from_reader` in `gguf.cpp`.

```cpp
// simplified: one KV record
std::string key;
int32_t     type     = -1;
bool        is_array = false;
uint64_t    n        = 1;

if (!gr.read(key)) return fail();               // u64 length + bytes
if (key.empty())   return fail();                // empty key
if (key.find('\0') != npos) return fail();       // NUL in key
if (!seen_keys.insert(key).second) return fail();// duplicate key

if (!gr.read(type)) return fail();               // int32 gguf_type
if (type == GGUF_TYPE_ARRAY) {
    is_array = true;
    if (!gr.read(type)) return fail();           // element type
    if (!gr.read(n))    return fail();           // u64 element count
}

switch (type) {
    case GGUF_TYPE_UINT32: read_scalar_or_array<uint32_t>(...); break;
    case GGUF_TYPE_STRING: read_scalar_or_array<std::string>(...); break;
    // ... every other type
    default: return fail();                      // unknown type
}
```

Writing. Simplified from `gguf_write_out` and `gguf_writer_base::write`.

```cpp
// simplified: metadata and tensor info
gw.write('G'); gw.write('G'); gw.write('U'); gw.write('F');
gw.write(ctx->version);        // u32
gw.write(n_tensors);          // i64
gw.write(n_kv);               // i64

for (kv : ctx->kv) {
    gw.write(kv.key);                       // u64 length + bytes
    if (kv.is_array) {
        gw.write(GGUF_TYPE_ARRAY);          // i32
        gw.write(kv.type);                  // i32 element type
        gw.write(kv.get_ne());              // u64 count
    } else {
        gw.write(kv.type);                  // i32
    }
    for (element : kv) gw.write_raw(element); // 1, 2, 4 or 8 bytes, strings prefixed
}

for (info : ctx->info) {
    gw.write(info.t.name);
    gw.write(uint32_t(GGML_MAX_DIMS));       // always 4
    for (j = 0; j < GGML_MAX_DIMS; ++j) gw.write(info.t.ne[j]);
    gw.write(int32_t(info.t.type));
    gw.write(info.offset);
}

gw.pad(ctx->alignment);   // zero bytes until written_bytes % alignment == 0
```

Python writer header. Simplified from `GGUFWriter.write_header_to_file`.

```python
def write_header_to_file(self, path=None):
    self.open_output_file(path)          # state NO_FILE -> EMPTY, opens all shards
    self.add_shard_kv_data()              # split.no, split.count, split.tensors.count
    for fout, tensors, kv_data in zip(self.fout, self.tensors, self.kv_data):
        fout.write(self._pack("<I", GGUF_MAGIC, skip_pack_prefix=True))
        fout.write(self._pack("I", GGUF_VERSION))
        fout.write(self._pack("Q", len(tensors)))
        fout.write(self._pack("Q", len(kv_data)))
    self.state = WriterState.HEADER
```

## Knobs

| Knob | Default | Effect |
| --- | --- | --- |
| `GGUF_VERSION` | 3 | File version written by both writers. |
| `general.alignment` | 32 | Alignment of the data section and of each tensor. Must be a u32 power of two. Set with `gguf_set_val_u32` or `GGUFWriter.add_custom_alignment`. |
| `GGUF_MAX_STRING_LENGTH` | 1 GiB | Upper bound for one string. Defined in `gguf.cpp` and mirrored in `gguf_reader.py`. |
| `GGUF_MAX_ARRAY_ELEMENTS` | 1 GiB | Upper bound for one array. Same places. |
| `gguf_init_params.no_alloc` | caller | True keeps only tensor metadata. False reads the blob. |
| `gguf_init_params.ctx` | caller | Null means metadata only, with no `ggml_context`. |
| `max_chunk_read` | caller | Limits one callback read. 0 means no limit in the public API. |
| `GGUFEndian` in `GGUFWriter` | `LITTLE` | Byte order of the written file. |
| `use_temp_file` | false | Spills tensor data to a temporary file instead of RAM. |
| `split_max_tensors`, `split_max_size` | 0, 0 | Python writer sharding limits. 0 means no split. |
| `small_first_shard` | false | Reserves an extra small first shard in the Python writer. |
| `--split-max-tensors` | 128 | gguf-split tensor limit per file. |
| `--split-max-size` | none | gguf-split size limit per file, in `M` or `G`. |
| `--no-tensor-first-split` | false | First shard holds only metadata. |
| `--dry-run` | false | Print the plan and write nothing. |
| `--delete-splits` | false | Delete each shard after merging it. |

## How it connects

GGUF is the boundary between almost every other subsystem in this guide. The converter (`convert_hf_to_gguf.py`, outside this scope) builds files with `GGUFWriter`. Quantization (`src/llama-quant.cpp`) reads a GGUF, requantizes tensors and writes new GGUF shards using `llama_split_path`. llama.cpp loads a model by reading GGUF metadata and tensor weights in `src/llama-model-loader.cpp`. The tokenizer is rebuilt from GGUF token arrays. Tensor type ids in GGUF are the `ggml_type` enum from `ggml/include/ggml.h`, so the ggml type registry (section 01) defines what a tensor record means. The model parameters that come from metadata keys are described in section 03.

```mermaid
sequenceDiagram
    participant L as "llama_model_loader"
    participant G as "gguf_init_from_file"
    participant R as "gguf_init_from_reader"
    participant C as "gguf_reader callback"
    participant F as "GGUF file"
    L->>G: "open main shard"
    G->>R: "FILE pointer and remaining size"
    R->>C: "read magic, version, counts"
    C->>F: "fseek then fread"
    F-->>C: "bytes"
    R->>C: "read KV records and tensor info"
    R->>R: "validate keys, types, dims, offsets"
    R->>R: "align and set data offset and size"
    R-->>G: "gguf_context and optional ggml_context"
    G-->>L: "metadata handle"
    L->>L: "get_key general.architecture then LLM_KV"
    L->>L: "get_key context_length, embedding_length, block_count"
```

## Not confirmed

- `gguf-py/scripts/` does not exist at this commit. I used `gguf-py/gguf/scripts/` and `gguf-py/examples/` instead. No `docs/gguf*` file exists either.
- I did not read every line of the very large files (`constants.py`, `tensor_mapping.py`, `quants.py`, `gguf_writer.py`). I read their structure, entry points and the parts I describe. The per-type quant math in `quants.py` is only summarized.
- I did not check that every numeric id in `GGMLQuantizationType` (for example `PTQ1_0 = 143`) matches the `ggml_type` enum in `ggml.h`. I spot-checked `F32 = 0` and `F16 = 1`, and `GGML_TYPE_COUNT = 144` leaves room for id 143.
- The exact version 2 layout differences are not visible in this reader, because it reads 64-bit counts and lengths for every accepted version. Version 1 is rejected, which is consistent with 32-bit fields in v1, but I did not verify that from the v1 code.
- I did not run any code. Every claim comes from reading the source at commit 6a72ead.
