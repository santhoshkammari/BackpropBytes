# 13. Model conversion and the gguf-py library

> Scope: `convert_hf_to_gguf.py`, `convert_hf_to_gguf_update.py`, `convert_lora_to_gguf.py`, `convert_llama_ggml_to_gguf.py`, `conversion/`, `gguf-py/gguf/`, `models/templates/`, `docs/models.md`. Source: llama.cpp commit 6a72ead.

## In one picture

llama.cpp does not load Hugging Face checkpoints. It loads one file format: GGUF. The conversion tools in this part are the bridge. They read a checkpoint (safetensors or `.bin` files), read its `config.json` and tokenizer files, and write a single GGUF file.

The work is split in two layers:

- `convert_hf_to_gguf.py` plus `conversion/` understand model families. Each family has a Python class that knows its tensor names, its tokenizer and its hyperparameters.
- `gguf-py/gguf/` understands the file format. It holds the GGUF writer, the tensor name table, the quantization code, the tokenizer metadata code and the general metadata code.

```mermaid
flowchart LR
  A["convert_hf_to_gguf.py main()"] --> B["ModelBase.load_hparams()"]
  B --> C["get_model_architecture()"]
  C --> D["get_model_class()"]
  D --> E["conversion registry"]
  E --> F["Model class e.g. LlamaModel"]
  F --> G["ModelBase.prepare_tensors()"]
  G --> H["TensorNameMap and modify_tensors()"]
  G --> I["gguf.quants.quantize()"]
  H --> J["GGUFWriter.add_tensor()"]
  I --> J
  F --> K["TextModel.set_vocab()"]
  K --> L["GGUFWriter tokenizer keys"]
  F --> M["set_gguf_parameters()"]
  M --> N["GGUFWriter hparam keys"]
  J --> O["output GGUF"]
  L --> O
  N --> O
```

## What this part does

The conversion part answers four questions for every model family:

1. Which tensors does the checkpoint have, and what are their GGUF names?
2. Which tensor values must change before writing (permute, reshape, split, merge, dequantize)?
3. Which tokenizer model and special tokens does the GGUF need?
4. Which hyperparameters must the runtime read to build the graph?

`convert_hf_to_gguf.py` is the command-line entry point. It parses arguments, loads the config, picks a model class, and calls `write()` or `write_vocab()`. `conversion/base.py` holds the shared contract, `ModelBase` and `TextModel`. `conversion/<family>.py` holds one class per family, and 142 files are present at this commit. `gguf-py/gguf/` is the format library that both the converters and other tools import.

Three smaller scripts complete the part. `convert_lora_to_gguf.py` converts a PEFT adapter. `convert_llama_ggml_to_gguf.py` converts old GGML files. `convert_hf_to_gguf_update.py` maintains the pre-tokenizer hash table that the BPE conversion needs.

## File map

| File | Size at commit 6a72ead | Role |
| --- | --- | --- |
| `convert_hf_to_gguf.py` | 15 KB, 345 lines | CLI for Hugging Face to GGUF. Defines `main()` and `parse_args()`. |
| `convert_hf_to_gguf_update.py` | 32 KB, 528 lines | Regenerates `get_vocab_base_pre()` in `conversion/base.py` from a list of tokenizer repos. |
| `convert_lora_to_gguf.py` | 23 KB, 550 lines | Converts a PEFT LoRA adapter to a GGUF adapter file. |
| `convert_llama_ggml_to_gguf.py` | 19 KB, 450 lines | Converts legacy GGML, GGMF and GGJT files to GGUF. |
| `conversion/base.py` | 3635 lines | `ModelBase`, `TextModel`, `MmprojModel`, `LazyTorchTensor`, `get_model_architecture()`. |
| `conversion/__init__.py` | 544 lines | Architecture name tables and `get_model_class()`. |
| `conversion/llama.py` | 441 lines | `LlamaModel`, `Llama4Model`, `ArceeModel`, `SmolLM3Model`. |
| `conversion/qwen.py` | 1245 lines | Qwen family classes. |
| `conversion/gemma.py` | 1131 lines | Gemma family classes. |
| `conversion/` other files | 137 files | One module per model family or feature. |
| `gguf-py/gguf/constants.py` | 328 KB | Enums and key-name templates: `MODEL_ARCH`, `MODEL_TENSOR`, `TENSOR_NAMES`, `MODEL_TENSORS`, `Keys`, `GGML_QUANT_SIZES`. |
| `gguf-py/gguf/tensor_mapping.py` | 177 KB, 3727 lines | `TensorNameMap`: HF name to GGUF name table for every architecture. |
| `gguf-py/gguf/quants.py` | 73 KB, 1545 lines | NumPy quantize and dequantize for ggml types. |
| `gguf-py/gguf/metadata.py` | 39 KB, 731 lines | `Metadata` dataclass: model card and config metadata. |
| `gguf-py/gguf/gguf_writer.py` | 87 KB, 1993 lines | `GGUFWriter`: header, KV data, tensor info, tensor data, splitting. |
| `gguf-py/gguf/vocab.py` | 45 KB, 980 lines | `SpecialVocab`, `BpeVocab`, `SentencePieceVocab`, `LlamaHfVocab`, `MistralVocab`. |
| `gguf-py/gguf/gguf_reader.py` | 17 KB | `GGUFReader` for reading GGUF back. |
| `gguf-py/gguf/utility.py` | 14 KB | Safetensors helpers and filename helpers. |
| `gguf-py/gguf/lazy.py` | 12 KB | `LazyBase`, `LazyNumpyTensor`, `LazyChunkedTensor`. |
| `models/templates/` | 87 `.jinja` files | Chat templates that have no tokenizer config, used by Mistral and others. |
| `docs/models.md` | 46 lines | User documentation for obtaining, converting and sharding models. |

## How it works, step by step

### 1. Entry point and argument handling

`main()` in `convert_hf_to_gguf.py` starts in a `torch.inference_mode()` block. It maps `--outtype` to a `gguf.LlamaFileType` (`ftype_map`). It sets `model_type` to `ModelType.MMPROJ` when `--mmproj` is given, else `ModelType.TEXT`. Then it loads the config with `ModelBase.load_hparams()`.

`load_hparams()` (in `conversion/base.py`) has a fixed order:

1. For Mistral format, read `params.json` and return it.
2. Try a registered "hparams loader" for checkpoints without a `config.json`. `register_hparams_loader()` stores matcher and loader pairs in `ModelBase._hparams_loaders`.
3. Otherwise call `transformers.AutoConfig.from_pretrained(dir_model, trust_remote_code=False).to_dict()`. If that fails, read `config.json` directly.
4. Rename nested text configs: `llm_config`, `lm_config`, `thinker_config`, `language_config` and `lfm` all become `text_config`.

### 2. How the converter class is chosen

This is question 1 of the brief. Two functions do it.

`get_model_architecture(hparams, model_type)` at the end of `conversion/base.py` returns an architecture string:

- `hparams["architectures"][0]` if the list exists and is non-empty.
- Else, for Mamba-style configs, `hparams["ssm_cfg"]["layer"] + "ForCausalLM"`.
- Then, for `ModelType.TEXT`, a nested `text_config["architectures"][0]` overrides the top-level value. For `ModelType.MMPROJ`, `vision_config["architectures"][0]` is used.
- If still empty, fall back to `hparams["model_type"]`.
- If nothing is found, raise `ValueError("Failed to detect model architecture")`.

A special case list at the top keeps the top-level architecture for some multimodal models, such as `StepVLForConditionalGeneration` and `KimiK3ForConditionalGeneration`.

`get_model_class(name, mmproj)` in `conversion/__init__.py` turns that string into a Python class:

- Choose `MMPROJ_MODEL_MAP` or `TEXT_MODEL_MAP`.
- Look up the module name, for example `"Qwen2ForCausalLM"` maps to `"qwen"`.
- `__import__(f"conversion.{module_name}")`. The import runs the `@ModelBase.register(...)` decorators in that module.
- Return `ModelBase._model_classes[model_type][name]`.

`ModelBase.register()` (base.py) fills that registry. It picks `ModelType.MMPROJ` when `modelcls.model_arch == gguf.MODEL_ARCH.MMPROJ`, else `ModelType.TEXT`. One HF architecture name can map to one class, and one class can register many names. `--print-supported-models` calls `print_registered_models()`, which prints both maps.

```mermaid
flowchart TD
  S["main()"] --> A["parse_args()"]
  A --> B{"print supported models?"}
  B -->|yes| C["print_registered_models()"]
  B -->|no| D["load_hparams()"]
  D --> E{"Mistral format?"}
  E -->|no| F["get_model_architecture()"]
  F --> G["get_model_class()"]
  E -->|yes| H["pick Mistral class from params.json"]
  G --> I["model_class constructor"]
  H --> I
  I --> J["index_tensors() and GGUFWriter"]
  J --> K{"vocab only?"}
  K -->|yes| L["write_vocab()"]
  K -->|no| M["write()"]
  M --> N["prepare_tensors()"]
  N --> O["prepare_metadata()"]
  O --> P["write header, KV and tensors"]
  P --> Q["close()"]
```

### 3. The `ModelBase` contract

This is question 2. `ModelBase` in `conversion/base.py` is an abstract class. Its constructor refuses direct use of `ModelBase`, `TextModel` and `MmprojModel`.

The important attributes are declared as class annotations:

| Attribute | Meaning |
| --- | --- |
| `dir_model` | Input directory. |
| `ftype` | Output type, a `gguf.LlamaFileType`. |
| `fname_out` | Output path, or a directory. |
| `hparams` | The parsed config dictionary. |
| `model_tensors` | `dict[str, Callable[[], Tensor]]`. Names map to loaders, not to loaded tensors. |
| `tensor_map` | `gguf.TensorNameMap` for the architecture and block count. |
| `gguf_writer` | The `GGUFWriter` instance. |
| `block_count` | Number of layers. |
| `model_arch` | `gguf.MODEL_ARCH` value, set by each subclass. |

The constructor does these steps:

- Store the arguments and set `endianess` from `--bigendian`.
- Load `hparams` if none were passed.
- Call `self.index_tensors()` to fill `model_tensors`.
- If `ftype` is `GUESSED`, look at the first tensor with 2 or more dimensions. Its dtype selects BF16 or F16. This uses the real tensor dtype, because `config.json` `torch_dtype` is often wrong.
- Create `GGUFWriter(path=None, arch=gguf.MODEL_ARCH_NAMES[self.model_arch], ...)` with the split and filter options.

`find_hparam(keys)` returns the first config key that exists from a list of aliases. For example, layer count is `n_layers`, `num_hidden_layers`, `n_layer` or `num_layers`.

`TextModel` adds the text-specific contract:

- `hf_arch` from `get_model_architecture()`.
- Merged `text_config` keys into the root `hparams`.
- `block_count` and `tensor_map`.
- `rope_parameters` from `rope_parameters` or `rope_scaling`.
- `__init_subclass__` raises `TypeError` if a subclass does not define `model_arch`.
- Default `set_vocab()` is `_set_vocab_gpt2()`.
- `prepare_metadata()` adds the tokenizer (via `set_vocab()`), builds the output filename with `gguf.naming_convention()`, and replaces `{ftype}` with the output type name.

`write()` is the main pipeline:

```python
def write(self):
    self.prepare_tensors()
    self.prepare_metadata(vocab_only=False)
    self.gguf_writer.write_header_to_file(path=self.fname_out)
    self.gguf_writer.write_kv_data_to_file()
    self.gguf_writer.write_tensors_to_file(progress=True)
    self.gguf_writer.close()
```

`write_vocab()` is different. In `TextModel` it writes only header and KV data, so the result is a metadata-only GGUF. It also refuses a writer that already has more than one tensor shard.

`set_gguf_parameters()` is abstract in `ModelBase` and must be implemented by a subclass.

### 4. Tensor indexing

`index_tensors()` finds the weight files. For a local model, `index_local_tensors(prefix)`:

- Lists `model*.safetensors` parts, or `pytorch_model*.bin` parts.
- If `model.safetensors.index.json` exists, reads its `weight_map` to get the part order and the expected tensor names.
- Opens each part with `gguf.utility.SafetensorsLocal` or `torch.load(..., mmap=True)`.
- Wraps each tensor in a loader. With lazy mode (the default) it is `LazyTorchTensor.from_local_tensor()`, which reads bytes only when the tensor is used.
- Passes each `(name, loader)` through `filter_tensors()`.
- Checks that the index and the parts contain the same names. A missing file raises `ValueError` with the missing files.

`filter_tensors()` is a class method. `ModelBase` renames `e_score_correction_bias` to `e_score_correction.bias` and strips a `language_model.` prefix. `TextModel` additionally drops multimodal tensors such as `vision.`, `audio.`, `mlp`, `patch_embed` and `projector.`. `MmprojModel` does the opposite: it drops `language_model.` tensors.

With `--remote`, the script uses `gguf.utility.SafetensorRemote.get_list_tensors_hf_model()` and never downloads the weights.

### 5. Tensor name mapping and modifiers

This is question 3. The name table is `TensorNameMap` in `gguf-py/gguf/tensor_mapping.py`.

`mappings_cfg` is a dict from `MODEL_TENSOR` to a tuple of HF names. Example: `MODEL_TENSOR.TOKEN_EMBD` accepts `model.embed_tokens`, `transformer.wte`, `tok_embeddings` and many more. `block_mappings_cfg` holds per-layer names with a `{bid}` placeholder, for example attention and feed-forward names.

`TensorNameMap.__init__(arch, n_blocks)` builds one flat dict `mapping: dict[str, tuple[MODEL_TENSOR, str]]`:

- For each entry, skip the tensor if the architecture does not use it (`tensor not in MODEL_TENSORS[arch]`).
- Add the canonical GGUF name mapped to itself.
- Add each HF alias mapped to the same canonical name.
- Repeat the block entries for `bid` in `range(n_blocks)` and format `{bid}`.

`get_type_and_name(key, try_suffixes)` does an exact lookup first. If that fails, it strips a suffix from `try_suffixes` (default `(".weight", ".bias")`) and retries. `get_name()` returns only the GGUF name. `get_tensor_name_map(arch, n_blocks)` is the factory used by the model classes.

The canonical names come from `TENSOR_NAMES` in `constants.py`, for example `"blk.{bid}.attn_q"` or `"token_embd.weight"`.

Mapping is only the first half. A family class can override `modify_tensors(data_torch, name, bid)` to change values and names. The default in `ModelBase` maps the name and returns one pair. Real families add modifiers:

- **Permute**: `LlamaModel.permute(weights, n_head, n_head_kv)` reshapes to `(n_head, 2, head_dim/2, ...)`, swaps the second and third axes and reshapes back. `LlamaModel.modify_tensors` applies it to `q_proj` and `k_proj` when `undo_permute` is true, because HF stores rotary dimensions interleaved and ggml stores them in two halves. The same permutation is applied to FP8 scales in `_transform_fp8_scale` and NVFP4 weights in `_repack_nvfp4`.
- **Split**: `Llama4Model.modify_tensors` splits a `gate_up_proj` tensor into `gate_proj` and `up_proj` halves. `Qwen2MoeModel.modify_tensors` splits `mlp.experts.gate_up_proj` on dim -2 and yields two mapped tensors.
- **Merge**: `LlamaModel.modify_tensors` collects Mixtral expert tensors per layer. When a layer has `n_experts * 3` tensors it stacks `w1`, `w2` and `w3` into 3D tensors and maps them as `layers.{bid}.feed_forward.experts.{wid}.weight`. `Qwen2MoeModel` does the same for `gate_proj`, `up_proj` and `down_proj`.
- **Reshape and transpose**: `Llama4Model` transposes `down_proj` and appends `.weight`. `Qwen3NextModel._split_qkvz` permutes, views and splits a fused QKVZ tensor.
- **Prefix and suffix fixes**: `Qwen2Model` adds a `model.` prefix when the HF architecture is `Qwen2Model`. `LlamaModel` does the same for `LlamaModel`. Suffixes `.bias` are kept through `match_model_tensor_name(..., suffix)`.

`prepare_tensors()` then does the final steps for each tensor:

- Skip `attention.masked_bias`, `attention.bias` and `rotary_emb.inv_freq`.
- Convert unsupported dtypes to float32, except preserved FP8.
- Compute `bid` from the first decimal part of the source name.
- Call `modify_tensors()`.
- Choose a quantization type. 1D tensors and `*_norm.weight` become F32. `tensor_force_quant()` can force F8_E4M3 or Q8_0. Otherwise the output file type decides.
- Quantize with `gguf.quants.quantize()`. A `QuantError` falls back to F16.
- Call `gguf_writer.add_tensor(new_name, data, raw_dtype=data_qtype)`.

Finally it checks that every buffered fused tensor was consumed, and that every F8_E4M3 or NVFP4 tensor has its `.scale` tensor.

```mermaid
sequenceDiagram
  participant PT as ModelBase.prepare_tensors
  participant MC as model modify_tensors
  participant TM as TensorNameMap
  participant Q as gguf.quants
  participant W as GGUFWriter
  PT->>PT: dequant_model and fusion preparation
  loop each source tensor
    PT->>MC: modify_tensors(data, name, bid)
    MC->>TM: map_tensor_name(name)
    TM-->>MC: canonical GGUF name
    MC-->>PT: list of name and tensor pairs
    PT->>Q: quantize(data, qtype)
    Q-->>PT: quantized bytes
    PT->>W: add_tensor(name, data)
  end
  PT->>W: tensors stored per shard
```

### 6. Dequantization of pre-quantized checkpoints

Many HF checkpoints are already quantized. `dequant_model()` in `ModelBase` reads `hparams["quantization_config"]` and rebuilds normal weights. Supported methods are `bitnet`, `fp8`, `mxfp8`, `bsgemm-moe`, `gptq`, `compressed-tensors` (float, int, naive and pack formats), `modelopt` and `modelopt_mixed`. Each branch pairs a weight with its scale tensor, replaces the weight loader with a dequantizing lambda and marks scale tensors for removal.

NVFP4 is handled separately. `prepare_tensors()` detects NVFP4 before dequantization and calls `_generate_nvfp4_tensors()`, which repacks blocks into the ggml NVFP4 layout and writes them directly. The comment in the code says this must run before `dequant_model()`.

### 7. Tokenizer conversion

This is question 4. Tokenizer work happens in `TextModel.prepare_metadata()` through `self.set_vocab()`. Each family picks a method. The main ones:

- **SentencePiece (SPM)**: `_set_vocab_sentencepiece()`. It reads `tokenizer.model` with `SentencePieceProcessor` in `_create_vocab_sentencepiece()`. It writes `tokenizer.ggml.model = "llama"` and `tokenizer.ggml.pre = "default"`, plus token list, scores and token types. Piece types map to `SentencePieceTokenTypes`: NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE. Then `added_tokens.json` and `tokenizer_config.json` `added_tokens_decoder` overwrite entries. Special tokens become CONTROL. Missing ids are padded with `[PADi]` and score -10000.
- **BPE / GPT-2 style**: `_set_vocab_gpt2()`. It calls `get_vocab_base()`, which loads the HF tokenizer, builds a reverse vocabulary, and assigns token types. Added tokens that are special, or look special (`does_token_look_special()`), become CONTROL. Other added tokens become USER_DEFINED. `tokenizer.ggml.model = "gpt2"`. `SpecialVocab(dir_model, load_merges=True)` adds merges and special ids.
- **Llama HF BPE**: `_set_vocab_llama_hf()` uses `gguf.LlamaHfVocab` for byte-fallback BPE with a Sequence decoder.
- **Qwen (original)**: `_set_vocab_qwen()` rebuilds merges from `mergeable_ranks` with a local BPE function.
- **Mistral**: `_set_vocab_mistral()` uses `gguf.MistralVocab` and `mistral-common`. SPM gives tokenizer model `llama`; tekken gives `gpt2` plus merges. It writes bos, eos, unk and pad ids, and picks a chat template from `models/templates/`.
- **Other**: `_set_vocab_whitespace()`, `_set_vocab_rwkv_world()`, `_set_vocab_glm()`, `_set_vocab_interns1()`, `_set_vocab_plamo()`, `_set_vocab_hybriddna()`.

The pre-tokenizer is identified by a hash. `get_vocab_base_pre(tokenizer)` encodes a fixed test string and hashes the token ids with sha256. A long if-chain maps the hash to a name such as `"llama-bpe"` or `"qwen2"`. That name is written as `tokenizer.ggml.pre`, and the C++ side uses it to pick the same pre-tokenizer. If the hash is unknown, conversion stops with `NotImplementedError`.

Special tokens are handled by `SpecialVocab` in `vocab.py`:

- It reads `tokenizer.json` added tokens and the post processor to see if BOS/EOS are added.
- It reads `tokenizer_config.json` for `bos_token`, `eos_token`, `unk_token`, `pad_token`, `sep_token` and `add_*_token` flags.
- It reads `config.json` for `*_token_id` values, including inside `text_config`.
- `add_to_gguf()` calls the matching `GGUFWriter.add_<type>_token_id()` for each id.

The chat template comes from `tokenizer_config.json`, `chat_template.json` or `chat_template.jinja`. If none exists, `models/templates/*.jinja` supplies community templates for Mistral models.

### 8. Metadata writing

This is question 5. `prepare_metadata()` runs after tensors are prepared:

1. `gguf_writer.get_total_parameter_count()` counts parameters from the stored tensor shapes.
2. `gguf.Metadata.load()` reads authorship data: README YAML frontmatter, `config.json`, `generation_config.json`, an optional `--metadata` override JSON, and `--model-name`.
3. `metadata.set_gguf_meta_model(gguf_writer)` writes general keys: `general.name`, `general.author`, license, URLs, tags, languages, sampler defaults.
4. `set_gguf_parameters()` writes architecture keys.
5. `gguf_writer.add_quantization_version(gguf.GGML_QUANT_VERSION)` writes `general.quantization_version`, currently 2.
6. `add_hadamard_metadata()` writes optional Hadamard transform keys.

The writer also writes `general.architecture` in its constructor (`add_architecture()`), and `general.type` via `set_type()` (`"model"`, `"adapter"` or `"mmproj"`).

`TextModel.set_gguf_parameters()` writes the common LLM keys. Each key template lives in `Keys` and gets `{arch}` replaced by the architecture name:

| Key family | Examples |
| --- | --- |
| Size | `{arch}.block_count`, `{arch}.context_length`, `{arch}.embedding_length`, `{arch}.feed_forward_length` |
| Attention | `{arch}.attention.head_count`, `{arch}.attention.head_count_kv`, `{arch}.attention.key_length`, `{arch}.attention.value_length`, `{arch}.attention.layer_norm_rms_epsilon` |
| RoPE | `{arch}.rope.freq_base`, `{arch}.rope.dimension_count`, `{arch}.rope.scaling.type`, `{arch}.rope.scaling.factor`, `{arch}.rope.scaling.original_context_length`, YaRN factors |
| MoE | `{arch}.expert_count`, `{arch}.expert_used_count`, `{arch}.expert_gating_func` |
| File | `general.file_type`, `{arch}.vocab_size` |

RoPE handling in `TextModel.__init__` and `set_gguf_parameters()` is worth a note. HF configs may have `rope_scaling`, `rope_parameters`, separate local and global theta, and a `partial_rotary_factor`. The code folds these into one `rope_parameters` dict. It then writes LINEAR, YARN or LONGROPE scaling keys. `llama3` scaling is not written as keys. Instead `LlamaModel.generate_extra_tensors()` computes a `rope_freqs.weight` tensor with the same formula as HF.

### 9. One family walk-through: Llama

This is question 6. `conversion/llama.py` is short and shows the whole pattern.

- `@ModelBase.register("LLaMAForCausalLM", "LlamaForCausalLM", "MistralForCausalLM", ...)` puts the class in the registry. `@ModelBase.example(...)` only documents example repos.
- `class LlamaModel(TextModel)` sets `model_arch = gguf.MODEL_ARCH.LLAMA` and `undo_permute = True`.
- The constructor calls `TextModel.__init__`, which finds `block_count` from `num_hidden_layers` and builds `tensor_map = gguf.get_tensor_name_map(MODEL_ARCH.LLAMA, block_count)`. It also stores the original HF architecture in `origin_hf_arch`.
- `set_vocab()` tries SPM first, then `_set_vocab_llama_hf()`, then `_set_vocab_gpt2()` for Llama 3. It adds CodeLlama prefix/suffix/middle tokens when `vocab_size == 32016`, and disables BOS for Granite's 49152 vocab.
- `modify_tensors()` finds `n_head` and `n_kv_head`, prefixes `model.` for bare `LlamaModel` configs, permutes Q and K, merges Mixtral experts, then calls the base mapper.
- `set_gguf_parameters()` calls the base version, adds `{arch}.vocab_size`, and writes `{arch}.rope.dimension_count` from `head_dim` or `hidden_size / num_attention_heads`.
- `generate_extra_tensors()` writes the Llama 3 RoPE frequency tensor when `rope_type` is `llama3`.
- `prepare_tensors()` runs the base method. For EAGLE-3 draft models it also writes the `d2t` token map as int64.

A Qwen2 config follows the same path through `Qwen2Model` in `conversion/qwen.py`, with `model_arch = MODEL_ARCH.QWEN2` and its own `set_vocab()` that prefers SPM and falls back to GPT-2 BPE.

### 10. Quantization inside the converter

`gguf-py/gguf/quants.py` converts NumPy arrays between float and ggml block formats.

- `GGML_QUANT_SIZES[qtype]` gives `(block_size, type_size)`.
- `quantize(data, qtype)` handles F32 and F16 directly, then looks up `_type_traits[qtype]`.
- Every `__Quant` subclass registers itself in `__init_subclass__` with `_type_traits[qtype] = cls`.
- A subclass implements `quantize_blocks()` and `dequantize_blocks()` over rows of blocks. `quantize_rows()` reshapes a tensor into blocks, calls the block function and reshapes the bytes back.
- `can_quantize()` requires the last dimension to be a multiple of the block size. If not, it raises `QuantError`.
- Lazy tensors are wrapped, so quantization can run at write time.

Not every type can be produced here. K-quants (Q2_K to Q6_K) and most IQ types implement only `dequantize_blocks()` in this file. `quants.py` can quantize to BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q1_0, Q2_0, TQ1_0, TQ2_0, MXFP4 and PTQ1_0, and can dequantize more. The `convert_hf_to_gguf.py` CLI exposes only F32, F16, BF16, Q8_0, TQ1_0 and TQ2_0 through `--outtype`. Heavy K-quantization is done by the C++ `llama-quantize` tool on an existing GGUF.

### 11. The GGUF writer

`GGUFWriter` in `gguf_writer.py` stores state in three lists of dicts: `tensors`, `kv_data` and `fout`, one entry per shard. `WriterState` tracks the phase: NO_FILE, EMPTY, HEADER, KV_DATA, TI_DATA, WEIGHTS.

The write sequence is:

1. `write_header_to_file()`: magic `GGUF` (`0x46554747`), version 3, tensor count, KV count. It also adds split keys (`split.no`, `split.count`, `split.tensors.count`) when there is more than one shard.
2. `write_kv_data_to_file()`: each key as a GGUF string, then its typed value.
3. `write_ti_data_to_file()`: for each tensor, name, dimension count, dimensions in reverse order, ggml type id, and byte offset.
4. `write_tensors_to_file()`: raw bytes with 32-byte alignment padding.

Splitting is decided when tensors are added. `add_tensor_info()` starts a new shard when `split_max_tensors` or `split_max_size` is exceeded. Shard names use `SHARD_NAME_FORMAT = "{:s}-{:05d}-of-{:05d}.gguf"`. `--dry-run` prints the plan and exits. `--use-temp-file` spools tensor data to a temporary file to save RAM.

`add_tensor()` also byteswaps data when the target endianness differs from the host, and applies the optional `tensor_filter` used by the PLE options.

### 12. LoRA conversion

This is question 7. `convert_lora_to_gguf.py` reuses the same model classes.

- It loads `adapter_model.safetensors` or `.bin` and `adapter_config.json`.
- It loads the base model config from `--base`, `--base-model-id`, or `base_model_name_or_path` in the adapter config.
- `get_model_architecture()` and `get_model_class()` pick the base class, and the script defines `class LoraModel(model_class)`.
- `LoraTorchTensor` holds a pair `(A, B)` and implements `shape`, `reshape`, `permute`, `split`, `__getitem__` and `__torch_function__`. The base family's `modify_tensors()` can therefore treat a LoRA pair like one weight tensor.
- `get_base_tensor_name()` strips `base_model.model.` and turns `.lora_A.weight` or `.lora_embedding_A` into `.weight`.
- `get_tensors()` pairs A and B tensors by base name into `PartialLoraTensor`.
- `modify_tensors()` calls the base implementation, then writes each result as `<gguf_name>.lora_a` and `<gguf_name>.lora_b`. It transposes `token_embd.lora_a` because the embedding lookup is transposed.
- `set_type()` writes `general.type = adapter` and `adapter.type = lora`. `set_gguf_parameters()` writes `adapter.lora.alpha` and optional aLoRA invocation tokens.

### 13. The old GGML converter

`convert_llama_ggml_to_gguf.py` exists because old Llama checkpoints shipped as GGML, GGMF or GGJT files, not GGUF. It parses the old binary layout with `struct`:

- `GGMLModel.validate_header()` checks magic: `lmgg` is GGML v1, `fmgg` is GGMF, `tjgg` is GGJT v1 to v3.
- `Hyperparameters.load()` reads seven uint32 values: `n_vocab`, `n_embd`, `n_mult`, `n_head`, `n_layer`, `n_rot` and `ftype`.
- `Vocab.load()` reads each token as a uint32 length, text bytes, and (for GGML v2 and later) a float score.
- `Tensor.load()` reads dimension count, name length, dtype, dims, name, 32-byte padding, then records the byte range.
- `validate_conversion()` rejects old quant types whose format changed in GGJT v2 or v3.

`GGMLToGGUF.save()` writes a GGUF with `MODEL_ARCH.LLAMA` and the LLAMA tensor map. It computes `n_kv_head` from `--gqa`, writes context length, embedding length, block count, feed-forward length, head counts, RMS epsilon and a tokenizer of type `llama`. If `--model-metadata-dir` is given, it loads the HF config and tokenizer instead, using `examples.convert_legacy_llama`.

### 14. Maintaining the pre-tokenizer table

`convert_hf_to_gguf_update.py` is a contributor tool, not a user tool. Its `models` list names test repositories. It downloads `config.json`, `tokenizer.json`, `tokenizer_config.json` and the tokenizer model, encodes a fixed multilingual test string and hashes the result. Then it regenerates the `get_vocab_base_pre()` body between the markers `# Marker: Start get_vocab_base_pre` and `# Marker: End get_vocab_base_pre` in `conversion/base.py`. It also writes `models/ggml-vocab-<name>.gguf.inp` and `.out` test files for each tokenizer. Pre-computed hashes cover models that are broken upstream.

### 15. What the gguf-py library exposes

`gguf-py/gguf/__init__.py` re-exports everything from `constants`, `lazy`, `gguf_reader`, `gguf_writer`, `quants`, `tensor_mapping`, `vocab`, `utility` and `metadata`. Any converter can therefore write `import gguf` and reach `gguf.MODEL_ARCH`, `gguf.TensorNameMap`, `gguf.quants`, `gguf.GGUFWriter`, `gguf.Metadata` and `gguf.SpecialVocab` through one name.

## Key data structures

| Structure | File | Fields and meaning |
| --- | --- | --- |
| `ModelBase` | `conversion/base.py` | `dir_model`, `ftype`, `fname_out`, `hparams`, `model_tensors`, `tensor_map`, `gguf_writer`, `block_count`, `model_arch`. |
| `TextModel` | `conversion/base.py` | Adds `hf_arch`, `rope_parameters`. Holds `set_vocab()` and the common `set_gguf_parameters()`. |
| `MmprojModel` | `conversion/base.py` | Vision or audio projector. `model_arch = MODEL_ARCH.MMPROJ`, `hparams_vision`, `hparams_audio`, `preprocessor_config`. |
| `TensorNameMap` | `gguf-py/gguf/tensor_mapping.py` | `mapping: dict[str, tuple[MODEL_TENSOR, str]]`, `mappings_cfg`, `block_mappings_cfg`, `arch_block_mappings_cfg`. |
| `GGUFWriter` | `gguf-py/gguf/gguf_writer.py` | `fout`, `path`, `tensors`, `kv_data`, `state`, `arch`, `split_max_tensors`, `split_max_size`, `tensor_filter`. |
| `TensorInfo` | `gguf-py/gguf/gguf_writer.py` | `shape`, `dtype`, `nbytes`, `tensor`. |
| `Metadata` | `gguf-py/gguf/metadata.py` | `name`, `author`, `version`, `organization`, `finetune`, `basename`, `license`, `tags`, `languages`, sampling defaults. |
| `SpecialVocab` | `gguf-py/gguf/vocab.py` | `merges`, `special_token_ids`, `add_special_token`, `chat_template`, normalizer flags. |
| `__Quant` | `gguf-py/gguf/quants.py` | `qtype`, `block_size`, `type_size`, `grid`, plus `quantize_blocks()` and `dequantize_blocks()`. |
| `LazyTorchTensor` | `conversion/base.py` | Torch wrapper over `LazyBase` that defers safetensors reads. |
| `LoraTorchTensor` | `convert_lora_to_gguf.py` | `_lora_A`, `_lora_B`, `_rank`. Behaves like a weight for the base modifiers. |

## Pseudocode

Simplified `ModelBase.prepare_tensors()`:

```python
def prepare_tensors(self):
    for name, load in self.model_tensors.items():
        if is_fp8(load()) and not has_scale(name):
            raise ValueError("source weight scale is missing")
    detect_nvfp4()             # repack and write NVFP4 first
    self._prepare_fp8_e4m3_tensors()
    self.dequant_model()       # rebuild normal weights from quantized ones
    self.prepare_gate_up_fusion()
    self.prepare_qkv_fusion()

    for name, data in chain(self.generate_extra_tensors(), self.get_tensors()):
        if name.endswith((".attention.masked_bias", ".attention.bias", ".rotary_emb.inv_freq")):
            continue
        if data.dtype not in (torch.float16, torch.float32) and not preserved_fp8(name):
            data = data.to(torch.float32)
        bid = first_decimal_part(name)
        for new_name, data in self.modify_tensors(data, name, bid):   # family hook
            n_dims = len(data.shape)
            qtype = self.tensor_force_quant(name, new_name, bid, n_dims)
            if n_dims <= 1 or new_name.endswith("_norm.weight"):
                qtype = F32
            elif qtype is False:
                qtype = default_for_ftype(self.ftype)
            try:
                data = gguf.quants.quantize(data.numpy(), qtype)
            except gguf.QuantError:
                data = gguf.quants.quantize(data.numpy(), F16)
            self.gguf_writer.add_tensor(new_name, data, raw_dtype=qtype)
```

Simplified `GGUFWriter` layout:

```python
def write_header_to_file(self):
    add_shard_kv_data()
    for fout, tensors, kv in zip(self.fout, self.tensors, self.kv_data):
        fout.write(pack("<I", GGUF_MAGIC))   # "GGUF"
        fout.write(pack("I", GGUF_VERSION))  # 3
        fout.write(pack("Q", len(tensors)))
        fout.write(pack("Q", len(kv)))

def write_ti_data_to_file(self):
    for fout, tensors in zip(self.fout, self.tensors):
        offset = 0
        for name, ti in tensors.items():
            write_string(name)
            write_uint32(len(ti.shape))
            for dim in reversed(ti.shape):    # GGUF stores dims in reverse
                write_uint64(dim)
            write_uint32(ti.dtype)
            write_uint64(offset)
            offset += pad(ti.nbytes, 32)
```

Simplified LoRA pairing:

```python
tensor_map = {}
for name, tensor in adapter.items():
    base_name = strip_lora_name(name)         # ".lora_A.weight" -> ".weight"
    if "lora_A" in name:
        tensor_map.setdefault(base_name, PartialLoraTensor()).A = tensor
    elif "lora_B" in name:
        tensor_map.setdefault(base_name, PartialLoraTensor()).B = tensor

for base_name, pair in tensor_map.items():
    yield base_name, LoraTorchTensor(pair.A, pair.B)   # acts like one weight
```

## Knobs

| Flag | Script | Effect |
| --- | --- | --- |
| `--outtype` | `convert_hf_to_gguf.py` | `f32`, `f16`, `bf16`, `q8_0`, `tq1_0`, `tq2_0` or `auto`. `auto` keeps FP8 when possible and otherwise picks a 16-bit type. |
| `--outfile` | `convert_hf_to_gguf.py` | Output path. `{ftype}` is replaced by the output type. |
| `--vocab-only` | `convert_hf_to_gguf.py` | Write tokenizer metadata only, no tensors. |
| `--bigendian` | `convert_hf_to_gguf.py` | Target a big-endian machine. Data is byteswapped. |
| `--use-temp-file` | `convert_hf_to_gguf.py` | Spool tensor data to a temp file to save RAM. Cannot be combined with splitting. |
| `--no-lazy` | `convert_hf_to_gguf.py` | Load all tensors eagerly. Uses more RAM. |
| `--split-max-tensors`, `--split-max-size` | `convert_hf_to_gguf.py` | Split the output into shards by tensor count or byte size. |
| `--dry-run` | `convert_hf_to_gguf.py` | Print the split plan and exit. |
| `--no-tensor-first-split` | `convert_hf_to_gguf.py` | Leave the first shard empty for metadata. |
| `--metadata` | `convert_hf_to_gguf.py` | JSON file that overrides authorship metadata. |
| `--model-name` | `convert_hf_to_gguf.py` | Override the model name. |
| `--remote` | `convert_hf_to_gguf.py` | Read safetensors over HTTP from a HF repo id. |
| `--mmproj`, `--mtp`, `--no-nextn`, `--dspark`, `--ple-only`, `--no-ple` | `convert_hf_to_gguf.py` | Export only one part: projector, MTP head, DSpark draft, or PLE table. |
| `--fp8-as-q8` | `convert_hf_to_gguf.py` | Store dequantized FP8 weights as Q8_0 instead of BF16/F16. |
| `--fuse-qkv`, `--fuse-gate-up-exps` | `convert_hf_to_gguf.py` | Fuse Q/K/V or gate/up expert tensors into one tensor. |
| `--mistral-format`, `--disable-mistral-community-chat-template` | `convert_hf_to_gguf.py` | Use `params.json` and `mistral-common`, or skip community chat templates. |
| `--base`, `--base-model-id` | `convert_lora_to_gguf.py` | Where to read the base model config. |
| `--gqa`, `--eps`, `--context-length` | `convert_llama_ggml_to_gguf.py` | Hyperparameters for old GGML files that do not carry them. |
| `--model-metadata-dir`, `--vocabtype` | `convert_llama_ggml_to_gguf.py` | Read HF metadata and vocab for the legacy file. |
| `--full`, `--check-missing` | `convert_hf_to_gguf_update.py` | Refresh all tokenizer hashes, or only report missing ones. |

## How it connects

- **Runtime loading**: the GGUF written here is what `llama_model_loader` reads in the C++ side. Every key written by `set_gguf_parameters()` has a matching reader in the model loader. A wrong key means a wrong tensor shape or a missing tensor at load time.
- **Tokenizer runtime**: `tokenizer.ggml.model`, `tokenizer.ggml.pre` and the token type arrays are consumed by the llama vocab code. `get_vocab_base_pre()` and the `models/templates` chat templates must match the runtime pre-tokenizer implementations.
- **Quantization tool**: `tools/quantize` (`llama-quantize`) takes a converter GGUF and produces K-quant and IQ-quant files. The converter's own `quants.py` only covers a subset.
- **LoRA**: `convert_lora_to_gguf.py` produces adapter GGUFs that `llama-adapter` loads. The tensor names must match the base model GGUF exactly, which is why the LoRA script reuses the base conversion classes.
- **Model families**: each new architecture needs a module in `conversion/`, a line in `TEXT_MODEL_MAP` or `MMPROJ_MODEL_MAP`, an enum value in `MODEL_ARCH`, tensor entries in `MODEL_TENSORS`/`TENSOR_NAMES`, name aliases in `tensor_mapping.py`, and a runtime graph.
- **docs/models.md**: points users to `-hf` downloads and to the `convert_*.py` scripts. It also documents PLE sharding with `--no-ple`, `--ple-only` and `llama-cli --shard`.

## Not confirmed

- I did not run any conversion at this commit. All behavior comes from reading the code.
- I did not read all 142 files in `conversion/`. The family walk-through covers `llama.py` and the shared `base.py`; `qwen.py` and `gemma.py` were read only at their entry points.
- The exact per-architecture tensor tables in `tensor_mapping.py` (3727 lines) were sampled, not read in full. The mechanism and the `TensorNameMap` implementation were read in full.
- I did not verify every quantization type implemented in `quants.py`. The class list and the registration mechanism were read; individual block math was only sampled.
- `convert_hf_to_gguf_update.py` needs network access and a HF token. Its output generation was read, not run.
