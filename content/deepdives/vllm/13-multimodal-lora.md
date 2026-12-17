# 13. Multimodal inputs and LoRA adapters

> Scope: `vllm/multimodal/` (registry, processing, inputs, parse, media loaders, hashing, processor cache, encoder budget, video and audio helpers), `vllm/v1/core/encoder_cache_manager.py`, `vllm/v1/worker/gpu/mm/`, `vllm/v1/worker/mm_encoder_model_runner.py`, `vllm/v1/worker/encoder_cudagraph*.py`, a VLM model (`llava.py`, `qwen2_vl.py`) with `SupportsMultiModal`, `vllm/assets/`; `vllm/lora/` (request, managers, PEFT helper, weights, layers, punica wrapper, Triton ops, resolver), `vllm/v1/worker/lora_model_runner_mixin.py`, `vllm/v1/worker/gpu/lora_utils.py`, `vllm/config/lora.py`, `vllm/config/multimodal.py`. Docs checked: `docs/design/mm_processing.md`, `docs/design/lora_resolver_plugins.md`. Source: vLLM commit ee7be14.

This section covers two features that change the model input and the model weights per request.

- **Multimodal (MM)** input means data that is not text: images, audio, video. A vision-language model (VLM) turns this data into vectors and puts them into the text stream.
- **LoRA** (Low-Rank Adaptation) is a small add-on to the model weights. One base model can serve many LoRA adapters at the same time. Each request can pick a different adapter.

The two features meet in one place: "tower/connector LoRA", where a LoRA also changes the vision encoder.

## In one picture

```mermaid
flowchart TD
    A["Chat message with image_url"] --> B["MediaConnector.fetch_image()"]
    B --> C["Chat template adds placeholder text"]
    C --> D["Tokenizer gives token ids"]
    D --> E["BaseMultiModalProcessor.apply()"]
    E --> F["MultiModalInput: tokens, mm_kwargs, mm_hashes, mm_placeholders"]
    F --> G["InputProcessor makes MultiModalFeatureSpec list"]
    G --> H["Scheduler._try_schedule_encoder_inputs()"]
    H --> I["EncoderCacheManager budget and slots"]
    H --> J["SchedulerOutput.scheduled_encoder_inputs"]
    J --> K["EncoderRunner.execute_mm_encoder()"]
    K --> L["model.embed_multimodal()"]
    L --> M["EncoderCache.encoder_outputs by hash"]
    M --> N["EncoderRunner.gather_mm_embeddings()"]
    N --> O["model.embed_input_ids() merge"]
    P["LoRARequest on the request"] --> Q["LoraState.make_lora_inputs()"]
    Q --> R["WorkerLoRAManager.set_active_adapters()"]
    R --> S["PunicaWrapperGPU.update_metadata()"]
    S --> T["LoRA layers: base matmul plus shrink and expand"]
    O --> U["Language model forward"]
    T --> U
```

In plain words:

1. The frontend loads the media and changes the prompt. One placeholder token becomes N placeholder tokens. N is the number of vectors that the encoder will make.
2. The scheduler decides when to run the encoder. It uses a compute budget and a cache of encoder outputs.
3. The worker runs the encoder, keeps its output by hash, and writes the vectors over the placeholder rows of the token embeddings.
4. For LoRA, each token gets an adapter slot index. Special Triton kernels add `x @ A @ B` for each token with its own adapter, in one batch.

## What this part does

**Why multimodal support exists.** A language model only reads token embeddings. An image is not a token. So vLLM must (a) make room for the image inside the token sequence, and (b) fill that room with vectors from a vision encoder. The room must exist before the model runs. The KV cache, positions and attention all count tokens, so the image must look like tokens.

- **Input:** a request with text and media items (URLs, base64 data, PIL images, numpy arrays, or precomputed embeddings).
- **Output:** a token id list with placeholder tokens, a set of processed tensors (for example `pixel_values`), one hash per item, and one `PlaceholderRange` per item. Later, in the worker, the output is an `inputs_embeds` tensor in which placeholder rows hold encoder vectors.

**Why LoRA support exists.** Fine-tuned models are expensive to store and serve one by one. A LoRA adapter stores only two small matrices per layer: `A` (rank × in) and `B` (out × rank). The full weight is `W + scale · B·A`. vLLM keeps the base `W` once and adds the LoRA term per token. It does not merge weights. So one batch can mix requests with different adapters.

- **Input:** a `LoRARequest` (name, integer id, path) on each request.
- **Output:** for every linear layer that LoRA wraps, `y = x·Wᵀ + (x·Aᵀ)·Bᵀ`, where `A` and `B` come from the slot of that token's adapter. The scale is already folded into `B`.

## File map

### Multimodal

| Path (under `vllm/`) | What it does |
|---|---|
| `multimodal/__init__.py` | Creates the global `MULTIMODAL_REGISTRY = MultiModalRegistry()`. |
| `multimodal/registry.py` | `MultiModalRegistry.register_processor()` decorator stores processor factories on the model class; `create_processor()` builds a processor for a `ModelConfig`. Also `MultiModalTimingRegistry`. |
| `multimodal/processing/processor.py` | `BaseMultiModalProcessor` (the core), `PromptUpdate`, `PromptReplacement`, `PromptInsertion`, `PromptUpdateDetails`, token match and placeholder finding, `EncDecMultiModalProcessor`. |
| `multimodal/processing/context.py` | `InputProcessingContext` (model config, tokenizer, HF processor access) and `BaseProcessingInfo` (per-model facts like max tokens per item, supported limits). `TimingContext`. |
| `multimodal/processing/dummy_inputs.py` | `BaseDummyInputsBuilder`: makes dummy text and dummy media for profiling and for processors that need text. |
| `multimodal/processing/inputs.py` | `ProcessorInputs` dataclass and `get_mm_hashes()`. |
| `multimodal/processing/video_kwargs.py` | Small helper types for per-video processor kwargs. |
| `multimodal/inputs.py` | Core data types: `PlaceholderRange`, `MultiModalFeatureSpec`, `MultiModalFieldElem`, field kinds (`MultiModalBatchedField`, `MultiModalFlatField`, `MultiModalSharedField`), `MultiModalFieldConfig`, `MultiModalKwargsItem`, `MultiModalKwargsItems`. |
| `multimodal/parse.py` | `MultiModalDataParser` and item wrappers (`ImageProcessorItems`, `ImageEmbeddingItems`, `AudioProcessorItems`, `VideoProcessorItems`, ...), `MultiModalDataItems`, `parse_mm_uuids()`. |
| `multimodal/hasher.py` | `MultiModalHasher`: framed, unambiguous serialization of items and kwargs, hashed with blake3 (default), sha256 or sha512. |
| `multimodal/cache/base.py` | Cache base classes: sender side (`BaseMultiModalProcessorCache`), receiver side (`BaseMultiModalReceiverCache`), `MultiModalProcessorOnlyCache`, `MultiModalCacheMissError`. |
| `multimodal/cache/lru.py` | `LruKeyReplicatedSenderCache` (API process keeps only metadata) and `LruKeyReplicatedReceiverCache` (engine core keeps the data). |
| `multimodal/cache/shm.py` | `ShmObjectStoreSenderCache` / `ShmObjectStoreReceiverCache`: items in a shared-memory object store, read by the workers. |
| `multimodal/cache/factories.py` | Picks the cache type: `None`, `processor_only`, `lru` or `shm`, and builds sender/receiver caches. |
| `multimodal/encoder_budget.py` | `MultiModalBudget`: computes max tokens per item and the encoder compute and cache budgets at start-up; builds dummy profile inputs. |
| `multimodal/media/connector.py` | `MediaConnector`: loads `http(s)`, `data:` and `file:` URLs, with domain allow list, local path allow list, byte cache, and timeouts. |
| `multimodal/media/base.py` | `MediaIO` base (load bytes / base64 / file), `MediaWithBytes`, `MediaDecodedBudget`. |
| `multimodal/media/image.py`, `audio.py`, `video.py` | `ImageMediaIO`, `AudioMediaIO`, `VideoMediaIO` and their `*EmbeddingMediaIO` twins for precomputed embeddings. |
| `multimodal/image.py` | Image helpers: mode conversion, RGBA to RGB, rescale, torchcodec decode check. |
| `multimodal/audio.py` | Audio helpers: resampling backends (`AudioResampler`), channel reduction, splitting long audio. |
| `multimodal/video.py` | `VideoLoaderRegistry` and many model-specific frame-sampling backends (Qwen2-VL, Qwen3-VL, GLM, Molmo2, ...). |
| `multimodal/video_decoders/` | Low-level decoders: OpenCV, torchcodec, PyNvVideoCodec, DeepStream. |
| `multimodal/video_prune/` | EVS and VidCom2: drop redundant video tokens and recompute M-RoPE positions. |
| `multimodal/utils.py` | Helpers: `encode_image_url()`, `fetch_image()`, `argsort_mm_positions()`, `get_mm_features_in_window()`, `group_and_batch_mm_kwargs()`. |
| `multimodal/tensor_transport.py`, `s3_transport.py`, `azure_transport.py` | Read MM tensors by reference from object storage (S3, Azure Blob), with size budget and digest check. |
| `multimodal/gpu_ipc_memory.py` | Optional GPU memory pool for passing MM tensors between processes by CUDA IPC. |
| `v1/core/encoder_cache_manager.py` | `EncoderCacheManager` (scheduler-side bookkeeping of encoder output slots), `compute_mm_encoder_budget()`, `EncoderDecoderCacheManager`. |
| `v1/worker/gpu/mm/encoder_cache.py` | `EncoderCache`: worker-side dict `mm_hash -> tensor` plus `req_id -> mm_features`. |
| `v1/worker/gpu/mm/encoder_runner.py` | `EncoderRunner`: picks items to encode, runs `embed_multimodal()`, gathers slices, calls `embed_input_ids()`. |
| `v1/worker/gpu/mm/lora.py` | `set_active_mm_loras()`: builds LoRA mappings for the vision tower and connector. |
| `v1/worker/gpu/mm/rope.py` | `RopeState`: M-RoPE (multi-dimensional rotary position) positions for VLMs like Qwen2-VL. |
| `v1/worker/mm_encoder_model_runner.py` | `MMEncoderModelRunner`: a runner that only runs the encoder (encoder-only instance, encoder-cache producer). |
| `v1/worker/encoder_cudagraph.py`, `encoder_cudagraph_defs.py` | `EncoderCudaGraphManager`: CUDA graphs for the vision encoder at fixed token budgets. |
| `model_executor/models/interfaces.py` | `SupportsMultiModal` protocol: `embed_multimodal()`, `embed_input_ids()`, `get_placeholder_str()`, `get_mm_lora_token_counts()`. |
| `model_executor/models/llava.py`, `qwen2_vl.py` | Example VLMs. |
| `assets/` | Test assets: `ImageAsset`, `AudioAsset`, `VideoAsset`, downloaded from a public S3 bucket into a local cache. |
| `config/multimodal.py` | `MultiModalConfig` fields (limits, caches, encoder TP mode, ...). |

### LoRA

| Path (under `vllm/`) | What it does |
|---|---|
| `lora/request.py` | `LoRARequest` (name, int id, path, flags) and the worker-local `_TensorLoRARequest`. |
| `lora/resolver.py` | `LoRAResolver` base class and `LoRAResolverRegistry` for on-demand adapter discovery. |
| `plugins/lora_resolvers/` | Built-in resolvers: `filesystem_resolver.py`, `hf_hub_resolver.py`. |
| `lora/peft_helper.py` | `PEFTHelper`: reads `adapter_config.json`, computes `scaling = alpha/r` (or `alpha/sqrt(r)` for rsLoRA), validates rank. |
| `lora/lora_weights.py` | `LoRALayerWeights` (one module's A, B, scaling; `optimize()` folds scale into B) and `PackedLoRALayerWeights` (q/k/v or gate/up packed). |
| `lora/lora_model.py` | `LoRAModel`: one adapter = dict of module name to weights; `from_local_checkpoint()` reads `adapter_model.safetensors` / `.bin` / `.pt`. |
| `lora/model_manager.py` | `LoRAModelManager` and `LRUCacheLoRAModelManager`: wrap model layers, hold registered (CPU) and active (GPU slot) adapters, set mappings. `create_lora_manager()`. |
| `lora/worker_manager.py` | `WorkerLoRAManager` and `LRUCacheWorkerLoRAManager`: load adapters from disk, add/evict, activate per step. |
| `lora/utils.py` | `from_layer()` (picks the LoRA wrapper class), `replace_submodule()`, supported module lists, `get_adapter_absolute_path()`, `get_captured_lora_counts()`. |
| `lora/dp_manager.py` | Data-parallel LoRA coordination for MoE models. |
| `lora/layers/base.py` | `BaseLayerWithLoRA` interface: `create_lora_weights`, `set_lora`, `reset_lora`, `set_mapping`, `can_replace_layer`. |
| `lora/layers/base_linear.py` | `BaseLinearLayerWithLoRA`: stacked A/B buffers, `apply()`, dual-stream overlap. |
| `lora/layers/column_parallel_linear.py` | Column-parallel wrappers, merged (gate/up) and QKV variants, sharded variants. |
| `lora/layers/row_parallel_linear.py` | Row-parallel wrappers; LoRA is applied before the all-reduce. |
| `lora/layers/replicated_linear.py` | `ReplicatedLinearWithLoRA`. |
| `lora/layers/vocab_parallel_embedding.py` | `VocabParallelEmbeddingWithLoRA` (LoRA on input embeddings). |
| `lora/layers/logits_processor.py` | `LogitsProcessorWithLoRA` (LoRA on `lm_head`). |
| `lora/layers/fused_moe.py` | `FusedMoEWithLoRA`, `FusedMoE3DWithLoRA`: LoRA for MoE experts. |
| `lora/layers/classifier.py` | LoRA classification heads for pooling models. |
| `lora/layers/custom_layer.py` | Wrappers for model-specific layers (MLA kv_b_proj, DeepSeek V4, Step5, GLM5 indexers). |
| `lora/layers/utils.py` | `LoRAMapping`, `LoRAMappingType` (LANGUAGE, TOWER, CONNECTOR), device helpers. |
| `lora/punica_wrapper/punica_base.py` | `PunicaWrapperBase`: index buffers and the API (`add_shrink`, `add_expand`, `add_lora_linear`, ...). |
| `lora/punica_wrapper/punica_gpu.py` | `PunicaWrapperGPU`: calls Triton `lora_shrink` / `lora_expand` with `LoRAKernelMeta`. |
| `lora/punica_wrapper/punica_cpu.py`, `punica_xpu.py` | CPU and XPU versions. |
| `lora/punica_wrapper/punica_selector.py` | `get_punica_wrapper()`: picks the class from `current_platform.get_punica_wrapper()`. |
| `lora/punica_wrapper/utils.py` | `convert_mapping()` (adapter id to slot index per token) and `compute_meta()`. |
| `lora/ops/triton_ops/` | Triton kernels: `lora_shrink_op.py`, `lora_expand_op.py`, FP8 variants, `fused_moe_lora_op.py`, `lora_grouped_linear_op.py`, `lora_kernel_metadata.py` (`LoRAKernelMeta`), tuning notes. |
| `lora/ops/torch_ops/`, `xpu_ops/` | Reference / non-CUDA ops (`sgmv_*`, `bgmv_*`). |
| `v1/worker/lora_model_runner_mixin.py` | `LoRAModelRunnerMixin`: `load_lora_model()`, `_set_active_loras()`, dummy LoRAs for warmup and capture, `add_lora()`. |
| `v1/worker/gpu/lora_utils.py` | CUDA graph helpers: capture cases, active LoRA count for dispatch, capture hook. Re-exports `LoraState`. |
| `v1/worker/utils.py` | `LoraState`: per-request adapter id array and `make_lora_inputs()`. |
| `config/lora.py` | `LoRAConfig` fields (`max_loras`, `max_lora_rank`, `max_cpu_loras`, ...). |

## How it works, step by step

### Part A: from an image URL to merged embeddings

#### A1. Chat message to text prompt and media item

A chat request can hold a content part like `{"type": "image_url", "image_url": {"url": "https://..."}}`.

1. `vllm/renderers/chat_utils/chat_message.py` walks the content parts. It creates a parser from the item tracker (`mm_tracker.create_parser()`).
2. For an image part, `MultiModalContentParser.parse_image()` in `vllm/renderers/chat_utils/content_parser.py` calls `self._connector.fetch_image(image_url)`. The async variant `AsyncMultiModalContentParser` calls `fetch_image_async()`.
3. The item tracker (`vllm/renderers/chat_utils/item_tracker.py` → `BaseMultiModalItemTracker.add()`) counts items per modality and asks the model class for its placeholder string: `model_cls.get_placeholder_str(modality, num_items)`. LLaVA returns `"<image>"`. Qwen2-VL returns `"<|vision_start|><|image_pad|><|vision_end|>"`.
4. The parser stores these strings. `get_full_multimodal_text_prompt()` puts them into the text. Then the chat template renders the prompt and the tokenizer makes token ids.

At this point, the prompt has **one** image token per image. The model needs N tokens per image.

#### A2. Loading the media bytes

`MediaConnector.load_from_url()` in `multimodal/media/connector.py` handles three URL kinds:

- `data:` URL: decodes base64 (`_load_data_url()`).
- `http`/`https` URL: checks `allowed_media_domains` (`_assert_url_in_allowed_media_domains()`), checks an optional disk byte cache (`_get_cached_bytes()`, env `VLLM_MEDIA_CACHE`), downloads with a timeout and a max size, then stores the bytes.
- `file:` URL: only inside `allowed_local_media_path` (`_load_file_url()`).

Then `ImageMediaIO.load_bytes()` decodes the bytes. The default backend is Pillow. The image converts to `"RGB"` unless `media_io_kwargs` says otherwise. The fetch timeout is `VLLM_IMAGE_FETCH_TIMEOUT` (default 5 s).

#### A3. The processor registry

Each VLM class has a decorator, for example in `model_executor/models/llava.py`:

```python
@MULTIMODAL_REGISTRY.register_processor(
    _build_llava_or_pixtral_hf_processor,
    info=_build_llava_or_pixtral_hf_info,
    dummy_inputs=LlavaDummyInputsBuilder,
)
class LlavaForConditionalGeneration(nn.Module, SupportsLoRA, SupportsMultiModal, ...):
```

`MultiModalRegistry.register_processor()` stores a `_ProcessorFactories(info, processor, dummy_inputs)` on `model_cls._processor_factory`. Later, `MultiModalRegistry.create_processor(model_config)` finds the class with `get_model_architecture()`, builds an `InputProcessingContext(model_config, tokenizer)`, then builds `info → dummy_inputs → processor`. The renderer keeps one processor (`vllm/renderers/base.py`, `self.mm_processor = mm_registry.create_processor(...)`).

#### A4. `BaseMultiModalProcessor.apply()`

The renderer calls `BaseRenderer._process_multimodal()` (`vllm/renderers/base.py`). It parses the media with `mm_processor.info.parse_mm_data(mm_data)` into `MultiModalDataItems`. It builds `ProcessorInputs` with the token ids, the items, the per-request `mm_processor_kwargs`, and the processor cache. Then it calls `mm_processor.apply(inputs, timing_ctx)`.

`apply()` in `multimodal/processing/processor.py` does four main steps:

1. **`_cached_apply_hf_processor()`**. It computes one hash per item (`_get_mm_hashes()` → `ProcessorInputs.get_mm_hashes()`). It asks the cache which items it already has (`_get_cache_missing_items()`). It runs the Hugging Face (HF) processor only on the missing items (`_apply_hf_processor_main()`). It merges new and cached outputs (`_merge_mm_kwargs()`). With no cache it calls `_apply_hf_processor()`.
2. The HF processor output is a `BatchFeature` with tensors like `pixel_values`. `MultiModalKwargsItems.from_hf_inputs()` splits it into one `MultiModalKwargsItem` per item. The split rule comes from the model's `_get_mm_fields_config()`.
3. **Prompt updates.** `_get_prompt_updates()` (model-specific) returns `PromptReplacement` objects. `_apply_prompt_updates()` finds the target tokens and replaces them.
4. **Placeholders.** The processor finds where each item's tokens now are, and makes one `PlaceholderRange(offset, length, is_embed)` per item.

The result is a `MultiModalInput` dict (`vllm/inputs/engine.py` → `mm_input()`): `prompt_token_ids`, `mm_kwargs`, `mm_hashes`, `mm_placeholders`.

**Why the processor does not see the text.** Tokenization happens before MM processing. So the HF processor gets the media only (plus a dummy text from `get_dummy_text()` if the HF processor needs text). vLLM applies the prompt updates to the token ids itself. The design doc `mm_processing.md` says the same, and the code confirms it: `_get_hf_mm_inputs()` / `_get_hf_mm_text()` / `_call_hf_processor()` / `_finalize_hf_mm_data()` / `_postprocess_hf_mm_data()` are the four-plus-one overridable stages.

#### A5. Prompt updates in detail (placeholder expansion)

For LLaVA (`BaseLlavaMultiModalProcessor._get_prompt_updates()`):

```python
PromptReplacement(
    modality="image",
    target=[image_token_id],
    replacement=get_replacement,   # returns [image_token_id] * num_image_tokens
)
```

`num_image_tokens` comes from `info.get_num_image_tokens(width, height)`. For LLaVA-1.5 with CLIP 336px, this is 576 (24 × 24).

For Qwen2-VL (`qwen2_vl.py`, line ~1555), the count is `grid_thw.prod() // merge_size**2`. `grid_thw` is read from the processed item, so the count depends on the image size.

`PromptReplacement` can also return `PromptUpdateDetails(full=..., is_embed=...)`. This is for prompts with extra tokens like `<image_bos>` that the encoder does not fill. `is_embed` is a boolean mask. It becomes `PlaceholderRange.is_embed`.

How the match works:
- `_apply_token_matches_with_placeholders()` searches the token ids for each target. It applies matches in order per item.
- If some targets are not found as tokens (a non-special target string can tokenize differently in context), `_apply_prompt_updates_via_text()` decodes, replaces in text, and encodes again.
- `_validate_mm_kwargs()`, `_validate_mm_updates()` and `_validate_mm_placeholders()` check that the counts match the number of items. A common error message says you forgot the `<image>` placeholder in the prompt.

#### A6. Field configs: how one batch tensor splits into items

`MultiModalFieldConfig` (in `multimodal/inputs.py`) has three kinds:

- `batched(modality)`: item `i` is `data[i]`. LLaVA uses this for `pixel_values` (each image is one fixed-size tensor).
- `flat(modality, slices)` / `flat_from_sizes(modality, sizes)`: item `i` is a slice along dim 0. Qwen2-VL uses this because all patches of all images are concatenated: `pixel_values=flat_from_sizes("image", image_grid_thw.prod(-1))`.
- `shared(modality, batch_size)`: the same value for all items.

Each field can set `keep_on_cpu=True`. Qwen2-VL keeps `image_grid_thw` on CPU.

These rules are used two times: to split HF output into per-item `MultiModalKwargsItem`s, and later in the worker to join items back into a batch (`_reduce_data()`).

#### A7. Hashing and the processor cache

**Hash.** `MultiModalHasher` (`multimodal/hasher.py`) serializes each item into framed chunks. Each chunk has a length prefix and each container has a kind tag. So two different inputs cannot give the same byte stream. PIL images use the EXIF `ImageID` UUID if present, else the pixel data. `ProcessorInputs.get_mm_hashes()` hashes the item together with the model id and the relevant `mm_processor_kwargs` and `media_io_kwargs`. A user can also pass `multi_modal_uuids` to override hashes.

**Processor cache.** HF processors can be slow (Qwen2-VL is the common example). The cache stores processed `MultiModalKwargsItem`s by hash. `multimodal/cache/factories.py` → `_get_cache_type()` picks:

| Type | When | Sender (API process, "P0") | Receiver |
|---|---|---|---|
| `None` | `mm_processor_cache_gb <= 0` or model is not MM | none | none |
| `processor_only` | more than one API process, or internal DP | `MultiModalProcessorOnlyCache` (full data) | none |
| `lru` (default) | single API process | `LruKeyReplicatedSenderCache` (metadata only) | `LruKeyReplicatedReceiverCache` in engine core |
| `shm` | `mm_processor_cache_type="shm"` | `ShmObjectStoreSenderCache` | `ShmObjectStoreReceiverCache` in each worker |

The `lru` design is clever. P0 keeps only the item size, so its LRU order matches P1 exactly. When P0 sees a hit, it sends `data=None` over IPC. P1 (`EngineCore`, `v1/engine/core.py` → `mm_receiver_cache.get_and_update_features()`) fills the data back from its own cache. This saves IPC bytes for repeated images.

#### A8. Into the engine: `MultiModalFeatureSpec`

`vllm/v1/engine/input_processor.py` turns the `MultiModalInput` into an `EngineCoreRequest`. It sorts all items by their position in the prompt (`argsort_mm_positions()`) and builds one `MultiModalFeatureSpec` per item:

- `data`: the `MultiModalKwargsItem` (or `None` if cached on the sender).
- `modality`, `mm_position` (the `PlaceholderRange`), `mm_hash`.
- `identifier`: the key for the **encoder** cache. `_get_mm_identifier()` returns `mm_hash`, or `"{adapter_hash}:{mm_hash}"` when `enable_tower_connector_lora` is on. A tower LoRA changes the encoder output, so the key must include the adapter.

The prefix cache hash for KV blocks also includes the MM identifiers and the LoRA name/path (`v1/core/kv_cache_utils.py` → `_gen_lora_extra_hash_keys()` and MM extra keys). So the same token ids with a different image do not share KV blocks.

#### A9. Scheduling encoder work: budget and encoder cache

At start-up, `MultiModalBudget` (`multimodal/encoder_budget.py`) asks the processor for the max tokens per item for each modality (`get_mm_max_toks_per_item()`). Then `compute_mm_encoder_budget()` (`v1/core/encoder_cache_manager.py`) returns:

- **encoder compute budget** = `max(max_num_encoder_input_tokens, max_tokens_per_item)`. `max_num_encoder_input_tokens` is set to `max_num_batched_tokens` in `SchedulerConfig.__post_init__()`.
- **encoder cache size** = `max(encoder_cache_size or max_num_batched_tokens, max_tokens_per_item)`. One item must always fit.

Both are counted in **embeddings**, not raw tokens. `PlaceholderRange.get_num_embeds()` counts only `is_embed=True` positions.

Each step, `Scheduler._try_schedule_encoder_inputs()` (`v1/core/sched/scheduler.py`) runs per request:

1. Find items that overlap the token window `[num_computed_tokens, num_computed_tokens + num_new_tokens)` with `get_mm_features_in_window()` (binary search on sorted offsets).
2. Skip items already in the encoder cache: `EncoderCacheManager.check_and_update_cache()` adds this request as a reference.
3. If `disable_chunked_mm_input` is set and the window would cut an item, shrink `num_new_tokens` to stop before the item.
4. Ask `EncoderCacheManager.can_allocate(request, i, encoder_compute_budget, num_embeds_to_schedule)`. It fails if the item is bigger than the remaining compute budget. Otherwise it uses free slots, or evicts unreferenced entries (`freeable`, oldest first).
5. If it fails, cut `num_new_tokens` to end just before this item's `offset`. The text before the image still runs this step.
6. On success, subtract from the compute budget and call `allocate()`.

The result goes into `SchedulerOutput.scheduled_encoder_inputs: dict[req_id, list[input_id]]`. Evicted hashes go to the worker so it can drop tensors (`EncoderCache.free_encoder_cache()`).

**Reference counting.** `EncoderCacheManager.cached[mm_hash]` is a set of request ids. When the last reference goes (`free_encoder_input()`), the entry moves to `freeable` but stays in memory. A later request with the same image can reuse it without running the encoder. Physical eviction happens only in `can_allocate()` when space is needed.

#### A10. Running the encoder in the worker

In the GPU model runner V2 (`v1/worker/gpu/model_runner.py`), when the model uses input embeddings on the first pipeline rank:

1. If LoRA and MM are both on, `set_active_mm_loras()` sets tower/connector mappings (see Part B9).
2. `model_state.prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)` runs (`v1/worker/gpu/model_states/default.py`).
3. It calls `execute_mm_encoder()` (`model_states/interface.py`):
   - `EncoderRunner.prepare_mm_inputs()` lists items that have data and are not in `encoder_outputs`. Precomputed `prompt_embeds` are stored directly without an encoder.
   - `EncoderRunner.execute_mm_encoder()` sorts items by modality. `group_and_batch_mm_kwargs()` joins consecutive items with the same fields into one batch and moves them to GPU. For each batch it runs a captured encoder CUDA graph if one fits, else `self.model.embed_multimodal(**mm_kwargs_batch)`. `sanity_check_mm_encoder_outputs()` checks one output per item.
   - Outputs are stored: `encoder_cache.encoder_outputs[identifier] = tensor`.
4. It calls `gather_mm_embeddings()`. For each request still in prefill, and for each item overlapping this step's token window, it slices the needed rows of the encoder output. It uses `PlaceholderRange.get_embeds_indices_in_range()` to map token positions to embedding rows. It also builds a boolean mask `is_mm_embed` over all scheduled tokens. Decode-only batches return early.
5. `EncoderRunner.get_inputs_embeds()` calls `model.embed_input_ids(input_ids, multimodal_embeddings=mm_embeds, is_multimodal=is_mm_embed)`. The result is copied into a fixed buffer (`self.inputs_embeds`) so CUDA graphs can read it.
6. If the model does not need raw token ids (`requires_raw_input_tokens`), `input_ids` is set to `None` and the language model reads `inputs_embeds`.

Chunked prefill works because the slice uses token positions. A 576-token image can be split across two steps. The encoder runs once; the two steps read different rows of the same cached tensor.

#### A11. Merging: `SupportsMultiModal.embed_input_ids()`

The default in `model_executor/models/interfaces.py`:

1. `_embed_text_input_ids()` embeds all tokens with the language model's embedding table. If the model has out-of-vocabulary MM token ids (`_has_oov_mm_tokens`), it first masks them to id 0.
2. `_merge_multimodal_embeddings()` (`model_executor/models/utils.py`) flattens the list of MM tensors and writes `inputs_embeds[is_multimodal] = mm_embeds_flat`. The mask stays on CPU to avoid a GPU-to-CPU sync. If the counts differ, it raises a clear error: "Attempted to assign X multimodal tokens to Y placeholders".

#### A12. How a VLM implements `SupportsMultiModal`

The old names `get_multimodal_embeddings` / `get_input_embeddings` do not exist at this commit. They are now `embed_multimodal()` and `embed_input_ids()`.

**LLaVA** (`model_executor/models/llava.py`):
- `get_placeholder_str()` → `"<image>"`.
- `embed_multimodal(**kwargs)` → `_parse_and_validate_image_input()` makes a typed `LlavaImagePixelInputs` (a `TensorSchema` that checks shapes) or `LlavaImageEmbeddingInputs`.
- `_process_image_pixels()` → `self.input_norm(pixel_values, dtype)` (fused GPU normalize when `mm_device_do_normalize`) → `vision_tower(pixel_values, feature_select_strategy=...)`.
- `_process_image_input()` → `self.multi_modal_projector(image_features)`. This is the "connector": a small MLP from vision width to text width.
- `forward()` just calls `self.language_model.model(input_ids, positions, intermediate_tensors, inputs_embeds=inputs_embeds)`. The merge happened before.
- `get_mm_mapping()` names the three parts: `language_model`, `multi_modal_projector` (connector), `vision_tower` (tower). LoRA uses this.

**Qwen2-VL** (`model_executor/models/qwen2_vl.py`):
- Patches of all images are concatenated, so fields are `flat_from_sizes`.
- `_process_image_input()` runs `self.visual(pixel_values, grid_thw=grid_thw)` (or a data-parallel sharded version when `mm_encoder_tp_mode="data"`), then splits the output per image with sizes `grid_thw.prod(-1) // merge_size // merge_size`.
- `embed_multimodal()` keeps the order of modalities as given in kwargs, and returns a tuple of per-item tensors.
- It uses M-RoPE. `get_mrope_input_positions()` makes 3D positions (time, height, width). The worker keeps them in `RopeState` (`v1/worker/gpu/mm/rope.py`).
- It implements the encoder CUDA graph protocol (`get_encoder_cudagraph_config()`).

#### A13. Encoder CUDA graphs and encoder-only runners (short)

`EncoderCudaGraphManager` (`v1/worker/encoder_cudagraph.py`) captures vision-encoder graphs at a list of token budgets. Budgets step by 128 tokens up to 2560 (`_LINEAR_GRID_END`), then grow by 1/8 octave. At run time, `execute()` picks the smallest budget that fits, pads the inputs, replays the graph, and counts hits and misses. It also supports DP sharding of images across ranks (`_dp_shard()` / `_dp_gather()`). Shapes and padding rules come from the model through `encoder_cudagraph_defs.py` (`EncoderCudaGraphConfig`, `EncoderItemSpec`).

`MMEncoderModelRunner` (`v1/worker/mm_encoder_model_runner.py`) extends the GPU runner but runs no language model, no KV cache and no sampler. Its `execute_model()` only calls `set_active_mm_loras()` and `model_state.execute_mm_encoder()`, and publishes outputs through the EC (encoder cache) connector. This is used for `--mm-encoder-only` and for encoder/prefill/decode disaggregation.

#### A14. Assets (short)

`vllm/assets/` gives test media. `ImageAsset(name)` loads a known image (`pil_image`, `image_embeds`). `AudioAsset` and `VideoAsset` do the same. `get_vllm_public_assets()` downloads from `https://vllm-public-assets.s3.us-west-2.amazonaws.com` into a local cache dir. Examples and tests use these.

### Part B: from a LoRARequest to a batched multi-LoRA matmul

#### B1. The request

`LoRARequest` (`lora/request.py`) is a `msgspec.Struct`:

- `lora_name`, `lora_int_id` (must be ≥ 1; 0 means "no LoRA"), `lora_path`.
- `load_inplace`: force a reload under the same id.
- `is_3d_lora_weight`: MoE layout hint.

Equality and hash use `(lora_name, lora_int_id)`.

Where it comes from:
- Offline: `LLM.generate(..., lora_request=LoRARequest(...))`.
- Server: `--lora-modules name=path` at start (`OpenAIServingModels.init_static_loras()`), or `/v1/load_lora_adapter` at run time, or a **resolver**. The request's `model` field selects the adapter by name. `OpenAIServingModels` (`entrypoints/openai/models/serving.py`) gives each new name an id from `lora_id_counter`.

#### B2. Resolver plugins (on-demand adapters)

If `VLLM_ALLOW_RUNTIME_LORA_UPDATING` is true and the requested model name is unknown, `OpenAIServingModels.resolve_lora()` asks each registered `LoRAResolver` (`lora/resolver.py`). The first resolver that returns a `LoRARequest` wins. Then `engine_client.add_lora()` preloads it. Resolvers are registered by plugins through entry points in `pyproject.toml`: `lora_filesystem_resolver` and `lora_hf_hub_resolver`. The filesystem resolver (`plugins/lora_resolvers/filesystem_resolver.py`) looks in `VLLM_LORA_RESOLVER_CACHE_DIR/<lora_name>/` and accepts the folder only if `adapter_config.json` has `peft_type == "LORA"` and `base_model_name_or_path` equals the served base model. This matches `docs/design/lora_resolver_plugins.md`.

#### B3. Scheduler limit: at most `max_loras` per step

`Scheduler.schedule()` keeps a set `scheduled_loras`. It does not add a request whose adapter is new when the set already has `max_loras` adapters. So one forward pass never needs more than `max_loras` GPU slots.

#### B4. Building the model with LoRA layers

At model load, `LoRAModelRunnerMixin.load_lora_model()` (`v1/worker/lora_model_runner_mixin.py`) checks `supports_lora(model)`, creates an `LRUCacheWorkerLoRAManager`, and calls `create_lora_manager()`. This builds an `LRUCacheLoRAModelManager` (`lora/model_manager.py`). Its `__init__`:

1. `_init_punica_wrapper()`: creates one `PunicaWrapperGPU` for the language model. For MM models with tower/connector LoRA, it also creates separate wrappers for the tower and the connector (`_maybe_init_mm()`), each sized by the encoder token budget.
2. `_create_lora_modules()`: walks `model.named_modules()`. For each supported or targeted module, it calls `from_layer()` (`lora/utils.py`). `from_layer()` tries every class in `_all_lora_classes` and uses the first whose `can_replace_layer()` returns True. Then it calls `create_lora_weights(max_loras, lora_config, model_config)` and `replace_submodule()` puts the wrapper in place. `lm_head` also wraps the `logits_processor`. Every wrapper gets `set_mapping(punica_wrapper)`: all layers share one wrapper object, so one metadata update serves all layers.

`BaseLinearLayerWithLoRA.create_lora_weights()` (`lora/layers/base_linear.py`) allocates GPU buffers once:

- `lora_a_stacked[s]`: shape `(max_loras, 1, max_lora_rank, input_size)`.
- `lora_b_stacked[s]`: shape `(max_loras, 1, output_size, max_lora_rank)`.

`s` is the slice index. A plain linear has 1 slice. A merged gate/up has 2. QKV has 3. With `fully_sharded_loras`, the rank (column-parallel) or output (row-parallel) dimension is split across TP ranks. Memory cost is fixed: `max_loras × max_lora_rank × (in + out)` per layer and slice.

#### B5. Loading an adapter from disk

`WorkerLoRAManager._load_adapter()` (`lora/worker_manager.py`):

1. `get_adapter_absolute_path(lora_path)` resolves a local path or downloads from the HF Hub.
2. `PEFTHelper.from_local_dir()` reads `adapter_config.json`. `validate_legal()` rejects rank > `max_lora_rank` and adapters with bias.
3. `LoRAModel.from_local_checkpoint()` reads `adapter_model.safetensors` (or `.bin` / `.pt`) to **CPU**, maps names with the model's `hf_to_vllm_mapper`, and checks that all modules are expected.
4. `LoRALayerWeights` gets `scaling = lora_alpha / r` (or `lora_alpha / sqrt(r)` for rsLoRA) from `PEFTHelper.get_rank_and_scaling()`.

Then `LoRAModelManager._add_adapter()` calls `_create_merged_loras_inplace()`. It packs q/k/v (and gate/up) weights into `PackedLoRALayerWeights` to match vLLM's fused layers. Then it calls `lora.optimize()` on every module: `lora_b *= scaling; scaling = 1`. **This is why the layers always pass scale 1.0 to the kernel.** The scale lives inside `B`.

#### B6. Two-level cache: CPU registered, GPU active

`LoRAModelManager` keeps two LRU caches:

- `_registered_adapters` (capacity `max_cpu_loras`): adapters in CPU memory.
- `_active_adapters` (capacity `max_loras`): adapters copied into GPU slots.
- `lora_index_to_id`: a list of length `max_loras`. Entry `i` is the adapter id in GPU slot `i`, or `None`.

`LRUCacheWorkerLoRAManager.add_adapter()`: if the id is new (or `load_inplace`), load it, evict the oldest CPU adapter if full, register it. Then `activate_adapter()`.

`LRUCacheLoRAModelManager.activate_adapter()`: if all GPU slots are full, evict the oldest active adapter (`_deactivate_adapter()` frees its slot). Then `LoRAModelManager.activate_adapter()` finds the first free slot `index`, and for each wrapped module calls `module.set_lora(index, lora_a, lora_b)`. `set_lora()` zeroes the slot (`reset_lora()`), slices A/B for tensor parallelism, and copies into `lora_a_stacked[0][index, 0, :rank, :in]` and `lora_b_stacked[0][index, 0, :out, :rank]`. A lower-rank adapter fills only the top-left part; the rest stays zero, so it adds nothing. Modules with no weights in this adapter get `reset_lora(index)`.

`pin_adapter()` pins an adapter in both caches so it is never evicted.

#### B7. Per-step mapping: which token uses which slot

Each step, the GPU model runner does (`v1/worker/gpu/model_runner.py`):

```python
lora_inputs = self.lora_state.make_lora_inputs(
    input_batch.req_ids, input_batch.idx_mapping_np,
    input_batch.num_scheduled_tokens, np.diff(input_batch.cu_num_logits_np))
self._set_active_loras(*lora_inputs)
```

`LoraState` (`v1/worker/utils.py`) keeps `lora_ids[req_index]` (the adapter int id, 0 for none). `make_lora_inputs()` repeats each request's id:

- `token_lora_mapping`: one id per scheduled token (`lora_ids.repeat(num_scheduled_tokens)`).
- `prompt_lora_mapping`: one id per logits row (for `lm_head` LoRA and sampling; more than one row per request under speculative decoding).
- the set of active `LoRARequest`s.

`_set_active_loras()` wraps them in `LoRAMapping(token_mapping, prompt_mapping, is_prefill=True, type=LANGUAGE)` and calls `lora_manager.set_active_adapters(requests, mapping)`. This:

1. `_apply_adapters()`: loads/activates every requested adapter (B5, B6).
2. `set_adapter_mapping()`: skips work if the mapping and the slot layout did not change. Else `_set_adapter_mapping()` picks the punica wrapper (language, tower or connector) and calls `punica_wrapper.update_metadata(mapping, lora_index_to_id, max_loras + 1, vocab_size)`.

`convert_mapping()` (`lora/punica_wrapper/utils.py`) translates adapter **ids** to slot **indices**: `lora_id_to_index[id]` if id > 0, else -1. Then `PunicaWrapperGPU.update_metadata()` calls `LoRAKernelMeta.prepare_tensors(token_lora_indices)` (`lora/ops/triton_ops/lora_kernel_metadata.py`):

- If all tokens are -1, set a no-LoRA flag and stop. Kernels exit early.
- `token_indices_sorted_by_lora_ids`: a stable sort of token positions by slot.
- `active_lora_ids` and `num_tokens_per_lora`: `torch.unique(..., return_counts=True)`.
- `lora_token_start_loc`: cumulative sum, so tokens of slot `k` are rows `start[k] : start[k+1]` of the sorted index list.
- `num_active_loras` is rounded up to a captured CUDA-graph count (`captured_lora_counts`).

This is the key idea of batching: **group tokens by adapter, then run one GEMM tile set per adapter**, all in one kernel launch.

#### B8. The forward pass of a LoRA linear layer

`BaseLinearLayerWithLoRA.apply(x, bias)`:

- `_apply_sync()`: `output = base_quant_method.apply(base_layer, x, bias)` (the normal, maybe quantized, matmul), then `_apply_lora_to_output(x, output)`.
- `_apply_lora_to_output()` calls `punica_wrapper.add_lora_linear(output, x, lora_a_stacked, lora_b_stacked, 1.0, output_slices)`.

`PunicaWrapperGPU.add_lora_linear()` (`lora/punica_wrapper/punica_gpu.py`):

1. Allocate `buffer` of shape `(num_slices, num_tokens, rank)` in **float32**.
2. `add_shrink()` → Triton `lora_shrink`: `buffer[s] = x @ A[slot]ᵀ` for each token's slot. "Shrink" because it goes from hidden size to rank.
3. `add_expand()` → Triton `lora_expand`: `y[:, off_s : off_s + size_s] += buffer[s] @ B[slot]ᵀ`. "Expand" goes from rank to output size. Slices write side by side (q, then k, then v).

Inside `_lora_shrink_kernel` (`lora/ops/triton_ops/lora_shrink_op.py`), grid axis 2 is the active-LoRA index, axis 1 is the slice, axis 0 is tiles (with split-K). Each program loads `lora_id = active_lora_ids[lora_idx]`. If it is -1, the program returns. Else it reads the rows `token_indices_sorted_by_lora_ids[start : start + count]` and multiplies them with that slot's `A`. Rows are gathered by index, so tokens need not be contiguous.

**Dual stream.** On CUDA, when the layer has a name prefix, `apply()` goes through the custom op `torch.ops.vllm.lora_linear_async`. `_apply_async_impl()` runs the base matmul on the default stream and the LoRA shrink/expand on an aux stream, then adds. This is only for small batches (`num_tokens <= LORA_DUAL_STREAM_MAX_TOKENS`, which is 128).

**Row-parallel layers.** `RowParallelLinearWithLoRA.forward()` splits the input, applies base plus LoRA on the local shard, then does the TP all-reduce. So the LoRA term is reduced together with the base term.

**Embeddings.** `VocabParallelEmbeddingWithLoRA.forward()` looks up `A` rows with `F.embedding(x + slot * org_vocab_size, lora_a_stacked_2d)`, then `add_lora_embedding()` does the expand with `B`.

**MoE.** `FusedMoEWithLoRA` uses `fused_moe_lora` kernels inside the expert computation (`add_lora_fused_moe`, `add_lora_w13`, `add_lora_w2`). This section does not go deep into MoE LoRA.

#### B9. Tower and connector LoRA (where MM meets LoRA)

When `enable_tower_connector_lora` is on and the model sets `supports_tower_connector_lora = True` (LLaVA does), the tower and the connector are wrapped too. They get their own punica wrappers because their "tokens" are vision patches, not text tokens.

Before running the encoder, `set_active_mm_loras()` (`v1/worker/gpu/mm/lora.py`):

1. Lists exactly the items that `EncoderRunner.prepare_mm_inputs()` will encode, in modality order.
2. For each item, calls `model.get_mm_lora_token_counts(modality, mm_kwargs, num_mm_embeds)`. For LLaVA with CLIP, tower tokens = `num_images × num_vision_tokens` (including CLS), connector tokens = `num_mm_embeds`.
3. Builds `LoRAMapping(type=TOWER)` with one adapter id per tower token, and sets it. Then builds `LoRAMapping(type=CONNECTOR)` with `np.repeat(prompt_ids, connector_counts)` and sets it.

`_set_adapter_mapping()` routes each mapping type to its own wrapper. The encoder cache key includes the adapter hash (A8), so two adapters never share a cached image embedding.

#### B10. CUDA graphs and warmup

LoRA kernels have a grid that depends on the number of active LoRAs. `get_lora_capture_cases()` (`v1/worker/gpu/lora_utils.py`) returns the counts to capture: `[0, max_loras + 1]` by default, or powers of two up to `max_loras` (plus `max_loras + 1`) when `cudagraph_specialize_lora` and `specialize_active_lora` are on. `get_num_active_loras_for_dispatch()` counts active adapters and adds one when no-LoRA requests share the batch. `maybe_setup_dummy_loras()` creates `max_loras` fake adapters (`add_dummy_lora()`, rank ≤ 8) so warmup and capture touch every slot without disk reads.

## Key data structures

### Multimodal

| Class (file) | Main fields | Purpose |
|---|---|---|
| `PlaceholderRange` (`multimodal/inputs.py`) | `offset`, `length`, `is_embed` (bool mask or None), cached `embeds_cumsum` | Where an item sits in the prompt; which positions get vectors. |
| `MultiModalFeatureSpec` (`multimodal/inputs.py`) | `data`, `modality`, `identifier`, `mm_position`, `mm_hash`, `skip_mm_cache`, `is_metadata_only` | One MM item inside an engine request. |
| `MultiModalFieldElem` | `data` (tensor or None), `field`, `skip_mm_cache` | One keyword arg of one item. `data=None` means "cached on sender". |
| `MultiModalKwargsItem` | dict `key -> MultiModalFieldElem` | All model kwargs of one item. |
| `MultiModalKwargsItems` | dict `modality -> list[MultiModalKwargsItem]` | All items of one request; `from_hf_inputs()` builds it. |
| `MultiModalFieldConfig` | `field`, `modality` | Rule to split/join a kwarg: `batched`, `flat`, `flat_from_sizes`, `shared`. |
| `PromptReplacement` / `PromptInsertion` (`processing/processor.py`) | `modality`, `target`, `replacement` / `insertion` | Rule to expand placeholders. |
| `PromptUpdateDetails` | `full`, `is_embed` | Replacement tokens plus mask of embedded positions. |
| `ProcessorInputs` (`processing/inputs.py`) | `prompt`, `mm_data_items`, `mm_uuid_items`, `hf_processor_mm_kwargs`, `media_io_kwargs`, `cache` | Input to `apply()`. |
| `MultiModalInput` (`vllm/inputs/engine.py`) | `prompt_token_ids`, `mm_kwargs`, `mm_hashes`, `mm_placeholders` | Output of `apply()`. |
| `EncoderCacheManager` (`v1/core/encoder_cache_manager.py`) | `cache_size`, `num_free_slots`, `num_freeable_slots`, `cached`, `num_embeds_by_hash`, `freeable`, `freed` | Scheduler-side slot accounting for encoder outputs. |
| `EncoderCache` (`v1/worker/gpu/mm/encoder_cache.py`) | `mm_features[req_id]`, `encoder_outputs[identifier]` | Worker-side storage of encoder tensors. |

### LoRA

| Class (file) | Main fields | Purpose |
|---|---|---|
| `LoRARequest` (`lora/request.py`) | `lora_name`, `lora_int_id`, `lora_path`, `load_inplace`, `is_3d_lora_weight` | Which adapter a request uses. |
| `PEFTHelper` (`lora/peft_helper.py`) | `r`, `lora_alpha`, `use_rslora`, `rank_pattern`, `alpha_pattern`, `vllm_lora_scaling_factor` | Parsed `adapter_config.json`. |
| `LoRALayerWeights` (`lora/lora_weights.py`) | `module_name`, `rank`, `lora_alpha`, `lora_a`, `lora_b`, `scaling` | One module of one adapter (CPU). |
| `LoRAModel` (`lora/lora_model.py`) | `id`, `rank`, `loras: dict[str, LoRALayerWeights]` | One full adapter. |
| `LoRAModelManager` (`lora/model_manager.py`) | `modules`, `_registered_adapters`, `_active_adapters`, `lora_index_to_id`, `punica_wrapper_mapping` | Owns wrapped layers and slots. |
| `LoRAMapping` (`lora/layers/utils.py`) | `index_mapping` (per token), `prompt_mapping` (per logits row), `is_prefill`, `type` | Adapter id per token for one forward. |
| `LoraState` (`v1/worker/utils.py`) | `lora_ids` (array by request index), `lora_requests` | Per-request adapter in the runner. |
| `LoRAKernelMeta` (`lora/ops/triton_ops/lora_kernel_metadata.py`) | `token_lora_mapping`, `token_indices_sorted_by_lora_ids`, `active_lora_ids`, `num_tokens_per_lora`, `lora_token_start_loc` | GPU tensors that drive the Triton kernels. |
| `BaseLinearLayerWithLoRA` (`lora/layers/base_linear.py`) | `base_layer`, `lora_a_stacked`, `lora_b_stacked`, `output_slices`, `n_slices`, `punica_wrapper` | A linear layer plus all adapter slots. |

## Pseudocode

### P1. Placeholder expansion in the processor (simplified)

```python
# simplified from BaseMultiModalProcessor.apply()
def apply(prompt_ids, mm_items, cache):
    hashes = {m: [hash_item(model_id, it, kwargs) for it in items]
              for m, items in mm_items.items()}
    missing = [it for it, h in zip_all(mm_items, hashes) if not cache.has(h)]
    hf_out = hf_processor(images=missing)               # pixel_values, grid_thw, ...
    new_items = split_by_field_config(hf_out, model._get_mm_fields_config(hf_out))
    mm_kwargs = merge_with_cache(cache, hashes, new_items)

    # Expand each single placeholder into N feature placeholders.
    new_ids, placeholders = [], {"image": []}
    item_idx = 0
    for tok in prompt_ids:
        if tok == IMAGE_TOKEN:
            n = num_feature_tokens(mm_kwargs["image"][item_idx])   # e.g. 576
            placeholders["image"].append(PlaceholderRange(offset=len(new_ids), length=n))
            new_ids += [IMAGE_TOKEN] * n
            item_idx += 1
        else:
            new_ids.append(tok)
    assert item_idx == len(mm_items["image"]), "missing <image> in prompt"
    return dict(prompt_token_ids=new_ids, mm_kwargs=mm_kwargs,
                mm_hashes=hashes, mm_placeholders=placeholders)
```

### P2. Encoder scheduling with budget and cache (simplified)

```python
# simplified from Scheduler._try_schedule_encoder_inputs()
def schedule_encoder(req, num_computed, num_new, budget, ecm):
    to_run = []
    for i, f in enumerate(req.mm_features):
        start, n = f.mm_position.offset, f.mm_position.length
        if start >= num_computed + num_new or start + n <= num_computed:
            continue                                   # not in this window
        if ecm.check_and_update_cache(req, i):         # hit: just add a reference
            continue
        need = f.mm_position.get_num_embeds()
        if not ecm.can_allocate(req, i, budget, sum_scheduled(to_run)):
            num_new = max(0, start - num_computed)     # stop text before this image
            break
        budget -= need
        ecm.allocate(req, i)
        to_run.append(i)
    return to_run, num_new, budget
```

### P3. From an image URL to merged embeddings (end to end, simplified)

```python
# Frontend (API process)
img = MediaConnector().fetch_image(url)                    # HTTP / data: / file:
text = chat_template(messages_with("<image>"))             # model placeholder string
ids = tokenizer.encode(text)
mm = processor.apply(ids, {"image": [img]}, cache)         # P1
features = [MultiModalFeatureSpec(data=kw, modality="image",
            identifier=h, mm_position=pos)
            for kw, h, pos in sorted_by_offset(mm)]

# Worker, one step
def prepare_inputs_embeds(scheduled, batch):
    for req_id, ids in scheduled.items():                  # run encoder once per item
        for i in ids:
            f = enc_cache.mm_features[req_id][i]
            if f.identifier not in enc_cache.encoder_outputs:
                out = model.embed_multimodal(**to_gpu(f.data))   # tower + projector
                enc_cache.encoder_outputs[f.identifier] = out[0]  # [N, hidden]

    mm_embeds, is_mm = [], torch.zeros(batch.num_tokens, dtype=torch.bool)
    for r, req_id in enumerate(batch.req_ids):              # slice rows for this window
        q0, q1 = batch.num_computed[r], batch.num_computed[r] + batch.num_sched[r]
        for f in enc_cache.mm_features[req_id]:
            s, e = max(q0 - f.offset, 0), min(q1 - f.offset, f.length)
            if s >= e: continue
            mm_embeds.append(enc_cache.encoder_outputs[f.identifier][s:e])
            base = batch.query_start[r] + f.offset - q0
            is_mm[base + s : base + e] = True

    x = model.language_model.embed_tokens(batch.input_ids)  # text embeddings
    x[is_mm] = torch.cat(mm_embeds).to(x.dtype)             # overwrite placeholder rows
    return x
```

### P4. LoRA load, slot, and per-token batched matmul (simplified)

```python
# Load (CPU) and activate (GPU slot)
def add_and_activate(req, mgr):
    if req.lora_int_id not in mgr.registered:
        cfg = read_json(req.lora_path + "/adapter_config.json")
        scale = cfg["lora_alpha"] / cfg["r"]                 # rsLoRA: / sqrt(r)
        w = load_safetensors(req.lora_path)                  # A: [r, in], B: [out, r]
        for name in w: w[name].B *= scale                    # optimize(): fold scale
        mgr.registered.put(req.lora_int_id, w)               # LRU, max_cpu_loras
    if req.lora_int_id not in mgr.slot_of:
        slot = mgr.free_slot_or_evict_lru()                  # max_loras slots
        for layer in mgr.lora_layers:
            layer.A_stacked[slot].zero_(); layer.B_stacked[slot].zero_()
            A, B = w[layer.name].A, w[layer.name].B
            layer.A_stacked[slot, :A.shape[0], :A.shape[1]] = A
            layer.B_stacked[slot, :B.shape[0], :B.shape[1]] = B
        mgr.slot_of[req.lora_int_id] = slot

# Per step: token -> slot index (-1 = no LoRA)
token_slot = torch.tensor([mgr.slot_of.get(lora_id_of(tok), -1) for tok in tokens])
order = torch.argsort(token_slot, stable=True)
slots, counts = torch.unique(token_slot, return_counts=True)

# Forward of one LoRA linear layer: y = x W^T + (x A_s^T) B_s^T per token
def lora_linear(x, W, A_stacked, B_stacked):
    y = x @ W.T                                              # base, maybe quantized
    start = 0
    for s, c in zip(slots.tolist(), counts.tolist()):        # one Triton program group each
        rows = order[start:start + c]; start += c
        if s == -1: continue                                 # no-LoRA tokens: skip
        h = x[rows].float() @ A_stacked[s].T.float()         # shrink: [c, r]
        y[rows] += (h @ B_stacked[s].T.float()).to(y.dtype)  # expand: [c, out]
    return y
```

The real kernels do the loop over `slots` as grid axis 2, inside one launch for `shrink` and one for `expand`.

## Knobs

### Multimodal

| Knob | Where read | Effect |
|---|---|---|
| `--limit-mm-per-prompt` (`MultiModalConfig.limit_per_prompt`) | `BaseProcessingInfo.allowed_mm_limits`, `MultiModalBudget` | Max items per modality per prompt; 0 disables a modality. |
| `--mm-processor-kwargs` | `processing/context.py` | Extra kwargs to the HF processor (for example image size limits). |
| `--media-io-kwargs` | `MediaConnector`, `ImageMediaIO` | Loader options, for example `image_mode`, video frame count. |
| `--mm-processor-cache-gb` (default 4) | `cache/factories.py` | Size of the processor cache; ≤ 0 disables it. |
| `--mm-processor-cache-type` (`lru` default, or `shm`) | `cache/factories.py` | Cache design (A7). |
| `--mm-shm-cache-max-object-size-mb`, `--mm-shm-cache-buffer-name` | `cache/shm.py` | Shared-memory cache options. |
| `--mm-hasher-algorithm` (blake3 default) | `hasher.py` | Hash function; sha256/sha512 for FIPS. |
| `--mm-encoder-tp-mode` (`weights` or `data`) | models, e.g. Qwen2-VL `use_data_parallel` | Shard encoder weights, or shard images across TP ranks. |
| `--mm-encoder-attn-backend`, `--mm-encoder-attn-dtype` | encoder attention layers | Attention backend / FP8 for the vision encoder. |
| `--mm-encoder-only` | `MMEncoderModelRunner` | Run only the encoder. |
| `--enable-mm-embeds` | `MultiModalBudget`, parser | Accept precomputed embeddings as input. |
| `--language-model-only` | model init, LoRA `_maybe_init_mm()` | Skip the encoder; text only. |
| `mm_device_do_normalize` (default True) | models with `supports_mm_device_do_normalize` | Fused normalize on GPU; uint8 pixels over PCIe. |
| `video_pruning_rate`, `video_pruning_method` | `video_prune/` | Drop redundant video tokens (EVS, VidCom2). |
| `SchedulerConfig.encoder_cache_size` | `compute_mm_encoder_budget()` | Encoder cache capacity in embeddings. Default: `max_num_batched_tokens`. |
| `SchedulerConfig.disable_chunked_mm_input` | `_try_schedule_encoder_inputs()` | Never split one item across steps. |
| `--allowed-media-domains`, `--allowed-local-media-path` | `MediaConnector` | URL and file access control. |
| `VLLM_IMAGE_FETCH_TIMEOUT` (5), `VLLM_VIDEO_FETCH_TIMEOUT`, `VLLM_AUDIO_FETCH_TIMEOUT` | `envs.py`, `MediaConnector` | Download timeouts. |
| `VLLM_MEDIA_CACHE`, `VLLM_MEDIA_CACHE_MAX_SIZE_MB`, `VLLM_MEDIA_CACHE_TTL_HOURS` | `MediaConnector` | Disk cache for downloaded bytes. |
| `VLLM_MEDIA_URL_ALLOW_REDIRECTS` | `MediaConnector.load_from_url()` | Follow HTTP redirects. |
| `VLLM_VIDEO_LOADER_BACKEND` | `multimodal/video.py` | Choose the video loader. |

### LoRA

| Knob | Where read | Effect |
|---|---|---|
| `--enable-lora` | `engine/arg_utils.py` | Turn LoRA on. Auto-on with `--enable-tower-connector-lora`. |
| `--max-loras` (default 1) | `LoRAConfig.max_loras` → slots, scheduler limit, kernel meta | Max adapters in one batch (GPU slots). |
| `--max-lora-rank` (default 16; allowed 1, 8, 16, 32, 64, 128, 256, 320, 512) | `create_lora_weights()`, `PEFTHelper.validate_legal()` | Buffer rank; bigger adapters are rejected. |
| `--max-cpu-loras` (default = `max_loras`) | `LoRAModelManager.capacity` | CPU LRU size. Must be ≥ `max_loras`. |
| `--lora-dtype` (`auto`) | `create_lora_weights()` | dtype of stacked A/B. |
| `--lora-target-modules` | `_create_lora_modules()` | Only wrap these module suffixes. |
| `--enable-lora-embedding-modules` | `_create_lora_modules()` | Also wrap input embeddings and `lm_head`. |
| `--fully-sharded-loras` | `create_lora_weights()`, sharded layer classes | Shard LoRA weights over TP (S-LoRA style). |
| `--enable-tower-connector-lora` | `_maybe_init_mm()`, `_get_mm_identifier()` | LoRA on vision tower and connector. |
| `--default-mm-loras` | `LoRAConfig.default_mm_loras`; `entrypoints/serve/engine/serving.py` → `_get_active_default_mm_loras()` | Auto-apply an adapter when a modality is present (only if exactly one matches). |
| `--specialize-active-lora`, `compilation_config.cudagraph_specialize_lora` | `get_lora_capture_cases()`, `LoRAKernelMeta` | Capture graphs per active-LoRA count. |
| `--lora-split-k-reduction` (`atomic`/`kernel`) | `PunicaWrapperGPU.add_shrink()` | How split-K partial sums are reduced. |
| `--max-expert-lora-rank`, `--enable-mixed-moe-lora-format`, `--enable-moe-shared-loras` | MoE LoRA code | MoE adapter options. |
| `--lora-modules name=path` (server) | `entrypoints/common/cli_args.py`, `init_static_loras()` | Load adapters at start. |
| `VLLM_ALLOW_RUNTIME_LORA_UPDATING` | `entrypoints/serve/...` | Enable load/unload endpoints and resolvers. |
| `VLLM_PLUGINS`, `VLLM_LORA_RESOLVER_CACHE_DIR` | plugin loader, `filesystem_resolver.py` | Choose resolvers; folder for the filesystem resolver. |
| `VLLM_TUNED_CONFIG_FOLDER` | `lora/ops/triton_ops/utils.py` | Tuned Triton tile configs for shrink/expand. |

## How it connects

- **From the frontend / renderer (section on entrypoints and renderers):** the chat parser and `BaseRenderer._process_multimodal()` call into `vllm/multimodal`. The renderer owns the processor and the sender-side processor cache.
- **To the input processor and engine core:** `InputProcessor` builds `MultiModalFeatureSpec`s and attaches the `LoRARequest` to `EngineCoreRequest`. `EngineCore` fills cached MM data with the receiver cache.
- **To the scheduler:** `Scheduler` uses `EncoderCacheManager` to plan encoder runs and enforces `max_loras` per step. It writes `scheduled_encoder_inputs` and freed encoder hashes into `SchedulerOutput`.
- **To the KV cache manager / prefix caching:** block hashes include MM identifiers and LoRA name/path.
- **To the GPU model runner:** `EncoderRunner` and `EncoderCache` make `inputs_embeds`; `LoraState` and `LoRAModelRunnerMixin` set per-token adapter mappings. `RopeState` gives M-RoPE positions.
- **To model code:** VLM classes implement `SupportsMultiModal`; LoRA-capable classes implement `SupportsLoRA` and declare `packed_modules_mapping` and `get_mm_mapping()`. LoRA wrappers replace `LinearBase` layers at load time.
- **To CUDA graphs / torch.compile:** fixed `inputs_embeds` buffer, encoder CUDA graphs at token budgets, LoRA capture cases by active-adapter count, and the `lora_linear_async` custom op.
- **To EC (encoder cache) connectors / disaggregation:** encoder outputs can be loaded from or published to a remote encoder cache (`ec_connector`), and `MMEncoderModelRunner` runs encoder-only instances.

```mermaid
sequenceDiagram
    participant API as API server
    participant Core as EngineCore and Scheduler
    participant W as GPU worker
    participant LM as LoRAModelManager
    participant K as Triton kernels
    API->>API: resolve or load LoRARequest by model name
    API->>Core: EngineCoreRequest with lora_request and mm_features
    Core->>Core: schedule: max_loras check, encoder budget
    Core->>W: SchedulerOutput with scheduled_encoder_inputs
    W->>W: LoraState.make_lora_inputs per token
    W->>LM: set_active_adapters(requests, LoRAMapping)
    LM->>LM: load to CPU LRU, copy A and B into GPU slot
    LM->>K: update_metadata: sort tokens by slot
    W->>W: encoder runs, gather embeddings, merge
    W->>K: each LoRA layer: base matmul then shrink and expand
    K-->>W: y = xW plus xAB per token slot
```

## Not confirmed

- The task names a class `MultiModalKwargs` and methods `get_multimodal_embeddings` / `get_input_embeddings`. They do not exist at commit ee7be14. The current names are `MultiModalKwargsItem` / `MultiModalKwargsItems`, `embed_multimodal()` and `embed_input_ids()`. This is confirmed absent, not a guess.
- The inner math of `do_shrink_kernel` / `do_expand_kernel` (`lora/ops/triton_ops/kernel_utils.py`) and the exact split-K reduction were not read line by line (not confirmed). The described behavior comes from the kernel entry code and `LoRAKernelMeta`.
- `--default-mm-loras`: confirmed that `_get_active_default_mm_loras()` and `_maybe_get_adapters()` in `vllm/entrypoints/serve/engine/serving.py` pick a loaded adapter whose name equals a content-part type (for example `audio`), only when exactly one matches. Where these adapters are registered from the config at start-up was not traced (not confirmed).
- The shared-memory cache (`multimodal/cache/shm.py`), the video backends in `multimodal/video.py`, the object-storage tensor transport and `gpu_ipc_memory.py` were mapped by class and function names only, not read deeply (not confirmed beyond their one-line roles).
- The exact HF Hub resolver behavior (`plugins/lora_resolvers/hf_hub_resolver.py`) was not read; only its registration in `pyproject.toml` was checked (not confirmed).
- The exact place where `get_full_multimodal_text_prompt()` joins placeholder strings and text (ordering with `interleave_mm_strings`) was not read in full (not confirmed).
